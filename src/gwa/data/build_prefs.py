"""Build DPO preference pairs from TRAIN rollouts.

Pair construction rule (also written into the JSONL header and prefs_meta.json):

    chosen   = the scripted (near-optimal) turn from a successful TRAIN trajectory;
    rejected = a base-policy sample at the same prompt, kept only when it is
               malformed, performs an invalid tool call, or makes no new subgoal
               progress (i.e. obtains lower terminal reward than the chosen turn).

A few synthetic recovery pairs are added where the rejected turn is a real invalid
call (wrong remedy code, no-op update) and the chosen turn is the corrected call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..agent.loop import run_episode
from ..agent.parser import parse_response
from ..agent.policies import Policy, ScriptedPolicy, build_policy
from ..agent.prompt import build_user_content
from ..env.tasks import Task, load_tasks
from ..env.tools import ToolCall
from ..rollout import make_env_for_task
from ..train.common import load_tokenizer, render_prefix
from ..utils import REPO_ROOT, ensure_parent, run_metadata, write_json

CONSTRUCTION_RULE = (
    "chosen = scripted turn from a successful TRAIN trajectory at this prompt; "
    "rejected = base-policy sample at the same prompt kept only if malformed, "
    "invalid tool call, or zero new subgoal progress. Synthetic recovery pairs "
    "use a real invalid call as rejected and the corrected call as chosen. "
    "No EVAL task seed is used."
)


def _replay(task: Task, actions: list[ToolCall], cfg: dict[str, Any]):
    env = make_env_for_task(task, cfg)
    env.reset()
    for action in actions:
        if env.done:
            break
        env.step(action)
    return env


def _synthetic_recovery_pair(task: Task, cfg: dict[str, Any], tokenizer) -> dict[str, Any] | None:
    if task.family != "resolve_with_kb":
        return None
    policy = ScriptedPolicy()
    policy.bind_task(task)
    if not policy.actions:
        return None
    correct = policy.actions[0]
    env = make_env_for_task(task, cfg)
    env.reset()
    bad = ToolCall(
        "update_ticket",
        {
            "ticket_id": correct.args["ticket_id"],
            "status": "resolved",
            "remedy_code": "WRONG_REMEDY",
        },
    )
    _, _, _, _, info = env.step(bad)
    if info["tool_ok"]:
        return None
    history = [
        {
            "turn": 1,
            "assistant": "ACTION: " + json.dumps(bad.to_dict()),
            "tool": bad.tool,
            "ok": False,
            "error": info["error"],
        }
    ]
    prompt = build_user_content(task.instruction, env.render_text(), history, cfg)
    chosen = (
        "PLAN:\n1. The remedy code did not match the ticket category.\n"
        "2. Retry with the exact KB remedy code.\n"
        "ACTION: " + json.dumps(correct.to_dict())
    )
    rejected = "ACTION: " + json.dumps(bad.to_dict())
    return {
        "prompt": render_prefix(tokenizer, prompt),
        "chosen": chosen,
        "rejected": rejected,
        "task_id": task.task_id,
        "family": task.family,
        "turn": 1,
        "reason": "invalid_remedy_recovery",
    }


def build(
    cfg: dict[str, Any],
    base_policy: Policy | None = None,
    tokenizer=None,
    max_pairs: int = 32,
) -> dict[str, Any]:
    data_cfg = cfg.get("data", {})
    train_path = REPO_ROOT / data_cfg.get("tasks_train", "data/tasks_train.jsonl")
    eval_path = REPO_ROOT / data_cfg.get("tasks_eval", "data/tasks_eval.jsonl")
    if not train_path.exists():
        from ..env.tasks import dump_splits

        dump_splits(cfg)
    train = load_tasks(train_path)
    # Preference construction can be capped to a deterministic prefix of the train split;
    # this keeps the DPO dataset small and reproducible on a laptop.
    train = train[: int(data_cfg.get("prefs_n_tasks", len(train)))]
    evals = load_tasks(eval_path) if eval_path.exists() else []
    eval_pairs = {(t.family, t.seed) for t in evals}
    tokenizer = tokenizer or load_tokenizer(cfg)
    base_policy = base_policy or build_policy("base", cfg)

    max_tokens = int(cfg.get("dpo", {}).get("max_length", 1024)) - 8
    pairs: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    skipped_long = 0

    for task in train:
        assert (task.family, task.seed) not in eval_pairs, f"eval task leaked: {task.task_id}"
        scripted = ScriptedPolicy()
        scripted.bind_task(task)
        env = make_env_for_task(task, cfg)
        traj = run_episode(env, task, scripted, cfg, episode_seed=int(cfg.get("seed", 0)))
        if not traj.success:
            continue
        action_turns = [t for t in traj.turns if t.get("action")]
        for k, turn in enumerate(action_turns[:2]):
            if len(pairs) >= max_pairs:
                break
            replayed = _replay(task, scripted.actions[:k], cfg)
            if replayed.done:
                continue
            before = replayed.last_result["progress"] if replayed.last_result else 0.0
            response = base_policy.act(turn["prompt"])
            parsed = parse_response(response)
            reason = None
            if parsed.malformed or parsed.action is None:
                reason = "malformed"
            else:
                _, _, _, _, info = replayed.step(parsed.action)
                if not info["tool_ok"]:
                    reason = "invalid_tool_action"
                elif info["progress"] <= before:
                    reason = "lower_terminal_reward"
                else:
                    reason = None  # the base action actually improved the state
            if reason is None:
                continue
            prompt = render_prefix(tokenizer, turn["prompt"])
            rec = {
                "prompt": prompt,
                "chosen": turn["response"].strip(),
                "rejected": response.strip() or "(empty response)",
                "task_id": task.task_id,
                "family": task.family,
                "turn": int(turn["turn"]),
                "reason": reason,
            }
            n_tokens = len(
                tokenizer(prompt + rec["chosen"], add_special_tokens=False)["input_ids"]
            )
            if n_tokens > max_tokens:
                skipped_long += 1
                continue
            pairs.append(rec)
            reasons[reason] = reasons.get(reason, 0) + 1
        if len(pairs) >= max_pairs:
            break

    for task in train[:6]:
        if len(pairs) >= max_pairs:
            break
        rec = _synthetic_recovery_pair(task, cfg, tokenizer)
        if rec is not None:
            pairs.append(rec)
            reasons[rec["reason"]] = reasons.get(rec["reason"], 0) + 1

    if not pairs:
        raise RuntimeError("no DPO pairs were produced")
    for rec in pairs:
        task = next(t for t in train if t.task_id == rec["task_id"])
        assert (task.family, task.seed) not in eval_pairs, "eval seed in DPO pairs"
        assert rec["chosen"].strip() and rec["rejected"].strip()
        assert rec["chosen"] != rec["rejected"]

    out = ensure_parent(data_cfg.get("prefs_out", "data/prefs.jsonl"))
    with open(out, "w", encoding="utf-8") as fh:
        header = {
            "_type": "header",
            "construction_rule": CONSTRUCTION_RULE,
            "n_pairs": len(pairs),
        }
        fh.write(json.dumps(header, ensure_ascii=True) + "\n")
        for rec in pairs:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")

    summary = {
        "path": str(out),
        "n_pairs": len(pairs),
        "reasons": reasons,
        "n_train_tasks": len(train),
        "n_eval_tasks": len(evals),
        "n_skipped_too_long": skipped_long,
        "construction_rule": CONSTRUCTION_RULE,
        "eval_seed_leakage": False,
        "metadata": run_metadata(cfg),
    }
    write_json(Path(out).with_name("prefs_meta.json"), summary)
    return summary


def load_pairs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    path = REPO_ROOT / cfg.get("data", {}).get("prefs_out", "data/prefs.jsonl")
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("_type") == "header":
                continue
            records.append(rec)
    return records
