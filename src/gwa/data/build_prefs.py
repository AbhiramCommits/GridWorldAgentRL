"""Build DPO preference pairs from TRAIN rollouts.

Pair construction rule (also written into the JSONL header and prefs_meta.json):

    chosen   = the scripted (near-optimal) turn from a successful TRAIN trajectory;
    rejected = a base-policy sample at the same prompt, kept only when it is
               malformed, performs an invalid tool call, or makes no subgoal
               progress where the scripted turn makes a change. Any valid lookup
               is acceptable while the scripted turn is itself a lookup.

A few synthetic recovery pairs are added where the rejected turn is a real invalid
call (wrong remedy code, no-op update) and the chosen turn is the corrected call.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..agent.loop import run_episode
from ..agent.parser import parse_response
from ..agent.policies import Policy, ScriptedPolicy, build_policy
from ..agent.prompt import build_user_content
from ..env.tasks import Task, load_tasks
from ..env.tools import MUTATING_TOOLS, ToolCall
from ..rollout import make_env_for_task
from ..train.common import load_tokenizer, render_prefix
from ..utils import REPO_ROOT, ensure_parent, run_metadata, write_json
from .build_sft import failed_change

CONSTRUCTION_RULE = (
    "chosen = scripted turn from a successful TRAIN trajectory at this prompt; "
    "rejected = base-policy sample at the same prompt kept only if malformed, "
    "an invalid tool call, or a call without subgoal progress where the scripted turn "
    "makes a change. Synthetic recovery pairs "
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
    failed = failed_change(task, cfg)
    if failed is None:
        return None
    env, history, bad, correct = failed
    prompt = build_user_content(task.instruction, env.render_text(), history, cfg)
    return {
        "prompt": render_prefix(tokenizer, prompt),
        "chosen": (
            "PLAN:\n1. The previous call failed; correct the argument named in the error.\n"
            "2. Retry the change with the right value.\n"
            "ACTION: " + json.dumps(correct.to_dict())
        ),
        "rejected": "ACTION: " + json.dumps(bad.to_dict()),
        "task_id": task.task_id,
        "family": task.family,
        "turn": env.turn + 1,
        "reason": "repeated_failed_call",
    }


def _answers(
    policy: Policy, turns: list[tuple[Task, list[dict[str, Any]], int]], cfg: dict[str, Any]
) -> Iterator[tuple[tuple[Task, list[dict[str, Any]], int], str]]:
    """The policy's answer at each scripted turn, ``rollout.batch_size`` at a time."""
    size = int(cfg.get("rollout", {}).get("batch_size", 1))
    for start in range(0, len(turns), size):
        chunk = turns[start : start + size]
        prompts = [actions[k]["prompt"] for _, actions, k in chunk]
        if hasattr(policy, "act_batch"):
            responses = policy.act_batch(prompts)
        else:
            responses = [policy.act(prompt) for prompt in prompts]
        yield from zip(chunk, responses, strict=True)


def build(
    cfg: dict[str, Any],
    base_policy: Policy | None = None,
    tokenizer=None,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    data_cfg = cfg.get("data", {})
    max_pairs = int(max_pairs or data_cfg.get("prefs_max_pairs", 32))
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

    turns: list[tuple[Task, list[dict[str, Any]], int]] = []
    for task in train:
        assert (task.family, task.seed) not in eval_pairs, f"eval task leaked: {task.task_id}"
        scripted = ScriptedPolicy()
        scripted.bind_task(task)
        env = make_env_for_task(task, cfg)
        traj = run_episode(env, task, scripted, cfg, episode_seed=int(cfg.get("seed", 0)))
        if not traj.success:
            raise RuntimeError(f"the scripted solver failed on {task.task_id}")
        actions = [t for t in traj.turns if t.get("action")]
        turns.extend((task, actions, k) for k in range(len(actions)))

    for (task, actions, k), response in _answers(base_policy, turns, cfg):
        if len(pairs) >= max_pairs:
            break
        turn = actions[k]
        replayed = _replay(task, [ToolCall.from_dict(t["action"]) for t in actions[:k]], cfg)
        if replayed.done:
            continue
        before = replayed.last_result["progress"] if replayed.last_result else 0.0
        parsed = parse_response(response)
        reason = None
        if parsed.malformed or parsed.action is None:
            reason = "malformed"
        else:
            _, _, _, _, info = replayed.step(parsed.action)
            if not info["tool_ok"]:
                reason = "invalid_tool_action"
            elif turn["action"]["tool"] in MUTATING_TOOLS and info["progress"] <= before:
                # The scripted change advances the task here and this call does not.
                reason = "no_progress"
            # Otherwise it is a valid lookup or a useful change, not a worse answer.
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
        n_tokens = len(tokenizer(prompt + rec["chosen"], add_special_tokens=False)["input_ids"])
        if n_tokens > max_tokens:
            skipped_long += 1
            continue
        pairs.append(rec)
        reasons[reason] = reasons.get(reason, 0) + 1

    for task in train:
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
