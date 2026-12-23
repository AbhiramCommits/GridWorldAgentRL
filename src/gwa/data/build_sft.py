"""Build SFT demonstrations from successful scripted TRAIN trajectories.

Each sample is a full multi-turn chat item: system prompt + the exact observation
seen at that turn + the scripted assistant output (PLAN + ACTION or FINISH). A
small recovery set injects a real tool failure (wrong remedy code / no-op update)
and then the corrected action, so SFT sees the replan behavior at least a few times.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..agent.loop import run_episode
from ..agent.policies import ScriptedPolicy
from ..agent.prompt import build_user_content
from ..env.tasks import Task, load_tasks
from ..env.tools import ToolCall
from ..rollout import make_env_for_task
from ..train.common import load_tokenizer, render_prefix
from ..utils import REPO_ROOT, ensure_parent, read_jsonl, run_metadata, write_json


def _record(task: Task, prompt: str, response: str, tokenizer, kind: str, turn: int) -> dict[str, Any]:
    prefix = render_prefix(tokenizer, prompt)
    eos = tokenizer.eos_token or ""
    return {
        "text": prefix + response.strip() + eos,
        "prompt": prompt,
        "completion": response.strip(),
        "task_id": task.task_id,
        "family": task.family,
        "seed": task.seed,
        "split": "train",
        "kind": kind,
        "turn": turn,
    }


def _recovery_records(task: Task, cfg: dict[str, Any], tokenizer) -> list[dict[str, Any]]:
    """Create realistic failure -> corrected-action demonstrations."""
    policy = ScriptedPolicy()
    policy.bind_task(task)
    if not policy.actions:
        return []
    correct = policy.actions[0]
    env = make_env_for_task(task, cfg)
    env.reset()

    if task.family == "resolve_with_kb":
        bad = ToolCall(
            "update_ticket",
            {
                "ticket_id": correct.args["ticket_id"],
                "status": "resolved",
                "remedy_code": "WRONG_REMEDY",
            },
        )
    elif task.family == "triage_and_route":
        tid = correct.args["ticket_id"]
        bad = ToolCall("update_ticket", {"ticket_id": tid, "priority": env.state.tickets[tid].priority})
    elif task.family == "bulk_status_sweep":
        tid = correct.args["ticket_id"]
        bad = ToolCall("update_ticket", {"ticket_id": tid, "status": env.state.tickets[tid].status})
    else:
        return []

    _, _, _, _, info = env.step(bad)
    if info["tool_ok"]:
        return []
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
    response = (
        "PLAN:\n"
        "1. The previous call failed; inspect the error and correct the argument.\n"
        "2. Retry the intended update with a valid value.\n"
        "ACTION: " + json.dumps(correct.to_dict())
    )
    records = [_record(task, prompt, response, tokenizer, "recovery_tool_error", 1)]

    # A malformed-output recovery sample: model emitted prose, then fixes itself.
    history_malformed = [
        {
            "turn": 1,
            "assistant": "I will update the ticket now.",
            "tool": None,
            "ok": False,
            "error": "response did not contain a valid ACTION or FINISH",
        }
    ]
    prompt2 = build_user_content(task.instruction, env.render_text(), history_malformed, cfg)
    records.append(_record(task, prompt2, response, tokenizer, "recovery_malformed", 1))
    return records


def build(cfg: dict[str, Any], tokenizer=None) -> dict[str, Any]:
    data_cfg = cfg.get("data", {})
    train_path = REPO_ROOT / data_cfg.get("tasks_train", "data/tasks_train.jsonl")
    eval_path = REPO_ROOT / data_cfg.get("tasks_eval", "data/tasks_eval.jsonl")
    if not train_path.exists():
        from ..env.tasks import dump_splits

        dump_splits(cfg)
    train = load_tasks(train_path)
    evals = load_tasks(eval_path) if eval_path.exists() else []
    tokenizer = tokenizer or load_tokenizer(cfg)

    eval_pairs = {(t.family, t.seed) for t in evals}
    max_tokens = int(cfg.get("sft", {}).get("max_length", 1024)) - 8
    records: list[dict[str, Any]] = []
    skipped = 0
    failures = 0

    for task in train:
        assert (task.family, task.seed) not in eval_pairs, f"eval task leaked: {task.task_id}"
        env = make_env_for_task(task, cfg)
        traj = run_episode(env, task, ScriptedPolicy(), cfg, episode_seed=int(cfg.get("seed", 0)))
        if not traj.success:
            failures += 1
            continue
        for turn in traj.turns:
            if turn.get("malformed") or not turn.get("response"):
                continue
            rec = _record(
                task, turn["prompt"], turn["response"], tokenizer, "scripted", int(turn["turn"])
            )
            n_tokens = len(tokenizer(rec["text"], add_special_tokens=False)["input_ids"])
            if n_tokens > max_tokens:
                skipped += 1
                continue
            records.append(rec)
        for rec in _recovery_records(task, cfg, tokenizer):
            n_tokens = len(tokenizer(rec["text"], add_special_tokens=False)["input_ids"])
            if n_tokens > max_tokens:
                skipped += 1
            else:
                records.append(rec)

    if not records:
        raise RuntimeError("no SFT records were produced; check the scripted policy and task files")
    for rec in records:
        assert (rec["family"], rec["seed"]) not in eval_pairs, "eval task seed in SFT data"
        assert rec["text"].strip(), "empty SFT text"
        assert "ACTION:" in rec["completion"] or "FINISH:" in rec["completion"]

    out = ensure_parent(data_cfg.get("sft_out", "data/sft.jsonl"))
    with open(out, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")

    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["kind"]] = counts.get(rec["kind"], 0) + 1
    summary = {
        "path": str(out),
        "n_records": len(records),
        "n_scripted": counts.get("scripted", 0),
        "n_recovery": counts.get("recovery_tool_error", 0) + counts.get("recovery_malformed", 0),
        "by_kind": counts,
        "n_train_tasks": len(train),
        "n_eval_tasks": len(evals),
        "n_scripted_failures": failures,
        "n_skipped_too_long": skipped,
        "eval_seed_leakage": False,
        "metadata": run_metadata(cfg),
    }
    write_json(Path(out).with_name("sft_meta.json"), summary)
    return summary


def load_sft_records(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    path = REPO_ROOT / cfg.get("data", {}).get("sft_out", "data/sft.jsonl")
    return read_jsonl(path)
