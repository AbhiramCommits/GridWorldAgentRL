"""Assemble results/RESULTS.md exclusively from measured result files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .utils import REPO_ROOT, mean, read_json


def _read_curve(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _rl_logs(results: Path) -> list[dict[str, Any]]:
    paths = []
    for mode in ("sparse", "dense"):
        # Tagged runs if there are any, else the untagged one, as in plots.rl_runs.
        paths += sorted(results.glob(f"rl_{mode}_*_train.json")) or sorted(
            results.glob(f"rl_{mode}_train.json")
        )
    return [read_json(path, {}) or {} for path in paths]


def _ablation_table(results: Path) -> str:
    """One row per RL run. First and last are averages over a tenth of the curve."""
    lines = [
        "| Run | Seed | Steps | Env steps | Success, first → last tenth | "
        "Reward, first → last tenth | Final KL | Zero-advantage groups | Adapter change (L2) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for log in _rl_logs(results):
        curve = _read_curve(results / f"{log['run']}_curve.jsonl")
        tenth = max(1, len(curve) // 10)

        def ends(key: str, curve=curve, tenth=tenth) -> str:
            first = mean(row[key] for row in curve[:tenth])
            last = mean(row[key] for row in curve[-tenth:])
            return f"{first:.3f} → {last:.3f}"

        lines.append(
            f"| {log['run']} | {log['seed']} | {log['steps']} | {curve[-1]['env_steps']:.0f} | "
            f"{ends('success_rate')} | {ends('mean_reward')} | {log['final_mean_kl']:.4f} | "
            f"{log['zero_advantage_fraction']:.0%} | {log['adapter_change_l2']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _training_table(results: Path) -> str:
    rows = [
        ("SFT", "train_sft.json"),
        ("DPO", "train_dpo.json"),
    ]
    rows += [(log["run"], f"{log['run']}_train.json") for log in _rl_logs(results)]
    lines = ["| Stage | Trainer | Steps | Wall seconds | Final loss |", "|---|---|---|---|---|"]
    for label, fname in rows:
        log = read_json(results / fname, {}) or {}
        trainer = log.get("config", {}).get("trainer") or log.get("trainer", "")
        lines.append(
            f"| {label} | {trainer} | {log.get('steps', 0)} | "
            f"{log.get('wall_seconds', 0):.1f} | {log.get('final_loss', 0.0):.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_report(cfg: dict[str, Any]) -> Path:
    out_dir = Path(cfg.get("out_dir", "results"))
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    table = read_json(out_dir / "eval_table.json", {}) or {}
    eval_md_path = out_dir / "eval_table.md"
    audit_md_path = out_dir / "reward_hacking_audit.md"
    eval_md = eval_md_path.read_text(encoding="utf-8") if eval_md_path.exists() else ""
    audit_md = audit_md_path.read_text(encoding="utf-8") if audit_md_path.exists() else ""

    meta = table.get("metadata", {})
    lines = [
        "# GridWorldAgentRL — measured results",
        "",
        "Every number in this file was generated from the result files in `results/`. "
        "No value is hand-typed.",
        "",
        "## Configuration",
        "",
        f"- model: `{meta.get('model_id')}`",
        f"- profile: `{meta.get('profile')}`",
        f"- seed: {meta.get('seed')}",
        f"- git commit: `{meta.get('git_commit')}`",
        f"- eval seeds: {meta.get('seeds')}",
        f"- eval tasks: {meta.get('n_eval_tasks')} (held-out split)",
        f"- episodes: {meta.get('n_episodes')}",
        f"- eval temperature: {meta.get('eval_temperature')}",
        "",
        "## Main held-out table",
        "",
    ]
    # The eval table already carries its caption and rows; keep one copy.
    body = "\n".join(eval_md.splitlines()[2:]).strip()
    lines.append(body)
    lines.append("")
    lines.append("## Reward-shaping ablation")
    lines.append("")
    lines.append(_ablation_table(out_dir))
    lines.append("## Reward-hacking audit")
    lines.append("")
    audit_body = "\n".join(audit_md.splitlines()[1:]).strip()
    lines.append(audit_body)
    lines.append("")
    lines.append("## Training cost")
    lines.append("")
    lines.append(_training_table(out_dir))
    lines.append("## Figures")
    lines.append("")
    lines.append("![RL learning curves](figures/rl_curves.png)")
    lines.append("")
    lines.append("![Reward-hacking audit](figures/audit.png)")
    lines.append("")
    path = out_dir / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
