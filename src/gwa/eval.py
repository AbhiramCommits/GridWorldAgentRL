"""Held-out head-to-head evaluation with bootstrap confidence intervals."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agent.loop import run_episodes
from .agent.policies import build_policy
from .env.tasks import load_tasks
from .metrics import compute_metrics, per_family_metrics
from .rollout import make_env_for_task
from .stats import bootstrap_ci, paired_bootstrap_diff
from .utils import (
    REPO_ROOT,
    JsonlWriter,
    mean,
    run_metadata,
    set_seed,
    write_json,
)


def _episode_efficiency(ep: dict[str, Any]) -> float | None:
    if not ep.get("success"):
        return None
    optimal = int(ep.get("optimal_steps", 0))
    actual = int(ep.get("tool_calls", 0))
    if actual == 0:
        return 1.0 if optimal == 0 else 0.0
    return optimal / actual


def _by_task(
    episodes: list[dict[str, Any]], value: Callable[[dict[str, Any]], float | None]
) -> dict[str, float]:
    """Mean value per task. Repeats of one task are not independent samples, so the
    bootstrap resamples tasks, not episodes."""
    grouped: dict[str, list[float]] = {}
    for ep in episodes:
        x = value(ep)
        if x is not None:
            grouped.setdefault(ep["task_id"], []).append(x)
    return {task_id: mean(values) for task_id, values in grouped.items()}


def _success(ep: dict[str, Any]) -> float:
    return 1.0 if ep["success"] else 0.0


def _recovered(ep: dict[str, Any]) -> float | None:
    return _success(ep) if int(ep.get("tool_failures", 0)) else None


def _invalid_rate(ep: dict[str, Any]) -> float:
    return ep.get("invalid_actions", 0) / ep["tool_calls"] if ep.get("tool_calls", 0) else 0.0


def _summarize_policy(episodes: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    n_boot = int(cfg.get("eval", {}).get("n_bootstrap", 10000))
    values: dict[str, Callable[[dict[str, Any]], float | None]] = {
        "task_success_rate": _success,
        "plan_step_efficiency": _episode_efficiency,
        "recovery_rate": _recovered,
        "invalid_action_rate": _invalid_rate,
    }
    return {
        "metrics": compute_metrics(episodes),
        "ci": {
            name: bootstrap_ci(list(_by_task(episodes, value).values()), n=n_boot)
            for name, value in values.items()
        },
        "n_episodes": len(episodes),
        "per_family": per_family_metrics(episodes),
    }


def _pooled(episodes: dict[str, list[dict[str, Any]]], name: str) -> list[dict[str, Any]]:
    """Episodes of one policy; ``rl_dense`` also covers its tagged runs ``rl_dense_*``."""
    return [
        ep
        for policy, eps in episodes.items()
        if policy == name or (name.startswith("rl_") and policy.startswith(f"{name}_"))
        for ep in eps
    ]


def _paired(
    episodes: dict[str, list[dict[str, Any]]],
    a: str,
    b: str,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    ea, eb = _pooled(episodes, a), _pooled(episodes, b)
    if not ea or not eb:
        return None
    n_boot = int(cfg.get("eval", {}).get("n_bootstrap", 10000))
    result: dict[str, Any] = {"a": a, "b": b}
    for name, value in (
        ("success", _success),
        ("plan_step_efficiency", lambda e: _episode_efficiency(e) or 0.0),
    ):
        xa, xb = _by_task(ea, value), _by_task(eb, value)
        tasks = sorted(set(xa) & set(xb))
        result["n_tasks"] = len(tasks)
        result[name] = paired_bootstrap_diff(
            [xa[t] for t in tasks], [xb[t] for t in tasks], n=n_boot
        )
    return result


def run_benchmark(
    policies: list[str],
    eval_tasks,
    seeds: list[int],
    cfg: dict[str, Any],
    backend: str = "hf",
) -> dict[str, Any]:
    out_dir = Path(cfg.get("out_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "eval_episodes.jsonl"
    all_eps: dict[str, list[dict[str, Any]]] = {}
    started = time.time()

    with JsonlWriter(episodes_path) as writer:
        for policy_name in policies:
            policy = build_policy(
                policy_name,
                cfg,
                backend=backend,
                temperature=float(cfg.get("eval", {}).get("temperature", 0.2))
                if policy_name != "scripted"
                else 0.0,
            )
            eps: list[dict[str, Any]] = []
            for seed in seeds:
                set_seed(int(seed))
                envs = [make_env_for_task(task, cfg) for task in eval_tasks]
                for traj in run_episodes(
                    envs, eval_tasks, policy, cfg, [int(seed)] * len(eval_tasks)
                ):
                    rec = traj.to_dict()
                    rec["eval_seed"] = int(seed)
                    writer.write(rec)
                    eps.append(rec)
            all_eps[policy_name] = eps
            m = compute_metrics(eps)
            print(
                f"[eval] {policy_name}: success={m['task_success_rate']:.3f} "
                f"efficiency={m['plan_step_efficiency']:.3f} "
                f"invalid={m['invalid_action_rate']:.3f} "
                f"turns={m['mean_turns']:.2f}",
                flush=True,
            )

    summaries = {name: _summarize_policy(eps, cfg) for name, eps in all_eps.items()}
    pairs = {
        "rl_sparse_vs_base": _paired(all_eps, "rl_sparse", "base", cfg),
        "rl_dense_vs_base": _paired(all_eps, "rl_dense", "base", cfg),
        "rl_sparse_vs_sft": _paired(all_eps, "rl_sparse", "sft", cfg),
        "rl_dense_vs_sft": _paired(all_eps, "rl_dense", "sft", cfg),
        "rl_sparse_vs_dpo": _paired(all_eps, "rl_sparse", "dpo", cfg),
        "rl_dense_vs_dpo": _paired(all_eps, "rl_dense", "dpo", cfg),
        "dense_vs_sparse": _paired(all_eps, "rl_dense", "rl_sparse", cfg),
        "sft_vs_base": _paired(all_eps, "sft", "base", cfg),
        "dpo_vs_base": _paired(all_eps, "dpo", "base", cfg),
    }
    payload = {
        "metadata": run_metadata(
            cfg,
            backend=backend,
            seeds=[int(s) for s in seeds],
            n_eval_tasks=len(eval_tasks),
            n_episodes=sum(len(v) for v in all_eps.values()),
            wall_seconds=round(time.time() - started, 2),
            eval_temperature=cfg.get("eval", {}).get("temperature"),
        ),
        "policies": summaries,
        "paired": pairs,
    }
    write_json(out_dir / "eval_table.json", payload)
    (out_dir / "eval_table.md").write_text(_markdown_table(payload), encoding="utf-8")
    return payload


def _fmt_ci(ci: dict[str, float], scale: float = 1.0, digits: int = 3) -> str:
    return (
        f"{ci['mean'] * scale:.{digits}f} "
        f"[{ci['ci_low'] * scale:.{digits}f}, {ci['ci_high'] * scale:.{digits}f}]"
    )


def _markdown_table(payload: dict[str, Any]) -> str:
    lines = [
        "# Held-out evaluation",
        "",
        f"Model: `{payload['metadata']['model_id']}` | profile: `{payload['metadata']['profile']}` "
        f"| seeds: {payload['metadata']['seeds']} | eval tasks: {payload['metadata']['n_eval_tasks']} "
        f"| episodes: {payload['metadata']['n_episodes']}",
        "",
        "| Policy | Task success (95% CI) | Plan-step efficiency | Recovery rate | "
        "Invalid action rate | Mean turns |",
        "|---|---|---|---|---|---|",
    ]
    for name, summary in payload["policies"].items():
        ci = summary["ci"]
        m = summary["metrics"]
        lines.append(
            f"| {name} | {_fmt_ci(ci['task_success_rate'])} | "
            f"{_fmt_ci(ci['plan_step_efficiency'])} | {_fmt_ci(ci['recovery_rate'])} | "
            f"{_fmt_ci(ci['invalid_action_rate'])} | {m['mean_turns']:.2f} |"
        )
    lines.append("")
    lines.append("Intervals are 95% bootstrap intervals over tasks.")
    lines.append("")
    lines.append("## Paired bootstrap comparisons")
    lines.append("")
    lines.append("| Comparison | Δ success [95% CI] | P(a > b) | Δ efficiency [95% CI] |")
    lines.append("|---|---|---|---|")
    for _key, comp in payload["paired"].items():
        if comp is None:
            continue
        s = comp["success"]
        e = comp["plan_step_efficiency"]
        lines.append(
            f"| {comp['a']} − {comp['b']} | "
            f"{s['mean_diff']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] | "
            f"{s['p_a_better']:.3f} | "
            f"{e['mean_diff']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}] |"
        )
    lines.append("")
    return "\n".join(lines)


def _postprocess(cfg: dict[str, Any]) -> None:
    """Regenerate the audit and figures from the episodes just written."""
    from .audit import audit_episodes, load_eval_episodes, plot_audit, write_audit
    from .plots import plot_learning_curves

    out = Path(cfg.get("out_dir", "results"))
    eps = load_eval_episodes(out / "eval_episodes.jsonl")
    if eps:
        audit = audit_episodes(eps, cfg)
        write_audit(audit, out)
        plot_audit(audit, out / "figures" / "audit.png")
    plot_learning_curves(out, out / "figures" / "rl_curves.png")


def run_benchmark_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    data_cfg = cfg.get("data", {})
    eval_path = REPO_ROOT / data_cfg.get("tasks_eval", "data/tasks_eval.jsonl")
    if not eval_path.exists():
        from .env.tasks import dump_splits

        dump_splits(cfg)
    eval_tasks = load_tasks(eval_path)
    policies = list(cfg.get("eval", {}).get("policies", ["base", "sft", "dpo", "scripted"]))
    seeds = [int(s) for s in cfg.get("data", {}).get("eval_seeds", [0])]
    payload = run_benchmark(
        policies, eval_tasks, seeds, cfg, backend=str(cfg.get("backend", "hf"))
    )
    _postprocess(cfg)
    return payload
