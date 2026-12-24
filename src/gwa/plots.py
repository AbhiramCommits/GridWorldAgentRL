"""Figures generated only from measured result files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .utils import REPO_ROOT, ensure_parent  # noqa: E402

# Two-sided 95% t quantiles by degrees of freedom.
T_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def _read_curve(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rl_runs(results: Path, mode: str) -> list[list[dict]]:
    """Curves of the runs of one reward mode: one per --tag, else the untagged run.

    The two are never mixed, since an untagged run usually comes from another profile.
    """
    paths = sorted(results.glob(f"rl_{mode}_*_curve.jsonl")) or [
        results / f"rl_{mode}_curve.jsonl"
    ]
    return [rows for rows in map(_read_curve, paths) if rows]


def success_band(
    runs: list[list[dict]], points: int = 40, window: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean success over runs against environment steps, with a 95% t interval.

    Each curve is a trailing average over ``window`` logged steps, read off a common
    grid. The interval covers variation between runs; one run has none.
    """
    curves = []
    for rows in runs:
        raw = np.array([row["success_rate"] for row in rows])
        smooth = np.array([raw[max(0, k + 1 - window) : k + 1].mean() for k in range(len(raw))])
        curves.append((np.array([row["env_steps"] for row in rows]), smooth))
    grid = np.linspace(max(x[0] for x, _ in curves), min(x[-1] for x, _ in curves), points)
    values = np.stack([np.interp(grid, x, y) for x, y in curves])
    half = np.zeros(points)
    if len(runs) > 1:
        spread = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
        half = T_95.get(len(runs) - 1, 1.96) * spread
    return grid, values.mean(axis=0), half


def plot_learning_curves(
    results_dir: str | Path = "results",
    out_path: str | Path = "results/figures/rl_curves.png",
) -> Path:
    results = Path(results_dir)
    if not results.is_absolute():
        results = REPO_ROOT / results
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"sparse": "#d95f02", "dense": "#1b9e77"}
    for mode in ("sparse", "dense"):
        runs = rl_runs(results, mode)
        if not runs:
            continue
        grid, center, half = success_band(runs)
        label = f"{mode} ({len(runs)} seed{'s' if len(runs) > 1 else ''})"
        axes[0].plot(grid, center, label=label, color=colors[mode])
        axes[0].fill_between(grid, center - half, center + half, color=colors[mode], alpha=0.2)
        for k, rows in enumerate(runs):
            axes[1].plot(
                [r["env_steps"] for r in rows], [r["mean_kl"] for r in rows],
                color=colors[mode], alpha=0.6, linewidth=1, label=label if k == 0 else None,
            )
    axes[0].set_title("Training success (mean and 95% interval over seeds)")
    axes[0].set_ylabel("success rate, 10-step average")
    axes[0].set_ylim(0, 1)
    axes[1].set_title("KL to the frozen reference")
    axes[1].set_ylabel("mean KL")
    for ax in axes:
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.tight_layout()
    out = ensure_parent(out_path)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
