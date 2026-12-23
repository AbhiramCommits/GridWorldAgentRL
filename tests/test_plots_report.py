from __future__ import annotations

import json

from gwa.plots import plot_learning_curves, rl_runs
from gwa.report import _ablation_table


def _write_run(results, run, rows):
    with open(results / f"{run}_curve.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    log = {"run": run, "seed": 0, "steps": len(rows), "final_mean_kl": 0.0,
           "zero_advantage_fraction": 0.5, "adapter_change_l2": 0.1}
    (results / f"{run}_train.json").write_text(json.dumps(log), encoding="utf-8")


def _rows(**extra):
    return [{"step": k, "success_rate": 0.5, "mean_reward": 0.5, "mean_kl": 0.0,
             "env_steps": 10.0 * k, **extra} for k in range(1, 13)]


def test_tagged_runs_are_not_mixed_with_an_older_untagged_run(tmp_path):
    old = [{k: v for k, v in row.items() if k != "env_steps"} for row in _rows()]
    for mode in ("sparse", "dense"):
        _write_run(tmp_path, f"rl_{mode}", old)
        for seed in range(3):
            _write_run(tmp_path, f"rl_{mode}_s{seed}", _rows())
        assert len(rl_runs(tmp_path, mode)) == 3
    assert plot_learning_curves(tmp_path, tmp_path / "curves.png").exists()
    table = _ablation_table(tmp_path)
    assert table.count("| rl_") == 6 and "| rl_dense |" not in table


def test_untagged_run_is_used_alone(tmp_path):
    _write_run(tmp_path, "rl_sparse", _rows())
    assert len(rl_runs(tmp_path, "sparse")) == 1
    assert "| rl_sparse |" in _ablation_table(tmp_path)
