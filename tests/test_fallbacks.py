"""Nothing is substituted silently for a missing adapter, model or backend."""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("torch")

from gwa.agent.loop import run_episode  # noqa: E402
from gwa.agent.policies import _build_local_tiny_model, build_policy  # noqa: E402
from gwa.env.tasks import make_task  # noqa: E402
from gwa.rollout import make_env_for_task  # noqa: E402
from gwa.utils import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config(profile="ci", path="configs/ci.yaml")
    _build_local_tiny_model(tmp_path / "tiny_model")
    cfg["model"].update(id=str(tmp_path / "tiny_model"), max_new_tokens=4)
    cfg["sft"]["output_dir"] = str(tmp_path / "missing")
    return cfg


def test_missing_adapter_raises(cfg):
    with pytest.raises(FileNotFoundError, match="not found for policy 'sft'"):
        build_policy("sft", cfg).act("hello")
    with pytest.raises(FileNotFoundError, match="not found for policy 'sft'"):
        build_policy("sft", cfg, backend="vllm")


def test_missing_model_raises(cfg, tmp_path):
    cfg["model"]["id"] = str(tmp_path / "no_model")
    with pytest.raises(RuntimeError, match="could not load the model"):
        build_policy("base", cfg).act("hello")


def test_missing_vllm_raises(cfg, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    with pytest.raises(RuntimeError, match="vLLM was requested"):
        build_policy("base", cfg, backend="vllm")


def test_allow_fallback_is_recorded_in_the_episode(cfg):
    cfg["allow_fallback"] = True
    task = make_task("triage_and_route", 1)
    traj = run_episode(make_env_for_task(task, cfg), task, build_policy("sft", cfg), cfg)
    # The adapter is missing, so only the base model is named.
    assert traj.to_dict()["loaded_from"] == cfg["model"]["id"]
