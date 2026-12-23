"""Batched rollouts give the same greedy episodes as one-at-a-time rollouts."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from gwa.agent.loop import run_episodes  # noqa: E402
from gwa.agent.policies import (  # noqa: E402
    HFPolicy,
    ScriptedPolicy,
    _build_local_tiny_model,
    _turn_complete,
    policy_adapter_path,
)
from gwa.env import generate_split  # noqa: E402
from gwa.rollout import make_env_for_task  # noqa: E402
from gwa.utils import load_config  # noqa: E402


def _run(policy, tasks, cfg, batch_size):
    cfg["rollout"]["batch_size"] = batch_size
    envs = [make_env_for_task(task, cfg) for task in tasks]
    return run_episodes(envs, tasks, policy, cfg, list(range(len(tasks))))


def test_batched_greedy_episodes_match_sequential_ones(tmp_path):
    cfg = load_config(profile="ci", path="configs/ci.yaml")
    _build_local_tiny_model(tmp_path / "tiny_model")
    policy = HFPolicy(str(tmp_path / "tiny_model"), max_new_tokens=8, temperature=0.0)
    tasks = generate_split(6, 6, seed=0)[0]
    one, many = _run(policy, tasks, cfg, 1), _run(policy, tasks, cfg, 4)
    assert [t.task_id for t in many] == [t.task_id for t in tasks]
    assert [[x["response"] for x in t.turns] for t in many] == [
        [x["response"] for x in t.turns] for t in one
    ]


def test_scripted_policy_is_never_batched():
    cfg = load_config(profile="smoke")
    tasks = generate_split(12, 6, seed=0)[0]
    assert all(t.success for t in _run(ScriptedPolicy(), tasks, cfg, 8))


@pytest.mark.parametrize(
    ("text", "complete"),
    [
        ('PLAN:\n1. x\nACTION: {"tool": "a", "args": {"b": "c"}', False),
        ('PLAN:\n1. x\nACTION: {"tool": "a", "args": {"b": "c"}}', True),
        ("PLAN:\n1. Look up {id}\n", False),
        ("FINISH: done", False),
        ("FINISH: done\n", True),
    ],
)
def test_turn_complete(text, complete):
    assert _turn_complete(text) is complete


def test_tagged_rl_runs_have_their_own_checkpoint():
    cfg = load_config(profile="smoke")
    assert policy_adapter_path("rl_dense_s1", cfg) == "checkpoints/rl_dense_s1"
    assert policy_adapter_path("rl_dense", cfg) == "checkpoints/rl_dense"
    assert policy_adapter_path("base", cfg) is None
