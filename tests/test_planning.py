"""Tasks state goals only, and solving them takes lookups and replanning."""

from __future__ import annotations

from collections import defaultdict

import pytest

from gwa.agent.loop import run_episode
from gwa.agent.policies import ScriptedPolicy
from gwa.env import FAMILIES, TOOL_NAMES, CRMEnv, ToolCall, generate_split, make_state, make_task
from gwa.rollout import make_env_for_task
from gwa.utils import load_config


@pytest.fixture(scope="module")
def tasks():
    train, evals = generate_split(180, 60, seed=3)
    return train + evals


@pytest.fixture(scope="module")
def solved(tasks):
    cfg = load_config(profile="smoke")
    return [
        (task, run_episode(make_env_for_task(task, cfg), task, ScriptedPolicy(), cfg))
        for task in tasks
    ]


def test_instruction_and_first_observation_do_not_give_the_answer(tasks):
    for task in tasks:
        env = CRMEnv(task)
        text = env.reset()
        assert task.instruction in text
        assert not any(name in text for name in TOOL_NAMES), task.instruction
        assert not any(tid in text for tid in env.state.tickets), task.instruction
        assert not any(code in text for code in env.state.remedies.values())


def test_scripted_solver_succeeds_in_the_optimal_number_of_calls(solved):
    for task, traj in solved:
        assert traj.success, task.task_id
        assert traj.tool_calls == task.optimal_steps, task.task_id
        assert traj.invalid_actions == 0


def test_scripted_solver_uses_only_what_it_has_seen(solved):
    for _, traj in solved:
        for turn in traj.turns:
            args = (turn["action"] or {}).get("args", {})
            for key in ("ticket_id", "customer_id", "remedy_code"):
                assert args.get(key, "") in turn["prompt"]


def test_most_families_need_three_or_more_calls(solved):
    fewest = defaultdict(lambda: 99)
    for task, _ in solved:
        fewest[task.family] = min(fewest[task.family], task.optimal_steps)
    assert set(fewest) == set(FAMILIES)
    assert sum(steps >= 3 for steps in fewest.values()) == 5


def test_a_locked_ticket_forces_a_replan_without_a_penalty(solved):
    replanned = [traj for _, traj in solved if traj.tool_failures]
    assert replanned
    assert all(traj.replans == traj.tool_failures for traj in replanned)
    assert all(traj.terminal_reward == 1.0 for traj in replanned)


def test_bulk_update_never_works():
    task = make_task("bulk_status_sweep", 7)
    env = CRMEnv(task)
    env.reset()
    call = ToolCall("bulk_update", {"customer_id": task.spec["customer_id"], "status": "pending"})
    _, _, _, _, info = env.step(call)
    assert not info["tool_ok"] and "update_ticket" in info["error"]
    assert not env.success()[0]


def test_ids_and_codes_differ_between_seeds():
    states = [make_state(seed, scramble=True) for seed in range(20)]
    assert len({s.remedies["billing"] for s in states}) > 10
    assert len({next(t for t in s.tickets.values() if t.duplicate_of).ticket_id for s in states}) > 5
