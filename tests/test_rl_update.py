"""GRPO must change the SFT adapter, or say loudly that it did not."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gwa.agent.loop import Trajectory  # noqa: E402
from gwa.train import rl  # noqa: E402
from gwa.train.common import load_base_model, load_tokenizer, make_lora_config  # noqa: E402
from gwa.utils import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    from gwa.agent.policies import _build_local_tiny_model
    from gwa.env.tasks import dump_splits

    cfg = load_config(profile="ci", path="configs/ci.yaml")
    _build_local_tiny_model(tmp_path / "tiny_model")
    cfg["model"].update(id=str(tmp_path / "tiny_model"))
    cfg["out_dir"] = str(tmp_path / "results")
    cfg["data"].update(
        tasks_train=str(tmp_path / "train.jsonl"), tasks_eval=str(tmp_path / "eval.jsonl")
    )
    cfg["sft"]["output_dir"] = str(tmp_path / "sft")
    cfg["rl"].update(
        output_dir_dense=str(tmp_path / "rl_dense"), lr=1e-2, allow_zero_advantage=False
    )
    dump_splits(cfg)

    from peft import get_peft_model

    tokenizer = load_tokenizer(cfg)
    base = load_base_model(cfg, tokenizer)
    get_peft_model(base, make_lora_config(cfg, "sft", base)).save_pretrained(tmp_path / "sft")
    return cfg


def _fake_episodes(monkeypatch, rewards):
    """Replace the episodes with fixed answers whose returns follow ``rewards``."""
    values = iter(rewards * 100)

    def run_episode(env, task, policy, cfg, samples):
        value = next(values)
        turn = {"prompt": env.reset(), "response": "FINISH: done" if value else "ACTION: billing"}
        encode = policy.tokenizer.encode
        samples[len(samples)] = [(encode(turn["prompt"]), encode(turn["response"]))]
        return Trajectory(
            task_id=task.task_id, family=task.family, policy="fake", seed=0, episode_seed=0,
            turns=[turn], terminal_reward=value,
        )

    monkeypatch.setattr(
        rl,
        "run_episodes",
        lambda envs, tasks, policy, cfg, seeds, samples: [
            run_episode(env, task, policy, cfg, samples) for env, task in zip(envs, tasks, strict=True)
        ],
    )


def test_grpo_updates_the_sft_adapter(cfg, monkeypatch):
    _fake_episodes(monkeypatch, [1.0, 0.0])
    log = rl.run(cfg, "dense")
    assert log["init_adapter"] == cfg["sft"]["output_dir"]
    assert log["trainable_params"] > 0
    assert log["adapter_change_l2"] > 0
    assert log["zero_advantage_fraction"] == 0.0
    assert log["mean_group_reward_std"] == pytest.approx(0.5)


def test_grpo_fails_loudly_without_a_reward_signal(cfg, monkeypatch):
    _fake_episodes(monkeypatch, [0.0, 0.0])
    with pytest.raises(RuntimeError, match="every group had zero advantage"):
        rl.run(cfg, "dense")


def test_missing_sft_adapter_is_an_error(cfg, tmp_path):
    cfg["sft"]["output_dir"] = str(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="train-sft"):
        rl.run(cfg, "dense")


def test_group_stats():
    assert rl.group_stats([1.0, 0.0, 0.5, 0.5], 2) == {
        "reward_std": 0.25,
        "zero_advantage_fraction": 0.5,
    }
    with pytest.raises(ValueError):
        rl.group_stats([1.0, 0.0, 0.5], 2)
