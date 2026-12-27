"""LoRA supervised fine-tuning with TRL SFTTrainer."""

from __future__ import annotations

import time
from typing import Any

from ..data.build_sft import load_sft_records
from ..utils import REPO_ROOT, relative, run_metadata, set_seed, write_json
from .common import (
    adapter_dir,
    adapter_sha256,
    count_trainable_params,
    device_args,
    load_base_model,
    load_tokenizer,
    make_lora_config,
    render_prefix,
)


def training_rows(records: list[dict[str, Any]], tokenizer) -> list[dict[str, str]]:
    """Split each record into the exact prefix the agent sees and the turn to learn.

    TRL trains on ``prompt`` + ``completion`` whenever both columns exist and ignores
    ``text``. The records keep the bare user content under ``prompt``, so passing them
    through would train on a prompt without the system message and chat template.
    """
    rows = []
    for record in records:
        prefix = render_prefix(tokenizer, record["prompt"])
        if not record["text"].startswith(prefix):
            raise ValueError(f"SFT record {record.get('task_id')} was built with another template")
        rows.append({"prompt": prefix, "completion": record["text"][len(prefix) :]})
    return rows


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    set_seed(int(cfg.get("seed", 0)))
    sec = cfg.get("sft", {})
    records = load_sft_records(cfg)
    if not records:
        raise RuntimeError("data/sft.jsonl is empty; run `gwa build-sft` first")

    tokenizer = load_tokenizer(cfg)
    model = load_base_model(cfg, tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    out_dir = adapter_dir(cfg, "sft")
    out_dir.mkdir(parents=True, exist_ok=True)

    args = SFTConfig(
        output_dir=str(out_dir),
        max_steps=int(sec.get("max_steps", 30)),
        per_device_train_batch_size=int(sec.get("batch_size", 2)),
        gradient_accumulation_steps=int(sec.get("grad_accum", 2)),
        learning_rate=float(sec.get("lr", 2e-4)),
        num_train_epochs=float(sec.get("epochs", 1)),
        logging_steps=int(sec.get("logging_steps", 5)),
        save_strategy="no",
        report_to="none",
        seed=int(cfg.get("seed", 0)),
        data_seed=int(cfg.get("seed", 0)),
        **device_args(cfg),
        fp16=False,
        gradient_checkpointing=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        remove_unused_columns=True,
        max_length=int(sec.get("max_length", 1024)),
        packing=False,
        completion_only_loss=True,
        disable_tqdm=True,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(training_rows(records, tokenizer)),
        processing_class=tokenizer,
        peft_config=make_lora_config(cfg, "sft", model),
    )
    started = time.time()
    result = trainer.train()
    wall = time.time() - started
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    trainable, total = count_trainable_params(trainer.model)
    log = {
        "final_loss": float(getattr(result, "training_loss", 0.0) or 0.0),
        "steps": int(trainer.state.global_step),
        "wall_seconds": round(wall, 2),
        "n_train_records": len(records),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_fraction": round(trainable / max(1, total), 6),
        "loss_history": [h["loss"] for h in trainer.state.log_history if "loss" in h],
        "output_dir": relative(out_dir),
        "adapter_sha256": adapter_sha256(out_dir),
        "config": {
            "max_steps": args.max_steps,
            "batch_size": args.per_device_train_batch_size,
            "grad_accum": args.gradient_accumulation_steps,
            "lr": args.learning_rate,
            "lora_r": sec.get("lora_r", 8),
            "lora_alpha": sec.get("lora_alpha", 16),
            "max_length": args.max_length,
            "trainer": "trl.SFTTrainer",
        },
        "metadata": run_metadata(cfg),
    }
    write_json(out_dir / "train_log.json", log)
    write_json(f"{cfg.get('out_dir', 'results')}/train_sft.json", log)
    return log


def build_from_log(cfg: dict[str, Any]) -> dict[str, Any]:
    path = REPO_ROOT / cfg.get("sft", {}).get("output_dir", "checkpoints/sft") / "train_log.json"
    import json

    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
