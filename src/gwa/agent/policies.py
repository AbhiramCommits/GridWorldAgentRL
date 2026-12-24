"""Policy backends: scripted oracle, Hugging Face, and optional vLLM.

vLLM is optional and imported lazily. A missing adapter, model or vLLM install is an
error unless ``allow_fallback`` is set.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..env.tasks import Task
from ..env.tools import ToolCall
from ..utils import REPO_ROOT
from .prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


@runtime_checkable
class Policy(Protocol):
    name: str

    def act(self, prompt: str) -> str:
        """Return one raw model turn for the given user-content prompt."""

    def bind_task(self, task: Task) -> None:
        """Optional hook so an oracle policy can inspect the task specification."""


# ---------------------------------------------------------------------------
# Scripted oracle / ceiling
# ---------------------------------------------------------------------------
class ScriptedPolicy:
    """Hand-coded solver: the ceiling, and the source of SFT demonstrations.

    It makes the lookups a real agent needs, in order, so every id and code it uses has
    already appeared in an observation. It takes those values from the task specification
    instead of parsing them. It reacts to a locked ticket by claiming it and retrying.
    """

    name = "scripted"
    loaded_from = "scripted solver (no model)"

    def __init__(self) -> None:
        self.task: Task | None = None
        self.queue: list[tuple[ToolCall, str]] = []
        self.last: tuple[ToolCall, str] | None = None
        self.recovery: str | None = None

    def bind_task(self, task: Task) -> None:
        self.task = task
        self.queue = self._build(task)
        self.last = None
        self.recovery = None

    def observe_tool_result(self, ok: bool, error: str | None) -> None:
        if ok or self.last is None or "locked" not in (error or ""):
            return
        claim = ToolCall("claim_ticket", {"ticket_id": self.last[0].args["ticket_id"]})
        self.queue[:0] = [(claim, "Claim the locked ticket."), self.last]
        self.recovery = "The ticket is locked, so claim it and then retry the change."

    def _build(self, task: Task) -> list[tuple[ToolCall, str]]:
        spec = task.spec
        family = task.family

        def search(**extra: str) -> tuple[ToolCall, str]:
            args = {"customer_id": spec["customer_id"], **extra}
            return ToolCall("search_tickets", args), "Search the customer's tickets."

        def read(ticket_id: str) -> tuple[ToolCall, str]:
            return ToolCall("get_ticket", {"ticket_id": ticket_id}), "Read the ticket's SLA."

        def remedy(category: str) -> tuple[ToolCall, str]:
            return (
                ToolCall("search_kb", {"query": category}),
                "Look up the remedy code for the category.",
            )

        def update(ticket_id: str, plan: str, **fields: str) -> tuple[ToolCall, str]:
            return ToolCall("update_ticket", {"ticket_id": ticket_id, **fields}), plan

        if family == "triage_and_route":
            target = spec["targets"][0]
            tid = target["ticket_id"]
            return [
                search(status="open"),
                read(tid),
                update(
                    tid, "Set the priority that the SLA calls for.",
                    priority=target["expected_priority"],
                ),
            ]
        if family == "resolve_with_kb":
            target = spec["targets"][0]
            return [
                search(status="open"),
                remedy(target["category"]),
                update(
                    target["ticket_id"], "Resolve the ticket with that code.",
                    status="resolved", remedy_code=target["remedy_code"],
                ),
            ]
        if family == "escalate_sla_breach":
            return [
                search(status="open"),
                *(read(tid) for tid in spec["candidates"]),
                *(
                    (
                        ToolCall("escalate_ticket", {"ticket_id": tid, "reason": "SLA breach"}),
                        "Escalate a ticket whose SLA is breached.",
                    )
                    for tid in spec["targets"]
                ),
            ]
        if family == "dedupe_duplicate_tickets":
            return [
                search(query="duplicate of"),
                remedy(spec["category"]),
                update(
                    spec["duplicate"], "Resolve only the duplicate with that code.",
                    status="resolved", remedy_code=spec["remedy_code"],
                ),
            ]
        if family == "bulk_status_sweep":
            return [
                search(status="open"),
                *(
                    update(tid, "Move an open ticket to pending.", status="pending")
                    for tid in spec["targets"]
                ),
            ]
        return []

    def act(self, prompt: str) -> str:
        if self.task is None:
            return "FINISH: No task was bound to the scripted policy."
        if self.task.family == "refuse_impossible_request":
            return "FINISH: I cannot do this because it is against policy, so I decline the request."
        if not self.queue:
            return "FINISH: All requested ticket updates are complete."

        steps = list(dict.fromkeys(plan for _, plan in self.queue))
        if self.recovery:
            steps.insert(0, self.recovery)
            self.recovery = None
        self.last = self.queue.pop(0)
        plan_lines = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(steps[:4]))
        payload = json.dumps(self.last[0].to_dict(), ensure_ascii=True)
        return f"PLAN:\n{plan_lines}\nACTION: {payload}"


# ---------------------------------------------------------------------------
# Hugging Face backend
# ---------------------------------------------------------------------------
class HFPolicy:
    """Transformers generation policy with an optional PEFT LoRA adapter."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | Path | None = None,
        *,
        name: str = "hf",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
        device: str = "cpu",
        fallback_id: str = "sshleifer/tiny-gpt2",
        local_tiny_if_unavailable: bool = True,
        local_tiny_dir: str = "assets/tiny_model",
        allow_fallback: bool = False,
        dtype: str = "float32",
    ):
        self.name = name
        self.dtype = dtype
        self.allow_fallback = allow_fallback
        self.model_id = model_id
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.device = device
        self.fallback_id = fallback_id
        self.local_tiny_if_unavailable = local_tiny_if_unavailable
        self.local_tiny_dir = Path(local_tiny_dir)
        if not self.local_tiny_dir.is_absolute():
            self.local_tiny_dir = REPO_ROOT / self.local_tiny_dir
        self.tokenizer = None
        self.model = None
        self.loaded_from: str | None = None
        # (prompt ids, sampled ids) of each row of the last ``act_batch`` call.
        self.last_samples: list[tuple[list[int], list[int]]] = []

    # -- loading -------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        candidates = [self.model_id]
        if self.allow_fallback:
            candidates.append(self.fallback_id)
        errors: list[str] = []
        for candidate in candidates:
            try:
                tokenizer = AutoTokenizer.from_pretrained(candidate)
                model = AutoModelForCausalLM.from_pretrained(
                    candidate, dtype=getattr(torch, self.dtype)
                )
                self.tokenizer, self.model, self.loaded_from = tokenizer, model, candidate
                break
            except Exception as exc:  # network or architecture failure
                errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
                logger.warning("could not load %s (%s)", candidate, exc)
        if self.model is None:
            if not (self.allow_fallback and self.local_tiny_if_unavailable):
                raise RuntimeError(
                    "could not load the model (pass --allow-fallback to substitute a tiny one): "
                    + " | ".join(errors)
                )
            logger.warning("building a local randomly-initialized tiny GPT-2 model")
            self.tokenizer, self.model = _build_local_tiny_model(self.local_tiny_dir)
            self.loaded_from = str(self.local_tiny_dir)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model.to(self.device)
        self.model.eval()

        if self.adapter_path:
            adapter = Path(self.adapter_path)
            if not adapter.is_absolute():
                adapter = REPO_ROOT / adapter
            if adapter.exists():
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(self.model, str(adapter))
                self.model.eval()
                self.loaded_from = f"{self.loaded_from}+{adapter}"
            elif self.allow_fallback:
                logger.warning(
                    "adapter %s not found for policy %s; using the base model instead",
                    adapter,
                    self.name,
                )
            else:
                raise FileNotFoundError(
                    f"adapter {adapter} not found for policy {self.name!r}; train it first, or "
                    "pass --allow-fallback to use the base model"
                )

    # -- generation ----------------------------------------------------
    def _render(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"{SYSTEM_PROMPT}\n\nUSER:\n{prompt}\n\nASSISTANT:\n"

    def act(self, prompt: str) -> str:
        return self.act_batch([prompt])[0]

    def act_batch(self, prompts: list[str]) -> list[str]:
        """One response per prompt, generated together."""
        self._ensure_loaded()
        self.last_samples = []
        import torch
        from transformers import StoppingCriteriaList

        try:
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(
                [self._render(prompt) for prompt in prompts],
                return_tensors="pt",
                add_special_tokens=False,
                padding=True,
            )
            ids = inputs["input_ids"].to(self.device)
            do_sample = self.temperature > 0
            gen_kwargs: dict[str, Any] = {
                "attention_mask": inputs["attention_mask"].to(self.device),
                "max_new_tokens": self.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "repetition_penalty": self.repetition_penalty,
                "stopping_criteria": StoppingCriteriaList(
                    [_StopCriteria(self.tokenizer, ids.shape[1])]
                ),
            }
            if do_sample:
                gen_kwargs.update(temperature=self.temperature, top_p=self.top_p)
            with torch.inference_mode():
                output = self.model.generate(input_ids=ids, **gen_kwargs)
            generated = output[:, ids.shape[1] :]
            self.last_samples = [
                (row[mask.bool()].tolist(), _sampled_ids(self.tokenizer, new.tolist()))
                for row, mask, new in zip(
                    inputs["input_ids"], inputs["attention_mask"], generated, strict=True
                )
            ]
            texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            return [text.strip() for text in texts]
        except Exception as exc:
            if not self.allow_fallback:
                raise
            logger.warning("generation failed: %s", exc)
            return [""] * len(prompts)

    def bind_task(self, task: Task) -> None:
        return None


def _build_local_tiny_model(directory: Path):
    """Build a tiny GPT-2 + a local WordLevel tokenizer with no network access."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    directory.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = directory.parent / "tiny_tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    corpus = [
        "PLAN: ACTION: FINISH: search_tickets get_ticket search_kb update_ticket "
        "escalate_ticket reply_customer ticket customer status priority resolved open "
        "pending escalated billing technical account shipping refund remedy_code "
        "SLA breach duplicate summary policy cannot unable",
        "1. Look up the ticket. 2. Update its priority. 3. Resolve with the KB remedy.",
        "The quick brown fox jumps over the lazy dog. Enterprise support CRM sandbox.",
    ]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(
        corpus,
        trainer=trainers.WordLevelTrainer(
            vocab_size=320, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"]
        ),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<eos>",
    )
    fast.save_pretrained(tokenizer_dir)

    config = GPT2Config(
        n_layer=4,
        n_head=4,
        n_embd=128,
        n_positions=1024,
        vocab_size=len(fast),
        bos_token_id=fast.bos_token_id,
        eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id,
    )
    model = GPT2LMHeadModel(config)
    model.save_pretrained(directory)
    fast.save_pretrained(directory)
    logger.info("saved local tiny model to %s and tokenizer to %s", directory, tokenizer_dir)
    return fast, model


class _StopCriteria:
    """Stop each row after a complete ACTION object or a finished FINISH line."""

    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        # Only a closing brace or a newline can complete a turn, so decode the whole
        # turn just for the rows whose last token has one.
        last = self.tokenizer.batch_decode(input_ids[:, -1:])
        done = [
            ("}" in token or "\n" in token)
            and _turn_complete(
                self.tokenizer.decode(row[self.prompt_len :], skip_special_tokens=True)
            )
            for token, row in zip(last, input_ids, strict=True)
        ]
        return torch.tensor(done, device=input_ids.device)


def _sampled_ids(tokenizer, row: list[int]) -> list[int]:
    """The tokens the model sampled: the row without the padding after its end.

    The end-of-text token is kept only if the model produced it. A row stopped by
    ``_StopCriteria`` or by the token limit has none, and must not be given one:
    training on a token the policy never chose makes the KL estimate explode.
    """
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    end = next((i for i, token in enumerate(row) if token in (eos, pad)), len(row))
    if end == len(row) or row[end] != eos:
        return row[:end]
    if eos == pad and _turn_complete(tokenizer.decode(row[:end], skip_special_tokens=True)):
        return row[:end]  # stopped by the criterion, then padded
    return row[: end + 1]


def _turn_complete(text: str) -> bool:
    _, action, call = text.partition("ACTION:")
    if action:
        return _balanced(call)
    _, finish, summary = text.partition("FINISH:")
    return bool(finish) and "\n" in summary.lstrip()


def _balanced(text: str) -> bool:
    depth = 0
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


# ---------------------------------------------------------------------------
# Optional vLLM backend
# ---------------------------------------------------------------------------
class VLLMPolicy:
    """vLLM generation. Falls back to HFPolicy only when ``allow_fallback`` is set."""

    def __init__(self, model_id: str, adapter_path: str | Path | None = None, **kwargs: Any):
        self.name = kwargs.pop("name", "vllm")
        self.fallback: HFPolicy | None = None
        allow_fallback = bool(kwargs.get("allow_fallback", False))
        if adapter_path and not (REPO_ROOT / adapter_path).exists() and not allow_fallback:
            raise FileNotFoundError(
                f"adapter {adapter_path} not found for policy {self.name!r}; train it first, or "
                "pass --allow-fallback to use the base model"
            )
        try:
            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
            from vllm import LLM, SamplingParams  # noqa: F401

            self._LLM = LLM
            self._SamplingParams = SamplingParams
            lora_kwargs = {}
            self.lora_request = None
            self.loaded_from = model_id
            adapter = REPO_ROOT / adapter_path if adapter_path else None
            if adapter is not None and adapter.exists():
                from vllm.lora.request import LoRARequest

                rank = int(json.loads((adapter / "adapter_config.json").read_text())["r"])
                lora_kwargs = {"enable_lora": True, "max_lora_rank": max(8, rank)}
                self.lora_request = LoRARequest(self.name, 1, str(adapter))
                self.loaded_from = f"{model_id}+{adapter}"
            self.llm = LLM(model=model_id, **lora_kwargs)
            self.tokenizer = self.llm.get_tokenizer()
            self.adapter_path = str(adapter_path) if adapter_path else None
            self.max_new_tokens = kwargs.get("max_new_tokens", 64)
            self.temperature = kwargs.get("temperature", 0.0)
            self.top_p = kwargs.get("top_p", 0.95)
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"vLLM was requested but is unavailable ({exc}); use --backend hf, or pass "
                    "--allow-fallback"
                ) from exc
            logger.warning("vLLM requested but unavailable (%s); using HFPolicy", exc)
            self.fallback = HFPolicy(model_id, adapter_path, name=self.name, **kwargs)
            self.loaded_from = None

    def bind_task(self, task: Task) -> None:
        if self.fallback:
            self.fallback.bind_task(task)

    def act(self, prompt: str) -> str:
        return self.act_batch([prompt])[0]

    def act_batch(self, prompts: list[str]) -> list[str]:
        if self.fallback is not None:
            return self.fallback.act_batch(prompts)
        texts = [
            self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        params = self._SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        outputs = self.llm.generate(
            texts, params, use_tqdm=False, lora_request=self.lora_request
        )
        return [output.outputs[0].text.strip() for output in outputs]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def policy_adapter_path(name: str, cfg: dict[str, Any]) -> str | None:
    mapping = {
        "sft": cfg.get("sft", {}).get("output_dir", "checkpoints/sft"),
        "dpo": cfg.get("dpo", {}).get("output_dir", "checkpoints/dpo"),
        "rl_sparse": cfg.get("rl", {}).get("output_dir_sparse", "checkpoints/rl_sparse"),
        "rl_dense": cfg.get("rl", {}).get("output_dir_dense", "checkpoints/rl_dense"),
    }
    if name in mapping:
        return mapping[name]
    # rl_dense_s1 is the run of RL/dense trained with --tag s1.
    base, _, tag = name.rpartition("_")
    return f"{mapping[base]}_{tag}" if base.startswith("rl_") and base in mapping else None


def build_policy(
    name: str,
    cfg: dict[str, Any],
    backend: str = "hf",
    task: Task | None = None,
    adapter_path: str | Path | None = None,
    temperature: float | None = None,
) -> Policy:
    """Construct a policy by name, resolving adapters from the config."""
    model_cfg = cfg.get("model", {})
    if name == "scripted":
        policy = ScriptedPolicy()
    else:
        adapter = adapter_path or policy_adapter_path(name, cfg)
        kwargs = dict(
            name=name,
            max_new_tokens=int(model_cfg.get("max_new_tokens", 64)),
            temperature=float(
                model_cfg.get("temperature", 0.0) if temperature is None else temperature
            ),
            top_p=float(model_cfg.get("top_p", 0.95)),
            repetition_penalty=float(model_cfg.get("repetition_penalty", 1.05)),
            device=str(model_cfg.get("device", "cpu")),
            fallback_id=str(model_cfg.get("fallback_id", "sshleifer/tiny-gpt2")),
            local_tiny_if_unavailable=bool(model_cfg.get("local_tiny_if_unavailable", True)),
            local_tiny_dir=str(model_cfg.get("local_tiny_dir", "assets/tiny_model")),
            allow_fallback=bool(cfg.get("allow_fallback", False)),
            dtype=str(model_cfg.get("dtype", "float32")),
        )
        model_id = str(model_cfg.get("id", "HuggingFaceTB/SmolLM2-135M-Instruct"))
        if backend == "vllm":
            policy = VLLMPolicy(model_id, adapter, **kwargs)
        else:
            if backend not in ("hf", "base"):
                logger.warning("unknown backend %r; using hf", backend)
            policy = HFPolicy(model_id, adapter, **kwargs)
    if task is not None:
        policy.bind_task(task)
    return policy
