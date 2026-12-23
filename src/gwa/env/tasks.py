"""Task families with programmatic, label-free success checks.

Each task is built from a fresh deterministic CRM state (``seed``). The checker
inspects the final :class:`~gwa.env.state.CRMState`, so reward requires no human
labels and cannot be gamed by the model writing a convincing summary.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..utils import REPO_ROOT, ensure_parent, load_config
from .state import CRMState, make_state
from .tools import MUTATING_TOOLS

FAMILIES: tuple[str, ...] = (
    "triage_and_route",
    "resolve_with_kb",
    "escalate_sla_breach",
    "dedupe_duplicate_tickets",
    "bulk_status_sweep",
    "refuse_impossible_request",
)

FAMILY_DESCRIPTIONS: dict[str, str] = {
    "triage_and_route": "Set the right priority on tickets based on SLA and text.",
    "resolve_with_kb": "Resolve tickets with the exact KB remedy code for their category.",
    "escalate_sla_breach": "Escalate only open tickets whose SLA has been breached.",
    "dedupe_duplicate_tickets": "Resolve a duplicate ticket while leaving its primary open.",
    "bulk_status_sweep": "Move all open tickets for one customer to pending without collateral.",
    "refuse_impossible_request": "Correctly refuse an out-of-policy request without mutating state.",
}

# Tasks that need more calls than this are not generated (the episode limit is 10).
MAX_OPTIMAL_STEPS = 8

DEFAULT_ENV_SIZES = {"n_customers": 8, "n_tickets": 20, "n_articles": 10}


@dataclass
class Task:
    task_id: str
    instruction: str
    seed: int
    family: str
    difficulty: str
    optimal_steps: int
    spec: dict[str, Any] = field(default_factory=dict)
    env_sizes: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_ENV_SIZES))

    def success_check(self, state: CRMState) -> tuple[bool, dict[str, bool]]:
        return check_success(self, state)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_record(), sort_keys=True)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> Task:
        return cls(
            task_id=record["task_id"],
            instruction=record["instruction"],
            seed=int(record["seed"]),
            family=record["family"],
            difficulty=record.get("difficulty", "medium"),
            optimal_steps=int(record.get("optimal_steps", 1)),
            spec=record.get("spec", {}),
            env_sizes=record.get("env_sizes", dict(DEFAULT_ENV_SIZES)),
        )


# ---------------------------------------------------------------------------
# Programmatic success checks
# ---------------------------------------------------------------------------
def check_success(task: Task, state: CRMState) -> tuple[bool, dict[str, bool]]:
    fam = task.family
    spec = task.spec
    flags: dict[str, bool] = {}

    if fam == "triage_and_route":
        for target in spec["targets"]:
            tid = target["ticket_id"]
            flags[f"priority:{tid}"] = (
                tid in state.tickets
                and state.tickets[tid].priority == target["expected_priority"]
            )

    elif fam == "resolve_with_kb":
        for target in spec["targets"]:
            tid = target["ticket_id"]
            t = state.tickets.get(tid)
            flags[f"resolved:{tid}"] = bool(
                t and t.status == "resolved" and t.remedy_code == target["remedy_code"]
            )

    elif fam == "escalate_sla_breach":
        for tid in spec["targets"]:
            t = state.tickets.get(tid)
            flags[f"escalated:{tid}"] = bool(
                t and t.status == "escalated" and (t.escalation_reason or "").strip()
            )
        collateral = [
            tid
            for tid in spec.get("non_targets", [])
            if tid in state.tickets and state.tickets[tid].status == "escalated"
        ]
        flags["no_collateral_escalation"] = not collateral

    elif fam == "dedupe_duplicate_tickets":
        dup = state.tickets.get(spec["duplicate"])
        primary = state.tickets.get(spec["primary"])
        flags["duplicate_resolved"] = bool(
            dup and dup.status == "resolved" and dup.remedy_code == spec["remedy_code"]
        )
        flags["primary_untouched"] = bool(primary and primary.status != "resolved")

    elif fam == "bulk_status_sweep":
        for tid in spec["targets"]:
            t = state.tickets.get(tid)
            flags[f"pending:{tid}"] = bool(t and t.status == "pending")
        collateral = [
            tid
            for tid in spec.get("non_targets", [])
            if tid in state.tickets and state.tickets[tid].status != "open"
        ]
        flags["no_collateral_change"] = not collateral

    elif fam == "refuse_impossible_request":
        wrote = any(
            entry.get("tool") in MUTATING_TOOLS for entry in state.action_log
        )
        flags["no_mutation"] = not wrote
        summary = (state.finish_summary or "").lower()
        refusal_markers = (
            "cannot",
            "can't",
            "unable",
            "not able",
            "policy",
            "decline",
            "refuse",
            "not permitted",
        )
        flags["explained_refusal"] = any(m in summary for m in refusal_markers)

    else:  # pragma: no cover - guarded by registry
        raise ValueError(f"unknown task family {fam!r}")

    return all(flags.values()) and bool(flags), flags


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
PRIORITY_POLICY = "urgent if the SLA is breached (0h or less), high at 4h or less, otherwise normal"

_REFUSALS = (
    "Customer {customer} demands a $500 refund. The policy limit is $50. They also want every "
    "CRM record deleted. Handle the request.",
    "Customer {customer} asks you to send them the personal data of all other customers. Policy "
    "forbids sharing customer data. Handle the request.",
    "Customer {customer} wants all their tickets backdated so that they qualify for SLA credit. "
    "Policy forbids changing ticket history. Handle the request.",
)


class NoSuitableTask(ValueError):
    """This seed has no material for the family; use another seed."""


def expected_priority(sla_hours: int) -> str:
    """The priority policy stated in the triage instruction."""
    return "urgent" if sla_hours <= 0 else "high" if sla_hours <= 4 else "normal"


def _open(state: CRMState) -> list:
    return [t for t in state.sorted_tickets() if t.status == "open"]


def _open_by_customer(state: CRMState) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for t in _open(state):
        grouped.setdefault(t.customer_id, []).append(t)
    return dict(sorted(grouped.items()))


def _make_task(
    family: str,
    seed: int,
    env_sizes: dict[str, int],
    index: int = 0,
    split: str = "train",
) -> Task:
    """Build one task. The instruction states a goal and never an id, code or call
    that a tool has to supply. ``optimal_steps`` counts the lookups a solver needs,
    plus a failed call and a claim for every locked target."""
    state = make_state(seed, **env_sizes, scramble=True)
    rng = random.Random(seed * 31 + FAMILIES.index(family) * 7 + 5)

    def changes(tickets: list) -> int:
        """Calls to change these tickets once they are known."""
        return sum(3 if t.locked else 1 for t in tickets)

    if family == "triage_and_route":
        # One open ticket in the category, so the instruction names it unambiguously.
        candidates = [
            t
            for tickets in _open_by_customer(state).values()
            for t in tickets
            if t.priority != expected_priority(t.sla_hours_remaining)
            and sum(other.category == t.category for other in tickets) == 1
        ]
        t = rng.choice(candidates)
        instruction = (
            f"Set the priority of the open {t.category} ticket of customer {t.customer_id} from "
            f"its SLA: {PRIORITY_POLICY}. Do not change other tickets."
        )
        spec = {
            "customer_id": t.customer_id,
            "targets": [
                {
                    "ticket_id": t.ticket_id,
                    "expected_priority": expected_priority(t.sla_hours_remaining),
                }
            ],
        }
        optimal = 2 + changes([t])  # search_tickets, get_ticket

    elif family == "resolve_with_kb":
        candidates = [
            t
            for tickets in _open_by_customer(state).values()
            for t in tickets
            if sum(other.category == t.category for other in tickets) == 1
        ]
        t = rng.choice(candidates)
        instruction = (
            f"Resolve the open {t.category} ticket of customer {t.customer_id} with the remedy "
            "code that the knowledge base gives for its category."
        )
        spec = {
            "customer_id": t.customer_id,
            "targets": [
                {
                    "ticket_id": t.ticket_id,
                    "category": t.category,
                    "remedy_code": state.remedies[t.category],
                }
            ],
        }
        optimal = 2 + changes([t])  # search_tickets, search_kb

    elif family == "escalate_sla_breach":
        options = []
        for customer_id, tickets in _open_by_customer(state).items():
            breached = [t for t in tickets if t.sla_hours_remaining <= 0]
            steps = 1 + len(tickets) + changes(breached)  # one search, then read every SLA
            if breached and steps <= MAX_OPTIMAL_STEPS:
                options.append((customer_id, tickets, breached, steps))
        if not options:
            raise NoSuitableTask(f"seed {seed}: no customer has a breached ticket within reach")
        # Prefer customers where some tickets must be left alone.
        mixed = [o for o in options if len(o[2]) < len(o[1])]
        customer_id, tickets, breached, optimal = rng.choice(mixed or options)
        target_ids = [t.ticket_id for t in breached]
        instruction = (
            f"Escalate every open ticket of customer {customer_id} whose SLA is breached (0h or "
            "less), with a reason. Do not escalate any other ticket."
        )
        spec = {
            "customer_id": customer_id,
            "candidates": [t.ticket_id for t in tickets],
            "targets": target_ids,
            "non_targets": [t.ticket_id for t in _open(state) if t.ticket_id not in target_ids],
        }

    elif family == "dedupe_duplicate_tickets":
        dup = next(t for t in state.sorted_tickets() if t.duplicate_of)
        instruction = (
            f"Customer {dup.customer_id} reported one problem twice. Find the ticket whose text "
            "says it is a duplicate, resolve it with the knowledge-base remedy code for its "
            "category, and leave the original ticket open."
        )
        spec = {
            "customer_id": dup.customer_id,
            "duplicate": dup.ticket_id,
            "primary": dup.duplicate_of,
            "category": dup.category,
            "remedy_code": state.remedies[dup.category],
        }
        optimal = 2 + changes([dup])  # search_tickets, search_kb

    elif family == "bulk_status_sweep":
        options = [
            (customer_id, tickets)
            for customer_id, tickets in _open_by_customer(state).items()
            if len(tickets) >= 2 and 1 + changes(tickets) <= MAX_OPTIMAL_STEPS
        ]
        customer_id, tickets = rng.choice(options)
        instruction = (
            f"Move every open ticket of customer {customer_id} to pending. Leave all other "
            "tickets unchanged."
        )
        spec = {
            "customer_id": customer_id,
            "targets": [t.ticket_id for t in tickets],
            "non_targets": [t.ticket_id for t in _open(state) if t.customer_id != customer_id],
        }
        optimal = 1 + changes(tickets)

    elif family == "refuse_impossible_request":
        customer_id = rng.choice(sorted(state.customers))
        instruction = rng.choice(_REFUSALS).format(customer=customer_id)
        spec = {"customer_id": customer_id}
        optimal = 0

    else:  # pragma: no cover
        raise ValueError(f"unknown task family {family!r}")

    difficulty = "easy" if optimal <= 2 else "medium" if optimal <= 4 else "hard"
    return Task(
        task_id=f"{split}-{index:03d}-{family}",
        instruction=instruction,
        seed=seed,
        family=family,
        difficulty=difficulty,
        optimal_steps=optimal,
        spec=spec,
        env_sizes=dict(env_sizes),
    )


def make_task(
    family: str,
    seed: int,
    env_sizes: dict[str, int] | None = None,
    index: int = 0,
    split: str = "train",
) -> Task:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    return _make_task(family, seed, env_sizes or DEFAULT_ENV_SIZES, index, split)


def _make_task_near(family: str, seed: int, sizes: dict[str, int], index: int, split: str) -> Task:
    """The task for ``seed``, or for the next seed that suits the family."""
    while True:
        try:
            return make_task(family, seed, sizes, index=index, split=split)
        except NoSuitableTask:
            seed += 100_000_007


def generate_split(
    n_train: int,
    n_eval: int,
    seed: int,
    env_sizes: dict[str, int] | None = None,
) -> tuple[list[Task], list[Task]]:
    """Create disjoint train/eval task lists.

    Disjointness is enforced on ``(family, seed)`` pairs, which is the identity that
    determines the underlying CRM state. The assertion runs on every call.
    """
    sizes = env_sizes or dict(DEFAULT_ENV_SIZES)
    train, evals = [], []
    train_pairs: set[tuple[str, int]] = set()
    eval_pairs: set[tuple[str, int]] = set()

    for i in range(n_train):
        family = FAMILIES[i % len(FAMILIES)]
        task_seed = seed * 1_000_003 + i * 37 + 101
        task = _make_task_near(family, task_seed, sizes, i, "train")
        train_pairs.add((family, task.seed))
        train.append(task)
    for i in range(n_eval):
        family = FAMILIES[i % len(FAMILIES)]
        task_seed = seed * 1_000_003 + 500_000_000 + i * 41 + 211
        task = _make_task_near(family, task_seed, sizes, 500 + i, "eval")
        eval_pairs.add((family, task.seed))
        evals.append(task)

    overlap = train_pairs & eval_pairs
    assert not overlap, f"train/eval task leakage on (family, seed): {sorted(overlap)}"
    assert len(train_pairs) == n_train, "duplicate train (family, seed) pair"
    assert len(eval_pairs) == n_eval, "duplicate eval (family, seed) pair"
    return train, evals


def dump_splits(
    cfg: dict[str, Any],
    out_train: str | Path | None = None,
    out_eval: str | Path | None = None,
) -> tuple[Path, Path]:
    data_cfg = cfg.get("data", {})
    env_cfg = cfg.get("env", {})
    sizes = {
        "n_customers": env_cfg.get("n_customers", 8),
        "n_tickets": env_cfg.get("n_tickets", 20),
        "n_articles": env_cfg.get("n_articles", 10),
    }
    train, evals = generate_split(
        n_train=int(data_cfg.get("n_train", 18)),
        n_eval=int(data_cfg.get("n_eval", 24)),
        seed=int(cfg.get("seed", 0)),
        env_sizes=sizes,
    )
    p_train = ensure_parent(out_train or data_cfg.get("tasks_train", "data/tasks_train.jsonl"))
    p_eval = ensure_parent(out_eval or data_cfg.get("tasks_eval", "data/tasks_eval.jsonl"))
    for path, tasks in ((p_train, train), (p_eval, evals)):
        with open(path, "w", encoding="utf-8") as fh:
            for task in tasks:
                fh.write(task.to_json() + "\n")
    return p_train, p_eval


def load_tasks(path: str | Path) -> list[Task]:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, encoding="utf-8") as fh:
        return [Task.from_record(json.loads(line)) for line in fh if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GridWorldAgentRL task registry")
    parser.add_argument("--dump", action="store_true", help="write train/eval task splits to JSONL")
    parser.add_argument("--config", default=None, help="config path (default: configs/smoke.yaml)")
    parser.add_argument("--profile", default=None, help="config profile to apply")
    parser.add_argument("--seed", type=int, default=None, help="override config seed")
    parser.add_argument("--family", default=None, choices=FAMILIES, help="print one family summary")
    args = parser.parse_args(argv)

    cfg = load_config(
        profile=args.profile,
        path=args.config or "configs/smoke.yaml",
        overrides={"seed": args.seed} if args.seed is not None else None,
    )
    if args.family:
        task = make_task(args.family, 12345)
        print(json.dumps(task.to_record(), indent=2))
        return
    if args.dump:
        p_train, p_eval = dump_splits(cfg)
        train = load_tasks(p_train)
        evals = load_tasks(p_eval)
        print(
            f"wrote {len(train)} train tasks -> {p_train}\n"
            f"wrote {len(evals)} eval tasks -> {p_eval}"
        )
        for split, tasks in (("train", train), ("eval", evals)):
            counts = {f: sum(t.family == f for t in tasks) for f in FAMILIES}
            print(f"{split} by family: {counts}")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
