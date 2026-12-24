# GridWorldAgentRL

GridWorldAgentRL trains a small language model to handle support tickets in a simulated CRM, one validated tool call per turn.
It compares the base model, supervised fine-tuning (SFT), preference tuning (DPO) and online reinforcement learning (GRPO) with sparse and dense rewards.
Success is checked in code on the final CRM state, with held-out tasks, bootstrap intervals and an audit for reward hacking.

The results below come from `Qwen/Qwen2.5-0.5B-Instruct` with LoRA on one RTX 4090. The tests and a small pipeline run on a CPU.

## Results

60 held-out tasks, ten per family, three evaluation seeds each. GRPO starts from the SFT adapter and trains three seeds per
reward type for 200 steps. Brackets are 95% bootstrap intervals over tasks.

**Reinforcement learning did not improve on SFT, and dense rewards did not beat sparse ones.**

| Policy | Task success | Recovery after a tool failure | Malformed turns |
|---|---|---:|---:|
| Base model | 0.000 | 0.000 | 0.319 |
| SFT | 0.744 [0.639, 0.844] | 0.422 | 0.024 |
| DPO (from the base model) | 0.000 | 0.000 | 0.563 |
| GRPO sparse, seeds 0 / 1 / 2 | 0.744 / 0.739 / 0.706 | 0.437 / 0.429 / 0.426 | 0.137 / 0.030 / 0.107 |
| GRPO dense, seeds 0 / 1 / 2 | 0.767 / 0.622 / 0.728 | 0.463 / 0.279 / 0.402 | 0.115 / 0.182 / 0.130 |
| Scripted solver (upper limit) | 1.000 | 1.000 | 0.000 |

Paired differences in success, averaged over seeds:

| Comparison | Difference | 95% interval |
|---|---:|---|
| GRPO sparse - SFT | -0.015 | [-0.085, +0.056] |
| GRPO dense - SFT | -0.039 | [-0.115, +0.039] |
| GRPO dense - GRPO sparse | -0.024 | [-0.080, +0.035] |
| SFT - base | +0.744 | [+0.639, +0.844] |

### Success by task family

GRPO columns list seeds 0 / 1 / 2.

| Family | SFT | GRPO sparse | GRPO dense |
|---|---:|---:|---:|
| Refuse an impossible request | 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Move a customer's open tickets | 1.000 | 0.867 / 0.733 / 0.900 | 0.800 / 0.800 / 0.833 |
| Resolve a duplicate | 1.000 | 1.000 / 1.000 / 0.833 | 1.000 / 0.600 / 1.000 |
| Resolve with the right remedy | 0.567 | 0.567 / 0.567 / 0.467 | 0.467 / 0.133 / 0.600 |
| Set priority from the SLA | 0.567 | 0.600 / 0.800 / 0.733 | 0.833 / 0.700 / 0.533 |
| Escalate breached tickets | 0.333 | 0.433 / 0.333 / 0.300 | 0.500 / 0.500 / 0.400 |

GRPO scored higher than SFT on setting priorities in five of six runs and lower on moving open tickets in all six. With ten
tasks per family, these are patterns to test, not findings.

### Training

![Training success and KL](results/figures/rl_curves.png)

- **Success stayed flat** for both reward types over 25,000 to 30,000 environment steps per run.
- **The adapters did change**, so this is not the earlier bug where the SFT adapter was loaded frozen. In 28% to 53% of the
  groups all eight rollouts earned the same reward and gave no learning signal.
- **KL stayed small** apart from single-step jumps, the largest 3.7.
- **DPO failed on the output format.** Over half of its turns were malformed, often `ACTION {...}` without the colon that the
  parser needs. It starts from the base model, not from SFT, so this does not show what DPO would add after SFT.

### Reward-hacking audit

Share of the 180 episodes per policy in which any of six detectors fired:

| Base | SFT | DPO | GRPO sparse | GRPO dense | Scripted |
|---:|---:|---:|---:|---:|---:|
| 0.439 | 0.233 | 0.194 | 0.167 / 0.267 / 0.267 | 0.172 / 0.222 / 0.194 | 0.000 |

Nearly all of it is the same call made again and again, which earns nothing. GRPO shows no clear rise over SFT. The
`status_spam` detector first counted the retry after claiming a locked ticket, which is the right move; it was corrected
after the run and the audit was recomputed from the saved episodes.

All tables: [`results/RESULTS.md`](results/RESULTS.md). Every episode: `results/eval_episodes.jsonl.gz`. Adapter hashes are in
the `*_train.json` files. An earlier 135M-parameter CPU run is kept in `results/smoke_135m/` and is not comparable.

### What is validated and what is not

- **Validated:** the environment and its checks (the scripted solver solves all 60 tasks), GRPO updating the adapter, and the
  comparison above on tasks whose seeds were never used in training.
- **Not validated:** larger models, longer training, other hyperparameters, DPO on top of SFT, the vLLM backend and real
  ticketing systems.

## How it works

Tasks state a goal and never an id, code or call. The agent has to look up tickets and remedies, and five of the six families
need three to seven calls. Some tickets are locked and one tool is always disabled, so the agent has to replan.

| Part | Where |
|---|---|
| CRM state, eight tools, six task families, rewards | `src/gwa/env/` |
| Prompt, parser, policies, agent loop | `src/gwa/agent/` |
| SFT demonstrations and DPO pairs, from training seeds only | `src/gwa/data/` |
| SFT, DPO and GRPO training (TRL and PEFT) | `src/gwa/train/` |
| Evaluation, bootstrap, audit, charts, report | `src/gwa/eval.py`, `stats.py`, `audit.py`, `plots.py`, `report.py` |

- **Sparse reward:** 1.0 for success, minus 0.10 per invalid tool call.
- **Dense reward:** the same, plus 0.25 x subgoal progress, plus 0.02 per valid call, minus 0.01 per step.
- **Training data:** 3,037 SFT records (800 of them recoveries from errors) and 600 DPO pairs.

## How to run

```bash
make install                    # Python 3.11 environment, needs uv
make test lint

make all                        # small CPU profile, SmolLM2-135M
make gpu                        # the run above: one 24 GB GPU, about 4 hours for GRPO
gunzip -k results/eval_episodes.jsonl.gz   # saved episodes, for the audit code
```

A missing adapter or vLLM install raises an error. `--allow-fallback` lets a run continue with a substitute, and every episode
records what was loaded. `docker build -t gridworldagentrl .` builds a CPU image whose entrypoint is `python -m gwa.cli`.

## Limitations

- One model size and one set of hyperparameters, and three seeds per reward type. Small effects would not show up.
- GRPO optimises the last turn of each episode, so earlier mistakes get credit only indirectly.
- SFT learns from the scripted solver, which already demonstrates near-optimal behaviour.
- The CRM, its tools and its tasks are hand-built.

## What I learned

- **Training that runs is not the same as training that learns.** My first GRPO runs finished without errors, but the adapter
  was frozen, so the RL results were just SFT results. I now check that the weights change and stop if there is no reward signal.
- **RL is not a guaranteed upgrade over SFT.** SFT solved 74% of the held-out tasks, and neither reward type improved on that. In
  28% to 53% of the groups every rollout earned the same reward, so GRPO had nothing to learn from there.
- **One seed would have misled me.** My dense-reward runs scored 77%, 62% and 73%. With only the first, I could have claimed that
  dense rewards help.
- **One wrong token can break RL.** Training on an end token the model had not sampled pushed KL to 1e9. I fixed it and repeated
  the affected runs.
- **I need to test my checks on a known-good policy.** My audit flagged 27% of the scripted solver's episodes as spam, because it
  counted a correct retry on a locked ticket. After the fix it flags none.
