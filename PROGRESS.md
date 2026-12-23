# Progress

| Phase | Status |
| --- | --- |
| Fix CI | Done. `src/gwa/data/` is committed and CI is green |
| Fix the RL update | Done. The adapter trains, and a run without a learning signal fails |
| Make the tasks require planning | Done. Goals only; five of six families need three or more calls |
| Remove silent fallbacks | Done. Missing adapters and backends raise unless `--allow-fallback` is given |
| Scale the experiment on the GPU | Done. Qwen2.5-0.5B on an RTX 4090, 60 tasks x 3 seeds |
| Sparse against dense rewards | Done. Three seeds each, no difference found |
| Restructure the README | Done. "What I learned" is left to fill in |

GRPO did not improve on SFT with either reward. The first sparse runs were discarded and repeated, because training included an
end token the model had not sampled and KL reached 1e9.
