## Current run

Time from the start of the launch cell to readiness: 526.4 s.
Public accuracy: 75.00% over 300 tasks.

| Scenario | GPU 0 mean | GPU 1 mean |
|---|---:|---:|
| S1 | 100.0% | 100.0% |
| S2 | 100.0% | 100.0% |
| S3 | 99.9% | 99.8% |
| S4 | 98.7% | 98.7% |

GPU samples cover each scenario until completion or the end of its window, whichever comes first.

### Official score against the public reference

```text
     requests   good  good/min  errors   TTFT p50/p95, s   TPOT p50/p95, ms  E2E p50, s
S1        282    250     62.50       0     0.56/2.85           111/121             29.3
S2         64     35      3.50       0   153.79/288.62         712/738            185.6
S3         26     25      5.00       0     0.25/0.34            22/24              11.6
S4        141    127     63.50       0     0.47/1.00           136/156             35.0
S1: 62.50 good/min vs 54.50 for the baseline -> x1.15
S2: 3.50 good/min vs 3.30 for the baseline -> x1.06
S3: 5.00 good/min vs 2.20 for the baseline -> x2.27
S4: 63.50 good/min vs 55.00 for the baseline -> x1.15
errors E = 0.0%; quality: 75.0% vs 75.3% for the baseline -> passes
SCORE: +29.1 (pass threshold +20)
```

### Launch command

```text
vllm serve /tmp/models/e131f54dea2ba1f99bbee218f75548ed00646cb9 --host 127.0.0.1 --port 8000 --served-model-name qwen3-8b --dtype half --tensor-parallel-size 2 --max-num-batched-tokens 512 --kv-cache-memory-bytes 3221225472
```
