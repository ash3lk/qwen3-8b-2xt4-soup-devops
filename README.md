# Qwen3-8B on two Tesla T4 GPUs

**Public score +29.1 · Accuracy 75.0% · 0 errors in 513 requests**
[Kaggle notebook with benchmark output](https://www.kaggle.com/code/alexandershelkoplyas/qwen3-8b-inference-optimization-on-2x-t4)

The final GPTQ INT8 run beat the published FP16 reference in all four workloads. I chose it over the faster AWQ INT4 setup because AWQ used the entire accuracy allowance in its paired test. INT8 was just one answer behind FP16 in its own paired test.

## Run on Kaggle

Import the [notebook](qwen3-8b-2xt4.ipynb) into Kaggle. Select **T4 ×2**, enable Internet and attach the [contest kit](https://www.kaggle.com/datasets/gefghfhrgbnrtbrtbrt/devops-contest-inference-2xt4).

- **Start the API** by running the first code cell. It installs vLLM 0.34.0, downloads the weights and checks that `qwen3-8b` is ready at `http://127.0.0.1:8000`.
- **Run the benchmark** by continuing through the remaining cells. The last cell prints the official score and links to the run archive.

One model spans both GPUs (TP=2). I used FP16 activations, a 3 GiB KV cache per GPU and a budget of 512 tokens per scheduling step. All four scenarios use the same server.

## Results

The [December 5 run](results/dec05-run.md) was ready in **8 min 46 s** from the start of the first cell, including installation and weight download. Each GPU averaged at least 98.7% utilization in S1, S2 and S4. Accuracy was 94/100 on GSM8K, 75/100 on CRUXEval and 56/100 on TriviaQA.

Each value counts requests per minute that met the latency limits and finished within the test window. The last column shows how many requests qualified on 5 December.

| Scenario | Public FP16 | INT8, Dec 4 | INT8, Dec 5 | Counted / sent |
|---|---:|---:|---:|---:|
| S1 · chat | 54.50 | 61.50 | **62.50** | 250 / 282 |
| S2 · documents | 3.30 | 3.30 | **3.50** | 35 / 64 |
| S3 · single user | 2.20 | 5.00 | **5.00** | 25 / 26 |
| S4 · burst | 55.00 | 63.50 | **63.50** | 127 / 141 |

The same configuration passed twice against the public reference. It scored [**+26.5** on December 4](results/public-score.txt) with 224/300 correct and [**+29.1** on December 5](results/dec05-public.txt) with 225/300 correct.

I also ran FP16 in the December 4 session. That [paired comparison scored **+45.7**](results/paired-score.txt). FP16 was unusually slow in S3 at 1.20 good requests per minute. This explains most of the difference between the two December 4 scores.

## Experiments

These tests led to the configuration I repeated on December 5. All scores in the table use the public reference.

After switching to AWQ, I tried limiting the server to 32 sequences. That helped two more documents finish on time in S2, but new chat requests queued up during the S4 burst. The 95th percentile for the first token went from 0.93 to 22.52 seconds. The limit was 3 seconds.

I then removed the cap and limited KV memory instead. Long documents take up more cache than short chats, so this still left room for many short requests.

| Configuration | Expected benefit | Observation | Correct / 300 | Public score |
|---|---|---|---:|---:|
| FP16, 4,096 tokens per step | Faster input processing | 31 of 64 documents on time | 226 | +2.0 |
| AWQ INT4, automatic cache size | Faster generation | S3 reached 7.0 per minute, but only 12 documents finished on time | 217 | +10.3 |
| AWQ, 32 sequences | Less contention in S2 | 14 documents on time. S4 fell to 26.5 per minute | 216 | 0 |
| AWQ, default sequence limit, 4 GiB cache | Keep short chats moving | 30 documents on time. S4 recovered to 73 per minute | 218 | +39.9 |
| AWQ, 3 GiB | Finish more documents | 34 on time, failed quality | 215 | 0 |
| GPTQ INT8, 4 GiB, 4,096 tokens | Recover accuracy | 26 documents on time | 225 | +19.4 |
| **GPTQ INT8, 3 GiB, 512 tokens** | Continue generating between shorter input chunks | **33 documents on time**. S3 and S4 held steady | **224** | **+26.5** |
| GPTQ INT4, same settings | Recover speed without losing too much accuracy | Failed quality, skipped load test | 208 | Unscored |

The runs span several sessions. On a repeat quality check, the 4 GiB AWQ configuration scored 217/300. That one-answer swing mattered because the first paired run had no margin left.

In the December 4 INT8 comparison, the median time from the first to the last token in S2 fell from 65.7 to 37.4 seconds. I changed the cache size and the token budget together, so I cannot say how much each change contributed.

## Sources and licenses

- The selected [JunHowie GPTQ INT8 checkpoint](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8/tree/e131f54dea2ba1f99bbee218f75548ed00646cb9) derives from [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). Both list Apache-2.0. I used the published weights without further training or conversion.
- Other tested weights were [Qwen AWQ INT4](https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79) and [JunHowie GPTQ INT4](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int4/tree/f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3), both Apache-2.0.
- Serving uses [vLLM 0.34.0](https://github.com/vllm-project/vllm) ([Apache-2.0](https://github.com/vllm-project/vllm/blob/main/LICENSE)). Evaluation uses the organizers’ unmodified scripts from the official contest kit.
- The evaluation environment uses [aiohttp](https://github.com/aio-libs/aiohttp), [PyArrow](https://github.com/apache/arrow), [Transformers](https://github.com/huggingface/transformers) and [Hugging Face Hub](https://github.com/huggingface/huggingface_hub), all Apache-2.0. Notebook display uses [IPython](https://github.com/ipython/ipython) (BSD-3-Clause).
