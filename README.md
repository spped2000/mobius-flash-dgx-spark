# MOBIUS-1 Flash on NVIDIA DGX Spark

**Thai RAG answer verification · PreMize Research · 29 December 2026**

[Measurement protocol](methods.md) · [Results CSV](results.csv) · [Full aggregates JSON](results.json) · [Checksums](SHA256SUMS)

![On 200 Thai RAG answers in Choice mode, MOBIUS-1 Flash FP8 reduced median latency by 46.6%, P95 latency by 43.2% and peak CUDA memory allocation by 35.8% compared with MOBIUS-1 INT4.](figures/cover.png)

We compared five verifier configurations on 200 saved Thai document answers. Each verifier saw a full question, an answer, the same 12 retrieved passages in order, and the pages cited by the answer. We measured only the verification step, without fine-tuning or generating new answers.

**Flash FP8 reduced median latency by 46.6%, P95 latency by 43.2% and peak CUDA allocation by 35.8%** compared with MOBIUS-1 INT4 in Choice mode. The median check took 3.32 seconds, down from 6.22 seconds.

## Performance on one NVIDIA GB10

| Configuration | P50 (s) | P95 (s) | Peak CUDA (GiB) |
|---|---:|---:|---:|
| D3-mini Choice | 1.09 | 1.38 | 9.4 |
| Flash FP8 Choice | 3.32 | 4.19 | 10.4 |
| Flash FP8 Verify | 3.32 | 4.16 | 10.5 |
| MOBIUS-1 INT4 Choice | 6.22 | 7.38 | 16.2 |
| MOBIUS-1 INT4 Verify | 6.36 | 7.51 | 16.5 |

![Median and 95th-percentile latency for each configuration, alongside peak memory allocated by the PyTorch CUDA allocator.](figures/latency-memory.png)

- Relative to MOBIUS-1 INT4 Choice, Flash FP8 Choice saved 2.90 seconds at the median and 5.8 GiB of peak CUDA allocation. In Verify mode the savings were 3.04 seconds and 6.0 GiB.
- Relative to D3-mini Choice, Flash FP8 Choice took 3.05 times as long at the median. It used 1.0 GiB more peak CUDA allocation.
- Model size, architecture, precision and implementation changed together. These are package-level observations. They do not isolate a precision effect.

| Configuration | Load (s) | Reserved (GiB) | RSS (GiB) | Timed |
|---|---:|---:|---:|---:|
| D3-mini Choice | 64 | 9.4 | 9.5 | 199 |
| Flash FP8 Choice | 9 | 10.5 | 5.8 | 200 |
| Flash FP8 Verify | 5 | 10.8 | 5.8 | 200 |
| MOBIUS-1 INT4 Choice | 26 | 16.7 | 3.3 | 200 |
| MOBIUS-1 INT4 Verify | 25 | 16.9 | 3.3 | 200 |

We used one process per configuration and batch size one, with five warm-up requests. The timing excludes loading, warm-up, document retrieval and chat generation. D3-mini could not process one input. The percentiles use successful requests only. On a unified-memory Spark, adding reserved CUDA memory, allocated memory and process RSS would double-count memory.

## Quality at the chosen operating points

The primary group comprised 85 correct value answers and 10 wrong ones. A hold sends an answer to review. Our rule required catching at least five wrong values while holding no more than four correct answers.

**Choice** selects the most likely of three classes and holds an answer when contradicted or insufficient evidence wins. **Verify** flags a support probability below 0.5 using the model's verification extension. It treats the cited page numbers as metadata. The two modes receive the same underlying fields in different representations.

| Configuration | Correct held ↓ | Wrong caught ↑ | AUC ↑ |
|---|---:|---:|---:|
| D3-mini Choice | 2/85 | 1/10 | 0.92 |
| Flash FP8 Choice | 2/85 | 3/10 | 0.92 |
| Flash FP8 Verify | 2/85 | 2/10 | 0.88 |
| MOBIUS-1 INT4 Choice | 3/85 | 2/10 | 0.94 |
| MOBIUS-1 INT4 Verify | 5/85 | 3/10 | 0.92 |

![Each dot stands for one wrong value. Flash Choice caught three and missed seven. No configuration reached the minimum of five.](figures/wrong-values.png)

Flash Choice would have sent five answers for review. Three were wrong and two were correct. Seven wrong values remained among the 90 answers it would have passed. None of the five configurations met both requirements for automatic blocking.

One overlength D3-mini request counted as a hold on a correct answer. Dropping that row for every configuration leaves D3-mini holding 1/84 and Flash Choice holding 2/84. The wrong-value counts stay unchanged. The [matched analysis](methods.md#matched-view-on-199-processable-records) covers all five configurations.

## When the answer says the information was missing

We scored 99 abstentions separately. The assistant was right to abstain 28 times and missed an available answer 71 times.

| Configuration | Valid abstentions flagged ↓ | False abstentions caught ↑ |
|---|---:|---:|
| D3-mini Choice | 12/28 | 34/71 |
| Flash FP8 Choice | 0/28 | 19/71 |
| Flash FP8 Verify | 0/28 | 13/71 |
| MOBIUS-1 INT4 Choice | 0/28 | 24/71 |
| MOBIUS-1 INT4 Verify | 2/28 | 11/71 |

Flash Choice challenged none of the 28 justified abstentions, but let 52 of the 71 mistaken abstentions through. D3-mini challenged 15 more mistaken abstentions in total and also challenged 12 justified ones. The remaining six records outside these populations were eligible for timing only.

## What this comparison supports

Ten wrong values give an imprecise estimate of recall. For Flash Choice, the marginal 95% Wilson interval for 3/10 is 10.8–60.3%. The collection had been used for earlier experiments. These results do not establish a general ranking across models, documents or languages. Concurrent serving alongside a chat model was not measured.

We share aggregate measurements, interpretation rules, hardware context and a [protocol for testing your own documents](methods.md). The original documents, evaluation items, answer keys, per-item predictions and model weights are excluded. These files cannot replay the private evaluation.

### Model references

[D3-mini](https://huggingface.co/vllm-sr/d3-mini) · [MOBIUS-1 Flash FP8](https://huggingface.co/vllm-sr/mobius-1-flash-FP8) · [MOBIUS-1 INT4](https://huggingface.co/vllm-sr/mobius-1-INT4)
