# Measuring answer verification on one DGX Spark

This note accompanies the [benchmark results](README.md) from 29 December 2026. All five configurations received the same ordered collection of saved Thai answers. D3-mini rejected one overlength input. No extra training, retrieval, image encoding or chat generation was performed for this comparison.

## Hardware and model provenance

- [NVIDIA DGX Spark with GB10](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), Arm64, unified memory. One model and mode per process, no other GPU workload. CPU activity continued elsewhere on the machine.
- The recorded runtime plan used the container image `vllm/vllm-openai:v0.25.1-aarch64`, local Python dependencies and bfloat16 computation where applicable. The MOBIUS models used a local Python caller and native model code. The container name does not imply that latency was measured through an OpenAI-compatible HTTP endpoint. The archived aggregate does not pin every dependency of the coordinator's process.
- [Flash FP8 at the pinned revision](https://huggingface.co/vllm-sr/mobius-1-flash-FP8/tree/1605cd405eba4a812ff7204cc465950428260278) · `1605cd405eba4a812ff7204cc465950428260278`. Text weights and readout total 8,968,266,240 bytes. The Verify weights add 185,735,576 bytes. Together they occupy 8.53 GiB on disk, excluding metadata, tokenizer files, vision and unused extensions. The Choice process omitted the Verify extension.
- [Original MOBIUS-1 INT4 at the pinned revision](https://huggingface.co/vllm-sr/mobius-1-INT4/tree/29f113073eb92b5894312f5a044946994edd5ed9) · `29f113073eb92b5894312f5a044946994edd5ed9`. Its Verify weights add 439,681,104 bytes to the existing text model. The INT4 loader used a local unpacking kernel with parity checks against the reference implementation. The Flash loader used the repository's FP8 projections. The performance comparison changes several factors at once.
- [D3-mini](https://huggingface.co/vllm-sr/d3-mini) was the unmodified baseline. The aggregate for this run does not identify its exact commit, so we leave it unspecified.
- The two MOBIUS releases are listed as Apache-2.0 by their maintainers. This package contains no model code or weights from those repositories.

## Evaluation design

One row contained a full question, a list of 12 retrieved passages, the candidate answer, and the cited pages. The full question was the version available to the evaluator, which can be more explicit than an isolated user follow-up. All configurations received the same underlying fields, including passage order. Gold labels stayed outside the verifier input. The following is an invented example of the task, abbreviated to one passage for clarity.

```json
{
  "question": "ค่าขนส่งเดือนพฤษภาคมเท่าไร",
  "evidence": ["เมษายน 1,200 บาท | พฤษภาคม 1,500 บาท"],
  "claim": "เดือนพฤษภาคมมีค่าขนส่ง 1,200 บาท",
  "pages": [1]
}
```

In this example, the value belongs to April. The question asks for May. A verifier should flag the claim even though the number occurs in the evidence. This illustration has no measured model output.

### Choice

Serialize the fields in the order displayed above as compact JSON, preserving Thai characters. Use a three-option choice question with the fixed order below. The descriptions summarize our rubric. They are not the private evaluation prompt.

1. `supported` requires support for the whole claim, including units, dates, conditions and relevant items. A calculation that follows from the evidence or a justified abstention can qualify.
2. `contradicted` covers a conflicting value, the wrong record or period, an incorrect calculation or a denial that overlooks an available answer.
3. `insufficient` means the evidence does not establish the asserted value.

Choose the largest class probability, breaking ties by the fixed order. Flag the answer unless `supported` wins. Use the supported probability for ranking. The original INT4 Choice caller and the new one agreed on all 200 records, with a maximum reported absolute difference of 0.00 against a tolerance of 0.01. This is a caller parity check for that configuration alone.

### Verify

Use the same four fields as a structured object. Set the role of `question` to user, `evidence` to context and `claim` to answer. Leave pages as supplementary metadata. Ask a single native Verify question with the matching extension loaded. Use the returned support probability (`noul`) and flag if it is strictly below 0.5. Unsupported spans were not used as a second decision rule. Choice and Verify have different internal prompts, so the comparison covers the complete decision procedures.

## Denominators and operating rules

The 200 saved answers belong to four groups and a residual group.

| Population | n | Counted event |
|---|---:|---|
| Correct answers giving a value | 85 | Held for review, lower is better |
| Wrong answers giving a value | 10 | Caught by the verifier, higher is better |
| Appropriate abstentions | 28 | Challenged, lower is better |
| Incorrect abstentions | 71 | Challenged, higher is better |
| Other | 6 | Four incomplete and two unsupported answers where no value was available, excluded from the four event rates |

The primary denominator is 95. We do not use 200 as the denominator for error recall. The six residual records remain eligible for timing. A rejected input counts as held in the operational view, with support score zero for ROC AUC. One correct long follow-up exceeded D3-mini's input limit. We retained it in the operational view and removed it for all configurations in a separate matched view. None of the reported sensitivity analyses changes the decision rules of the primary run.

The primary rule required both a correct-answer hold rate of at most 5% (4/85 or fewer) and wrong-value recall of at least 50% (5/10 or more). A separate rule for taking Flash forward required ROC AUC ≥ 0.92 and median latency ≤ twice the D3-mini median (2.18 s). We applied the rules fixed for this comparison before viewing the Flash results. The collection had been reused in earlier evaluations.

### Matched view on 199 processable records

| Configuration | Held / 84 | Caught / 10 | ROC AUC |
|---|---:|---:|---:|
| D3-mini Choice | 1 | 1 | 0.93 |
| Flash FP8 Choice | 2 | 3 | 0.92 |
| Flash FP8 Verify | 2 | 2 | 0.88 |
| MOBIUS-1 INT4 Choice | 3 | 2 | 0.95 |
| MOBIUS-1 INT4 Verify | 4 | 3 | 0.93 |

The optional `posthoc_max_detected_at_4_held` fields in the JSON summarize an exploratory threshold sweep on the evaluation set itself. We excluded them from the primary comparison. In particular, the retrospective D3-mini result of 5/10 on the matched subset cannot serve as prospective evidence of a pass.

## Timing and memory

Run at batch size one. Warm up with the first five rows, then time the entire set from row one. For the MOBIUS runs, two small synthetic requests also checked the interface before warm-up. Separate the model load timer from the scoring timer. For each answer, synchronize CUDA, start a monotonic timer, prepare the request, obtain the probabilities on the CPU, synchronize CUDA again, and stop the timer. Exclude file output from that timer. Compute P50 and P95 on successful requests only, using nearest rank in the MOBIUS caller. These are individual scoring times, not throughput measurements or end-to-end response times.

CUDA allocated refers to the PyTorch allocation high-water mark. Reserved refers to the allocator pool including allocated memory. Process RSS is a host observation. Do not sum those three measurements. System MemAvailable is a sampled system-wide value that also reflects CPU workloads. The timing and memory measurements come from one run per configuration, rounded by the coordinator.

## Reading the released files

- [results.csv](results.csv) contains one row per configuration. Rates are recoverable from the denominator in each column name. The columns ending in `_pct` use percentage units.
- [results.json](results.json) adds the operating rules, uncertainty intervals, the matched view, memory observations and model pins. The ROC AUC is reported from the evaluator. It cannot be recomputed from a single operating point.
- The 95% intervals in the JSON are marginal Wilson score intervals, using z = 1.959964. They assume independent items and do not correct for clusters of questions from the same document. They cannot establish the significance of paired differences.
- The median saving in Choice mode is (6.22 − 3.32) / 6.22 = 46.6%. Peak allocation falls from 16.2 to 10.4 GiB, a 5.8 GiB reduction. In Verify mode, the corresponding figures are (6.36 − 3.32) / 6.36 = 47.8% and 16.5 − 10.5 = 6.0 GiB. These calculations use rounded measurements.
- The [release blog](https://vllm-sr.ai/blog/mobius-1-flash/) measured FP8 on an AMD Instinct MI325X using another workload. Our charts contain Spark measurements only. No public XNLI or vendor score has been mixed into the comparison.

## Scope of reuse

This is an aggregate case study. Private inputs, gold answers, predictions, internal scripts and deployment configuration are excluded. Readers can use this protocol to design a similar experiment. Exact replay, paired statistical testing and evaluation of additional thresholds would require the original records and software. For a new evaluation, freeze the prompt, software and model revisions, assign documents to independent splits, calibrate on development data only, and retain the rejected-row count.
