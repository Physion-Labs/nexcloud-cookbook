# Results: Dafny distillation on NexCloud

Every model is tested on 300 test tasks (eight sources), greedy decoding, at most 4,096 reply tokens, every reply
checked by Dafny 4.11.0 in a sandbox. The settings of each run were fixed before the test set was read, and each model
read the test set once. The matched test uses 150 separate dev tasks. Confidence intervals (95%) are paired bootstraps
over tasks (10,000 resamples, seed 0); p-values are exact McNemar tests on the tasks only one model verifies. Billed
tokens, steps and training times are from NexCloud's job and inference run records; costs are billed tokens at the
list price of full fine-tuning (Qwen3.8-27B $1.00, Qwen3.5-4B $0.20 per million tokens).

Tested with `nextron-cloud` 0.3.1, the SDK published as `nexcloud` since 0.4.0.

## Data

- **Student file.** For each gold task in training order: the gold row, then the teacher row if the task has a kept
  teacher answer. The teacher row has the gold row's prompt and the teacher's answer.
- **Teacher answers.** 4 tries per task: try 0 greedy; tries 1 to 3 in one request at temperature 0.8, top_p 0.95;
  at most 4,096 tokens, no system prompt. Each task keeps its lowest verified try. That answer is checked again exactly
  as written, and it is kept only if it differs from the gold answer after whitespace normalisation.

## Training

Table 1. **Training settings** (`train.py <stage> --print-params` prints them without any call).

| | Teacher | Student | Gold-only 4B | Matched (gold / teacher) |
|---|---|---|---|---|
| Model | Qwen3.8-27B | Qwen3.5-4B | Qwen3.5-4B | gold-only 4B (`from_job`) |
| Training data | 27,651 gold | 27,651 gold + 15,102 teacher | 27,651 gold | 4,096 gold / 4,096 teacher |
| Method | full fine-tuning | full | full | full |
| LR | 1e-5 | 1e-5 | 5e-6 | 5e-6 |
| Batch | 64 | 64 | 64 | 72 |
| Epochs | 1 | 1 | 1 | 1 |
| Schedule | cosine, warmup 3% | same | same | same |
| Weight decay / gradient clip | 0.1 / 1.0 | same | same | same |
| max_seq_len | 65,536 | 65,536 | 65,536 | 65,536 |
| Validation every | 36 steps | 56 steps | 36 steps | 5 steps |
| Seed | 42 | 42 | 42 | 42 |

Table 2. **Training and generation.** From NexCloud's job and inference run records. Costs are list price × billed
tokens (Qwen3.8-27B $1.00, Qwen3.5-4B $0.20 per million tokens, full fine-tuning). Generation is shown in hours and
tokens.

| Stage | Model | Rows | Steps (1 epoch) | Billed tokens | Time | List price |
|---|---|---|---|---|---|---|
| 1. Teacher | Qwen3.8-27B | 27,651 | 431 | 31,407,260 | 45 min 10 s | $31.41 |
| 2. Teacher answers | teacher (inference run) | 27,651 tasks × 4 tries | | see below | 12.6 h (see below) | |
| 3. Student | Qwen3.5-4B | 42,753 | 667 | 49,171,853 | 13 min 28 s | $9.83 |
| Comparison: gold-only 4B | Qwen3.5-4B | 27,651 | 431 | 31,407,260 | 8 min 32 s | $6.28 |
| Comparison: matched, gold / teacher | Qwen3.5-4B | 4,096 each | 57 each | 5,220,173 / 5,090,722 | 1 min 35 s / 1 min 36 s | $1.04 / $1.02 |

Training stages 1 and 3 together: 80,579,113 billed tokens, $41.24 at list price. Times are the training phase of each
job, without queue and model loading.

Generation: the reference runs took 1,239 s (a pilot on 1,000 tasks) plus 44,084 s (the rest): 45,323 s, about
12.6 hours. The run records report 73,819,265 prompt tokens (48,990,592 of them reported as cached) and 19,180,890
generated tokens. These runs also answered 3,253 extra tasks that this recipe does not use, so the hours and tokens
overstate what the 27,651 tasks need. On the 26,651 tasks of the main run, the teacher verified 97.1% on at least one
try (92.2% on the greedy try). Many verified answers repeat the gold one, so 15,102 differ from it and are kept.

## Evaluation

Table 3. **Tasks verified, by source** (`evaluate.py table`). Each test task carries the source label of the
Vericoding benchmark.

| Source | Tasks | Base 4B | Gold-only 4B | **Student 4B** | Teacher 27B |
|---|---|---|---|---|---|
| apps | 82 | 3 | 45 | 45 | 50 |
| numpy_triple | 63 | 1 | 44 | 44 | 47 |
| dafnybench | 61 | 1 | 36 | **41** | 47 |
| verified_cogen | 31 | 1 | 18 | 18 | 26 |
| humaneval | 28 | 1 | 14 | **17** | 17 |
| verina | 22 | 0 | 11 | **14** | 15 |
| numpy_simple | 8 | 0 | 4 | **6** | 7 |
| bignum | 5 | 0 | 0 | 0 | 0 |
| **All** | **300** | **7 (2.33%)** | **172 (57.33%)** | **185 (61.67%)** | **209 (69.67%)** |

- Student − gold-only: +4.33 points, 95% CI [0.33, 8.33], 25 vs 12 tasks only one verifies, exact McNemar p = 0.047
  (just under 0.05, with one training run per model; the interval covers test tasks, not training runs).
- Student vs teacher: 185/209 = 88.5% of the teacher's count; −8.00 points, 95% CI [−12.00, −4.00], 8 vs 32,
  p = 0.0002. The student closes most of the gap, not all of it.
- Untrained 4B: 7 verified is partly format but mostly skill. Read generously (its own helper code removed, which
  often redefines functions the specification already gives, and broken reply lists repaired), it verifies 44 (14.67%).
- The gains over gold-only come from DafnyBench, HumanEval, Verina and NumPy-simple; APPS, NumPy-triple and
  verified_cogen tie.

The student and the gold-only model differ in more than the teacher answers: the student sees 42,753 rows (667 steps)
against 27,651 (431 steps), and was trained at learning rate (LR) 1e-5 against 5e-6. Table 3 therefore measures the
whole recipe. The matched test below isolates the effect of the targets.

Table 4. **Matched test: gold vs verified teacher targets** (dev, 150 tasks). Both runs continue the gold-only 4B model
(NexCloud's `from_job`) on the same 4,096 training prompts with the same settings (LR 5e-6, batch 72, 57 steps); one
trains on the gold answers, the other on the teacher's verified answers to the same prompts. The prompts are
proof-heavy training tasks (Vericoding's verified_cogen tasks left out) whose teacher answer verified and differs from
the gold one, with the gold and teacher rows (prompt plus answer) within 20% of each other in bytes, chosen in a fixed
hashed order.

| | Gold targets | Teacher targets |
|---|---|---|
| Dev tasks verified (of 150) | 77 | **91** |
| Teacher − gold | | **+9.33 points, 95% CI [3.33, 15.33], 18 vs 4, p = 0.0043** |
| Billed tokens / list price | 5,220,173 / $1.04 | 5,090,722 / $1.02 |
| Training time | 1 min 35 s | 1 min 36 s |

Table 5. **Why the matched runs fail** (the verifier's own reason for each of the 150 dev replies).

| Checker reason | Gold targets | Teacher targets |
|---|---|---|
| Verified (`ok`) | 77 | 91 |
| Proof does not verify (`verification_errors`) | 49 | 49 |
| Parse or name-resolution error (`parse_or_resolution_error`) | 14 | 5 |
| No code found in the reply (`extract:no_vc_code`) | 5 | 4 |
| Proof obligation timed out (`vc_timeout`) | 2 | 1 |
| Warning treated as error (`warnings_as_errors`) | 2 | 0 |
| Whole-file verification timed out (`verify_timeout`) | 1 | 0 |
| **Total** | **150** | **150** |

The teacher targets mostly remove replies that do not parse or refer to undefined names (14 → 5); proof failures stay
at 49.

**Selection.** Each configuration was trained once.
