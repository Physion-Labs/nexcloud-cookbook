# Results: Dafny program and proof generation on NexCloud

All main runs, full fine-tuning (FFT) and LoRA, use the model `qwen3.8-27b` on one node of 8 H100s (`1x8-h100`). Pass counts come from
`evaluate.py score` (Dafny 4.11.0) and paired comparisons from `evaluate.py compare` (exact two-sided McNemar test,
paired percentile bootstrap over tasks, 10,000 resamples, seed 0). Costs are billed amounts.

Tested with `nextron-cloud` 0.1.0rc57.

## Data

The data are built with `python recipes/formal_verification_dafny/data.py`. With the pinned packages every file is
byte-identical to the one behind these results (`recipes/formal_verification_dafny/data/stats.json`:
`matches_reported_files`). The ordered task ids it keeps are in `data_ids.json`.

Each task is a Dafny file with a trusted preamble (types, functions, predicates) and a specification (a method
signature with `requires` / `ensures`); the answer is the method body plus optional helper lemmas or functions, as the
JSON array `[helpers, code]`. The prompt is Vericoding's own code-generation prompt.

Table 1. **Training data** (27,651 tasks, one file).

| Source | Tasks | Content |
|---|---|---|
| Vericoding Dafny benchmark, tasks outside dev and test | 887 | benchmark tasks with their reference solutions |
| ReForm Python2Dafny | 5,339 | Dafny programs translated from Python, each converted into one task per verified method |
| Formal Disco (Claude Opus 4.5 / Sonnet 4.5) | 1,094 | model-written verified Dafny programs, converted the same way |
| Formal Disco (Qwen2.5-Coder-32B) | 6,443 | as above |
| DafnyDisco (Qwen3-Coder-30B) | 13,888 | as above |

**Filtering.** A task is kept only if (1) its reference answer verifies under the scoring rules of `evaluate.py`
(Dafny 4.11.0, specification unchanged, no assumptions); (2) for the ReForm, Formal Disco and DafnyDisco tasks, the
specification is not trivial: each of nine trivial method bodies (for example an empty body, or returning 0, 1, -1 or
an input) fails to verify; (3) it is not a near-copy of a dev or test task (identical or renamed-identical
specification, near-duplicate specification or solution by n-gram similarity, or a held-out specification or solution
contained in the task); (4) it is not a duplicate of an earlier kept task. The
Dafny checks were run once; `data.py` keeps the resulting list of task ids.

**Splits.** Dev (150 tasks) and test (300 tasks) are drawn from the Vericoding Dafny benchmark with a fixed seed,
in proportion to its sources; validation loss uses 143 of the dev tasks with their reference answers
(`sft_val.jsonl`). The AlgoVeri set (36 tasks, `algoveri.jsonl`) is described in the README.

Table 2. **Test and dev tasks by source.**

| Source | Test | Dev | Kind |
|---|---|---|---|
| apps | 82 | 41 | translation-style |
| numpy_triple | 63 | 31 | translation-style |
| dafnybench | 61 | 31 | proof-heavy |
| verified_cogen | 31 | 15 | (neither) |
| humaneval | 28 | 14 | translation-style |
| verina | 22 | 11 | proof-heavy |
| numpy_simple | 8 | 4 | translation-style |
| bignum | 5 | 3 | translation-style |

## Training

The runs were made with `python recipes/formal_verification_dafny/train.py --method <full|lora-r32|lora-r128> --yes`.

Table 3. **Training settings** (as echoed by NexCloud for each job).

| Setting | FFT | LoRA rank 32 (r32) | LoRA rank 128 (r128) |
|---|---|---|---|
| train_type / learning_rate | full / 1e-5 | lora / 2e-4 | lora / 5e-5 |
| LoRA rank / alpha | – | 32 / 64 | 128 / 256 |
| num_train_epochs, batch_size, seed | 1, 64, 42 | same | same |
| schedule, warmup, weight decay, max_grad_norm | cosine, 0.03, 0.1, 1.0 | same | same |
| max_seq_len, validation | 65,536; sft_val.jsonl every 36 steps | same | same |

Steps, cost, validation loss and training time: README, Table 2.

**Learning rates (LRs) and epochs.** Every method got the same procedure, judged on the 150 dev tasks only: a 1-epoch
learning-rate grid, one extra point beyond the grid if the best rate was at an edge, then 2 epochs for the best
1-epoch rate (3 epochs only if 2 matched or beat 1). The highest dev pass count wins; ties go to the lower validation loss.
Each chosen model was then run once on the test set.

Table 4. **Dev tasks verified (of 150), 1 epoch.**

| FFT | 7e-6 | 1e-5 (chosen) | 1.4e-5 | 2e-5 | 2.8e-5 | 4e-5 |
|---|---|---|---|---|---|---|
| Dev | 100 | 102 | 102 | 94 | 98 | 96 |

| r32 | 2e-4 (extension, chosen) | 4e-4 | 8e-4 | 1e-3 |
|---|---|---|---|---|
| Dev | 100 | 96 | 95 | diverged |

| r128 | 5e-5 (extension, chosen) | 1e-4 | 2e-4 | 4e-4 |
|---|---|---|---|---|
| Dev | 98 | 93 | diverged | stopped before evaluation |

FFT 1e-5 and 1.4e-5 tie at 102; 1e-5 has the lower validation loss (0.1593 vs 0.1625). r32 (100)
beats r128 (98) on dev, so r32 is the LoRA compared with FFT; r128 is reported beside it. Diverged:
validation loss rose to 5.76 (r32, 1e-3) and 2.83 (r128, 2e-4) and the job was stopped; r128 at 4e-4 was
stopped once 2e-4 had diverged. Both chosen LoRA LRs (r32 2e-4, r128 5e-5) are the lowest rates tried,
reached by the planned one-point extension below the grid.

Table 5. **Epochs** (dev tasks verified, of 150).

| Run | 1 epoch | 2 epochs |
|---|---|---|
| FFT 1e-5 | 102 | 101 |
| FFT 1.4e-5 | 102 | 92 |
| r32 2e-4 | 100 | 97 |
| r128 5e-5 | 98 | 92 |

No 2-epoch run beat its 1-epoch run, so all chosen models train 1 epoch.

## Evaluation

Evaluation runs `python recipes/formal_verification_dafny/evaluate.py run --job <job> --set <test|algoveri> --out
<replies> --yes`. Each request is the task's user turn exactly as stored, with no system prompt, sent through
NexCloud's batch `sample` call 50 tasks at a time: temperature 0, one reply, max_tokens 4,096. No reply contained
thinking text. Replies are then checked with `evaluate.py score`.

Table 6. **Tasks verified, by source** (`evaluate.py table`; AlgoVeri is a separate published benchmark, evaluated the
same way).

| Source | Tasks | FFT | r32 | r128 | FFT − r32 (pts) | FFT − r128 (pts) | only FFT / only r32 | only FFT / only r128 |
|---|---|---|---|---|---|---|---|---|
| apps | 82 | 50 | 48 | 48 | +2.4 | +2.4 | 7/5 | 7/5 |
| numpy_triple | 63 | 47 | 47 | 51 | 0.0 | −6.3 | 3/3 | 1/5 |
| dafnybench | 61 | 47 | 41 | 43 | +9.8 | +6.6 | 6/0 | 7/3 |
| algoveri | 36 | 5 | 4 | 3 | +2.8 | +5.6 | 2/1 | 2/0 |
| verified_cogen | 31 | 26 | 24 | 26 | +6.5 | 0.0 | 3/1 | 1/1 |
| humaneval | 28 | 17 | 19 | 19 | −7.1 | −7.1 | 0/2 | 1/3 |
| verina | 22 | 15 | 11 | 12 | +18.2 | +13.6 | 4/0 | 4/1 |
| numpy_simple | 8 | 7 | 6 | 6 | +12.5 | +12.5 | 1/0 | 1/0 |
| bignum | 5 | 0 | 0 | 0 | 0.0 | 0.0 | 0/0 | 0/0 |
| All | 336 | 214 | 200 | 208 | +4.17 | +1.79 | 26/12 | 24/18 |

The untrained model (same prompt, decoding and checker; `evaluate.py run --base` serves it directly) verifies 120 of
the 300 test tasks: apps 42, numpy_triple 18, dafnybench 23, verified_cogen 19, humaneval 12, verina 3, numpy_simple 2,
bignum 1.

Table 7. **Paired differences, FFT − LoRA on all 300 test tasks** (`evaluate.py compare`), points.

| Comparison | Difference | Only full / only LoRA |
|---|---|---|
| FFT − r32 | +4.33 (95% CI 0.33 to 8.33, exact McNemar p = 0.041) | 24 / 11 |
| FFT − r128 | +1.33 | 22 / 18 |

By source group (same test, Table 6): DafnyBench + Verina FFT − r32 +12.05 points (10 / 0), FFT − r128 +8.43
(11 / 4); APPS, HumanEval, NumPy, BigNum +0.54 (11 / 10) and −1.61 (10 / 13). AlgoVeri: +2.78 (2 / 1) and +5.56
(2 / 0).

On the dev tasks the DafnyBench + Verina difference has the same direction: FFT 32 of 42, r32 28 (6 tasks only FFT
solves, 2 only r32).

Table 8. **Why the losing model failed**, on the test tasks where exactly one of the two models passes. Category of the
losing model's first Dafny error.

| Failure of the losing model | r32 lost to FFT | FFT lost to r32 | r128 lost to FFT | FFT lost to r128 |
|---|---|---|---|---|
| Loop invariant not proved (on entry or maintained) | **15** | 4 | 10 | 8 |
| Postcondition not proved | 4 | 4 | 6 | 4 |
| Assertion not proved | 2 | 0 | 1 | 1 |
| Precondition / well-formedness | 1 | 2 | 3 | 1 |
| Parse or type error | 2 | 1 | 2 | 4 |
| Time-out, no code, changed specification, cut-off reply | 0 | 0 | 0 | 0 |
| Total | 24 | 11 | 22 | 18 |

On proof-heavy tasks, 8 of r32's 10 losses are loop-invariant failures. A typical case (DafnyBench, shifting an
array left after a delete): both models write the same loop; FFT adds the frame invariant
`line[i..] == old(line[i..])` and verifies, LoRA omits it and Dafny cannot prove the invariant is maintained.

## Other model sizes and training sets

These runs use the same 300 test tasks, prompt, decoding and checker; LRs were chosen on the same dev
tasks unless stated.

Table 9. **Training on the 887 Vericoding tasks only** (batch 64, 6 epochs). Tasks verified of 300.

| Model | Untrained | r32 | r128 | FFT | FFT − r32 (pts) |
|---|---|---|---|---|---|
| Qwen3.5-4B | 7 | 160 | 161 | 165 | +1.67 |
| Qwen3.5-9B | 13 | 160 | 182 | 183 | +7.67 |
| Qwen3.8-27B | 120 | 197 | 178 | 202 | +1.67 |

At 4B and 9B, r128 uses the r32 LR; at 27B it uses 4e-4, the best of four on dev (1e-4 85,
2e-4 90, 4e-4 92, 8e-4 diverged). At 9B the 6-epoch LoRA setting was compared after a first comparison with LoRA at
its own best epoch count on dev (3 epochs: FFT − r32 +3.33).

Table 10. **Qwen3.5-9B on the 27,651-task training set** (batch 64, 6 epochs). Tasks verified of 300.

| Run | Test |
|---|---|
| FFT, 2e-5 | 182 |
| r32, 2.5e-4 | 174 |
| r128, 2e-4 | 182 |

LRs chosen on dev as above (r32: 2.5e-4, the better of two usable points; 1e-3 diverged; on the
887-task set it was 4e-4). FFT − r32 +2.67. Compared with training on the 887 Vericoding
tasks, FFT and r128 score the same (183 → 182, 182 → 182) and r32 gains 14 tasks. The 27B models trained 1 epoch on the large set are the best in this recipe.

## Limits

- One training run per method; the confidence intervals cover the sampling of test tasks, not training runs.
- The main runs use one model size, Qwen3.8-27B (Tables 9 and 10 use other sizes and training sets).
