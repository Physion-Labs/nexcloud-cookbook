# Instruction following: detailed results

Every evaluation number (sections 2 to 9) is recomputed from the replies in `replies/` with the recipe's own scorers (`evaluate.py score` and
`compare`, after `evaluate.py prepare`). Model folders: `untrained` (OLMo-3-7B served directly), `stage1`, `stage2`,
`stage3` (final), `ablation_single_only` and
`ablation_small_stage3` (section 9), `stage1_lr_sweep/` (section 8, dev prompts only).

## 1. Settings

**Evaluation (all models).** Every model gets the same single user message per item, no examples. NexCloud renders it
with the same chat template for every model, OLMo-3-Instruct's, which adds a default system line ("You are a helpful
function-calling AI assistant. You do not currently have access to any functions.") when no system message is given; the
training rows were rendered the same way. The untrained base model has no chat template of its own and often repeats
that line in its reply (for example in 422 of 618 GuideBench replies). Greedy decoding, one reply; at most 4,096 reply
tokens, IFScale 8,192.

| File | Rows | sha256 of the built test file |
|---|---|---|
| `ifeval.jsonl` (google/IFEval @ `966cd89`) | 541 (539 scored) | `eb8c5f7b…bb6e32` |
| `guidebench.jsonl` (GuideBench @ `78c5bfa`) | 618 | `4a3ce33d…dfe6eb` |
| `ifscale.jsonl` (IFScale @ `4ee2d96`) | 250 | `d62d6858…8e3dac` |
| `mmlu.jsonl` (cais/mmlu @ `c30699e`, test) | 14,042 | `01b2e8e6…2f16e` |
| `gsm8k.jsonl` (openai/gsm8k @ `740312a`, test) | 1,319 | `99f79b23…a895` |
| `dev.jsonl` (shipped, from allenai/RLVR-IFeval) | 300 | `e350825b…af0c36` |

IFEval checker: google-research `instruction_following_eval` at commit `e6890f8`, unchanged, with `nltk==3.8.1`,
`langdetect==1.0.9` (seed 0), `absl-py==2.1.0`, `immutabledict==4.2.0` and the punkt model pinned in `benchmarks.py`.

**Training.** All stages: OLMo-3-7B, full fine-tuning, linear schedule, warmup 3%, weight
decay 0, AdamW betas 0.9 / 0.95, gradient clipping 1.0, max_seq_len 65,536, seed 42. Charges are at list price
($0.50 per million training tokens). No conversation is cut (the
estimate reports 0 truncated samples for every file).

| | Stage 1 | Stage 2 | Stage 3 | Single-only (ablation) | Small stage 3 (ablation) |
|---|---|---|---|---|---|
| Starts from | base model | stage 1 | stage 2 | stage 1 | stage 2 |
| Training file (rows) | `stage1_train` (285,585) | `stage2_train` (7,784) | `stage3_train` (13,580) | `ablation_single_only_train` (4,406) | `ablation_small_stage3_train` (2,648) |
| Learning rate | 8e-5 | 4e-5 | 2e-5 | 4e-5 | 2e-5 |
| Length | 93 steps | 2 epochs | 2 epochs | 2 epochs | 2 epochs |
| Batch size | NexCloud default (by tokens; 257-348 per step) | NexCloud default (251-619) | 232 | NexCloud default | 208 |
| Steps | 93 | 30 | 118 | 16 | 26 |
| Validation | `stage1_val`, every 9 steps | `stage1_val`, every 8 | none | `stage1_val`, every 4 | none |
| Billed tokens | 97,504,372 | 30,428,070 | 7,694,990 | 16,586,750 | 1,705,164 |
| Charge (list price) | $48.76 | $15.22 | $3.85 | $8.30 | $0.86 |
| Training time | 26 min 35 s | 10 min 11 s | 3 min 27 s | 7 min 9 s | 50 s |

Training files' sha256: stage 1 `964f78bb…`, validation `ce5b317a…`, stage 2 `32133af6…`, stage 3 `bc5ff979…`,
single-only `603821b9…`, small stage 3 `7f002f88…` (full values in `data.py`).

## 2. Scoring

- **IFEval**: Google's official checker; a prompt passes only if every one of its instructions is followed (prompt-level
  strict). Two of the 541 prompts (keys 1122 and 1129) are left out: they ask to use the letter "#" or "!" a number
  of times, and the official checker then picks a random letter of the alphabet on every run instead, so their
  verdict changes from run to run. On all 541 the final model passes 413 to 415 depending on that draw.
- **GuideBench**: 3 of its 6 categories (price, hallucination and summary: 618 of 1,042 tasks), chosen before any
  result for tasks beyond general questions and maths; 442 price, 118 hallucination and 58 summary tasks, all in
  Chinese; the reply must hold the asked field
  in valid JSON with the right type and value.
- **IFScale**: one business report that must include N given words, N = 10 to 500; the share of words present, averaged
  over 5 seeds and then over the 50 values of N. 139 of the final model's 250 reports and 168 of the untrained model's
  did not end before 8,192 tokens; IFScale keeps such reports and scores the words they contain.
- **MMLU**: the reply must start with the letter of the answer. The untrained model rarely does: it continues the
  text instead (9,558 of its replies hit the 4,096-token limit). Taking the last standalone letter A to D in the
  reply when it does not start with one gives it 41.34% (the final model 61.24%); reading the answer it commits to
  gives 41.48% (section 6).
- **GSM8K**: the last number in the reply that follows a `####`; the prompt asks for that format.

## 3. IFEval

| Model | Prompt-level strict / 539 | Prompt-level loose | Instruction-level strict |
|---|---|---|---|
| Untrained | 157 (29.13%) | 34.51% | 43.01% |
| Stage 1 | 338 (62.71%) | 65.49% | 71.69% |
| Stage 2 | 369 (68.46%) | 70.50% | 76.99% |
| Stage 3 (final) | **413 (76.62%)** | **79.04%** | **83.37%** |
| Single-only (ablation) | 350 (64.94%) | 68.09% | 73.37% |
| Small stage 3 (ablation) | 377 (69.94%) | 71.99% | 77.59% |

By number of instructions in the prompt (prompts passed, strict):

| Model | 1 instruction / 305 | 2 / 177 | 3 / 57 |
|---|---|---|---|
| Untrained | 127 | 27 | 3 |
| Stage 1 | 246 | 79 | 13 |
| Stage 2 | 248 | 99 | 22 |
| Stage 3 (final) | **268** | **116** | **29** |
| Single-only | 246 | 87 | 17 |
| Small stage 3 | 249 | 107 | 21 |

## 4. GuideBench

Correct / items (replies with an invalid format):

| Model | Price / 442 | Hallucination / 118 | Summary / 58 | All / 618 |
|---|---|---|---|---|
| Untrained | 0 (442) | 29 (89) | 1 (56) | 30 (587) |
| Stage 2 | 241 (7) | 113 (0) | 24 (0) | 378 (7) |
| Stage 3 (final) | **318** (1) | 113 (0) | 17 (18) | **448 (19)** |
| Single-only | 255 (2) | 114 (0) | 21 (0) | 390 (2) |
| Small stage 3 | 267 (2) | 114 (0) | **33** (5) | 414 (7) |

Stage 3 gains on price tasks and loses on summaries, where 18 of its 58 replies are not valid JSON. The untrained
model's 30 is mostly format: 582 of its replies run to the token limit and 587 have no usable answer; on the yes/no
price tasks it gets 0 of 442, where guessing would get about 221.

## 5. IFScale

Share of the required words present (%), by number of words N (mean over the densities in each range, 5 seeds
each), and reports that did not end before 8,192 tokens:

| Model | N 10-50 | 60-100 | 110-200 | 210-300 | 310-400 | 410-500 | All 50 densities | Stricter code rule | Did not end / 250 |
|---|---|---|---|---|---|---|---|---|---|
| Untrained | 76.00 | 30.37 | 37.66 | 36.86 | 16.19 | 17.63 | 32.30 | 10.15 | 168 |
| Stage 2 | 88.83 | 84.72 | 76.84 | 56.14 | 70.43 | 54.63 | 68.96 | 68.35 | 90 |
| Stage 3 (final) | 81.10 | 74.99 | 74.17 | 53.45 | 45.31 | 47.38 | 59.67 | 59.33 | 139 |
| Single-only | 87.19 | 77.06 | 59.27 | 36.90 | 53.14 | 39.91 | 54.27 | 53.77 | 100 |
| Small stage 3 | **93.45** | 84.25 | 76.81 | **64.57** | **80.55** | **70.30** | **76.22** | 76.01 | 122 |

Stage 1 was not run on IFScale. A word counts as present by the rule that reproduces IFScale's published per-run
scores (all 250 runs for Claude 3.5 Haiku and 249 of 250 for GPT-4.1 mini, checked on their published replies):
markdown emphasis removed, case ignored, the word with no letter or digit right before or after it (`benchmarks.py`).
The `evaluate_constraint` function in IFScale's repository is stricter (it splits on spaces and counts `diesel-powered`
as missing `diesel`) and does not reproduce those scores; its numbers are the "Stricter code rule" column. The two rules
differ by at most 0.61 points for every trained model. The untrained model's 32.30 falls to 10.15 because 62 of its 250
replies are run-on lists that repeat the required words in single quotes, which the stricter rule does not count; they
account for nearly all of the drop.

## 6. MMLU and GSM8K

| Model | MMLU strict | MMLU committed answer | MMLU lenient | No leading letter | MMLU at the limit | GSM8K | GSM8K at the limit |
|---|---|---|---|---|---|---|---|
| Untrained | 12.44% | 41.48% | 41.34% | 11,212 | 9,558 | 82.03% | 518 |
| Stage 1 | 60.51% | 60.56% | 60.56% | 11 | 1 | 86.13% | 4 |
| Stage 2 | 60.52% | 60.53% | 60.54% | 4 | 0 | 86.88% | 3 |
| Stage 3 (final) | **61.23%** | **61.24%** | **61.24%** | 1 | 0 | **87.57%** | 0 |
| Single-only | 60.83% | 60.86% | 60.87% | 7 | 0 | 87.19% | 3 |
| Small stage 3 | 60.77% | 60.77% | 60.78% | 1 | 0 | 85.22% | 0 |

Strict: the reply starts with the letter. Committed answer: the answer the reply commits to in the model's own first
turn (an "answer is X" phrase, else a leading letter such as "C." even if the options follow, but not the word "A"
opening a sentence, else a single option line); a reply that only repeats the options, or opens with the "A. … B. …"
list, counts as no answer (`parse_mc_committed` in `benchmarks.py`). 9,551 of the untrained model's replies commit to
an answer, and 60.98% of those are right. Lenient: the starting letter, else the last standalone A to D in the reply
(a rough figure).
GSM8K: the last number in the reply that follows a `####`.

## 7. Paired differences

Points, 95% paired-bootstrap CI (10,000 resamples, seed 0); for benchmarks scored per item, also items only the
first / only the second model gets right and the exact McNemar p. IFScale resamples the 250 reports.

| First − second | IFEval | GuideBench | IFScale | MMLU | GSM8K |
|---|---|---|---|---|---|
| Stage 1 − untrained | +33.58 (28.76 to 38.22); 210 / 29 | | | +48.07 (47.17 to 48.95) | +4.09 (1.90 to 6.29) |
| Stage 2 − stage 1 | +5.75 (2.41 to 9.09); 60 / 29; p 0.0013 | | | +0.01 (-0.39 to 0.41) | +0.76 (-0.83 to 2.35) |
| Stage 3 − stage 2 | +8.16 (4.45 to 11.87); 77 / 33 | +11.33 (8.25 to 14.56) | -9.29 (-14.47 to -4.20) | +0.71 (0.27 to 1.15) | +0.68 (-0.91 to 2.35) |
| Final − untrained | +47.50 (42.67 to 52.32); 275 / 19 | +67.64 (63.92 to 71.36); 418 / 0 | +27.37 (21.22 to 33.28) | +48.79 (47.92 to 49.68); 7,035 / 184 | +5.53 (3.41 to 7.66); 138 / 65 |
| Stage 2 − single-only | +3.53 (0.19 to 6.86); 53 / 34; p 0.053 | -1.94 (-3.56 to -0.32); p 0.036 | +14.69 (9.78 to 19.61) | -0.31 (-0.66 to 0.04) | -0.30 (-1.82 to 1.21) |
| Stage 3 − small stage 3 | +6.68 (3.15 to 10.20); 66 / 30; p 0.0003 | +5.50 (2.59 to 8.41); p 0.0003 | -16.54 (-22.13 to -11.18) | +0.46 (0.09 to 0.83) | +2.35 (0.76 to 3.94) |

## 8. Stage-1 learning rate (dev prompts)

| Learning rate | Schedule and optimizer | Passed / 300 | Loose | At the 4,096-token limit |
|---|---|---|---|---|
| 5e-6 | cosine, weight decay 0.1, default betas | 132 (44.00%) | 46.33% | 47 |
| 1e-5 | same | 136 (45.33%) | 47.33% | 39 |
| 2e-5 | same | 145 (48.33%) | 51.33% | 39 |
| 5e-5 | same | 164 (54.67%) | 55.33% | 40 |
| 8e-5 | same | 167 (55.67%) | 57.33% | 26 |
| 8e-5 | linear, weight decay 0, betas 0.9 / 0.95 (used) | 166 (55.33%) | 57.33% | 24 |

Every run: the same 285,585-row file, 93 steps, seed 42, 97,504,372 billed tokens ($48.76). None of the 300 dev
prompts appears in any training file, and none of their instructions has a checker setting drawn at random.

Higher rates were better up to 8e-5, the top of the grid. The two runs at 8e-5 differ by one prompt; the reference run kept the
one with the fewest replies at the limit.

## 9. Ablations

**Stage 2 with and without multi-instruction rows.** Both start from the stage-1 model with stage 2's
settings. Without: the 2,203 one-instruction replies and 2,203 replay rows (`--stage single-only`, 16 steps,
16,586,750 tokens, $8.30). With: stage 2 (1,689 multi-instruction replies added, and 3,892 replay rows, a different
sample).

| Benchmark | Without | With (stage 2) | With − without (95% CI) |
|---|---|---|---|
| IFEval / 539 | 350 (64.94%) | 369 (68.46%) | +3.53 (0.19 to 6.86); exact McNemar p = 0.053 |
| GuideBench / 618 | 390 (63.11%) | 378 (61.17%) | -1.94 (-3.56 to -0.32) |
| IFScale | 54.27 | 68.96 | **+14.69** (9.78 to 19.61) |
| MMLU (%) | 60.83 | 60.52 | -0.31 (-0.66 to 0.04) |
| GSM8K (%) | 87.19 | 86.88 | -0.30 (-1.82 to 1.21) |

Adding the multi-instruction rows (which also brings more replay rows and 30 steps instead of 16) helps most where
many instructions come at once (IFScale); on IFEval the gain is small and borderline, and GuideBench loses 12
answers. One training run per row.

**Stage 3 with and without the 10,000 new examples.** Both start from the stage-2 model with lr 2e-5 and 2
epochs. Without: stage 3's other rows only, 1,852 UniLu examples, 450 stage-1-model replies and 346 replay rows
(`--stage small-stage3`, batch size 208, 26 steps, 1,705,164 tokens, $0.86). With: stage 3, the same 2,648 rows plus
the 10,000 new examples and 932 more replay rows.

| Benchmark | Without | With (stage 3) | With − without (95% CI) |
|---|---|---|---|
| IFEval / 539 | 377 (69.94%) | 413 (76.62%) | **+6.68** (3.15 to 10.20) |
| GuideBench / 618 | 414 (66.99%) | 448 (72.49%) | **+5.50** (2.59 to 8.41) |
| IFScale | 76.22 | 59.67 | **-16.54** (-22.13 to -11.18) |
| MMLU (%) | 60.77 | 61.23 | +0.46 (0.09 to 0.83) |
| GSM8K (%) | 85.22 | 87.57 | **+2.35** (0.76 to 3.94) |

Adding the 10,000 new examples (with 932 more replay rows, and 118 steps instead of 26) lifts IFEval, GuideBench and
GSM8K, and brings the IFScale drop. One training run per row. If your use is long lists of things to include, the
smaller stage 3 (`--stage small-stage3`, trained instead of stage 3) has the best IFScale score of the models run on
IFScale, at a cost of 6.68 IFEval points, 5.50 GuideBench points and 2.35 GSM8K points against the final model.
This comparison was made on the test sets, after the final model was fixed; it is not a tuned setting.

## 10. Data checks

- `data.py` rebuilds every training file byte for byte (the sha256 values above), from the five pinned Hugging Face
  files and the row lists in `data_shipped/`.
- No user turn of any training or validation file equals (after collapsing whitespace and case) a prompt of the
  five test sets or the dev set, and none contains an IFEval, GuideBench or GSM8K prompt.
