# Instruction following: a small model whose replies keep to length, format and wording rules

This recipe fully fine-tunes the base model [OLMo-3-7B](https://huggingface.co/allenai/Olmo-3-1025-7B) on NexCloud
to follow instructions such as "answer in fewer than 50 words", "use exactly 3 bullet points" or "do not use any
commas", and is checked on knowledge and maths with MMLU and GSM8K. It trains in three stages; each starts from the
model the stage before
it made:

| Stage | Teaches | Training data | Tokens | Training time | Cost |
|---|---|---|---|---|---|
| 1 | to chat at all | 93 steps over a 285,585-conversation pool of instruction-following chat (28,478 conversations seen) | 97,504,372 | 26 min 35 s | $48.76 |
| 2 | to follow one or several constraints | 3,892 replies the stage-1 model wrote and a checker verified, plus 3,892 stage-1 conversations | 30,428,070 | 10 min 11 s | $15.22 |
| 3 | more constraint types and combinations | 10,000 published verified examples, plus 3,580 other rows (1,852 published multi-instruction examples and 1,728 replayed from stages 1 and 2) | 7,694,990 | 3 min 27 s | $3.85 |
| **All** | | | **135,627,432** | **40 min 13 s** | **$67.83** |

Cost is at NexCloud's list price for full fine-tuning of OLMo-3-7B ($0.50 per million training tokens); training time
excludes queueing.

**On IFEval the final model passes 413 of 539 prompts (76.62%), against 157 (29.13%) for the untrained model
(+47.50 points, 95% CI 42.67 to 52.32).** On GuideBench (3 of its 6 categories: price, hallucination and summary), whose
tasks require an answer in an exact JSON
format, the final model gets 448 of 618 right against 30 for the untrained model; 582 of the untrained model's replies
run to the token limit and 587 have no usable answer (on the yes/no price tasks it gets 0 of 442, where guessing would
get about 221), so most of this gain is learning to answer in the required format, which is what instruction-following
training is for. On MMLU, whose prompt asks for the option's letter directly, the final model scores 61.23% against
12.44% for the untrained model; read for the answer it commits to wherever it appears in the reply, the untrained
model scores about 41% (61% on the two thirds of questions where it commits to one), so most of the MMLU gain is
learning to answer as asked, which is what instruction-following training is for, rather than new knowledge. GSM8K
rises from 82.03% to 87.57% (+5.53, CI 3.41 to 7.66). Most of these gains come in stage 1, the chat stage (Results).

## Results

**Setup.** Every model gets the same single user message per item, no examples. NexCloud renders it with the same chat
template for every model, OLMo-3-Instruct's, which adds a default system line ("You are a helpful function-calling AI
assistant. You do not currently have access to any functions.") when no system message is given; the training rows were
rendered the same way. The untrained base model has no chat template of its own and often repeats that line in its reply
(for example in 422 of 618 GuideBench replies). The untrained OLMo-3-7B is served directly by name, without training.
Decoding is greedy,
one reply per item, at most 4,096 reply tokens (IFScale 8,192). The stage-1 learning rate and which instruction types
get 16 samples were chosen on 300 separate dev prompts; the stage-2 and stage-3 settings were set without a dev
comparison. No setting was chosen on a test set. Confidence intervals (95%) are paired
bootstraps over items.

![IFEval, GuideBench, IFScale, MMLU and GSM8K for the untrained and fine-tuned OLMo-3-7B](results/headline.png)

Figure 1. **Scores on the five benchmarks**, untrained OLMo-3-7B → after the three stages (Table 1). The untrained
MMLU and GuideBench bars are low mainly because the untrained model does not answer in the asked format: read for the
answer it commits to, it scores about 41% on MMLU, and most of its GuideBench replies run to the token limit.

Table 1. **Scores** (`evaluate.py score`). Strict scoring everywhere (results.md, section 2). Bold marks
the final model, not the best value in each row.

| Benchmark | Untrained | After stage 1 | After stage 2 | After stage 3 (final) |
|---|---|---|---|---|
| [IFEval](https://huggingface.co/datasets/google/IFEval), prompts passed / 539 | 157 (29.13%) | 338 (62.71%) | 369 (68.46%) | **413 (76.62%)** |
| [GuideBench](https://github.com/Dlxxx/GuideBench) (3 of 6 categories), correct / 618 | 30 (4.85%) | not run | 378 (61.17%) | **448 (72.49%)** |
| GuideBench, replies with an invalid format | 587 | not run | 7 | **19** |
| [IFScale](https://github.com/DistylAI/distylai.github.io), words included (%) | 32.30 | not run | 68.96 | **59.67** |
| [MMLU](https://huggingface.co/datasets/cais/mmlu), 14,042 questions (%) | 12.44 | 60.51 | 60.52 | **61.23** |
| MMLU, answer the reply commits to (%) | 41.48 | 60.56 | 60.53 | **61.24** |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k), 1,319 problems (%) | 82.03 | 86.13 | 86.88 | **87.57** |

IFScale counts a word by the rule that reproduces IFScale's published per-run scores; under the stricter rule in
IFScale's code the final model scores 59.33 and the untrained one 10.15 (results.md, section 5). How each benchmark is
scored, the per-benchmark breakdowns and the paired tests are in [results/results.md](results/results.md).

## The three stages

Each stage below says why it is there, what its training file holds, the command, the settings and what it changed.
`data.py` writes all three training files (Quick start, step 1). Settings shared by every stage: full fine-tuning, linear learning-rate schedule with 3% warmup, weight decay 0, AdamW betas
0.9 / 0.95, gradient clipping 1.0, maximum sequence length 65,536 (no conversation is cut), seed 42.

### Stage 1: chat

**Why.** The untrained OLMo-3-7B has never seen a chat format. Given a question it keeps writing: 367 of all 541
IFEval replies and 582 of its 618 GuideBench replies run to the 4,096-token limit. Before it can follow
constraints it has to answer and stop.

**Data.** `stage1_train.jsonl`, 285,585 conversations, in a fixed order:

| Source | Conversations | Licence |
|---|---|---|
| [nvidia/Nemotron-Instruction-Following-Chat-v1](https://huggingface.co/datasets/nvidia/Nemotron-Instruction-Following-Chat-v1), `chat_if` | 259,020 | ODC-BY 1.0 |
| the same dataset, `structured_outputs` | 4,899 | CC BY 4.0 |
| Aya conversations in many languages, as included in [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | 21,666 | ODC-BY (Tülu 3); Apache 2.0 (Aya) |

The stage trains for 93 steps, about a tenth of the file (28,478 conversations). `stage1_val.jsonl` holds 1,996 more
conversations from the same sources for validation.

**Command.**

```bash
python recipes/instruction_following/train.py --stage 1          # estimate (free)
python recipes/instruction_following/train.py --stage 1 --yes    # PAID: $48.76
```

**Settings.** Learning rate 8e-5, 93 steps (`max_steps`), batch size left to NexCloud's default (it fills each step
by tokens); validation every 9 steps. The learning rate was chosen on the dev prompts (results.md, section 8).

**Result.** IFEval 157 → 338 of 539 (+33.58 points, CI 28.76 to 38.22), MMLU 12.44% → 60.51%, GSM8K 82.03% →
86.13%. Replies now end instead of running to the length limit.

### Stage 2: verified constraint replies written by the stage-1 model

**Why.** After stage 1 the model chats, but fails 201 of the 539 IFEval prompts. Constraint prompts with a checker
let it learn from its own successes: ask each prompt several times, keep only the replies the checker passes, and
train on them.

**Data.** `stage2_train.jsonl`, 7,784 conversations, shuffled:

| Rows | Conversations | Source of the prompt | Licence |
|---|---|---|---|
| stage-1 model's replies to one-instruction prompts, passed by the checker | 2,203 | [allenai/RLVR-IFeval](https://huggingface.co/datasets/allenai/RLVR-IFeval) | ODC-BY |
| stage-1 model's replies to prompts with 2 to 5 instructions, passed by the checker | 1,689 | [UniLu/IF_multi_constraints_upto5_SFT](https://huggingface.co/datasets/UniLu/IF_multi_constraints_upto5_SFT) | ODC-BY |
| conversations from `stage1_train.jsonl` (replay, so that general chat is kept) | 3,892 | stage 1 | as stage 1 |

How the 3,892 replies were made: the stage-1 model answered each of 3,635 prompts 8 times (16 times for the
instruction types where it was furthest behind
[OLMo-3-7B-Instruct-SFT](https://huggingface.co/allenai/Olmo-3-7B-Instruct-SFT) on the dev prompts) at temperature
0.6. Of the replies that ended on their own and passed every instruction under Google's official IFEval checker, at
most 2 per prompt were kept (3 for 2 prompts that appear twice in the source). These replies ship in
`data_shipped/generated_rows.jsonl.gz`. To make your own instead,
`generate.py` repeats the sampling and checking with your stage-1 model (Quick start, step 2b; your rows and scores
will differ somewhat).

**Command.**

```bash
python recipes/instruction_following/train.py --stage 2 --from-job <stage-1 job> --yes    # PAID: $15.22
```

**Settings.** Starts from the stage-1 model (`from_job`). Learning rate 4e-5, 2 epochs (30 steps), batch size left to
NexCloud's default; validation on `stage1_val.jsonl` every 8 steps.

**Result.** IFEval 338 → 369 (+5.75 points, CI 2.41 to 9.09); MMLU and GSM8K unchanged within noise (+0.01, CI
-0.39 to 0.41; +0.76, CI -0.83 to 2.35).
Section 9 of results.md shows what the 1,689 multi-instruction rows add.

### Stage 3: published verified examples

**Why.** Stage 2 covers only the instruction types and combinations its 3,635 prompts contain. Two public datasets
offer many more examples whose replies can be checked with the same IFEval checker.

**Data.** `stage3_train.jsonl`, 13,580 conversations:

| Rows | Conversations | Source | Licence |
|---|---|---|---|
| new examples, 9,000 with several instructions and 1,000 with one | 8,927 | [argilla/ifeval-like-data](https://huggingface.co/datasets/argilla/ifeval-like-data), `filtered` | Qwen licence (see Licences) |
| | 1,073 | [ramendik/kimify-ifeval-like](https://huggingface.co/datasets/ramendik/kimify-ifeval-like) | MIT |
| multi-instruction examples with published replies | 1,852 | UniLu/IF_multi_constraints_upto5_SFT | ODC-BY |
| one-instruction replies written by the stage-1 model (part of stage 2's) | 450 | stage 2 | ODC-BY (prompts) |
| conversations from `stage1_train.jsonl` (replay) | 1,278 | stage 1 | as stage 1 |

No training prompt in any of the three stages matches a test prompt.

**Command.**

```bash
python recipes/instruction_following/train.py --stage 3 --from-job <stage-2 job> --yes    # PAID: $3.85
```

**Settings.** Starts from the stage-2 model. Learning rate 2e-5, 2 epochs, batch size 232 (118 steps); no validation
file.

**Result.** IFEval 369 → 413 (+8.16 points, CI 4.45 to 11.87), GuideBench 378 → 448
(+11.33, CI 8.25 to 14.56), MMLU 60.52% → 61.23% (+0.71, CI 0.27 to 1.15), GSM8K 86.88% → 87.57% (+0.68, CI -0.91 to
2.35). **IFScale goes the other way: 68.96 → 59.67 (-9.29, CI -14.47 to -4.20).** With up to 500 words to include,
the stage-3 model more often writes until the 8,192-token limit (139 of 250 reports, against 90 after stage 2).

## Ablations

Two ablations are in [results/results.md](results/results.md) (section 9): stage 2 without its multi-instruction
rows (IFScale 14.69 points lower), and stage 3 without its 10,000 new examples, which has the best IFScale score
(76.22) but is 6.68 points lower on IFEval than the final model.

## Quick start

**Requirements.** Python 3.12 and a NexCloud API key. Every command runs from the root of this repository; data and
replies are written under `recipes/instruction_following/`.

```bash
pip install "nextron-cloud>=0.3.1" "pyarrow==22.0.0" "pandas==2.2.3" \
    "nltk==3.8.1" "langdetect==1.0.9" "absl-py==2.1.0" "immutabledict==4.2.0"
export NEXTRON_API_KEY=nk_live_...

# 1. Data (free): downloads five Hugging Face datasets at pinned revisions (8.6 GB, checked by sha256) and writes
#    the three training files and the validation file, each checked against the reference file.
#    About 5 min after the download.
python recipes/instruction_following/data.py                     # writes recipes/instruction_following/data/

# 2. Train the three stages. Each command uploads its files (free), prints NexCloud's estimate (tokens, steps,
#    settings, warnings, samples cut by max_seq_len, cost) and stops; --yes creates the job, waits until the model
#    can be served and prints the job id for the next stage.
python recipes/instruction_following/train.py --stage 1 --yes                       # PAID: $48.76
python recipes/instruction_following/train.py --stage 2 --from-job job_... --yes    # PAID: $15.22
python recipes/instruction_following/train.py --stage 3 --from-job job_... --yes    # PAID: $3.85
#    Each finished job's losses are printed and saved in data/jobs/. Table of this recipe's jobs (free):
python recipes/instruction_following/train.py report     # same rows as: nextron-cloud report --tag instruction_following --table

# 2b. Optional, instead of the shipped stage-2 replies: write your own with your stage-1 model, then train stage 2 on them.
python recipes/instruction_following/generate.py --job <stage-1 job>                # price (free)
python recipes/instruction_following/generate.py --job <stage-1 job> --yes          # PAID: one inference run
python recipes/instruction_following/train.py --stage 2 --from-job <stage-1 job> \
    --train-file recipes/instruction_following/data/stage2_train_own.jsonl --yes
python recipes/instruction_following/train.py --stage 3 --from-job <that stage-2 job> \
    --train-file recipes/instruction_following/data/stage3_train_own.jsonl --yes     # stage 3 with your replies

# 3. Evaluate (prepare is free and checks every test file; run prints the price, --yes starts one inference run
#    per model and stops it when done).
python recipes/instruction_following/evaluate.py prepare
R=recipes/instruction_following/results/mine
python recipes/instruction_following/evaluate.py run --job <stage-3 job> --out $R/final --yes
python recipes/instruction_following/evaluate.py run --base --out $R/untrained --yes          # served directly

# 4. Score and compare (free)
python recipes/instruction_following/evaluate.py score $R/final $R/untrained
python recipes/instruction_following/evaluate.py compare $R/final $R/untrained
```

The ablations: `data.py --stage ablations` writes their training files; then `train.py --stage single-only
--from-job <stage-1 job>` or `--stage small-stage3 --from-job <stage-2 job>`.

**Reference replies.** Every reply behind the tables here and in results.md ships in `results/replies/<model>/<benchmark>.jsonl.gz` (models:
`untrained`, `stage1`, `stage2`, `stage3`, `ablation_single_only`, `ablation_small_stage3`, and the
learning-rate runs in `stage1_lr_sweep/`). After `evaluate.py prepare`, these give the numbers above (free):

```bash
R=recipes/instruction_following/results/replies
python recipes/instruction_following/evaluate.py score $R/untrained $R/stage1 $R/stage2 $R/stage3
python recipes/instruction_following/evaluate.py compare $R/stage3 $R/untrained
python recipes/instruction_following/evaluate.py score $R/stage1_lr_sweep/* $R/stage1 --bench dev
```

## Settings that change the scores

- **Prompt.** The benchmark's prompt as the only user message; MMLU adds "Answer with the option's
  letter from the given choices directly." and GSM8K "Solve the problem step by step. Write the final answer on the
  last line as: #### <number>" (`benchmarks.py`).
- **Chat template.** NexCloud renders it with the same chat template for every model, OLMo-3-Instruct's, which adds a
  default system line ("You are a helpful function-calling AI assistant. You do not currently have access to any
  functions.") when no system message is given; the training rows were rendered the same way. The untrained base model
  has no chat template of its own and often repeats that line in its reply (for example in 422 of 618 GuideBench
  replies). Nothing is rendered locally.
- **Decoding.** Greedy, one reply, 4,096 tokens (IFScale 8,192). A larger limit may help the untrained model on
  MMLU and GSM8K, whose replies often run to the limit.
- **IFEval checker.** Google's code at a pinned commit, unchanged; `nltk` must be 3.8.x. Results cover 539 prompts
  (see results.md, section 2).

## Experiments to try

**Learning rate of stage 1.** NexCloud's built-in sweep trains one job per value; without `--yes` it prints each
job's estimate only. Get the dataset ids from `train.py --stage 1` (it uploads and estimates; free):

```bash
nextron-cloud sweep --name if-stage1-lr --model olmo-3-7b --dataset ds_... \
    --param train_type=full --param max_steps=93 --param lr_scheduler_type=linear --param warmup_ratio=0.03 \
    --param weight_decay=0 --param adam_beta1=0.9 --param adam_beta2=0.95 --param max_grad_norm=1.0 \
    --param max_seq_len=65536 --param seed=42 --param eval_steps=9 --param val_dataset_id=ds_... \
    --grid learning_rate=5e-5,8e-5,1.2e-4                  # add --yes to start the jobs ($48.76 each)
nextron-cloud report job_... job_... job_...               # settings, losses, tokens and time side by side
```

The reference grid stopped at 8e-5, the best value (results.md, section 8), so a higher rate may do better. Score each job on the dev prompts
(`evaluate.py run --job job_... --bench dev --out recipes/instruction_following/results/mine/lr_<rate> --yes`, then
`evaluate.py score recipes/instruction_following/results/mine/lr_* --bench dev`) and keep the highest.

**A longer stage 1.** Stage 1 sees about a tenth of its file. Raise `max_steps` in `train.py` (the estimate shows
the new cost before anything runs) and compare validation loss and dev score.

**Your own stage-2 rows.** `generate.py` with more samples per prompt (`--k 16`) gives more verified rows.

## Licences

| Data | Used for | Licence |
|---|---|---|
| nvidia/Nemotron-Instruction-Following-Chat-v1 (revision `83dcd3a`) | stage 1 | ODC-BY 1.0 (`chat_if`); CC BY 4.0 (`structured_outputs`) |
| allenai/tulu-3-sft-mixture (revision `b14afda`), Aya part | stage 1 | ODC-BY; Aya: Apache 2.0 |
| allenai/RLVR-IFeval (revision `47c03c7`) | prompts of stage 2 and the dev set | ODC-BY |
| UniLu/IF_multi_constraints_upto5_SFT (revision `c5af322`) | prompts of stage 2, examples of stage 3 | ODC-BY |
| argilla/ifeval-like-data (revision `56505d1`), `filtered` | stage 3 | Qwen licence |
| ramendik/kimify-ifeval-like (revision `09cb767`) | stage 3 | MIT (see below) |
| google/IFEval and Google's IFEval checker | test | Apache 2.0 |
| GuideBench (price, hallucination and summary categories) | test | MIT |
| IFScale | test | MIT (stated in its README) |
| MMLU (cais/mmlu), GSM8K (openai/gsm8k) | test | MIT |

- **Qwen licence.** argilla/ifeval-like-data was generated with Qwen2.5-72B-Instruct and is under its
  [licence](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/LICENSE): if you distribute or make available
  a model trained with it, display "Built with Qwen" or "Improved using Qwen" in the product's documentation, and
  ask Alibaba Cloud for a licence if your product has more than 100 million monthly active users.
- **Model-written replies.** The Nemotron `chat_if` replies were written by GPT-OSS-120B and Qwen3-235B-A22B (the
  dataset card states no further terms). The kimify-ifeval-like dataset (MIT) has replies by Kimi K2 0905
  ([Modified MIT](https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905/blob/main/LICENSE)), prompts from
  HuggingFaceH4/ifeval-like-data (no licence declared). Only row ids ship here.
- Model: OLMo-3-7B, Apache 2.0.
- `data_shipped/` also contains prompt text from allenai/RLVR-IFeval and UniLu (both ODC-BY 1.0), redistributed
  with attribution; the replies in `data_shipped/` and `results/replies/` were written by OLMo-3-7B models.
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
