# Results: Perception Test video QA on NexCloud

All runs use the model `qwen3.8-27b` on one node of 8 H100s (`1x8-h100`). Scores and confidence intervals come from
`evaluate.py score` and `evaluate.py compare` (paired percentile bootstrap over clips, 10,000 resamples, seed 15). Costs
are billed amounts.

Tested with `nextron-cloud` 0.1.0rc57.

## Data

The data are built with `python recipes/multimodal_videoqa/data.py`. The training file is byte-identical to the one
behind these results, and the evaluation files hold the same requests and answers.

Table 1. **Data files** (16 frames per clip).

| File | Clips | Questions | Use |
|---|---|---|---|
| train_16f.jsonl | 1,955 (official train split) | 7,392 | training |
| test_16f.jsonl | 1,000 (validation split) | 3,621 | test |
| dev_16f.jsonl | 300 (validation split) | 1,095 | dev |

**Splits.** The official test split has no public answers, so the test and dev sets come from the validation split:
its clips are sorted and shuffled once (`random.Random(0)`); test takes the first 1,000 clips and dev the next 300. All
questions of a clip stay in one set. Train and validation clips never overlap.

**Samples.** One user turn (16 frames, then the question, its three options in the official order and "Answer with the
option's letter from the given choices directly.") and one assistant turn (the letter). 26,715,768 training tokens per
epoch by NexCloud's count (3,614 per question).

## Training

`python recipes/multimodal_videoqa/train.py --method full` (or `--method lora`) sends these settings.

Table 2. **Training settings.**

| Setting | Full | LoRA |
|---|---|---|
| train_type / learning_rate | full / 1e-5 | lora / 4e-4 |
| LoRA rank / alpha | – | 32 / 64 (NexCloud default) |
| num_train_epochs, batch_size, seed | 3, 64, 42 | same |
| max_seq_len, max_grad_norm | 32,768; 0 (no clipping) | same |
| schedule, warmup, weight decay | NexCloud defaults | same |
| vision encoder | frozen (NexCloud default) | same |

Steps, cost, throughput and time: README, Table 1. Both jobs trained 64 samples a step. The billed
tokens (80,236,008) are 4 tokens per sample per epoch above the estimate (80,147,304): chat-template tokens that the
estimate does not count. Time to a servable model, full / LoRA: queue 11.5 / 0.5 min; start-up 20.6 / 2.4 min (full:
about 18.5 min of one-time preparation of the new image dataset); training 62.5 / 64.5 min; checkpoint saved until it
can be served 10.7 / 4.8 min.

## Evaluation

Evaluation runs `python recipes/multimodal_videoqa/evaluate.py run --job <job> --out <replies> --yes` (or `--base`).
Settings as in the README ("Settings that change the scores"), 8 requests in flight. Every question was answered.

Table 3. **Frames per clip**, untrained model, 3,621 test questions. The 4- and 8-frame files reuse the 16 frames
(8 = f01, f03, …, f15; 4 = f01, f05, f09, f13). Prompt tokens are NexCloud's counts.

| Frames | Accuracy (95% CI) | Unreadable replies (%) | Prompt tokens per question (mean) |
|---|---|---|---|
| 4 | 59.43 (57.70 to 61.19) | 9.72 | 953 |
| 8 | 62.47 (60.67 to 64.24) | 9.56 | 1,842 |
| 16 | 65.29 (63.56 to 67.04) | 7.65 | 3,619 |

Training used 16 frames only.

Table 4. **Test accuracy** (16 frames). "Unseen wording": the 932 test questions whose text (question and options)
does not occur in the training file.

| Model | Accuracy (95% CI) | Unseen wording (932) | Gain over untrained (95% CI) | Unreadable (%) |
|---|---|---|---|---|
| Untrained | 65.29 (63.56 to 67.04) | 66.85 | – | 7.65 |
| LoRA, LR 4e-4, 3 epochs | 83.18 (81.73 to 84.55) | 80.69 | +17.90 (16.09 to 19.74) | 0 |
| Full fine-tuning, LR 1e-5, 3 epochs | 85.17 (83.83 to 86.46) | 82.30 | +19.88 (18.02 to 21.73) | 0 |

Table 5. **By question area**, a breakdown of this run (`evaluate.py compare`).

| Area | Questions | Untrained | LoRA | Full | Full − LoRA (95% CI) |
|---|---|---|---|---|---|
| Memory | 138 | 58.70 | 83.33 | 92.03 | +8.70 (3.80 to 14.08) |
| Abstraction | 1,077 | 55.25 | 75.12 | 78.18 | +3.06 (0.55 to 5.57) |
| Physics | 1,299 | 62.05 | 82.37 | 84.53 | +2.16 (0.16 to 4.15) |
| Semantics | 1,107 | 79.67 | 91.96 | 91.87 | −0.09 (−1.53 to 1.36) |
| All | 3,621 | 65.29 | 83.18 | 85.17 | +1.99 (0.81 to 3.16) |

In this run, full fine-tuning scored higher than LoRA on memory, abstraction and physics, and the two were level on
semantics. The memory area has 138 questions, so its interval is wide.

## Limits

- One training run per method; the confidence intervals cover test sampling, not training runs.
- The learning rates come from our text recipes.
- The test set is a subset of the validation split, not the official test split.
- Perception Test is public and Qwen3.8-27B's pretraining data are not documented, so earlier exposure cannot be ruled
  out; it affects all models alike.
