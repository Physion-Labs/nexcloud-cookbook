# Results: crystal stability on NexCloud

All runs use the model `qwen3.8-27b` on one node of 8 H100s (`1x8-h100`). Scores and confidence intervals come from
`evaluate.py score` and `evaluate.py compare` (paired percentile bootstrap, 10,000 resamples, seed 15). Costs are billed
amounts.

Tested with `nextron-cloud` 0.1.0rc57.

## Data

The data are built with `python recipes/crystal_stability/data.py`. With the pinned packages every file is
byte-identical to the one behind these results (`recipes/crystal_stability/data/stats.json`: `matches_reported_files`).

Table 1. **Data files** (Alexandria PBE 3D, revision `32c5cbbf`).

| File | Rows | Use | Formulas |
|---|---|---|---|
| sft_train_1p5m.jsonl | 1,500,000 | training | – (training pool: 5,020,666 entries, 2,920,500 formulas) |
| sft_val_1k.jsonl | 1,000 (first 1,000 dev rows) | validation loss | – |
| dev_eval.jsonl | 2,000 | dev | 1,182 |
| test.jsonl | 5,000 | test | 2,934 |
| sft_train_100k.jsonl | 100,000 (its first 100,000 rows) | learning-rate sweep | – |

**Entries.** 5,068,744 entries in the source; 39,944 with more than 60 sites are dropped. The rest have single-element
sites, a finite non-negative target and no duplicate structures.

**Splits.** The split key is the reduced formula computed from the sites. Test and dev take whole formulas in a seeded
order, so test, dev and training share no formula. 200 formulas (1,134 entries, listed in `data.py`) are in no split.
The training pool (5,020,666 entries) is shuffled once; the training files are its first 1,500,000 and 100,000 rows.

**Training samples.** One user turn (the prompt) and one assistant turn (`ANSWER: <E_hull, 3 decimals>`). 614,063,464
billed tokens per epoch (409 per sample on average, longest 1,630).

**Targets.** Median of the training pool (5,020,666 entries): 0.17674096 eV/atom (the constant guess).

## Training

The runs were made with `python recipes/crystal_stability/train.py --method full --yes` and
`python recipes/crystal_stability/train.py --method lora --yes`.

Table 2. **Training settings.**

| Setting | Full | LoRA |
|---|---|---|
| train_type / learning_rate | full / 2e-5 | lora / 2e-4 |
| LoRA rank / alpha | – | 32 / 64 (NexCloud default) |
| num_train_epochs, batch_size, seed | 1, 512, 42 | same |
| schedule, warmup, weight decay, max_grad_norm | cosine, 0.03, 0.1, 1.0 | same |
| max_seq_len, validation | 65,536; sft_val_1k.jsonl every 293 steps | same |

Steps, cost, validation loss and training time: README, Table 2.

**Learning rates.** The learning rates (full 2e-5, LoRA 2e-4) were set before the runs. A sweep on the 100,000-sample
subset (1 epoch, 196 steps, same settings except `eval_steps` 20) checked them on the dev set.

Table 3. **Dev MAE (eV/atom)**, 2,000 dev crystals, 100,000 samples, 1 epoch. Lower is better.

| Full fine-tuning | 5e-6 | 2e-5 (used) | 4e-5 |
|---|---|---|---|
| Dev MAE | 0.1059 | 0.1052 | 0.1181 |

| LoRA | 1e-4 | 2e-4 (used) | 4e-4 |
|---|---|---|---|
| Dev MAE | 0.1339 | 0.1184 | 0.1186 |

The full set uses full fine-tuning at 2e-5 and LoRA at 2e-4.

**LoRA rank.** At 2e-4, LoRA with rank 128 (alpha 256) gave dev MAE 0.1242 vs 0.1184 at rank 32 (difference +0.0059
before rounding; 95% CI +0.0017 to +0.0102, formulas resampled), so the full set keeps the default rank 32.

## Evaluation

Evaluation runs `python recipes/crystal_stability/evaluate.py run --job <job> --out <replies> --yes`. Each request is
the test row's user turn exactly as stored, with no system prompt, sent through NexCloud's batch `sample` call 25 items
at a time: temperature 0, one reply, max_tokens 32.

Table 4. **Test results**, 5,000 crystals (2,934 formulas).

| Model | MAE (eV/atom) | Within 0.05 eV/atom (%) | Replies with a number (%) |
|---|---|---|---|
| Constant guess (0.177 eV/atom) | 0.2916 | 18.8 | |
| Untrained, zero-shot (prompt as stored, max_tokens 32) | 0.3596 | 21.6 | 100 |
| Untrained, one-shot (one training example first, max_tokens 1,024) | 0.3483 | 22.4 | 100 |
| LoRA | 0.0459 | 70.7 | 100 |
| Full fine-tuning | 0.0371 | 77.0 | 100 |

The untrained rows serve the base Qwen3.8-27B directly (NexCloud SDK 0.4.0 or later,
`inference.start(model="qwen3.8-27b")`) and use this recipe's own sampling and scoring code: temperature 0, one reply,
no system prompt, every reply within its token limit. `evaluate.py run` itself needs a trained job. The one-shot row
puts the first example of `sft_train_100k.jsonl` (its prompt and `ANSWER:` reply) before each test prompt. The untrained
model answers `ANSWER: 0.0` for 4,947 of the 5,000 crystals (one-shot: 4,025).

Table 5. **Paired differences**, full fine-tuning − LoRA (`evaluate.py compare`).

| Metric | Difference | 95% CI |
|---|---|---|
| MAE (eV/atom), formulas resampled | −0.0088 (19% lower) | −0.0102 to −0.0075 |
| MAE (eV/atom), crystals resampled | −0.0088 | −0.0100 to −0.0077 |
| Within 0.05 eV/atom (points) | +6.3 | +5.1 to +7.4 |

On the 2,000 dev crystals the 1-epoch models give the same order: MAE 0.0367 (full) vs 0.0465 (LoRA).

Table 6. **Training data size**, test set, 1 epoch at the same learning rates (full 2e-5, LoRA 2e-4). The 100,000-sample
runs train on the first 100,000 rows of the 1,500,000-sample file (196 steps, $40.94 per run).

| Training samples | Full MAE | LoRA MAE | Full − LoRA (95% CI, formulas resampled) | Full's MAE lower by |
|---|---|---|---|---|
| 100,000 | 0.1066 | 0.1242 | −0.0175 (−0.0206 to −0.0146) | 14% |
| 1,500,000 | 0.0371 | 0.0459 | −0.0088 (−0.0102 to −0.0075) | 19% |

At 100,000 samples: within 0.05 eV/atom 44.1% (full) vs 39.2% (LoRA).

## Limits

- One training run per method; the confidence intervals cover test sampling, not training runs.
- The learning rates were set before the runs and checked on a 100,000-sample subset (Table 3).
- Alexandria is public and Qwen3.8-27B's pretraining data are not documented, so earlier exposure cannot be ruled out;
  it affects both methods alike.
