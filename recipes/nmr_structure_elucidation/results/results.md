# Results: NMR structure elucidation on NexCloud

All runs use one node of 8 H100s (`1x8-h100`); the main runs use `qwen3.8-27b`. Exact-match scores and confidence
intervals come from `evaluate.py score` and `evaluate.py compare` (paired bootstrap over items, 10,000 resamples, seed
15). Costs are billed amounts.

Tested with `nextron-cloud` 0.1.0rc57.

## Data

The data are built with `python recipes/nmr_structure_elucidation/data.py`. With the pinned packages every file is
byte-identical to the one behind these results (`recipes/nmr_structure_elucidation/data/stats.json`:
`matches_reported_files`).

Table 1. **Data files** (NMRexp, revision `3a62c61a`, file `NMRexp_10to24_1_0811_sc_less_than_1.parquet`).

| File | Rows | Use |
|---|---|---|
| sft_train_full.jsonl | 1,373,609 | training |
| sft_val_1k.jsonl | 1,000 (the first 1,000 dev molecules) | validation loss during training |
| dev_eval.jsonl | 2,000 | choosing settings |
| test.jsonl | 5,000 | test |
| sft_train_100k.jsonl | 100,000 (the first 100,000 training rows) | the learning-rate check |

**Examples.** The parquet file holds 2,853,590 NMR records (1,407,560 1H, 1,226,240 13C). Each 1H record is one example:
the molecular formula (computed from the molecule), the 1H peak list and, if the same paper reports a 13C spectrum of
the same molecule, its first 13C peak list; the answer is the canonical isomeric SMILES in `<SMILES> ... </SMILES>`.
Dropped: 13,191 records of multi-fragment molecules, 1 record with an unparsable SMILES, 12,229 exact duplicate examples
and 1,036 examples of 200 molecules set aside before splitting (`excluded_molecules.txt`); no 1H peak list was longer
than 1,500 characters. 1,381,103 examples of 1,157,075 molecules remain. 82.1% of training examples, 83.5% of dev and
86.0% of test have a 13C spectrum. Prompts average 317 tokens in training and 362 in test.

**Splits.** Molecules are grouped by Bemis-Murcko scaffold. Groups with a ring scaffold and at most 50 molecules are
taken whole, in a fixed hashed order, until the test set has 5,000 molecules (1,926 scaffold groups) and then the dev
set 2,000 (786 groups); the 10 left-over molecules of the last groups are in no split. Each test or dev molecule has one
example. Training excludes every example with a test or dev scaffold (7,491) and 3 whose 1H peak list equals a test or
dev one, so no training molecule, scaffold or 1H peak list occurs in test or dev. The test set therefore measures
structures with new scaffolds; it has no acyclic molecules and no very common scaffolds.

## Training

The runs were made with `python recipes/nmr_structure_elucidation/train.py --method full --yes` and
`python recipes/nmr_structure_elucidation/train.py --method lora --yes`.

Table 2. **Training settings.**

| Setting | Full | LoRA |
|---|---|---|
| train_type / learning_rate | full / 2e-5 | lora / 2e-4 |
| num_train_epochs, batch_size, seed | 1, 512, 42 | same |
| schedule, warmup, weight decay, max_grad_norm | cosine, 0.03, 0.1, 1.0 | same |
| max_seq_len, validation | 65,536; sft_val_1k.jsonl every 268 steps | same |

Table 3. **Training outcomes.**

| | Full | LoRA |
|---|---|---|
| Steps | 2,688 | 2,688 |
| Billed tokens / charge ($1.00 per million) | 500,296,894 / $500.30 | same |
| Validation loss, step 268 → 2,688 | 0.2494 → 0.0975 | 0.2946 → 0.1330 |
| Training time | 7 h 31 min | 6 h 21 min |

**Learning rates.** Full 2e-5 and LoRA 2e-4 are the rates of our reaction-prediction recipe (same model, SMILES
answers). They were checked on the 100,000-example subset with 1-epoch runs (196 steps each, $36.45 each, otherwise the
settings of Table 2 with validation every 20 steps), scored on the 2,000 dev molecules (Table 4).

Table 4. **Dev exact match (%)**, 100,000 examples, 1 epoch.

| Full fine-tuning | 5e-6 | 2e-5 (used) | 4e-5 |
|---|---|---|---|
| Dev exact match | 1.65 | 2.80 | 0.15 |

| LoRA | 1e-4 | 2e-4 (used) | 4e-4 | 2e-4, rank 128, alpha 256 |
|---|---|---|---|---|
| Dev exact match | 0.80 | 1.50 | 1.00 | 1.70 |

The full set uses full fine-tuning at 2e-5 and LoRA at 2e-4. Rank 128 did not change LoRA significantly (+0.20, CI −0.35
to 0.75): within noise, so the full set keeps the default rank 32. On this subset every score is below 3% (at most 56 of
2,000 molecules), so differences between neighbouring rates are mostly within noise. No run diverged.

## Evaluation

Evaluation runs `python recipes/nmr_structure_elucidation/evaluate.py run --job <job> --out <replies> --yes` (or
`--base`). Each request is the test row's user turn exactly as stored, with no system prompt, sent through NexCloud's
batch `sample` call 25 items at a time: temperature 0, one reply, max_tokens 512.

Table 5. **Test results (%).** Exact match on canonical SMILES; validity = answers that parse as one molecule; formula
match = the answer has the given molecular formula; Tanimoto = mean Morgan-fingerprint similarity (radius 2, 2,048
bits) to the reference, 0 for an invalid answer; all over all 5,000 items.

| Model | Exact match | Exact match, no stereo | Validity | Formula match | Tanimoto | No tagged answer |
|---|---|---|---|---|---|---|
| Untrained | 0.00 | 0.00 | 1.30 | 0.02 | 0.002 | 98.54 |
| LoRA | 24.88 | 30.12 | 96.34 | 68.32 | 0.597 | 0.02 |
| Full fine-tuning | 38.84 | 45.08 | 97.76 | 76.78 | 0.705 | 0.02 |

Table 6. **Paired differences** (`evaluate.py compare` for the exact-match rows; the validity row applies the same
paired bootstrap and McNemar test to whether each reply is a valid molecule).

| Full fine-tuning − LoRA | Points | 95% CI | Items only full / only LoRA got right | McNemar p |
|---|---|---|---|---|
| All | +13.96 | 12.78 to 15.16 | 850 / 152 | 3.3e-118 |
| With 13C (4,301) | +15.14 | 13.83 to 16.44 | 778 / 127 | 8.5e-115 |
| 1H only (699) | +6.72 | 4.01 to 9.44 | 72 / 25 | 1.9e-6 |
| All, no stereo | +14.96 | 13.74 to 16.20 | 909 / 161 | 4.2e-127 |
| Valid molecule returned | +1.42 | 0.78 to 2.04 | 165 / 94 | 1.2e-5 |

Against the untrained model: full fine-tuning +38.84 (37.50 to 40.18), LoRA +24.88 (23.66 to 26.06); the untrained
model gets no item right. On the 2,000 dev molecules the gap is similar: full 33.25 vs LoRA 18.40 (+14.85, 13.00 to
16.75).

**What changed.** The untrained model reasons about the spectrum in prose: 4,927 of 5,000 replies reach the 512-token
limit, and only 73 contain a tagged answer. Both fine-tuned models answer with one tagged SMILES (40 tokens on average)
that nearly always parses. Full fine-tuning gets more answers exactly right and more with the right formula; LoRA more
often answers with a valid but wrong molecule (71.46% vs 58.92%).

**Training data.** The same settings and learning rates on the 100,000-example subset (1 epoch), scored on the same
5,000 test molecules:

Table 7. **Test exact match (%) by training-set size.**

| Training examples | Full fine-tuning | LoRA | Full − LoRA (95% CI) |
|---|---|---|---|
| 100,000 | 5.20 | 2.82 | +2.38 (1.80 to 2.98) |
| 1,373,609 | 38.84 | 24.88 | +13.96 (12.78 to 15.16) |

**Smaller model.** The same data, settings and test set on a smaller Qwen model, each method at the learning rate
it scored best with (ties: the lower rate) on the dev set in the same kind of 100,000-example check (each training run
once):

Table 8. **Smaller model** (test exact match, %).

| Model | Full fine-tuning (LR) | LoRA (LR) | Full − LoRA (95% CI) |
|---|---|---|---|
| qwen3.5-4b | 35.34 (4e-5) | 23.52 (4e-4) | +11.82 (10.66 to 12.98) |
| qwen3.8-27b (above) | 38.84 (2e-5) | 24.88 (2e-4) | +13.96 (12.78 to 15.16) |

Each method was trained once.

## Limits

- One training run per method; the confidence intervals cover test sampling, not training runs.
- The learning rates come from the reaction-prediction recipe and were checked on a 100,000-example subset (Table 4).
- Exact match with greedy decoding and one answer per item, on a scaffold split; not comparable with random-split
  results.
- NMRexp is public and Qwen3.8-27B's pretraining data are not documented, so earlier exposure cannot be ruled out; it
  affects both methods alike.
