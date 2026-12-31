# Results: reaction prediction on NexCloud

The main runs use the model `qwen3.8-27b`; the last section repeats the recipe on `gemma-4-26b-a4b`. Every run uses one
node of 8 H100s (`1x8-h100`). Exact-match scores and confidence intervals come from `evaluate.py score` and `evaluate.py
compare` (paired bootstrap over items, 10,000 resamples, seed 20261121). Costs are billed amounts.

Tested with `nextron-cloud` 0.1.0rc57.

## Data

The data are built with `python recipes/reaction_prediction/data.py`. With the pinned packages every file is
byte-identical to the one behind these results (`recipes/reaction_prediction/data/stats.json`:
`matches_reported_files`).

Table 1. **Data files** (SMolInstruct, revision `b3e02800`, forward synthesis and retrosynthesis only).

| File | Source split | Rows |
|---|---|---|
| sft_train_full.jsonl | train | 1,912,965 (forward 971,232 + retro 941,733) |
| sft_val_1k.jsonl | validation | 1,000 (500 + 500) |
| dev_eval.jsonl | validation | 4,140 |
| test.jsonl | test | 8,218 (forward 4,062 + retro 4,156) |
| sft_train_100k.jsonl | train | 100,000 (50,000 + 50,000), for the learning-rate sweep |

**Splits.** The test split is used whole and unchanged. Training drops 45 rows with an unparsable SMILES and 534
forward-synthesis rows whose product is a validation or test product; no training reaction is identical to a test
reaction. The dev set drops 1 row whose product is a test product.

**Training samples.** One user turn (the SMolInstruct template with the input molecule in `<SMILES> ... </SMILES>`) and
one assistant turn (the template's answer sentence with the output molecule in the same tags). 253,384,763 tokens per
epoch.

## Training

The runs were made with `python recipes/reaction_prediction/train.py --method full --yes` and `python
recipes/reaction_prediction/train.py --method lora --yes`.

Table 2. **Training settings.**

| Setting | Full | LoRA |
|---|---|---|
| train_type / learning_rate | full / 2e-5 | lora / 2e-4 |
| num_train_epochs, batch_size, seed | 1, 512, 42 | same |
| schedule, warmup, weight decay, max_grad_norm | cosine, 0.03, 0.1, 1.0 | same |
| max_seq_len, validation | 65,536; sft_val_1k.jsonl every 374 steps | same |

Table 3. **Training outcomes.**

| | Full | LoRA |
|---|---|---|
| Steps | 3,745 | 3,745 |
| Billed tokens / charge ($1.00 per million) | 253,384,763 / $253.39 | same |
| Validation loss, step 374 → 3,745 | 0.1014 → 0.0555 | 0.1191 → 0.0667 |
| Training time | 5 h 49 min | 4 h 12 min |

**Learning rates.** Each method's learning rate was first chosen on the dev set (4,140 items) with 1-epoch runs on the
100,000-sample subset, without gradient clipping: the highest dev exact match.

Table 4. **Dev exact match (%)**, 100,000 samples, 1 epoch.

| Full fine-tuning | 5e-6 | 1e-5 | **2e-5** | 4e-5 |
|---|---|---|---|---|
| Dev exact match | 22.39 | 26.96 | **28.60** (chosen) | 27.71 |

| LoRA | 2e-4 | 4e-4 | **8e-4** | 1e-3 |
|---|---|---|---|---|
| Dev exact match | 23.09 | 25.27 | **28.50** (chosen) | 0.00 (training diverged) |

Table 5. **Growing the data** (test exact match, %, 1 epoch; full fine-tuning at 2e-5 throughout).

| Training data | Full | LoRA (learning rate) | Full − LoRA (95% CI) | Charge per run |
|---|---|---|---|---|
| 100,000 | 27.31 | 27.20 (8e-4) | +0.11 (−0.52 to 0.74) | $13.25 |
| 100,000 | 27.31 | 24.30 (4e-4) | +3.01 (2.36 to 3.66) | $13.25 |
| 400,000 | 40.30 | 37.73 (4e-4) | +2.57 (1.89 to 3.26) | $52.94 |
| 1,912,965 | 56.91 | 50.24 (2e-4, clipped) | +6.67 (5.94 to 7.41) | $253.39 |

More data helps both methods. At LoRA's dev choice the two tie on 100,000 samples; on the full set full fine-tuning
leads by 6.67. At the same LoRA learning rate (4e-4), the gap did not change from 100,000 to 400,000 samples (−0.44, 95%
CI −1.39 to 0.47), so the full-set gap mixes the effects of more data, the lower LoRA learning rate and clipping. The
100,000 and 400,000 runs were not clipped.

LoRA's higher learning rates diverged on longer runs, so the full-set LoRA run uses 2e-4. Both full-set runs clip
gradients at 1.0; full fine-tuning keeps its dev choice, 2e-5.



## Evaluation

Evaluation runs `python recipes/reaction_prediction/evaluate.py run --job <job> --out <replies> --yes` (or `--base`).
Each request is the test row's user turn exactly as stored, with no system prompt, sent through NexCloud's batch
`sample` call 250 items at a time: temperature 0, one reply, max_tokens 512.

Table 6. **Test results (%).** Exact match on RDKit-canonical SMILES; LlaSMol exact match compares InChI strings instead
(the metric of the SMolInstruct paper); validity = answers that parse as SMILES, over all items.

| Model | Exact match: all / forward / retro | LlaSMol exact match (all) | Validity | No tagged answer |
|---|---|---|---|---|
| Untrained | 0.00 / 0.00 / 0.00 | 0.00 | 0.07 | 99.93 |
| LoRA | 50.24 / 68.73 / 32.17 | 50.82 | 99.79 | 0.04 |
| Full fine-tuning | 56.91 / 74.35 / 39.87 | 57.52 | 99.83 | 0.00 |

Table 7. **Paired differences** (`evaluate.py compare`; per task, Holm-adjusted McNemar p over the two tasks).

| Full fine-tuning − LoRA | Points | 95% CI | Items only full / only LoRA got right | p |
|---|---|---|---|---|
| All | +6.67 | 5.94 to 7.41 | 785 / 237 | 4.4e-69 |
| Forward synthesis | +5.61 | 4.65 to 6.57 | 324 / 96 | 5.4e-30 |
| Retrosynthesis | +7.70 | 6.57 to 8.83 | 461 / 141 | 2.7e-40 |

Against the untrained model: full fine-tuning +56.91 (55.83 to 57.96), LoRA +50.24 (49.14 to 51.33).

**What changed.** The untrained model explains the reaction in prose: 8,184 of 8,218 replies reach the 512-token limit,
and only 6 contain a tagged answer. Both fine-tuned models answer with one tagged SMILES in a short sentence (49 tokens
on average).

## Same recipe on Gemma-4-26B-A4B (mixture of experts)

The same data, prompts, scorer and settings, on `gemma-4-26b-a4b` ($0.50 per million tokens), without gradient clipping.
Run it with the learning rates below:

```bash
python recipes/reaction_prediction/train.py --model gemma-4-26b-a4b --method full --lr 8e-5 --max-grad-norm 0 --yes  # PAID: $137.37
python recipes/reaction_prediction/train.py --model gemma-4-26b-a4b --method lora --lr 4e-4 --max-grad-norm 0 --yes  # PAID: $137.37
python recipes/reaction_prediction/evaluate.py run --base --model gemma-4-26b-a4b \
    --out recipes/reaction_prediction/results/gemma_base_test.jsonl --yes
```

For the 100,000-sample runs add `--train-file recipes/reaction_prediction/data/sft_train_100k.jsonl --eval-steps 20`
(full 8e-5, LoRA 8e-4); for the 3-epoch rows use `--epochs 3 --eval-steps 59`. The untrained model (`evaluate.py run
--base --model gemma-4-26b-a4b`) scores 0.00 (no tagged answer on 99.49% of items).

Table 8. **Gemma dev exact match (%)**, 100,000 samples, 1 epoch.

| Full fine-tuning | 1e-5 | 2e-5 | 4e-5 | **8e-5** |
|---|---|---|---|---|
| Dev exact match | 11.52 | 16.33 | 19.71 | **22.42** (chosen) |

| LoRA | 2e-4 | 4e-4 | **8e-4** | 1e-3 |
|---|---|---|---|---|
| Dev exact match | 9.30 | 13.38 | **16.76** (chosen) | 15.10 |

Table 9. **Gemma test exact match (%)**, full fine-tuning 8e-5.

| Training data, epochs | Full | LoRA (learning rate) | Full − LoRA (95% CI) | Charge per run |
|---|---|---|---|---|
| 100,000, 1 epoch | 22.10 | 17.18 (8e-4) | +4.92 (4.20 to 5.66) | $7.19 |
| 100,000, 3 epochs | 33.29 | 27.51 (8e-4) | +5.78 (4.95 to 6.63) | $21.55 |
| 400,000, 1 epoch | 38.34 | 30.52 (8e-4) | +7.82 (7.03 to 8.62) | $28.71 |
| 1,912,965, 1 epoch | 53.33 | 41.99 (4e-4) | +11.34 (10.50 to 12.19) | $137.37 |

Full fine-tuning leads at every size, and the gap grows with the data: full set minus 100,000 samples (1 epoch) +6.42
(95% CI 5.28 to 7.58). At the same LoRA learning rate (8e-4), the gap grew from 100,000 to 400,000 samples by +2.91 (95%
CI 1.84 to 3.99). The full-set LoRA run uses 4e-4 because 8e-4 diverged there; 4e-4 scored lower on dev at 100,000
samples, so part of the growth may come from the learning rate.

Table 10. **Gemma by task** (test exact match, %).

| Run | Forward: full / LoRA (gap) | Retro: full / LoRA (gap) |
|---|---|---|
| 100,000, 3 epochs | 47.00 / 40.25 (+6.75) | 19.90 / 15.06 (+4.84) |
| 400,000, 1 epoch | 54.65 / 44.83 (+9.82) | 22.40 / 16.53 (+5.87) |
| 1,912,965, 1 epoch | 70.41 / 59.23 (+11.18) | 36.65 / 25.14 (+11.50) |

**A larger LoRA.** LoRA at rank 128 (alpha 64; 8e-4 chosen on dev, 17.66 vs 12.80 at 4e-4) scores 17.16 on test after 1
epoch on 100,000 samples, the same as rank 32 (17.18; −0.02, 95% CI −0.56 to 0.51). Full fine-tuning stays ahead by
+4.94 (4.22 to 5.68).

**Stability.** On the full set, LoRA at 8e-4 diverged (training loss 0.10 to 17.0 at step 1,190) and scored 2.45, so the
reported run uses 4e-4. No full fine-tuning run diverged.

**Routed experts.** NexCloud's LoRA adapts every linear layer of the language model except the routed experts of a
mixture-of-experts model; full fine-tuning trains all weights. This applies to `gemma-4-26b-a4b`, which is a mixture
of experts. `qwen3.8-27b`, the model of the headline result above, is dense, so LoRA adapts all of its linear layers
there and the gap on Qwen is not explained by skipped experts.

## Limits

- One training run per method; the confidence intervals cover test sampling, not training runs.
- The learning rates were chosen on a 100,000-sample subset. LoRA's higher learning rates diverged on longer runs, so
  the full-set LoRA run uses 2e-4.
- SMolInstruct and its USPTO reactions are public and the pretraining data of Qwen3.8-27B and Gemma-4-26B-A4B are not
  documented, so earlier exposure cannot be ruled out; it affects both methods alike.
- Exact match with greedy decoding, one answer per item; the SMolInstruct paper reports beam search, so its numbers are
  not directly comparable.
