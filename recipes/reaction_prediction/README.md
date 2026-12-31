# Reaction prediction: forward synthesis and retrosynthesis from SMILES

This recipe fine-tunes Qwen3.8-27B on NexCloud to predict chemical reactions written as SMILES strings. In forward
synthesis the model gets the reactants and answers with the product; in retrosynthesis it gets a product and answers
with the reactants. Pharma and materials teams use this to plan syntheses and screen routes. Prompts and answers follow
the instruction templates of [SMolInstruct](https://huggingface.co/datasets/osunlp/SMolInstruct), with each molecule
inside `<SMILES> ... </SMILES>`. An answer is correct if its RDKit-canonical SMILES equals the reference. The training
data are 1,912,965 reactions from SMolInstruct's train split, and the model is tested on its official test split (8,218
items).

**Full fine-tuning beats LoRA on this task: 56.91% vs 50.24% exact match, +6.67 points (95% CI 5.94 to 7.41).** It is
ahead on both tasks: forward synthesis 74.35% vs 68.73% and retrosynthesis 39.87% vs 32.17%. Both runs train 1 epoch on
one node of 8 H100s, with the same data and settings except the method and learning rate. Full fine-tuning took **5 h 49
min** of training time and LoRA **4 h 12 min**, for **$253.39** per run either way (253.4 million billed tokens).

## Results

**Setup.** 8,218 test items (forward synthesis 4,062, retrosynthesis 4,156), greedy decoding, at most 512 reply tokens.
Confidence intervals (95%) resample test items (paired bootstrap).

![Exact-match accuracy of full fine-tuning and LoRA, overall and by task](results/headline.png)

Figure 1. **Test exact match (%).** The untrained Qwen3.8-27B scores 0.00 in every group under the same evaluation
protocol; it gives no tagged answer on 99.93% of items. Full − LoRA (95% CI): all +6.67 (5.94 to 7.41), forward
synthesis +5.61 (4.65 to 6.57), retrosynthesis +7.70 (6.57 to 8.83).

Full fine-tuning answers 785 items that LoRA misses, and LoRA 237 that full fine-tuning misses (McNemar p = 4.4e-69).

Table 1. **Training.** Billed amounts, from NexCloud's job records.

| | Full fine-tuning | LoRA |
|---|---|---|
| Learning rate | 2e-5 | 2e-4 |
| Steps (1 epoch, batch 512) | 3,745 | 3,745 |
| Billed tokens / charge | 253,384,763 / $253.39 | 253,384,763 / $253.39 |
| Training time | 5 h 49 min | 4 h 12 min |

Full fine-tuning and LoRA cost the same, because NexCloud bills tokens. The full-set LoRA run uses 2e-4 because LoRA's
subset-best rate (8e-4) diverged on longer runs. NexCloud's job notice reports about 510 samples per step (512 asked;
each GPU packs 8,477 tokens), so one epoch is 3,745 steps rather than 3,737; the billed tokens equal exactly one pass
over the file. The same data and evaluation on Gemma-4-26B-A4B (its own learning rates, no clipping) gives full
fine-tuning a larger lead at every data size, up to +11.34 points on the full set (53.33% vs 41.99%). Each method was
trained once, so the intervals cover test sampling only. Details, the learning-rate choice, the data-size runs and the
commands are in [results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.14 and a NexCloud API key. Every command below runs from the root of this repository; data
and replies are written under `recipes/reaction_prediction/`.

```bash
pip install "nextron-cloud>=0.1.0rc57" "rdkit==2026.9.2" "numpy==2.5.5"
export NEXTRON_API_KEY=nk_live_...

# 1. Data (free): downloads SMolInstruct at a pinned revision (692 MB) and builds the train/val/dev/test files.
#    About 1.4 GB of disk at the end (the zip is kept in data/raw/); about 1 h on 4 cores (estimate).
python recipes/reaction_prediction/data.py          # writes recipes/reaction_prediction/data/

# 2. Train: uploads the training and validation files (free), prints the estimate and stops;
#    --yes creates the job and waits until the model can be served.
python recipes/reaction_prediction/train.py --method full          # or --method lora
python recipes/reaction_prediction/train.py --method full --yes    # PAID: $253.39; about 6 h of training plus queue time

# 3. Evaluate: prints the price and stops; --yes serves the model, asks all 8,218 test items, stops the run.
python recipes/reaction_prediction/evaluate.py run --job job_... --out recipes/reaction_prediction/results/full_test.jsonl --yes
python recipes/reaction_prediction/evaluate.py run --job job_... --out recipes/reaction_prediction/results/lora_test.jsonl --yes
python recipes/reaction_prediction/evaluate.py run --base --out recipes/reaction_prediction/results/base_test.jsonl --yes
python recipes/reaction_prediction/evaluate.py score recipes/reaction_prediction/results/full_test.jsonl     # free
python recipes/reaction_prediction/evaluate.py compare recipes/reaction_prediction/results/full_test.jsonl \
    recipes/reaction_prediction/results/lora_test.jsonl                                                  # free; paired CIs
```



**Evaluation time.** About 20 minutes per model: 7 to 14 minutes to load the model, then 7 to 11 minutes for the 8,218
items. An interrupted `evaluate.py run` resumes from the saved replies.

**Our replies.** The fine-tuned models' replies behind Figure 1 ship in `results/replies/` (`full_test.jsonl`,
`lora_test.jsonl`). After step 1, these commands give the numbers above (free):

```bash
python recipes/reaction_prediction/evaluate.py score recipes/reaction_prediction/results/replies/full_test.jsonl
python recipes/reaction_prediction/evaluate.py compare recipes/reaction_prediction/results/replies/full_test.jsonl \
    recipes/reaction_prediction/results/replies/lora_test.jsonl
```

## Settings that change the scores

- **Prompt.** The user turn exactly as stored in `test.jsonl`, no system prompt; thinking mode is not requested.
- **Decoding.** Greedy (temperature 0), one reply, `max_tokens` 512. The fine-tuned replies average 49 tokens (3 LoRA
  replies reach the limit). The untrained model explains at length: 8,184 of its 8,218 replies reach the limit.
- **What the untrained 0.00% is.** The untrained model does not do what the prompt asks: instead of one tagged SMILES
  answer it writes a free-form explanation, so 99.6% of its replies reach the 512-token limit before any answer and
  only 6 of 8,218 contain a `<SMILES>` tag at all. The floor is not only formatting, though. Scoring every
  SMILES-like string anywhere in those replies — inside tags even when unclosed, inside backticks, and on the last
  line, about 13 candidates per reply — still gives 0.01%. So the untrained model does not
  produce the right chemistry either; fine-tuning teaches both the format and the chemistry.
- **Scoring.** The answer is the text between the first `<SMILES>` and the next `</SMILES>`. Answer and reference are
  split into molecules at `.`, canonicalised with RDKit (atom maps cleared, stereochemistry kept) and compared as sets.
  An unparsable answer is a miss. 32 test items have more than one accepted answer (rows with the same task and input).
- **RDKit version.** Canonical SMILES can change between RDKit releases; use the pinned 2026.9.2 for `data.py` and
  `evaluate.py`.
- **Gradient clipping.** Both runs clip gradients at 1.0 (`max_grad_norm`). LoRA at LR 4e-4 diverged on the full
  training set with and without clipping; 2e-4 with clipping trained stably.
- **Run-to-run differences.** Greedy decoding on NexCloud is not bit-identical across runs, so scores can differ
  slightly from Figure 1.

## Experiments to try

**Learning rates.** NexCloud's built-in sweep trains one job per learning rate; without `--yes` it prints each job's
estimate only. The dataset ids are printed by `train.py` (upload `sft_train_100k.jsonl` with `--train-file` for a
cheaper sweep). This is our learning-rate grid for full fine-tuning on the 100,000-sample subset; for LoRA use
`train_type=lora` and sweep `learning_rate=2e-4,4e-4,8e-4,1e-3`. Each 1-epoch job on the subset costs $13.25.

```bash
nextron-cloud sweep --name reaction-lr-full --model qwen3.8-27b --dataset ds_... --layout 1x8-h100 \
    --param train_type=full --param num_train_epochs=1 --param batch_size=512 --param lr_scheduler_type=cosine \
    --param warmup_ratio=0.03 --param weight_decay=0.1 --param max_grad_norm=0 --param seed=42 --param eval_steps=20 \
    --param val_dataset_id=ds_... --grid learning_rate=5e-6,1e-5,2e-5,4e-5      # add --yes to start the jobs
```

`max_grad_norm=0` (no clipping) and `eval_steps=20` reproduce Table 4 in results.md; the full-set runs clip at 1.0.

Score each sweep job on the 4,140 dev items (the official validation split, kept apart from training and test); our rule
was the highest dev exact match (results in [results/results.md](results/results.md), Table 4):

```bash
python recipes/reaction_prediction/evaluate.py run --job job_... --eval-file recipes/reaction_prediction/data/dev_eval.jsonl \
    --out recipes/reaction_prediction/results/<name>_dev.jsonl --yes
```

**More epochs.** Training for more than one epoch is a natural next run: add `--epochs 3` (with `--eval-steps 1122`) to
`train.py`.

## Licences

- Data: SMolInstruct (CC BY 4.0).
- Models: Qwen3.8-27B; Gemma-4-26B-A4B (see their model cards).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
