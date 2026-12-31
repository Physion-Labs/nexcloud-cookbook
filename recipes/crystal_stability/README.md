# Crystal stability: energy above the convex hull from a crystal structure

This recipe fine-tunes Qwen3.8-27B on NexCloud to predict how stable a crystal is from its structure: a large scientific
regression task, here used to compare full fine-tuning with LoRA. The target is the energy above the convex hull
(E_hull, in eV/atom): 0 means stable; above 0, the crystal is less stable than some mix of other compounds, and the
higher the value, the less stable it is. The prompt gives the formula, the lattice parameters and each site's element
and fractional coordinates; the model answers `ANSWER: <number>`. The training data are 1,500,000 DFT-relaxed structures
from [Alexandria](https://huggingface.co/datasets/atom-int-team/alexandria) (PBE), and the model is tested on 5,000
crystals whose formulas never occur in training.

**Full fine-tuning beats LoRA on this task: mean absolute error 0.037 vs 0.046 eV/atom, 19% lower (−0.0088 eV/atom,
95% CI −0.0102 to −0.0075).** Full fine-tuning puts 77.0% of predictions within 0.05 eV/atom of the DFT value and LoRA
70.7%. Against the baselines the gain is far larger: full fine-tuning has **87% lower error than a constant guess**
(MAE 0.292, 18.8% within 0.05 eV/atom) and **90% lower than the untrained model** (MAE 0.360, 21.6%). Both runs train
1 epoch on one node of 8 H100s, with the same data and settings except the method and learning rate. NexCloud bills
both methods at the same per-token price: **$614.07** per run (614.1 million billed tokens). Training took **8 h 35
min** (full fine-tuning) and **7 h 47 min** (LoRA). With 100,000 training samples instead of 1,500,000, the errors are
about 2.7–2.9 times higher (0.107 vs 0.124 eV/atom); full fine-tuning is lower at both sizes.

## Results

**Setup.** 5,000 test crystals (2,934 formulas), greedy decoding, at most 32 reply tokens; every reply gave a number.
Confidence intervals (95%) are paired bootstraps; for the MAE they resample whole formulas, since crystals of one
formula are not independent.

![Share of test crystals predicted within a given error: full fine-tuning, LoRA and a constant guess](results/headline.png)

Figure 1. **Test results.** Share of the 5,000 test crystals predicted within each absolute error; MAE in the legend.
The constant guess predicts 0.177 eV/atom (the median of the 5,020,666-entry training pool) for every crystal. Full −
LoRA: MAE −0.0088 eV/atom (95% CI −0.0102 to −0.0075); within 0.05 eV/atom +6.3 points (5.1 to 7.4).

Table 1. **Baselines.** The same 5,000 test crystals; the untrained model is Qwen3.8-27B with no fine-tuning.

| | MAE (eV/atom) | Within 0.05 eV/atom |
|---|---|---|
| Constant guess (0.177 eV/atom) | 0.292 | 18.8% |
| Untrained, zero-shot (prompt as stored, 32 reply tokens) | 0.360 | 21.6% |
| Untrained, one-shot (one training example first, 1,024 reply tokens) | 0.348 | 22.4% |
| LoRA | 0.046 | 70.7% |
| Full fine-tuning | 0.037 | 77.0% |

Every untrained reply parses, but the model has the format without the physics: it answers `ANSWER: 0.0` for 4,947 of
the 5,000 crystals (4,025 with the one-shot example), so it scores worse than the constant guess. We did not compare
against a dedicated materials model (CHGNet, M3GNet, MACE).

Table 2. **Training.** Billed amounts, from NexCloud's job records.

| | Full fine-tuning | LoRA |
|---|---|---|
| Learning rate | 2e-5 | 2e-4 |
| Steps (1 epoch, batch 512) | 2,940 | 2,940 |
| Billed tokens / charge | 614,063,464 / $614.07 | 614,063,464 / $614.07 |
| Validation loss, step 293 → 2,940 | 0.3809 → 0.3152 | 0.3892 → 0.3307 |
| Training time | 8 h 35 min | 7 h 47 min |

NexCloud's job notice reports about 510 samples per step (512 asked; each GPU packs 26,200 tokens), so one epoch is
2,940 steps rather than 2,930; the billed tokens equal exactly one pass over the file. The learning rates were set
before the runs and checked on a 100,000-sample subset (Table 3 in results.md). Each method was trained once, so the
intervals cover test sampling only. Settings, the 100,000-sample comparison and the learning-rate sweep are in
[results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.14 and a NexCloud API key. Every command below runs from the root of this repository; data
and replies are written under `recipes/crystal_stability/`.

```bash
pip install "nextron-cloud>=0.1.0rc57" "pyarrow==26.0.1" "numpy==2.5.5"
export NEXTRON_API_KEY=nk_live_...

# 1. Data (free): downloads Alexandria at a pinned revision (30 parquet files, 4.93 GB) and builds the files.
#    About 6.2 GB of disk and 10 GB of memory; a few minutes on 8 cores after the download.
python recipes/crystal_stability/data.py          # writes recipes/crystal_stability/data/

# 2. Train: uploads the training and validation files (free), prints the estimate and stops;
#    --yes creates the job and waits until the model can be served.
python recipes/crystal_stability/train.py --method full          # or --method lora
python recipes/crystal_stability/train.py --method full --yes  # PAID: $614.07; about 8.5 h of training plus queue time

# 3. Evaluate: prints the price and stops; --yes serves the model, asks all 5,000 test items, stops the run.
python recipes/crystal_stability/evaluate.py run --job job_... \
    --out recipes/crystal_stability/results/full_test.jsonl --yes
python recipes/crystal_stability/evaluate.py run --job job_... \
    --out recipes/crystal_stability/results/lora_test.jsonl --yes   # the LoRA job
python recipes/crystal_stability/evaluate.py score recipes/crystal_stability/results/full_test.jsonl     # free
python recipes/crystal_stability/evaluate.py compare recipes/crystal_stability/results/full_test.jsonl \
    recipes/crystal_stability/results/lora_test.jsonl                                               # free; paired CIs
```

**Evaluation time.** About 15 to 22 minutes per model: 8 to 10 minutes to load the model, then 7 to 12 minutes for the
5,000 items. An interrupted `evaluate.py run` resumes from the saved replies.

**Our replies.** The fine-tuned models' replies behind Figure 1 ship in `results/replies/` (`full_test.jsonl`,
`lora_test.jsonl`). After step 1, these commands give the numbers above (free):

```bash
python recipes/crystal_stability/evaluate.py score recipes/crystal_stability/results/replies/full_test.jsonl \
    recipes/crystal_stability/results/replies/lora_test.jsonl
python recipes/crystal_stability/evaluate.py compare recipes/crystal_stability/results/replies/full_test.jsonl \
    recipes/crystal_stability/results/replies/lora_test.jsonl
```

## Settings that change the scores

- **Prompt.** The user turn exactly as stored in `test.jsonl`, no system prompt; thinking mode is not requested.
- **Decoding.** Greedy (temperature 0), one reply, `max_tokens` 32. Both fine-tuned models answer with one line,
  `ANSWER: x.xxx`.
- **Scoring.** The prediction is the first number after `ANSWER:` on the last line that contains it. A reply
  without a number counts as the constant guess (0.17674096 eV/atom) in the MAE and as a miss within 0.05 eV/atom.
- **Targets.** Training answers are rounded to 3 decimals (at most 0.0005 eV/atom off); scoring uses the unrounded
  value.
- **Gradient clipping.** Both runs clip gradients at 1.0 (`max_grad_norm`, sent with every job).
- **Run-to-run differences.** Greedy decoding on NexCloud is not bit-identical across runs, so scores can differ
  slightly from Figure 1.

## Experiments to try

**Learning rates.** NexCloud's built-in sweep trains one job per learning rate; without `--yes` it prints each job's
estimate only. Get the dataset ids with `python recipes/crystal_stability/train.py --train-file
recipes/crystal_stability/data/sft_train_100k.jsonl --eval-steps 20` (uploads and estimates only; free). This is our
grid for full fine-tuning on the 100,000-sample subset; for LoRA use `train_type=lora` and
sweep `learning_rate=1e-4,2e-4,4e-4`. Each 1-epoch job on the subset costs $40.94.

```bash
nextron-cloud sweep --name crystal-lr-full --model qwen3.8-27b --dataset ds_... --layout 1x8-h100 \
    --param train_type=full --param num_train_epochs=1 --param batch_size=512 --param lr_scheduler_type=cosine \
    --param warmup_ratio=0.03 --param weight_decay=0.1 --param max_grad_norm=1.0 --param max_seq_len=65536 \
    --param seed=42 --param eval_steps=20 --param val_dataset_id=ds_... \
    --grid learning_rate=5e-6,2e-5,4e-5           # add --yes to start the jobs
```

When the sweep jobs have finished (`nextron-cloud report --tag sweep:crystal-lr-full --table`), score each
sweep job on the 2,000 dev crystals (formulas in neither training nor test) and pick the lowest dev MAE
(our sweep: [results/results.md](results/results.md), Table 3):

```bash
python recipes/crystal_stability/evaluate.py run --job job_... \
    --eval-file recipes/crystal_stability/data/dev_eval.jsonl \
    --out recipes/crystal_stability/results/<name>_dev.jsonl --yes
```

## Licences

- Data: Alexandria (CC BY 4.0).
- Model: Qwen3.8-27B (see its model card).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
