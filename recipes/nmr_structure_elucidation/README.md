# NMR structure elucidation: molecular structure from experimental NMR spectra

This recipe fine-tunes Qwen3.8-27B on NexCloud to work out a molecule's structure from its experimental NMR data, so
chemists can confirm structures with less expert time. The model gets the molecular formula, the 1H NMR peak list
(shifts, multiplicities, couplings, solvent, field strength) and, when available, the 13C peak list, and answers with
the structure as a SMILES string inside `<SMILES> ... </SMILES>`. An answer is correct if its RDKit-canonical SMILES,
stereochemistry included, equals the reference. The data come from
[NMRexp](https://huggingface.co/datasets/Zenodo-ML/NMRexp-Experimental-NMR-Spectra-16809534), spectra reported in the
supporting information of published papers: 1,373,609 training examples (one 1H spectrum each, 82% with a 13C spectrum)
and a test set of 5,000 molecules whose scaffolds never occur in training.

**Full fine-tuning beats LoRA on this task: 38.84% vs 24.88% exact match, +13.96 points (95% CI 12.78 to 15.16).** It is
ahead with a 13C spectrum (41.85% vs 26.71%) and with the 1H spectrum alone (20.31% vs 13.59%). Both runs train 1 epoch
on one node of 8 H100s, with the same data and settings except the method and learning rate. Full fine-tuning took **7 h
31 min** of training time and LoRA **6 h 21 min**, for **$500.30** per run either way (500.3 million billed tokens).

## Results

**Setup.** 5,000 test molecules (4,301 with a 13C spectrum, 699 with 1H only), greedy decoding, at most 512 reply
tokens. Confidence intervals (95%) resample test items (paired bootstrap).

![Share of test molecules whose exact structure is found: full fine-tuning and LoRA, overall and by spectrum type](results/headline.png)

Figure 1. **Test exact match (%).** The untrained Qwen3.8-27B scores 0.00 in every group under the same evaluation
protocol. Full − LoRA (95% CI): all +13.96 (12.78 to 15.16), with 13C +15.14 (13.83 to 16.44), 1H only +6.72
(4.01 to 9.44).

Full fine-tuning answers 850 molecules that LoRA misses, and LoRA 152 that full fine-tuning misses (McNemar p =
3.3e-118). Ignoring stereochemistry, the scores are 45.08% vs 30.12%. With 100,000 training examples instead of the full
set, the gap is +2.38 (5.20% vs 2.82%); with 1,373,609 it is +13.96.

Table 1. **Training.** Billed amounts, from NexCloud's job records.

| | Full fine-tuning | LoRA |
|---|---|---|
| Learning rate | 2e-5 | 2e-4 |
| Steps (1 epoch, batch 512) | 2,688 | 2,688 |
| Billed tokens / charge | 500,296,894 / $500.30 | 500,296,894 / $500.30 |
| Training time | 7 h 31 min | 6 h 21 min |

NexCloud's job notice reports about 510 samples per step (512 asked; each GPU packs 23,310 tokens), so one epoch is
2,688 steps rather than 2,683; the billed tokens equal exactly one pass over the file. Full fine-tuning and LoRA cost
the same, because NexCloud bills tokens. The learning rates come from the reaction-prediction recipe and were checked on
a 100,000-example subset. Each method was trained once, so the intervals cover test sampling only. Details, the
learning-rate check and the results of a smaller model are in [results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.14 and a NexCloud API key. Every command below runs from the root of this repository; data
and replies are written under `recipes/nmr_structure_elucidation/`.

```bash
pip install "nextron-cloud>=0.1.0rc57" "rdkit==2026.9.2" "pyarrow==26.0.1" "numpy==2.5.5"
export NEXTRON_API_KEY=nk_live_...

# 1. Data (free): downloads NMRexp at a pinned revision (317 MB) and builds the train/val/dev/test files.
#    About 1.3 GB of disk at the end (the download is kept in data/raw/); about 10 min on 4 cores (estimate).
python recipes/nmr_structure_elucidation/data.py          # writes recipes/nmr_structure_elucidation/data/

# 2. Train: uploads the training and validation files (free), prints the estimate and stops;
#    --yes creates the job and waits until the model can be served.
python recipes/nmr_structure_elucidation/train.py --method full          # or --method lora
python recipes/nmr_structure_elucidation/train.py --method full --yes    # PAID: $500.30; about 7.5 h of training plus queue time

# 3. Evaluate: prints the price and stops; --yes serves the model, asks all 5,000 test items, stops the run.
python recipes/nmr_structure_elucidation/evaluate.py run --job job_... --out recipes/nmr_structure_elucidation/results/full_test.jsonl --yes
python recipes/nmr_structure_elucidation/evaluate.py run --job job_... --out recipes/nmr_structure_elucidation/results/lora_test.jsonl --yes
python recipes/nmr_structure_elucidation/evaluate.py run --base --max-hours 1.5 \
    --out recipes/nmr_structure_elucidation/results/base_test.jsonl --yes
python recipes/nmr_structure_elucidation/evaluate.py score recipes/nmr_structure_elucidation/results/full_test.jsonl  # free
python recipes/nmr_structure_elucidation/evaluate.py compare recipes/nmr_structure_elucidation/results/full_test.jsonl \
    recipes/nmr_structure_elucidation/results/lora_test.jsonl                                                  # free; paired CIs
```

**Evaluation time.** About 25 minutes per fine-tuned model: 9 to 10 minutes to load the model, then 13 to 15 minutes for
the 5,000 items. The untrained model writes long replies and needs about 45 minutes for the items, hence `--max-hours
1.5`. An interrupted `evaluate.py run` resumes from the saved replies.

**Our replies.** The fine-tuned models' replies behind Figure 1 ship in `results/replies/` (`full_test.jsonl`,
`lora_test.jsonl`). After step 1, these commands give the numbers above (free):

```bash
R=recipes/nmr_structure_elucidation/results/replies
python recipes/nmr_structure_elucidation/evaluate.py score $R/lora_test.jsonl $R/full_test.jsonl
python recipes/nmr_structure_elucidation/evaluate.py compare $R/full_test.jsonl $R/lora_test.jsonl
```

## Settings that change the scores

- **Prompt.** The user turn exactly as stored in `test.jsonl`, no system prompt; thinking mode is not requested.
- **Decoding.** Greedy (temperature 0), one reply, `max_tokens` 512, 25 prompts per call. The fine-tuned replies average
  40 tokens (1 reply of each model reaches the limit). The untrained model reasons at length: 4,927 of its 5,000 replies
  reach the limit.
- **Scoring.** The answer is the text between the first `<SMILES>` and the next `</SMILES>`. It must be one molecule (no
  `.`) that RDKit can parse; it is canonicalised (stereochemistry kept) and compared with the reference. An unparsable
  answer is a miss.
- **RDKit version.** Canonical SMILES can change between RDKit releases; use the pinned 2026.9.2 for `data.py` and
  `evaluate.py`.
- **Excluded molecules.** `excluded_molecules.txt` lists 200 molecules that were set aside from an earlier, separate
  evaluation. They are removed before splitting and appear in no split.
- **Gradient clipping.** Both runs clip gradients at 1.0 (`max_grad_norm`, sent with every job).
- **Run-to-run differences.** Greedy decoding on NexCloud is not bit-identical across runs, so scores can differ
  slightly from Figure 1.

## Experiments to try

**Learning rates and LoRA rank.** NexCloud's built-in sweep trains one job per learning rate; without `--yes` it prints
each job's estimate only. The dataset ids are printed by `train.py` (upload `sft_train_100k.jsonl` with `--train-file`
for a cheaper sweep). This is our learning-rate grid for full fine-tuning on the 100,000-example subset; for LoRA use
`train_type=lora` and sweep `learning_rate=1e-4,2e-4,4e-4` (add `--param lora_rank=128 --param lora_alpha=256` for rank
128). Each 1-epoch job on the subset costs $36.45.

```bash
nextron-cloud sweep --name nmr-lr-full --model qwen3.8-27b --dataset ds_... --layout 1x8-h100 \
    --param train_type=full --param num_train_epochs=1 --param batch_size=512 --param lr_scheduler_type=cosine \
    --param warmup_ratio=0.03 --param weight_decay=0.1 --param max_grad_norm=1.0 --param seed=42 \
    --param max_seq_len=65536 --param eval_steps=20 --param val_dataset_id=ds_... \
    --grid learning_rate=5e-6,2e-5,4e-5           # add --yes to start the jobs
```

Score each sweep job on the 2,000 dev molecules (scaffolds apart from training and test); our rule was the highest dev
exact match (results in [results/results.md](results/results.md), Table 4):

```bash
python recipes/nmr_structure_elucidation/evaluate.py run --job job_... --eval-file recipes/nmr_structure_elucidation/data/dev_eval.jsonl \
    --out recipes/nmr_structure_elucidation/results/<name>_dev.jsonl --yes
```

## Licences

- Data: NMRexp (CC BY 4.0), Wang, "NMRexp: A database of 3.37 million experimental NMR spectra", Zenodo,
  doi:10.5281/zenodo.16809534.
- Models: Qwen3.8-27B; Qwen3.5-4B in results.md (see their model cards).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
