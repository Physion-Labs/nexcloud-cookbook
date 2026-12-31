# Formal verification: Dafny programs with machine-checked proofs

This recipe fine-tunes Qwen3.8-27B on NexCloud to write verified code in [Dafny](https://dafny.org/), a language whose
compiler proves that a program meets its specification. Each task gives a fixed specification (a method signature with
`requires` and `ensures` clauses, plus the definitions it uses); the model writes the method body and any helper
lemmas or functions, including the loop invariants and assertions the proof needs. A reply counts only if Dafny 4.11
verifies the whole file with the specification unchanged and no assumptions or axioms in the model's code. The
training data are 27,651 such tasks built from published Dafny datasets (Vericoding, ReForm, Formal Disco and
DafnyDisco), and the model is tested on 300 held-out tasks of the
[Vericoding](https://github.com/Beneficial-AI-Foundation/vericoding) Dafny benchmark and 36 tasks of
[AlgoVeri](https://huggingface.co/datasets/zzzzzhy/algoveri).

**Full fine-tuning (FFT) verifies 69.7% of the 300 test tasks, LoRA rank 32 (r32) 65.3%: +4.33 points (95% CI 0.33 to 8.33,
exact McNemar p = 0.041; 24 tasks only FFT solves, 11 only r32).** The advantage concentrates in the
DafnyBench and Verina tasks, where LoRA's misses were mostly incomplete or incorrect loop invariants: FFT
solves 74.7% of these 83 tasks
and r32 62.7%, **+12.0 points, with all 10 tasks that only one model solves going to FFT**. On the 186
translation-style tasks (APPS, HumanEval, NumPy, BigNum) the two methods tie (+0.5). LoRA rank 128 (r128) reaches 68.3%
(+1.33 for FFT). The untrained model solves 40.0%. Each run trains 1 epoch on one node of 8 H100s with
the same data and settings except the method and learning rate (LR), and NexCloud bills both methods at the same per-token
price: **$31.41** per run (31.4 million billed tokens). Training took **45 min** (FFT), **32 min** (r32) and **35 min** (r128).

## Results

**Setup.** 300 test tasks (eight sources) and 36 AlgoVeri tasks, greedy decoding, at most 4,096 reply tokens, every
reply checked by Dafny 4.11.0 in a sandbox. The LR and the number of epochs of each method were chosen on
150 separate dev tasks only; each chosen model then read the test set once. Confidence intervals (95%) are paired
bootstraps over tasks.

![Tasks verified per source for FFT, r32 and r128](results/headline.png)

Figure 1. **Tasks verified per source** (Dafny 4.11) for the three models: the 300 test tasks by source label plus the
36 AlgoVeri tasks; shaded: DafnyBench and Verina, where FFT leads most.

Table 1. **Tasks verified, by source** (`evaluate.py table`). Each test task carries the source label of the
Vericoding benchmark; AlgoVeri is a separate published benchmark, evaluated the same way.

| Source | Tasks | FFT | r32 | r128 | FFT − r32 (pts) | FFT − r128 (pts) | only FFT / only r32 | only FFT / only r128 |
|---|---|---|---|---|---|---|---|---|
| apps | 82 | 50 | 48 | 48 | +2.4 | +2.4 | 7/5 | 7/5 |
| numpy_triple | 63 | 47 | 47 | 51 | 0.0 | −6.3 | 3/3 | 1/5 |
| **dafnybench** | 61 | **47** | 41 | 43 | **+9.8** | +6.6 | **6/0** | 7/3 |
| algoveri | 36 | 5 | 4 | 3 | +2.8 | +5.6 | 2/1 | 2/0 |
| verified_cogen | 31 | 26 | 24 | 26 | +6.5 | 0.0 | 3/1 | 1/1 |
| humaneval | 28 | 17 | 19 | 19 | −7.1 | −7.1 | 0/2 | 1/3 |
| **verina** | 22 | **15** | 11 | 12 | **+18.2** | +13.6 | **4/0** | 4/1 |
| numpy_simple | 8 | 7 | 6 | 6 | +12.5 | +12.5 | 1/0 | 1/0 |
| bignum | 5 | 0 | 0 | 0 | 0.0 | 0.0 | 0/0 | 0/0 |
| **All** | **336** | **214** | 200 | 208 | **+4.17** | +1.79 | 26/12 | 24/18 |

On the 300 Vericoding test tasks: FFT 209, r32 196, r128 205, untrained model 120;
**FFT − r32 +4.33 points (95% CI 0.33 to 8.33, exact McNemar p = 0.041)**, FFT − r128 +1.33 (22 tasks only FFT
verifies, 18 only r128).

On most of the tasks that FFT solves and r32 misses, LoRA's proof fails on a loop invariant that is
incomplete or wrong (15 of 24 tasks; 8 of the 10 DafnyBench and Verina ones); against r128 it is 10 of 22.
Failure categories are in [results/results.md](results/results.md), Table 8.

Table 2. **Training.** Billed amounts, from NexCloud's job records.

| | FFT | r32 | r128 |
|---|---|---|---|
| LR | 1e-5 | 2e-4 | 5e-5 |
| Steps (1 epoch, batch 64) | 431 | 431 | 431 |
| Billed tokens / charge | 31,407,260 / $31.41 | 31,407,260 / $31.41 | 31,407,260 / $31.41 |
| Validation loss, step 36 → 431 | 0.1991 → 0.1593 | 0.1988 → 0.1610 | 0.1974 → 0.1655 |
| Training time | 45 min | 32 min | 35 min |

The LRs and epochs were chosen on the dev set, at 1 and 2 epochs: six LRs scored for FFT, three for r32 (a fourth, 1e-3, diverged) and two for r128 (2e-4 diverged; 4e-4 was stopped)
(results/results.md, Tables 4 and 5). Settings, results by source,
other model sizes and smaller training sets are in [results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.12, Docker (for scoring) and a NexCloud API key. Every command below runs from the root of
this repository; data and replies are written under `recipes/formal_verification_dafny/`.

```bash
pip install "nextron-cloud>=0.1.2" "pyarrow==22.0.0" "numpy==2.2.6"
export NEXTRON_API_KEY=nk_live_...

# 1. Data (free): downloads the pinned sources and builds the training, validation, dev and test files.
#    About 0.9 GB of disk and 3 GB of memory; 1 to 2 minutes after the download.
python recipes/formal_verification_dafny/data.py          # writes recipes/formal_verification_dafny/data/

# 2. Train: uploads the training and validation files (free), prints the estimate and stops;
#    --yes creates the job and waits until the model can be served.
python recipes/formal_verification_dafny/train.py --method full          # or lora-r32, lora-r128
python recipes/formal_verification_dafny/train.py --method full --yes    # PAID: $31.41; about 45 min of training plus queue time

# 3. Evaluate: prints the price and stops; --yes serves the model, asks all 300 test tasks, stops the run.
python recipes/formal_verification_dafny/evaluate.py run --job job_... --set test \
    --out recipes/formal_verification_dafny/results/full_test.jsonl --yes
python recipes/formal_verification_dafny/evaluate.py run --job job_... --set test \
    --out recipes/formal_verification_dafny/results/lora_r32_test.jsonl --yes      # the LoRA job
python recipes/formal_verification_dafny/evaluate.py run --base --set test \
    --out recipes/formal_verification_dafny/results/base_test.jsonl --yes          # the untrained model

# 4. Score (free): builds the Dafny 4.11.0 checker image once, then checks every reply in its own container.
python recipes/formal_verification_dafny/evaluate.py build-image
python recipes/formal_verification_dafny/evaluate.py score recipes/formal_verification_dafny/results/full_test.jsonl \
    recipes/formal_verification_dafny/results/lora_r32_test.jsonl
python recipes/formal_verification_dafny/evaluate.py compare recipes/formal_verification_dafny/results/full_test.scored.jsonl \
    recipes/formal_verification_dafny/results/lora_r32_test.scored.jsonl                         # paired CIs
```

For AlgoVeri use `--set algoveri` with `run` and `score`. With all six verdict files (FFT, r32, r128 on
test and AlgoVeri), `evaluate.py table --test F R32 R128 --algoveri F R32 R128` prints Table 1.

**Evaluation time.** About 10 minutes per model on NexCloud: 3 to 4 minutes to load the model, then about 5 minutes
for the 300 tasks. Scoring takes a few seconds to four minutes per task in one container; `--workers` (default: half
the CPU cores, at most one per 5 GB of memory) sets how many run at once. An interrupted `run` resumes from the saved replies, `score --resume` from
the saved verdicts.

**Our replies.** The replies behind Table 1 ship in `results/replies/` (`full_*.jsonl`, `lora_r32_*.jsonl`,
`lora_r128_*.jsonl`, `base_test.jsonl`), each with its Dafny verdicts (`*.scored.jsonl`). After step 1, these commands
give the numbers above (free; `score` needs Docker and rewrites the verdict files):

```bash
R=recipes/formal_verification_dafny/results/replies
python recipes/formal_verification_dafny/evaluate.py table \
    --test $R/full_test.scored.jsonl $R/lora_r32_test.scored.jsonl $R/lora_r128_test.scored.jsonl \
    --algoveri $R/full_algoveri.scored.jsonl $R/lora_r32_algoveri.scored.jsonl $R/lora_r128_algoveri.scored.jsonl
python recipes/formal_verification_dafny/evaluate.py compare $R/full_test.scored.jsonl $R/lora_r32_test.scored.jsonl
python recipes/formal_verification_dafny/evaluate.py score recipes/formal_verification_dafny/results/replies/full_test.jsonl
```

## Settings that change the scores

- **Prompt.** The user turn exactly as stored in `test.jsonl` (Vericoding's own code-generation prompt: the task file
  with `<vc-helpers>` and `<vc-code>` placeholders, answer as a JSON array of the two fragments), no system prompt;
  thinking mode is not requested.
- **Decoding.** Greedy (temperature 0), one reply, `max_tokens` 4,096. Replies that reach the limit are scored as
  they are: 2 (FFT), 2 (r32) and 4 (r128) of the 300 test replies, and 1, 5 and 8 of the 36
  scored AlgoVeri replies.
- **Scoring.** The checked file is always assembled from the given preamble and specification plus the model's two
  fragments. Dafny 4.11.0 must verify it with 0 errors, 0 time-outs and no warnings (30 s per proof obligation, one
  core), and `dafny audit` must find no assumption or axiom in the model's code; `assume`, `{:axiom}`,
  `{:verify false}`, `decreases *` and similar escapes fail. The full rule list is at the top of `evaluate.py`.
- **Time limits.** Verification is limited per proof obligation, so a much slower CPU can turn a pass into a time-out.
- **Gradient clipping.** All runs clip gradients at 1.0 (`max_grad_norm`, sent with every job).
- **AlgoVeri.** Of AlgoVeri's 77 Dafny tasks, 37 remain after removing tasks whose specification repeats another
  task's and two that overlap the training data (`gcd`, `matrix_multiplication`). One of the 37 (AV0027) does not
  resolve in Dafny 4.11 even with an empty body, so 36 tasks are scored.
- **Run-to-run differences.** Greedy decoding on NexCloud is not bit-identical across runs, so scores can differ
  slightly from Table 1.

## Experiments to try

**LRs.** NexCloud's built-in sweep trains one job per LR; without `--yes` it prints each job's
estimate only ($31.41 per 1-epoch job). Get the dataset ids with `python recipes/formal_verification_dafny/train.py
--method full` (uploads and estimates only; free). This is our grid for FFT; for LoRA use
`train_type=lora`, add `--param lora_rank=32 --param lora_alpha=64` and sweep `learning_rate=2e-4,4e-4,8e-4` (rank 128,
alpha 256: `5e-5,1e-4`).

```bash
nextron-cloud sweep --name dafny-lr-full --model qwen3.8-27b --dataset ds_... --layout 1x8-h100 \
    --param train_type=full --param num_train_epochs=1 --param batch_size=64 --param lr_scheduler_type=cosine \
    --param warmup_ratio=0.03 --param weight_decay=0.1 --param max_grad_norm=1.0 --param max_seq_len=65536 \
    --param seed=42 --param eval_steps=36 --param val_dataset_id=ds_... \
    --grid learning_rate=7e-6,1e-5,1.4e-5,2e-5,2.8e-5,4e-5         # add --yes to start the jobs
```

Score each sweep job on the 150 dev tasks and keep the highest dev pass count (ties: the lower validation loss; our
sweep: [results/results.md](results/results.md), Table 3):

```bash
python recipes/formal_verification_dafny/evaluate.py run --job job_... \
    --eval-file recipes/formal_verification_dafny/data/dev.jsonl \
    --out recipes/formal_verification_dafny/results/<name>_dev.jsonl --yes
python recipes/formal_verification_dafny/evaluate.py score recipes/formal_verification_dafny/results/<name>_dev.jsonl \
    --eval-file recipes/formal_verification_dafny/data/dev.jsonl
```

**Training sources.** `data.py --exclude-source <source>` (repeatable: `reform`, `formal_disco`, `formal_disco_claude`,
`dafny_disco`, `vericoding_train`, `verified_cogen`) writes a training file without that source.

## Limitations

- Each method was trained once; the confidence interval covers the sampling of test tasks, not training runs.
- The main runs use one model size, Qwen3.8-27B.

## Licences

| Data or tool | Used for | Licence |
|---|---|---|
| [Vericoding](https://github.com/Beneficial-AI-Foundation/vericoding) Dafny benchmark | 887 training, 150 dev, 300 test tasks | MIT |
| ↳ its sources: [APPS](https://github.com/hendrycks/apps); [HumanEval](https://github.com/openai/human-eval) and [HumanEval-Dafny](https://github.com/JetBrains-Research/HumanEval-Dafny); [DafnyBench](https://github.com/sun-wendy/DafnyBench) (incl. [Clover](https://github.com/ChuyueSun/Clover)); [Verina](https://github.com/sunblaze-ucb/verina); [NumPy documentation](https://github.com/numpy/numpy); [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | (inside the above) | MIT; MIT and Apache-2.0; Apache-2.0 (Clover MIT); Apache-2.0; BSD-3-Clause; CC BY 4.0 |
| ↳ its verified_cogen source: `proofsynthesis_*` tasks from [verus-proof-synthesis](https://github.com/microsoft/verus-proof-synthesis) (Microsoft) | 53 training, 11 dev, 25 test tasks | MIT |
| ↳ its verified_cogen source: RustBench (via [JetBrains verified-cogen](https://github.com/JetBrains-Research/verified-cogen)) | 34 tasks: 6 test, 4 dev, 24 training | included in Vericoding (MIT) |
| [ReForm Python2Dafny](https://huggingface.co/datasets/Veri-Code/ReForm-Python2Dafny-Dataset) | 5,339 training tasks | MIT (stated in the dataset card) |
| [Formal Disco](https://huggingface.co/datasets/metareflection/formal-disco) | 7,537 training tasks | MIT (stated in the dataset card text) |
| [DafnyDisco](https://huggingface.co/datasets/metareflection/dafny-disco) | 13,888 training tasks | CC BY-SA 4.0 |
| [AlgoVeri](https://huggingface.co/datasets/zzzzzhy/algoveri) | 36 test tasks | Apache-2.0 |
| [Dafny](https://github.com/dafny-lang/dafny) 4.11.0 (with Z3) | scoring | MIT |

`data.py --exclude-source` (see Experiments to try) builds the training file without any of these sources.

- Model: Qwen3.8-27B (see its model card).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
