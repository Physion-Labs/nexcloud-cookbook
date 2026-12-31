# Distillation: a 4B model that writes verified Dafny, taught by a 27B model

This recipe distills a large model into a small one on NexCloud for verified code in [Dafny](https://dafny.org/), a
language whose compiler proves that a program meets its specification. Each task gives a fixed specification (a
method signature with `requires` and `ensures` clauses, plus the definitions it uses); the model writes the method
body and any helper lemmas or functions, including the loop invariants and assertions the proof needs. A reply counts
only if Dafny 4.11 verifies the whole file with the specification unchanged and no assumptions or axioms in the
model's code.

The recipe has three stages:

1. **Teacher.** Qwen3.8-27B is fully fine-tuned on 27,651 tasks with verified reference ("gold") solutions, built from
   published Dafny datasets (Vericoding, ReForm, Formal Disco and DafnyDisco).
2. **Teacher answers.** The teacher answers every training task 4 times, and the Dafny 4.11 verifier keeps only answers
   that check. 15,102 tasks get a verified teacher answer that differs from the gold one.
3. **Student.** Qwen3.5-4B is fully fine-tuned on the gold solutions plus the 15,102 verified teacher answers
   (42,753 rows).

The models are tested on 300 held-out tasks of the [Vericoding](https://github.com/Beneficial-AI-Foundation/vericoding)
Dafny benchmark.

**The 4B student verifies 185 of the 300 test tasks (61.67%), 88.5% of what its 27B teacher verifies (209, 69.67%), at
about a seventh of the size.** Before training, the 4B model verifies 7; trained on the gold solutions alone, it
verifies 172. In a matched test on the same prompts, verified teacher answers beat a second pass over the gold
answers, **91 vs 77** of 150 dev tasks. Training costs **$31.41** (teacher) and **$9.83** (student) at list price;
the teacher answers, which took about 12.6 hours to generate, ship with the recipe.

## Results

**Setup.** 300 test tasks (eight sources), greedy decoding, at most 4,096 reply tokens, every reply checked by
Dafny 4.11.0 in a sandbox. The settings of each run were fixed before the test set was read, and each model read the
test set once. The matched test uses 150 separate dev tasks. Confidence intervals (95%) are paired bootstraps over
tasks (10,000 resamples, seed 0); p-values are exact McNemar tests on the tasks only one model verifies.

![Held-out Vericoding tasks verified: untrained 4B, gold-only 4B, distilled 4B student, 27B teacher](results/headline.png)

Figure 1. **Held-out Vericoding tasks verified** (Dafny 4.11, of 300) for the untrained 4B model, the 4B model trained on gold solutions only, the distilled 4B student and its 27B teacher.

Table 1. **Tasks verified** (held-out test, of 300; `evaluate.py table`).

| Model | Tasks verified |
|---|---|
| Qwen3.5-4B, untrained | 7 (2.33%) |
| Qwen3.5-4B, gold solutions only | 172 (57.33%) |
| **Qwen3.5-4B student (gold + teacher answers)** | **185 (61.67%)** |
| Qwen3.8-27B teacher | 209 (69.67%) |

- Student − gold-only: +4.33 points, 95% CI [0.33, 8.33], exact McNemar p = 0.047. The two runs also differ in rows,
  steps and LR, so this measures the whole recipe; Table 2 isolates the targets.
- Student vs teacher: 88.5% of the teacher's count; −8.00 points, 95% CI [−12.00, −4.00], p = 0.0002.

Table 2. **Matched test: gold vs verified teacher targets** (dev, 150 tasks). Both runs continue the gold-only 4B model
on the same 4,096 training prompts with the same settings; one trains on the gold answers, the other on the teacher's
verified answers.

| | Gold targets | Teacher targets |
|---|---|---|
| Dev tasks verified (of 150) | 77 | **91** |
| Teacher − gold | | **+9.33 points, 95% CI [3.33, 15.33], p = 0.0043** |

Table 3. **Training.** From NexCloud's job and inference run records; costs are list price × billed tokens.

| Stage | Model | Rows | Steps (1 epoch) | Billed tokens | Time | List price |
|---|---|---|---|---|---|---|
| 1. Teacher | Qwen3.8-27B | 27,651 | 431 | 31,407,260 | 45 min 10 s | $31.41 |
| 2. Teacher answers | teacher (inference run) | 27,651 tasks × 4 tries | | in results.md | 12.6 h | |
| 3. Student | Qwen3.5-4B | 42,753 | 667 | 49,171,853 | 13 min 28 s | $9.83 |
| Comparison: gold-only 4B | Qwen3.5-4B | 27,651 | 431 | 31,407,260 | 8 min 32 s | $6.28 |
| Comparison: matched, gold / teacher | Qwen3.5-4B | 4,096 each | 57 each | 5,220,173 / 5,090,722 | 1 min 35 s / 1 min 36 s | $1.04 / $1.02 |

Training stages 1 and 3 together: 80,579,113 billed tokens, $41.24 at list price. Results by source, why the
matched runs fail, settings and generation details are in
[results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.12, Docker (for scoring) and a NexCloud API key. Every command below runs from the root of
this repository; data and replies are written under `recipes/dafny_distillation/`.

```bash
pip install "nextron-cloud==0.3.1" "pyarrow==22.0.0" "numpy==2.2.6"
export NEXTRON_API_KEY=nk_live_...

# 0. Checker (free): builds the Dafny 4.11.0 checker image once (used by generate.py and evaluate.py).
python recipes/dafny_distillation/evaluate.py build-image

# 1. Data (free): downloads the pinned sources and builds the gold training, validation, dev and test files.
#    Most of the time goes to fetching the 1,030 Vericoding reference solutions one file at a time from GitHub;
#    every file is checked against its pinned sha256.
python recipes/dafny_distillation/data.py build                  # writes recipes/dafny_distillation/data/

# 2. Teacher: uploads the files (free; a ready NexCloud dataset with the same sha256 is reused), prints the
#    job estimate and stops;
#    --yes creates the job and waits until the model can be served.
python recipes/dafny_distillation/train.py teacher
python recipes/dafny_distillation/train.py teacher --yes         # PAID: $31.41; about 45 min of training plus queue time
```

**3. Teacher answers.** Skip this step to use the shipped answers (`data_shipped/teacher_answers.jsonl.gz`, 15,102 rows,
the ones behind the results above). To make your own, start within **7 days** of training the teacher: NexCloud
keeps a fine-tuned model servable for 7 days. `sample` serves the teacher job directly in an inference run (no
download, no deploy step) and asks every task 4 times; `score` and `select` run the Dafny checker locally.

```bash
python recipes/dafny_distillation/generate.py sample --job job_...                       # free: price quote only
python recipes/dafny_distillation/generate.py sample --job job_... --max-hours 20 --yes  # PAID: 12.6 hours in the reference run*
python recipes/dafny_distillation/generate.py score                                      # free, Docker
python recipes/dafny_distillation/generate.py select                                     # free, Docker
```

\* The reference runs (1,239 s + 44,084 s) also answered 3,253 extra tasks that this recipe does not use.

Sampling at temperature 0.8 is not deterministic, so a new run gives a similar, not identical, set of answers.

```bash
# 4. Student data (free): gold rows + one row per verified teacher answer, plus the two matched files.
python recipes/dafny_distillation/data.py student                # shipped answers
#   or: python recipes/dafny_distillation/data.py student --teacher-answers recipes/dafny_distillation/data/teacher_answers.jsonl

# 5. Student and the gold-only comparison. Without --yes each prints the estimate and stops (free upload).
python recipes/dafny_distillation/train.py student               # estimate only
python recipes/dafny_distillation/train.py student --yes         # PAID: $9.83; about 13 min of training
python recipes/dafny_distillation/train.py baseline --yes        # PAID: $6.28; about 9 min of training
# Each finished job prints its loss / val_loss summary and billed charge (saved to data/jobs/<job id>.json).
python recipes/dafny_distillation/train.py report                # free: table of the recipe's jobs
nextron-cloud report --tag dafny_distillation --table             # the same table from the CLI

# 6. Evaluate: prints the price and stops; --yes serves the model, asks all 300 test tasks, stops the run.
python recipes/dafny_distillation/evaluate.py run --job job_... --set test --out recipes/dafny_distillation/results/student_test.jsonl --yes
python recipes/dafny_distillation/evaluate.py run --job job_... --set test --out recipes/dafny_distillation/results/gold_only_test.jsonl --yes
python recipes/dafny_distillation/evaluate.py run --job job_... --set test --out recipes/dafny_distillation/results/teacher_test.jsonl --yes
python recipes/dafny_distillation/evaluate.py run --base --model qwen3.5-4b --set test \
    --out recipes/dafny_distillation/results/base_test.jsonl --yes          # the untrained model, served directly

# 7. Score (free): checks every reply in its own container; then the tables.
python recipes/dafny_distillation/evaluate.py score recipes/dafny_distillation/results/student_test.jsonl \
    recipes/dafny_distillation/results/gold_only_test.jsonl recipes/dafny_distillation/results/teacher_test.jsonl \
    recipes/dafny_distillation/results/base_test.jsonl
python recipes/dafny_distillation/evaluate.py table --dir recipes/dafny_distillation/results
python recipes/dafny_distillation/evaluate.py compare recipes/dafny_distillation/results/student_test.scored.jsonl \
    recipes/dafny_distillation/results/gold_only_test.scored.jsonl                # paired CI and McNemar
```

**Matched test (Table 2; Tables 4 and 5 of results.md).** Both runs continue the gold-only job (`from_job`), so no checkpoint moves.

```bash
python recipes/dafny_distillation/train.py matched --targets gold --from-job job_<gold-only> --yes      # PAID: $1.04
python recipes/dafny_distillation/train.py matched --targets teacher --from-job job_<gold-only> --yes   # PAID: $1.02
python recipes/dafny_distillation/evaluate.py run --job job_... --set dev --out recipes/dafny_distillation/results/matched_gold_dev.jsonl --yes
python recipes/dafny_distillation/evaluate.py run --job job_... --set dev --out recipes/dafny_distillation/results/matched_teacher_dev.jsonl --yes
python recipes/dafny_distillation/evaluate.py score --set dev recipes/dafny_distillation/results/matched_gold_dev.jsonl \
    recipes/dafny_distillation/results/matched_teacher_dev.jsonl
```

An interrupted `run` or `sample` resumes from the saved replies; `score --resume` keeps the saved verdicts.
`train.py <stage> --print-params` prints a job's settings without any call.

**Reference replies.** The replies behind the tables ship in `results/replies/` (base, gold-only, student and teacher on
test; matched gold and teacher on dev), each with its Dafny verdicts (`*.scored.jsonl`). This prints the test and matched tables
(free, no Docker):

```bash
python recipes/dafny_distillation/evaluate.py table
```

## Settings that change the scores

- **Prompt.** The user turn exactly as stored (Vericoding's own code-generation prompt; the answer is a JSON array of
  the helper and code fragments), no system prompt, thinking not requested.
- **Decoding.** Greedy (temperature 0), one reply, `max_tokens` 4,096.
- **Scoring.** The checked file is assembled from the given preamble and specification plus the model's two fragments.
  Dafny 4.11.0 must verify it with 0 errors, 0 time-outs and no warnings (30 s per proof obligation, one core), and
  `dafny audit` must find no assumption or axiom in the model's code. The full rule list is at the top of `evaluate.py`.
  Verification is limited per proof obligation, so a much slower machine can turn a pass into a time-out.

## Experiments to try

- **Your own teacher answers.** Retrain the teacher, run `generate.py`, and train the student on your answers
  instead of the shipped ones (step 3). The shipped 15,102 come from one sampling run.
- **More tries per task.** `generate.py` uses 4 tries per task; more tries may find verified answers for more tasks, at more inference time (untested here).
- **Training sources.** `data.py build --exclude-source <source>` (repeatable: `reform`, `formal_disco`,
  `formal_disco_claude`, `dafny_disco`, `vericoding_train`, `verified_cogen`) writes a training file without that
  source. The matched files need the full gold file.
- **Student LR.** NexCloud's built-in sweep trains one student job per LR; without `--yes` it prints each job's
  estimate only. `python recipes/dafny_distillation/train.py student` prints the training and validation dataset ids
  (uploads and estimates only; free). Then pick on the 150 dev tasks:

```bash
nextron-cloud sweep --name dafny-student-lr --model qwen3.5-4b --dataset ds_... \
    --param train_type=full --param num_train_epochs=1 --param batch_size=64 --param lr_scheduler_type=cosine \
    --param warmup_ratio=0.03 --param weight_decay=0.1 --param max_grad_norm=1.0 --param seed=42 \
    --param max_seq_len=65536 --param eval_steps=56 --param val_dataset_id=ds_... \
    --grid learning_rate=5e-6,1e-5,2e-5                          # add --yes to start the jobs
nextron-cloud report --tag sweep:dafny-student-lr --table        # settings, losses, tokens and charge side by side
python recipes/dafny_distillation/evaluate.py run --job job_... --set dev \
    --out recipes/dafny_distillation/results/lr_<lr>_dev.jsonl --yes   # then evaluate.py score on that file
```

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
| Shipped teacher answers (`data_shipped/teacher_answers.jsonl.gz`) | 15,102 student rows | per row, the licence of the task's source (`licence` field): 9,248 MIT, 5,854 CC BY-SA 4.0 (DafnyDisco tasks); redistributing those 5,854 rows (or a student file containing them) requires CC BY-SA 4.0 attribution and share-alike |
| [Dafny](https://github.com/dafny-lang/dafny) 4.11.0 (with Z3) | scoring and filtering | MIT |

- Models: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (teacher) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (student), both Apache 2.0 (each model card and LICENSE file, checked 2026-12-30). The licence places no limit on using the teacher's outputs to train another model; the shipped teacher answers are model output on the tasks above and keep each task's licence.
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
