# Spatial reasoning for robots: gains on all ten test sets after RL on 1,232 question groups

Robots and their planners need answers to questions like "if the arm moves left, which object is closer?" or "which
dot in camera 2 is the same point as in camera 1?". Qwen4-35B-A3B gets many of them wrong. This recipe trains it
with **one reinforcement-learning run on NexCloud: 60 steps, 1 h 28 min, $12.44**, from public data, and evaluates the
untrained and the trained model on ten spatial-reasoning test sets, seven of them on questions and scenes unlike the
training data.

**With this little data, the model scores higher on all ten test sets.** RL trains on only 1,232 groups (prompts with
their sampled answers). Of the four general spatial test sets (the first four rows of the Results table), three
improve significantly: MMSI-Bench 34.90 → 40.80, CV-Bench 2D 80.32 → 84.14 and CV-Bench 3D 92.83 → 95.33; SpinBench
rises 71.85 → 73.79, which is not significant after correcting for the number of test sets. On SAT's question types
asked about real photos (SAT real), the score goes 47.33 → 77.33.

![Scores on ten spatial-reasoning test sets, untrained vs after RL](results/headline.png)

**How little data it takes.** The pool holds 20,000 questions, but most of them teach nothing: the untrained model
already gets some right every time, and some wrong every time. Every reply to such a question gets the same reward, so
RL has nothing to compare. The recipe keeps only questions whose answers vary:

| | Questions |
|---|---:|
| Pool (SAT synthetic scenes 10,281 + XVR real multi-camera scenes 9,719) | 20,000 |
| After the filter: right 8 of 8 times (4,532) or 0 of 8 times with no reply cut short (1,719) set aside | 13,749 |
| Drawn over 60 steps (48 a step), plus a swapped-option copy of each 2-option SAT question | 4,093 prompts |
| **Trained on**: prompts whose 16 answers got different rewards, at most 40 a step | **1,232 groups** |

A *group* is one prompt with its 16 sampled answers. The 1,232 groups include the swapped copies and questions drawn
more than once, so they hold fewer than 1,232 distinct questions. Questions the model has mastered (or still gets wrong
every time) are removed during the run, so each step spends its compute where the model is still unsure: 40 groups
trained at step 1, 19 at step 20, 6 to 20 a step (11 on average) from step 40 on.

## Results

Greedy answers, thinking off, replies up to 1,024 tokens, the same prompt and the same answer reader for both models;
one inference run per model and test set. Scores in %.

| Test set | Questions | What it tests | Untrained | After RL | Change (paired 95% CI) |
|---|---:|---|---:|---:|---|
| MMSI-Bench | 1,000 | reasoning across several images | 34.90 | **40.80** | +5.90 (+2.50 to +9.30) |
| CV-Bench 2D | 1,438 | spatial relations and counting | 80.32 | **84.14** | +3.82 (+2.16 to +5.49) |
| CV-Bench 3D | 1,200 | depth order and relative distance | 92.83 | **95.33** | +2.50 (+1.33 to +3.67) |
| SpinBench | 2,739 | viewpoint and rotation | 71.85 | **73.79** | +1.94 (+0.22 to +3.61) |
| RefSpatial | 134 | point to a described place in a robot scene | 60.67 | **64.55** | +3.88 (−4.04 to +11.53) |
| RefSpatial, unseen | 51 | the same, the benchmark's unseen split | 44.93 | **54.90** | +9.97 (−2.94 to +23.53) |
| RoboSpatial | 152 | spatial yes/no questions in household robot scenes | 75.66 | **78.95** | +3.29 (−3.29 to +9.87) |
| SAT real | 150 | SAT's question types on real photos | 47.33 | **77.33** | +30.00 (+22.00 to +38.00) |
| SAT synthetic | 4,001 | held-out questions from the training source | 38.17 | **82.08** | +43.91 (+41.89 to +45.84) |
| XVR | 1,866 | the official XVR test set, same tasks as training | 49.73 | **66.67** | +16.93 (+14.31 to +19.61) |

- **General spatial sets** (the first four rows): every one improves. MMSI-Bench, CV-Bench 2D and CV-Bench 3D
  improve significantly after a Holm correction across the seven test sets unlike the training data (exact McNemar test
  on the questions one model got right and the other wrong: MMSI p = 9.4e-4; CV-Bench 2D p = 1.2e-5; CV-Bench 3D
  p = 2.4e-5). SpinBench's +1.94 (p = 0.030 before correction) is not significant after it, and its balanced accuracy
  falls from 74.33% to 71.83% because it answers "A" more often.
- **Robot scenes** (RefSpatial and RoboSpatial): all three go up, by 3.29 to 9.97 points, though the run was not
  trained on pointing or on these scenes. The sets are small (51 to 152 questions), so their confidence intervals are
  wide. The questions are the
  test part of a split of each benchmark by image (`data_shipped/heldout_test_ids.json`); RefSpatial counts the share
  of predicted points inside the target region.
- **Training tasks** (the last three rows): SAT real asks 4 of SAT's 5 training question types (127 of its 150
  questions) with the same 2-option prompt, about real photos (p = 2.0e-11, 48 fixed and 3 broken). SAT synthetic and
  XVR test the same task types as training, on questions and scenes that were never trained on (SAT: its validation
  split; XVR: its official test set, built from scenes XVR's training data does not use: Mobile ALOHA trajectories and
  WildRGB-D boat scenes).
- SAT real and SAT synthetic count a question as right only if it is answered correctly with its options in **both**
  orders, so a model that always picks "A" scores 0, not 50. The untrained model gives the same letter for both orders
  on 69 of 150 SAT real questions (54 of them "B"), the trained model on 10. Scored per order, SAT real rises 70.33 →
  80.67 and SAT synthetic 65.40 → 84.69, so most of the +30.00 and +43.91 comes from the model dropping that letter
  habit.

**Cost.** RL runs on NexCloud pay for tokens. The run used 22,074,578 training tokens, 4,441,869 sampled tokens and
7,867,254 prompt tokens (none of them cached): $8.83 + $2.67 + $0.94 = **$12.44** at list price (40, 60 and 12 cents per
million tokens), and the run took 1 h 28 min (NexCloud's record of the run, which includes the dev checks). Before an
evaluation run starts, `evaluate.py run` shows the most it can hold; it prints the bill when the run ends.

**During training** the script checks the 2,552-question dev set every 20 steps (greedy, for the log only; this run
selects nothing on it). Each SAT dev question counts only when both option orders are right:

| Step | XVR dev | SAT dev (both orders) | Mean |
|---:|---:|---:|---:|
| 20 | 64.10 | 49.30 | 56.70 |
| 40 | 69.23 | 75.78 | 72.51 |
| 60 | 71.37 | 86.27 | 78.82 |

The untrained model's dev score was only measured with replies capped at 256 tokens (40.60), so it is not in this table.
Per-benchmark details and every reply: [results/results.md](results/results.md). The reference run's per-step log and
dev log are in [results/run_log/](results/run_log/).

## The recipe

**Data (`data.py`).** Two public datasets, both with answers that can be checked exactly:
[SAT](https://huggingface.co/datasets/array/SAT) (synthetic indoor scenes: action consequences, action sequences,
goal aiming, object movement, perspective, other) and [XVR](https://huggingface.co/datasets/Jaehwisong/XVR) (real
multi-camera robot and object scenes: matching points, objects and directions across views; 8 task types used). Each
question is multiple choice or names one item. SAT questions that share an image with SAT's validation split, or
repeat one of its questions, were removed before anything else. The recipe ships the ids of the 20,000 pool questions and the
2,552 dev questions; `data.py` downloads both datasets at pinned revisions and rebuilds the files byte for byte.

**The filter.** The untrained model answered each pool question 8 times (temperature 1.0, up to 256 tokens). The recipe ships
the counts (`data_shipped/filter_counts.jsonl.gz`); `train.py --filter` recomputes them inside the RL run instead
(160,000 more sampled replies, so a higher cost than the $12.44 above; give it `--max-hours 8`).

**The RL loop (`train.py`).** The script runs the loop; NexCloud runs the model, sampling and training.

| Setting | Value |
|---|---|
| Model | `qwen4-35b-a3b`, from the base model, images on |
| Questions per step | 48: a question type uniformly at random (14 types), then a question of that type |
| Swapped options | every 2-option SAT question is also asked with A and B swapped (14 to 33 copies; 62 to 81 prompts a step in all) |
| Answers per prompt | 16, temperature 1.0, up to 1,024 tokens |
| Reward | 1 right, 0 wrong; −1 if cut at 1,024 tokens; replies over 768 tokens lose up to 1 point, in proportion |
| Trained per step | the first 40 prompts whose answers got different rewards |
| Update | PPO loss, group-normalized advantage, clip 0.8 to 1.28, learning rate 2e-6, 8 optimizer steps per batch |
| Removal | a question whose 16 answers were all right or all wrong (none cut) is removed for the rest of the run |
| Steps | 60; NexCloud saves the step-60 weights |

The reward uses the same answer readers as the evaluation (`benchmarks.answer_of`), after keeping only the inside of an
`<answer>` tag if the reply has one; XVR answers go through the XVR authors' own answer parser.

**NexCloud features used**

- `client.rl.estimate`: a free quote (the hold for the time cap, token prices, whether the balance covers it).
- `client.rl.start(..., images=True, max_hours=5, idle_timeout=3600)`: the run stops itself at the cap or when idle.
- `client.datasets.upload_images`: the 51,062 images (1.81 GB) are uploaded and checked once, before the run starts,
  so the run is not billed while they upload; `live.add_images(..., dataset_id=...)` hands them to the run.
- `live.sample(prompts, n=16, ...)` and `live.train(batch, rewards, loss="ppo", advantage="normalized", ...)`: you
  decide which samples to train on and with what reward, and the selection logic stays in your own Python.
- `live.finish()` saves the weights; the run id is the model id for inference.
- Inference runs (`client.inference.start`) serve the untrained model directly (`model=`) and the trained one by its
  run id (`job_id=`), behind an OpenAI-compatible endpoint.
- `connect(log_dir=...)` keeps NexCloud's own metrics and sampled rollouts next to your logs.
- After the run, `client.rl.metrics(run_id)` gives NexCloud's record of every step (train.py prints the mean reward
  per step and saves it as `rl_metrics.json`), and `client.rl.rollouts(run_id, step=N)` shows the best and worst
  group of replies of step N, a quick check that a rising reward comes with better answers.
- After each inference run stops, `client.jobs.billing(run_id)` gives its charge and tokens by kind; evaluate.py
  prints it and saves it as `billing_<run id>.json` next to the replies.

## Quick start

**Requirements.** Python 3.12 and a NexCloud API key. Every command runs from the root of this repository.

```bash
pip install "nextron-cloud==0.3.1" "openai==1.59.7" "pillow==13.0.0" "pyarrow==26.0.1" "numpy==2.1.3"
export NEXTRON_API_KEY=nk_live_...

# 1. Training data (free): downloads SAT and XVR at pinned revisions (about 88 GB, checked by sha256; XVR's images
#    are spread over all 38 image shards) and writes pool.jsonl, dev.jsonl and 51,062 images (1.81 GB), each checked
#    against the reference file. About 12 min after the downloads.
python recipes/robotics_spatial_rl/data.py                       # writes recipes/robotics_spatial_rl/data/

# 2. Test sets (free): downloads the ten benchmarks at pinned revisions and builds every test file and image, each
#    checked against the files behind the reported numbers (about 4.7 GB).
python -I recipes/robotics_spatial_rl/evaluate.py prepare

# 3. Train: prints the quote and stops; --yes starts the RL run, prints each step and the run id at the end.
python recipes/robotics_spatial_rl/train.py
python recipes/robotics_spatial_rl/train.py --yes                # PAID: about $12.44 at list price, 1.5 h
#    (a new --yes is a new run: there is no resume; logs go to results/run/, use --out for another folder)

# 4. Evaluate: run prints the price; --yes starts one inference run per model and stops it when done.
R=recipes/robotics_spatial_rl/results/mine
python -I recipes/robotics_spatial_rl/evaluate.py run --job rl_... --out $R/final --yes
python -I recipes/robotics_spatial_rl/evaluate.py run --base --out $R/untrained --yes   # served directly

# 5. Score and compare (free)
python -I recipes/robotics_spatial_rl/evaluate.py score $R/final $R/untrained
python -I recipes/robotics_spatial_rl/evaluate.py compare $R/final $R/untrained
```

**Reference replies.** Every reply behind the Results table ships in `results/replies/{untrained,final}/<benchmark>.jsonl.gz`.
After `evaluate.py prepare`, these give the numbers above (free):

```bash
R=recipes/robotics_spatial_rl/results/replies
python -I recipes/robotics_spatial_rl/evaluate.py score $R/final $R/untrained
python -I recipes/robotics_spatial_rl/evaluate.py compare $R/final $R/untrained
```

## Settings that change the scores

- **Reading the answer.** The untrained model often answers in a sentence ("The answer is B because...") where the
  question asks for a letter. Both models are scored with the same lenient reader, which takes the letter from such
  sentences. With a strict reader that accepts only a bare letter, the untrained model would score 54.52 on CV-Bench
  2D, 65.92 on CV-Bench 3D, 42.67 on SAT real and 66.45 on RoboSpatial; the trained model answers these sets with a bare letter (RoboSpatial: a bare yes or no), so its
  scores do not change. The lenient reader is the conservative choice for the gains above.
- **CV-Bench 2D** above is plain accuracy over its 1,438 questions. CV-Bench's official 2D score averages its two
  image sources: 79.67 untrained, 83.73 after RL. (For 3D the two are the same.)
- **Reply budget.** Replies are capped at 1,024 tokens, in training and evaluation; a cut reply counts as wrong.
  The untrained model had 5 cut replies on MMSI, 1 on RefSpatial and 10 on XVR; the trained model none.

## Experiments to try

- **Fresh questions for more steps.** From step 40 only 6 to 20 prompts a step (11 on average) still carried a signal. A longer run
  needs more pool questions (the shipped pool is 20,000 out of 45,297 eligible), or harder ones.
- **Add your own task.** Any question with a checkable answer fits the same loop: add rows with `_meta.answer` and a
  reader for its answers.

## Licences

| Data | Licence |
|---|---|
| SAT (training data, SAT synthetic and SAT real) | MIT |
| XVR (training data and test set) | CC BY 4.0 (its images keep their sources' terms) |
| RefSpatial-Bench | Apache-2.0 |
| RoboSpatial-Home | Apache-2.0 |
| CV-Bench | Apache-2.0 (its images keep the terms of ADE20K, COCO and Omni3D) |
| MMSI-Bench | CC BY 4.0 (its frames keep their sources' terms) |
| SpinBench | Apache-2.0 |

- Model: Qwen4-35B-A3B, Apache 2.0 ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
