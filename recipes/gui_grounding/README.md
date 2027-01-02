# GUI grounding: finding the element to click on a screenshot

This recipe fine-tunes Qwen4-35B-A3B, a vision-language mixture-of-experts model, on NexCloud to point at the screen
element that an instruction describes ("open the serial plotter", "zoom in"). This is the grounding step of a
computer-use agent: the model sees one screenshot and one instruction and answers with a single `left_click` tool
call at `[x, y]` on a 0–1000 grid. A click is correct if it lands inside the target element's box. The training data
are the train split of [GroundGUI_RL](https://huggingface.co/datasets/PrentisAI/GroundGUI_RL) (9,241 instructions on
8,137 desktop screenshots from 64 apps), and the model is tested on six public benchmarks.

Full fine-tuning and LoRA each train 3 epochs, in **35 min** (full) and **20 min** (LoRA) of
training time, for **$24.84** per run either way (62.1 million billed tokens). On all six benchmarks, at full
screenshot resolution, both fine-tuned models beat the untrained model under the same evaluation protocol: LoRA by 6.6
to 45.2 points and full fine-tuning by 5.1 to 44.4 (for example **43.5% → 80.3%** with LoRA and **80.2%** with full
fine-tuning on GroundGUI's held-out apps, **50.9% → 71.2%** and **71.7%** on ScreenSpot-Pro). The two methods do not
differ significantly on any set.

## Results

![Bar chart of GUI grounding accuracy on six benchmarks: Qwen4-35B-A3B untrained, fine-tuned, and Gemini 4 Neon](results/qwen4_vs_gemini4_neon.png)

Figure 1. **Fine-tuned Qwen4-35B-A3B and Gemini 4 Neon.** The fine-tuned bar is the better of LoRA and full
fine-tuning on each benchmark (Table 1); the Gemini 4 Neon scores are a lower bound (see below Table 1).

**Setup.** Six test sets, 14,486 items in all, at full resolution, greedy decoding, thinking off. The untrained model
is Qwen4-35B-A3B under the same evaluation protocol. Confidence intervals (95%) resample whole screenshots.

Table 1. **Test accuracy.** Gain = fine-tuned − untrained, with its 95% CI.

| Benchmark (items) | Untrained Qwen4 | LoRA, LR 2e-4, 3 epochs | LoRA gain (95% CI) | Full fine-tuning, LR 1e-5, 3 epochs | Full gain (95% CI) |
|---|---|---|---|---|---|
| GroundGUI test, held-out apps (2,005) | 43.54 | 80.30 | +36.76 (34.46 to 39.08) | 80.15 | +36.61 (34.26 to 38.93) |
| OSWorld-G (564) | 49.65 | 71.10 | +21.45 (16.70 to 26.12) | 72.52 | +22.87 (18.00 to 27.66) |
| ScreenSpot-V2 (1,272) | 87.11 | 93.71 | +6.60 (4.57 to 8.65) | 92.22 | +5.11 (3.07 to 7.23) |
| ScreenSpot-Pro (1,575) | 50.86 | 71.24 | +20.38 (17.67 to 23.03) | 71.68 | +20.82 (18.15 to 23.51) |
| MMBench-GUI L2 (3,594) | 74.45 | 89.65 | +15.20 (13.49 to 17.00) | 89.29 | +14.84 (13.05 to 16.68) |
| UI-Vision (5,476) | 29.42 | 74.58 | +45.16 (43.02 to 47.28) | 73.84 | +44.42 (42.27 to 46.47) |

Gemini 4 Neon scored 77.11 / 84.75 / 98.43 / 89.27 / 94.34 / 84.71 (same order). Same items, images and scorer.
Default image resolution, thinking level low; a lower bound for Gemini 4 Neon.

Table 2. **Training.** Billed amounts, from NexCloud's job records.

| | Full fine-tuning | LoRA (rank 32, alpha 64) |
|---|---|---|
| Steps (9,241 samples × 3 epochs at batch 64) | 432 | 432 |
| Billed tokens / charge | 62,098,401 / $24.84 | 62,098,401 / $24.84 |
| Training time | 35 min | 20 min |

Full fine-tuning and LoRA cost the same, because NexCloud bills tokens. The training set is GroundGUI only (desktop
screenshots), so ScreenSpot-V2's mobile and web screens are outside the training distribution; OSWorld-G shares some
apps with the training data (for example GIMP, LibreOffice and VS Code) but no screenshots.
UI-Vision shares sources with GroundGUI: 61 of its 83 apps are training apps and 145 of its items sit on near-copies
of training screenshots. Without those 145 items full fine-tuning scores 73.42; without them and 1,585 items on very
similar screens, 70.83 (3,746 items). Each method was trained once, so the intervals cover test sampling only.
Details, the dev-set learning-rate choice and the commands are in [results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.12 and a NexCloud API key. Every command below runs from the root of this repository; data
and replies are written under `recipes/gui_grounding/`.

```bash
pip install "nexcloud>=0.4.0" "openai==1.109.1" "pillow==13.0.0" "pyarrow==22.0.0" "numpy==2.3.4"
export NEXCLOUD_API_KEY=nk_live_...

# 1. Data (free): downloads six public sources at pinned revisions (about 11.7 GB) and builds train/dev/test files.
#    About 20 GB of disk at the end (estimate).
python recipes/gui_grounding/data.py          # writes recipes/gui_grounding/data/gui/

# 2. Train: uploads train.jsonl with its screenshots (about 2.1 GB, free), prints the estimate and stops;
#    --yes creates the job and waits until the model can be served.
python recipes/gui_grounding/train.py --method full          # or --method lora
python recipes/gui_grounding/train.py --method full --yes    # PAID: $24.84; 35 min of training plus queue time

# 3. Evaluate: prints the price and stops; --yes serves the model, asks all 14,486 test items, stops the run.
python recipes/gui_grounding/evaluate.py run --job job_... --out recipes/gui_grounding/results/full_test.jsonl --yes
python recipes/gui_grounding/evaluate.py run --base --out recipes/gui_grounding/results/base_test.jsonl --yes
python recipes/gui_grounding/evaluate.py score recipes/gui_grounding/results/full_test.jsonl     # free; per benchmark
python recipes/gui_grounding/evaluate.py compare recipes/gui_grounding/results/full_test.jsonl \
    recipes/gui_grounding/results/base_test.jsonl                                                # free; paired CIs
```

**Untrained baseline.** `evaluate.py run --base` serves the untrained `qwen4-35b-a3b` directly, with the same settings.

**Evaluation time.** The 14,486 test items take about 4 hours at about one item per second (estimate); `--max-hours`
(default 6) caps the run. An interrupted `evaluate.py run` resumes from the saved replies.

## Settings that change the scores

- **Resolution.** Training screenshots are resized once to at most 2,048 image tokens (`data.py`), and the job
  setting `image_tokens=2048` reads them at that size. Evaluation sends the **original** screenshots at full
  resolution, up to 4K. Files over 11 MB are sent as lossless WebP, because the endpoint refuses larger requests; the
  pixels are unchanged. Testing at full resolution rather than at the training size raised ScreenSpot-Pro by 9.84
  points and changed the other sets by less than 1 point (full fine-tuning model).
- **Prompt and reply format.** Training and evaluation use the same system prompt (the `computer_use` tool with
  `left_click` only, screen of 1000 × 1000). The target is Qwen4's own tool call at the centre of the gold box.
- **Decoding.** Greedy, thinking off (`enable_thinking: false`), and a per-item `max_tokens` of 65,536 minus the
  estimated prompt minus 1,024. The untrained model often writes a sentence before its tool call, and a short
  `max_tokens` would cut some of those replies; one untrained-model reply repeated itself up to the limit and counts as
  a miss.
- **Scoring.** The last tool call counts. A reply with no coordinate, a non-click action (type, key, scroll, drag),
  thinking text or no reply at all is a miss. MMBench-GUI L2 and UI-Vision report their official metric, the mean over
  their groups; the other sets are item-weighted.
- **Items left out.** ScreenSpot-Pro: 6 of 1,581 (1 box outside its image, 5 screenshots over NexCloud's 20 MB image
  limit). UI-Vision: 3 of 5,479 (boxes outside the image or of zero area). OSWorld-G keeps all 564 items: 40 polygon
  targets are scored point-in-polygon, and its 54 refusal items can never be answered with a click, so its ceiling is
  90.4%.
- **Run-to-run differences.** Greedy decoding on NexCloud is not bit-identical across runs, so scores can differ
  slightly from Table 1.

## Experiments to try

**Learning rates.** NexCloud's built-in sweep trains one job per learning rate; without `--yes` it prints each job's
estimate only ($8.28 per 1-epoch job). The dataset id is printed by `train.py`. This is our 1-epoch grid for full
fine-tuning; for LoRA use `train_type=lora`, add `--param lora_rank=32 --param lora_alpha=64`, and sweep
`learning_rate=5e-5,1e-4,2e-4,4e-4`.

```bash
nexcloud sweep --name gui-lr-full --model qwen4-35b-a3b --dataset ds_... \
    --param train_type=full --param num_train_epochs=1 --param batch_size=64 --param lr_scheduler_type=cosine \
    --param warmup_ratio=0.03 --param weight_decay=0.1 --param max_grad_norm=1.0 --param seed=42 \
    --param image_tokens=2048 --grid learning_rate=1.25e-6,2.5e-6,5e-6,1e-5      # add --yes to start the jobs
```

Score each sweep job on the 1,354 dev items (10 apps held out from training and test); our choice rule was the highest
dev accuracy, and within 0.5 points the lower learning rate (results in [results/results.md](results/results.md),
Table 4):

```bash
python recipes/gui_grounding/evaluate.py run --job job_... --eval-file recipes/gui_grounding/data/gui/dev.jsonl \
    --out recipes/gui_grounding/results/<name>_dev.jsonl --yes
```

**Training resolution.** Training reads screenshots at up to 2,048 image tokens (about 1080p), while ScreenSpot-Pro is
4K. A higher `image_tokens`, with `data.py`'s resize limit raised to match, is a natural next run; choose it on the dev
set, as above.

## Licences

- Training data: GroundGUI_RL (MIT).
- Test sets: OSWorld-G (Apache-2.0), ScreenSpot-V2 (Apache-2.0), ScreenSpot-Pro (MIT), MMBench-GUI (Apache-2.0),
  UI-Vision (MIT).
- Model: Qwen4-35B-A3B (see its model card).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
