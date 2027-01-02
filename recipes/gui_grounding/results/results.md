# Results: GUI grounding on NexCloud

All runs use the model `qwen4-35b-a3b`. Accuracies and confidence intervals
come from `evaluate.py score` and `evaluate.py compare` (screenshot bootstrap, 10,000 resamples, seed 0). Costs are billed
amounts; estimates are marked.

## Data

The data are built with `python recipes/gui_grounding/data.py`. With the pinned packages `train.jsonl` is byte-identical to the one behind
these results (`recipes/gui_grounding/data/gui/stats.json`: `train_matches_reported_runs`).

Table 1. **Data files.**

| File | Source (revision) | Items | Screenshots |
|---|---|---|---|
| train.jsonl | GroundGUI_RL train split, 64 apps (`6ecc9081`) | 9,241 | 8,137 |
| dev.jsonl | GroundGUI_RL, 10 other apps | 1,354 | – |
| test.jsonl: GroundGUI | GroundGUI_RL, 13 other apps | 2,005 | – |
| test.jsonl: OSWorld-G | xlang-ai/OSWorld-G (`daa6bd8e`), original instructions | 564 | – |
| test.jsonl: ScreenSpot-V2 | OS-Copilot/ScreenSpot-v2 (`5efbb1f1`) | 1,272 | – |
| test.jsonl: ScreenSpot-Pro | likaixin/ScreenSpot-Pro (`210e78d3`) | 1,575 of 1,581 | – |
| test.jsonl: MMBench-GUI L2 | OpenGVLab/MMBench-GUI (`e27757e3`) | 3,594 | – |
| test.jsonl: UI-Vision | ServiceNow/ui-vision (`766c66ae`), element grounding | 5,476 of 5,479 | – |

**Splits.** GroundGUI_RL is split by app (seed 20261203), so the dev and test apps never appear in training. No
screenshot of any dev or test set is identical to a training screenshot.

**Training samples.** System prompt, then the screenshot (resized once to at most 2,048 image tokens: Qwen
smart_resize with factor 32, BICUBIC, PNG) and the instruction; the reply is a Qwen4 tool call, `left_click` at the
centre of the gold box on the 0–1000 grid. Per sample: about 593 text tokens plus 612–2,040 image tokens (median
1,920); 20,699,467 tokens per epoch.

## Training

The runs were made with `python recipes/gui_grounding/train.py --method full --yes` and `python recipes/gui_grounding/train.py --method lora --yes`.

Table 2. **Training settings.**

| Setting | Full | LoRA |
|---|---|---|
| train_type / learning_rate | full / 1e-5 | lora / 2e-4 (rank 32, alpha 64) |
| num_train_epochs, batch_size, seed | 3, 64, 42 | same |
| schedule, warmup, weight decay, max_grad_norm | cosine, 0.03, 0.1, 1.0 | same |
| image_tokens, max_seq_len | 2,048, 131,072 (server default) | same |
| vision side | vision encoder and projector frozen | same |

Table 3. **Training outcomes.**

| | Full | LoRA |
|---|---|---|
| Steps | 432 | 432 |
| Billed tokens / charge ($0.40 per million) | 62,098,401 / $24.84 | same |
| Training loss, step 1 → 432 | 0.440 → 0.057 | 0.434 → 0.091 |
| Training time | 35 min | 20 min |

**Learning rates.** Each method's learning rate was chosen on the dev set (1,354 items) with 1-epoch runs: the highest
dev accuracy, and within 0.5 points the lower learning rate. The two best learning rates per method were then trained
for 3 epochs; the final model per method is the best of these on dev (Table 4). These runs had no validation
set, so dev accuracy is the only held-out signal.

Table 4. **Dev accuracy** (GroundGUI dev, 1,354 items, full resolution). Untrained model: 45.49.

| Method | Learning rate | 1 epoch | 3 epochs |
|---|---|---|---|
| Full | 1.25e-6 | 81.39 | – |
| Full | 2.5e-6 | 82.35 | – |
| Full | 5e-6 | 83.83 (chosen) | 83.53 |
| Full | 1e-5 | 83.16 | **83.97** (final) |
| LoRA | 5e-5 | 82.72 | – |
| LoRA | 1e-4 | 82.35 | – |
| LoRA | 2e-4 | 83.31 (chosen) | **84.34** (final) |
| LoRA | 4e-4 | 83.68 | 83.68 |

On dev the two final models tie (LoRA − full +0.37, CI −1.05 to +1.85). LoRA 4e-4 had the best 1-epoch score but
lies within 0.5 points of 2e-4, so the rule chose 2e-4. A 1-epoch job costs $8.28.

**Untrained model.** Served directly (`evaluate.py run --base`).

## Evaluation

Evaluation runs `python recipes/gui_grounding/evaluate.py run --job <job> --out <replies> --yes` (or `--base`).
Each request sends the system prompt and the original screenshot as a base64 `image_url` part, followed by the
instruction, through the inference run's OpenAI-compatible endpoint: temperature 0, thinking off, streamed, 8 requests
in flight, max_tokens = 65,536 − (min(width × height / 1024, 16,384) + system prompt characters / 2.5 + 400) − 1,024.
25 screenshots over 11 MB were sent as lossless WebP.

Table 5. **Test accuracy.** Official metric (MMBench-GUI L2 and UI-Vision: mean over groups; others item-weighted),
item-weighted in brackets where it differs.

| Benchmark (items) | Untrained | LoRA | Full fine-tuning | Unparseable replies, untrained / full |
|---|---|---|---|---|
| GroundGUI (2,005) | 43.54 | 80.30 | 80.15 | 31 / 0 |
| OSWorld-G (564) | 49.65 | 71.10 | 72.52 | 17 / 0 |
| ScreenSpot-V2 (1,272) | 87.11 | 93.71 | 92.22 | 3 / 1 |
| ScreenSpot-Pro (1,575) | 50.86 | 71.24 | 71.68 | 23 / 0 |
| MMBench-GUI L2 (3,594) | 74.45 (74.43) | 89.65 (89.62) | 89.29 (89.26) | 17 / 1 |
| UI-Vision (5,476) | 29.42 (29.27) | 74.58 (74.45) | 73.84 (73.72) | 105 / 0 |

Table 6. **Paired differences** (`evaluate.py compare`; Holm-adjusted McNemar p over the six sets).

| Full fine-tuning − untrained | Points | 95% CI (screenshots) | Holm p |
|---|---|---|---|
| GroundGUI | +36.61 | 34.26 to 38.93 | < 1e-100 |
| OSWorld-G | +22.87 | 18.00 to 27.66 | 7e-25 |
| ScreenSpot-V2 | +5.11 | 3.07 to 7.23 | 3e-6 |
| ScreenSpot-Pro | +20.82 | 18.15 to 23.51 | 3e-48 |
| MMBench-GUI L2 | +14.84 | 13.05 to 16.68 | 9e-80 |
| UI-Vision | +44.42 | 42.27 to 46.47 | < 1e-100 |

LoRA − untrained, in the order of the table: +36.76 (34.46 to 39.08), +21.45 (16.70 to 26.12), +6.60 (4.57 to 8.65), +20.38 (17.67 to 23.03), +15.20 (13.49 to 17.00), +45.16 (43.02 to 47.28); Holm p ≤ 1e-9. Full fine-tuning − LoRA: −0.15 (−1.39 to 1.10), +1.42 (−0.84 to 3.62), −1.49 (−2.58 to −0.46), +0.44 (−1.32 to 2.20), −0.36 (−1.07 to 0.34), −0.74 (−1.84 to 0.36); none significant after Holm correction (smallest Holm p 0.06). LoRA had 0 unparseable replies.

**What changed.** The untrained model often writes a sentence before its tool call, sometimes calls a non-click
action (type, key, scroll), or returns no tool call: 196 of its 14,486 replies could not be read as a click, against
2 for the fine-tuned model. The fine-tuned model always answers with a tool call and nothing else; its 2 unreadable
replies are a coordinate without a comma and a call without a coordinate.

**OSWorld-G.** By target type, full fine-tuning scores 78.94 on boxes (470), 95.0 on polygons (40) and 0 on the 54
refusal items, which a click cannot answer (ceiling 510 / 564 = 90.4%).

### UI-Vision overlap with the training data

GroundGUI_RL and UI-Vision share sources. 61 of UI-Vision's 83 apps are among the 64 training apps, and 34 of its
screenshots (145 items) are near-copies of training screenshots. A further 370 screenshots (1,585 items) show very
similar screens. Both id lists are in `results/ui_vision_overlap_ids.json` (`evaluate.py score ... --exclude`).

Table 7. **UI-Vision subsets** (official metric).

| Subset (items) | Untrained | Full fine-tuning | Difference (95% CI) |
|---|---|---|---|
| All (5,476) | 29.42 | 73.84 | +44.42 (42.27 to 46.47) |
| Without near-copies (5,331) | 29.10 | 73.42 | +44.32 (42.19 to 46.51) |
| Without near-copies and similar screens (3,746) | 27.73 | 70.83 | +43.10 (40.54 to 45.67) |

LoRA on the same subsets: 74.58, 74.31 and 72.39; differences from untrained +45.16 (43.02 to 47.28), +45.21 (43.03 to 47.36) and +44.66 (42.02 to 47.23).

### Gemini 4 Neon

Same items, images and scorer. Default image resolution, thinking level low; a lower bound for Gemini 4 Neon.

| Benchmark | Gemini 4 Neon |
|---|---|
| GroundGUI | 77.11 |
| OSWorld-G | 84.75 |
| ScreenSpot-V2 | 98.43 |
| ScreenSpot-Pro | 89.27 |
| MMBench-GUI L2 | 94.34 |
| UI-Vision | 84.71 |

## Limits

- One training run per method; the confidence intervals cover test sampling, not training runs.
- Training reads screenshots at up to 2,048 image tokens (about 1080p) while the tests use full resolution, up to 4K
  on ScreenSpot-Pro. This does not lower performance; on 4K screens it raises it: the full fine-tuning model tested at
  the training resolution scored within 1 point of its full-resolution scores on five sets and 9.84 points lower on
  ScreenSpot-Pro (61.84 vs 71.68, 95% CI of the difference 7.78 to 11.91).
- These benchmarks are public and Qwen4's pretraining data are not documented, so earlier exposure cannot be ruled
  out; it affects the untrained and fine-tuned models alike.
- The scorer counts any click-type action (left, right, double, triple, middle click, mouse move) as a click. Counting
  `left_click` only lowers the untrained scores by 0 to 0.24 points and leaves both fine-tuned models unchanged.
