# Recipes

Each recipe is a task with the settings we measured on NexCloud, the command that runs it, and the results. The
scripts use the `nextron-cloud` SDK only, so they are short enough to copy into your own code.

The four ways to train (managed SFT, DPO, RFT, Serverless RL) and the models each runs on are in the
[top-level README](../README.md).

## Getting started

- [`sft_basic.py`](sft_basic.py): the smallest managed fine-tune: a sample dataset already on the service, 20 steps,
  validation loss (Gemma-4-26B: 0.6448 -> 0.535, 5,500 tokens/s/GPU, $3.52).
- [`rl_basic.py`](rl_basic.py): the smallest Serverless RL loop: sample a batch, score it, train, five times.
- [`rl_images.py`](rl_images.py): the same loop with an image in every prompt (name the colour that fills it): start
  the run with `--images`, send the pictures once with `add_images`, then name them in the prompts (Qwen3.8-27B: reward 0.85 -> 0.95 -> 0.99 over three steps).
- [`tinker_loop.py`](tinker_loop.py): the same kind of loop written for the `tinker` SDK, which an RL run also serves.

## Recipes

| Recipe | Mode | Task | Result |
|---|---|---|---|
| [`chat_sft`](chat_sft/) | managed SFT | NoRobots: 9,500 human-written conversations | Qwen3.8-27B, Gemma-4-26B, Muse-Glimmer-30B: $1.43-$8.47 a run |
| [`image_sft`](image_sft/) | managed SFT on images | read analog clocks (one or two to a sample), 6,000 pictures | five small Qwen models: exact minute 36-40% -> 91-99%, $0.92-$1.60 a run |
| [`video_sft`](video_sft/) | managed SFT on video | count a square's bounces and name the walls, 800 videos | held-out bounces and walls: Qwen3.8-27B 8/100 -> 100/100 (45 steps, $4.88); Gemma-4-26B-A4B LoRA 93/100 ($5.41) |
| [`gui_grounding`](gui_grounding/) | managed SFT, images | GUI grounding: click the screen element an instruction describes; 9,241 instructions on desktop screenshots | Qwen4-35B-A3B, full fine-tuning and LoRA: ScreenSpot-Pro 50.9% -> 71.7% and 71.2%, GroundGUI held-out apps 43.5% -> 80.2% and 80.3%; $24.84 a run |
| [`reaction_prediction`](reaction_prediction/) | managed SFT, full and LoRA | SMolInstruct: predict reaction products and reactants as SMILES, 1.9 million reactions | Qwen3.8-27B, exact match on 8,218 test reactions: full 56.9%, LoRA 50.2%, $253.39 a run |
| [`nmr_structure_elucidation`](nmr_structure_elucidation/) | managed SFT, full and LoRA | NMRexp: a molecule's structure from its NMR spectra, 1.37 million spectra | Qwen3.8-27B, exact structure on 5,000 test molecules: full 38.8%, LoRA 24.9%, $500.30 a run |
| [`crystal_stability`](crystal_stability/) | managed SFT, full and LoRA | Alexandria: energy above the convex hull from a crystal structure, 1.5 million crystals | Qwen3.8-27B, mean absolute error on 5,000 test crystals: full 0.037, LoRA 0.046 eV/atom, $614.07 a run |
| [`multimodal_videoqa`](multimodal_videoqa/) | managed SFT on images | Perception Test: questions about short videos from 16 frames, 7,392 questions | Qwen3.8-27B on 3,621 test questions: 65.3% -> 83.2% (LoRA), 85.2% (full), $80.24 a run |
| [`chess_puzzles`](chess_puzzles/) | managed SFT, full | Lichess puzzles: the full solution line from the position, 3.8 million puzzles | Qwen4-35B-A3B on 10,000 test puzzles, full line right: 0.68% -> 40.05%, $249.06 a run |
| [`dafny_distillation`](dafny_distillation/) | managed SFT, full | distillation: a 27B teacher's verified Dafny answers, added to the gold solutions, train a 4B student | Qwen3.5-4B on 300 Vericoding test tasks: 7 -> 185 verified (teacher Qwen3.8-27B: 209), $31.41 + $9.83 |
| [`instruction_following`](instruction_following/) | managed SFT, full, three stages | follow length, format and wording rules | OLMo-3-7B: IFEval 29.13% -> 76.62% (539 prompts), $67.83 for the three stages |
| [`chat_dpo`](chat_dpo/) | DPO | UltraFeedback: 4,000 preference pairs | Gemma-4-26B: loss 0.693 -> 0.63 in 14 steps, $1.73; Qwen3.8-27B does not learn from other models' replies |
| [`math_rft`](math_rft/) | RFT | MATH with the built-in `boxed` reward | Qwen3.8-27B: reward 0.75 -> 0.87 in 10 rounds, replies half as long |
| [`math_rl`](math_rl/) | Serverless RL | MATH with your own grader | MATH-500 35.0% -> 78.0% in 10 steps (Qwen3.8-27B) |
| [`guess_number`](guess_number/) | Serverless RL | a multi-turn game: guess a hidden number from "too low" / "too high" | Qwen3.8-27B: 75.8% of evaluation games solved before, training reward 0.99 from step 2 |
| [`code_rl`](code_rl/) | Serverless RL | competitive programming: your code runs each solution's tests in a sandbox, a failed solution gets one more attempt | 687 Codeforces and LiveCodeBench problems, all tests pass: 44.3% -> 54.1% in 6 steps (Qwen3.8-27B) |
| [`robotics_spatial_rl`](robotics_spatial_rl/) | Serverless RL, images | spatial reasoning for robots: SAT and XVR questions on images | Qwen4-35B-A3B, 60 steps, $12.44: higher on all ten spatial test sets, e.g. SAT synthetic 38.17% -> 82.08% (training tasks, new questions) and MMSI-Bench 34.90% -> 40.80% (unlike the training data) |
| [`code`](../docs/recipes.md#code-multi-turn-with-a-tool) | Serverless RL, `tinker` SDK | competitive programming: two turns with a tool, the generated code runs in a sandbox | 687 Codeforces and LiveCodeBench problems, all tests pass: 20.7% -> 37.8% in 10 steps (Qwen3.8-27B) |

The tinker-cookbook recipes (`math`, `code`, `gsm8k`, `sl`) run unchanged on an RL run: `nexcloud-cookbook run <name>`,
see [docs/recipes.md](../docs/recipes.md).

## What the settings are tuned for

- **Managed SFT** packs a step by tokens, not samples. `batch_size` sets the samples a step; the recipes size it so
  each GPU packs about 16K tokens, which gives enough steps on a small dataset at full speed (2,700 tokens/s/GPU on
  Qwen3.8-27B). Sweep the learning rate first and watch `val_loss`: on NoRobots it was lowest after about one epoch.
- **Serverless RL** trains a step in packed rows of a fixed length per GPU (`train` returns `row_tokens` and
  `row_fill`). A row costs about the same however full it is, so the RL recipes size each step to fill the rows
  (`--rows`), aiming at 90%.
- Sampling is one request per batch (`live.sample(prompts, n=...)`); only your rewards travel back.
- Gradient clipping is on by default; `nextron-cloud rl start --no-grad-clip` makes a step about 2 s shorter.
