# nexcloud-cookbook

[![tests](https://github.com/Physion-Labs/nexcloud-cookbook/actions/workflows/ci.yml/badge.svg)](https://github.com/Physion-Labs/nexcloud-cookbook/actions/workflows/ci.yml)
[![nexcloud on PyPI](https://img.shields.io/pypi/v/nexcloud?label=nexcloud)](https://pypi.org/project/nexcloud/)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Tested recipes for [NexCloud](https://physionlabs.ai/nexcloud) ([docs](https://docs.physionlabs.ai/nexcloud/overview), [console](https://nexcloud.physionlabs.ai)). Each one is a real task with the settings we
measured, the command that runs it and the results it got on the live service.

```bash
git clone https://github.com/Physion-Labs/nexcloud-cookbook && cd nexcloud-cookbook
uv venv && uv pip install -e ".[math]"
source .venv/bin/activate
export NEXCLOUD_API_KEY="nk_live_..."       # create one in the console under API keys
```

## Recipes

| Recipe | How it trains | Task |
|---|---|---|
| [`sft_basic.py`](recipes/sft_basic.py) | Managed SFT | 20 steps on a sample dataset already on the service |
| [`rl_basic.py`](recipes/rl_basic.py) | Serverless RL | arithmetic with a 0/1 reward, 5 steps |
| [`rl_images.py`](recipes/rl_images.py) | Serverless RL | images in the prompts: name a picture's colour, 3 steps |
| [`tinker_loop.py`](recipes/tinker_loop.py) | Serverless RL, `tinker` SDK | sample, score, train one step |
| [`chat_sft`](recipes/chat_sft/) | Managed SFT | [NoRobots](https://huggingface.co/datasets/HuggingFaceH4/no_robots): 9,500 human-written conversations |
| [`image_sft`](recipes/image_sft/) | Managed SFT on images | read 6,000 analog clocks, one or two to a sample; full and LoRA on the small Qwen models |
| [`video_sft`](recipes/video_sft/) | Managed SFT on video | count a square's bounces in 800 short videos, and name the walls |
| [`gui_grounding`](recipes/gui_grounding/) | Managed SFT, images | [GroundGUI_RL](https://huggingface.co/datasets/PrentisAI/GroundGUI_RL): click the screen element an instruction describes, tested on six public GUI-grounding benchmarks |
| [`reaction_prediction`](recipes/reaction_prediction/) | Managed SFT, full and LoRA | [SMolInstruct](https://huggingface.co/datasets/osunlp/SMolInstruct): predict reaction products and reactants as SMILES, 1.9 million reactions |
| [`nmr_structure_elucidation`](recipes/nmr_structure_elucidation/) | Managed SFT, full and LoRA | [NMRexp](https://huggingface.co/datasets/Zenodo-ML/NMRexp-Experimental-NMR-Spectra-16809534): a molecule's structure from its experimental NMR spectra, 1.37 million spectra |
| [`crystal_stability`](recipes/crystal_stability/) | Managed SFT, full and LoRA | [Alexandria](https://huggingface.co/datasets/atom-int-team/alexandria): a crystal's energy above the convex hull from its structure, 1.5 million crystals |
| [`formal_verification_dafny`](recipes/formal_verification_dafny/) | Managed SFT, full and LoRA | [Vericoding](https://github.com/Beneficial-AI-Foundation/vericoding) and related Dafny sets: write Dafny programs whose proofs the Dafny verifier accepts, 27,651 training tasks |
| [`multimodal_videoqa`](recipes/multimodal_videoqa/) | Managed SFT on images | [Perception Test](https://github.com/google-deepmind/perception_test): answer questions about short videos from 16 frames, 7,392 questions |
| [`chess_puzzles`](recipes/chess_puzzles/) | Managed SFT, full | [Lichess puzzle database](https://database.lichess.org/#puzzles): the full solution line of a chess puzzle from its position, 3.8 million puzzles |
| [`dafny_distillation`](recipes/dafny_distillation/) | Managed SFT, full | distillation: a 27B teacher's verified answers, added to the gold solutions, train a 4B student to write Dafny the verifier accepts, on [Vericoding](https://github.com/Beneficial-AI-Foundation/vericoding) and related Dafny sets |
| [`instruction_following`](recipes/instruction_following/) | Managed SFT, full, three stages | follow length, format and wording rules ("use exactly 3 bullet points"), from public instruction-following data and verified replies |
| [`chat_dpo`](recipes/chat_dpo/) | DPO | [UltraFeedback](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized): 4,000 prompts, each with a preferred and a rejected reply |
| [`math_rft`](recipes/math_rft/) | RFT | MATH with the built-in `boxed` reward: NexCloud runs the whole loop |
| [`math_rl`](recipes/math_rl/) | Serverless RL | MATH with your own grader |
| [`guess_number`](recipes/guess_number/) | Serverless RL | a multi-turn game: find a hidden number from "too low" / "too high" |
| [`code_rl`](recipes/code_rl/) | Serverless RL | competitive programming: your code runs each solution's tests in a sandbox, a failed solution gets one more attempt |
| [`robotics_spatial_rl`](recipes/robotics_spatial_rl/) | Serverless RL, images | spatial reasoning for robots: [SAT](https://huggingface.co/datasets/array/SAT) and [XVR](https://huggingface.co/datasets/Jaehwisong/XVR) questions on images, tested on ten spatial-reasoning benchmarks |
| [`code`](docs/recipes.md#code-multi-turn-with-a-tool) | Serverless RL, `tinker` SDK | competitive programming: two turns with a tool, the generated code runs in a sandbox (tinker-cookbook's `code_rl`, unchanged) |
| tinker-cookbook `math`, `gsm8k`, `sl` | Serverless RL, `tinker` SDK | [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)'s recipes, unchanged |

Each recipe's settings and measured results are in its own README; an overview is in [recipes/](recipes/README.md).

## Four ways to train

| | You send | NexCloud runs | Billed |
|---|---|---|---|
| **Managed SFT** | a dataset and settings | the whole job; you get a checkpoint | per million tokens trained |
| **DPO** (preference training) | prompts, each with a chosen and a rejected reply | the whole job; you get a checkpoint | per million tokens trained |
| **RFT** (reinforcement fine-tuning) | prompts with answers and a built-in reward | the whole GRPO loop; you get a checkpoint | per million tokens |
| **Serverless RL** | prompts and rewards from your own loop | every sample and every optimizer step, on GPUs kept for you | per million tokens: prompts, samples, trained |

After a job (Managed SFT, DPO or RFT), an **inference run** serves the trained model with an OpenAI-compatible API, so
you can try it before downloading it, on the models that list `inference` in `nexcloud models`. The model of a
Serverless RL run is downloaded instead: an inference run takes a job's id, not a run's.

## Models

What each model trains and serves, with the longest sample (prompt and reply, in tokens) each method takes. The list
the service has now, with prices: `nexcloud models`, or the console's Models page.

| Model | Size (active) | SFT | LoRA | DPO | RFT | Serverless RL | Inference | Images, videos | Tool calls | Longer samples |
|---|---|---|---|---|---|---|---|---|---|---|
| `qwen3.8-27b` | 27B | 64K | 64K | 32K | 16K | 256K | 64K | both | yes | `qwen3.8-27b-256k`: SFT, 256K |
| `gemma-4-26b-a4b` | 26B (4B) | 64K | 64K | 32K | 16K | 256K | 64K | both | | `gemma-4-26b-a4b-256k`: SFT, 256K |
| `muse-glimmer-30b` | 30B | 128K | 64K | 32K | 16K | 128K | 128K | images | | |
| `nemotron-3-super-120b` | 120B (12B) | 64K | 64K | 32K | | | | | | `nemotron-3-super-120b-256k`: SFT, 256K |
| `mimo-311b` | 309B (15B) | 32K | 32K | 32K | | | | | | |
| `glm-5.3-flash` | 321B (17B) | 32K | 32K | 32K | | | | | | |
| `minimax-m3.1-flash` | 428B (26B) | 32K | 32K | 32K | | | | | | |
| `deepseek-v4.1-flash` | 763B (16B) | 32K | 32K | 32K | | | | | yes | |
| `kimi-k3.1-pro` | 2.8T (104B) | 256K | 32K | | | | | | | `kimi-k3.1-pro-1m`: SFT, 1M |
| `olmo-3-7b` | 7.3B | 64K | | | | | 64K | | yes | |
| `olmo-3-7b-instruct-sft`, `olmo-3-7b-instruct`, `olmo-3-7b-think` | 7.3B | 64K | | | | | 64K | | yes, not `olmo-3-7b-think` | |
| `qwen3.5-4b` | 4B | 64K | 64K | | | | 64K | both | yes | |
| `qwen3.5-9b`, `qwen3.5-9b-base` | 9B | 64K | 64K | | | | 64K | both | yes | |
| `qwen3.6-35b-a3b`, `qwen3.5-35b-a3b-base` | 35B (3B) | 64K | 64K | | | | 64K | both | yes | |
| `qwen4-35b-a3b` | 35B (3B) | 128K | 128K | 32K | 16K | 1M | 64K | both | yes | `qwen4-35b-a3b-1m`: SFT, 1M |

A LoRA checkpoint is the adapters alone by default on `qwen3.5-4b`, `qwen3.8-27b`, `qwen3.6-35b-a3b`, `gemma-4-26b-a4b`, `muse-glimmer-30b`
and `kimi-k3.1-pro` (`lora_save: "merged"` for the full model); inference
and `from_job` take either. SFT and DPO train all weights; LoRA trains an adapter. RFT is managed GRPO with a built-in reward; Serverless RL runs your own loop.
Images and videos go in user messages (SFT with its validation set, RFT, Serverless RL and the long-context ids; not DPO) and
are opened per organisation: `nexcloud models` lists them in a model's `input` when they are open to yours. The
format, video settings and their cost: the SDK guide's
[media.md](https://github.com/Physion-Labs/nexcloud-python/blob/main/skills/nextron-cloud/references/media.md).
Tool calls train in SFT and LoRA, and in RFT prompts and DPO pairs where the model has the method, from samples in
OpenAI's format (`tools`, assistant `tool_calls`, `tool` messages): the SDK guide's
[data.md](https://github.com/Physion-Labs/nexcloud-python/blob/main/skills/nextron-cloud/references/data.md#tool-calls).
A job or an RL run can start from a saved model instead of the base model: `from_job` takes a finished job, an RL run
that trained, or a checkpoint you uploaded, on the models with an Inference entry above
([training.md](https://github.com/Physion-Labs/nexcloud-python/blob/main/skills/nextron-cloud/references/training.md#start-from-a-jobs-model)).
A long job of the Olmo 3 7B models saves its state about every half hour: after a failure it goes on from the
last save by itself, and a job that failed can be resumed from it with `nexcloud jobs resume job_...`
([training.md](https://github.com/Physion-Labs/nexcloud-python/blob/main/skills/nextron-cloud/references/training.md#resume-a-failed-job)).

## Quickstart: managed SFT

```bash
python recipes/chat_sft/data.py                       # NoRobots as chat JSONL
python recipes/chat_sft/train.py                      # uploads it, prints the steps and the price; starts nothing
python recipes/chat_sft/train.py --yes                # train; prints the validation loss as it goes
```

## Quickstart: Serverless RL

```bash
nexcloud rl start --model qwen3.8-27b --max-hours 1 --yes     # prints the run's id
nexcloud rl wait rl_...                                       # until the model is loaded, 6-8 minutes
python recipes/math_rl/train.py rl_... --steps 10 --eval-every 10   # sample, score here, train; stops the run
nexcloud rl stop rl_... --wait                                # always, in case the loop stopped early
```

The loop, from [recipes/math_rl/train.py](recipes/math_rl/train.py):

```python
with NexCloud().rl.connect(run_id) as live:
    for step in range(steps):
        batch = live.sample([prompt(p) for p, _ in problems], n=8, max_tokens=512)     # one request, every prompt
        rewards = [[score(reply, answer)[0] for reply in group] for (_, answer), group in zip(problems, batch)]
        result = live.train(batch, rewards, learning_rate=2e-6)                         # one optimizer step
    live.finish()
```

An RL run holds one training loop: start a new one for the next recipe.

## Try the trained model

```bash
nexcloud inference start --job job_... --max-hours 1 --yes   # the job's checkpoint on our GPUs, no download
nexcloud inference wait inf_...
nexcloud inference url inf_...                               # the base URL for an OpenAI client
nexcloud inference stop inf_... --wait                       # always, when you are done: it holds credits until it stops
```

## tinker-cookbook on Serverless RL

Code written for the `tinker` SDK runs unchanged against an RL run: point it at the run and go.

```bash
nexcloud rl start --model qwen3.8-27b --max-hours 1 --yes
nexcloud rl wait rl_... && eval "$(nexcloud rl env rl_...)"   # sets TINKER_BASE_URL and TINKER_API_KEY
nexcloud-cookbook check                       # the RL run answers: model, context length, one sampled reply
nexcloud-cookbook run gsm8k                   # 3 short steps of the cookbook's math_rl recipe, about 2 minutes
nexcloud rl stop rl_... --wait
```

`nexcloud-cookbook run <name> key=value ...` runs a cookbook recipe with our tested arguments and your changes;
`nexcloud-cookbook show <name>` prints the command. Measured on Qwen3.8-27B, all weights, tinker
0.39.0 and tinker-cookbook 0.6.1 unmodified ([docs/results.md](docs/results.md)):

| Recipe | Held-out metric | Before | After | Steps |
|---|---|---|---|---|
| `math` (MATH-500, 512-token replies) | correct | 34.8% | 76.4% / 84.4% | 10 / 30 |
| `code` (687 Codeforces and LiveCodeBench problems) | all tests pass | 20.7% | 37.8% | 10 |

## What NexTron's trainer brings

- **All weights, not an adapter.** An RL run trains the full model; `lora_config` is ignored.
- **One optimizer step is one packed step.** 2,100-2,450 trained tokens per second per GPU on Qwen3.8-27B.
- **Sampling and training share the GPUs.** vLLM sleeps while a step trains and wakes with the new weights in 3-4 s.
- **The sampler and the trainer agree.** Trainer over sampler probability of a sampled token: 0.9998-1.0006.
- **You see what a step cost.** `nextron/train_seconds`, `nextron/train_tokens` and `nextron/train_tokens_per_s_per_gpu`.

## Documentation

- [recipes/](recipes/README.md): every recipe, its settings and results
- [docs/serverless-rl.md](docs/serverless-rl.md): what an RL run is, what each Tinker call does on NexCloud, lifecycle
- [docs/parameters.md](docs/parameters.md): what you can change, and where
- [docs/compatibility.md](docs/compatibility.md): Tinker API and cookbook recipes, supported or not
- [docs/recipes.md](docs/recipes.md): the tinker-cookbook recipes: setup, command, what to expect
- [docs/results.md](docs/results.md): measurements
- [AGENTS.md](AGENTS.md): rules for coding agents
