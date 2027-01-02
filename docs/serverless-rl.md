# Serverless RL

An RL run is a model loaded on GPUs kept for you, serving Tinker's HTTP API. The `tinker` SDK talks to it when
`TINKER_BASE_URL` points at it. Your process (the training loop, the environments, the reward code) runs on your
machine; only tokens, sampler logprobs and advantages travel.

## Lifecycle

```bash
nexcloud rl start --model qwen3.8-27b --max-hours 2 --max-context 16384 --name math-try --yes
nexcloud rl wait rl_...           # until the model is loaded, 6-8 minutes; progress on stderr
eval "$(nexcloud rl env rl_...)"
python my_tinker_loop.py                      # or: nexcloud-cookbook run math
nexcloud rl stop rl_... --wait   # always; returns when the GPUs are released
```

In a script, stop it in a `trap` so a failed loop does not leave the RL run up:

```bash
trap 'nexcloud rl stop "$RUN"' EXIT
```

States: `queued` -> `starting` (the model loads) -> `ready` -> `closing` -> `closed`, or `failed`.

Price: per token, at the model's four prices per million (`nexcloud models`, `token_prices`): prompt tokens a
sample reads, cached prompt tokens, sampled tokens and trained tokens. `rl start` without `--yes` shows them and what
is held for `--max-hours`; the hold comes back when the run stops. A failed RL run costs nothing.

After a crash, or whenever you are not sure, look and close. A run that is `ready` keeps its GPUs and its hold:

```bash
nexcloud rl list                    # anything "ready" is still open
nexcloud rl stop rl_... --wait
nexcloud rl get rl_...             # "closed", and the usage you pay for
```

A `trap` does not run when the shell itself is killed with SIGKILL; then the missing heartbeats stop the run
after 3 minutes, and `--max-hours` and `--idle-timeout` remain as limits.

An RL run holds **one training loop**. It begins to stop when:

- you close it;
- your training client ends its session: a `with tinker.ServiceClient() as service:` block ends, or you call
  `service.close("success").result()`. The state becomes `closing` within about 15 seconds. tinker-cookbook's
  `rl.train` and `supervised.train` loops, which the recipes here run, do this;
- your training client goes away without ending its session: a script that made a bare `tinker.ServiceClient()` and
  returned (the SDK does not end the session by itself when the process exits), a killed process, a lost network. The
  SDK's heartbeats stop, and after 3 minutes without one the run stops as if the client had finished. Stop it
  yourself to release it sooner;
- `--max-hours` have passed;
- `--idle-timeout` seconds (30 minutes unless you set it) passed without a sample or a training step.

When the run begins to stop, the engine saves the model if it trained any
step and releases the GPUs a few minutes later (`closed`); its tokens are charged then. The saved model is fetched with the run id:
`nexcloud jobs wait-checkpoint rl_...`, `jobs download rl_... DEST`.

A new run can start from a saved model instead of the base model, to go on from where an earlier run stopped.
`--from-job` (`from_job=` in Python) takes the id of an RL run that trained at least one step, of a finished training
job, or of an uploaded checkpoint, of the same model; `nexcloud models` shows which models take it:

```bash
nexcloud rl start --model qwen3.8-27b --max-hours 2 --from-job rl_... --yes
```

Measured on Qwen3.8-27B (2026-11-25) with the arithmetic task of `recipes/rl_basic.py`, 32 prompts and 4 replies each:
a run from the base model went from a mean reward of 0.09 to 0.83 in 3 steps, and the run started from it began at 0.98.

## Long context

`--max-context` is 65,536 unless you set it (16,384 with `--images`). Agents whose conversation grows over many turns need more (a coding
agent with tools fills 16K in 7-28 turns):

| model | `--max-context` up to | one GPU a sequence up to |
|---|---|---|
| `qwen3.8-27b` | 262,144 | 65,536 |
| `gemma-4-26b-a4b` | 262,144 | 131,072 |
| `muse-glimmer-30b` | 131,072 | 65,536 |
| `qwen4-35b-a3b` | 1,048,576 | 131,072 |

`nexcloud models` shows each model's limit: `max_seq_len` of its `interactive` method.

```bash
nexcloud rl start --model qwen3.8-27b --max-hours 4 --max-context 131072 --yes
```

The length is fixed for the run and decides how every step trains, so ask for the length you need, not the most. Up
to the one-GPU length of the table a sequence trains on one GPU, as at 16K. Above that, every step of the run splits
its sequences over several GPUs: the run's first training step compiles (2-6 minutes) and the run takes no images.
Measured times are in the SDK guide's
[serverless-rl.md](https://github.com/Physion-Labs/nexcloud-python/blob/main/skills/nextron-cloud/references/serverless-rl.md#long-context).

## What each call does

| Tinker call | On NexCloud |
|---|---|
| `create_lora_training_client(base_model=...)` | attaches to the run's model. A run started with `--lora-rank N` trains LoRA adapters: pass `rank=N` (another rank is refused with the run's). A run started without it trains all weights and ignores rank and the other LoRA settings. A second training client is refused. |
| `save_weights_and_get_sampling_client()` | vLLM wakes with the current weights (3-4 s after a step; instant if already awake). |
| `sample(...)` | joins vLLM's running batch on all the run's GPUs. Equal prompts with equal settings are merged into one request with a larger n. The stop token is part of the reply, with its logprob. |
| `forward(data, loss_fn)` | no update: vLLM scores the sequences under the current weights (under a second for a few sequences). |
| `forward_backward(data, loss_fn)` | queued. Nothing runs yet, and its future resolves with the step: do not wait for it before `optim_step`. |
| `optim_step(adam_params)` | vLLM sleeps; everything queued since the last step trains as one NexCloud step with these Adam parameters; the `forward_backward` futures resolve with the trained model's logprobs. |
| `save_state(name)` | the weights as they are now, written between two steps and kept under that name (`nexcloud rl saves rl_...`); a run starts from one with `--from-job rl_.../<name>`. |
| `save_weights_for_sampler(name)` | returns a path for a sampling client on the current weights; nothing is stored. |
| `create_sampling_client(base_model=...)` | samples from the run's current weights. Refused once training has started, because the base weights are gone from the GPUs. |

## Timing of one step

From the `math` recipe (512 replies of up to 512 tokens): sampling 20-37 s, training 12-18 s, wake 3-4 s. From
the `code` recipe (256 two-turn episodes of up to 4,096 tokens a turn): sampling 140-190 s, training 55-60 s.
Sampling time is set by the longest replies, so `max_tokens` is the first thing to look at.

After a step the engine waits 0.3 s for another `optim_step`. If one comes (the cookbook's `num_substeps`), it trains
again right away; if not, vLLM wakes so the next `sample` is served without a wait.

## What you will see in the cookbook's output

- `Pricing for Qwen/Qwen3.8-27B: TokenCostRates(...)` and the `cost/*` metrics are the cookbook's own estimate at
  Tinker's per-token prices. They are not your NexCloud bill: an RL run is billed by its tokens at NexCloud's prices (`rl.get(id).usage`).
- The run name contains `32rank` whatever the run trains: that comes from the cookbook. Without `--lora-rank` all
  weights are trained. The end of a run prints `tinker://rl_.../weights/final`: a save named `final`
  (`nexcloud rl saves rl_...`), beside the model the run saves when it stops (`jobs wait-checkpoint rl_...`).
- `Retrying request ... because of try_again` is the SDK waiting for a result that takes longer than one poll (35 s):
  a long sampling round, the first training step, an evaluation. It is normal and needs no action.
- The first step of an RL run is slower than the later ones (warm-up), whatever the loss: its training takes 20 s
  more on a small batch and about a minute more on the `math` recipe's 320K tokens, and its sampling can take 30 s more.
- A recipe run with `eval_every=0` still downloads its evaluation dataset's metadata at start; nothing is evaluated.
- `404 Not Found` lines from huggingface.co are the tokenizer library probing optional files. The first run also
  downloads the tokenizer and the recipe's dataset to your machine (seconds to a minute, while the run waits).

## Differences from Tinker

- Full-parameter training unless the run was started with `--lora-rank`, so learning rates are about 10x lower than
  the cookbook's LoRA defaults (1e-6 to 2e-6 for RL on the 27B model). A LoRA run takes about 1e-5 (on
  `muse-glimmer-30b` not more: its answers degraded within four steps at 1e-4 in our check).
- One model per RL run. A recipe that needs a second model (a grader, an opponent, a teacher) has to point that
  client at another endpoint.
- The losses and calls in [compatibility.md](compatibility.md) marked "not yet".
