# Compatibility

Tested with `tinker` 0.39.0 and `tinker-cookbook` 0.6.1; the API rows added on 2026-12-10 (per-token advantages, `dro`,
`gspo`, custom losses, `grad_clip_norm`, `seed`, top-k logprobs, LoRA) with `tinker` 0.43.0.

## Tinker API

| | Status |
|---|---|
| Sampling: `num_samples`, `max_tokens`, stop strings and token ids, `temperature`, `top_p`, `top_k`, `seed`, logprobs | yes |
| `topk_sample_logprobs`, `topk_prompt_logprobs`, `prompt_logprobs_last_n` | yes |
| `target_prompt_logprobs`, `prompt_alt_tokens_k` (logprobs of tokens you name) | no: ask for a position's likeliest tokens with `topk_prompt_logprobs` |
| `forward_backward` + `optim_step`, `loss_fn` `importance_sampling`, `ppo`, `cispo` | yes |
| `loss_fn` `cross_entropy`, a weight per token | yes |
| Per-token advantages (the cookbook's `kl_penalty_coef` > 0) | yes |
| `loss_fn` `dro` (`loss_fn_config={"beta": ...}`) and `gspo` | yes. A `gspo` step with a `sequence_ratio_mask`, or in a run whose sequences are split over GPUs ([serverless-rl.md](serverless-rl.md#long-context)), first scores its sequences at the current weights, billed as a forward pass |
| Custom losses (`forward_backward_custom`) | yes; the loss function runs in your process. One forward pass and one training pass a step |
| Single-turn and multi-turn sequences (environment tokens between the model's turns) | yes |
| Adam parameters per step | yes. `grad_clip_norm` applies in a run that clips gradients (the default); 0 keeps the run's `max_grad_norm` |
| `forward` (no update) and `compute_logprobs`: the current weights' logprobs, scored by the sampler | yes |
| `get_server_capabilities`, `get_info`, tokenizer lookup | yes. On `qwen4-35b-a3b`, `get_tokenizer()` cannot load the model's tokenizer: `pip install tiktoken xgrammar`, then `AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)` |
| `loss_fn` `stable_reinforce` | not yet (its definition is not public). Pass `loss_fn=importance_sampling`. |
| `save_state(name)` during a run, with `ttl_seconds` and `overwrite` | yes. The weights are written between two steps (seconds in a LoRA run, 30-80 seconds for all weights) and kept 30 days at most; `nexcloud rl saves` lists them |
| `create_training_client_from_state(path)` | yes, in a run started from that save (`nexcloud rl start --from-job <run>/<name>`): a run loads weights when it starts. A LoRA run started from a save of the same adapters trains them on |
| `create_training_client_from_state_with_optimizer(path)` | yes, in a LoRA run started from a save of the same adapters with `--with-optimizer` |
| A sampling client on a saved path | until the run trains its next step; after that it is refused. A run samples its current weights only |
| The rest client: `list_training_runs`, `get_training_run`, `list_checkpoints`, `list_user_checkpoints`, `get_weights_info_by_tinker_path`, `delete_checkpoint`, `set_checkpoint_ttl...` | yes, also after the run has ended. A ttl longer than a save can be kept (30 days) is cut to that |
| Downloading through the SDK (`save_weights_external`, `get_external_weights_urls`), publishing and copying checkpoints | not yet: download with `nexcloud rl download-save` |
| LoRA | yes, when the run is started with a rank (`nexcloud rl start --lora-rank 32`); the training client's `rank` must be the run's. A run started without one trains all weights and ignores `lora_config` |
| Images in prompts | not through Tinker's API; this SDK's `rl.connect` takes them ([`recipes/rl_images.py`](../recipes/rl_images.py)), except in a run whose sequences are split over GPUs ([serverless-rl.md](serverless-rl.md#long-context)) |
| More than one training client, or a second model, in one RL run | no |

Unsupported calls fail with a message that says so; they do not train something else silently.

One difference in timing: `forward_backward` only queues data, and its future resolves when the `optim_step` after it has
run. Submit `optim_step` before you wait for the `forward_backward` result, as the cookbook's loops do:

```python
fwd_bwd = training_client.forward_backward(data, "importance_sampling")
optim = training_client.optim_step(tinker.AdamParams(learning_rate=2e-6))
result, _ = fwd_bwd.result(), optim.result()
```

[recipes/tinker_loop.py](../recipes/tinker_loop.py) is a complete loop of this kind in 60 lines.

One `optim_step` takes one `loss_fn`: every `forward_backward` since the last step must use the same loss and thresholds.

## Cookbook recipes

| Recipe | Status | Notes |
|---|---|---|
| `math_rl` (arithmetic, gsm8k, math, polaris, deepmath) | tested: gsm8k, math | `loss_fn=importance_sampling` |
| `code_rl` | tested | needs SandboxFusion; 16K context |
| `rl_basic` | tested (2 steps) | as shipped: 2,048 replies a step; pass `learning_rate=1e-6` |
| `sl_basic` | tested, with its test-set loss (`compute_logprobs`) | |
| `chat_sl` | same loop as `sl_basic`; untested | |
| `rl_loop` | tested (3 steps) | `loss_fn=importance_sampling learning_rate=1e-6` |
| `verifiers_rl` | cookbook bug at 0.6.1 (`custom_do_group_rollout` lacks `termination`) | not a NexCloud issue |
| `rubric`, `preference`, `multiplayer_rl` | not in one RL run | they need a second model (grader or opponent) |
| `distillation`, `prompt_distillation` | not in one RL run | they need a teacher model |
| `search_tool`, `harbor_rl` | untested | |
| `vlm_classifier`, `audio` | no | text only |
