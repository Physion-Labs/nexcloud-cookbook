# Reference run logs

The per-step log (`steps.jsonl`) and dev log (`dev.jsonl`) of the reference RL run behind the README's numbers, with no
run ids and with two hardware fields removed from `nxc`. They were written by the script the reference run used, so
their fields differ a little from what `train.py` writes. The 60 lines of `steps.jsonl` sum to 4,093 prompts (`prompts`)
and 1,232 trained groups (`trained_groups`); `acc` is the share of sampled answers right, `types` the question types
drawn, and `nxc` NexCloud's metrics for the step. `dev.jsonl` holds the dev scores per question type at steps 20, 40 and
60 (`prompt` "answer_only"; SAT counts both option orders), the source of the README's dev table, plus a fourth line at
step 60 (`prompt` "format_dev") from a separate answer-format check that the recipe does not use.
