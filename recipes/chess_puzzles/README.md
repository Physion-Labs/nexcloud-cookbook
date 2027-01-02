# Chess puzzles: the full solution line from a position

This recipe fully fine-tunes Qwen4-35B-A3B on NexCloud to solve chess puzzles from the
[Lichess puzzle database](https://database.lichess.org/#puzzles). Each prompt gives the position (FEN) after the
opponent's move, the side to play and that move; the model answers with the whole solution line in UCI notation, its
own moves and the opponent's forced replies (for example `e8e2 h2h1 c3c1`). A reply counts only if the full line
matches the Lichess solution; as on Lichess, a different move that gives checkmate is also accepted and ends the line.
The model trains on 3,815,766 puzzles and is tested on 10,000 held-out puzzles from games that no training puzzle
comes from, and on 8,357 puzzles of the [ChessBench](https://github.com/google-deepmind/searchless_chess) puzzle set.

**Full fine-tuning solves 40.05% of the 10,000 test puzzles in full (untrained model: 0.68%, so a gain of 39.37 points,
95% CI 38.41 to 40.34) and finds the first move in 70.14% (untrained: 4.19%).** A reply that writes moves after the checkmate still counts,
as on Lichess; if the reply must stop at the mate, the fine-tuned model solves 38.06% (untrained: 0.02%, a gain of
38.04 points, 95% CI 37.10 to 39.00), and 39.62% of the ChessBench puzzles. Asked with one shared zero-shot prompt
instead of its training prompt, so that every model gets the same question, it solves 38.31% of the same puzzles in full, against 29.86% for Claude Opus 5.5 and 25.20% for GPT-6 Sol. More training
data helps: the same recipe on 100,000 puzzles solves 14.61%, on 1 million 31.59%. The run trains 1 epoch, 7,492 steps:
**$249.06** per run at NexCloud's list price (622.6 million tokens at $0.40 per million). Training took
**8 h 53 min**.

## Results

**Setup.** 10,000 test puzzles and 8,357 ChessBench puzzles, greedy decoding, one reply each. The learning rate (LR)
was swept on 3,000 separate dev puzzles ([results/results.md](results/results.md), Table 3); the final model read each
test set once. The untrained model gets three
solved training puzzles as examples before each puzzle and thinking off, so that it answers in the same format.
Confidence intervals (95%) are paired bootstraps over puzzles.

![Lichess puzzles solved in full by theme: fine-tuned Qwen4-35B-A3B, Claude Opus 5.5 and GPT-6 Sol](results/headline.png)

Figure 1. **Lichess test puzzles solved in full, by theme**, with one zero-shot prompt for every model (Table 2),
except the untrained Qwen4-35B-A3B, shown as the light segment and the number before "→" with its own three-shot
prompt (Table 1). Claude Opus 5.5 and GPT-6 Sol ran with thinking set to low and the Qwen models
with thinking off; neither frontier model ran at its highest thinking setting. With the shared zero-shot prompt the untrained model
scores 0.00% (Table 2), and that is mostly format: 70% of its replies give no line the strict rule can read (of those
7,037 replies, 4,464 write some or all moves in standard algebraic notation (SAN) rather than UCI, 1,470 write near-UCI
moves the strict rule rejects (check signs, capital promotion letters, `x` or a piece letter), 1,068 reach the token limit and 35 are others; only 6 replies of
all 10,000 contain no move). Scored with Table 1's generous reader
instead, the same replies solve 0.41% and find the first move in 2.84%; with its own prompt it solves 0.68%.

Table 1. **Puzzles solved** (`evaluate.py score`).

| Test set | Puzzles | Untrained: full line / first move | Fine-tuned: full line / first move |
|---|---|---|---|
| Lichess, held-out games | 10,000 | 0.68% / 4.19% | **40.05% / 70.14%** |
| ChessBench, puzzles not in the training data | 8,357 | 0.78% / 4.38% | **41.53% / 72.43%** |

The fine-tuned model's first move is a legal move in 98.80% of the test puzzles (untrained: 28.28%).

Table 2. **Other models, same puzzles and prompt.** The 10,000 Lichess test puzzles with one zero-shot prompt for
every model (the position, then an instruction to answer with the line in UCI), temperature 0, at most 8,192 reply
tokens, the same scorer. Claude Opus 5.5 and GPT-6 Sol ran with thinking set to low, the Qwen models with thinking
off; a call that failed to connect was sent again. Replies with no usable line under the strict rule: Opus 5.5 203,
GPT-6 Sol 312, fine-tuned Qwen 2, untrained Qwen 7,037.

| Model | Full line | First move |
|---|---|---|
| **Qwen4-35B-A3B, fine-tuned** | **38.31%** | 70.25% |
| Claude Opus 5.5 | 29.86% | 68.64% |
| GPT-6 Sol | 25.20% | 62.93% |
| Qwen4-35B-A3B, untrained | 0.00% | 0.64% |

The strict rule accepts lowercase UCI only: a capital promotion letter (`e7e8Q`) or a check or mate sign (`+`, `#`)
makes a reply unusable, and the shared prompt asks for UCI but does not say lowercase or without signs.

Table 3. **Training.** Billed tokens and validation loss from NexCloud's job record (`nextron-cloud report`); charge
at list price.

| | Fine-tuned |
|---|---|
| LR | 4e-5 |
| Steps (1 epoch, batch size 512 asked) | 7,492 |
| Tokens / charge | 622,646,446 / $249.06 |
| Validation loss, step 370 → 7,492 | 0.3991 → 0.1910 |
| Training time | 8 h 53 min |

NexCloud packs each step to a fixed number of tokens, so its job notice reports about 509 samples per step rather
than the 512 asked: one epoch is 7,492 steps, not 7,453 (3,815,766 / 512), and the billed tokens equal exactly one
pass over the training file.

Table 4. **Ablation: training data.** The same recipe on smaller training files; Lichess test, full line / first
move.

| Training file | Epochs | LR | Steps | Full line | First move | Charge (list price) | Training time |
|---|---|---|---|---|---|---|---|
| 100,000 puzzles | 1 | 8e-5 | 197 | 14.61% | 33.35% | $6.44 | 15 min |
| 1,000,000 puzzles | 1 | 4e-5 | 1,964 | 31.59% | 58.11% | $64.44 | 2 h 21 min |
| 999,985 puzzles (1M, cleaned) | 2 | 4e-5 | 3,928 | 37.00% | 64.82% | $128.87 | 4 h 40 min |
| **3,815,766 puzzles (curated)** | 1 | 4e-5 | 7,492 | **40.05%** | **70.14%** | $249.06 | 8 h 53 min |

The curated file adds every unused puzzle rated 1400 or more and 10% of the easier ones to the 1M file. One epoch on
it gives +3.05 points (95% CI 2.36 to 3.76) over two epochs on the 1M file. Settings and the LR sweep are in
[results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.12 and a NexCloud API key. Every command below runs from the root of this repository; data
and replies are written under `recipes/chess_puzzles/`.

```bash
pip install "nextron-cloud>=0.3.1" "pyarrow==22.0.0" "chess==1.11.2"
export NEXTRON_API_KEY=nk_live_...

# 1. Data (free): downloads the Lichess puzzle database and ChessBench's puzzles at pinned versions (0.85 GB) and
#    writes the training, validation, dev and test files. About 10 min after the download.
python recipes/chess_puzzles/data.py          # writes recipes/chess_puzzles/data/

# 2. Train: uploads the training and validation files (1.7 GB, free), prints the estimate and stops;
#    --yes creates the job, waits until the model can be served, then prints the charge (jobs.billing) and the
#    loss curve (jobs.metrics: last training loss, first and last validation loss; saved to data/<job id>_loss.json).
python recipes/chess_puzzles/train.py
python recipes/chess_puzzles/train.py --yes   # PAID: $249.06 at list price; about 9 h of training plus queue time

# 3. Evaluate: prints the price and stops; --yes serves the model, asks all 10,000 test puzzles, stops the run,
#    then prints the run's bill (jobs.billing) and saves it next to the replies as <name>.billing.json.
python recipes/chess_puzzles/evaluate.py run --job job_... --set test \
    --out recipes/chess_puzzles/results/full_test.jsonl --yes
python recipes/chess_puzzles/evaluate.py run --base --set test \
    --out recipes/chess_puzzles/results/base_test.jsonl --yes          # the untrained model, served directly

# 4. Score (free)
python recipes/chess_puzzles/evaluate.py score recipes/chess_puzzles/results/full_test.jsonl \
    recipes/chess_puzzles/results/base_test.jsonl
python recipes/chess_puzzles/evaluate.py compare recipes/chess_puzzles/results/full_test.jsonl \
    recipes/chess_puzzles/results/base_test.jsonl                       # paired CIs
```

For ChessBench use `--set chessbench` with `run`, `score` and `compare`. The untrained run renders its prompt with
Qwen4's chat template (thinking off), so it needs Qwen4's tokenizer from Hugging Face: `pip install
"transformers==5.23.0" "jinja2==3.1.6"` first. The same holds for `--prompt matched`, which reproduces the Qwen rows of Table 2.

**Reference replies.** The Qwen replies behind Tables 1 and 2 ship in `results/replies/` (`full_*.jsonl` fine-tuned,
`base_*.jsonl` untrained; `*_matched.jsonl` with `--prompt matched`). After step 1, these commands give the numbers
above (free):

```bash
R=recipes/chess_puzzles/results/replies
python recipes/chess_puzzles/evaluate.py score $R/full_test.jsonl $R/base_test.jsonl --by-theme
python recipes/chess_puzzles/evaluate.py score $R/full_chessbench.jsonl $R/base_chessbench.jsonl --set chessbench
python recipes/chess_puzzles/evaluate.py score $R/full_test_matched.jsonl $R/base_test_matched.jsonl --prompt matched --by-theme
python recipes/chess_puzzles/evaluate.py compare $R/full_test.jsonl $R/base_test.jsonl
# the reply must stop at the mate (38.06%, 0.02%, ChessBench 39.62%):
python recipes/chess_puzzles/evaluate.py score $R/full_test.jsonl $R/base_test.jsonl --stop-at-mate
python recipes/chess_puzzles/evaluate.py score $R/full_chessbench.jsonl --set chessbench --stop-at-mate
python recipes/chess_puzzles/evaluate.py compare $R/full_test.jsonl $R/base_test.jsonl --stop-at-mate
```

## Settings that change the scores

- **Prompt.** The user turn exactly as stored in `test.jsonl`, no system prompt. The untrained model gets three solved
  training puzzles (1, 3 and 5 moves) as earlier turns and thinking off.
- **Decoding.** Greedy (temperature 0), one reply; `max_tokens` 1,024 for the fine-tuned model (no reply reaches it),
  4,096 for the untrained model.
- **Scoring.** Full line and first move as above; moves after a checkmate are not read (199 of the 4,005 Lichess solves and
  160 of the 3,471 ChessBench solves write extra moves after the mate; counted as wrong (`--stop-at-mate`), the scores are 38.06%
  and 39.62%). The rule for reading the answer is at the top of `evaluate.py`.

## Experiments to try

**LRs.** NexCloud's built-in sweep trains one job per LR; without `--yes` it prints each job's estimate only. Get the
dataset ids with `python recipes/chess_puzzles/train.py --train-file recipes/chess_puzzles/data/sft_train_100k.jsonl`
(uploads and estimates only; free). This is the reference grid at 100,000 puzzles ([results/results.md](results/results.md), Table 3):

```bash
nextron-cloud sweep --name chess-lr --model qwen4-35b-a3b --dataset ds_... \
    --param train_type=full --param num_train_epochs=1 --param batch_size=512 --param lr_scheduler_type=cosine \
    --param warmup_ratio=0.03 --param weight_decay=0.1 --param max_grad_norm=1.0 --param seed=42 \
    --param eval_steps=20 --param val_dataset_id=ds_... \
    --grid learning_rate=5e-6,1e-5,2e-5,4e-5,8e-5,1.6e-4         # add --yes to start the jobs
nextron-cloud report job_... job_...                             # settings, losses, tokens and time side by side
```

Score each sweep job on the 3,000 dev puzzles (`evaluate.py run --job job_... --set dev`) and keep the highest
full-line count. In the reference grid 8e-5 led 4e-5 by 0.57 points (14.57% vs 14.00%); the larger runs in Table 4 used
4e-5.

**Training data.** The rows of Table 4 (`--yes` starts each job):

```bash
D=recipes/chess_puzzles/data
python recipes/chess_puzzles/train.py --train-file $D/sft_train_100k.jsonl --lr 8e-5 --eval-steps 20
python recipes/chess_puzzles/train.py --train-file $D/sft_train_1m.jsonl --eval-steps 100
python recipes/chess_puzzles/train.py --train-file $D/sft_train_1m_clean.jsonl --epochs 2 --eval-steps 200
```

## Licences

| Data | Used for | Licence |
|---|---|---|
| [Lichess puzzle database](https://huggingface.co/datasets/Lichess/chess-puzzles) (revision `4617259`) | training, validation, dev and test puzzles | CC0 |
| [ChessBench puzzles](https://github.com/google-deepmind/searchless_chess) (`puzzles.csv`) | 8,357 test puzzles | CC0 (Lichess portions) and CC BY 4.0 |

- Model: Qwen4-35B-A3B, Apache 2.0 ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- ChessBench: Ruoss et al., "Amortized Planning with Large-Scale Transformers: A Case Study on Chess", NeurIPS 2024
  ([arXiv:2402.04494](https://arxiv.org/abs/2402.04494)).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
