# Results: chess puzzles on NexCloud

All runs fully fine-tune the model `qwen4-35b-a3b`. Scores come from
`evaluate.py score` and paired comparisons from `evaluate.py compare` (exact two-sided McNemar test, paired percentile
bootstrap over puzzles, 10,000 resamples, seed 0). Tokens, steps, validation losses and training times are from
NexCloud's job records; charges are billed tokens at the list price of full fine-tuning, $0.40 per million tokens.

Tested with `nextron-cloud` 0.3.1, the SDK published as `nexcloud` since 0.4.0.

## Data

The data are built with `python recipes/chess_puzzles/data.py`. With the pinned packages every file is
byte-identical to the one behind these results (`recipes/chess_puzzles/data/stats.json`: `matches_reference`).

The Lichess puzzle database (revision `4617259`) holds 6,157,341 puzzles. Puzzles are split by the game they come from:
a hash of the game id sends 0.4% of games to test, 0.3% to dev and 0.3% to validation, the rest to training. Training
drops every puzzle whose position (piece placement and side to move) occurs in an evaluation pool, which leaves
6,092,592 training puzzles. Each evaluation set keeps one puzzle per position.

Table 1. **Data files.**

| File | Puzzles | Use |
|---|---|---|
| `sft_train_curated.jsonl` | 3,815,766 | training (main run) |
| `sft_train_1m.jsonl` | 1,000,000 | training, Table 4 |
| `sft_train_1m_clean.jsonl` | 999,985 | training, Table 4 |
| `sft_train_100k.jsonl` | 100,000 | LR sweep (Table 3), Table 4 |
| `sft_val_2k.jsonl` | 2,000 | validation loss during training |
| `dev_eval.jsonl` | 3,000 | choosing the LR |
| `test.jsonl` | 10,000 | test |
| `chessbench_test.jsonl` | 8,357 | test |

The 1M file is the first million training puzzles in a fixed hashed order, and the 100,000 file its first 100,000.
The curated file is the 1M file plus every other training puzzle rated 1400 or more and a seeded 10% of those rated
below 1400; any puzzle that shares an id, a position (before or after the opponent's move) or a source game with an
evaluation set is then removed, and one puzzle per position is kept. The cleaned 1M file applies the same removal to
the 1M file (15 puzzles removed). The ChessBench test set is ChessBench's 10,000 Lichess puzzles minus every puzzle
whose id or position is in the 1M file, test, dev or validation.

## Training

Table 2. **Training settings** (as echoed by NexCloud for each job).

| Setting | Value |
|---|---|
| Method | full fine-tuning (`train_type=full`) |
| Batch size | 512 |
| LR schedule | cosine, warmup ratio 0.03 |
| Weight decay / gradient clipping | 0.1 / 1.0 |
| Seed | 42 |
| max_seq_len | 131,072 (NexCloud's default; the longest sample is 278 tokens, none truncated) |
| Validation | `sft_val_2k.jsonl`; every 20 steps (100,000), 100 (1M), 200 (1M, 2 epochs), 370 (curated) |

Table 3. **LR sweep** (100,000 puzzles, 1 epoch, 197 steps; dev puzzles solved, of 3,000).

| LR | Full line | First move |
|---|---|---|
| 5e-6 | 9.83% | 25.87% |
| 1e-5 | 11.87% | 28.10% |
| 2e-5 | 12.40% | 30.27% |
| 4e-5 | 14.00% | 32.53% |
| 8e-5 | 14.57% | 34.60% |
| 1.6e-4 | 13.77% | 33.00% |

The two best LRs were within 0.6 points of each other; the larger runs use 4e-5.

Table 4. **Training data size** (Lichess test, 10,000 puzzles).

| Training file | Epochs | LR | Steps | Tokens | Final validation loss | Full line | First move | Charge | Training time |
|---|---|---|---|---|---|---|---|---|---|
| 100,000 | 1 | 8e-5 | 197 | 16,108,751 | 0.4474 | 14.61% | 33.35% | $6.44 | 15 min |
| 1M | 1 | 4e-5 | 1,964 | 161,095,619 | 0.2634 | 31.59% | 58.11% | $64.44 | 2 h 21 min |
| 1M, cleaned | 2 | 4e-5 | 3,928 | 322,186,416 | 0.2298 | 37.00% | 64.82% | $128.87 | 4 h 40 min |
| **curated** | 1 | 4e-5 | 7,492 | 622,646,446 | 0.1910 | **40.05%** | **70.14%** | $249.06 | 8 h 53 min |

Curated, 1 epoch, against the cleaned 1M file, 2 epochs: **+3.05 points** full line (95% CI 2.36 to 3.76; 799 puzzles
only the curated model solves, 494 only the other) and +5.32 first move (95% CI 4.51 to 6.13).

## Evaluation

Puzzles are sent as described in the README (Settings that change the scores). The untrained model is served directly
by NexCloud (`evaluate.py run --base`).

Table 5. **Test results.**

| Test set | Puzzles | Model | Full line | First move | Legal first move |
|---|---|---|---|---|---|
| Lichess | 10,000 | untrained | 0.68% | 4.19% | 28.28% |
| | | fine-tuned | **40.05%** | **70.14%** | 98.80% |
| ChessBench | 8,357 | untrained | 0.78% | 4.38% | 28.71% |
| | | fine-tuned | **41.53%** | **72.43%** | 98.59% |

Table 6. **Paired differences, fine-tuned − untrained** (`evaluate.py compare`), points.

| Test set | Metric | Difference | 95% CI | Only fine-tuned / only untrained | McNemar p |
|---|---|---|---|---|---|
| Lichess | full line | +39.37 | 38.41 to 40.34 | 3,949 / 12 | < 1e-300 |
| Lichess | first move | +65.95 | 64.97 to 66.92 | 6,681 / 86 | < 1e-300 |
| ChessBench | full line | +40.76 | 39.73 to 41.82 | 3,412 / 6 | < 1e-300 |
| ChessBench | first move | +68.05 | 67.02 to 69.07 | 5,756 / 69 | < 1e-300 |

Table 7. **By theme** (Lichess test; `evaluate.py score --by-theme`). Mates are split by length; other puzzles by game
phase. Full line / first move.

| Theme | Puzzles | Untrained | Fine-tuned |
|---|---|---|---|
| Mate in One | 1,517 | 4.35% / 4.35% | 85.30% / 85.30% |
| Mating Sequences | 1,713 | 0.12% / 4.85% | 70.29% / 83.95% |
| Opening Tactics | 335 | 0.00% / 3.28% | 38.51% / 74.33% |
| Middlegame Tactics | 3,026 | 0.00% / 2.91% | 20.75% / 57.57% |
| Endgame Tactics | 3,409 | 0.00% / 5.02% | 22.00% / 67.20% |

Table 8. **Other models, same puzzles and prompt** (`--prompt matched`: one zero-shot prompt for every model, not the training prompt,
temperature 0, at most 8,192 reply tokens, strict scoring). Claude Opus 5.5 and GPT-6 Sol ran with thinking set to low,
the Qwen models with thinking off; a call that failed to connect was sent again. Full line / first move.

| Theme | Puzzles | Untrained Qwen4 | Claude Opus 5.5 | GPT-6 Sol | Fine-tuned Qwen4 |
|---|---|---|---|---|---|
| Mate in One | 1,517 | 0.00% / 0.79% | 70.07% / 80.88% | 67.96% / 81.21% | **75.94%** / 86.16% |
| Mating Sequences | 1,713 | 0.00% / 0.88% | 53.59% / 79.22% | 46.23% / 71.86% | **68.94%** / 84.35% |
| Opening Tactics | 335 | 0.00% / 1.49% | 23.58% / 75.52% | 16.42% / 64.18% | **38.21%** / 73.73% |
| Middlegame Tactics | 3,026 | 0.00% / 0.56% | 14.01% / 58.56% | 9.32% / 51.78% | **20.72%** / 57.57% |
| Endgame Tactics | 3,409 | 0.00% / 0.44% | 14.73% / 66.15% | 10.56% / 60.08% | **21.80%** / 67.00% |
| **All** | 10,000 | 0.00% / 0.64% | 29.86% / 68.64% | 25.20% / 62.93% | **38.31%** / 70.25% |

Replies with no usable line under the strict rule: Claude Opus 5.5 203, GPT-6 Sol 312, fine-tuned Qwen 2 and untrained
Qwen 7,037 (4,464 write some or all moves in SAN, 1,470 near-UCI moves the strict rule rejects, 1,068 run to the
8,192-token limit and 35 are others).
