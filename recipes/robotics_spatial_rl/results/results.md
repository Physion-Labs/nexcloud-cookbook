# Results: untrained vs after RL, per test set

Model: Qwen4-35B-A3B, untrained (served directly) and after the 60-step RL run in `train.py`. Every number below is
printed by `evaluate.py score` and `evaluate.py compare` from the replies in `replies/untrained/` and `replies/final/`.
Settings for both models: greedy, thinking off, replies up to 1,024 tokens, system message "You are a helpful
assistant.", the same lenient answer reader; one inference run per model and test set.

## Scores

| Test set | Unit | Untrained | After RL |
|---|---|---:|---:|
| SAT synthetic | 4,001 questions, right in both option orders | 1,527 (38.17%) | 3,284 (82.08%) |
| SAT real | 150 questions, right in both option orders | 71 (47.33%) | 116 (77.33%) |
| XVR | 1,866 questions | 928 (49.73%) | 1,244 (66.67%) |
| RefSpatial | 134 questions, mean share of points inside the target | 81.3 (60.67%) | 86.5 (64.55%) |
| RefSpatial, unseen | 51 questions, same metric | 22.92 (44.93%) | 28 (54.90%) |
| RoboSpatial | 152 questions | 115 (75.66%) | 120 (78.95%) |
| MMSI-Bench | 1,000 questions | 349 (34.90%) | 408 (40.80%) |
| CV-Bench 2D | 1,438 questions (official score, mean of ADE20K and COCO: 79.67 → 83.73) | 1,155 (80.32%) | 1,210 (84.14%) |
| CV-Bench 3D | 1,200 questions | 1,114 (92.83%) | 1,144 (95.33%) |
| SpinBench | 2,739 questions | 1,968 (71.85%) | 2,021 (73.79%) |

Replies cut at 1,024 tokens (counted wrong): untrained XVR 10, RefSpatial 1, MMSI 5; after RL none.

## Paired comparison (after RL minus untrained)

The 95% CI is a paired bootstrap over questions (10,000 draws, seed 0). "Fixed" and "broken" count the questions
only the trained or only the untrained model got right; p is the exact two-sided McNemar test on them.

| Test set | Change (points) | 95% CI | Fixed | Broken | McNemar p |
|---|---:|---|---:|---:|---:|
| SAT synthetic | +43.91 | +41.89 to +45.84 | 2,083 | 326 | 1.9e-312 |
| SAT real | +30.00 | +22.00 to +38.00 | 48 | 3 | 2.0e-11 |
| XVR | +16.93 | +14.31 to +19.61 | 501 | 185 | 1.6e-34 |
| RefSpatial | +3.88 | −4.04 to +11.53 | | | |
| RefSpatial, unseen | +9.97 | −2.94 to +23.53 | | | |
| RoboSpatial | +3.29 | −3.29 to +9.87 | 16 | 11 | 0.44 |
| MMSI-Bench | +5.90 | +2.50 to +9.30 | 184 | 125 | 9.4e-4 |
| CV-Bench 2D | +3.82 | +2.16 to +5.49 | 105 | 50 | 1.2e-5 |
| CV-Bench 3D | +2.50 | +1.33 to +3.67 | 40 | 10 | 2.4e-5 |
| SpinBench | +1.94 | +0.22 to +3.61 | 313 | 260 | 0.030 |

RefSpatial scores are shares of points, not right/wrong, so it has no McNemar test. With a Holm correction across the
seven test sets unlike the training data (all but SAT real, SAT synthetic and XVR), MMSI-Bench, CV-Bench 2D and
CV-Bench 3D stay significant; SpinBench (p = 0.030) does not: about 0.12 after correction, counting RefSpatial (whose
bootstrap CIs include 0) as not significant, or 0.06 over the five sets with a McNemar test alone. The CIs in the table
are not corrected.

## Notes

- **Same letter for both option orders (SAT).** A SAT question counts only if both option orders are right. The
  untrained model gives the same letter for both orders on 69 of 150 SAT real questions (54 "B", 15 "A") and 2,177 of
  4,001 SAT synthetic questions; the trained model on 10 and 209. Scored per order: SAT real 70.33 → 80.67, SAT
  synthetic 65.40 → 84.69.
- **SpinBench answer letters.** The trained model answers "A" 1,096 times against 892 untrained (1,130 questions have
  answer "A"); its balanced accuracy (mean accuracy over the four answer letters) falls from 74.33% to 71.83%.
- **SAT real and training.** 127 of its 150 questions belong to 4 of SAT's 5 training question types and use the same
  2-option prompt; the other 23 ask about the camera's own movement.

- **Strict answer reading.** Accepting only a bare letter (RoboSpatial: a bare yes or no), the untrained model would score CV-Bench 2D 54.52, CV-Bench
  3D 65.92, SAT real 42.67 and RoboSpatial 66.45, because it often answers in a sentence. The trained model's scores are the same under
  both readers.

## Training run

| | |
|---|---|
| Steps | 60 |
| Prompts sampled | 4,093 (2,880 drawn + 1,213 swapped-option copies), 16 answers each |
| Groups trained | 1,232 (40 at step 1, 19 at step 20, 9 at step 40, 10 at step 60; 6 to 20 a step from step 40 on) |
| Share of sampled answers right | 51.6% at step 1, 62.1% at step 20, 81.1% at step 40, 75.2% at step 60 |
| Tokens (NexCloud's run record, the billing basis; includes the dev checks) | training 22,074,578; sampled 4,441,869; prompt 7,867,254 |
| Cost at list price | $8.83 + $2.67 + $0.94 = $12.44 (no cached prompt tokens) |
| Billed run time | 5,286 s (1 h 28 min) |

Dev set (2,552 questions, greedy, log only):

| Step | XVR | SAT (both orders) | Mean |
|---:|---:|---:|---:|
| 20 | 64.10 | 49.30 | 56.70 |
| 40 | 69.23 | 75.78 | 72.51 |
| 60 | 71.37 | 86.27 | 78.82 |
