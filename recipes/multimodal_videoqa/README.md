# Video QA: answering questions about short clips from 16 frames

This recipe fine-tunes Qwen3.8-27B on NexCloud to answer multiple-choice questions about what happens in a short video
clip (memory, abstraction, physics, semantics), so teams can build video search, monitoring and assistive tools. Each
clip is shown as 16 still frames, sent as images ahead of the question; the model answers with the letter of one of
three options. The data come from [Perception Test](https://github.com/google-deepmind/perception_test): the model
trains on the 7,392 questions of its official train split (1,955 clips) and is tested on 3,621 questions about 1,000
clips of its validation split.

**Fine-tuning raises test accuracy from 65.3% (untrained model) to 83.2% with LoRA and 85.2% with full fine-tuning:
+17.9 points (95% CI 16.1 to 19.7) and +19.9 points (18.0 to 21.7).** Counting the untrained model's unreadable
replies (7.65%) as chance guesses instead of wrong, the gains are +15.3 points (95% CI 13.6 to 17.1) and +17.3 (15.6 to
19.1). Both runs train 3 epochs on one node of 8 H100s, with the same data and settings except the method and learning
rate. NexCloud bills both methods at the same per-token
price: **$80.24** per run (80.2 million billed tokens). From submission to a servable model, full fine-tuning took
**1 h 45 min** and LoRA **1 h 12 min**.

## Results

**Setup.** 3,621 test questions about 1,000 clips (chance 33.3%), 16 frames per clip, greedy decoding. Confidence
intervals (95%) resample whole clips, since the questions of one clip share a video.

![Test accuracy of full fine-tuning, LoRA and the untrained model, overall and by question area](results/headline.png)

Figure 1. **Test accuracy (%)**, overall and by Perception Test question area. The untrained Qwen3.8-27B is measured
under the same evaluation protocol. Gain over the untrained model: full fine-tuning +19.9 (95% CI 18.0 to 21.7), LoRA
+17.9 (16.1 to 19.7). Full − LoRA in this run: +1.99 (0.81 to 3.16); by area in
[results/results.md](results/results.md), Table 5.

**Question wording.** 74% of test questions (2,689 of 3,621) have the same wording, question and options, as a training
question, though on a different clip. On the 932 with unseen wording, full fine-tuning scores 82.30%, LoRA 80.69% and
the untrained model 66.85% (Table 4 in [results/results.md](results/results.md)).

Table 1. **Training.**

| | Full fine-tuning | LoRA |
|---|---|---|
| Learning rate | 1e-5 | 4e-4 |
| Steps (3 epochs, batch 64) | 348 | 348 |
| Billed tokens / charge | 80,236,008 / $80.24 | 80,236,008 / $80.24 |
| Throughput (tokens/s per GPU, median) | 2,726 | 2,641 |
| Submission to servable model | 1 h 45 min | 1 h 12 min |

Full fine-tuning's time includes 11.5 min in the queue and about 18 min of one-time preparation of the new image
dataset; the LoRA job reused it. Frames and question make up almost all of the tokens; only the answer letter is
trained on. Each method was trained
once, so the intervals cover test sampling only. Settings, the frame-count results and the per-area comparison are in
[results/results.md](results/results.md).

## Quick start

**Requirements.** Python 3.12, a NexCloud API key, and image input enabled for your organisation
(`nextron-cloud models` lists `image` under `input` for `qwen3.8-27b`). Every command below runs from the root of this
repository; data and replies are written under `recipes/multimodal_videoqa/`.

```bash
pip install "nextron-cloud>=0.1.0rc57" "numpy==2.3.4" "av==19.0.2" "pillow==13.0.0"
export NEXTRON_API_KEY=nk_live_...

# 1. Data (free): downloads the annotations and reads only the 3,255 needed clips out of DeepMind's zips (about
#    45 GB transferred), then writes 16 frames per clip and the JSONL files. Peak disk about 4 GB.
python recipes/multimodal_videoqa/data.py          # writes recipes/multimodal_videoqa/data/

# 2. Train: uploads the training file with its frames (free), prints the estimate and stops;
#    --yes creates the job and waits until the model can be served.
python recipes/multimodal_videoqa/train.py --method full          # or --method lora
python recipes/multimodal_videoqa/train.py --method full --yes    # PAID: $80.24; about 1 h 45 min

# 3. Evaluate: prints the price and stops; --yes serves the model, asks all 3,621 questions, stops the run.
python recipes/multimodal_videoqa/evaluate.py run --job job_... \
    --out recipes/multimodal_videoqa/results/full_test.jsonl --yes
python recipes/multimodal_videoqa/evaluate.py run --job job_... \
    --out recipes/multimodal_videoqa/results/lora_test.jsonl --yes   # the LoRA job
python recipes/multimodal_videoqa/evaluate.py run --base \
    --out recipes/multimodal_videoqa/results/base_test.jsonl --yes   # the untrained model
python recipes/multimodal_videoqa/evaluate.py score recipes/multimodal_videoqa/results/full_test.jsonl     # free
python recipes/multimodal_videoqa/evaluate.py compare recipes/multimodal_videoqa/results/full_test.jsonl \
    recipes/multimodal_videoqa/results/lora_test.jsonl                                                 # free; paired CIs
```

**Evaluation time.** About 75 to 110 minutes per model: 7 to 13 minutes to load the model, then 65 to 95 minutes for
the 3,621 questions (8 requests in flight). An interrupted `evaluate.py run` resumes from the saved replies.

**Our replies.** The fine-tuned models' replies behind Figure 1 ship in `results/replies/` (`full_test.jsonl`,
`lora_test.jsonl`). After step 1, these commands give their accuracies, intervals and the full − LoRA comparison
(free):

```bash
python recipes/multimodal_videoqa/evaluate.py score recipes/multimodal_videoqa/results/replies/full_test.jsonl \
    recipes/multimodal_videoqa/results/replies/lora_test.jsonl
python recipes/multimodal_videoqa/evaluate.py compare recipes/multimodal_videoqa/results/replies/full_test.jsonl \
    recipes/multimodal_videoqa/results/replies/lora_test.jsonl
```

## Settings that change the scores

- **Frames.** 16 per clip, at the centres of 16 equal time segments, long side 640 px, JPEG quality 90. Rebuild them
  with the pinned `av` and `pillow`; other versions can decode or encode slightly different pixels.
- **Prompt.** The user turn exactly as stored in `test_16f.jsonl`: the 16 frames as base64 JPEG `image_url` parts,
  then the question, its three options and "Answer with the option's letter from the given choices directly."; no
  system prompt, thinking off.
- **Decoding.** Greedy (temperature 0), one reply, `max_tokens` 32, through the inference run's OpenAI-compatible
  endpoint. Both fine-tuned models answer with a single letter.
- **Scoring.** A bare letter, the exact text of one option, or a letter followed by ".", ")", ":" or a space counts as
  that option; anything else is wrong. The untrained model gives no readable answer on 7.65% of questions; the
  fine-tuned models on none. Counting those 277 replies as chance guesses (1 in 3), the untrained model scores 67.84%
  and the gains are +15.35 (LoRA) and +17.33 (full fine-tuning) points.
- **Vision encoder.** NexCloud keeps the vision encoder frozen in both methods; full fine-tuning trains all
  language-model weights, LoRA trains rank-32 adapters on them.
- **Run-to-run differences.** Greedy decoding on NexCloud is not bit-identical across runs, so scores can differ
  slightly from Figure 1.

## Experiments to try

**Learning rates.** The learning rates come from our text recipes (full 1e-5, LoRA 4e-4). NexCloud's built-in sweep
trains one job per learning rate; without `--yes` it prints each job's estimate only. Get the dataset id with
`python recipes/multimodal_videoqa/train.py` (uploads and estimates only; free). For LoRA, use `train_type=lora` and
sweep `learning_rate=2e-4,4e-4,8e-4`.

```bash
nextron-cloud sweep --name videoqa-lr-full --model qwen3.8-27b --dataset ds_... --layout 1x8-h100 \
    --param train_type=full --param num_train_epochs=3 --param batch_size=64 --param seed=42 \
    --param max_seq_len=32768 --param max_grad_norm=0 \
    --grid learning_rate=5e-6,1e-5,2e-5           # add --yes to start the jobs
```

Score each sweep job on the 1,095 dev questions (300 validation clips outside the test set) and keep the test set for
the final choice:

```bash
python recipes/multimodal_videoqa/evaluate.py run --job job_... \
    --eval-file recipes/multimodal_videoqa/data/dev_16f.jsonl \
    --out recipes/multimodal_videoqa/results/<name>_dev.jsonl --yes
```

**Frames and training-set size.** `data.py --frames 4,8,16 --train-clips 300,1000,all` also writes 4- and 8-frame files
(`test_4f.jsonl`, `train_8f.jsonl`, ...) and nested training subsets (`train_300c_16f.jsonl`, ...). Evaluate with
`--eval-file`, train with `--train-file`. Fewer frames use fewer tokens per question in training and inference.

**Gradient clipping.** The reported runs train without clipping (`train.py` sends `max_grad_norm` 0; NexCloud's
default for this model is 1.0); add `--max-grad-norm 1.0` to `train.py` (or `--param max_grad_norm=1.0` to the sweep)
to try it.

## Licences

- Data: Perception Test (CC BY 4.0); Pătrăucean et al., NeurIPS 2023, arXiv:2305.13786.
- Model: Qwen3.8-27B (see its model card).
- Recipe code: Apache 2.0 ([LICENSE](../../LICENSE)).
