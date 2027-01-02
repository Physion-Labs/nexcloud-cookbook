"""Chat fine-tuning on NoRobots (9,500 human-written conversations): every weight trained, steps sized for the trainer.

    export NEXCLOUD_API_KEY=nk_live_...
    python recipes/chat_sft/data.py                  # no_robots_train.jsonl, no_robots_val.jsonl
    python recipes/chat_sft/train.py                 # uploads them, prints the steps and the price; starts nothing
    python recipes/chat_sft/train.py --yes           # start the job, follow it, print the validation loss

NexCloud packs a step by tokens, not by samples: without `batch_size` this data trains in 3 steps an epoch on
Qwen3.8-27B. This script asks for the batch that packs about `--tokens-per-step` tokens a step instead.
"""
import argparse
import hashlib
from pathlib import Path

from nexcloud import NexCloud


def uploaded(client, path, name):
    """The file as a dataset on the service: uploaded once, found again by its name, which ends in the file's hash."""
    name = f"{name} {hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]}"
    for dataset in client.datasets.list():
        if dataset.name == name and dataset.state == "ready":
            return dataset
    return client.datasets.wait(client.datasets.upload(path, name=name).id)


def batch_for(dataset, model, tokens_per_step):
    """Samples a step so that it packs about `tokens_per_step` tokens; a multiple of 8."""
    average = dataset.tokens[model]["total"] / dataset.samples
    return max(8, round(tokens_per_step / average / 8) * 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--train-type", default="full", choices=["full", "lora"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--tokens-per-step", type=int, default=131072, help="tokens a step packs")
    parser.add_argument("--name", default="chat_sft")
    parser.add_argument("--yes", action="store_true", help="start the job (it is charged per trained token)")
    args = parser.parse_args()
    client = NexCloud()
    train = uploaded(client, "no_robots_train.jsonl", "no_robots train")
    validation = uploaded(client, "no_robots_val.jsonl", "no_robots val")
    batch = batch_for(train, args.model, args.tokens_per_step)
    job = dict(model=args.model, dataset_id=train.id,
               params={"train_type": args.train_type, "num_train_epochs": args.epochs, "batch_size": batch,
                       "learning_rate": args.learning_rate, "val_dataset_id": validation.id})
    estimate = client.jobs.estimate(**job)
    print(f"{train.id}: {train.samples:,} samples, {train.tokens[args.model]['total']:,} tokens; batch_size {batch}: "
          f"{estimate.steps} steps, ${estimate.credits / 100:.2f} held")
    for warning in estimate.warnings:
        print("warning:", warning["text"])
    if not args.yes:
        return
    started = client.jobs.create(**job, name=args.name, tags=["chat_sft"])
    print(started.id, "queued")
    for event in client.jobs.events(started.id, follow=True):   # ends when training is over
        if event.type == "training.validation":
            total = f" of {estimate.steps}" if estimate.steps else ""   # a model with a tuned pack plans no step count
            print(f"step {event.data['step']:>4}{total}  val_loss {event.data['val_loss']:.4f}", flush=True)
    done = client.jobs.wait(started.id)
    if done.state != "succeeded":
        raise SystemExit(f"{started.id} {done.state}: {done.error}")
    points = client.jobs.metrics(started.id)
    speeds = sorted(point.tokens_per_s_per_gpu for point in points[1:])   # the first step compiles kernels
    speed = f"{speeds[len(speeds) // 2]:,} tokens/s/GPU (median)," if speeds else "one step: no steady speed,"
    print(done.state, speed, f"${client.jobs.billing(started.id).charged_credits / 100:.2f} charged")


if __name__ == "__main__":
    main()
