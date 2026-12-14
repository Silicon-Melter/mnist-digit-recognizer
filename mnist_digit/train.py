"""Train one ensemble member.

    python -m mnist_digit.train --arch vgg --seed 1 --out runs/
    python -m mnist_digit.train --arch resnet --seed 11 --elastic 0.5 --out runs/

Each run writes ``runs/<arch>_s<seed>/``:
    model.keras      final weights (no early stopping: the ensemble rule, not the
                     member's own val curve, decides what is kept)
    val_probs.npy    softmax on the 6,300 validation images, used by ensemble.py
    history.csv      per-epoch loss / accuracy / learning rate
    config.json      every hyperparameter, plus val errors and wall time

The test split is never loaded here.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import SEED


def set_determinism(seed: int) -> None:
    """Seed python/numpy/tf and request deterministic kernels (same seed -> same weights)."""
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


@tf.keras.utils.register_keras_serializable(package="mnist_digit")
class WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Linear warm-up from 0 to ``peak_lr``, then cosine decay to ``floor * peak_lr``.

    Warm-up keeps Adam's early, badly-estimated second moments from taking large steps
    while BatchNorm statistics are still settling; the cosine tail anneals into a flat
    minimum without a hand-tuned step schedule.
    """

    def __init__(self, peak_lr, total_steps, warmup_steps, floor=0.0):
        self.peak_lr, self.total_steps = float(peak_lr), int(total_steps)
        self.warmup_steps, self.floor = int(warmup_steps), float(floor)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = self.peak_lr * step / max(1, self.warmup_steps)
        t = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        t = tf.clip_by_value(t, 0.0, 1.0)
        cos = self.floor + (1 - self.floor) * 0.5 * (1 + tf.cos(math.pi * t))
        return tf.where(step < self.warmup_steps, warm, self.peak_lr * cos)

    def get_config(self):
        return dict(peak_lr=self.peak_lr, total_steps=self.total_steps,
                    warmup_steps=self.warmup_steps, floor=self.floor)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=["branch", "vgg", "resnet"])
    p.add_argument("--seed", type=int, default=1, help="member seed (init, shuffling, augmentation)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="peak learning rate (Adam)")
    p.add_argument("--warmup-epochs", type=float, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--elastic", type=float, default=0.0, help="fraction of each batch elastically distorted")
    p.add_argument("--limit", type=int, default=0, help="train on the first N images only (smoke tests)")
    p.add_argument("--out", type=Path, default=Path("runs"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_determinism(args.seed)

    from .data import load_splits, make_dataset
    from .models import build

    name = f"{args.arch}_s{args.seed}"
    run_dir = args.out / name
    run_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(SEED)  # the split seed is fixed; only the member seed varies
    (x_tr, y_tr), (x_val, y_val) = splits["train"], splits["val"]
    if args.limit:
        x_tr, y_tr = x_tr[: args.limit], y_tr[: args.limit]

    train_ds = make_dataset(x_tr, y_tr, args.batch_size, training=True,
                            elastic_fraction=args.elastic, seed=args.seed)
    val_ds = make_dataset(x_val, y_val, 512)

    steps_per_epoch = len(x_tr) // args.batch_size
    schedule = WarmupCosine(args.lr, steps_per_epoch * args.epochs,
                             int(steps_per_epoch * args.warmup_epochs))
    model = build(args.arch, name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )

    class LogLR(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs["lr"] = float(schedule(self.model.optimizer.iterations))

    t0 = time.time()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=2,
        callbacks=[LogLR(), tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv"))],
    )
    elapsed = time.time() - t0

    val_probs = model.predict(x_val, batch_size=512, verbose=0)
    val_errors = int((val_probs.argmax(1) != y_val).sum())
    np.save(run_dir / "val_probs.npy", val_probs.astype(np.float32))
    model.save(run_dir / "model.keras")

    config = vars(args) | {"out": str(args.out), "name": name, "val_errors": val_errors,
                           "val_size": int(len(y_val)), "train_size": int(len(x_tr)),
                           "params": int(model.count_params()), "seconds": round(elapsed, 1),
                           "tensorflow": tf.__version__}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{name}: {val_errors}/{len(y_val)} validation errors, {elapsed / 60:.1f} min -> {run_dir}")


if __name__ == "__main__":
    main()
