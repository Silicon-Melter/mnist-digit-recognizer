"""Evaluate a saved model on one split: accuracy, calibration and what it gets wrong.

    python -m mnist_digit.evaluate mnist_ensemble.keras --split val
    python -m mnist_digit.evaluate mnist_ensemble.keras --split test --confirm-test-read

Writes to ``reports/<split>/``:
    metrics.json        accuracy, errors, NLL, Brier, ECE, Wilson 95% interval,
                        per-member errors and ensemble gain
    confusion.png       10x10 confusion matrix (diagonal hidden so errors stand out)
    reliability.png     confidence vs accuracy (15 equal-width bins)
    errors.png          every misclassified image: true -> predicted (confidence)

Reading the test set is guarded by a flag and appended to reports/test_reads.log, so
the number of times it was looked at is on record.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

EPS = 1e-12


# ----------------------------------------------------------------------------- metrics


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15):
    """ECE (Guo et al., 2017): bin by confidence; weighted mean |accuracy - confidence|.

    Returns (ece, per-bin table) where each row is (lo, hi, count, accuracy, confidence).
    """
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = correct[m].mean(), conf[m].mean()
            ece += m.mean() * abs(acc - c)
            table.append((float(lo), float(hi), int(m.sum()), float(acc), float(c)))
    return float(ece), table


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for an error rate k/n: honest error bars at tiny k."""
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    k, n = int((pred != y).sum()), len(y)
    onehot = np.eye(probs.shape[1])[y]
    ece, _ = expected_calibration_error(probs, y)
    lo, hi = wilson_interval(k, n)
    return {
        "n": n,
        "errors": k,
        "accuracy": 1 - k / n,
        "error_rate_95ci": [lo, hi],
        "nll": float(-np.mean(np.log(probs[np.arange(n), y] + EPS))),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, 1))),
        "ece": ece,
        "mean_confidence": float(probs.max(1).mean()),
        "mean_confidence_on_errors": float(probs.max(1)[pred != y].mean()) if k else None,
    }


def confusion(y: np.ndarray, pred: np.ndarray, k: int = 10) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


# ----------------------------------------------------------------------------- plots


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    import matplotlib.pyplot as plt

    off = cm.astype(float).copy()
    np.fill_diagonal(off, np.nan)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(off, cmap="Purples")
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j]:
                dark = cm[i, j] > np.nanmax(off) / 2
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if dark else "black")
            elif i == j:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="#94a3b8")
    ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true",
           title=f"Confusion matrix ({int(cm.sum() - np.trace(cm))} errors)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(table, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5.6))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1, label="perfect calibration")
    if table:
        lo, hi, cnt, acc, conf = map(np.array, zip(*table))
        ax.bar((lo + hi) / 2, acc, width=hi - lo, color="#8b5cf6", alpha=0.75, edgecolor="white",
               label="accuracy per confidence bin")
        ax.plot(conf, acc, "o", color="#31204f", ms=3, label="(mean confidence, accuracy)")
        for x, n in zip((lo + hi) / 2, cnt):  # sample count at the foot of each bar
            ax.text(x, 0.02, f"n={n}", ha="center", va="bottom", fontsize=6, rotation=90, color="#31204f")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="confidence", ylabel="accuracy", title="Reliability diagram")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(x_raw: np.ndarray, y: np.ndarray, probs: np.ndarray, path: Path, cols: int = 8) -> None:
    import matplotlib.pyplot as plt

    idx = np.where(probs.argmax(1) != y)[0]
    if len(idx) == 0:
        return
    idx = idx[np.argsort(-probs[idx].max(1))]  # most confident mistakes first
    rows = math.ceil(len(idx) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, idx):
        ax.imshow(x_raw[i].squeeze(), cmap="gray_r")
        p = probs[i]
        ax.set_title(f"{y[i]}→{p.argmax()} ({p.max():.0%})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main


def member_breakdown(model, x: np.ndarray, y: np.ndarray, ensemble_errors: int) -> dict:
    import tensorflow as tf

    members = [l for l in model.layers if isinstance(l, tf.keras.Model)]
    if len(members) < 2:
        return {}
    per = {m.name: int((m.predict(x, batch_size=512, verbose=0).argmax(1) != y).sum()) for m in members}
    return {"per_member_errors": per,
            "best_member_errors": min(per.values()),
            "mean_member_errors": float(np.mean(list(per.values()))),
            "ensemble_errors": ensemble_errors}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--confirm-test-read", action="store_true")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--no-members", action="store_true", help="skip the per-member pass")
    args = p.parse_args(argv)

    if args.split == "test" and not args.confirm_test_read:
        raise SystemExit("Refusing to read the test set without --confirm-test-read. "
                         "Choose the model on validation first.")

    import tensorflow as tf

    from .data import load_pooled, make_split, standardize

    x_raw, y_all = load_pooled()
    params = json.loads(args.model.with_name("preprocess.json").read_text())
    idx = getattr(make_split(len(x_raw)), args.split)
    x_raw, y = x_raw[idx], y_all[idx]
    x = standardize(x_raw, params["mean"], params["std"])

    model = tf.keras.models.load_model(args.model, compile=False)
    probs = model.predict(x, batch_size=512, verbose=0).astype(np.float64)

    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    metrics = summarize(probs, y)
    cm = confusion(y, probs.argmax(1))
    _, table = expected_calibration_error(probs, y)
    metrics["reliability_bins"] = [dict(zip(("lo", "hi", "n", "accuracy", "confidence"), row)) for row in table]
    metrics["most_confused_pairs"] = sorted(
        ([int(i), int(j), int(cm[i, j])] for i in range(10) for j in range(10) if i != j and cm[i, j]),
        key=lambda t: -t[2])[:5]
    metrics["misclassified_pooled_indices"] = [int(i) for i in idx[probs.argmax(1) != y]]
    if not args.no_members:
        metrics |= member_breakdown(model, x, y, metrics["errors"])

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.save(out / "confusion.npy", cm)
    plot_confusion(cm, out / "confusion.png")
    plot_reliability(table, out / "reliability.png")
    plot_errors(x_raw, y, probs, out / "errors.png")

    if args.split == "test":
        with open(args.out / "test_reads.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{args.model}\t"
                    f"{metrics['errors']} errors\n")

    lo, hi = metrics["error_rate_95ci"]
    print(f"{args.split}: {metrics['errors']}/{metrics['n']} errors, accuracy {metrics['accuracy']:.4%} "
          f"(error 95% CI {lo:.3%}-{hi:.3%}), NLL {metrics['nll']:.4f}, ECE {metrics['ece']:.4f} -> {out}")


if __name__ == "__main__":
    main()
