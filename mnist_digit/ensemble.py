"""Pick ensemble members on validation and export the app's model file.

    python -m mnist_digit.ensemble runs/ --rule all
    python -m mnist_digit.ensemble runs/ --rule greedy --out mnist_ensemble.keras
    python -m mnist_digit.ensemble runs/ --rule top-k --k 10

Selection reads only ``runs/*/val_probs.npy`` (validation). Fix the rule before
looking at results, then read the test set once with evaluate.py.

Rules
    all     every member found
    top-k   the k members with the fewest validation errors (ties: lower val NLL)
    greedy  Caruana et al. (2004) forward selection without replacement: start from the
            best member, keep adding the one that most lowers the ensemble's
            validation NLL, stop when nothing improves it. NLL rather than error
            count, because 13 vs 14 errors out of 6,300 is mostly noise but NLL is
            smooth.

Export writes the weights as float16 (half the size, so it fits GitHub's 100 MB
limit) and checks that the predicted digit is unchanged on all validation images.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

EPS = 1e-12


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + EPS)))


def errors(probs: np.ndarray, y: np.ndarray) -> int:
    return int((probs.argmax(1) != y).sum())


def load_runs(runs_dir: Path) -> dict[str, np.ndarray]:
    runs = {p.parent.name: np.load(p) for p in sorted(runs_dir.glob("*/val_probs.npy"))}
    if not runs:
        raise SystemExit(f"no */val_probs.npy under {runs_dir}; train members first")
    return runs


def select(runs: dict[str, np.ndarray], y: np.ndarray, rule: str, k: int = 10) -> list[str]:
    names = list(runs)
    if rule == "all":
        return names
    ranked = sorted(names, key=lambda n: (errors(runs[n], y), nll(runs[n], y)))
    if rule == "top-k":
        return ranked[:k]
    if rule == "greedy":
        chosen = [ranked[0]]
        total = runs[ranked[0]].astype(np.float64)
        best = nll(total, y)
        while True:
            candidates = [n for n in names if n not in chosen]
            if not candidates:
                break
            scores = {n: nll((total + runs[n]) / (len(chosen) + 1), y) for n in candidates}
            n_best = min(scores, key=scores.get)
            if scores[n_best] >= best:
                break
            chosen.append(n_best)
            total = total + runs[n_best]
            best = scores[n_best]
        return chosen
    raise ValueError(rule)


def diversity(runs: dict[str, np.ndarray], names: list[str], y: np.ndarray) -> dict:
    """How differently the members fail: the reason averaging helps at all."""
    wrong = np.stack([runs[n].argmax(1) != y for n in names])
    n_wrong = wrong.sum(0)
    ens = np.mean([runs[n] for n in names], 0)
    return {
        "mean_member_errors": float(wrong.sum(1).mean()),
        "ensemble_errors": errors(ens, y),
        "oracle_errors": int((n_wrong == len(names)).sum()),  # every member wrong
        "any_member_wrong": int((n_wrong > 0).sum()),
        "mean_pairwise_error_overlap": _jaccard(wrong),
    }


def _jaccard(wrong: np.ndarray) -> float | None:
    m = len(wrong)
    if m < 2:
        return None  # undefined for one member (and NaN is not valid JSON)
    vals = []
    for i in range(m):
        for j in range(i + 1, m):
            union = (wrong[i] | wrong[j]).sum()
            vals.append((wrong[i] & wrong[j]).sum() / union if union else 1.0)
    return float(np.mean(vals))


def to_float16(src: Path, dst: Path) -> None:
    """Re-write every float32 array in a .keras archive as float16.

    Keras casts back to the variable dtype (float32) when loading, so inference code
    is unchanged; only the file shrinks.
    """
    import h5py

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        with h5py.File(tmp / "model.weights.h5", "r+") as h5:
            datasets = []
            h5.visititems(lambda name, obj: datasets.append(name)
                          if isinstance(obj, h5py.Dataset) and obj.dtype == np.float32 else None)
            for name in datasets:
                data = h5[name][()].astype(np.float16)
                del h5[name]
                h5.create_dataset(name, data=data)
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(tmp.iterdir()):
                z.write(f, f.name)


def export(runs_dir: Path, names: list[str], out: Path, x_val, y_val) -> dict:
    import tensorflow as tf

    from .models import arch_of, build, build_ensemble

    members = []
    for n in names:
        trained = tf.keras.models.load_model(runs_dir / n / "model.keras", compile=False)
        m = build(arch_of(n), n)  # fresh float32 graph with the canonical layer names
        m.set_weights(trained.get_weights())
        members.append(m)
    model = build_ensemble(members)

    p32 = model.predict(x_val, batch_size=512, verbose=0)
    with tempfile.TemporaryDirectory() as tmp:
        f32 = Path(tmp) / "f32.keras"
        model.save(f32)
        to_float16(f32, out)
    p16 = tf.keras.models.load_model(out, compile=False).predict(x_val, batch_size=512, verbose=0)

    check = {"argmax_changed": int((p32.argmax(1) != p16.argmax(1)).sum()),
             "max_abs_prob_diff": float(np.abs(p32 - p16).max()),
             "val_errors_float32": errors(p32, y_val), "val_errors_float16": errors(p16, y_val),
             "size_mb": round(out.stat().st_size / 2**20, 1)}
    if check["argmax_changed"]:
        print("WARNING: float16 export changes", check["argmax_changed"], "validation predictions")
    return check


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path)
    p.add_argument("--rule", choices=["all", "top-k", "greedy"], default="all")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("mnist_ensemble.keras"))
    p.add_argument("--dry-run", action="store_true", help="select and report, do not export")
    args = p.parse_args(argv)

    from .data import load_splits

    splits = load_splits()
    x_val, y_val = splits["val"]
    runs = load_runs(args.runs)
    for n, pr in runs.items():
        if len(pr) != len(y_val):
            raise SystemExit(f"{n}: {len(pr)} val predictions, expected {len(y_val)}")

    names = select(runs, y_val, args.rule, args.k)
    report = {"rule": args.rule, "members": names, "candidates": len(runs),
              "val_nll": nll(np.mean([runs[n] for n in names], 0), y_val),
              **diversity(runs, names, y_val)}
    print(json.dumps(report, indent=2))

    if not args.dry_run:
        report["export"] = export(args.runs, names, args.out, x_val, y_val)
        mean, std = splits["stats"]
        args.out.with_name("preprocess.json").write_text(json.dumps({"mean": mean, "std": std}))
        print(json.dumps(report["export"], indent=2))
    (args.runs / f"ensemble_{args.rule}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
