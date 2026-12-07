"""Fit and compare task-only, original-REVE and adapted-REVE ridge on frozen features."""
import argparse
import json
from pathlib import Path

import numpy as np

from sajen.readout import JointRidge, probabilities


ARMS = {"task_ridge": ("task",), "joint_original": ("task", "original"),
        "joint_adapted": ("task", "adapted")}


def synthetic():
    """A generated two-session example. Its scores are not experimental evidence."""
    rng = np.random.default_rng(42)
    labels = np.tile(np.arange(4), 16)
    centers = np.eye(4)[labels]
    data = {"fit_y": labels[:48], "query_y": labels[48:]}
    for name, size, strength in (("task", 8, 0.7), ("original", 18, 0.5), ("adapted", 18, 1.0)):
        x = strength * (centers @ rng.normal(size=(4, size))) + rng.normal(size=(64, size))
        if name != "task":
            x = x.reshape(64, 3, 6)
        data[f"fit_{name}"], data[f"query_{name}"] = x[:48], x[48:]
    return data


def evaluate(folds, reve_weight):
    if not folds or not 0 < reve_weight < 1:
        raise ValueError("Supply at least one fold and a REVE weight strictly between 0 and 1")
    totals = {arm: [] for arm in ARMS}
    query_ids = folds[0].get("query_id")
    y = folds[0].get("query_y")
    for fold in folds:
        if len(folds) > 1 and (query_ids is None or not np.array_equal(query_ids, fold.get("query_id"))):
            raise ValueError("For fold ensembles provide matching query_id vectors")
        if (y is not None or fold.get("query_y") is not None) and not np.array_equal(y, fold.get("query_y")):
            raise ValueError("Query labels differ across folds")
        for name, sources in ARMS.items():
            weights = (1.0,) if len(sources) == 1 else (1 - reve_weight, reve_weight)
            model = JointRidge.fit([fold[f"fit_{k}"] for k in sources], fold["fit_y"], weights)
            logits = model.scores([fold[f"query_{k}"] for k in sources])
            totals[name].append(probabilities(logits))
    means = {arm: np.mean(values, axis=0) for arm, values in totals.items()}
    if query_ids is not None and (query_ids.ndim != 1 or len(query_ids) != len(means["task_ridge"])
                                  or len(np.unique(query_ids)) != len(query_ids)):
        raise ValueError("query_id must identify each query row uniquely")
    if y is not None and (y.shape != (len(means["task_ridge"]),) or y.dtype.kind not in "iu"
                          or np.any(y < 0) or np.any(y >= means["task_ridge"].shape[1])):
        raise ValueError("Invalid held-out query labels")
    return means, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, nargs="+", help="One or more aligned, numeric feature NPZ files")
    parser.add_argument("--demo", action="store_true", help="Use synthetic features, not paper data")
    parser.add_argument("--reve-weight", type=float, default=0.75)
    parser.add_argument("--output", type=Path, help="Optional NPZ file with class probabilities")
    args = parser.parse_args()
    if args.demo == bool(args.features):
        parser.error("Choose either --demo or --features")
    if args.demo:
        folds = [synthetic()]
    else:
        folds = []
        for path in args.features:
            with np.load(path, allow_pickle=False) as data:
                folds.append(dict(data))
    means, labels = evaluate(folds, args.reve_weight)
    report = {"synthetic": args.demo, "folds": len(folds), "reve_weight": args.reve_weight,
              "query_trials": len(means["task_ridge"])}
    if labels is not None:
        report["accuracy"] = {name: float(np.mean(p.argmax(axis=1) == labels)) for name, p in means.items()}
    if args.output:
        np.savez_compressed(args.output, **means)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
