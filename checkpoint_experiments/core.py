import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CHANNELS = ("audio", "visual", "text")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def weighted_f1(truth, predicted):
    result = 0.0
    for label in (False, True):
        tp = np.sum((truth == label) & (predicted == label))
        denominator = np.sum(truth == label) + np.sum(predicted == label)
        if denominator:
            result += np.sum(truth == label) / len(truth) * 2 * tp / denominator
    return float(result)


def metrics(truth, predicted):
    y, p = np.asarray(truth, dtype=float), np.asarray(predicted, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("Predictions and labels must be nonempty matching vectors")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction or label")
    nz = y != 0
    return {
        "N": len(y),
        "MAE": float(np.abs(p - y).mean()),
        "Corr": float(np.corrcoef(y, p)[0, 1])
        if np.std(y) > 0 and np.std(p) > 0
        else None,
        "Has0_acc_2": float(np.mean((y >= 0) == (p >= 0))),
        "Has0_F1": weighted_f1(y >= 0, p >= 0),
        "Non0_acc_2": float(np.mean((y[nz] > 0) == (p[nz] > 0))) if nz.any() else None,
        "Non0_F1": weighted_f1(y[nz] > 0, p[nz] > 0) if nz.any() else None,
        "Acc7": float(
            np.mean(np.rint(np.clip(y, -3, 3)) == np.rint(np.clip(p, -3, 3)))
        ),
    }


def entropy(weights):
    values = np.asarray(weights, dtype=float)
    if values.size <= 1:
        return 0.0
    values = values / max(values.sum(), 1e-12)
    positive = values[values > 0]
    return float(-(positive * np.log(positive)).sum() / np.log(values.size))


def donor_indices(size, seed):
    if size < 2:
        raise ValueError("Explanation replacement requires at least two samples")
    order = np.random.default_rng(seed).permutation(size)
    donors = np.empty(size, dtype=int)
    donors[order] = np.roll(order, 1)
    return donors.tolist()


def paired_interval(delta, ids, seed=3333, repeats=1000):
    """Video-cluster bootstrap when all IDs use video$_$segment; otherwise sample bootstrap."""
    delta = np.asarray(delta, dtype=float)
    clustered = all("$_$" in sid for sid in ids)
    groups = (
        [sid.split("$_$")[0] for sid in ids] if clustered else list(range(len(ids)))
    )
    names = list(dict.fromkeys(groups))
    locations = [
        [i for i, group in enumerate(groups) if group == name] for name in names
    ]
    sums = np.array([delta[loc].sum() for loc in locations])
    counts = np.array([len(loc) for loc in locations])
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(repeats):
        selected = rng.integers(0, len(names), size=len(names))
        means.append(float(sums[selected].sum() / counts[selected].sum()))
    return {
        "delta_MAE": float(delta.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "bootstrap_unit": "video" if clustered else "sample",
        "units": len(names),
    }


def representative_cases(rows):
    """Median-effect case in every predefined group; keep failures and counts."""
    selected = []
    for group in sorted({row["group"] for row in rows}):
        members = [row for row in rows if row["group"] == group]
        median = np.median([row["delta_abs_error"] for row in members])
        representative = min(
            members, key=lambda row: (abs(row["delta_abs_error"] - median), row["id"])
        )
        selected.append(
            {
                **representative,
                "group_size": len(members),
                "selection": "median_delta_abs_error",
            }
        )
    return selected


def polarity_group(y, full, control):
    if y == 0:
        return "neutral_truth"
    full_ok, control_ok = (full > 0) == (y > 0), (control > 0) == (y > 0)
    if full_ok and not control_ok:
        return "rescued_by_original"
    if not full_ok and control_ok:
        return "harmed_by_original"
    return "both_correct" if full_ok else "both_wrong"


def load_state(torch, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected state_dict or checkpoint containing state_dict")
    state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    return {key.removeprefix("module."): value for key, value in state.items()}


def depth_from_keys(state, prefix):
    layers = {
        int(key[len(prefix) :].split(".")[0]) for key in state if key.startswith(prefix)
    }
    if not layers or layers != set(range(max(layers) + 1)):
        raise ValueError(f"Cannot infer contiguous model layers from {prefix}")
    return len(layers)
