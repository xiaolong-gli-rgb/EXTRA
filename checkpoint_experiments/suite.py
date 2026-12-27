"""Two quantitative analyses and one case study per frozen MOSI checkpoint."""

import argparse
import importlib.util
import platform
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from checkpoint_experiments.core import (
    CHANNELS,
    donor_indices,
    file_hash,
    metrics,
    paired_interval,
    polarity_group,
    representative_cases,
    write_csv,
    write_json,
)
from checkpoint_experiments.plots import curve, heatmap


def parser_for(model, project, root):
    parser = argparse.ArgumentParser(
        description=f"{model}: frozen-checkpoint MOSI supplementary experiments"
    )
    parser.add_argument(
        "--experiment",
        choices=("all", "sensitivity", "mechanism", "cases"),
        default="all",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=root / "checkpoint" / "mosi.pth"
    )
    suffix = "unaligned" if model == "EXTRA" else "aligned"
    parser.add_argument(
        "--data-path",
        type=Path,
        default=root / "datasets" / f"mosi_{suffix}_50_reason.pkl",
    )
    parser.add_argument(
        "--pretrained-model", type=Path, default=root / "pretrained_model"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project
        / "supplementary_experiments/outputs"
        / datetime.now(timezone.utc).strftime("checkpoint_mosi_%Y%m%dT%H%M%S%fZ"),
    )
    parser.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    parser.add_argument(
        "--seed",
        type=int,
        default=3333,
        help="Analysis/subset seed, not a new training seed",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0=full split; positive=random fixed subset for smoke tests",
    )
    parser.add_argument(
        "--sensitivity-split", choices=("valid", "test"), default="valid"
    )
    parser.add_argument(
        "--perturbation-seeds", type=int, nargs="+", default=[3333, 4444, 5555]
    )
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print protocol and paths without loading data/weights",
    )
    if model == "EXTRA":
        parser.add_argument(
            "--baseline-top-k",
            type=int,
            default=3,
            help="Must match checkpoint training; not stored in state_dict",
        )
        parser.add_argument(
            "--top-k-values", type=int, nargs="+", default=[1, 2, 3, 4, 5]
        )
    else:
        parser.add_argument(
            "--clue-lengths", type=int, nargs="+", default=[8, 16, 32, 50, 64, 96]
        )
    return parser


class Suite:
    def __init__(self, model_name, backend, args):
        self.name, self.backend, self.args = model_name, backend, args
        self.root = args.output_dir
        self.baseline_cache = {}
        self.indices = {}
        for split in ("valid", "test"):
            count = backend.size(split)
            if count == 0:
                raise ValueError(f"Empty {split} split")
            chosen = np.arange(count)
            if args.limit and args.limit < count:
                chosen = np.sort(
                    np.random.default_rng(args.seed).choice(
                        count, size=args.limit, replace=False
                    )
                )
            self.indices[split] = chosen.tolist()

    def predict(self, split, index, **kwargs):
        heads, stats, details = self.backend.predict(split, index, **kwargs)
        if (
            not heads
            or not np.isfinite(list(heads.values()) + list(stats.values())).all()
        ):
            raise ValueError(f"Nonfinite or empty model output at {split}/{index}")
        return heads, stats, details

    def baseline(self, split, trace=False):
        key = (split, trace)
        if key not in self.baseline_cache:
            rows = []
            for count, index in enumerate(self.indices[split], 1):
                heads, stats, _ = self.predict(split, index, trace=trace)
                rows.append(
                    {
                        "index": index,
                        **self.backend.record(split, index),
                        **heads,
                        **stats,
                    }
                )
                if count % 50 == 0:
                    print(
                        f"baseline/{split}: {count}/{len(self.indices[split])}",
                        flush=True,
                    )
            self.baseline_cache[key] = rows
        return self.baseline_cache[key]

    def verify_hooks(self):
        index = self.indices["valid"][0]
        plain, _, _ = self.predict("valid", index)
        hooked, _, _ = self.predict("valid", index, trace=True)
        maximum = max(abs(plain[key] - hooked[key]) for key in plain)
        if not np.allclose(
            list(plain.values()), list(hooked.values()), atol=1e-5, rtol=1e-5
        ):
            raise ValueError(f"Instrumentation changed prediction: {maximum}")
        return {
            "max_absolute_prediction_difference": maximum,
            "atol": 1e-5,
            "rtol": 1e-5,
        }

    def sensitivity(self):
        output = self.root / "sensitivity"
        output.mkdir()
        split = self.args.sensitivity_split
        values = (
            self.args.top_k_values if self.name == "EXTRA" else self.args.clue_lengths
        )
        baseline_value = self.args.baseline_top_k if self.name == "EXTRA" else 50
        values = sorted(set(values + [baseline_value]))
        if self.name == "EXTRA" and any(
            value < 1 or value > self.backend.experts for value in values
        ):
            raise ValueError(
                "top-k values must not exceed the inferred number of trained experts"
            )
        baseline = self.baseline(split)
        y = [row["truth"] for row in baseline]
        ids = [row["id"] for row in baseline]
        base_error = np.abs(np.array([row["M"] for row in baseline]) - y)
        summaries = []
        for value in values:
            records = []
            for position, index in enumerate(self.indices[split]):
                heads = (
                    self.predict(split, index, setting=value)[0]
                    if value != baseline_value
                    else {"M": baseline[position]["M"]}
                )
                records.append(
                    {
                        "id": ids[position],
                        "truth": y[position],
                        "setting": value,
                        **heads,
                    }
                )
            predicted = [row["M"] for row in records]
            delta = np.abs(np.array(predicted) - y) - base_error
            summary = {
                "split": split,
                "setting": value,
                "baseline_setting": baseline_value,
                **metrics(y, predicted),
                **paired_interval(
                    delta, ids, self.args.seed, self.args.bootstrap_repeats
                ),
            }
            summaries.append(summary)
            write_csv(output / f"predictions_{value}.csv", records)
            write_csv(output / "metrics.csv", summaries)
            print(f"sensitivity {value}: MAE={summary['MAE']:.6f}", flush=True)
        curve(
            output / "mae.svg",
            values,
            [row["MAE"] for row in summaries],
            f"{self.name}: frozen checkpoint ({split})",
            "Top-k" if self.name == "EXTRA" else "Explanation token length",
            "MAE",
        )
        curve(
            output / "acc2.svg",
            values,
            [row["Has0_acc_2"] for row in summaries],
            f"{self.name}: frozen checkpoint ({split})",
            "Top-k" if self.name == "EXTRA" else "Explanation token length",
            "Acc-2",
        )

    def mechanism(self):
        output = self.root / "mechanism"
        output.mkdir()
        rows = self.baseline("test", trace=True)
        write_csv(output / "samples.csv", rows)
        groups = {
            "all": rows,
            "negative": [r for r in rows if r["truth"] < 0],
            "neutral": [r for r in rows if r["truth"] == 0],
            "positive": [r for r in rows if r["truth"] > 0],
        }
        numeric = [
            key
            for key in rows[0]
            if key.startswith(("router_", "selected_", "gate_")) or "_attention_" in key
        ]
        aggregates = [
            {
                "group": group,
                "N": len(members),
                **{key: float(np.mean([r[key] for r in members])) for key in numeric},
            }
            for group, members in groups.items()
            if members
        ]
        write_csv(output / "group_means.csv", aggregates)
        write_json(
            output / "metrics.json",
            metrics([r["truth"] for r in rows], [r["M"] for r in rows]),
        )
        if self.name == "EXTRA":
            for prefix, filename in (
                ("gate_", "modality_gates"),
                ("router_", "expert_weights"),
                ("selected_", "expert_selection"),
            ):
                keys = [
                    key
                    for key in numeric
                    if key.startswith(prefix) and not key.endswith("entropy")
                ]
                heatmap(
                    output / f"{filename}.svg",
                    [[row[key] for key in keys] for row in aggregates],
                    [row["group"] for row in aggregates],
                    keys,
                    f"EXTRA {filename} (test)",
                )
        else:
            keys = [key for key in numeric if key.endswith("entropy")]
            heatmap(
                output / "attention_entropy.svg",
                [[row[key] for key in keys] for row in aggregates],
                [row["group"] for row in aggregates],
                keys,
                "EASE normalized attention entropy",
            )
            branch_rows, group_rows = [], []
            for row in rows:
                conflict = len({row[head] > 0 for head in "TAV"}) > 1
                group_rows.append(
                    {
                        "id": row["id"],
                        "truth": row["truth"],
                        "conflict": conflict,
                        **{head: row[head] for head in "MTAV"},
                    }
                )
            for group in ("all", "conflict", "consensus"):
                members = [
                    r
                    for r in group_rows
                    if group == "all" or r["conflict"] == (group == "conflict")
                ]
                if members:
                    for head in "MTAV":
                        branch_rows.append(
                            {
                                "group": group,
                                "head": head,
                                **metrics(
                                    [r["truth"] for r in members],
                                    [r[head] for r in members],
                                ),
                            }
                        )
            write_csv(output / "branch_predictions.csv", group_rows)
            write_csv(output / "branch_metrics.csv", branch_rows)
            heatmap(
                output / "branch_mae.svg",
                [
                    [
                        next(
                            r["MAE"]
                            for r in branch_rows
                            if r["group"] == group and r["head"] == head
                        )
                        for head in "MTAV"
                    ]
                    for group in dict.fromkeys(r["group"] for r in branch_rows)
                ],
                list(dict.fromkeys(r["group"] for r in branch_rows)),
                list("MTAV"),
                "EASE head MAE (same full model)",
            )

    def cases(self):
        output = self.root / "cases"
        output.mkdir()
        rows = self.baseline("test", trace=True)
        ids, y = [r["id"] for r in rows], np.array([r["truth"] for r in rows])
        full = np.array([r["M"] for r in rows])
        conditions = [
            ("empty_" + channel, {channel: None}, None) for channel in CHANNELS
        ]
        conditions.append(("empty_all", {channel: None for channel in CHANNELS}, None))
        for seed in self.args.perturbation_seeds:
            conditions.append(
                (f"shuffle_all_{seed}", None, donor_indices(len(rows), seed))
            )
        summaries, predictions = [], {}
        for name, overrides, donors in conditions:
            records, values = [], []
            for position, row in enumerate(rows):
                donor = rows[donors[position]]["index"] if donors is not None else None
                changed = (
                    overrides
                    if donors is None
                    else {channel: donor for channel in CHANNELS}
                )
                heads, _, _ = self.predict("test", row["index"], overrides=changed)
                values.append(heads["M"])
                records.append(
                    {
                        "id": row["id"],
                        "truth": row["truth"],
                        "condition": name,
                        "donor_id": ids[donors[position]] if donors is not None else "",
                        "original_M": row["M"],
                        **heads,
                    }
                )
            predictions[name] = values
            delta = np.abs(np.array(values) - y) - np.abs(full - y)
            summaries.append(
                {
                    "condition": name,
                    **metrics(y, values),
                    **paired_interval(
                        delta, ids, self.args.seed, self.args.bootstrap_repeats
                    ),
                }
            )
            write_csv(output / f"predictions_{name}.csv", records)
            write_csv(output / "condition_metrics.csv", summaries)
            print(f"cases/{name}: delta_MAE={delta.mean():.6f}", flush=True)
        primary_name = f"shuffle_all_{self.args.perturbation_seeds[0]}"
        primary = predictions[primary_name]
        candidates = []
        primary_donors = donor_indices(len(rows), self.args.perturbation_seeds[0])
        for i, row in enumerate(rows):
            control = primary[i] if self.name == "EXTRA" else row["T"]
            group = polarity_group(row["truth"], row["M"], control)
            if self.name == "EASE" and row["truth"] != 0:
                group = group.replace("by_original", "by_fusion")
                conflict = len({row[head] > 0 for head in "TAV"}) > 1
                group = ("conflict/" if conflict else "consensus/") + group
            candidates.append(
                {
                    **row,
                    "group": group,
                    "control_M_or_T": control,
                    "control_definition": primary_name
                    if self.name == "EXTRA"
                    else "T_head_of_full_model",
                    "delta_abs_error": abs(control - row["truth"])
                    - abs(row["M"] - row["truth"]),
                    "shuffled_M": primary[i],
                    "empty_all_M": predictions["empty_all"][i],
                    "donor_id": rows[primary_donors[i]]["id"],
                }
            )
        selected = representative_cases(candidates)
        for row in selected:
            donor = primary_donors[
                next(
                    i
                    for i, candidate in enumerate(rows)
                    if candidate["id"] == row["id"]
                )
            ]
            row["donor_explanations"] = {
                channel: rows[donor][channel + "_clue"] for channel in CHANNELS
            }
        write_csv(output / "all_cases.csv", candidates)
        write_json(output / "representative_cases.json", selected)
        write_csv(
            output / "group_counts.csv",
            [
                {"group": group, "N": sum(r["group"] == group for r in candidates)}
                for group in sorted({r["group"] for r in candidates})
            ],
        )
        for position, row in enumerate(selected):
            _, stats, details = self.predict(
                "test", row["index"], trace=True, detail=True
            )
            prefix = f"case_{position:02d}"
            if self.name == "EXTRA":
                keys = [key for key in stats if key.startswith("gate_")]
                heatmap(
                    output / f"{prefix}_gates.svg",
                    [[stats[key] for key in keys]],
                    [row["id"]],
                    keys,
                    row["group"],
                )
            for channel, detail in details.items():
                np.savez_compressed(
                    output / f"{prefix}_{channel}.npz", attention=detail["matrix"]
                )
                write_json(
                    output / f"{prefix}_{channel}_labels.json",
                    {
                        "id": row["id"],
                        "rows": detail["rows"],
                        "columns": detail["columns"],
                    },
                )
                heatmap(
                    output / f"{prefix}_{channel}.svg",
                    detail["matrix"],
                    detail["rows"],
                    detail["columns"],
                    f"{row['id']}: explanation -> {channel}",
                )
        write_json(output / "baseline_metrics.json", metrics(y, full))
        shuffled = [
            row for row in summaries if row["condition"].startswith("shuffle_all_")
        ]
        write_json(
            output / "shuffle_summary.json",
            {
                "repeats": len(shuffled),
                "mean_delta_MAE": float(
                    np.mean([row["delta_MAE"] for row in shuffled])
                ),
                "std_delta_MAE": float(
                    np.std([row["delta_MAE"] for row in shuffled], ddof=1)
                )
                if len(shuffled) > 1
                else None,
                "note": "Variation across explanation-replacement permutations, not training-seed uncertainty.",
            },
        )


def validate_raw(backend):
    for split in ("valid", "test"):
        data = backend.raw[split]
        needed = ("id", "raw_text", "audio", "vision", "regression_labels")
        for key in needed:
            if key not in data or len(data[key]) != backend.size(split):
                raise ValueError(f"Missing or mismatched {split}/{key}")
        ids = [backend.record(split, i)["id"] for i in range(backend.size(split))]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate sample IDs in {split}")
        for key, width in (("audio", 5), ("vision", 20)):
            if (
                np.asarray(data[key]).ndim != 3
                or np.asarray(data[key]).shape[-1] != width
            ):
                raise ValueError(f"Expected MOSI {key} feature dimension {width}")
        for channel in CHANNELS:
            key = channel + "_clue"
            if backend.metadata["model"] == "EASE" and (
                key not in data
                or len(data[key]) != len(ids)
                or any(not str(value).strip() for value in data[key])
            ):
                raise ValueError(
                    f"Missing/empty {split}/{key}; full EASE requires real explanations"
                )


def main(model_name, project, root, argv=None):
    parser = parser_for(model_name, project, root)
    args = parser.parse_args(argv)
    if args.limit < 0 or args.bootstrap_repeats < 1:
        parser.error("limit must be nonnegative and bootstrap-repeats positive")
    if model_name == "EASE" and any(
        length < 2 or length > 510 for length in args.clue_lengths
    ):
        parser.error("clue-lengths must lie between 2 and 510")
    args.perturbation_seeds = list(dict.fromkeys(args.perturbation_seeds))
    plan = {
        "model": model_name,
        "dataset": "MOSI",
        "frozen_weights": True,
        "experiments": ["sensitivity", "mechanism", "cases"]
        if args.experiment == "all"
        else [args.experiment],
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "sensitivity_protocol": "one factor at a time at inference; no retraining; default validation split; no test-based model selection",
        "uncertainty": "paired video-cluster/sample bootstrap conditional on one trained checkpoint; replacement seeds are not training seeds",
        "smoke_subset": bool(args.limit),
    }
    if args.dry_run:
        import json

        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return
    for path in (args.checkpoint, args.data_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (args.pretrained_model / "config.json").is_file():
        raise FileNotFoundError(
            f"Incomplete local pretrained model: {args.pretrained_model}"
        )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            "Choose a new output directory; existing experiments are preserved"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan.update(
        checkpoint_sha256=file_hash(args.checkpoint),
        data_sha256=file_hash(args.data_path),
        python=platform.python_version(),
        status="running",
    )
    write_json(args.output_dir / "manifest.json", plan)
    try:
        spec = importlib.util.spec_from_file_location(
            f"{model_name.lower()}_checkpoint_backend",
            project / "supplementary_experiments/checkpoint_backend.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        backend = module.Backend(args)
        validate_raw(backend)
        suite = Suite(model_name, backend, args)
        plan.update(
            backend=backend.metadata,
            hook_check=suite.verify_hooks(),
            selected_indices=suite.indices,
        )
        write_json(args.output_dir / "manifest.json", plan)
        for experiment in plan["experiments"]:
            getattr(suite, experiment)()
        plan["status"] = "complete"
        write_json(args.output_dir / "manifest.json", plan)
        print(f"Completed: {args.output_dir}")
    except Exception:
        plan.update(status="failed", traceback=traceback.format_exc())
        write_json(args.output_dir / "manifest.json", plan)
        raise
