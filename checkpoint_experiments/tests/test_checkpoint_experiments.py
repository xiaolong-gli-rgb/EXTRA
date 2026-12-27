import argparse
import importlib.util
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from checkpoint_experiments.core import (
    depth_from_keys,
    donor_indices,
    entropy,
    load_state,
    metrics,
    paired_interval,
    polarity_group,
    representative_cases,
)
from checkpoint_experiments.suite import Suite, parser_for


class SyntheticBackend:
    """Known predictions and traces exercise export/protocol without model packages."""

    experts = 5

    def __init__(self, name):
        self.name = name
        self.calls = []

    def size(self, split):
        return 4

    def record(self, split, index):
        return {
            "id": f"video{index // 2}$_${index}",
            "truth": [-1.0, 1.0, 0.0, 2.0][index],
            "text": f"sample {index}",
            **{
                c + "_clue": f"{c} description {index}"
                for c in ("audio", "visual", "text")
            },
        }

    def predict(
        self, split, index, setting=None, overrides=None, trace=False, detail=False
    ):
        self.calls.append((split, index, setting, overrides))
        score = [-0.8, 0.6, 0.1, -0.5][index]
        if setting is not None:
            score += 0.01 * setting
        if overrides:
            for donor in overrides.values():
                if donor is not None:
                    assert donor != index
            score += 0.3 if list(overrides.values())[0] is None else -0.4
        stats, details = {}, {}
        heads = {"M": score}
        if self.name == "EASE":
            heads.update(T=[0.4, -0.4, 0.2, -0.6][index], A=-0.2, V=0.3)
        if trace:
            if self.name == "EXTRA":
                stats = {
                    "gate_T": 0.5,
                    "gate_A": 0.3,
                    "gate_V": 0.2,
                    "router_L0_entropy": 0.6,
                    **{f"router_L0_E{i}": 0.2 for i in range(5)},
                    **{f"selected_L0_E{i}": float(i < 3) for i in range(5)},
                }
            else:
                stats = {
                    f"{c}_attention_entropy": 0.8 for c in ("audio", "visual", "text")
                }
                if detail:
                    details = {
                        "text": {
                            "matrix": np.array([[0.2, 0.8], [0.5, 0.5]]),
                            "rows": ["<s>", "good"],
                            "columns": ["<s>", "movie"],
                        }
                    }
        return heads, stats, details


class ProtocolTests(unittest.TestCase):
    def test_standard_metrics_and_empty_nonzero_subset(self):
        result = metrics([1, 1, 1, -1], [1, 1, -1, -1])
        self.assertAlmostEqual(result["Has0_F1"], 0.75 * 0.8 + 0.25 * (2 / 3))
        self.assertEqual(result["MAE"], 0.5)
        self.assertEqual(metrics([0, 0], [0, 1])["Non0_acc_2"], None)
        self.assertEqual(metrics([0, 0], [0, 1])["Corr"], None)
        with self.assertRaises(ValueError):
            metrics([1], [float("nan")])

    def test_no_self_donors_and_reproducibility(self):
        for count in (2, 3, 100):
            donors = donor_indices(count, 3333)
            self.assertEqual(donors, donor_indices(count, 3333))
            self.assertEqual(sorted(donors), list(range(count)))
            self.assertTrue(all(i != donor for i, donor in enumerate(donors)))

    def test_bootstrap_uses_video_units_and_paired_sign(self):
        result = paired_interval(
            [1.0, 1.0, 1.0], ["v$_$1", "v$_$2", "b$_$1"], repeats=20
        )
        self.assertEqual(result["bootstrap_unit"], "video")
        self.assertEqual(result["units"], 2)
        self.assertEqual(result["delta_MAE"], 1)
        self.assertEqual(result["ci95_low"], 1)
        self.assertEqual(result["ci95_high"], 1)
        result = paired_interval([1.0, 2.0], ["one", "two"], repeats=20)
        self.assertEqual(result["bootstrap_unit"], "sample")

    def test_cases_select_median_and_keep_failure_groups(self):
        rows = [
            {"id": str(i), "group": group, "delta_abs_error": float(i)}
            for group in ("both_correct", "both_wrong")
            for i in range(5)
        ]
        selected = representative_cases(rows)
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(row["id"] == "2" for row in selected))
        self.assertEqual(polarity_group(0, -1, 1), "neutral_truth")
        self.assertEqual(polarity_group(1, 0.1, -0.1), "rescued_by_original")
        self.assertEqual(polarity_group(-1, 0.1, -0.1), "harmed_by_original")

    def test_entropy_and_checkpoint_depth(self):
        self.assertAlmostEqual(entropy([0.5, 0.5]), 1)
        self.assertAlmostEqual(entropy([0, 1]), 0)
        self.assertEqual(
            depth_from_keys({"att_layers.0.x": 1, "att_layers.1.x": 2}, "att_layers."),
            2,
        )
        with self.assertRaises(ValueError):
            depth_from_keys({"att_layers.1.x": 1}, "att_layers.")

    def test_platform_checkpoint_formats_and_module_prefix(self):
        for payload in (
            {"state_dict": {"module.layer.weight": 1}, "epoch": 12},
            {"layer.weight": 1},
        ):

            class Loader:
                @staticmethod
                def load(path, map_location, weights_only):
                    self.assertEqual(map_location, "cpu")
                    self.assertTrue(weights_only)
                    return payload

            self.assertEqual(load_state(Loader, "model.pth"), {"layer.weight": 1})

    def test_all_six_experiments_export_valid_artifacts(self):
        for name in ("EXTRA", "EASE"):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                args = argparse.Namespace(
                    output_dir=output,
                    limit=0,
                    seed=3333,
                    sensitivity_split="valid",
                    baseline_top_k=3,
                    top_k_values=[1, 3, 5],
                    clue_lengths=[8, 50, 96],
                    perturbation_seeds=[3333, 4444],
                    bootstrap_repeats=20,
                )
                backend = SyntheticBackend(name)
                suite = Suite(name, backend, args)
                self.assertEqual(
                    suite.verify_hooks()["max_absolute_prediction_difference"], 0
                )
                suite.sensitivity()
                self.assertTrue(all(call[0] == "valid" for call in backend.calls))
                suite.mechanism()
                suite.cases()
                for path in output.rglob("*.json"):
                    json.loads(path.read_text(encoding="utf-8"))
                for path in output.rglob("*.svg"):
                    ET.parse(path)
                selected = json.loads(
                    (output / "cases/representative_cases.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertTrue(selected)
                self.assertTrue(any("wrong" in row["group"] for row in selected))
                self.assertTrue((output / "sensitivity/metrics.csv").is_file())
                self.assertTrue((output / "cases/shuffle_summary.json").is_file())
                if name == "EASE":
                    self.assertTrue(list(output.rglob("*.npz")))
                    self.assertTrue((output / "mechanism/branch_metrics.csv").is_file())

    def test_defaults_target_local_files_and_validation(self):
        for name in ("EXTRA", "EASE"):
            args = parser_for(name, Path("project"), Path("repo")).parse_args([])
            self.assertEqual(args.checkpoint, Path("repo/checkpoint/mosi.pth"))
            self.assertEqual(args.pretrained_model, Path("repo/pretrained_model"))
            if name == "EXTRA":
                self.assertEqual(
                    args.data_path, Path("repo/datasets/mosi_unaligned_50_reason.pkl")
                )
            self.assertEqual(args.sensitivity_split, "valid")


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("einops"),
    "Requires server torch/einops environment",
)
class RealMoeTests(unittest.TestCase):
    def test_real_extra_moe_topk_and_hooks_preserve_forward(self):
        import torch

        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "extra_module_layer_test", root / "model/module_layer.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        moe = module.Sample_SparseMoE(8, 16, 5, 3).eval()
        router_input, inputs = torch.randn(1, 4, 8), torch.randn(1, 6, 8)
        for k in (1, 3, 5):
            moe.top_k = moe.router.top_k = k
            captures = []
            plain = moe(router_input, inputs)
            handle = moe.router.register_forward_hook(
                lambda m, a, result: captures.append(result)
            )
            hooked = moe(router_input, inputs)
            handle.remove()
            torch.testing.assert_close(plain, hooked)
            weights, indices = captures[0]
            self.assertEqual(indices.shape[-1], k)
            self.assertEqual(int((weights > 0).sum()), k)
            torch.testing.assert_close(weights.sum(), torch.tensor(1.0))


if __name__ == "__main__":
    unittest.main()
