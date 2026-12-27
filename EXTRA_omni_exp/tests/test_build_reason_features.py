"""使用小型特征验证合并逻辑，无需下载模型或使用 GPU。"""

import contextlib
import copy
import io
import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_reason_features as builder


class FakeTokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __call__(self, text, max_length, **kwargs):
        tokens = np.zeros((1, max_length), dtype=np.int64)
        used = min(len(text), max_length)
        tokens[0, :used] = [ord(char) for char in text[:used]]
        mask = np.zeros_like(tokens)
        mask[0, :used] = 1
        return {
            "input_ids": tokens,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(tokens),
        }


def base_data(ids, length):
    return {
        split: {
            "id": np.asarray(ids),
            "raw_text": ["text " + sid for sid in ids],
            "audio": np.arange(len(ids) * length * 5).reshape(len(ids), length, 5),
            "vision": np.ones((len(ids), length, 20)),
            "regression_labels": np.asarray([0.5, -1.0]),
            "text_bert": np.zeros((len(ids), 3, 50)),
            "audio_lengths": np.full(len(ids), length),
            "metadata": {"keep": True},
        }
        for split in builder.SPLITS
    }


class BuildReasonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.maps = {
            key: {"a": key + " A", "b": key + " B"} for key in builder.CLUE_FIELDS
        }
        for (clue, field), filename in zip(
            builder.CLUE_FIELDS.items(),
            ("audio_exp_gemma.jsonl", "video_exp_gemma.jsonl", "gemma_text_exp.jsonl"),
        ):
            rows = [{"Id": sid, field: self.maps[clue][sid]} for sid in ("a", "b")]
            (self.root / filename).write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
            )
        self.inputs = {
            "aligned": base_data(["a", "b"], 2),
            "unaligned": base_data(["b", "a"], 7),
        }
        for variant, data in self.inputs.items():
            with (self.root / f"{variant}.pkl").open("wb") as stream:
                pickle.dump(data, stream)

    def arguments(self, dataset):
        return [
            "--aligned-pkl",
            str(self.root / "aligned.pkl"),
            "--unaligned-pkl",
            str(self.root / "unaligned.pkl"),
            "--output-dir",
            str(self.root / dataset),
            "--max-length",
            "16",
        ]

    def run_main(self, dataset, arguments):
        with patch.dict(
            sys.modules,
            {"transformers": types.SimpleNamespace(BertTokenizer=FakeTokenizer)},
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                builder.main(dataset, self.root, arguments)

    def test_both_datasets_preserve_each_input_and_match_by_id(self):
        for dataset in ("mosi", "mosei"):
            self.run_main(dataset, self.arguments(dataset))
            for variant, original in self.inputs.items():
                with (self.root / dataset / f"{dataset}_{variant}_50_reason.pkl").open(
                    "rb"
                ) as stream:
                    result = pickle.load(stream)
                for split in builder.SPLITS:
                    for field, expected in original[split].items():
                        if isinstance(expected, np.ndarray):
                            np.testing.assert_array_equal(
                                result[split][field], expected
                            )
                        else:
                            self.assertEqual(result[split][field], expected)
                    for field, mapping in self.maps.items():
                        expected = [mapping[sid] for sid in original[split]["id"]]
                        self.assertEqual(result[split][field], expected)
                        features = result[split][field + "_bert"]
                        self.assertEqual(features.shape, (2, 3, 16))
                        self.assertEqual(features.dtype, np.float32)
                        np.testing.assert_array_equal(
                            features,
                            builder.encode_texts(expected, FakeTokenizer(), 16),
                        )

    def test_missing_visual_explanation_is_reported_and_optional(self):
        del self.maps["visual_clue"]["a"]
        data = copy.deepcopy(self.inputs["aligned"])
        with self.assertRaisesRegex(ValueError, "visual_clue"):
            builder.enrich_data(data, self.maps, FakeTokenizer(), 16)
        self.assertNotIn("audio_clue", data["train"])
        with contextlib.redirect_stdout(io.StringIO()):
            builder.enrich_data(
                data, self.maps, FakeTokenizer(), 16, allow_missing=True
            )
        self.assertEqual(data["train"]["visual_clue"][0], "")
        self.assertEqual(data["train"]["audio_clue"][0], "audio_clue A")

    def test_single_variant_and_overwrite_protection(self):
        args = self.arguments("mosi") + ["--variant", "aligned"]
        self.run_main("mosi", args)
        self.assertFalse((self.root / "mosi/mosi_unaligned_50_reason.pkl").exists())
        with self.assertRaises(FileExistsError):
            self.run_main("mosi", args)
        self.run_main("mosi", args + ["--overwrite"])

    def test_same_base_path_rejected(self):
        args = self.arguments("mosi") + [
            "--unaligned-pkl",
            str(self.root / "aligned.pkl"),
        ]
        with self.assertRaisesRegex(ValueError, "同一路径"):
            self.run_main("mosi", args)

    def test_conflicting_duplicate_explanation_rejected(self):
        path = self.root / "duplicate.jsonl"
        path.write_text(
            '{"Id":"a","Summary":"one"}\n{"Id":"a","Summary":"two"}', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "重复 ID"):
            builder.load_explanations(path, "Summary")

    def test_missing_second_input_does_not_write_first_output(self):
        args = self.arguments("mosi") + [
            "--unaligned-pkl",
            str(self.root / "absent.pkl"),
        ]
        with self.assertRaises(FileNotFoundError):
            self.run_main("mosi", args)
        self.assertFalse((self.root / "mosi").exists())

    def test_truncated_input_reports_path_and_never_writes_output(self):
        source = self.root / "broken.pkl"
        source.write_bytes(pickle.dumps(self.inputs["aligned"])[:-15])
        output = self.root / "broken_reason.pkl"
        with self.assertRaisesRegex(ValueError, "SHA256"):
            builder.build_file(source, output, self.maps, FakeTokenizer(), 16)
        self.assertFalse(output.exists())

    def test_empty_input_reports_file_error(self):
        source = self.root / "empty.pkl"
        source.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "基础特征文件无法完整解析"):
            builder.load_base_pickle(source)

    def test_check_only_needs_no_transformers_explanations_or_model(self):
        with (
            patch.dict(sys.modules, {"transformers": None}),
            contextlib.redirect_stdout(io.StringIO()) as capture,
        ):
            builder.main(
                "mosi",
                self.root / "no_explanations",
                self.arguments("mosi") + ["--check-only"],
            )
        self.assertEqual(capture.getvalue().count("SHA256："), 2)
        self.assertFalse((self.root / "mosi").exists())

    def test_check_only_reports_both_files_even_when_first_is_broken(self):
        (self.root / "aligned.pkl").write_bytes(b"")
        with contextlib.redirect_stdout(io.StringIO()) as capture:
            with self.assertRaisesRegex(ValueError, "1 个基础文件检查失败"):
                builder.check_base_files(
                    [self.root / "aligned.pkl", self.root / "unaligned.pkl"]
                )
        self.assertIn("通过：", capture.getvalue())


if __name__ == "__main__":
    unittest.main()
