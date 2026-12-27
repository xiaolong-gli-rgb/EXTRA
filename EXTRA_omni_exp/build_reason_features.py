"""将已有解释合并进两种基础特征；不执行音视频对齐或大模型生成。"""

import argparse
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")
CLUE_FIELDS = {
    "audio_clue": "Audio_Description",
    "visual_clue": "Video_Description",
    "text_clue": "Summary",
}


def load_base_pickle(source):
    source = Path(source)
    try:
        with source.open("rb") as stream:
            return pickle.load(stream)
    except (pickle.UnpicklingError, EOFError) as error:
        raise ValueError(
            f"基础特征文件无法完整解析：{source}\n"
            f"文件大小：{source.stat().st_size:,} 字节；原始错误：{error}\n"
            "请核对源文件和服务器文件的字节数、SHA256；常见原因是上传未完成、"
            "保存中断，或文件并非有效的 pickle。\n"
            "若校验不同，请从可正常读取的源文件重新上传；若校验相同但源文件也读取失败，"
            "需要重新获取或生成基础特征。缺失的数据不能由解释 JSONL 补回。"
        ) from error


def check_base_files(sources):
    failed = []
    for source in sources:
        source = Path(source)
        print(f"\n检查：{source}", flush=True)
        try:
            digest = hashlib.sha256()
            with source.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            print(
                f"字节数：{source.stat().st_size}\nSHA256：{digest.hexdigest()}",
                flush=True,
            )
            data = load_base_pickle(source)
            if not isinstance(data, dict):
                raise ValueError("基础 pkl 必须为字典")
            for split in SPLITS:
                if not isinstance(data.get(split), dict) or "id" not in data[split]:
                    raise ValueError(f"缺少 {split} 划分或 id 字段")
                print(f"  {split}：{len(data[split]['id'])} 个样本")
            del data
            print("通过：可完整读取，划分与 ID 字段存在。", flush=True)
        except Exception as error:
            failed.append(str(source))
            print(f"失败：{error}", flush=True)
    if failed:
        raise ValueError(
            f"{len(failed)} 个基础文件检查失败，未生成或修改任何特征文件。"
        )


def normalize_id(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"样本 ID 必须是非空字符串，实际为 {value!r}")
    return str(value)


def load_explanations(path, field):
    mapping = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                sample_id = normalize_id(record["Id"])
                explanation = record[field]
                if not isinstance(explanation, str):
                    raise ValueError(f"{field} 必须是字符串")
                if sample_id in mapping and mapping[sample_id] != explanation:
                    raise ValueError(f"重复 ID 的解释不一致：{sample_id}")
                mapping[sample_id] = explanation
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path} 第 {number} 行：{error}") from error
    print(f"解释文件：{path}，唯一 ID 数：{len(mapping)}")
    return mapping


def encode_texts(texts, tokenizer, max_length):
    """返回 float32 (N, 3, L)：token ID、attention mask、segment ID。"""
    features = np.empty((len(texts), 3, max_length), dtype=np.float32)
    for index, text in enumerate(texts):
        encoded = tokenizer(
            text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        features[index] = np.stack(
            [
                encoded["input_ids"][0],
                encoded["attention_mask"][0],
                encoded["token_type_ids"][0],
            ]
        )
    return features


def enrich_data(data, mappings, tokenizer, max_length, allow_missing=False):
    # 先检查全部划分及解释覆盖率，避免检查中途修改输入结构。
    prepared = {}
    missing_messages = []
    if not isinstance(data, dict):
        raise ValueError("基础 pkl 必须是包含 train/valid/test 的字典")
    for split_name in SPLITS:
        split = data.get(split_name)
        if not isinstance(split, dict) or "id" not in split:
            raise ValueError(f"基础 pkl 缺少 {split_name} 划分或 id 字段")
        ids = [normalize_id(value) for value in split["id"]]
        prepared[split_name] = {}
        for clue_field, mapping in mappings.items():
            missing = [sid for sid in ids if not mapping.get(sid, "").strip()]
            if missing:
                missing_messages.append(
                    f"{split_name}/{clue_field} 缺少或为空 {len(missing)} 条，示例：{missing[:5]}"
                )
            prepared[split_name][clue_field] = [mapping.get(sid, "") for sid in ids]
    if missing_messages:
        message = "\n".join(missing_messages)
        if not allow_missing:
            raise ValueError(
                message + "\n请补齐解释，或显式使用 --allow-missing 保留空解释。"
            )
        print("警告：\n" + message)

    for split_name, clues in prepared.items():
        for clue_field, texts in clues.items():
            data[split_name][clue_field] = texts
            features = encode_texts(texts, tokenizer, max_length)
            data[split_name][clue_field + "_bert"] = features
            print(f"  {split_name}/{clue_field}_bert：{features.shape}")
    return data


def save_pickle(data, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 写完临时文件才替换目标，避免中断后留下半个 pkl。
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            prefix=output.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def build_file(source, output, mappings, tokenizer, max_length, allow_missing=False):
    print(f"\n读取基础特征：{source}")
    data = load_base_pickle(source)
    enrich_data(data, mappings, tokenizer, max_length, allow_missing)
    save_pickle(data, output)
    print(f"已生成：{output}")


def parse_args(dataset, script_dir, argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument(
        "--datasetName", choices=("mosi", "mosei"), default=dataset, help="数据集"
    )
    dataset = selector.parse_known_args(argv)[0].datasetName
    if dataset not in ("mosi", "mosei"):
        selector.error("dataset must be mosi or mosei")
    if script_dir is None:
        script_dir = Path(__file__).resolve().parent / dataset.upper()
    else:
        script_dir = Path(script_dir)
    data_dir = Path("datasets")
    parser = argparse.ArgumentParser(
        parents=[selector],
        description=f"为 {dataset.upper()} 的 aligned/unaligned 基础 pkl 添加解释，默认生成两份。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--variant",
        choices=("both", "aligned", "unaligned"),
        default="both",
        help="生成版本",
    )
    parser.add_argument(
        "--aligned-pkl",
        type=Path,
        default=data_dir / f"{dataset}_aligned_50.pkl",
        help="已有对齐基础特征",
    )
    parser.add_argument(
        "--unaligned-pkl",
        type=Path,
        default=data_dir / f"{dataset}_unaligned_50.pkl",
        help="已有非对齐基础特征",
    )
    parser.add_argument("--output-dir", type=Path, default=data_dir, help="输出目录")
    parser.add_argument(
        "--audio-jsonl",
        type=Path,
        default=script_dir / "audio_exp_gemma.jsonl",
        help="音频解释",
    )
    parser.add_argument(
        "--video-jsonl",
        type=Path,
        default=script_dir / "video_exp_gemma.jsonl",
        help="视觉解释",
    )
    parser.add_argument(
        "--text-jsonl",
        type=Path,
        default=script_dir / "gemma_text_exp.jsonl",
        help="文本解释",
    )
    parser.add_argument(
        "--bert-model",
        type=Path,
        default=Path("pretrained_model"),
        help="本地 BERT tokenizer 目录",
    )
    parser.add_argument(
        "--max-length", type=int, default=128, help="解释 token 保存长度，沿用原脚本"
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="允许缺失解释，以空字符串补齐并报告",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许替换已有输出文件")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="仅检查基础 pkl 可读性、字节数和 SHA256；无需模型或解释文件",
    )
    args = parser.parse_args(argv)
    if args.max_length < 1:
        parser.error("--max-length 必须大于 0")
    return args


def main(dataset="mosi", script_dir=None, argv=None):
    args = parse_args(dataset, script_dir, argv)
    dataset = args.datasetName
    variants = ("aligned", "unaligned") if args.variant == "both" else (args.variant,)
    jobs = [
        (
            getattr(args, variant + "_pkl").expanduser().resolve(),
            (args.output_dir / f"{dataset}_{variant}_50_reason.pkl")
            .expanduser()
            .resolve(),
        )
        for variant in variants
    ]
    if args.check_only:
        check_base_files([source for source, _ in jobs])
        return
    explanation_paths = [args.audio_jsonl, args.video_jsonl, args.text_jsonl]
    for path in [source for source, _ in jobs] + explanation_paths:
        if not path.is_file():
            raise FileNotFoundError(f"找不到输入文件：{path}")
    if len({source for source, _ in jobs}) != len(jobs):
        raise ValueError(
            "aligned 和 unaligned 必须提供各自的基础文件，不能使用同一路径。"
        )
    protected = {path.resolve() for path in explanation_paths} | {
        source for source, _ in jobs
    }
    for _, output in jobs:
        if output in protected:
            raise ValueError(f"输出路径不能覆盖输入：{output}")
        if output.exists() and not args.overwrite:
            raise FileExistsError(
                f"输出已存在：{output}；如需替换，请使用 --overwrite。"
            )

    # 两个版本共用解释和 tokenizer；基础特征逐份加载，减少内存占用。
    from transformers import BertTokenizer

    mappings = {
        clue: load_explanations(path, field)
        for (clue, field), path in zip(CLUE_FIELDS.items(), explanation_paths)
    }
    tokenizer = BertTokenizer.from_pretrained(
        str(args.bert_model.expanduser()), local_files_only=True
    )
    for source, output in jobs:
        build_file(
            source, output, mappings, tokenizer, args.max_length, args.allow_missing
        )
    print("\n全部完成。原始音视频特征、标签及样本顺序均按各自基础文件保留。")
