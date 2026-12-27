#!/usr/bin/env python
"""
VideoLLaMA3-7B 情感极性回归（带断点续跑）
- 使用自定义 Prompt
- 支持批量处理，自动跳过已处理的样本
- 指定使用 GPU 1
"""

import csv
import json
import os
import re

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

# ============================================================
# 1. 路径与配置
# ============================================================
INPUT_CSV = "./datasets/mosei/test.tsv"
VIDEO_ROOT = "./datasets/mosei/raw_data"
OUTPUT_JSONL = "./EXTRA_omni_exp/MOSEI/videollama3_2mod.jsonl"
MODEL_PATH = "./models/VideoLLaMA3-7B"

MIN_SCORE, MAX_SCORE = -3.0, 3.0
MAX_NEW_TOKENS = 10


# ============================================================
# 2. Prompt 构建（你的自定义 Prompt）
# ============================================================
def build_multimodal_prompt(subtitle: str) -> str:
    if not isinstance(subtitle, str):
        raise TypeError(f"subtitle must be str, got {type(subtitle)}")
    return (
        "You are an expert in emotional analysis. "
        "Your task is to evaluate the emotional polarity intensity of a person "
        "by analyzing the video (visual expressions) and text (subtitle) provided.\n\n"
        f"Based on these two modalities, please integrate all information "
        f"to assign a single emotional polarity score between {MIN_SCORE} and {MAX_SCORE}:\n"
        f"- Positive values (e.g., 0.1 to {MAX_SCORE}) indicate increasingly positive emotions\n"
        f"- Negative values (e.g., -0.1 to {MIN_SCORE}) indicate increasingly negative emotions\n"
        "- Values near 0 (e.g., -0.1, 0.0, 0.1) reflect neutral or weak emotional tone\n\n"
        f"**Important requirement: Only output the final sentiment polarity score (e.g., {MAX_SCORE - 0.8}), "
        f"do not output any reasoning process or explanation.**\n\n"
        "Now evaluate the following subtitle:\n"
        f'"{subtitle}"\n\n'
    )


def parse_score(raw_text: str) -> float | None:
    if not raw_text or not isinstance(raw_text, str):
        return None
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw_text)
    if match:
        try:
            score = float(match.group())
            return max(MIN_SCORE, min(MAX_SCORE, score))
        except ValueError:
            pass
    return None


# ============================================================
# 3. 视频路径解析（简化版）
# ============================================================
def parse_sample_id(sample_id: str):
    if "$_$" in sample_id:
        folder, idx = sample_id.split("$_$")
    else:
        folder, idx = sample_id, "1"
    return folder, idx


def resolve_video_path(sample_id: str, video_root: str) -> str | None:
    folder, idx = parse_sample_id(sample_id)
    idx = idx.strip().rstrip("-").strip()

    candidate_folders = [folder]
    if folder.startswith("-"):
        candidate_folders.append(folder[1:])
    else:
        candidate_folders.append("-" + folder)

    try:
        idx_num = int(idx)
    except ValueError:
        idx_num = None
    idx_variants = [idx]
    if idx_num is not None:
        idx_variants += [f"{idx_num:02d}", f"{idx_num:03d}", f"{idx_num:04d}"]

    extensions = [".mp4", ".MP4", ".avi", ".mov"]

    for cand in candidate_folders:
        cand_path = os.path.join(video_root, cand)
        if os.path.isdir(cand_path):
            for idx_str in idx_variants:
                for ext in extensions:
                    target = os.path.join(cand_path, f"{idx_str}{ext}")
                    if os.path.exists(target):
                        return target
            for ext in extensions:
                files = sorted(
                    [f for f in os.listdir(cand_path) if f.lower().endswith(ext)]
                )
                if files:
                    return os.path.join(cand_path, files[0])

    for root, dirs, _ in os.walk(video_root):
        for d in dirs:
            if d in candidate_folders:
                full_dir = os.path.join(root, d)
                for idx_str in idx_variants:
                    for ext in extensions:
                        target = os.path.join(full_dir, f"{idx_str}{ext}")
                        if os.path.exists(target):
                            return target
                for ext in extensions:
                    files = sorted(
                        [f for f in os.listdir(full_dir) if f.lower().endswith(ext)]
                    )
                    if files:
                        return os.path.join(full_dir, files[0])
    return None


# ============================================================
# 4. 断点续跑工具
# ============================================================
def load_existing_ids(jsonl_path: str) -> set:
    ids = set()
    if not os.path.exists(jsonl_path):
        return ids
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line.strip())
                if "Id" in obj:
                    ids.add(obj["Id"])
            except Exception:
                continue
    return ids


# ============================================================
# 5. 数据加载（过滤已处理）
# ============================================================
def load_data(input_csv: str, video_root: str, existing_ids: set):
    rows = []
    sep = "\t" if input_csv.endswith(".tsv") else ","
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            sample_id = row.get("Id")
            if sample_id is None:
                continue
            sample_id = sample_id.strip()
            if sample_id in existing_ids:
                continue

            text_value = row.get("Text", "")
            if isinstance(text_value, list):
                text_value = " ".join(str(item) for item in text_value).strip()
            else:
                text_value = str(text_value).strip()

            video_path = resolve_video_path(sample_id, video_root)
            if not video_path or not os.path.exists(video_path):
                print(f"⚠️  Video missing for Id={sample_id}, skipping.")
                continue

            rows.append({"Id": sample_id, "Text": text_value, "video_path": video_path})
    return rows


# ============================================================
# 6. 模型加载与推理（指定 GPU 1）
# ============================================================
# 设定设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    device_map={"": device.index}
    if torch.cuda.is_available()
    else None,  # 映射到 cuda:0
    torch_dtype=torch.bfloat16,
)
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("Model loaded.")


def infer(video_path, text_prompt):
    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": {"video_path": video_path, "fps": 1, "max_frames": 2},
                },
                {"type": "text", "text": text_prompt},
            ],
        },
    ]

    inputs = processor(conversation=conversation, return_tensors="pt")
    # 将所有张量移到指定设备
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
    }
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
        )

    response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    score = parse_score(response)
    return score, response


# ============================================================
# 7. 主流程（断点续跑）
# ============================================================
def main():
    existing_ids = load_existing_ids(OUTPUT_JSONL)
    print(f"✅  Already processed: {len(existing_ids)}")

    rows = load_data(INPUT_CSV, VIDEO_ROOT, existing_ids)
    print(f"🆕  To process: {len(rows)}")
    if not rows:
        print("🎉  All samples already processed.")
        return

    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as out_f:
        for row in tqdm(rows, desc="Processing"):
            sample_id = row["Id"]
            text = row["Text"]
            video_path = row["video_path"]

            try:
                prompt = build_multimodal_prompt(text)
                score, raw_response = infer(video_path, prompt)

                if score is None:
                    print(f"⚠️  Skipping Id={sample_id} due to parsing failure.")
                    continue

                result = {
                    "Id": sample_id,
                    "Original_Text": text,
                    "Predicted_Score": score,
                    "Raw_Response": raw_response,
                    "Video_Path": video_path,
                }
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"\n⚠️  Error at Id={sample_id}: {e}")
                continue

    print(f"✅  All results appended to: {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
