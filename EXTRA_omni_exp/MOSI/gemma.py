#!/usr/bin/env python
"""
Gemma-4-E4B-it 两模态（视频+文本）情感极性回归 + 视频帧自动抽取 + 指标输出
输入: TSV (Id, Text, Label)，视频(.mp4)
输出: JSONL (每条预测分数) + metrics.txt (七项指标)
"""

import csv
import json
import os
import pickle
import re
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.stats import pearsonr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
)
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoProcessor

# ============================================================
# 1. 路径与配置
# ============================================================
INPUT_CSV = "./datasets/mosi/test.tsv"
AUDIO_ROOT = "./datasets/mosi/raw_audio"  # 不再使用，但保留变量占位
VIDEO_ROOT = "./datasets/mosi/raw_data"
OUTPUT_JSONL = "./EXTRA_omni_exp/MOSI/multimodal_gemma_2mod.jsonl"
METRICS_FILE = "./EXTRA_omni_exp/MOSI/metrics_2mod.txt"
MODEL_PATH = "./models/gemma-4-E4B-it"
PKL_PATH = "./datasets/mosi_unaligned_50.pkl"

MIN_SCORE = -3.0
MAX_SCORE = 3.0

MAX_NEW_TOKENS = 10
TEMPERATURE = 0.0
TOP_P = 1.0
TOP_K = 1


# ============================================================
# 2. 文件路径解析（只保留视频部分）
# ============================================================
def parse_sample_id(sample_id: str):
    if "$_$" in sample_id:
        folder, idx = sample_id.split("$_$")
    else:
        folder, idx = sample_id, "1"
    return folder, idx


def resolve_video_path(sample_id: str, video_root: str) -> str | None:
    folder, idx = parse_sample_id(sample_id)
    video_file = os.path.join(video_root, folder, f"{idx}.mp4")
    if os.path.exists(video_file):
        return video_file
    for ext in [".avi", ".mov"]:
        alt = os.path.join(video_root, folder, f"{idx}{ext}")
        if os.path.exists(alt):
            return alt
    return None


def extract_mid_frame(video_path: str) -> Image.Image | None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None
    mid_idx = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)


# ============================================================
# 3. Prompt（两模态：视频 + 文本）
# ============================================================
def build_multimodal_prompt(subtitle: str) -> str:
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
    match = re.search(r"-?\d+\.?\d*", raw_text)
    if match:
        try:
            score = float(match.group())
            return max(MIN_SCORE, min(MAX_SCORE, score))
        except Exception:
            pass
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
# 5. 数据加载（只依赖视频文件）
# ============================================================
def load_data(input_csv: str, video_root: str, existing_ids: set):
    rows = []
    sep = "\t" if input_csv.endswith(".tsv") else ","
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            sample_id = row["Id"].strip()
            if sample_id in existing_ids:
                continue
            video_path = resolve_video_path(sample_id, video_root)
            if not video_path or not os.path.exists(video_path):
                print(f"⚠️ Video missing for Id={sample_id}, skipping.")
                continue
            rows.append(
                {
                    "Id": sample_id,
                    "Text": row.get("Text", "").strip(),
                    "Label": row.get("Label", "").strip(),
                    "video_path": video_path,
                }
            )
    return rows


# ============================================================
# 6. Gemma-4 多模态识别器（图像 + 文本）
# ============================================================
class MultiModalRecognizer:
    def __init__(self, model_path: str):
        print("🚀 Initializing Gemma-4 multi-modal recognizer (video+text)...")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_path, dtype="auto", device_map="auto", low_cpu_mem_usage=True
        )
        self.model.eval()
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        print(f"✅ Recognizer ready on device: {next(self.model.parameters()).device}")

    def recognize(self, frame: Image.Image, text_prompt: str):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": frame},
                    {"type": "text", "text": text_prompt},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.model.device)

        input_len = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                do_sample=(TEMPERATURE > 0),
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        raw_output = self.processor.decode(
            output_ids[0][input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

        score = parse_score(raw_output)
        return score, raw_output


# ============================================================
# 7. 推理主流程
# ============================================================
def run_inference():
    print("🚀 Gemma-4 Two-Modal Sentiment Polarity Runner Starting...")
    existing_ids = load_existing_ids(OUTPUT_JSONL)
    print(f"✅ Already processed: {len(existing_ids)}")

    rows = load_data(INPUT_CSV, VIDEO_ROOT, existing_ids)
    print(f"🆕 To process: {len(rows)}")
    if not rows:
        print("🎉 All samples already processed.")
        return

    recognizer = MultiModalRecognizer(MODEL_PATH)
    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)

    with open(OUTPUT_JSONL, "a", encoding="utf-8") as out_f:
        for row in tqdm(rows, desc="Processing"):
            sample_id = row["Id"]
            text = row["Text"]
            label = row["Label"]
            video_path = row["video_path"]

            try:
                frame = extract_mid_frame(video_path)
                if frame is None:
                    print(f"\n⚠️ Failed to extract frame from {video_path}, skipping.")
                    continue

                prompt = build_multimodal_prompt(text)
                score, raw_response = recognizer.recognize(frame, prompt)

                result = {
                    "Id": sample_id,
                    "Original_Text": text,
                    "True_Label": label,
                    "Predicted_Score": score,
                    "Raw_Response": raw_response,
                    "Video_Path": video_path,
                    "Timestamp": datetime.now().isoformat(),
                }
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\n⚠️ CUDA OOM at Id={sample_id}, skipping...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    print(f"\n⚠️ Runtime error at Id={sample_id}: {e}")
                    continue
            except Exception as e:
                print(f"\n⚠️ Error at Id={sample_id}: {e}")
                continue

    print(f"✅ All results appended to: {OUTPUT_JSONL}")


# ============================================================
# 8. 指标计算（与之前完全相同）
# ============================================================
def compute_metrics(pkl_path: str):
    if not os.path.exists(OUTPUT_JSONL):
        print("❌ No results file found, cannot compute metrics.")
        return

    print(f"📦 Loading ground truth scores from {pkl_path} ...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if "id" in data and "labels" in data:
        ids = data["id"]
        labels = data["labels"]
        if isinstance(labels, np.ndarray):
            labels = labels.flatten()
        id_to_true_score = {str(id_): float(lab) for id_, lab in zip(ids, labels)}
    elif isinstance(data, dict):
        id_to_true_score = {
            str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))
        }
    else:
        raise ValueError(
            "Unsupported .pkl format. Need 'id' & 'labels' keys or dict of id->score."
        )

    y_true = []
    y_pred = []
    with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            sample_id = obj.get("Id")
            pred_score = obj.get("Predicted_Score")
            if sample_id is None or pred_score is None:
                continue
            true_score = id_to_true_score.get(str(sample_id))
            if true_score is None:
                print(f"⚠️ Id {sample_id} not found in pkl, skipping.")
                continue
            y_true.append(true_score)
            y_pred.append(pred_score)

    if not y_true:
        print("❌ No valid samples matched between JSONL and pkl.")
        return

    print(f"✅ Matched {len(y_true)} samples for metric calculation.")
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    y_true_cat = np.clip(np.round(y_true_arr).astype(int), -3, 3)
    y_pred_cat = np.clip(np.round(y_pred_arr).astype(int), -3, 3)

    has0_true = (y_true_cat != 0).astype(int)
    has0_pred = (y_pred_cat != 0).astype(int)
    Has0_acc = accuracy_score(has0_true, has0_pred)
    Has0_f1 = f1_score(has0_true, has0_pred, pos_label=1)

    mask = y_true_cat != 0
    if mask.sum() > 0:
        non0_true = (y_true_cat[mask] > 0).astype(int)
        non0_pred = (y_pred_cat[mask] > 0).astype(int)
        Non0_acc = accuracy_score(non0_true, non0_pred)
        Non0_f1 = f1_score(non0_true, non0_pred, pos_label=1)
    else:
        Non0_acc = Non0_f1 = 0.0

    def to_3class(cat):
        return 0 if cat < 0 else (1 if cat == 0 else 2)

    y_true_3 = np.array([to_3class(c) for c in y_true_cat])
    y_pred_3 = np.array([to_3class(c) for c in y_pred_cat])
    Mult_acc_3 = accuracy_score(y_true_3, y_pred_3)

    def to_5class(cat):
        if cat <= -2:
            return 0
        elif cat == -1:
            return 1
        elif cat == 0:
            return 2
        elif cat == 1:
            return 3
        else:
            return 4

    y_true_5 = np.array([to_5class(c) for c in y_true_cat])
    y_pred_5 = np.array([to_5class(c) for c in y_pred_cat])
    Mult_acc_5 = accuracy_score(y_true_5, y_pred_5)

    Mult_acc_7 = accuracy_score(y_true_cat, y_pred_cat)
    MAE = mean_absolute_error(y_true_arr, y_pred_arr)
    if np.std(y_pred_arr) == 0 or np.std(y_true_arr) == 0:
        Corr = 0.0
    else:
        Corr, _ = pearsonr(y_true_arr, y_pred_arr)

    os.makedirs(os.path.dirname(METRICS_FILE), exist_ok=True)
    with open(METRICS_FILE, "w") as f:
        f.write(
            "Metric:   Has0_acc_2     Has0_F1_score  Non0_acc_2     Non0_F1_score  Mult_acc_3     Mult_acc_5     Mult_acc_7     MAE            Corr           \n"
        )
        f.write(
            f"Result:   {Has0_acc:.4f}         {Has0_f1:.4f}         {Non0_acc:.4f}         {Non0_f1:.4f}         {Mult_acc_3:.4f}         {Mult_acc_5:.4f}         {Mult_acc_7:.4f}         {MAE:.4f}         {Corr:.4f}\n"
        )

    print(f"✅ Metrics saved to {METRICS_FILE}")
    print(
        f"Has0_acc_2={Has0_acc:.4f}, Has0_F1={Has0_f1:.4f}, Non0_acc_2={Non0_acc:.4f}, Non0_F1={Non0_f1:.4f}"
    )
    print(
        f"Mult_acc_3={Mult_acc_3:.4f}, Mult_acc_5={Mult_acc_5:.4f}, Mult_acc_7={Mult_acc_7:.4f}"
    )
    print(f"MAE={MAE:.4f}, Corr={Corr:.4f}")


# ============================================================
# 9. 主入口
# ============================================================
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    # 依赖检查（去除了音频相关库）
    for pkg in ["cv2", "PIL", "sklearn", "scipy"]:
        try:
            __import__(pkg)
        except ImportError:
            raise ImportError(
                f"❌ {pkg} not installed. Please install it before running."
            )

    run_inference()
    compute_metrics(PKL_PATH)
