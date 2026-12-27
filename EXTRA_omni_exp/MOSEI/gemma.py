#!/usr/bin/env python
"""
Gemma-4-E4B-it 两模态（视频+文本）情感极性回归（MOSEI）
- 视频路径解析：兼容多种文件夹命名（- 开头、_ 开头、无前缀等）并递归搜索
- 帧提取：OpenCV 顺序读取 + FFmpeg 回退
- 生成参数：使用 do_sample=False 并移除不支持的 temperature/top_k
- 指标计算：严格遵循 MMSA metric.py 标准
- 断点续跑、JSONL 输出、metrics.txt 生成
"""

import csv
import json
import os
import pickle
import re
import subprocess
from datetime import datetime
from io import BytesIO

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoProcessor

# ============================================================
# 1. 路径与配置
# ============================================================
INPUT_CSV = "./datasets/mosei/test.tsv"
VIDEO_ROOT = "./datasets/mosei/raw_data"
OUTPUT_JSONL = "./EXTRA_omni_exp/MOSEI/multimodal_gemma_2mod_v2.jsonl"
METRICS_FILE = "./EXTRA_omni_exp/MOSEI/metrics_2mod_mmsa.txt"
MODEL_PATH = "./models/gemma-4-E4B-it"
PKL_PATH = "./datasets/mosei_unaligned_50.pkl"

MIN_SCORE = -3.0
MAX_SCORE = 3.0
MAX_NEW_TOKENS = 10


# ============================================================
# 2. 视频路径解析（健壮版本，兼容 MOSI/MOSEI 多种命名）
# ============================================================
def parse_sample_id(sample_id: str):
    if "$_$" in sample_id:
        folder, idx = sample_id.split("$_$")
    else:
        folder, idx = sample_id, "1"
    return folder, idx


def resolve_video_path(sample_id: str, video_root: str) -> str | None:
    """解析视频路径，尝试多种文件夹变体、索引补零、递归搜索"""
    folder, idx = parse_sample_id(sample_id)
    idx = idx.strip().rstrip("-").strip()

    # 候选文件夹名：原始、去前导 '-'、加前导 '-'
    candidate_folders = [folder]
    if folder.startswith("-"):
        candidate_folders.append(folder[1:])  # 去掉前缀 '-'
    else:
        candidate_folders.append("-" + folder)  # 添加前缀 '-'

    # 索引补零变体
    try:
        idx_num = int(idx)
    except ValueError:
        idx_num = None
    idx_variants = [idx]
    if idx_num is not None:
        idx_variants += [f"{idx_num:02d}", f"{idx_num:03d}", f"{idx_num:04d}"]

    extensions = [".mp4", ".MP4", ".avi", ".mov"]

    # 1. 在 video_root 下直接查找候选文件夹
    for cand in candidate_folders:
        cand_path = os.path.join(video_root, cand)
        if os.path.isdir(cand_path):
            # 尝试精确索引名
            for idx_str in idx_variants:
                for ext in extensions:
                    target = os.path.join(cand_path, f"{idx_str}{ext}")
                    if os.path.exists(target):
                        return target
            # 退而求其次，取文件夹内任意匹配扩展名的文件
            for ext in extensions:
                files = sorted(
                    [f for f in os.listdir(cand_path) if f.lower().endswith(ext)]
                )
                if files:
                    return os.path.join(cand_path, files[0])

    # 2. 递归搜索 VIDEO_ROOT 下所有子目录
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
# 3. 帧提取（OpenCV 顺序读取 + FFmpeg 回退）
# ============================================================
def extract_mid_frame(video_path: str) -> Image.Image | None:
    """提取视频中间帧：OpenCV 优先，imageio-ffmpeg 回退"""
    # ---------- OpenCV ----------
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            mid_idx = total_frames // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return Image.fromarray(frame_rgb)
        else:
            cap.release()
    else:
        cap.release()

    # ---------- imageio-ffmpeg 自带二进制，不依赖系统 ffmpeg ----------
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        # ffprobe 路径：与 ffmpeg 同目录
        ffprobe_exe = ffmpeg_exe.replace("ffmpeg", "ffprobe")
        if not os.path.exists(ffprobe_exe):
            # 有些版本只带 ffmpeg，没有 ffprobe，直接用 ffmpeg 获取时长
            dur_cmd = [ffmpeg_exe, "-i", video_path, "-f", "null", "-"]
            # 备选：直接 seek 到 50% 位置（假设 2 秒处）
            mid_time = 1.0
        else:
            dur_cmd = [
                ffprobe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ]
            duration = float(
                subprocess.check_output(dur_cmd, timeout=10).decode().strip()
            )
            mid_time = duration / 2

        cmd = [
            ffmpeg_exe,
            "-ss",
            str(mid_time),
            "-i",
            video_path,
            "-vframes",
            "1",
            "-q:v",
            "2",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=15)
        return Image.open(BytesIO(out)).convert("RGB")
    except Exception as e:
        print(f"   ℹ️  FFmpeg also failed for {video_path}: {e}")
        return None


# ============================================================
# 4. Prompt 与输出解析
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
# 5. 断点续跑工具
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
# 6. 数据加载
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
                print(f"⚠️  Video missing for Id={sample_id}, skipping.")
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
# 7. Gemma-4 多模态识别器（图像 + 文本，修复生成参数）
# ============================================================
class MultiModalRecognizer:
    def __init__(self, model_path: str):
        print("🚀  Loading Gemma-4 multi-modal recognizer (video+text)...")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_path, dtype="auto", device_map="auto", low_cpu_mem_usage=True
        )
        self.model.eval()
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        print(f"✅  Recognizer ready on device: {next(self.model.parameters()).device}")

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
            # Gemma-4 不支持 temperature/top_k，使用 do_sample=False 进行贪婪解码
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,  # 等效于 temperature=0，输出确定性最高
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
# 8. 推理主流程
# ============================================================
def run_inference():
    print("🚀  Gemma-4 Two-Modal Sentiment Polarity Runner Starting...")
    existing_ids = load_existing_ids(OUTPUT_JSONL)
    print(f"✅  Already processed: {len(existing_ids)}")

    rows = load_data(INPUT_CSV, VIDEO_ROOT, existing_ids)
    print(f"🆕  To process: {len(rows)}")
    if not rows:
        print("🎉  All samples already processed.")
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
                    print(f"\n⚠️  Failed to extract frame from {video_path}, skipping.")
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
                    print(f"\n⚠️  CUDA OOM at Id={sample_id}, skipping...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    print(f"\n⚠️  Runtime error at Id={sample_id}: {e}")
                    continue
            except Exception as e:
                print(f"\n⚠️  Error at Id={sample_id}: {e}")
                continue

    print(f"✅  All results appended to: {OUTPUT_JSONL}")


# ============================================================
# 9. 指标计算（MMSA 官方标准，并修复 PKL 字段名）
# ============================================================
def compute_metrics(pkl_path: str):
    if not os.path.exists(OUTPUT_JSONL):
        print("❌  No results file found, cannot compute metrics.")
        return

    print(f"📦  Loading ground truth scores from {pkl_path} ...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    # 自动适配分划结构与标签字段（使用 regression_labels）
    if isinstance(data, dict):
        if "test" in data and isinstance(data["test"], dict):
            print("📌  Detected split structure, using 'test' set.")
            sub = data["test"]
            ids = sub["id"]
            if "regression_labels" in sub:
                labels = sub["regression_labels"]
            elif "labels" in sub:
                labels = sub["labels"]
            else:
                raise KeyError("No 'regression_labels' or 'labels' in test split.")
        elif "id" in data and ("regression_labels" in data or "labels" in data):
            ids = data["id"]
            labels = data.get("regression_labels", data.get("labels"))
        else:
            raise ValueError("PKL format not recognized.")
    else:
        raise ValueError("Unsupported pkl type.")

    if isinstance(labels, np.ndarray):
        labels = labels.flatten()
    id_to_true_score = {str(id_): float(lab) for id_, lab in zip(ids, labels)}

    # 读取预测分数并匹配
    y_true, y_pred = [], []
    with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            sample_id = obj.get("Id")
            pred_score = obj.get("Predicted_Score")
            if sample_id is None or pred_score is None:
                continue
            true_score = id_to_true_score.get(str(sample_id))
            if true_score is None:
                print(f"⚠️  Id {sample_id} not found in pkl, skipping.")
                continue
            y_true.append(true_score)
            y_pred.append(pred_score)

    if not y_true:
        print("❌  No valid samples matched between JSONL and pkl.")
        return

    test_truth = np.array(y_true)
    test_preds = np.array(y_pred)
    print(f"✅  Matched {len(y_true)} samples for metric calculation.")

    # 遵循 MMSA metric.py 的 __eval_mosei_regression 逻辑
    def multiclass_acc(p, t):
        return np.sum(np.round(p) == np.round(t)) / float(len(t))

    test_preds_a7 = np.clip(test_preds, -3.0, 3.0)
    test_truth_a7 = np.clip(test_truth, -3.0, 3.0)
    test_preds_a5 = np.clip(test_preds, -2.0, 2.0)
    test_truth_a5 = np.clip(test_truth, -2.0, 2.0)
    test_preds_a3 = np.clip(test_preds, -1.0, 1.0)
    test_truth_a3 = np.clip(test_truth, -1.0, 1.0)

    mae = np.mean(np.abs(test_preds - test_truth))
    corr = np.corrcoef(test_preds, test_truth)[0][1] if np.std(test_preds) > 0 else 0.0
    mult_a7 = multiclass_acc(test_preds_a7, test_truth_a7)
    mult_a5 = multiclass_acc(test_preds_a5, test_truth_a5)
    mult_a3 = multiclass_acc(test_preds_a3, test_truth_a3)

    # Has0: >=0 为正类
    binary_truth = test_truth >= 0
    binary_preds = test_preds >= 0
    has0_acc = accuracy_score(binary_preds, binary_truth)
    has0_f1 = f1_score(binary_preds, binary_truth, average="weighted")

    # Non0: 排除零值后的正负二分类
    nonzeros = np.where(test_truth != 0)[0]
    if len(nonzeros) > 0:
        non0_acc = accuracy_score(test_preds[nonzeros] > 0, test_truth[nonzeros] > 0)
        non0_f1 = f1_score(
            test_preds[nonzeros] > 0, test_truth[nonzeros] > 0, average="weighted"
        )
    else:
        non0_acc = non0_f1 = 0.0

    # 写入文件
    os.makedirs(os.path.dirname(METRICS_FILE), exist_ok=True)
    with open(METRICS_FILE, "w") as f:
        f.write(
            "Metric:   Has0_acc_2     Has0_F1_score  Non0_acc_2     Non0_F1_score  Mult_acc_3     Mult_acc_5     Mult_acc_7     MAE            Corr           \n"
        )
        f.write(
            f"Result:   {has0_acc:.4f}         {has0_f1:.4f}         {non0_acc:.4f}         {non0_f1:.4f}         {mult_a3:.4f}         {mult_a5:.4f}         {mult_a7:.4f}         {mae:.4f}         {corr:.4f}\n"
        )

    print(f"✅  Metrics saved to {METRICS_FILE}")
    print(
        f"Has0_acc_2={has0_acc:.4f}, Has0_F1={has0_f1:.4f}, Non0_acc_2={non0_acc:.4f}, Non0_F1={non0_f1:.4f}"
    )
    print(
        f"Mult_acc_3={mult_a3:.4f}, Mult_acc_5={mult_a5:.4f}, Mult_acc_7={mult_a7:.4f}"
    )
    print(f"MAE={mae:.4f}, Corr={corr:.4f}")


# ============================================================
# 10. 主入口
# ============================================================
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    # 依赖检查（无需音频库）
    for pkg in ["cv2", "PIL", "sklearn", "scipy"]:
        try:
            __import__(pkg)
        except ImportError:
            raise ImportError(
                f"❌  {pkg} not installed. Please install it before running."
            )

    run_inference()
    compute_metrics(PKL_PATH)
