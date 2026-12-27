#!/usr/bin/env python
"""
Gemma-4-E4B-it MOSI 视频描述工具（追加式断点续跑 + JSONL 输出）
输出格式示例:
  The screen shows a male character. In the beginning, his facial expression is relatively calm...
"""

import csv
import json
import os
import re
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoProcessor

# ============================================================
# 1. 路径与配置
# ============================================================
INPUT_CSV = "./datasets/mosei/all.tsv"
VIDEO_ROOT = "./datasets/mosei/raw_data"
OUTPUT_JSONL = "./EXTRA_omni_exp/MOSEI/video_exp_gemma.jsonl"

MODEL_PATH = "./models/gemma-4-E4B-it"
NUM_FRAMES = 4  # 抽帧数量

# 生成参数
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20
REPETITION_PENALTY = 1.0


# ============================================================
# 2. 构建视频文件路径（与原始逻辑一致）
# ============================================================
def resolve_video_path(sample_id: str, video_root: str) -> str | None:
    # 解析 Id
    if "$_$" in sample_id:
        folder, idx = sample_id.split("$_$")
    else:
        folder, idx = sample_id, "1"
    idx = idx.strip().rstrip("-").strip()

    # 候选文件夹名列表：原始、去前导 '-'、加前导 '-'
    candidate_folders = []
    if folder:
        candidate_folders.append(folder)
    if folder.startswith("-"):
        candidate_folders.append(folder[1:])
    else:
        candidate_folders.append("-" + folder)

    # 1. 先在 video_root 下直接查找这些文件夹
    for cand in candidate_folders:
        cand_path = os.path.join(video_root, cand)
        if os.path.isdir(cand_path):
            # 优先匹配 idx.mp4 / idx.MP4
            for ext in [".mp4", ".MP4"]:
                target = f"{idx}{ext}"
                target_path = os.path.join(cand_path, target)
                if os.path.exists(target_path):
                    return target_path
            # 否则取任意 mp4
            mp4_files = sorted(
                [f for f in os.listdir(cand_path) if f.lower().endswith(".mp4")]
            )
            if mp4_files:
                return os.path.join(cand_path, mp4_files[0])

    # 2. 如果都没找到，递归搜索 VIDEO_ROOT 下所有子目录，寻找包含候选名的目录
    for root, dirs, _ in os.walk(video_root):
        for d in dirs:
            if d in candidate_folders:  # 精确匹配目录名
                full_dir = os.path.join(root, d)
                # 同样尝试找视频文件
                for ext in [".mp4", ".MP4"]:
                    target = f"{idx}{ext}"
                    target_path = os.path.join(full_dir, target)
                    if os.path.exists(target_path):
                        return target_path
                mp4_files = sorted(
                    [f for f in os.listdir(full_dir) if f.lower().endswith(".mp4")]
                )
                if mp4_files:
                    return os.path.join(full_dir, mp4_files[0])

    return None


# ============================================================
# 3. 视频抽帧
# ============================================================
def extract_frames_from_video(video_path: str, num_frames: int = 4):
    if not os.path.exists(video_path):
        return []

    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames == 0:
            cap.release()
            return []

        if total_frames <= num_frames:
            indices = list(range(total_frames))
        else:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame_bgr = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                frames.append(pil_img)

        cap.release()
        return frames
    except Exception as e:
        print(f"⚠️ 视频读取失败 {video_path}: {e}")
        return []


# ============================================================
# 4. Prompt（保持原样）
# ============================================================
def build_video_prompt() -> str:
    return """You are an expert in video understanding and visual analysis.
Your task is to watch the provided video and generate a detailed, coherent description of its content,
following a chronological structure and focusing on observable details.

Requirements:
1. **Chronological Order**: Describe the video in time sequence, using phrases like "In the beginning...", "In the following scene...", "Then...", "Finally...".
2. **Specific Physical Cues**: Focus on concrete, visible details rather than abstract interpretations:
   - Facial expressions: Describe the exact shape of the mouth (e.g., corners of the mouth slightly upturned), eyebrows, eyes (wide open, narrowed), and gaze direction.
   - Gestures and body language: Describe hand movements, posture changes, head tilts, thumbs-up, etc.
   - Character appearance: Mention gender, approximate age, hair style/color, clothing if relevant.
   - Setting: Briefly describe the environment (e.g., dimly lit kitchen, living room) only when it helps understand the context.
3. **Cautious Emotion Inference**: When inferring emotions, use hedging language such as "may indicate", "suggests", "is often considered", "could be interpreted as". Never state emotions as absolute facts.
4. **One Coherent Paragraph**: Output exactly ONE paragraph in natural English. Do NOT use bullet points, titles, prefixes (like "Summary:", "Description:"), or any markdown.
5. **Length**: Aim for 3–5 sentences, but adjust if the video has more or fewer actions.
6. **No External References**: Rely solely on the visual content of the video; do not mention any labels, datasets, or background knowledge.

Example of the desired style (for reference only, do not copy its content):
"The screen shows a male character. In the beginning, his facial expression is relatively calm, with a slight upward curve at the corners of his mouth, which may indicate a positive emotion. In the following scene, he gives a thumbs-up gesture with his right hand, which is often considered a sign of approval or agreement."

Now, analyze the given video and produce the description."""


# ============================================================
# 5. 输出清理
# ============================================================
def parse_description(raw_text: str) -> str:
    if not raw_text or not isinstance(raw_text, str):
        return "No description generated."

    prefixes = [
        r"^(Sure!|Okay|Certainly|Of course|Here is the description|The video shows:|Description:|Summary:)[\.\s]*",
        r"^```(?:\w+)?\s*|\s*```$",
        r"^[\*\-•]\s*",
    ]
    for pattern in prefixes:
        raw_text = re.sub(pattern, "", raw_text, flags=re.I).strip()

    return raw_text if raw_text else "No description generated."


# ============================================================
# 6. 断点续跑：读取已处理 ID（不加载全部内容）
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
# 7. 数据加载
# ============================================================
def load_data(input_csv: str, video_root: str, existing_ids: set):
    rows = []
    sep = "\t" if input_csv.endswith(".tsv") else ","

    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            sample_id = row["Id"]
            if sample_id in existing_ids:
                continue

            video_path = resolve_video_path(sample_id, video_root)
            if not video_path or not os.path.exists(video_path):
                print(f"⚠️ Video not found for Id={sample_id}, skipping.")
                continue

            rows.append(
                {
                    "Id": sample_id,
                    "Text": row.get("Text", "").strip(),
                    "Label": row.get("Label", "Unknown").strip(),
                    "video_path": video_path,
                }
            )
    return rows


# ============================================================
# 8. Gemma-4 视频描述器
# ============================================================
class VideoDescriber:
    def __init__(self, model_path: str):
        print("🚀 Initializing Gemma-4 video describer...")

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_path, dtype="auto", device_map="auto", low_cpu_mem_usage=True
        )
        self.model.eval()

        # 确保 pad_token 存在
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        print(f"✅ Describer ready on device: {next(self.model.parameters()).device}")

    def describe_batch(self, video_paths: list, prompt: str):
        """批量生成视频描述，返回 [(cleaned, raw), ...]"""
        results = []
        messages_list = []

        for video_path in video_paths:
            frames = extract_frames_from_video(video_path, num_frames=NUM_FRAMES)
            if not frames:
                results.append(("Error: No frames extracted", ""))
                continue

            # 构建 content：图像 + 文本
            content_list = []
            for img in frames:
                content_list.append({"type": "image", "image": img})
            content_list.append({"type": "text", "text": prompt})

            messages = [{"role": "user", "content": content_list}]
            messages_list.append(messages)

        if not messages_list:
            return results

        # 编码输入（关闭思考）
        inputs = self.processor.apply_chat_template(
            messages_list,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,  # 非思考模式
            padding=True,
        ).to(self.model.device)

        input_len = inputs["input_ids"].shape[-1]

        # 生成
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                do_sample=True,
                repetition_penalty=REPETITION_PENALTY,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        # 解码
        generated_texts = self.processor.batch_decode(
            output_ids[:, input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        for raw in generated_texts:
            cleaned = parse_description(raw.strip())
            results.append((cleaned, raw.strip()))

        return results


# ============================================================
# 9. 主流程（追加式断点续跑）
# ============================================================
def main():
    print("🚀 Gemma-4 MOSI Video Describer Starting...")
    print(f"🔧 Config: frames={NUM_FRAMES}, temp={TEMPERATURE}, top_p={TOP_P}")

    # ── 1. 读取已处理 ID ──
    existing_ids = load_existing_ids(OUTPUT_JSONL)
    print(f"✅ Already processed: {len(existing_ids)}")

    # ── 2. 加载待处理样本 ──
    rows = load_data(INPUT_CSV, VIDEO_ROOT, existing_ids)
    print(f"🆕 To process: {len(rows)}")
    if not rows:
        print("🎉 All samples already processed.")
        return

    # ── 3. 初始化模型 ──
    describer = VideoDescriber(MODEL_PATH)
    prompt = build_video_prompt()
    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)

    # ── 4. 以追加模式打开输出文件 ──
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as out_f:
        for row in tqdm(rows, desc="Processing"):
            try:
                sample_id = row["Id"]
                text = row["Text"]
                label = row["Label"]
                video_path = row["video_path"]

                predictions = describer.describe_batch([video_path], prompt)
                description, raw_response = predictions[0]

                result = {
                    "Id": sample_id,
                    "Original_Text": text,
                    "Ground_Truth_Label": label,
                    "Video_Path": video_path,
                    "Video_Description": description,
                    "Raw_Response": raw_response,
                    "Timestamp": datetime.now().isoformat(),
                }

                # 逐条写入，立即刷新，确保断电不丢数据
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"\n⚠️ Error at Id={sample_id}: {e}")
                import traceback

                traceback.print_exc()
                continue

    print(f"✅ All results appended to: {OUTPUT_JSONL}")


# ============================================================
if __name__ == "__main__":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(
            f"GPU: {gpu_name} ({gpu_mem:.1f} GB) | Gemma-4 video description ({NUM_FRAMES} frames)"
        )
    except Exception as e:
        raise RuntimeError(f"GPU check failed: {e}")

    try:
        import transformers

        print(f"Transformers version: {transformers.__version__}")
    except ImportError:
        raise ImportError(
            "❌ transformers not installed. Run: pip install transformers accelerate"
        )

    main()
