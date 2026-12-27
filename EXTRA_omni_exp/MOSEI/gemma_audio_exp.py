#!/usr/bin/env python
"""
Gemma-4-E4B-it MOSI 音频情感识别（追加式断点续跑 + JSONL 输出）
输出格式: "In the audio, the character's tone is [emotion]."
"""

import csv
import json
import os
import re
from datetime import datetime

import torch
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoProcessor

# ============================================================
# 1. 路径与配置
# ============================================================
INPUT_CSV = "./datasets/mosei/all.tsv"
AUDIO_ROOT = "./datasets/mosei/raw_audio"
OUTPUT_JSONL = "./EXTRA_omni_exp/MOSEI/audio_exp_gemma.jsonl"
MODEL_PATH = "./models/gemma-4-E4B-it"

# 生成参数（参考 Gemma-4 官方推荐）
MAX_NEW_TOKENS = 128
TEMPERATURE = 1.0
TOP_P = 0.95
TOP_K = 64


# ============================================================
# 2. 构建音频文件路径
# ============================================================
def resolve_audio_path(sample_id: str, audio_root: str) -> str | None:
    """根据 CSV 中的 Id 解析音频路径"""
    if "$_$" in sample_id:
        folder, idx = sample_id.split("$_$")
    else:
        folder, idx = sample_id, "1"

    folder_path = os.path.join(audio_root, folder)
    if not os.path.isdir(folder_path):
        return None

    # 优先查找 idx.wav
    target = f"{idx}.wav"
    if os.path.exists(os.path.join(folder_path, target)):
        return os.path.join(folder_path, target)

    # 否则取任意 .wav
    wav_files = sorted([f for f in os.listdir(folder_path) if f.endswith(".wav")])
    if wav_files:
        return os.path.join(folder_path, wav_files[0])
    return None


# ============================================================
# 3. Prompt（8 类情感，与原始 Qwen2.5-Omni 脚本相同）
# ============================================================
def build_audio_prompt() -> str:
    tone_list = "neutral, calm, happy, sad, angry, fearful, surprise, disgust"
    return (
        "You are an expert in audio emotion analysis. "
        f"Listen to the audio clip and identify the speaker's emotional tone "
        f"from the following list: {tone_list}. "
        "Choose exactly one word from the list that best matches the tone. "
        "Reply with exactly one sentence in the format: "
        '"In the audio, the character\'s tone is [chosen_word]." '
        "Do NOT include any other text, explanation, or markdown."
    )


# ============================================================
# 4. 输出标准化（8 类情感映射）
# ============================================================
TONE_LABELS = {
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "surprise",
    "disgust",
}
TONE_MAP = {
    "happiness": "happy",
    "joyful": "happy",
    "joy": "happy",
    "enthusiastic": "happy",
    "cheerful": "happy",
    "sadness": "sad",
    "anger": "angry",
    "fear": "fearful",
    "frightened": "fearful",
    "scared": "fearful",
    "surprised": "surprise",
    "disgusted": "disgust",
}


def parse_description(raw_text: str) -> str:
    """清理模型输出，强制映射到 8 类情感"""
    if not raw_text or not isinstance(raw_text, str):
        return "No description generated."

    # 清理前缀
    raw_text = re.sub(
        r"^(Sure!|Okay|Certainly|Of course|Here is the description)[\.\s]*",
        "",
        raw_text,
        flags=re.I,
    ).strip()
    raw_text = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", raw_text).strip()

    # 提取 "tone is X" 中的情感词
    match = re.search(r"tone\s+is\s+(\w+)", raw_text, re.I)
    if match:
        word = match.group(1).lower().rstrip(".")
        word = TONE_MAP.get(word, word)
        if word not in TONE_LABELS:
            word = "neutral"
        return f"In the audio, the character's tone is {word}."

    # 降级：检查整个文本是否以 "In the audio" 开头
    if "tone" in raw_text.lower():
        return (
            raw_text
            if raw_text.startswith("In the audio")
            else "In the audio, " + raw_text[0].lower() + raw_text[1:]
        )
    return "No description generated."


# ============================================================
# 5. 断点续跑：只读取已处理 ID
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
def load_data(input_csv: str, audio_root: str, existing_ids: set):
    rows = []
    sep = "\t" if input_csv.endswith(".tsv") else ","
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            sample_id = row["Id"]
            if sample_id in existing_ids:
                continue
            audio_path = resolve_audio_path(sample_id, audio_root)
            if not audio_path or not os.path.exists(audio_path):
                print(f"⚠️ Audio not found for Id={sample_id}, skipping.")
                continue
            rows.append(
                {
                    "Id": sample_id,
                    "Text": row.get("Text", "").strip(),
                    "Label": row.get("Label", "Unknown").strip(),
                    "audio_path": audio_path,
                }
            )
    return rows


# ============================================================
# 7. Gemma-4 音频情感识别器
# ============================================================
class AudioEmotionRecognizer:
    def __init__(self, model_path: str):
        print("🚀 Initializing Gemma-4 audio emotion recognizer...")

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_path, dtype="auto", device_map="auto", low_cpu_mem_usage=True
        )
        self.model.eval()

        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        print(f"✅ Recognizer ready on device: {next(self.model.parameters()).device}")

    def recognize(self, audio_path: str, prompt: str):
        """单条音频情感识别，返回 (cleaned_description, raw_response)"""

        # 构建对话消息（Gemma-4 格式：音频在前，文本在后）
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # 编码输入（关闭思考模式）
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.model.device)

        input_len = inputs["input_ids"].shape[-1]

        # 生成（Gemma-4 官方推荐参数）
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                do_sample=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        # 解码
        raw_output = self.processor.decode(
            output_ids[0][input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

        description = parse_description(raw_output)
        return description, raw_output


# ============================================================
# 8. 主流程（追加式断点续跑）
# ============================================================
def main():
    print("🚀 Gemma-4 MOSI Audio Emotion Recognizer Starting...")
    print(
        f"🔧 Config: temp={TEMPERATURE}, top_p={TOP_P}, top_k={TOP_K}, max_tokens={MAX_NEW_TOKENS}"
    )

    # 加载已处理 ID
    existing_ids = load_existing_ids(OUTPUT_JSONL)
    print(f"✅ Already processed: {len(existing_ids)}")

    # 加载待处理数据
    rows = load_data(INPUT_CSV, AUDIO_ROOT, existing_ids)
    print(f"🆕 To process: {len(rows)}")
    if not rows:
        print("🎉 All samples already processed.")
        return

    # 初始化模型
    recognizer = AudioEmotionRecognizer(MODEL_PATH)
    prompt = build_audio_prompt()
    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)

    # 追加模式打开输出文件
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as out_f:
        for row in tqdm(rows, desc="Processing"):
            try:
                sample_id = row["Id"]
                text = row["Text"]
                label = row["Label"]
                audio_path = row["audio_path"]

                description, raw_response = recognizer.recognize(audio_path, prompt)

                result = {
                    "Id": sample_id,
                    "Original_Text": text,
                    "Ground_Truth_Label": label,
                    "Audio_Path": audio_path,
                    "Audio_Description": description,
                    "Raw_Response": raw_response,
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
                    print(f"\n⚠️ Error at Id={sample_id}: {e}")
                    import traceback

                    traceback.print_exc()
                    continue
            except Exception as e:
                print(f"\n⚠️ Error at Id={sample_id}: {e}")
                import traceback

                traceback.print_exc()
                continue

    print(f"✅ All results appended to: {OUTPUT_JSONL}")


# ============================================================
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB) | Gemma-4 audio emotion recognition")

    # 依赖检查
    for pkg in ["librosa", "soundfile"]:
        try:
            __import__(pkg)
        except ImportError:
            raise ImportError(
                f"❌ {pkg} not installed. Please: pip install {pkg} librosa soundfile"
            )

    main()
