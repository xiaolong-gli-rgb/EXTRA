#!/usr/bin/env python
"""
Gemma-4-E4B-it MOSEI 语义总结工具（1-shot 对话 Prompt + 断点续跑 + JSONL 输出）
输出格式: 每行一个 JSON 对象，包含 Summary 等字段
"""

import os
import re
from datetime import datetime

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoProcessor

# ================= 配置区域 =================
MODEL_PATH = "./models/gemma-4-E4B-it"
INPUT_FILE = "./datasets/mosei/all.tsv"
OUTPUT_JSONL = "./EXTRA_omni_exp/MOSEI/gemma_text_exp.jsonl"

MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.8
DISABLE_THINKING = True
# ===========================================


def load_model_and_processor(model_path: str):
    """加载 Gemma-4 模型和 Processor"""
    print(f"🔄 Loading model: {model_path} ...")
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        dtype="auto",  # 自动选择最佳精度
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()

    # 确保 pad_token 存在，若没有则用 eos_token
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    print(f"✅ Model loaded. Device: {next(model.parameters()).device}")
    return model, processor


def build_messages(text: str) -> list:
    """
    构建 1-shot 对话消息列表。
    system 中明确说明：第一个 user-assistant 对是示例，第二个 user 是真实任务。
    """
    system_instruction = (
        "You are an expert in sentiment analysis. "
        "The first user-assistant pair below is an EXAMPLE of the task. "
        "The second user message contains the ACTUAL text to analyze. "
        "For the actual text, output exactly one sentence in the format 'Summary: <your analysis>'. "
        "Do NOT include any extra text or explanation."
    )
    return [
        {"role": "system", "content": system_instruction},
        {
            "role": "user",
            "content": "Text: but to any of you who are i expect a thumbs up.",
        },
        {
            "role": "assistant",
            "content": "Summary: The statement expresses confidence in a shared understanding or experience.",
        },
        {"role": "user", "content": f"Text: {text}"},
    ]


def generate_response(
    model, processor, text: str, disable_thinking: bool = True
) -> str:
    """使用 1-shot messages 生成回复"""
    messages = build_messages(text)

    # 应用聊天模板，关闭思考
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=not disable_thinking,  # 注意参数是 enable_thinking
    ).to(model.device)

    input_len = inputs["input_ids"].shape[-1]

    # 生成参数（与原 Qwen 脚本基本一致，适配 Gemma 采样方式）
    generate_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": 20,
        "do_sample": True,
        "repetition_penalty": 1.0,
        "pad_token_id": processor.tokenizer.pad_token_id,
        "eos_token_id": processor.tokenizer.eos_token_id,
    }

    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)

    generated_text = processor.decode(outputs[0][input_len:], skip_special_tokens=True)
    return generated_text.strip()


def parse_response(response: str, original_text: str) -> dict:
    result = {"text": original_text, "summary": "", "raw_response": response}

    # 清理可能出现的 <think>...</think> 块
    cleaned = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL).strip()

    lines = cleaned.split("\n")
    summary_candidate = ""
    for line in lines:
        line_stripped = line.strip()
        # 忽略思考过程、草案编号、带星号草案的行
        if re.match(
            r"^(\*|\d+\.?\s*?\*?\*?Draft|Thinking Process:)", line_stripped, re.I
        ):
            continue
        # 找到 Summary: 就记录下来，取最后一个
        if re.match(r"^Summary:\s*", line_stripped, re.I):
            summary_candidate = re.sub(
                r"^Summary:\s*", "", line_stripped, flags=re.I
            ).strip()
    if summary_candidate:
        result["summary"] = summary_candidate
    else:
        # 降级：取整个响应中最后一个非空行
        for line in reversed(lines):
            if line.strip():
                result["summary"] = line.strip()
                break
    return result


def process_data(input_path: str, output_path: str, model, processor):
    """主处理函数（支持 JSONL 断点续跑）"""
    if not os.path.exists(input_path):
        print(f"❌ Input file not found: {input_path}")
        return

    sep = "\t" if input_path.endswith(".tsv") else ","
    df = pd.read_csv(input_path, sep=sep, dtype={"Id": str}, on_bad_lines="skip")
    print(f"📊 Loaded {len(df)} samples from {input_path}")

    # 读取已存在的 JSONL 结果（断点续跑）
    processed_ids = set()
    results = []
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        try:
            existing_df = pd.read_json(output_path, lines=True, dtype={"Id": str})
            if "Id" in existing_df.columns:
                processed_ids = set(existing_df["Id"].dropna().unique())
                results = existing_df.to_dict("records")
                print(
                    f"🔄 Found existing output with {len(processed_ids)} processed samples. Resuming..."
                )
            else:
                print("⚠️ Existing output file missing 'Id' column. Will overwrite.")
        except Exception as e:
            print(f"⚠️ Failed to read existing output: {e}. Starting fresh.")

    df_to_process = df[~df["Id"].isin(processed_ids)].copy()
    skipped_count = len(processed_ids)
    remaining_count = len(df_to_process)
    print(f"⏭️ Skipped {skipped_count} already processed. Remaining: {remaining_count}")

    if remaining_count == 0:
        print("✅ All samples already processed. Nothing to do.")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    for _, row in tqdm(
        df_to_process.iterrows(), total=remaining_count, desc="Processing"
    ):
        try:
            text = str(row["Text"]).strip()
            label = str(row.get("Label", "Unknown")).strip()
            sample_id = row["Id"]

            if not text or text.lower() in ["nan", "none", ""]:
                continue

            response = generate_response(
                model, processor, text, disable_thinking=DISABLE_THINKING
            )
            parsed = parse_response(response, text)

            results.append(
                {
                    "Id": sample_id,
                    "Original_Text": text,
                    "Ground_Truth_Label": label,
                    "Text": parsed["text"],
                    "Summary": parsed["summary"],
                    "Raw_Response": parsed["raw_response"],
                    "Timestamp": datetime.now().isoformat(),
                }
            )

            # 每 5 条保存一次（可按需调整频率）
            if len(results) % 5 == 0:
                pd.DataFrame(results).to_json(
                    output_path, orient="records", lines=True, force_ascii=False
                )

        except Exception as e:
            print(f"\n⚠️ Error at Id={row.get('Id', '?')}: {e}")
            continue

    # 最终保存
    if results:
        pd.DataFrame(results).to_json(
            output_path, orient="records", lines=True, force_ascii=False
        )
        print(f"✅ Results saved to: {output_path} (Total: {len(results)})")
    else:
        print("❌ No new results generated")


def main():
    print("🚀 Gemma-4 MOSI Analyzer Starting...")
    print(
        f"🔧 Config: disable_thinking={DISABLE_THINKING}, temp={TEMPERATURE}, top_p={TOP_P}"
    )

    model, processor = load_model_and_processor(MODEL_PATH)
    process_data(INPUT_FILE, OUTPUT_JSONL, model, processor)
    print("🎉 Done!")


if __name__ == "__main__":
    main()
