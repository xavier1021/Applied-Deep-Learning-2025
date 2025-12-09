#!/usr/bin/env python3
import json
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
from utils import get_prompt

def build_prompt(tokenizer, instruction: str):
    """
    若 tokenizer 支援 chat_template，使用它；
    否則直接回傳原 instruction。
    """
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": instruction}]
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return instruction

@torch.no_grad()
def generate_outputs(model, tokenizer, data, max_new_tokens=256):
    results = []
    for sample in tqdm(data, desc="Generating"):
        #prompt = build_prompt(tokenizer, sample["instruction"])
        prompt = get_prompt(sample['instruction'])

        ids = torch.tensor([int(tokenizer.bos_token_id)] + tokenizer(prompt, add_special_tokens=False)['input_ids'], dtype=int).unsqueeze(0).to(model.device)
        attn_masks = torch.ones_like(ids).to(model.device)
        inputs = {"input_ids": ids, "attention_mask": attn_masks}

        #inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        text = tokenizer.decode(outputs[0][len(ids[0]):], skip_special_tokens=True)

        # 嘗試去除 prompt 殘留（防 prompt 回出現）
        if text.startswith(prompt):
            text = text[len(prompt):]

        text = text.strip()

        results.append({
            "id": sample["id"],
            "output": text
        })
        #print(text)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--peft_path", type=str, required=False, default=None)
    parser.add_argument("--test_data_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="predictions.json")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    print(f"Loading model from {args.base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    tokenizer.bos_token_id = tokenizer.eos_token_id

    if args.peft_path:
        print(f"Loading LoRA adapter from {args.peft_path}")
        model = PeftModel.from_pretrained(model, args.peft_path)

    model.eval()

    with open(args.test_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = generate_outputs(model, tokenizer, data, max_new_tokens=args.max_new_tokens)

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Done! Predictions saved to {args.output_path}")