# train_qlora.py
# Finetune Qwen/Qwen3-4B with QLoRA
# Tokenization is EXACTLY aligned with ppl.py::perplexity()

import os
import json
import argparse
from typing import Dict, List

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from utils import get_prompt, get_bnb_config  # provided by HW2
# 直接沿用你現有的 ppl.py（不要改 ppl.py）
from ppl import perplexity

# ---------------------------
# Collator (pad labels safely)
# ---------------------------

class DataCollatorForCausalLMWithPadding:
    def __init__(self, tokenizer, pad_to_multiple_of: int | None = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        labels_list = [f.pop("labels") for f in features]
        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        max_len = batch["input_ids"].size(1)
        padded_labels = []
        for lbl in labels_list:
            if isinstance(lbl, torch.Tensor):
                lbl = lbl.tolist()
            if len(lbl) > max_len:
                lbl = lbl[:max_len]
            pad_len = max_len - len(lbl)
            padded = torch.tensor(lbl + [-100] * pad_len, dtype=torch.long)
            padded_labels.append(padded)
        batch["labels"] = torch.stack(padded_labels, dim=0)
        return batch


# ---------------------------
# Utilities
# ---------------------------

def read_json_as_hf_dataset(json_path: str):
    """
    Expect a JSON list. Each item: { "instruction": str, "output": str }
    """
    ds = load_dataset(
        "json",
        data_files={"train": json_path},
        field=None,
        split="train",
    )
    if not {"instruction", "output"}.issubset(ds.column_names):
        data = json.load(open(json_path, "r", encoding="utf-8"))
        instr = [ex["instruction"] for ex in data]
        outs = [ex["output"] for ex in data]
        ds = ds.map(
            lambda _, i: {"instruction": instr[i], "output": outs[i]},
            with_indices=True,
        )
    return ds


def add_template_and_mask_like_ppl(tokenizer, cutoff_len: int):
    """
    EXACTLY mirror ppl.py tokenization:
      input_ids = [BOS] + instr_ids + out_ids + [EOS]
      attention_mask = 1 * len(input_ids)
      labels = input_ids with instruction part masked to -100
      THEN truncate all to cutoff_len
    """
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id

    def _preprocess(example: Dict[str, str]):
        instr_text = get_prompt(example["instruction"])
        out_text = example["output"]
        instr_ids = tokenizer(instr_text, add_special_tokens=False)["input_ids"]
        out_ids = tokenizer(out_text, add_special_tokens=False)["input_ids"]

        instruction_input_ids = ([bos_id] if bos_id is not None else []) + instr_ids
        output_input_ids = out_ids + ([eos_id] if eos_id is not None else [])
        full_ids = instruction_input_ids + output_input_ids
        full_attn = [1] * len(full_ids)

        prompt_len = len(instruction_input_ids)
        if len(full_ids) > cutoff_len:
            full_ids = full_ids[:cutoff_len]
            full_attn = full_attn[:cutoff_len]
            prompt_len = min(prompt_len, len(full_ids))

        labels = full_ids[:]
        for i in range(prompt_len):
            labels[i] = -100

        return {
            "input_ids": full_ids,
            "attention_mask": full_attn,
            "labels": labels,
        }

    return _preprocess


def find_qwen_target_modules(model) -> List[str]:
    """
    Robust detector for Qwen/Qwen2/Qwen3.
    """
    import torch.nn as nn
    preferred = ["q_proj", "k_proj", "v_proj", "o_proj",
                 "gate_proj", "up_proj", "down_proj",
                 "W_pack", "w1", "w2", "w3"]

    leaf_linear_lastnames = set()
    all_lastnames = set()
    for full_name, module in model.named_modules():
        last = full_name.split(".")[-1]
        all_lastnames.add(last)
        if isinstance(module, nn.Linear):
            leaf_linear_lastnames.add(last)

    hits = [name for name in preferred if name in all_lastnames]
    if hits:
        return hits
    if leaf_linear_lastnames:
        return sorted(leaf_linear_lastnames)
    return preferred


# ---------------------------
# PPL-at-epoch-end Callback
# ---------------------------

class PPLCallback(TrainerCallback):
    """
    每個 epoch 結束：
      1) 用 ppl.py 的 perplexity() 計算 mean PPL（與評分一致）
      2) 追加到 <output_dir>/ppl_history.csv
      3) 若創新低 → 覆寫 <output_dir>/best_adapter_checkpoint/
                     並更新 <output_dir>/best_ppl.json
    """
    def __init__(self, eval_data, tokenizer, output_dir, max_length=2048):
        self.eval_data = eval_data
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.max_length = max_length
        self.best_ppl = float("inf")
        self.csv_path = os.path.join(output_dir, "ppl_history.csv")
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", encoding="utf-8") as f:
                f.write("epoch,global_step,mean_ppl\n")

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.eval_data is None:
            return
        model = kwargs["model"]
        model.eval()
        res = perplexity(model, self.tokenizer, self.eval_data, max_length=self.max_length)
        mean_ppl = float(res["mean_perplexity"])

        with open(self.csv_path, "a", encoding="utf-8") as f:
            f.write(f"{state.epoch},{state.global_step},{mean_ppl}\n")

        if mean_ppl < self.best_ppl:
            self.best_ppl = mean_ppl
            best_dir = os.path.join(self.output_dir, "best_adapter_checkpoint")
            os.makedirs(best_dir, exist_ok=True)
            model.save_pretrained(best_dir)
            with open(os.path.join(self.output_dir, "best_ppl.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"epoch": state.epoch, "global_step": state.global_step, "mean_ppl": mean_ppl},
                    f, indent=2, ensure_ascii=False
                )
            print(f"[PPLCallback] New BEST PPL={mean_ppl:.4f} at epoch={state.epoch}, step={state.global_step}. Saved to {best_dir}")
        model.train()


# ---------------------------
# Main
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs_qwen3_qlora")
    parser.add_argument("--cutoff_len", type=int, default=2048)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--logging_steps", type=int, default=25)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from", type=str, default=None)

    # 新增：每個 epoch 用 ppl.py 評估
    parser.add_argument("--eval_json", type=str, default=None,
                        help="Path to eval json (e.g., ./data/public_test.json). If unset, skip epoch-end PPL.")
    parser.add_argument("--eval_max_length", type=int, default=2048,
                        help="Max length for ppl.py perplexity (keep 2048 to match grading).")
    # 新增：如果你想完全不產生 step-level checkpoint
    parser.add_argument("--disable_step_checkpoints", action="store_true",
                        help="If set, avoid saving step-level checkpoints (Papaya style: only keep BEST).")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    # Model 4-bit
    bnb_config = get_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA
    target_modules = find_qwen_target_modules(model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Dataset
    ds = read_json_as_hf_dataset(args.train_json)
    preprocess_fn = add_template_and_mask_like_ppl(tokenizer, args.cutoff_len)
    ds_tok = ds.map(preprocess_fn, remove_columns=ds.column_names, desc="Tokenizing")

    data_collator = DataCollatorForCausalLMWithPadding(tokenizer, pad_to_multiple_of=8)

    # Training args
    # 若選擇 Papaya 風格，只保留 BEST，就把 step-level ckpt 關掉
    save_steps = args.save_steps
    save_total_limit = args.save_total_limit
    if args.disable_step_checkpoints:
        save_steps = 10_000_000  # 基本不會觸發
        save_total_limit = 1

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        do_train=True,
        do_eval=False,                 # 不開 eval loop（我們用 ppl.py 評估）
        optim="adamw_torch",
        ddp_find_unused_parameters=False,
        report_to=[],
        seed=args.seed,
    )
    model.config.use_cache = False

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # 掛上 PPL callback（若有指定 eval_json）
    if args.eval_json:
        with open(args.eval_json, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        trainer.add_callback(PPLCallback(
            eval_data=eval_data,
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            max_length=args.eval_max_length,
        ))

    # 訓練（可續訓）
    trainer.train(resume_from_checkpoint=args.resume_from) if args.resume_from else trainer.train()

    # 最後仍輸出一份當前（最後一輪）的 adapter，給需要固定名稱時使用
    adapter_dir = os.path.join(args.output_dir, "adapter_checkpoint")
    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("\nDone!")
    print("  Final adapter:", adapter_dir)
    best_dir = os.path.join(args.output_dir, "best_adapter_checkpoint")
    if os.path.isdir(best_dir):
        print("  Best adapter:", best_dir, "(picked by ppl)")
    else:
        print("  Best adapter: <not created, no --eval_json>")

if __name__ == "__main__":
    main()