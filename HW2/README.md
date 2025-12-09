
# HW2 — 作業邏輯說明（LoRA/PEFT 微調大型 causal LM）

作者：`詹育晟`（`r14946004`）

此作業的核心是「在大型 causal 語言模型上採用 PEFT（LoRA）進行參數高效微調」，重點說明如下：

1) 設計思想（Why LoRA）
- 大型模型 (e.g., Qwen/Qwen3-4B) 完整微調會消耗大量顯存與時間。LoRA 的想法是凍結基礎模型權重，只學習少量低秩矩陣（adapter），達到類似微調效果但顯存與存儲成本低很多。

2) 資料與前處理（Data flow）
- 輸入：指令/樣例格式的訓練資料（`train.json`），每筆包含 prompt/instruction 與 target。
- 前處理：把原始 instruction 轉成模型輸入的 prompt（`utils.get_prompt`），並以 tokenizer 編碼；在訓練時對輸入/輸出長度做截斷（`cutoff_len`）以控制 context 長度。

3) 訓練邏輯（Training loop）
- 基礎模型載入後（通常以半精度/混合精度），透過 PEFT 建立 LoRA adapter 並只更新 adapter 的參數。
- 使用梯度累積（`gradient_accumulation_steps`）與小 batch size 來模擬大 batch，並採用 warmup 與學習率 schedule。

4) 推論邏輯（Inference）
- 載入 base model，然後用 `PeftModel.from_pretrained` 把 LoRA adapter 疊上去：此時模型為 base+adapter 的組合，生成時行為反映 adapter 的更新。
- 生成時需注意 prompt 格式（`get_prompt`）與 decode 後可能含有 prompt 的殘留，範例程式有嘗試移除 prompt 頭的策略。

5) 實務注意事項
- 計算資源：在單 GPU 上直接載入大型模型可能 OOM；常見做法有 `device_map='auto'`、使用 bitsandbytes 8-bit 加速器、或使用 multi-GPU/accelerate 配置。
- 儲存：LoRA adapter 比全模型小得多，只需要儲存 adapter checkpoint（`peft_path`）。
- Prompt 與 tokenization 對結果影響大，請保持訓練與推論使用相同的 prompt-builder。

6) 總結
- 邏輯上分為：prompt 範式化 -> 使用 PEFT/LoRA 在 adapter 上微調 -> 儲存 adapter -> 載入 base model 並套用 adapter 進行生成推論。瞭解這個流水線能幫你在有限資源下微調大模型並做推論。

如需，我可以：把 README 補上訓練/推論的最佳化建議（例如 bitsandbytes 範例）、或幫你產生一份更具體的 `train_lora.py` 說明與命令。
