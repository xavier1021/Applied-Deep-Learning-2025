# ADL-114-1 — Homework Collection

**Student:** `詹育晟`  
**Student ID:** `r14946004`

這個倉庫包含課程作業 HW1、HW2、HW3 的程式與說明。下面為每個作業的重點摘要、環境需求、訓練與推論的快速指令，以及常見注意事項。

**HW1 — Multiple-Choice & Question-Answering**
- **Purpose:** 兩個子任務（multiple-choice、question-answering）與 end-to-end 流程：資料前處理、訓練、推論。
- **重要檔案:** `HW1/README.md`, `HW1/preprocess.sh`, `HW1/train.sh`, `HW1/run.sh`, `HW1/Preprocess/preprocess.py`, `HW1/Multiple-choice/run_mc_no_trainer.py`, `HW1/Question-answering/run_qa_no_trainer.py`
- **環境:** 建議使用 Conda，Python 3.9；安裝依賴：`pip install -r HW1/requirements.txt`。
- **快速執行 (範例):**
```zsh
conda create -n hw1 python=3.9 -y
conda activate hw1
pip install -r HW1/requirements.txt
bash HW1/download.sh
bash HW1/preprocess.sh /path/to/ntuadl2023hw1
bash HW1/train.sh
# 推論
bash HW1/run.sh /path/to/context.json /path/to/test.json /path/to/prediction.csv
```
- **Notes:** `train.sh` 預設使用 `hfl/chinese-macbert-large`。`run.sh` 會呼叫 preprocess 與兩個 `run_*_no_trainer.py` 做預測；注意 `run.sh` 中對 preprocess 的參數傳遞（有一處可能重複傳入同一參數），以及 `Models/...` 路徑是否由 `download.sh` 正確建立。

**HW2 — LoRA / PEFT 微調大型 causal LM (Qwen 範例)**
- **Purpose:** 在大型 causal LM（範例為 `Qwen/Qwen3-4B`）上使用 LoRA/PEFT 微調，並提供推論腳本輸出 JSON 結果。
- **重要檔案:** `HW2/README.md`, `HW2/run.sh`, `HW2/code/train_lora.py`, `HW2/code/run.py`, `HW2/code/ppl.py`, `HW2/code/utils.py`
- **環境:** 建議 Conda、Python 3.11；安裝依賴：`pip install -r HW2/requirements.txt`。
- **快速執行 (範例):**
```zsh
conda create -n lora-py311 python=3.11 -y
conda activate lora-py311
pip install -r HW2/requirements.txt
# 訓練 (範例參數)
python3 HW2/code/train_lora.py \
  --base_model_path Qwen/Qwen3-4B \
  --train_json ./data/train.json \
  --output_dir ./outputs_qwen3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --epochs 5 \
  --learning_rate 8e-5 \
  --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
  --cutoff_len 2048

# 推論 (範例)
python3 HW2/code/run.py --base_model_path Qwen/Qwen3-4B \
  --peft_path ./outputs_qwen3_lora_pm439/adapter_checkpoint \
  --test_data_path ./data/public_test.json \
  --output_path ./predictions.json
```
- **Notes / Pitfalls:** 大型模型需要大量 GPU 記憶體；`run.py` 使用 `torch_dtype=torch.bfloat16` 與 `device_map="cuda:0"`，視硬體調整（可改 `device_map='auto'` 或採用 8bit 載入、分布式/accelerate 設定）。`run.py` 用 `peft.PeftModel` 載入 adapter，確保 `peft_path` 指向正確 checkpoint。

**HW3 — Retrieval (Retriever + Reranker)**
- **Purpose:** 建立檢索系統：先 train bi-encoder retriever，再 mine hard negatives、train cross-encoder reranker，提供 batch inference 與評測（Recall/MRR/bi-encoder cosine）。
- **重要檔案:** `HW3/README.md`, `HW3/code/train_retriever.py`, `HW3/code/train_reranker_improved.py`, `HW3/code/inference_batch.py`
- **環境:** 安裝依賴：`pip install -r HW3/requirements.txt`。
- **快速執行 (範例):**
```zsh
pip install -r HW3/requirements.txt
bash HW3/download.sh

# Train retriever
python HW3/code/train_retriever.py \
  --train_file ./data/train.txt --corpus_file ./data/corpus.txt --qrels_file ./data/qrels.txt \
  --output_dir ./models/retriever --batch_size 128 --epochs 4 --learning_rate 2e-5

# Mine & train reranker
python HW3/code/train_reranker_improved.py \
  --train_file ./data/train.txt --corpus_file ./data/corpus.txt --qrels_file ./data/qrels.txt \
  --retriever_path ./models/retriever --output_dir ./models/reranker_improved

# Inference example
python HW3/inference_batch.py \
  --retriever_model_path ./models/retriever \
  --reranker_model_path ./models/reranker_improved/checkpoint-epoch-3 \
  --test_data_path ./data/test_open.txt \
  --result_file_name result.json
```
- **Notes:** Retriever 使用 `sentence_transformers` 與 `MultipleNegativesRankingLoss`；Reranker 使用 `CrossEncoder`，並透過 retriever 與 FAISS 做 mining。確保 `corpus`, `train`, `qrels` 格式符合程式預期（JSON-lines / qrels json）。FAISS 與大尺寸 embedding 可能需要足夠記憶體。

**共通注意事項（建議）**
- **GPU:** 大模型與批次訓練需 GPU；根據可用 VRAM 調整 `per_device_train_batch_size` 與 `gradient_accumulation_steps`。
- **Conda env:** 為每個 HW 建立獨立 env 以避免套件衝突（HW1: py3.9, HW2: py3.11）。
- **Paths:** 多個腳本依賴 `download.sh` 建立特定路徑（如 `Models/...`, `models/...`），執行前請確認檔案位置。
- **Data format:** 請參考各 `README.md` 中的範例資料格式，確保 `train.json`, `public_test.json`, `corpus.txt`, `qrels.txt` 等格式正確。

**快速疑難排查**
- 如果模型無法載入或 OOM：降低 batch size / 使用 gradient accumulation / 使用 `device_map='auto'` 或採用 bitsandbytes 8-bit 載入。
- 如果推論結果包含 prompt 重複：檢查 `run.py` 中 prompt 與 decode 的處理（範例中嘗試移除 prompt 前綴）。
- 如果發現 missing files：執行各 HW 的 `download.sh` 並檢查輸出路徑。

---

想要我接下來執行哪一步？我可以：
- 幫你在本機嘗試跑某個作業的 preprocess 或推論（需你提供資料路徑或允許我在現有環境執行）。
- 或是把這個 `README.md` commit 成一個 git commit（需要你允許我執行 git 命令）。

若要我先執行某個作業，請告訴我想跑的 HW（1/2/3）與要使用的命令/資料路徑。

