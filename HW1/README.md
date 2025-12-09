
# HW1 — 作業邏輯說明（Multiple-choice + Question-answering）

作者：`詹育晟`（`r14946004`）

此作業包含兩個主要任務：Multiple-choice（選擇題）與 Question-answering（問答），並提供 end-to-end 的前處理、訓練與推論流程。下面以「資料流與模型決策邏輯」為主，說明每個步驟的目的與實作要點。

1) 資料流程（Data flow）
- 輸入：原始資料通常包含 `context.json`（背景知識）、`test.json`（待測題目）或原始比賽資料集。
- 前處理：`Preprocess/preprocess.py` 負責把原始格式轉換成兩個子任務需要的格式（multiple-choice 的選項結構、QA 的 context+question 與答案 span 或文字）。前處理會輸出 `preprocessed_data` 供訓練使用。

2) 模型與訓練邏輯
- Multiple-choice：使用分類式的 fine-tune（範例使用 `hfl/chinese-macbert-large`），把每個選項與題目一起輸入模型，模型輸出每個選項的 logits，使用交叉熵進行優化。訓練時會以小 batch 並配合 gradient accumulation 以模擬較大的 batch size。
- Question-answering：採用 span/extractive 或生成式的 fine-tune（範例使用 macbert 進行 span-prediction），輸入為 (context, question)，模型學習預測答案的起訖位置或直接產生答案字串。
- End-to-end：若需要把兩個子任務串接（例如先用 multiple-choice 選出候選，再用 QA 精煉），會在 `End2End` 下有相關腳本，邏輯是先做候選過濾再做細節抽取。

3) 推論邏輯
- `run.sh` 會先呼叫前處理（保證輸入格式），接著對 MC 與 QA 分別執行各自的推論腳本，最後把結果整合成 `prediction.csv`。
- 推論時常見的處理：長序列截斷（`max_seq_length=512`）、答案長度上限（`max_answer_length`）、以及對模型輸出後處理（例如去除 prompt 重複、選項格式化）。

4) 實作與注意事項
- 模型與檔案路徑：訓練/推論腳本預期在 `Models/...` 或 `Results/...` 下有模型權重，執行 `download.sh` 以建立這些預訓練檔案。
- 計算資源：`max_seq_length=512` 與大型模型（macbert-large）會消耗顯存，需調整 `per_device_train_batch_size` 與 `gradient_accumulation_steps` 以符合 GPU 記憶體。
- 輸入參數驗證：`run.sh` 在呼叫 `preprocess.py` 時會傳入參數，請確認參數順序與 `preprocess.py` 定義一致，避免意外把同一個路徑傳入兩次。

5) 總結
- 作業主要邏輯是：標準化資料 -> 針對每個子任務建立訓練資料 -> fine-tune 各自模型 -> 在推論階段載入模型並分別做預測 -> 整合輸出。理解每個步驟的資料格式與模型輸入是成功執行的關鍵。

欲我把 README 翻成英文版或補上更細的參數說明嗎？
