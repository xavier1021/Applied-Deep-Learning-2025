**Student ID:** r14946004  
**Name:** 詹育晟

---

##  Quick Start

### 1. Download Models

```bash
bash download.sh
```

This will download:
- Retriever model 
- Reranker model 


### 2. Run Inference

```bash
python inference_batch.py \
    --retriever_model_path ./models/retriever \
    --reranker_model_path ./models/reranker_improved/checkpoint-epoch-3 \
    --test_data_path ./data/test_open.txt \
    --result_file_name result.json
```


### 3. Check Results

```bash
cat results/result.json
```

Expected output:
```json
{
  "recall@10": 0.8154,
  "mrr@10": 0.7257,
  "Bi-Encoder_CosSim": 0.3504
}
```


## Training (Optional - for reproduction)

### Train Retriever

```bash
python code/train_retriever.py \
    --train_file ./data/train.txt \
    --corpus_file ./data/corpus.txt \
    --qrels_file ./data/qrels.txt \
    --output_dir ./models/retriever \
    --batch_size 128 \
    --epochs 4 \
    --learning_rate 2e-5
```


### Train Reranker

```bash
python code/train_reranker_improved.py \
    --train_file ./data/train.txt \
    --corpus_file ./data/corpus.txt \
    --qrels_file ./data/qrels.txt \
    --retriever_path ./models/retriever \
    --output_dir ./models/reranker_improved \
    --epochs 5 \
    --learning_rate 1e-5 \
    --batch_size 8
```

## Environment Setup

### Requirements

```bash
pip install -r requirements.txt
```



