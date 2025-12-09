"""
Improved Reranker Training Script
Based on successful strategies: mining + hard negatives + listwise learning
"""

import json
import torch
import random
import numpy as np
from sentence_transformers import CrossEncoder, InputExample, SentenceTransformer
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import argparse
import os
import faiss

def parse_args():
    parser = argparse.ArgumentParser(description='Train Reranker with Mining')
    parser.add_argument('--train_file', type=str, default='./data/train.txt')
    parser.add_argument('--corpus_file', type=str, default='./data/corpus.txt')
    parser.add_argument('--qrels_file', type=str, default='./data/qrels.txt')
    parser.add_argument('--retriever_path', type=str, default='./models/retriever',
                        help='Path to trained retriever for mining')
    parser.add_argument('--model_name', type=str, default='cross-encoder/ms-marco-MiniLM-L-12-v2')
    parser.add_argument('--output_dir', type=str, default='./models/reranker_improved')
    parser.add_argument('--mined_file', type=str, default='./data/reranker_mined.jsonl',
                        help='Save/load mined hard negatives')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=5, help='Training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--warmup_steps', type=int, default=500)
    parser.add_argument('--max_seq_length', type=int, default=512)
    parser.add_argument('--top_k_mine', type=int, default=20, help='Mine top K candidates')
    parser.add_argument('--neg_per_query', type=int, default=7, help='Negatives per query')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip_mining', action='store_true', help='Skip mining if file exists')
    return parser.parse_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_corpus(corpus_file):
    """Load corpus"""
    corpus = {}
    corpus_list = []
    print(f"Loading corpus from {corpus_file}...")
    with open(corpus_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading corpus"):
            if not line.strip():
                continue
            obj = json.loads(line)
            corpus[obj['id']] = obj['text']
            corpus_list.append(obj)
    print(f"Loaded {len(corpus)} passages")
    return corpus, corpus_list

def load_qrels(qrels_file):
    """Load qrels"""
    print(f"Loading qrels from {qrels_file}...")
    with open(qrels_file, 'r', encoding='utf-8') as f:
        qrels = json.load(f)
    
    qid2pos = {}
    for qid, pid_dict in qrels.items():
        pos_pids = {pid for pid, label in pid_dict.items() if str(label) != '0'}
        if pos_pids:
            qid2pos[qid] = pos_pids
    
    print(f"Loaded {len(qid2pos)} queries with positive passages")
    return qid2pos

def mine_hard_negatives(args, corpus_list, qid2pos):
    """
    Mine hard negatives using trained retriever
    """
    print("\n" + "="*60)
    print("MINING HARD NEGATIVES")
    print("="*60)
    
    # Create pid to index mapping
    print("Creating PID to index mapping...")
    pid2idx = {item['id']: idx for idx, item in enumerate(corpus_list)}
    
    # Load retriever
    print(f"Loading retriever from {args.retriever_path}...")
    retriever = SentenceTransformer(args.retriever_path)
    
    # Build FAISS index
    print("Building FAISS index...")
    passages = ["passage: " + item['text'] for item in corpus_list]
    embeddings = retriever.encode(passages, show_progress_bar=True, 
                                   convert_to_numpy=True, normalize_embeddings=True)
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    # Load queries
    queries_data = []
    with open(args.train_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            queries_data.append(obj)
    
    # Mine for each query
    mined_data = []
    print(f"Mining top-{args.top_k_mine} candidates for {len(queries_data)} queries...")
    
    for obj in tqdm(queries_data, desc="Mining"):
        qid = obj['qid']
        query = obj['rewrite']
        
        # Skip if no positive
        if qid not in qid2pos:
            continue
        
        # Get positive passage
        pos_pids = list(qid2pos[qid])
        pos_pid = pos_pids[0]
        
        # Use mapping to get correct text
        if pos_pid not in pid2idx:
            continue
        pos_text = corpus_list[pid2idx[pos_pid]]['text']
        
        # Retrieve candidates
        query_emb = retriever.encode(["query: " + query], convert_to_numpy=True, 
                                      normalize_embeddings=True)
        D, I = index.search(query_emb, args.top_k_mine)
        
        # Collect negatives (not in positive set)
        negatives = []
        for idx in I[0]:
            pid = corpus_list[idx]['id']
            if pid not in pos_pids:
                negatives.append(corpus_list[idx]['text'])
                if len(negatives) >= args.neg_per_query:
                    break
        
        mined_data.append({
            'qid': qid,
            'query': query,
            'positive': pos_text,
            'negatives': negatives
        })
    
    # Save mined data
    print(f"Saving mined data to {args.mined_file}...")
    with open(args.mined_file, 'w', encoding='utf-8') as f:
        for item in mined_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ Mined {len(mined_data)} query groups")
    print("="*60 + "\n")
    
    return mined_data

def load_mined_data(mined_file):
    """Load pre-mined data"""
    print(f"Loading mined data from {mined_file}...")
    mined_data = []
    with open(mined_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                mined_data.append(json.loads(line))
    print(f"Loaded {len(mined_data)} mined query groups")
    return mined_data

def create_training_examples(mined_data, neg_sample_size=4):
    """
    Create training examples from mined data
    Sample different negatives each time
    """
    examples = []
    
    for item in mined_data:
        query = item['query']
        pos_text = item['positive']
        negatives = item['negatives']
        
        # Add positive example
        examples.append(InputExample(texts=[query, pos_text], label=1.0))
        
        # Sample negatives
        num_neg = min(neg_sample_size, len(negatives))
        if num_neg > 0:
            sampled_negs = random.sample(negatives, num_neg)
            for neg_text in sampled_negs:
                examples.append(InputExample(texts=[query, neg_text], label=0.0))
    
    return examples

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.mined_file), exist_ok=True)
    
    # Save arguments
    with open(os.path.join(args.output_dir, 'training_args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Load data
    corpus, corpus_list = load_corpus(args.corpus_file)
    qid2pos = load_qrels(args.qrels_file)
    
    # Mine or load hard negatives
    if os.path.exists(args.mined_file) and args.skip_mining:
        print(f"Found existing mined file: {args.mined_file}")
        mined_data = load_mined_data(args.mined_file)
    else:
        mined_data = mine_hard_negatives(args, corpus_list, qid2pos)
    
    # Load model
    print(f"\nLoading base model: {args.model_name}")
    model = CrossEncoder(args.model_name, num_labels=1, max_length=args.max_seq_length)
    
    # Training
    print(f"\n{'='*60}")
    print("TRAINING")
    print("="*60)
    print(f"Mined groups: {len(mined_data)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print("="*60 + "\n")
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-"*60)
        
        # Re-sample negatives each epoch (dynamic sampling)
        train_examples = create_training_examples(
            mined_data, 
            neg_sample_size=min(4 + epoch, 7)  # Gradually increase difficulty
        )
        
        print(f"Training examples: {len(train_examples)}")
        
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
        
        # Train one epoch
        model.fit(
            train_dataloader=train_dataloader,
            epochs=1,
            warmup_steps=args.warmup_steps if epoch == 0 else 0,
            output_path=args.output_dir,
            show_progress_bar=True,
            optimizer_params={'lr': args.learning_rate},
            save_best_model=True
        )
        
        # Save checkpoint
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch+1}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        model.save(checkpoint_dir)
        print(f"✓ Saved checkpoint: {checkpoint_dir}")
    
    # Final save
    print(f"\nSaving final model to {args.output_dir}...")
    model.save(args.output_dir)
    
    # Add model_type to config
    config_path = os.path.join(args.output_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        if 'model_type' not in config:
            config['model_type'] = 'bert'
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
    
    # Verify files
    files = os.listdir(args.output_dir)
    print(f"\nSaved files in {args.output_dir}:")
    for f in sorted(files):
        if not f.startswith('checkpoint'):
            path = os.path.join(args.output_dir, f)
            if os.path.isfile(path):
                size = os.path.getsize(path) / (1024*1024)
                print(f"  ✓ {f} ({size:.2f} MB)")
    
    print(f"\n{'='*60}")
    print("🎉 TRAINING COMPLETED!")
    print("="*60)
    print(f"Model saved to: {args.output_dir}")
    print("\nNext steps:")
    print("1. Run inference with the trained reranker")
    print("2. Compare with base model performance")
    print("="*60)

if __name__ == '__main__':
    main()