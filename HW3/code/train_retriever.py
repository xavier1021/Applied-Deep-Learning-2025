"""
Retriever Training Script
Train a bi-encoder model for dense passage retrieval using contrastive learning.
"""

import json
import torch
import random
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser(description='Train Retriever Model')
    parser.add_argument('--train_file', type=str, default='./data/train.txt', help='Path to training data')
    parser.add_argument('--corpus_file', type=str, default='./data/corpus.txt', help='Path to corpus')
    parser.add_argument('--qrels_file', type=str, default='./data/qrels.txt', help='Path to qrels')
    parser.add_argument('--model_name', type=str, default='intfloat/multilingual-e5-small', 
                        help='Base model to fine-tune')
    parser.add_argument('--output_dir', type=str, default='./models/retriever', 
                        help='Output directory for trained model')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--warmup_steps', type=int, default=1000, help='Warmup steps')
    parser.add_argument('--max_seq_length', type=int, default=256, help='Maximum sequence length')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--neg_samples', type=int, default=4, 
                        help='Number of negative samples per positive')
    parser.add_argument('--use_hard_negatives', action='store_true', 
                        help='Use hard negatives from evidences')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    return parser.parse_args()

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_corpus(corpus_file):
    """Load corpus into memory for sampling"""
    corpus = {}
    print(f"Loading corpus from {corpus_file}...")
    with open(corpus_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading corpus"):
            if not line.strip():
                continue
            obj = json.loads(line)
            corpus[obj['id']] = obj['text']
    print(f"Loaded {len(corpus)} passages")
    return corpus

def load_qrels(qrels_file):
    """Load qrels to get positive passage IDs for each query"""
    print(f"Loading qrels from {qrels_file}...")
    with open(qrels_file, 'r', encoding='utf-8') as f:
        qrels = json.load(f)
    
    # Convert to qid -> set of positive pids
    qid2pos = {}
    for qid, pid_dict in qrels.items():
        pos_pids = {pid for pid, label in pid_dict.items() if str(label) != '0'}
        if pos_pids:
            qid2pos[qid] = pos_pids
    
    print(f"Loaded {len(qid2pos)} queries with positive passages")
    return qid2pos

def create_training_examples(train_file, corpus, qid2pos, args):
    """Create training examples with positive and negative passages"""
    examples = []
    corpus_ids = list(corpus.keys())
    
    print(f"Creating training examples from {train_file}...")
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Processing training data"):
            if not line.strip():
                continue
            obj = json.loads(line)
            
            qid = obj['qid']
            query = obj['rewrite']  # Use rewritten query
            
            # Get positive passage
            if qid not in qid2pos or not qid2pos[qid]:
                continue
            
            pos_pid = list(qid2pos[qid])[0]  # Take first positive
            if pos_pid not in corpus:
                continue
            
            pos_text = corpus[pos_pid]
            
            # Get negative passages
            negatives = []
            
            if args.use_hard_negatives:
                # Use hard negatives from evidences
                evidences = obj.get('evidences', [])
                labels = obj.get('retrieval_labels', [])
                for evidence, label in zip(evidences, labels):
                    if label == 0 and len(negatives) < args.neg_samples:
                        negatives.append(evidence)
            
            # Fill remaining with random negatives
            while len(negatives) < args.neg_samples:
                neg_pid = random.choice(corpus_ids)
                if neg_pid not in qid2pos.get(qid, set()) and neg_pid != pos_pid:
                    negatives.append(corpus[neg_pid])
            
            # Create example: (query, positive, negative1, negative2, ...)
            # For MultipleNegativesRankingLoss, we just need (query, positive)
            # The negatives from other examples in the batch serve as negatives
            example = InputExample(
                texts=["query: " + query, "passage: " + pos_text]
            )
            examples.append(example)
    
    print(f"Created {len(examples)} training examples")
    return examples

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save training arguments
    with open(os.path.join(args.output_dir, 'training_args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Load data
    corpus = load_corpus(args.corpus_file)
    qid2pos = load_qrels(args.qrels_file)
    
    # Create training examples
    train_examples = create_training_examples(args.train_file, corpus, qid2pos, args)
    
    # Load model
    print(f"Loading base model: {args.model_name}")
    model = SentenceTransformer(args.model_name)
    model.max_seq_length = args.max_seq_length
    
    # Create dataloader
    train_dataloader = DataLoader(
        train_examples, 
        shuffle=True, 
        batch_size=args.batch_size
    )
    
    # Define loss
    # MultipleNegativesRankingLoss: treats other examples in batch as negatives
    train_loss = losses.MultipleNegativesRankingLoss(model)
    
    # Calculate training steps
    num_train_steps = int(len(train_dataloader) * args.epochs)
    
    print(f"\nTraining Configuration:")
    print(f"  Number of examples: {len(train_examples)}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Steps per epoch: {len(train_dataloader)}")
    print(f"  Total steps: {num_train_steps}")
    print(f"  Warmup steps: {args.warmup_steps}")
    print(f"  Learning rate: {args.learning_rate}")
    
    # Train
    print("\nStarting training...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        output_path=args.output_dir,
        show_progress_bar=True,
        optimizer_params={'lr': args.learning_rate},
        checkpoint_path=args.output_dir,
        checkpoint_save_steps=len(train_dataloader),  # Save after each epoch
        checkpoint_save_total_limit=3
    )
    
    print(f"\nTraining completed! Model saved to {args.output_dir}")

if __name__ == '__main__':
    main()