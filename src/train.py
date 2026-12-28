"""
Training script for Enhanced TD-BERT.

Features:
- AdamW optimizer with warmup scheduler
- Gradient clipping and mixed precision
- Checkpoint saving/loading with resume capability
- Validation-based best model selection (Macro-F1)
- Progress tracking with tqdm
"""

import os
import argparse
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report
import json
from datetime import datetime

# Import our modules
from data import load_dataset, LabelMapper, ABSADataset, collate_fn_multi_target
from model import EnhancedTDBERT


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Enhanced TD-BERT')
    
    # Data
    parser.add_argument('--dataset', type=str, default='laptop_3way',
                       choices=['laptop_3way', 'laptop_4way', 'restaurant_3way', 'restaurant_4way', 'tweet'],
                       help='Dataset to use')
    parser.add_argument('--data_dir', type=str, default='datasets',
                       help='Data directory')
    
    # Model
    parser.add_argument('--model_name', type=str, default='microsoft/deberta-v3-base',
                       help='Pretrained model name')
    parser.add_argument('--num_classes', type=int, default=3,
                       help='Number of classes (3 or 4)')
    parser.add_argument('--max_seq_length', type=int, default=128,
                       help='Maximum sequence length')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout probability')
    
    # Training
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                       help='Gradient accumulation steps')
    parser.add_argument('--num_epochs', type=int, default=6,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                       help='Warmup ratio')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                       help='Max gradient norm for clipping')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--num_workers', type=int, default=0,
                       help='Number of data loading workers')
    
    # Checkpointing
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                       help='Checkpoint directory (defaults to output_dir/checkpoints)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--save_steps', type=int, default=500,
                       help='Save checkpoint every N steps')
    
    # Testing
    parser.add_argument('--tiny_subset', action='store_true',
                       help='Use tiny subset for testing (50 examples, 1 epoch)')
    
    args = parser.parse_args()
    
    # Set default checkpoint dir - dataset-specific for Section 35
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(args.output_dir, 'models', args.dataset)
    
    return args


def get_dataset_paths(args):
    """Get dataset file paths based on dataset name."""
    dataset_map = {
        'laptop_3way': {
            'train': ('datasets/semeval14/laptops/3way/train.tsv', 'semeval'),
            'dev': ('datasets/semeval14/laptops/3way/dev.tsv', 'semeval'),
            'test': ('datasets/semeval14/laptops/3way/Laptops_Test_Gold_3way', 'semeval'),
            'num_classes': 3
        },
        'laptop_4way': {
            'train': ('datasets/semeval14/laptops/4way/train.tsv', 'semeval'),
            'dev': ('datasets/semeval14/laptops/4way/dev.tsv', 'semeval'),
            'test': ('datasets/semeval14/laptops/4way/Laptops_Test_Gold_4way', 'semeval'),
            'num_classes': 4
        },
        'restaurant_3way': {
            'train': ('datasets/semeval14/restaurants/3way/train.tsv', 'semeval'),
            'dev': ('datasets/semeval14/restaurants/3way/dev.tsv', 'semeval'),
            'test': ('datasets/semeval14/restaurants/3way/Restaurant_Test_Gold_3way', 'semeval'),
            'num_classes': 3
        },
        'restaurant_4way': {
            'train': ('datasets/semeval14/restaurants/4way/train.tsv', 'semeval'),
            'dev': ('datasets/semeval14/restaurants/4way/dev.tsv', 'semeval'),
            'test': ('datasets/semeval14/restaurants/4way/Restaurant_Test_Gold_4way', 'semeval'),
            'num_classes': 4
        },
        'tweet': {
            'train': ('datasets/tweet/train.raw', 'twitter'),
            'dev': ('datasets/tweet/dev.tsv', 'twitter'),
            'test': ('datasets/tweet/test.raw', 'twitter'),
            'num_classes': 3
        }
    }
    
    if args.dataset not in dataset_map:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    
    paths = dataset_map[args.dataset]
    args.num_classes = paths['num_classes']
    
    return paths['train'], paths['dev'], paths['test']


def create_dataloaders(args, tokenizer, label_mapper):
    """Create train, dev, and test dataloaders."""
    train_info, dev_info, test_info = get_dataset_paths(args)
    train_file, train_fmt = train_info
    dev_file, dev_fmt = dev_info
    test_file, test_fmt = test_info
    
    print(f"Loading datasets...")
    print(f"  Train: {train_file}")
    print(f"  Dev: {dev_file}")
    print(f"  Test: {test_file}")
    
    # Load datasets with explicit format
    train_examples = load_dataset(train_file, label_mapper, format_type=train_fmt)
    dev_examples = load_dataset(dev_file, label_mapper, format_type=dev_fmt)
    test_examples = load_dataset(test_file, label_mapper, format_type=test_fmt)
    
    # Use tiny subset for testing
    if args.tiny_subset:
        print(f"\n[TINY SUBSET MODE] Using 50 train, 20 dev, 20 test examples")
        train_examples = train_examples[:50]
        dev_examples = dev_examples[:20]
        test_examples = test_examples[:20]
        args.num_epochs = 1
        args.save_steps = 10
    
    print(f"  Train examples: {len(train_examples)}")
    print(f"  Dev examples: {len(dev_examples)}")
    print(f"  Test examples: {len(test_examples)}")
    
    # Create datasets
    train_dataset = ABSADataset(train_examples, tokenizer, args.max_seq_length, label_mapper)
    dev_dataset = ABSADataset(dev_examples, tokenizer, args.max_seq_length, label_mapper)
    test_dataset = ABSADataset(test_examples, tokenizer, args.max_seq_length, label_mapper)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn_multi_target,
        num_workers=args.num_workers
    )
    
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_multi_target,
        num_workers=args.num_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_multi_target,
        num_workers=args.num_workers
    )
    
    return train_loader, dev_loader, test_loader


def train_epoch(model, train_loader, optimizer, scheduler, args, epoch, scaler=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
    
    for step, batch in enumerate(progress_bar):
        # Move to device
        input_ids = batch['input_ids'].to(args.device)
        attention_mask = batch['attention_mask'].to(args.device)
        target_masks = batch['target_masks'].to(args.device)
        target_valid_mask = batch['target_valid_mask'].to(args.device)
        labels = batch['labels'].to(args.device)
        
        # Forward pass with mixed precision
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    target_masks=target_masks,
                    target_valid_mask=target_valid_mask,
                    labels=labels
                )
                loss = outputs['loss']
        else:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                target_masks=target_masks,
                target_valid_mask=target_valid_mask,
                labels=labels
            )
            loss = outputs['loss']
        
        # Scale loss for gradient accumulation
        loss = loss / args.gradient_accumulation_steps
        
        # Backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Update weights
        if (step + 1) % args.gradient_accumulation_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad()
        
        # Track loss
        total_loss += loss.item() * args.gradient_accumulation_steps
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({'loss': total_loss / num_batches})
    
    return total_loss / num_batches


def evaluate(model, data_loader, args, label_mapper):
    """Evaluate model on a dataset."""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            # Move to device
            input_ids = batch['input_ids'].to(args.device)
            attention_mask = batch['attention_mask'].to(args.device)
            target_masks = batch['target_masks'].to(args.device)
            target_valid_mask = batch['target_valid_mask'].to(args.device)
            labels = batch['labels'].to(args.device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                target_masks=target_masks,
                target_valid_mask=target_valid_mask,
                labels=labels
            )
            
            loss = outputs['loss']
            logits = outputs['logits']
            
            # Get predictions
            preds = torch.argmax(logits, dim=-1)  # [batch, num_targets]
            
            # Extract valid predictions and labels
            for i in range(preds.size(0)):
                num_targets = batch['num_targets'][i].item()
                all_preds.extend(preds[i, :num_targets].cpu().numpy())
                all_labels.extend(labels[i, :num_targets].cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    
    # Get per-class metrics
    report = classification_report(
        all_labels,
        all_preds,
        target_names=[label_mapper.get_label_name(i) for i in range(args.num_classes)],
        output_dict=True,
        zero_division=0
    )
    
    return {
        'loss': total_loss / num_batches,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'report': report
    }


def save_checkpoint(model, optimizer, scheduler, epoch, step, best_f1, args, filename):
    """Save checkpoint."""
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_f1': best_f1,
        'args': vars(args)
    }
    
    path = os.path.join(args.checkpoint_dir, filename)
    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path}")
    
    return path


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    """Load checkpoint."""
    print(f"Loading checkpoint: {path}")
    checkpoint = torch.load(path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint


def main():
    args = get_args()
    
    # Set seed
    set_seed(args.seed)
    
    print("=" * 60)
    print("Enhanced TD-BERT Training")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model_name}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Seed: {args.seed}")
    if args.tiny_subset:
        print(f"[TINY SUBSET MODE ENABLED]")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Initialize tokenizer and label mapper
    print("\nInitializing tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    label_mapper = LabelMapper(num_classes=args.num_classes)
    
    # Create dataloaders
    train_loader, dev_loader, test_loader = create_dataloaders(args, tokenizer, label_mapper)
    
    # Initialize model
    print(f"\nInitializing model...")
    model = EnhancedTDBERT(
        model_name=args.model_name,
        num_classes=args.num_classes,
        dropout=args.dropout
    )
    model.to(args.device)
    
    # Force fp32 for CUDA to avoid mixed precision dtype issues
    if args.device == 'cuda':
        model = model.float()
        print("Forced model to fp32 for CUDA compatibility")
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Initialize optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    total_steps = len(train_loader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    print(f"\nTraining steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    
    # Mixed precision scaler (disabled for torch 2.0.1 compatibility)
    # Note: Mixed precision can cause issues with torch 2.0.1
    # Re-enable with torch 2.1+ if needed for speed
    scaler = None  # torch.cuda.amp.GradScaler() if args.device == 'cuda' else None
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_f1 = 0.0
    
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch = checkpoint['epoch'] + 1
        best_f1 = checkpoint.get('best_f1', 0.0)
        print(f"Resumed from epoch {start_epoch}, best F1: {best_f1:.4f}")
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    for epoch in range(start_epoch, args.num_epochs):
        print(f"\nEpoch {epoch+1}/{args.num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, args, epoch, scaler)
        print(f"Train loss: {train_loss:.4f}")
        
        # Evaluate on dev set
        dev_metrics = evaluate(model, dev_loader, args, label_mapper)
        print(f"\nDev metrics:")
        print(f"  Loss: {dev_metrics['loss']:.4f}")
        print(f"  Accuracy: {dev_metrics['accuracy']:.4f}")
        print(f"  Macro-F1: {dev_metrics['macro_f1']:.4f}")
        
        # Save best model
        if dev_metrics['macro_f1'] > best_f1:
            best_f1 = dev_metrics['macro_f1']
            save_checkpoint(
                model, optimizer, scheduler, epoch, 0, best_f1, args,
                'best_model.pt'
            )
            print(f"  [NEW BEST] Macro-F1: {best_f1:.4f}")
        
        # Save periodic checkpoint
        if (epoch + 1) % 2 == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, 0, best_f1, args,
                f'checkpoint_epoch_{epoch+1}.pt'
            )
    
    # Final evaluation on test set
    print("\n" + "=" * 60)
    print("Final evaluation on test set...")
    print("=" * 60)
    
    # Load best model
    best_checkpoint_path = os.path.join(args.checkpoint_dir, 'best_model.pt')
    if os.path.exists(best_checkpoint_path):
        load_checkpoint(best_checkpoint_path, model)
        print(f"Loaded best model (F1: {best_f1:.4f})")
    
    test_metrics = evaluate(model, test_loader, args, label_mapper)
    print(f"\nTest metrics:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Macro-F1: {test_metrics['macro_f1']:.4f}")
    
    print(f"\nPer-class metrics:")
    for label_id in range(args.num_classes):
        label_name = label_mapper.get_label_name(label_id)
        if label_name in test_metrics['report']:
            metrics = test_metrics['report'][label_name]
            print(f"  {label_name}:")
            print(f"    Precision: {metrics['precision']:.4f}")
            print(f"    Recall: {metrics['recall']:.4f}")
            print(f"    F1: {metrics['f1-score']:.4f}")
    
    # Save results
    results = {
        'dataset': args.dataset,
        'model': args.model_name,
        'best_dev_f1': best_f1,
        'test_metrics': {
            'accuracy': test_metrics['accuracy'],
            'macro_f1': test_metrics['macro_f1'],
            'loss': test_metrics['loss']
        },
        'timestamp': datetime.now().isoformat()
    }
    
    results_path = os.path.join(args.output_dir, f'results_{args.dataset}.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
