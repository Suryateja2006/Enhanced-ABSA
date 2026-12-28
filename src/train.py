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
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from collections import Counter
from datetime import datetime
from math import ceil
from pathlib import Path

# Import our modules
if __package__:
    from .data import load_dataset, LabelMapper, ABSADataset, collate_fn_multi_target
    from .model import EnhancedTDBERT
    from .model_registry import JOINT_VARIANTS, MODELS
    from .results import REPORTS_DIR, save_result
else:
    from data import load_dataset, LabelMapper, ABSADataset, collate_fn_multi_target
    from model import EnhancedTDBERT
    from model_registry import JOINT_VARIANTS, MODELS
    from results import REPORTS_DIR, save_result


JOINT_DATASET = 'all_domains'
JOINT_SOURCES = {
    'laptop': 'laptop_4way',
    'restaurant': 'restaurant_4way',
    'twitter': 'tweet',
}


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_args(argv=None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Enhanced TD-BERT')
    
    # Data
    parser.add_argument('--dataset', type=str, default='laptop_3way',
                       choices=[model_id for model_id in MODELS if model_id not in JOINT_VARIANTS],
                       help='Dataset to use')
    parser.add_argument('--data_dir', type=str, default='datasets',
                       help='Data directory')
    parser.add_argument('--include-sarcasm', action='store_true',
                       help='Mix generated sarcasm into all-domains training')
    parser.add_argument('--replay-size', type=int,
                       help='Sample this many original sentences when mixing sarcasm (default: all)')
    
    # Model
    parser.add_argument('--model_name', type=str,
                       help='Pretrained model name')
    parser.add_argument('--num_classes', type=int, default=3,
                       help='Number of classes (3 or 4)')
    parser.add_argument('--max_seq_length', type=int,
                       help='Maximum sequence length')
    parser.add_argument('--dropout', type=float,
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
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--resume', help='Resume model, optimizer, scheduler, and epoch from a checkpoint')
    start.add_argument('--init-checkpoint', help='Start a new training run from checkpoint weights')
    parser.add_argument('--save_steps', type=int, default=500,
                       help='Save checkpoint every N steps')
    
    # Testing
    parser.add_argument('--tiny_subset', action='store_true',
                       help='Use tiny subset for testing (50 examples, 1 epoch)')
    
    args = parser.parse_args(argv)
    if args.include_sarcasm and args.dataset != JOINT_DATASET:
        parser.error("--include-sarcasm requires --dataset all_domains")
    if args.replay_size is not None and (not args.include_sarcasm or args.replay_size < 1):
        parser.error("--replay-size requires --include-sarcasm and a positive count")
    if args.dataset == JOINT_DATASET:
        args.num_classes = 4
    
    # Set default checkpoint dir - dataset-specific for Section 35
    if args.tiny_subset and args.output_dir == 'outputs':
        args.output_dir = os.path.join(args.output_dir, 'smoke')
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(args.output_dir, 'models', args.dataset)
        if args.include_sarcasm:
            args.checkpoint_dir = os.path.join(args.checkpoint_dir, 'unified')
    
    return args


def get_dataset_paths(args, dataset=None):
    """Get dataset file paths based on dataset name."""
    dataset = dataset or args.dataset
    root = Path(args.data_dir)
    if dataset == "generated_demo":
        generated = root / "generated"
        files = ("sarcasm_train.jsonl", "sarcasm_validation.jsonl", "literal_test.jsonl")
        return tuple((str(generated / name), "jsonl") for name in files), 4

    prepared_domains = {
        'laptop_3way': 'laptop', 'laptop_4way': 'laptop',
        'restaurant_3way': 'restaurant', 'restaurant_4way': 'restaurant',
        'tweet': 'twitter',
    }
    if dataset in prepared_domains:
        prepared = root / "prepared" / prepared_domains[dataset]
        train, test = prepared / "train.jsonl", prepared / "test.jsonl"
        if train.exists() or test.exists():
            if not train.is_file() or not test.is_file():
                raise FileNotFoundError(f"Both train.jsonl and test.jsonl are required under {prepared}")
            return ((str(train), "jsonl"), None, (str(test), "jsonl")), MODELS[dataset][1]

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
    
    if dataset not in dataset_map:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    paths = dataset_map[dataset]
    splits = tuple(
        (os.path.join(args.data_dir, os.path.relpath(path, 'datasets')), file_format)
        for path, file_format in (paths[key] for key in ('train', 'dev', 'test'))
    )
    return splits, paths['num_classes']


def sentence_key(example):
    return ' '.join(example['sentence'].casefold().split())


def load_joint_splits(args, label_mapper):
    """Combine the four-label SemEval variants and Twitter's three labels."""
    splits = {'train': [], 'test': []}
    for domain, dataset in JOINT_SOURCES.items():
        paths, _ = get_dataset_paths(args, dataset)
        for name, (path, file_format) in zip(splits, (paths[0], paths[2])):
            print(f"  {domain} {name}: {path}")
            examples = load_dataset(path, label_mapper, format_type=file_format)
            splits[name].extend(dict(example, domain=domain) for example in examples)

    return grouped_validation(splits['train'], splits['test'], args.seed)


def grouped_validation(original, test, seed):
    # The distributed dev files mirror the gold test files. Create a
    # validation fold from the training pool, grouped across all domains.
    test_keys = set(map(sentence_key, test))
    pool = [example for example in original if sentence_key(example) not in test_keys]
    print(f"  Excluded {len(original) - len(pool)} training sentences that occur in the gold test split.")
    groups = []
    strata = []
    for example in pool:
        groups.extend([sentence_key(example)] * len(example['targets']))
        strata.extend(f"{example['domain']}:{target['label']}" for target in example['targets'])
    folds = min(10, len(set(groups)))
    if folds < 2:
        raise ValueError("At least two independent training sentences are needed to create validation data.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    _, validation_indices = next(splitter.split(np.zeros(len(groups)), strata, groups))
    validation_keys = {groups[index] for index in validation_indices}
    train = [example for example in pool if sentence_key(example) not in validation_keys]
    dev = [example for example in pool if sentence_key(example) in validation_keys]
    domains = {example['domain'] for example in original}
    for name, examples in (('train', train), ('dev', dev), ('test', test)):
        counts = Counter(example['domain'] for example in examples)
        print(f"  {name} sentences by domain: {dict(counts)}")
        if set(counts) != domains:
            raise ValueError(f"The {name} split does not contain every domain.")
    return train, dev, test


def collate_joint(batch):
    """Drop unused right padding within each batch, rounded to eight tokens."""
    batch = collate_fn_multi_target(batch)
    length = int(batch['attention_mask'].sum(dim=1).max())
    length = ceil(length / 8) * 8
    for key in ('input_ids', 'attention_mask', 'target_masks'):
        batch[key] = batch[key][..., :length]
    return batch


def create_dataloaders(args, tokenizer, label_mapper):
    """Create train, dev, and test dataloaders."""
    print("Loading datasets...")
    if args.dataset == JOINT_DATASET:
        train_examples, dev_examples, test_examples = load_joint_splits(args, label_mapper)
        collate = collate_joint
    else:
        paths, _ = get_dataset_paths(args)
        for name, spec in zip(('train', 'dev', 'test'), paths):
            if spec:
                print(f"  {name}: {spec[0]}")
        train_examples, dev_examples, test_examples = [
            load_dataset(spec[0], label_mapper, format_type=spec[1]) if spec else None
            for spec in paths
        ]
        if dev_examples is None:
            train_examples, dev_examples, test_examples = grouped_validation(
                [dict(example, domain=args.dataset) for example in train_examples],
                [dict(example, domain=args.dataset) for example in test_examples],
                args.seed,
            )
        collate = collate_joint if paths[0][1] == 'jsonl' else collate_fn_multi_target

    original_train_keys = set(map(sentence_key, train_examples)) if args.include_sarcasm else set()
    original_eval_keys = set(map(sentence_key, dev_examples + test_examples)) if args.include_sarcasm else set()
    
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
    
    def loader(examples, shuffle=False):
        return DataLoader(
            ABSADataset(examples, tokenizer, args.max_seq_length, label_mapper),
            batch_size=args.batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=args.num_workers,
        )

    sarcasm_loader = None
    if args.include_sarcasm:
        generated_dir = Path(args.data_dir) / "generated"
        synthetic_train, synthetic_dev = [
            load_dataset(generated_dir / f"sarcasm_{split}.jsonl", label_mapper)
            for split in ("train", "validation")
        ]
        synthetic_train_keys = set(map(sentence_key, synthetic_train))
        synthetic_dev_keys = set(map(sentence_key, synthetic_dev))
        if (
            synthetic_train_keys & (synthetic_dev_keys | original_eval_keys)
            or synthetic_dev_keys & (original_train_keys | original_eval_keys)
        ):
            raise ValueError("Sarcasm files overlap another split; keep training, validation, and test sentences separate.")
        if args.replay_size is not None:
            replay_size = min(args.replay_size, len(train_examples))
            train_examples = random.Random(args.seed).sample(train_examples, replay_size)
        if args.tiny_subset:
            synthetic_train = synthetic_train[:12] + synthetic_train[-12:]
            synthetic_dev = synthetic_dev[:6] + synthetic_dev[-6:]
        print(f"Mixing {len(train_examples)} original training sentences with {len(synthetic_train)} sarcasm sentences.")
        train_examples = train_examples + synthetic_train
        sarcasm_loader = loader(synthetic_dev)

    return loader(train_examples, shuffle=True), loader(dev_examples), loader(test_examples), sarcasm_loader


def train_epoch(model, train_loader, optimizer, scheduler, args, epoch, amp=False, class_weights=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}", mininterval=5)
    steps = len(train_loader)
    accumulation = args.gradient_accumulation_steps
    
    for step, batch in enumerate(progress_bar):
        # Move to device
        input_ids = batch['input_ids'].to(args.device)
        attention_mask = batch['attention_mask'].to(args.device)
        target_masks = batch['target_masks'].to(args.device)
        target_valid_mask = batch['target_valid_mask'].to(args.device)
        labels = batch['labels'].to(args.device)
        
        with torch.autocast(device_type=args.device.split(':')[0], dtype=torch.bfloat16, enabled=amp):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                target_masks=target_masks,
                target_valid_mask=target_valid_mask,
                labels=labels if class_weights is None else None
            )
            if class_weights is None:
                loss = outputs['loss']
            else:
                valid = target_valid_mask.bool()
                loss = nn.functional.cross_entropy(outputs['logits'][valid], labels[valid], weight=class_weights)

        window_size = min(accumulation, steps - (step // accumulation) * accumulation)
        (loss / window_size).backward()

        if (step + 1) % accumulation == 0 or step + 1 == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        
        # Track loss
        total_loss += loss.detach().item()
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({'loss': total_loss / num_batches}, refresh=False)
    
    return total_loss / num_batches


def evaluate(model, data_loader, args, label_mapper, amp=False, domain_breakdown=True):
    """Evaluate model on a dataset."""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    num_targets_seen = 0
    
    with torch.no_grad(), torch.autocast(device_type=args.device.split(':')[0], dtype=torch.bfloat16, enabled=amp):
        for batch in tqdm(data_loader, desc="Evaluating", mininterval=5):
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
            
            target_count = int(batch['num_targets'].sum())
            total_loss += loss.item() * target_count
            num_targets_seen += target_count
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    
    # Get per-class metrics
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(args.num_classes)),
        target_names=[label_mapper.get_label_name(i) for i in range(args.num_classes)],
        output_dict=True,
        zero_division=0
    )
    
    metrics = {
        'loss': total_loss / num_targets_seen,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'num_targets': num_targets_seen,
        'report': report
    }
    if args.dataset == JOINT_DATASET and domain_breakdown:
        domains = np.array([
            example['domain']
            for example in data_loader.dataset.examples
            for target in example['targets']
        ])
        metrics['per_domain'] = {}
        for domain in JOINT_SOURCES:
            truth = np.asarray(all_labels)[domains == domain]
            predictions = np.asarray(all_preds)[domains == domain]
            if truth.size:
                metrics['per_domain'][domain] = {
                    'accuracy': accuracy_score(truth, predictions),
                    'macro_f1': f1_score(truth, predictions, average='macro', labels=np.unique(truth)),
                    'num_targets': int(truth.size),
                }
        metrics['domain_macro_f1'] = float(np.mean([result['macro_f1'] for result in metrics['per_domain'].values()]))
    return metrics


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
    torch.save(checkpoint, path + '.tmp')
    os.replace(path + '.tmp', path)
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


def main(argv=None):
    args = get_args(argv)
    joint = args.dataset == JOINT_DATASET
    if not joint:
        _, args.num_classes = get_dataset_paths(args)
    if args.include_sarcasm and not args.resume and any(
        (Path(args.checkpoint_dir) / filename).exists() for filename in ('best_model.pt', 'last_model.pt')
    ):
        raise FileExistsError(f"Run already exists in {args.checkpoint_dir}; use --resume or --checkpoint_dir.")
    if args.include_sarcasm and args.resume and Path(args.resume).resolve().parent != Path(args.checkpoint_dir).resolve():
        raise ValueError("Resume into the checkpoint's existing run directory, or use --init-checkpoint for a new run.")
    initial = torch.load(args.init_checkpoint, map_location='cpu') if args.init_checkpoint else None
    args.initialized_from = args.init_checkpoint
    config = initial['args'] if initial is not None else {}
    if config and (
        config['num_classes'] != args.num_classes
        or (args.model_name is not None and args.model_name != config['model_name'])
    ):
        raise ValueError("Initial checkpoint encoder and label count must match the selected training mode.")
    args.model_name = args.model_name or config.get('model_name', 'microsoft/deberta-v3-base')
    if args.dropout is None:
        args.dropout = config.get('dropout', 0.1)
    if args.max_seq_length is None:
        args.max_seq_length = config.get('max_seq_length', 128)
    amp = joint and args.device.startswith('cuda') and torch.cuda.is_bf16_supported()
    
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
    train_loader, dev_loader, test_loader, sarcasm_loader = create_dataloaders(args, tokenizer, label_mapper)
    class_weights = None
    if joint:
        counts = Counter(target['label'] for example in train_loader.dataset.examples for target in example['targets'])
        class_weights = torch.tensor(
            [min(2.0, (max(counts.values()) / max(1, counts[label])) ** 0.5) for label in range(args.num_classes)],
            device=args.device,
        )
        print(f"Training target counts: {dict(sorted(counts.items()))}")
        print(f"Training class weights: {class_weights.tolist()}")
        print(f"CUDA bfloat16 autocast: {amp}")
    
    # Initialize model
    print(f"\nInitializing model...")
    model = EnhancedTDBERT(
        model_name=args.model_name,
        num_classes=args.num_classes,
        dropout=args.dropout
    )
    # Pretrained encoder files may be stored in fp16 while the new heads
    # start in fp32. Keep all trainable weights and optimizer state in fp32.
    model.float()
    if initial is not None:
        model.load_state_dict(initial['model_state_dict'])
        del initial
    model.to(device=args.device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Initialize optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        **({'fused': True} if amp else {}),
    )
    
    total_steps = ceil(len(train_loader) / args.gradient_accumulation_steps) * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    print(f"\nTraining steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_f1 = -1.0
    
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch = checkpoint['epoch'] + 1
        best_f1 = checkpoint.get('best_f1', 0.0)
        print(f"Resumed from epoch {start_epoch}, best F1: {best_f1:.4f}")
        if args.include_sarcasm != checkpoint['args'].get('include_sarcasm', False):
            raise ValueError("Resume with the original sarcasm setting, or use --init-checkpoint for a new run.")
        if args.include_sarcasm and start_epoch >= args.num_epochs:
            raise ValueError("--num_epochs must exceed the completed epochs when resuming training.")
        args.initialized_from = checkpoint['args'].get('initialized_from')
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    validation_history = []
    for epoch in range(start_epoch, args.num_epochs):
        print(f"\nEpoch {epoch+1}/{args.num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, args, epoch, amp, class_weights)
        print(f"Train loss: {train_loss:.4f}")
        
        # Evaluate on dev set
        dev_metrics = evaluate(model, dev_loader, args, label_mapper, amp)
        print(f"\nDev metrics:")
        print(f"  Loss: {dev_metrics['loss']:.4f}")
        print(f"  Accuracy: {dev_metrics['accuracy']:.4f}")
        print(f"  Macro-F1: {dev_metrics['macro_f1']:.4f}")
        
        # Save best model
        selection_score = dev_metrics['domain_macro_f1'] if joint else dev_metrics['macro_f1']
        if joint:
            print(f"  Equal-domain Macro-F1: {selection_score:.4f}")
        if sarcasm_loader is not None:
            synthetic = evaluate(model, sarcasm_loader, args, label_mapper, amp, domain_breakdown=False)
            polarity_f1 = np.mean([synthetic['report'][label]['f1-score'] for label in ('negative', 'positive')])
            selection_score = float((selection_score + polarity_f1) / 2)
            validation_history.append({
                'epoch': epoch + 1,
                'selection_score': selection_score,
                'original_validation': dev_metrics,
                'synthetic_validation': synthetic,
            })
            print(f"  Sarcasm validation accuracy: {synthetic['accuracy']:.4f}")
            print(f"  Combined selection score: {selection_score:.4f}")
        if selection_score > best_f1:
            best_f1 = selection_score
            save_checkpoint(
                model, optimizer, scheduler, epoch, 0, best_f1, args,
                'best_model.pt'
            )
            print(f"  [NEW BEST] Macro-F1: {best_f1:.4f}")
        
        # Save periodic checkpoint
        if joint or (epoch + 1) % 2 == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, 0, best_f1, args,
                'last_model.pt' if joint else f'checkpoint_epoch_{epoch+1}.pt'
            )
    
    # Final evaluation on test set
    print("\n" + "=" * 60)
    print("Final evaluation on test set...")
    print("=" * 60)
    
    # Load best model
    best_checkpoint_path = os.path.join(args.checkpoint_dir, 'best_model.pt')
    last_metrics = evaluate(model, test_loader, args, label_mapper, amp) if args.include_sarcasm else None
    best_checkpoint = load_checkpoint(best_checkpoint_path, model)
    print(f"Loaded best model (F1: {best_f1:.4f})")
    
    test_metrics = evaluate(model, test_loader, args, label_mapper, amp)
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
    if joint:
        results['selection_metric'] = 'mean validation macro-F1 across the three domains'
        results['best_epoch'] = best_checkpoint['epoch'] + 1
        results['test_metrics'] = test_metrics
        results['split_sizes'] = {
            name: {
                'sentences': len(loader.dataset),
                'targets': sum(len(example['targets']) for example in loader.dataset.examples),
            }
            for name, loader in zip(('train', 'dev', 'test'), (train_loader, dev_loader, test_loader))
        }
    
    record = f'results_{args.dataset}.json'
    if args.include_sarcasm:
        record = 'results_all_domains_unified.json'
        results['selection_metric'] = 'mean of domain-balanced validation F1 and synthetic polarity F1'
        results['initialized_from'] = args.initialized_from
        results['validation_history'] = validation_history
        results['checkpoints'] = {'best': test_metrics, 'last': last_metrics}
    results_dir = Path(args.output_dir).resolve()
    if results_dir == REPORTS_DIR.parent / 'outputs':
        results_dir = REPORTS_DIR
    results_path = save_result(results_dir, record, results)
    
    print(f"\nResults saved to: {results_path}")
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
