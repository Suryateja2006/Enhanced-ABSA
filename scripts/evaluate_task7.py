"""
Task 7: Detailed Evaluation (Section 35B)

Evaluates trained models on:
1. Overall test performance (already in results files)
2. Hard-data subset (multi-target conflicting sentiments)
3. Neutral-only performance
4. Single-target vs multi-target analysis
"""

import os
import json
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm

from data import load_dataset, LabelMapper, ABSADataset, collate_fn_multi_target
from model import EnhancedTDBERT
from transformers import AutoTokenizer


def evaluate_model(model, data_loader, device, label_mapper):
    """Evaluate model and return predictions and labels."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            target_masks = batch['target_masks'].to(device)
            target_valid_mask = batch['target_valid_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                target_masks=target_masks,
                target_valid_mask=target_valid_mask,
                labels=labels
            )
            
            logits = outputs['logits']
            preds = torch.argmax(logits, dim=-1)
            
            for i in range(preds.size(0)):
                num_targets = batch['num_targets'][i].item()
                all_preds.extend(preds[i, :num_targets].cpu().numpy())
                all_labels.extend(labels[i, :num_targets].cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels)


def evaluate_hard_data(checkpoint_path, dataset_name, device='cuda'):
    """Evaluate on hard-data subset."""
    print(f"\n{'='*60}")
    print(f"Hard-Data Evaluation: {dataset_name}")
    print(f"{'='*60}")
    
    # Map dataset to hard data path
    hard_data_map = {
        'laptop_3way': 'datasets/semeval14/laptops/3way_hard/Laptops_Test_Gold_3way',
        'laptop_4way': 'datasets/semeval14/laptops/4way_hard/Laptops_Test_Gold_4way',
        'restaurant_3way': 'datasets/semeval14/restaurants/3way_hard/Restaurant_Test_Gold_3way',
        'restaurant_4way': 'datasets/semeval14/restaurants/4way_hard/Restaurant_Test_Gold_4way',
    }
    
    if dataset_name not in hard_data_map:
        print(f"No hard-data for {dataset_name}")
        return None
    
    hard_data_path = hard_data_map[dataset_name]
    if not os.path.exists(hard_data_path):
        print(f"Hard-data file not found: {hard_data_path}")
        return None
    
    # Load model
    num_classes = 3 if ('3way' in dataset_name or 'tweet' in dataset_name) else 4
    model = EnhancedTDBERT('microsoft/deberta-v3-base', num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    if device == "cuda":
        model = model.float()
    model.eval()
    
    # Load data
    tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
    label_mapper = LabelMapper(num_classes=num_classes)
    examples = load_dataset(hard_data_path, label_mapper, format_type='semeval')
    dataset = ABSADataset(examples, tokenizer, max_seq_length=128, label_mapper=label_mapper)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn_multi_target)
    
    # Evaluate
    preds, labels = evaluate_model(model, loader, device, label_mapper)
    
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro')
    
    print(f"Hard-Data Results:")
    print(f"  Accuracy: {acc*100:.2f}%")
    print(f"  Macro-F1: {f1*100:.2f}%")
    print(f"  Examples: {len(labels)}")
    
    return {'accuracy': acc, 'macro_f1': f1, 'num_examples': len(labels)}


def evaluate_neutral_only(checkpoint_path, dataset_name, test_file, device='cuda'):
    """Evaluate only on neutral examples."""
    print(f"\n{'='*60}")
    print(f"Neutral-Only Evaluation: {dataset_name}")
    print(f"{'='*60}")
    
    # Load model
    num_classes = 3 if ('3way' in dataset_name or 'tweet' in dataset_name) else 4
    model = EnhancedTDBERT('microsoft/deberta-v3-base', num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    if device == "cuda":
        model = model.float()
    model.eval()
    
    # Load data
    tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
    label_mapper = LabelMapper(num_classes=num_classes)
    format_type = 'twitter' if 'tweet' in dataset_name else 'semeval'
    examples = load_dataset(test_file, label_mapper, format_type=format_type)
    
    # Filter neutral examples
    neutral_label = label_mapper.get_label_id('neutral')
    neutral_examples = []
    for ex in examples:
        neutral_targets = [t for t in ex['targets'] if t['label'] == neutral_label]
        if neutral_targets:
            neutral_examples.append({
                'sentence': ex['sentence'],
                'targets': neutral_targets
            })
    
    if not neutral_examples:
        print("No neutral examples found")
        return None
    
    dataset = ABSADataset(neutral_examples, tokenizer, max_seq_length=128, label_mapper=label_mapper)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn_multi_target)
    
    # Evaluate
    preds, labels = evaluate_model(model, loader, device, label_mapper)
    
    acc = accuracy_score(labels, preds)
    
    print(f"Neutral-Only Results:")
    print(f"  Accuracy: {acc*100:.2f}%")
    print(f"  Examples: {len(labels)}")
    
    return {'accuracy': acc, 'num_examples': len(labels)}


def evaluate_single_vs_multi(checkpoint_path, dataset_name, test_file, device='cuda'):
    """Evaluate single-target vs multi-target examples."""
    print(f"\n{'='*60}")
    print(f"Single vs Multi-Target Evaluation: {dataset_name}")
    print(f"{'='*60}")
    
    # Load model
    num_classes = 3 if ('3way' in dataset_name or 'tweet' in dataset_name) else 4
    model = EnhancedTDBERT('microsoft/deberta-v3-base', num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    if device == "cuda":
        model = model.float()
    model.eval()
    
    # Load data
    tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
    label_mapper = LabelMapper(num_classes=num_classes)
    format_type = 'twitter' if 'tweet' in dataset_name else 'semeval'
    examples = load_dataset(test_file, label_mapper, format_type=format_type)
    
    # Split into single and multi-target
    single_examples = [ex for ex in examples if len(ex['targets']) == 1]
    multi_examples = [ex for ex in examples if len(ex['targets']) > 1]
    
    print(f"Single-target examples: {len(single_examples)}")
    print(f"Multi-target examples: {len(multi_examples)}")
    
    results = {}
    
    # Evaluate single-target
    if single_examples:
        dataset = ABSADataset(single_examples, tokenizer, max_seq_length=128, label_mapper=label_mapper)
        loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn_multi_target)
        preds, labels = evaluate_model(model, loader, device, label_mapper)
        
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        
        print(f"\nSingle-Target Results:")
        print(f"  Accuracy: {acc*100:.2f}%")
        print(f"  Macro-F1: {f1*100:.2f}%")
        
        results['single'] = {'accuracy': acc, 'macro_f1': f1}
    
    # Evaluate multi-target
    if multi_examples:
        dataset = ABSADataset(multi_examples, tokenizer, max_seq_length=128, label_mapper=label_mapper)
        loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn_multi_target)
        preds, labels = evaluate_model(model, loader, device, label_mapper)
        
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        
        print(f"\nMulti-Target Results:")
        print(f"  Accuracy: {acc*100:.2f}%")
        print(f"  Macro-F1: {f1*100:.2f}%")
        
        results['multi'] = {'accuracy': acc, 'macro_f1': f1}
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Task 7: Detailed Evaluation')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    # Dataset configurations
    datasets = {
        'laptop_3way': 'datasets/semeval14/laptops/3way/Laptops_Test_Gold_3way',
        'laptop_4way': 'datasets/semeval14/laptops/4way/Laptops_Test_Gold_4way',
        'restaurant_3way': 'datasets/semeval14/restaurants/3way/Restaurant_Test_Gold_3way',
        'restaurant_4way': 'datasets/semeval14/restaurants/4way/Restaurant_Test_Gold_4way',
        'tweet': 'datasets/tweet/test.raw',
    }
    
    all_results = {}
    
    for dataset_name, test_file in datasets.items():
        checkpoint_path = f'outputs/best_model/{dataset_name}/best_model.pt'
        
        if not os.path.exists(checkpoint_path):
            print(f"\nSkipping {dataset_name} - checkpoint not found")
            continue
        
        print(f"\n{'#'*60}")
        print(f"# {dataset_name.upper()}")
        print(f"{'#'*60}")
        
        results = {'dataset': dataset_name}
        
        # 1. Overall performance (already in results files)
        results_file = f'outputs/results_{dataset_name}.json'
        if os.path.exists(results_file):
            with open(results_file) as f:
                overall = json.load(f)
                results['overall'] = overall['test_metrics']
        
        # 2. Hard-data subset
        if 'tweet' not in dataset_name:
            hard_results = evaluate_hard_data(checkpoint_path, dataset_name, args.device)
            if hard_results:
                results['hard_data'] = hard_results
        
        # 3. Neutral-only
        neutral_results = evaluate_neutral_only(checkpoint_path, dataset_name, test_file, args.device)
        if neutral_results:
            results['neutral_only'] = neutral_results
        
        # 4. Single vs multi-target
        if 'tweet' not in dataset_name:
            single_multi_results = evaluate_single_vs_multi(checkpoint_path, dataset_name, test_file, args.device)
            if single_multi_results:
                results['single_vs_multi'] = single_multi_results
        
        all_results[dataset_name] = results
    
    # Save consolidated results
    output_file = 'reports/evaluation_results_task7.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Task 7 evaluation complete!")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
