"""
Inference script for Enhanced TD-BERT.

Loads a trained model and performs predictions on new examples.
Supports both single-target and multi-target inference.
"""

import os
import argparse
import torch
from transformers import AutoTokenizer
import json
from pathlib import Path

if __package__:
    from .model import EnhancedTDBERT
    from .data import LabelMapper
    from .model_registry import MODELS, checkpoint_path
else:
    from model import EnhancedTDBERT
    from data import LabelMapper
    from model_registry import MODELS, checkpoint_path


def load_model(checkpoint_path, device='cpu'):
    """
    Load trained model from checkpoint.
    Handles compatibility between different Transformers versions.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        model: Loaded model
        args: Training arguments from checkpoint
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    
    # Get training args
    args = checkpoint['args']
    
    # Initialize model
    model = EnhancedTDBERT(
        model_name=args['model_name'],
        num_classes=args['num_classes'],
        dropout=args['dropout'],
        num_attention_heads=args.get('num_attention_heads', 8),
    ).float()
    
    # Load weights with compatibility fix
    state_dict = checkpoint['model_state_dict']
    
    # Remove position_ids if present (compatibility fix for transformers 5.x)
    keys_to_remove = [k for k in state_dict.keys() if 'position_ids' in k]
    for key in keys_to_remove:
        print(f"  Removing incompatible key: {key}")
        del state_dict[key]
    
    # Load the cleaned state dict (strict=False to ignore missing/unexpected keys)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    
    print(f"Model loaded successfully")
    print(f"  Model: {args['model_name']}")
    print(f"  Num classes: {args['num_classes']}")
    print(f"  Best validation F1: {checkpoint.get('best_f1', 'N/A')}")
    
    return model, args


def create_target_mask(offset_mapping, target_start, target_end):
    """
    Create binary mask for target tokens.
    
    Args:
        offset_mapping: [seq_len, 2] tensor with (start, end) char positions
        target_start: Character start position of target
        target_end: Character end position of target
    
    Returns:
        Binary mask [seq_len] where 1 = target token, 0 = non-target
    """
    token_starts, token_ends = offset_mapping.unbind(dim=-1)
    overlaps = (token_starts < target_end) & (token_ends > target_start)
    special_tokens = (token_starts == 0) & (token_ends == 0)
    return (overlaps & ~special_tokens).float()


def find_target_in_sentence(sentence, target_text):
    """
    Find the character span of target in sentence.
    
    Args:
        sentence: Input sentence
        target_text: Target/aspect text to find
    
    Returns:
        (start, end) character positions, or None if not found
    """
    # Simple case-sensitive search
    start = sentence.find(target_text)
    if start != -1:
        return start, start + len(target_text)
    
    # Try case-insensitive
    start = sentence.lower().find(target_text.lower())
    if start != -1:
        return start, start + len(target_text)
    
    return None


def predict_single(model, tokenizer, sentence, target, label_mapper, device='cpu', max_seq_length=128):
    """
    Predict sentiment for a single target in a sentence.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        sentence: Input sentence
        target: Target/aspect text
        label_mapper: Label mapper
        device: Device to run on
        max_seq_length: Maximum sequence length
    
    Returns:
        Dictionary with prediction results
    """
    # Find target in sentence
    target_span = find_target_in_sentence(sentence, target)
    if target_span is None:
        return {
            'sentence': sentence,
            'target': target,
            'error': f"Target '{target}' not found in sentence"
        }
    
    target_start, target_end = target_span
    
    # Tokenize
    encoding = tokenizer(
        sentence,
        max_length=max_seq_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
        return_offsets_mapping=True
    )
    
    # Create target mask
    offset_mapping = encoding['offset_mapping'][0]
    target_mask = create_target_mask(offset_mapping, target_start, target_end)
    
    # Check if target was found in tokens
    if target_mask.sum() == 0:
        return {
            'sentence': sentence,
            'target': target,
            'error': f"Target '{target}' tokens not found after tokenization"
        }
    
    # Prepare inputs
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    target_masks = target_mask.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, seq_len]
    target_valid_mask = torch.ones(1, 1).to(device)  # [1, 1]
    
    # Get prediction
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_masks=target_masks,
            target_valid_mask=target_valid_mask
        )
    
    logits = outputs['logits'][0, 0]  # [num_classes]
    probs = torch.softmax(logits, dim=0)
    pred_id = torch.argmax(probs).item()
    pred_label = label_mapper.get_label_name(pred_id)
    confidence = probs[pred_id].item()
    
    # Get attention weights if available
    attention_weights = None
    if outputs['attention_weights']:
        attn = outputs['attention_weights'][0][0]  # [seq_len]
        # Get tokens where target mask is 1
        target_indices = (target_mask == 1.0).nonzero(as_tuple=True)[0]
        if len(target_indices) > 0:
            attention_weights = {
                'indices': target_indices.tolist(),
                'weights': [attn[i].item() for i in target_indices]
            }
    
    return {
        'sentence': sentence,
        'target': target,
        'target_span': [target_start, target_end],
        'prediction': pred_label,
        'confidence': confidence,
        'probabilities': {
            label_mapper.get_label_name(i): probs[i].item()
            for i in range(len(probs))
        },
        'attention_weights': attention_weights
    }


def predict_multi(model, tokenizer, sentence, targets, label_mapper, device='cpu', max_seq_length=128):
    """Predict sentiment for multiple targets in one sentence."""
    return predict_batch(model, tokenizer, [(sentence, targets)], label_mapper, device, max_seq_length)[0]


def predict_batch(model, tokenizer, requests, label_mapper, device='cpu', max_seq_length=128):
    """Predict independent sentences together while preserving their target order."""
    if not requests:
        return []

    encoding = tokenizer(
        [sentence for sentence, _ in requests],
        max_length=max_seq_length,
        padding='longest' if len(requests) > 1 and tokenizer.padding_side == 'right' else 'max_length',
        truncation=True,
        return_tensors='pt',
        return_offsets_mapping=True,
    )
    results = []
    valid_rows = []
    masks_by_row = []
    for row, (sentence, targets) in enumerate(requests):
        target_infos = []
        masks = []
        for target in targets:
            info = {'target': target}
            target_infos.append(info)
            span = find_target_in_sentence(sentence, target)
            if span is None:
                info['error'] = f"Target '{target}' not found in sentence"
                continue

            info['span'] = span
            mask = create_target_mask(encoding['offset_mapping'][row], *span)
            if mask.any():
                masks.append((info, mask))
            else:
                info['error'] = 'Target tokens not found after tokenization'

        result = {'sentence': sentence, 'targets': target_infos}
        results.append(result)
        if masks:
            valid_rows.append(row)
            masks_by_row.append(masks)
        else:
            result['error'] = 'No valid targets found'

    if not valid_rows:
        return results

    max_targets = max(map(len, masks_by_row))
    seq_length = encoding['input_ids'].shape[1]
    target_masks = torch.zeros(len(valid_rows), max_targets, seq_length)
    target_valid_mask = torch.zeros(len(valid_rows), max_targets)
    for row, masks in enumerate(masks_by_row):
        target_masks[row, :len(masks)] = torch.stack([mask for _, mask in masks])
        target_valid_mask[row, :len(masks)] = 1

    with torch.inference_mode():
        outputs = model(
            input_ids=encoding['input_ids'][valid_rows].to(device),
            attention_mask=encoding['attention_mask'][valid_rows].to(device),
            target_masks=target_masks.to(device),
            target_valid_mask=target_valid_mask.to(device),
        )
        probabilities = outputs['logits'].softmax(dim=-1).cpu()

    labels = [label_mapper.get_label_name(i) for i in range(probabilities.shape[-1])]
    for row, masks in enumerate(masks_by_row):
        for target_index, (info, _) in enumerate(masks):
            scores = probabilities[row, target_index]
            pred_id = scores.argmax().item()
            info['prediction'] = labels[pred_id]
            info['confidence'] = scores[pred_id].item()
            info['probabilities'] = dict(zip(labels, scores.tolist()))
    return results


def get_args(argv=None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Predict with Enhanced TD-BERT')
    
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--model', choices=MODELS, help='Registered model ID')
    selection.add_argument('--checkpoint', type=Path, help='Path to a custom model checkpoint')
    parser.add_argument('--sentence', type=str, required=True,
                       help='Input sentence')
    parser.add_argument('--targets', type=str, nargs='+', required=True,
                       help='Target aspect(s) - space separated')
    parser.add_argument('--max_seq_length', type=int,
                       help='Override the checkpoint maximum sequence length')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file (optional)')
    
    args = parser.parse_args(argv)
    if args.model:
        args.checkpoint = checkpoint_path(args.model)
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.max_seq_length is not None and args.max_seq_length < 1:
        parser.error("--max_seq_length must be positive")
    return args


def main(argv=None):
    args = get_args(argv)
    
    print("=" * 60)
    print("Enhanced TD-BERT Inference")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {args.device}")
    print(f"Sentence: {args.sentence}")
    print(f"Targets: {args.targets}")
    print("=" * 60)
    
    # Load model
    model, train_args = load_model(args.checkpoint, args.device)
    max_seq_length = args.max_seq_length or train_args.get('max_seq_length', 128)
    
    # Initialize tokenizer and label mapper
    tokenizer = AutoTokenizer.from_pretrained(train_args['model_name'])
    label_mapper = LabelMapper(num_classes=train_args['num_classes'])
    
    # Predict
    if len(args.targets) == 1:
        # Single target prediction
        result = predict_single(
            model, tokenizer, args.sentence, args.targets[0],
            label_mapper, args.device, max_seq_length
        )
        
        print("\nPrediction:")
        if 'error' in result:
            print(f"  Error: {result['error']}")
        else:
            print(f"  Target: {result['target']}")
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']:.4f}")
            print(f"\n  Probabilities:")
            for label, prob in result['probabilities'].items():
                print(f"    {label}: {prob:.4f}")
    else:
        # Multi-target prediction
        result = predict_multi(
            model, tokenizer, args.sentence, args.targets,
            label_mapper, args.device, max_seq_length
        )
        
        print("\nPredictions:")
        if 'error' in result:
            print(f"  Error: {result['error']}")
        else:
            for i, target_info in enumerate(result['targets']):
                print(f"\n  Target {i+1}: {target_info['target']}")
                if 'error' in target_info:
                    print(f"    Error: {target_info['error']}")
                else:
                    print(f"    Prediction: {target_info['prediction']}")
                    print(f"    Confidence: {target_info['confidence']:.4f}")
    
    # Save to file if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to: {args.output}")
    
    print("\nInference complete!")


if __name__ == '__main__':
    main()
