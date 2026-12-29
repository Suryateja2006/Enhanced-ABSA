"""
Data loading and preprocessing for Enhanced TD-BERT.

This module handles:
1. Parsing raw dataset files (SemEval TSV and Twitter raw formats)
2. Multi-target grouping (grouping rows with the same underlying sentence)
3. Label mapping (3-class and 4-class modes)
4. Creating structured dataset with character spans for targets
"""

import os
import re
import json
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset


class LabelMapper:
    """Handle label mapping for 3-class and 4-class sentiment classification."""
    
    def __init__(self, num_classes: int = 3):
        """
        Initialize label mapper.
        
        Args:
            num_classes: 3 for 3-way (neg/neu/pos), 4 for 4-way (neg/neu/pos/conflict)
        """
        self.num_classes = num_classes
        
        if num_classes == 3:
            # 3-class mode: negative, neutral, positive
            self.label2id = {
                'negative': 0,
                'neutral': 1,
                'positive': 2,
                # Twitter format
                '-1': 0,
                '0': 1,
                '1': 2,
            }
            self.id2label = {0: 'negative', 1: 'neutral', 2: 'positive'}
        elif num_classes == 4:
            # 4-class mode: negative, neutral, positive, conflict
            self.label2id = {
                'negative': 0,
                'neutral': 1,
                'positive': 2,
                'conflict': 3,
                # Twitter format
                '-1': 0,
                '0': 1,
                '1': 2,
            }
            self.id2label = {0: 'negative', 1: 'neutral', 2: 'positive', 3: 'conflict'}
        else:
            raise ValueError(f"num_classes must be 3 or 4, got {num_classes}")
    
    def get_label_id(self, label: str) -> int:
        """Convert label string to ID."""
        label = label.strip().lower()
        if label not in self.label2id:
            raise ValueError(f"Unknown label: {label}")
        return self.label2id[label]
    
    def get_label_name(self, label_id: int) -> str:
        """Convert label ID to name."""
        if label_id not in self.id2label:
            raise ValueError(f"Unknown label ID: {label_id}")
        return self.id2label[label_id]


def parse_semeval_file(file_path: str, label_mapper: LabelMapper) -> List[Dict]:
    """
    Parse SemEval TSV file format.
    
    Format: Each row contains 3 lines:
        Line 1: sentence with $T$ placeholder
        Line 2: target text
        Line 3: sentiment label
    
    Args:
        file_path: Path to TSV file
        label_mapper: Label mapper for converting labels to IDs
    
    Returns:
        List of dictionaries with keys: sentence_with_placeholder, target_text, label_id, original_sentence
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    examples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    # Process in groups of 3
    for i in range(0, len(lines), 3):
        if i + 2 >= len(lines):
            break
        
        sentence_with_placeholder = lines[i]
        target_text = lines[i + 1]
        label = lines[i + 2]
        
        # Skip conflict labels in 3-class mode
        if label.lower() == 'conflict' and label_mapper.num_classes == 3:
            continue
        
        # Reconstruct original sentence (replace $T$ with actual target)
        original_sentence = sentence_with_placeholder.replace('$T$', target_text)
        
        try:
            label_id = label_mapper.get_label_id(label)
        except ValueError as e:
            print(f"Warning: {e} in file {file_path}, skipping example")
            continue
        
        examples.append({
            'sentence_with_placeholder': sentence_with_placeholder,
            'target_text': target_text,
            'label_id': label_id,
            'original_sentence': original_sentence
        })
    
    return examples


def parse_twitter_file(file_path: str, label_mapper: LabelMapper) -> List[Dict]:
    """
    Parse Twitter raw file format.
    
    Format: Each row contains 3 lines:
        Line 1: sentence with $T$ placeholder
        Line 2: target text
        Line 3: sentiment score (-1, 0, 1)
    
    Args:
        file_path: Path to raw file
        label_mapper: Label mapper for converting labels to IDs
    
    Returns:
        List of dictionaries with keys: sentence_with_placeholder, target_text, label_id, original_sentence
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    examples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    # Process in groups of 3
    for i in range(0, len(lines), 3):
        if i + 2 >= len(lines):
            break
        
        sentence_with_placeholder = lines[i]
        target_text = lines[i + 1]
        label = lines[i + 2]
        
        # Reconstruct original sentence
        original_sentence = sentence_with_placeholder.replace('$T$', target_text)
        
        try:
            label_id = label_mapper.get_label_id(label)
        except ValueError as e:
            print(f"Warning: {e} in file {file_path}, skipping example")
            continue
        
        examples.append({
            'sentence_with_placeholder': sentence_with_placeholder,
            'target_text': target_text,
            'label_id': label_id,
            'original_sentence': original_sentence
        })
    
    return examples


def find_target_span(sentence: str, target_text: str, sentence_with_placeholder: str) -> Tuple[int, int]:
    """
    Find the character span (start, end) of the target in the original sentence.
    
    This uses the $T$ placeholder position to locate the target accurately.
    
    Args:
        sentence: Original sentence with target text
        target_text: The target/aspect text
        sentence_with_placeholder: Sentence with $T$ placeholder
    
    Returns:
        Tuple of (start_char, end_char) where end_char is exclusive
    
    Raises:
        ValueError: If target cannot be found
    """
    # Find the position of $T$ in the placeholder sentence
    placeholder_pos = sentence_with_placeholder.find('$T$')
    if placeholder_pos == -1:
        raise ValueError(f"No $T$ placeholder found in: {sentence_with_placeholder}")
    
    # Calculate where the target should be in the original sentence
    # The text before $T$ should be the same in both versions
    prefix = sentence_with_placeholder[:placeholder_pos]
    
    # Find this prefix in the original sentence
    prefix_pos = sentence.find(prefix)
    if prefix_pos == -1:
        # Try case-insensitive match
        prefix_pos = sentence.lower().find(prefix.lower())
        if prefix_pos == -1:
            raise ValueError(f"Could not align prefix '{prefix}' in sentence '{sentence}'")
    
    # The target should start right after the prefix
    start_char = prefix_pos + len(prefix)
    end_char = start_char + len(target_text)
    
    # Verify the target is actually there
    actual_target = sentence[start_char:end_char]
    if actual_target != target_text:
        # Try to find the target text directly in the sentence near the expected position
        # This handles cases with slight formatting differences
        search_start = max(0, start_char - 5)
        search_end = min(len(sentence), end_char + 5)
        search_region = sentence[search_start:search_end]
        
        target_pos_in_region = search_region.find(target_text)
        if target_pos_in_region != -1:
            start_char = search_start + target_pos_in_region
            end_char = start_char + len(target_text)
        else:
            raise ValueError(
                f"Target mismatch: expected '{target_text}' but found '{actual_target}' "
                f"in sentence '{sentence}'"
            )
    
    return start_char, end_char


def group_by_sentence(examples: List[Dict]) -> List[Dict]:
    """
    Group examples by their underlying sentence to create multi-target examples.
    
    Args:
        examples: List of single-target examples
    
    Returns:
        List of grouped examples, where each example contains:
            - sentence: str
            - targets: List[Dict] with keys: text, start, end, label
    """
    # Group by original sentence
    sentence_groups = defaultdict(list)
    
    for ex in examples:
        sentence = ex['original_sentence']
        sentence_groups[sentence].append(ex)
    
    # Create multi-target examples
    grouped_examples = []
    
    for sentence, group in sentence_groups.items():
        targets = []
        
        for ex in group:
            try:
                start, end = find_target_span(
                    sentence,
                    ex['target_text'],
                    ex['sentence_with_placeholder']
                )
                
                targets.append({
                    'text': ex['target_text'],
                    'start': start,
                    'end': end,
                    'label': ex['label_id']
                })
            except ValueError as e:
                print(f"Warning: Could not align target '{ex['target_text']}' in sentence '{sentence}': {e}")
                continue
        
        if targets:  # Only add if we have at least one valid target
            grouped_examples.append({
                'sentence': sentence,
                'targets': targets
            })
    
    return grouped_examples


def load_target_jsonl(file_path, label_mapper):
    """Read prepared aspect annotations without rediscovering target spans."""
    examples = []
    with open(file_path, encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            example = json.loads(line)
            sentence = example["sentence"]
            targets = []
            for target in example["targets"]:
                start, end, label = (target[key] for key in ("start", "end", "label"))
                if (
                    type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(sentence)
                    or sentence[start:end] != target["text"]
                    or type(label) is not int or not 0 <= label < 4
                ):
                    raise ValueError(f"{file_path}:{line_number}: invalid target span or sentiment label")
                if label < label_mapper.num_classes:
                    targets.append(target)
            if targets:
                examples.append(dict(example, targets=targets))
    if not examples:
        raise ValueError(f"No matching labeled targets found in {file_path}")
    return examples


def load_dataset(file_path: str, label_mapper: LabelMapper, format_type: str = 'auto') -> List[Dict]:
    """
    Load and parse a dataset file, grouping into multi-target examples.
    
    Args:
        file_path: Path to dataset file
        label_mapper: Label mapper
        format_type: 'auto', 'semeval', 'twitter', or 'jsonl'
    
    Returns:
        List of grouped multi-target examples
    """
    file_path = os.fspath(file_path)
    if format_type == 'jsonl' or (format_type == 'auto' and file_path.endswith('.jsonl')):
        return load_target_jsonl(file_path, label_mapper)

    # Auto-detect format
    if format_type == 'auto':
        if file_path.endswith('.tsv'):
            format_type = 'semeval'
        elif file_path.endswith('.raw'):
            format_type = 'twitter'
        else:
            raise ValueError(f"Cannot auto-detect format for file: {file_path}")
    
    # Parse based on format
    if format_type == 'semeval':
        examples = parse_semeval_file(file_path, label_mapper)
    elif format_type == 'twitter':
        examples = parse_twitter_file(file_path, label_mapper)
    else:
        raise ValueError(f"Unknown format type: {format_type}")
    
    # Group by sentence
    grouped_examples = group_by_sentence(examples)
    
    return grouped_examples


def get_dataset_stats(examples: List[Dict]) -> Dict:
    """
    Calculate statistics for a dataset.
    
    Args:
        examples: List of grouped examples
    
    Returns:
        Dictionary with statistics
    """
    total_examples = len(examples)
    total_targets = sum(len(ex['targets']) for ex in examples)
    
    single_target = sum(1 for ex in examples if len(ex['targets']) == 1)
    multi_target = sum(1 for ex in examples if len(ex['targets']) > 1)
    
    max_targets = max(len(ex['targets']) for ex in examples) if examples else 0
    
    # Label distribution
    label_counts = defaultdict(int)
    for ex in examples:
        for target in ex['targets']:
            label_counts[target['label']] += 1
    
    return {
        'total_sentences': total_examples,
        'total_targets': total_targets,
        'single_target_sentences': single_target,
        'multi_target_sentences': multi_target,
        'max_targets_per_sentence': max_targets,
        'avg_targets_per_sentence': total_targets / total_examples if total_examples > 0 else 0,
        'label_distribution': dict(label_counts)
    }


class ABSADataset(Dataset):
    """
    PyTorch Dataset for ABSA with multi-target support.
    
    Handles tokenization, target span alignment, and target mask creation.
    """
    
    def __init__(
        self,
        examples: List[Dict],
        tokenizer,
        max_seq_length: int = 128,
        label_mapper: Optional[LabelMapper] = None
    ):
        """
        Initialize dataset.
        
        Args:
            examples: List of grouped examples from load_dataset()
            tokenizer: HuggingFace tokenizer (DeBERTa)
            max_seq_length: Maximum sequence length
            label_mapper: Label mapper for converting IDs back to names
        """
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.label_mapper = label_mapper
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        """
        Get a single example with tokenization and target masks.
        
        Returns:
            Dictionary with:
                - input_ids: tokenized sentence
                - attention_mask: attention mask
                - target_masks: list of target masks (one per target)
                - labels: list of labels (one per target)
                - num_targets: number of targets in this example
                - sentence: original sentence (for debugging)
        """
        example = self.examples[idx]
        sentence = example['sentence']
        targets = example['targets']
        
        # Tokenize with offset mapping
        encoding = self.tokenizer(
            sentence,
            max_length=self.max_seq_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_offsets_mapping=True
        )
        
        # Extract tensors
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        offset_mapping = encoding['offset_mapping'].squeeze(0)
        
        # Create target masks for each target
        target_masks = []
        labels = []
        
        for target in targets:
            target_mask = self._create_target_mask(
                offset_mapping,
                target['start'],
                target['end']
            )
            target_masks.append(target_mask)
            labels.append(target['label'])
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'target_masks': torch.stack(target_masks),  # [num_targets, seq_len]
            'labels': torch.tensor(labels, dtype=torch.long),  # [num_targets]
            'num_targets': len(targets),
            'sentence': sentence  # for debugging/visualization
        }
    
    def _create_target_mask(
        self,
        offset_mapping: torch.Tensor,
        target_start: int,
        target_end: int
    ) -> torch.Tensor:
        """
        Create a binary mask indicating which tokens belong to the target.
        
        Args:
            offset_mapping: [seq_len, 2] tensor with (start, end) char positions
            target_start: Character start position of target
            target_end: Character end position of target
        
        Returns:
            Binary mask [seq_len] where 1 = target token, 0 = non-target
        """
        seq_len = offset_mapping.size(0)
        target_mask = torch.zeros(seq_len, dtype=torch.float)
        
        for i in range(seq_len):
            token_start, token_end = offset_mapping[i].tolist()
            
            # Skip special tokens (they have offset (0, 0))
            if token_start == 0 and token_end == 0:
                continue
            
            # Check if token overlaps with target span
            # Token is part of target if it overlaps with [target_start, target_end)
            if token_start < target_end and token_end > target_start:
                target_mask[i] = 1.0
        
        return target_mask


def collate_fn_multi_target(batch: List[Dict]) -> Dict:
    """
    Collate function for batching multi-target examples.
    
    Handles variable number of targets per example by padding.
    
    Args:
        batch: List of examples from ABSADataset
    
    Returns:
        Batched dictionary with:
            - input_ids: [batch_size, seq_len]
            - attention_mask: [batch_size, seq_len]
            - target_masks: [batch_size, max_targets, seq_len]
            - labels: [batch_size, max_targets]
            - target_valid_mask: [batch_size, max_targets] (1 = real target, 0 = padding)
            - num_targets: [batch_size] number of real targets per example
    """
    batch_size = len(batch)
    max_targets = max(item['num_targets'] for item in batch)
    seq_len = batch[0]['input_ids'].size(0)
    
    # Initialize padded tensors
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    
    # Pad target masks and labels
    target_masks = torch.zeros(batch_size, max_targets, seq_len)
    labels = torch.zeros(batch_size, max_targets, dtype=torch.long)
    target_valid_mask = torch.zeros(batch_size, max_targets)
    num_targets = torch.tensor([item['num_targets'] for item in batch], dtype=torch.long)
    
    for i, item in enumerate(batch):
        n_targets = item['num_targets']
        target_masks[i, :n_targets] = item['target_masks']
        labels[i, :n_targets] = item['labels']
        target_valid_mask[i, :n_targets] = 1.0
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'target_masks': target_masks,
        'labels': labels,
        'target_valid_mask': target_valid_mask,
        'num_targets': num_targets,
        'sentences': [item['sentence'] for item in batch]  # for debugging
    }
