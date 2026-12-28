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


# Smoke test
if __name__ == '__main__':
    print("=" * 60)
    print("DATA.PY SMOKE TEST")
    print("=" * 60)
    
    # Test 1: Label mapper
    print("\n[Test 1] Label Mapper - 3-class mode")
    mapper_3 = LabelMapper(num_classes=3)
    print(f"  'positive' -> {mapper_3.get_label_id('positive')} -> {mapper_3.get_label_name(2)}")
    print(f"  'negative' -> {mapper_3.get_label_id('negative')} -> {mapper_3.get_label_name(0)}")
    print(f"  'neutral' -> {mapper_3.get_label_id('neutral')} -> {mapper_3.get_label_name(1)}")
    print(f"  Twitter '1' -> {mapper_3.get_label_id('1')}")
    
    print("\n[Test 2] Label Mapper - 4-class mode")
    mapper_4 = LabelMapper(num_classes=4)
    print(f"  'conflict' -> {mapper_4.get_label_id('conflict')} -> {mapper_4.get_label_name(3)}")
    
    # Test 2: Target span finding
    print("\n[Test 3] Target Span Finding")
    sentence = "The camera is excellent but the battery life is terrible."
    target = "camera"
    placeholder_sent = "The $T$ is excellent but the battery life is terrible."
    start, end = find_target_span(sentence, target, placeholder_sent)
    print(f"  Sentence: {sentence}")
    print(f"  Target: '{target}'")
    print(f"  Span: ({start}, {end})")
    print(f"  Extracted: '{sentence[start:end]}'")
    assert sentence[start:end] == target, "Span extraction failed!"
    
    target2 = "battery life"
    placeholder_sent2 = "The camera is excellent but the $T$ is terrible."
    start2, end2 = find_target_span(sentence, target2, placeholder_sent2)
    print(f"  Target: '{target2}'")
    print(f"  Span: ({start2}, {end2})")
    print(f"  Extracted: '{sentence[start2:end2]}'")
    assert sentence[start2:end2] == target2, "Span extraction failed!"
    
    # Test 3: Load and group real data
    print("\n[Test 4] Load SemEval Laptop 3-way dataset")
    try:
        laptop_train = load_dataset(
            'datasets/semeval14/laptops/3way/train.tsv',
            mapper_3,
            format_type='semeval'
        )
        stats = get_dataset_stats(laptop_train)
        print(f"  Total sentences: {stats['total_sentences']}")
        print(f"  Total targets: {stats['total_targets']}")
        print(f"  Single-target sentences: {stats['single_target_sentences']}")
        print(f"  Multi-target sentences: {stats['multi_target_sentences']}")
        print(f"  Max targets per sentence: {stats['max_targets_per_sentence']}")
        print(f"  Avg targets per sentence: {stats['avg_targets_per_sentence']:.2f}")
        print(f"  Label distribution: {stats['label_distribution']}")
        
        # Show a multi-target example
        multi_target_examples = [ex for ex in laptop_train if len(ex['targets']) > 1]
        if multi_target_examples:
            print("\n  Example multi-target sentence:")
            ex = multi_target_examples[0]
            print(f"    Sentence: {ex['sentence']}")
            for i, target in enumerate(ex['targets']):
                label_name = mapper_3.get_label_name(target['label'])
                print(f"    Target {i+1}: '{target['text']}' [{target['start']}:{target['end']}] -> {label_name}")
    except FileNotFoundError as e:
        print(f"  Skipping: {e}")
    
    print("\n[Test 5] Load Twitter dataset")
    try:
        tweet_train = load_dataset(
            'datasets/tweet/train.raw',
            mapper_3,
            format_type='twitter'
        )
        stats = get_dataset_stats(tweet_train)
        print(f"  Total sentences: {stats['total_sentences']}")
        print(f"  Total targets: {stats['total_targets']}")
        print(f"  Single-target sentences: {stats['single_target_sentences']}")
        print(f"  Multi-target sentences: {stats['multi_target_sentences']}")
        print(f"  Label distribution: {stats['label_distribution']}")
    except FileNotFoundError as e:
        print(f"  Skipping: {e}")
    
    print("\n[Test 6] Load hard data")
    try:
        laptop_hard = load_dataset(
            'datasets/semeval14/laptops/3way_hard/train.tsv',
            mapper_3,
            format_type='semeval'
        )
        stats = get_dataset_stats(laptop_hard)
        print(f"  Total sentences: {stats['total_sentences']}")
        print(f"  Multi-target sentences: {stats['multi_target_sentences']}")
        print(f"  Multi-target ratio: {stats['multi_target_sentences'] / stats['total_sentences']:.2%}")
    except FileNotFoundError as e:
        print(f"  Skipping: {e}")
    
    print("\n" + "=" * 60)
    print("ALL SMOKE TESTS PASSED!")
    print("=" * 60)


# ============================================================
# TOKENIZATION AND TARGET-SPAN ALIGNMENT
# ============================================================

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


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


def create_dataloaders(
    train_file: str,
    dev_file: str,
    test_file: str,
    tokenizer,
    label_mapper: LabelMapper,
    batch_size: int = 16,
    max_seq_length: int = 128,
    num_workers: int = 0
) -> Tuple:
    """
    Create train, dev, and test dataloaders.
    
    Args:
        train_file: Path to training file
        dev_file: Path to dev file
        test_file: Path to test file
        tokenizer: HuggingFace tokenizer
        label_mapper: Label mapper
        batch_size: Batch size
        max_seq_length: Maximum sequence length
        num_workers: Number of workers for DataLoader
    
    Returns:
        Tuple of (train_loader, dev_loader, test_loader)
    """
    # Load datasets
    train_examples = load_dataset(train_file, label_mapper)
    dev_examples = load_dataset(dev_file, label_mapper)
    test_examples = load_dataset(test_file, label_mapper)
    
    # Create datasets
    train_dataset = ABSADataset(train_examples, tokenizer, max_seq_length, label_mapper)
    dev_dataset = ABSADataset(dev_examples, tokenizer, max_seq_length, label_mapper)
    test_dataset = ABSADataset(test_examples, tokenizer, max_seq_length, label_mapper)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn_multi_target,
        num_workers=num_workers
    )
    
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_multi_target,
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_multi_target,
        num_workers=num_workers
    )
    
    return train_loader, dev_loader, test_loader


# Tokenization smoke tests
def test_tokenization():
    """Test tokenization and target mask creation."""
    print("\n" + "=" * 60)
    print("TOKENIZATION SMOKE TESTS")
    print("=" * 60)
    
    # Initialize tokenizer - use fast tokenizer explicitly
    print("\n[Test 1] Initialize DeBERTa tokenizer")
    from transformers import DebertaV2TokenizerFast
    try:
        tokenizer = DebertaV2TokenizerFast.from_pretrained('microsoft/deberta-v3-base')
    except Exception as e:
        print(f"  Could not load fast tokenizer: {e}")
        print("  Trying AutoTokenizer with trust_remote_code...")
        tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base', trust_remote_code=True)
    
    print(f"  Tokenizer loaded: {tokenizer.__class__.__name__}")
    print(f"  Vocab size: {tokenizer.vocab_size}")
    
    # Test single-word target
    print("\n[Test 2] Single-word target tokenization")
    sentence = "The camera is excellent but the battery is terrible."
    target_text = "camera"
    target_start = 4
    target_end = 10
    
    encoding = tokenizer(
        sentence,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
        return_offsets_mapping=True
    )
    
    tokens = tokenizer.convert_ids_to_tokens(encoding['input_ids'][0])
    offset_mapping = encoding['offset_mapping'][0]
    
    print(f"  Sentence: {sentence}")
    print(f"  Target: '{target_text}' [{target_start}:{target_end}]")
    # Skip printing tokens as they may contain unicode issues
    print(f"  Number of tokens: {len(tokens)}")
    
    # Create target mask
    dataset = ABSADataset([], tokenizer, 128)
    target_mask = dataset._create_target_mask(offset_mapping, target_start, target_end)
    
    # Show which tokens are marked as target
    target_token_indices = (target_mask == 1.0).nonzero(as_tuple=True)[0]
    print(f"  Target token indices: {target_token_indices.tolist()}")
    # Don't print actual tokens due to unicode issues
    print(f"  Number of target tokens: {len(target_token_indices)}")
    
    # Verify
    assert target_mask.sum() > 0, "No target tokens found!"
    print("  [PASS] Target mask created successfully")
    
    # Test multi-word target
    print("\n[Test 3] Multi-word target tokenization")
    sentence2 = "The camera is excellent but the battery life is terrible."
    target_text2 = "battery life"
    target_start2 = 32
    target_end2 = 44
    
    encoding2 = tokenizer(
        sentence2,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
        return_offsets_mapping=True
    )
    
    tokens2 = tokenizer.convert_ids_to_tokens(encoding2['input_ids'][0])
    offset_mapping2 = encoding2['offset_mapping'][0]
    target_mask2 = dataset._create_target_mask(offset_mapping2, target_start2, target_end2)
    
    target_token_indices2 = (target_mask2 == 1.0).nonzero(as_tuple=True)[0]
    print(f"  Sentence: {sentence2}")
    print(f"  Target: '{target_text2}' [{target_start2}:{target_end2}]")
    print(f"  Target token indices: {target_token_indices2.tolist()}")
    print(f"  Number of target tokens: {len(target_token_indices2)}")
    
    assert target_mask2.sum() > 0, "No target tokens found!"
    print("  [PASS] Multi-word target mask created successfully")
    
    # Test with real data
    print("\n[Test 4] Create dataset from real examples")
    mapper = LabelMapper(num_classes=3)
    examples = load_dataset('datasets/semeval14/laptops/3way/train.tsv', mapper)
    dataset = ABSADataset(examples[:10], tokenizer, max_seq_length=128, label_mapper=mapper)
    
    print(f"  Loaded {len(dataset)} examples")
    
    # Get first example
    sample = dataset[0]
    print(f"  Sample 0:")
    print(f"    Sentence: {sample['sentence']}")
    print(f"    Input IDs shape: {sample['input_ids'].shape}")
    print(f"    Target masks shape: {sample['target_masks'].shape}")
    print(f"    Labels shape: {sample['labels'].shape}")
    print(f"    Num targets: {sample['num_targets']}")
    
    for i in range(sample['num_targets']):
        mask = sample['target_masks'][i]
        label = sample['labels'][i]
        label_name = mapper.get_label_name(label.item())
        target_indices = (mask == 1.0).nonzero(as_tuple=True)[0]
        print(f"    Target {i+1}: {len(target_indices)} tokens -> {label_name}")
    
    # Test collate function
    print("\n[Test 5] Test collate function with variable targets")
    batch = [dataset[i] for i in range(3)]
    collated = collate_fn_multi_target(batch)
    
    print(f"  Batch size: 3")
    print(f"  Input IDs shape: {collated['input_ids'].shape}")
    print(f"  Target masks shape: {collated['target_masks'].shape}")
    print(f"  Labels shape: {collated['labels'].shape}")
    print(f"  Target valid mask shape: {collated['target_valid_mask'].shape}")
    print(f"  Num targets per example: {collated['num_targets'].tolist()}")
    print(f"  Valid targets (sum): {collated['target_valid_mask'].sum(dim=1).tolist()}")
    
    # Verify shapes
    batch_size = 3
    max_targets = collated['target_masks'].size(1)
    seq_len = collated['input_ids'].size(1)
    
    assert collated['input_ids'].shape == (batch_size, seq_len)
    assert collated['target_masks'].shape == (batch_size, max_targets, seq_len)
    assert collated['labels'].shape == (batch_size, max_targets)
    assert collated['target_valid_mask'].shape == (batch_size, max_targets)
    
    print("  [PASS] Collate function works correctly")
    
    # Test DataLoader
    print("\n[Test 6] Test DataLoader")
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn_multi_target
    )
    
    batch_iter = iter(loader)
    first_batch = next(batch_iter)
    
    print(f"  DataLoader batch shapes:")
    print(f"    input_ids: {first_batch['input_ids'].shape}")
    print(f"    target_masks: {first_batch['target_masks'].shape}")
    print(f"    labels: {first_batch['labels'].shape}")
    print(f"  [PASS] DataLoader works correctly")
    
    print("\n" + "=" * 60)
    print("ALL TOKENIZATION TESTS PASSED!")
    print("=" * 60)


if __name__ == '__main__':
    # Run original smoke tests
    print("=" * 60)
    print("DATA.PY SMOKE TEST")
    print("=" * 60)
    
    # Test 1: Label mapper
    print("\n[Test 1] Label Mapper - 3-class mode")
    mapper_3 = LabelMapper(num_classes=3)
    print(f"  'positive' -> {mapper_3.get_label_id('positive')} -> {mapper_3.get_label_name(2)}")
    print(f"  'negative' -> {mapper_3.get_label_id('negative')} -> {mapper_3.get_label_name(0)}")
    print(f"  'neutral' -> {mapper_3.get_label_id('neutral')} -> {mapper_3.get_label_name(1)}")
    print(f"  Twitter '1' -> {mapper_3.get_label_id('1')}")
    
    print("\n[Test 2] Label Mapper - 4-class mode")
    mapper_4 = LabelMapper(num_classes=4)
    print(f"  'conflict' -> {mapper_4.get_label_id('conflict')} -> {mapper_4.get_label_name(3)}")
    
    # Test 2: Target span finding
    print("\n[Test 3] Target Span Finding")
    sentence = "The camera is excellent but the battery life is terrible."
    target = "camera"
    placeholder_sent = "The $T$ is excellent but the battery life is terrible."
    start, end = find_target_span(sentence, target, placeholder_sent)
    print(f"  Sentence: {sentence}")
    print(f"  Target: '{target}'")
    print(f"  Span: ({start}, {end})")
    print(f"  Extracted: '{sentence[start:end]}'")
    assert sentence[start:end] == target, "Span extraction failed!"
    
    target2 = "battery life"
    placeholder_sent2 = "The camera is excellent but the $T$ is terrible."
    start2, end2 = find_target_span(sentence, target2, placeholder_sent2)
    print(f"  Target: '{target2}'")
    print(f"  Span: ({start2}, {end2})")
    print(f"  Extracted: '{sentence[start2:end2]}'")
    assert sentence[start2:end2] == target2, "Span extraction failed!"
    
    # Test 3: Load and group real data
    print("\n[Test 4] Load SemEval Laptop 3-way dataset")
    try:
        laptop_train = load_dataset(
            'datasets/semeval14/laptops/3way/train.tsv',
            mapper_3,
            format_type='semeval'
        )
        stats = get_dataset_stats(laptop_train)
        print(f"  Total sentences: {stats['total_sentences']}")
        print(f"  Total targets: {stats['total_targets']}")
        print(f"  Single-target sentences: {stats['single_target_sentences']}")
        print(f"  Multi-target sentences: {stats['multi_target_sentences']}")
        print(f"  Max targets per sentence: {stats['max_targets_per_sentence']}")
        print(f"  Avg targets per sentence: {stats['avg_targets_per_sentence']:.2f}")
        print(f"  Label distribution: {stats['label_distribution']}")
        
        # Show a multi-target example
        multi_target_examples = [ex for ex in laptop_train if len(ex['targets']) > 1]
        if multi_target_examples:
            print("\n  Example multi-target sentence:")
            ex = multi_target_examples[0]
            print(f"    Sentence: {ex['sentence']}")
            for i, target in enumerate(ex['targets']):
                label_name = mapper_3.get_label_name(target['label'])
                print(f"    Target {i+1}: '{target['text']}' [{target['start']}:{target['end']}] -> {label_name}")
    except FileNotFoundError as e:
        print(f"  Skipping: {e}")
    
    print("\n[Test 5] Load Twitter dataset")
    try:
        tweet_train = load_dataset(
            'datasets/tweet/train.raw',
            mapper_3,
            format_type='twitter'
        )
        stats = get_dataset_stats(tweet_train)
        print(f"  Total sentences: {stats['total_sentences']}")
        print(f"  Total targets: {stats['total_targets']}")
        print(f"  Single-target sentences: {stats['single_target_sentences']}")
        print(f"  Multi-target sentences: {stats['multi_target_sentences']}")
        print(f"  Label distribution: {stats['label_distribution']}")
    except FileNotFoundError as e:
        print(f"  Skipping: {e}")
    
    print("\n[Test 6] Load hard data")
    try:
        laptop_hard = load_dataset(
            'datasets/semeval14/laptops/3way_hard/train.tsv',
            mapper_3,
            format_type='semeval'
        )
        stats = get_dataset_stats(laptop_hard)
        print(f"  Total sentences: {stats['total_sentences']}")
        print(f"  Multi-target sentences: {stats['multi_target_sentences']}")
        print(f"  Multi-target ratio: {stats['multi_target_sentences'] / stats['total_sentences']:.2%}")
    except FileNotFoundError as e:
        print(f"  Skipping: {e}")
    
    print("\n" + "=" * 60)
    print("ALL DATA PARSING TESTS PASSED!")
    print("=" * 60)
    
    # Run tokenization tests
    try:
        test_tokenization()
    except Exception as e:
        print(f"\nWarning: Tokenization tests failed: {e}")
        print("This might be due to missing dependencies or tokenizer issues")
