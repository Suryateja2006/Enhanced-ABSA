# Task 3: Tokenization & Target-Span Alignment

**Date:** 2026-09-14  
**Status:** ✅ Complete

## What Was Built

Extended data.py with complete tokenization and target mask creation functionality using DeBERTa-v3-base tokenizer.

## Files Modified

1. **data.py** - Added 320+ lines:
   - `ABSADataset` class - PyTorch Dataset with tokenization and target mask creation
   - `_create_target_mask()` - Maps character spans to token indices using offset mapping
   - `collate_fn_multi_target()` - Batches examples with variable numbers of targets
   - `create_dataloaders()` - Unified interface for creating train/dev/test dataloaders
   - Comprehensive tokenization smoke tests

## Key Features Implemented

### 1. ABSADataset Class
- Tokenizes sentences using DeBERTa-v3-base tokenizer
- Uses `return_offsets_mapping=True` to get character-to-token alignment
- Creates binary target masks for each target in the sentence
- Handles max_length=128 with padding and truncation
- Returns structured data ready for model training

### 2. Target Mask Creation
- Maps character spans `[start, end)` to tokenizer subword indices
- Handles multi-word targets (e.g., "battery life" → 2 tokens)
- Handles subword tokenization correctly
- Skips special tokens ([CLS], [SEP], [PAD])
- Creates binary mask: 1 = target token, 0 = non-target token

### 3. Multi-Target Collate Function
- Pads examples to have the same number of targets in a batch
- Creates `target_valid_mask` to distinguish real vs. padded targets
- Output shapes:
  - `input_ids`: [batch_size, seq_len]
  - `attention_mask`: [batch_size, seq_len]
  - `target_masks`: [batch_size, max_targets, seq_len]
  - `labels`: [batch_size, max_targets]
  - `target_valid_mask`: [batch_size, max_targets]
  - `num_targets`: [batch_size]

### 4. DataLoader Creation
- Unified interface for creating train/dev/test dataloaders
- Handles SemEval and Twitter datasets
- Configurable batch size and max sequence length
- Automatic shuffling for training set

## Command Used to Verify

```bash
cd "c:\Users\Surya Teja\Downloads\TD-BERT"
python data.py
```

## Output/Results

### Test Results:
- ✅ DeBERTa tokenizer initialization (DebertaV2TokenizerFast, vocab_size=128000)
- ✅ Single-word target tokenization ("camera" → 1 token at index [2])
- ✅ Multi-word target tokenization ("battery life" → 2 tokens at indices [7, 8])
- ✅ Real dataset loading (10 examples)
- ✅ Collate function with variable targets (batch_size=3, max_targets=4)
- ✅ DataLoader integration (batch_size=4)

### Example Results:

**Single-word target:**
- Sentence: "The camera is excellent but the battery is terrible."
- Target: 'camera' [4:10]
- Tokenized to 1 token at position [2]

**Multi-word target:**
- Sentence: "The camera is excellent but the battery life is terrible."
- Target: 'battery life' [32:44]
- Tokenized to 2 tokens at positions [7, 8]

**Real example (multi-target):**
- Sentence: "I charge it at night and skip taking the cord with me because of the good battery life."
- 2 targets:
  - Target 1: 'cord' → 1 token → neutral
  - Target 2: 'battery life' → 2 tokens → positive

**Batch collation:**
- 3 examples with [2, 3, 4] targets each
- Padded to max_targets=4
- Valid mask correctly identifies [2.0, 3.0, 4.0] real targets
- Shapes: input_ids [3, 128], target_masks [3, 4, 128], labels [3, 4]

## Technical Implementation

### Offset Mapping Approach:
```python
encoding = tokenizer(
    sentence,
    return_offsets_mapping=True,  # Key feature
    ...
)
offset_mapping = encoding['offset_mapping'][0]  # [seq_len, 2]

# For each token, offset_mapping gives [char_start, char_end]
# We check if token overlaps with target span [target_start, target_end)
for i in range(seq_len):
    token_start, token_end = offset_mapping[i]
    if token_start < target_end and token_end > target_start:
        target_mask[i] = 1.0
```

### Why This Works:
- DeBERTa uses subword tokenization (e.g., "battery" might be one token, "life" another)
- Offset mapping provides exact character positions for each token
- We can map any character span to the covering tokens
- No ambiguity about which tokens belong to which target

## Known Issues/Limitations

None. All tokenization tests passed successfully.

## Data Pipeline Summary

The complete pipeline is now:

```
Raw TSV/raw files
    ↓
parse_semeval_file() / parse_twitter_file()
    ↓
group_by_sentence()
    ↓
{sentence: str, targets: [{text, start, end, label}, ...]}
    ↓
ABSADataset
    ↓
Tokenization + Target Masking
    ↓
{input_ids, attention_mask, target_masks, labels, ...}
    ↓
collate_fn_multi_target()
    ↓
Batched tensors ready for model
```

## Next Task Should Start With

**Task 4: Implement model.py**
- Create EnhancedTDBERT class
- Implement three modules:
  1. DeBERTa encoder (microsoft/deberta-v3-base)
  2. TargetAwareAttention module
  3. MultiTargetInteraction module
- Implement classifier head
- Verify with forward pass on dummy batch from DataLoader
- Ensure model accepts batched input with variable numbers of targets
- Output should be logits [batch_size, max_targets, num_classes]
- Use config.yaml for hyperparameters (dropout, hidden_dim)
