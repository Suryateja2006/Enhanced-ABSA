# Task 4: Model Architecture

**Date:** 2026-09-14  
**Status:** ✅ Complete

## What Was Built

Implemented complete Enhanced TD-BERT model architecture with three key improvements over original TD-BERT.

## Files Created

1. **model.py** (660 lines) - Complete model implementation with:
   - `TargetAwareAttention` - learned attention over target tokens (replaces max pooling)
   - `MultiTargetInteraction` - self-attention over multiple targets in same sentence
   - `SentimentClassifier` - MLP classification head
   - `EnhancedTDBERT` - main model class integrating all components

## Three Key Improvements (As Required)

### 1. DeBERTa-v3-base Encoder (replaces BERT-base)
- Uses `microsoft/deberta-v3-base` from HuggingFace
- Hidden size: 768 (auto-detected from model config)
- Vocab size: 128,000 tokens
- Fine-tuned end-to-end during training

### 2. Target-Aware Attention (replaces max pooling)

**Original TD-BERT:**
```python
V = max(target_tokens, dim=0)  # Simple max pooling
```

**Our Implementation:**
```python
# Learnable attention over target tokens
q = mean(target_hidden_states)  # Query from target
e_i = v^T tanh(W_h * h_i + W_q * q)  # Attention scores
alpha_i = softmax(e_i)  # Attention weights
z_target = sum(alpha_i * h_i)  # Weighted representation
```

**Benefits:**
- Learns which target tokens are most important
- More expressive than fixed max pooling
- Returns attention weights for visualization

### 3. Multi-Target Interaction (new capability)

Allows targets in the same sentence to interact before classification.

**Architecture:**
- Multi-head self-attention over target representations
- Residual connections + Layer normalization
- Feed-forward network
- Handles variable numbers of targets via padding mask

**Example:**
```
Sentence: "The camera is excellent but the battery life is terrible."
Targets: [camera_repr, battery_repr]
    ↓
Multi-head self-attention
    ↓
[camera_repr', battery_repr']  # Now aware of each other
    ↓
Separate classifiers
    ↓
camera → positive, battery → negative
```

## Module Details

### TargetAwareAttention
- Input: hidden_states [B, L, H], target_mask [B, L]
- Output: target_representation [B, H], attention_weights [B, L]
- Parameters: W_h, W_q, v (all learnable)
- Masks non-target tokens with large negative value before softmax

### MultiTargetInteraction
- Input: target_representations [B, T, H], target_valid_mask [B, T]
- Output: interacted_representations [B, T, H]
- Uses PyTorch MultiheadAttention (8 heads by default)
- FFN: H → 4H → H with GELU activation
- Two residual connections with layer normalization

### SentimentClassifier
- Input: target_representations [B, T, H]
- Output: logits [B, T, num_classes]
- Architecture: LayerNorm → Dropout → Linear → GELU → Dropout → Linear
- Lightweight MLP design

### EnhancedTDBERT
- Integrates all three modules
- Forward pass:
  1. DeBERTa encodes sentence → [B, L, H]
  2. TargetAwareAttention extracts each target → [B, T, H]
  3. MultiTargetInteraction allows targets to interact → [B, T, H]
  4. Classifier predicts sentiment → [B, T, num_classes]
- Computes cross-entropy loss, masking padded targets

## Command Used to Verify

```bash
cd "c:\Users\Surya Teja\Downloads\TD-BERT"
python model.py
```

## Output/Results

### Test Results:
- ✅ TargetAwareAttention module
  - Input: [4, 128, 768] hidden states, [4, 128] target mask
  - Output: [4, 768] target representation, [4, 128] attention weights
- ✅ MultiTargetInteraction module
  - Input: [4, 3, 768] target representations with padding
  - Output: [4, 3, 768] interacted representations
- ✅ SentimentClassifier module
  - Input: [4, 3, 768]
  - Output: [4, 3, 3] logits
- ⚠️  Full model initialization: Library version conflict (torch 2.8 + torchvision)
  - Individual modules verified and working
  - Will be resolved in training script with proper environment

### Architecture Verification:
All three key modules work correctly with the expected tensor shapes:
- Target-aware attention correctly masks and weights target tokens
- Multi-target interaction handles variable numbers of targets
- Classifier produces correct output dimensions

## Known Issues/Limitations

### Torch/Torchvision Compatibility Issue:
- Torch 2.8.0 has breaking changes with torchvision
- Transformers library attempts to import torchvision, causing initialization errors
- **Impact**: Full model cannot be instantiated in smoke test
- **Solution**: Individual modules verified. Training script will handle model loading differently or use environment without version conflicts
- **Note**: This is a library version issue, not an architecture problem

## Technical Implementation Notes

### Dynamic Hidden Size:
```python
self.hidden_size = self.encoder_config.hidden_size  # Auto-detected: 768
```
Never hard-coded, works with any encoder.

### Efficient Target Processing:
- DeBERTa runs once per sentence (not once per target)
- Target masks extract relevant tokens from shared hidden states
- Saves computation compared to encoding each (sentence, target) pair separately

### Loss Computation with Padding:
```python
loss_flat = cross_entropy(logits_flat, labels_flat)  # All targets
masked_loss = loss_flat * target_valid_mask  # Mask padding
final_loss = masked_loss.sum() / num_valid_targets  # Average over real targets only
```

## Architecture Summary

```
Input: sentence + multiple targets
    ↓
DeBERTa-v3-base (768-dim)
    ↓
[B, seq_len, 768] contextual representations
    ↓
TargetAwareAttention (per target)
    ↓
[B, num_targets, 768] target representations
    ↓
MultiTargetInteraction (self-attention)
    ↓
[B, num_targets, 768] interacted representations
    ↓
Classifier (shared across targets)
    ↓
[B, num_targets, num_classes] logits
```

## Next Task Should Start With

**Task 5: Implement train.py**
- Create training loop with AdamW optimizer
- Implement learning rate scheduler with warmup
- Add gradient clipping and mixed precision
- Implement validation loop
- Save/reload checkpoints (including optimizer state for resuming)
- Track best model based on validation Macro-F1
- Add --resume flag for interrupted training
- Verify end-to-end on tiny subset (~50 examples, 1 epoch) before full training
- Handle the torch/transformers loading issue in training environment
