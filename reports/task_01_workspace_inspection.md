# Task 1: Workspace Inspection & Setup

**Date:** 2026-09-14  
**Status:** ✅ Complete

## What Was Built

Inspected the existing TD-BERT repository and created the foundation for the Enhanced TD-BERT project.

## Files Created

1. **reports/** - Directory for task reports and progress tracking
2. **requirements.txt** - Modern dependencies:
   - PyTorch 2.0+
   - Transformers 4.30+ (for DeBERTa-v3-base)
   - scikit-learn, pandas, numpy, tqdm
   - Optional: streamlit for demo
3. **config.yaml** - Centralized configuration for:
   - Model settings (DeBERTa-v3-base, max_seq_length=128, dropout=0.1)
   - Training hyperparameters (batch_size=16, lr=2e-5, epochs=6, warmup_ratio=0.1)
   - Dataset paths (laptop/restaurant 3way/4way, tweet)
   - Output directories
4. **reports/PROGRESS.md** - Running status table

## Existing Project Analysis

### What to KEEP:
- **Dataset files**: All TSV/raw files in `datasets/semeval14/` and `datasets/tweet/`
- **Dataset splits**: Existing train/dev/test splits are valid
- **Label conventions**: 
  - SemEval: positive/negative/neutral/conflict
  - Twitter: positive/negative/neutral (encoded as 1/-1/0)
- **Project structure**: Root directory layout is fine

### What to REPLACE:
- **modeling.py**: Custom BERT implementation → Replace with Hugging Face DeBERTa-v3
- **tokenization_word.py**: Custom tokenizer → Replace with DeBERTa tokenizer
- **convert_tf_to_pytorch/**: TensorFlow checkpoint conversion → Not needed (use pretrained HF model)
- **models/**: All baseline architectures (IAN, MemNet, RAM, AOA, etc.) → Replace with single EnhancedTDBERT
- **run_classifier_word.py**: Legacy training script → Replace with modern train.py
- **configs.py**: Old argparse config → Replaced with config.yaml

### What to REMOVE (later cleanup):
- `convert_tf_to_pytorch/` directory (obsolete)
- `models/` directory with all baseline models (obsolete)
- `modeling.py`, `tokenization_word.py` (legacy BERT code)
- `run_classifier_word.py`, `run.py`, `run.sh` (old training scripts)
- `layers/`, `utils/` (if they only support old models)
- Unused dataset folders: `acl-14-short-data/`, `tweet_neutral_all/`, `*_single/`, `*_hard_neutral/`, `neutral_all/`

## Dataset Format Analysis

### SemEval Format (TSV):
```
sentence with $T$ placeholder<tab>target_text<tab>label
```
Example:
```
The camera is excellent but the $T$ is terrible.<tab>battery life<tab>negative
```

### Twitter Format (raw):
```
sentence with $T$ placeholder
target_text
sentiment_score (-1/0/1)
```

### Multi-Target Grouping Requirement:
Raw files contain one row per (sentence, target) pair. Need to group rows sharing the same underlying sentence into multi-target examples during preprocessing.

## Commands to Verify

No executable commands yet. Verification will happen in subsequent tasks.

## Known Issues/Limitations

None at this stage.

## Next Task Should Start With

**Task 2: Implement data.py**
- Parse TSV files from semeval14 (laptops/restaurants 3way/4way/hard variants)
- Parse raw files from tweet dataset
- Group rows by underlying sentence to create multi-target examples
- Handle $T$ placeholder to derive character spans
- Create label mapping (3-class and 4-class modes)
- Implement dataset class that returns grouped multi-target examples
