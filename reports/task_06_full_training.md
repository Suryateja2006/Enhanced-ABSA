# Task 6: Full-Scale Training (Section 35)

**Date:** Started 2025-01-XX  
**Status:** 🔄 In Progress

## Objective

Train one final EnhancedTDBERT model per dataset/category combination on FULL training splits with complete hyperparameters:
- epochs: 6
- batch_size: 16
- learning_rate: 2e-5
- max_sequence_length: 128
- warmup_ratio: 0.1
- seed: 42

## Training Runs Required

| # | Dataset | Category | Status | Checkpoint Path | Notes |
|---|---------|----------|--------|-----------------|-------|
| 1 | Laptop | 3-way | ✅ Complete | outputs/best_model/laptop_3way/ | Already trained |
| 2 | Laptop | 4-way | 🔄 In Progress | outputs/best_model/laptop_4way/ | Model downloading |
| 3 | Restaurant | 3-way | ⏳ Queued | outputs/best_model/restaurant_3way/ | - |
| 4 | Restaurant | 4-way | ⏳ Queued | outputs/best_model/restaurant_4way/ | - |
| 5 | Twitter | 3-way | ⏳ Queued | outputs/best_model/twitter_3way/ | - |

## Training Commands

### Run 1: Laptop 3-way ✅
```bash
run_train.bat --dataset laptop_3way --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
```
Status: Already completed

### Run 2: Laptop 4-way (CURRENTLY RUNNING)
```bash
run_train.bat --dataset laptop_4way --num_classes 4 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
```
Status: Started, downloading DeBERTa model (371MB)

### Run 3: Restaurant 3-way
```bash
run_train.bat --dataset restaurant_3way --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
```

### Run 4: Restaurant 4-way
```bash
run_train.bat --dataset restaurant_4way --num_classes 4 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
```

### Run 5: Twitter 3-way
```bash
run_train.bat --dataset tweet --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5
```

## Code Updates Made

1. **Modified train.py** to save checkpoints per dataset:
   - Changed checkpoint directory from `outputs/checkpoints/` to `outputs/best_model/{dataset}/`
   - This satisfies Section 35 requirement for separate directories per run

2. **Updated requirements.txt** to include:
   - `tiktoken>=0.5.0` (required for DeBERTa tokenizer)
   - `sentencepiece>=0.1.99` (required for tokenizer conversion)

## Execution Log

### Run 1: Laptop 3-way
- **Start time:** Previously completed
- **Status:** ✅ Complete
- **Checkpoint:** outputs/best_model/laptop_3way/ (to be verified)
- **Results:** outputs/results_laptop_3way.json exists

### Run 2: Laptop 4-way
- **Start time:** 2025-01-XX (current session)
- **Status:** 🔄 Downloading model (371MB DeBERTa-v3-base)
- **Process ID:** Terminal 3
- **Expected duration:** ~15-30 minutes on GPU after download completes

### Run 3-5: Remaining datasets
- **Status:** Queued
- **Note:** Will execute sequentially after laptop_4way completes

## Time Estimates

Based on hardware and typical training times:

- **Model download:** ~5-10 minutes per run (371MB each, can be cached)
- **Training on GPU:** ~15-30 minutes per dataset (6 epochs)
- **Training on CPU:** ~2-4 hours per dataset
- **Total for 4 remaining runs:** 1-2 hours (GPU) or 8-16 hours (CPU)

## Notes

- Each run saves its checkpoint to a separate subdirectory as required by Section 35
- Training includes validation on dev set after each epoch
- Best model selected by validation Macro-F1
- All runs use seed=42 for reproducibility
- Progress bars show training/validation metrics
- Model download happens once per session and is cached

## User Action Required

The training for laptop_4way is currently running (Terminal 3). Once it completes:

1. Check the output with: `get_process_output terminalId:3`
2. Verify checkpoint saved to: `outputs/best_model/laptop_4way/best_model.pt`
3. Run the next dataset: `run_train.bat --dataset restaurant_3way --num_classes 3 --batch_size 16 --num_epochs 6 --learning_rate 2e-5`
4. Repeat for remaining datasets

Alternatively, let the current process complete and I can continue with the remaining runs in the next interaction.

