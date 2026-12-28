# Enhanced TD-BERT for Aspect-Based Sentiment Analysis

An improved implementation of Target-Dependent BERT (TD-BERT) for Aspect-Based Sentiment Analysis (ABSA) with three key architectural improvements.

## Overview

This project implements an enhanced version of the TD-BERT model described in:

> Gao, Z., Feng, A., Song, X., & Wu, X. (2019). Target-dependent sentiment classification with BERT. IEEE Access, 7, 154290-154299.

**Three Key Improvements:**

1. **DeBERTa-v3-base encoder** (replaces BERT-base) - More powerful pretrained model with 768-dim hidden states
2. **Target-aware attention** (replaces max pooling) - Learnable attention mechanism over target tokens
3. **Multi-target interaction** (new capability) - Allows targets in the same sentence to interact via self-attention

## Architecture

### Original TD-BERT
```
Sentence → BERT → Target tokens → Max pooling → Classifier → Sentiment
```

### Enhanced TD-BERT
```
Sentence
    ↓
DeBERTa-v3-base (768-dim)
    ↓
Target-aware attention (per target)
    ↓
Multi-target interaction (self-attention)
    ↓
Classifier
    ↓
Sentiment (per target)
```

## Key Features

- **Multi-target support**: Handles sentences with multiple aspects/targets
- **Learned attention**: Target-aware attention learns which tokens are most important
- **Target interaction**: Targets in same sentence can influence each other's predictions
- **Efficient processing**: Encodes sentence once, extracts multiple targets from shared representations
- **Production-ready**: Includes training, evaluation, inference, and checkpointing

## Requirements

### Environment Issue ⚠️

**Issue Resolved!** The torch 2.8/torchvision compatibility issue has been fixed.

### Working Environment

**Verified Compatible Versions:**
```bash
pip install torch==2.0.1 torchvision==0.15.2
pip install transformers==4.30.0 "numpy<2.0" protobuf==3.20.3
pip install scikit-learn pandas tqdm pyyaml
```

**Important:** Set this environment variable before running:
```bash
# Windows
set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# Linux/Mac
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

**Easy Way:** Use the provided wrapper script:
```bash
# Windows
scripts\run_train.bat --dataset laptop_3way --batch_size 16

# The wrapper script automatically sets required environment variables
```

### Hardware

- **Minimum**: CPU, 8GB RAM
- **Recommended**: GPU (CUDA), 16GB RAM
- **Training time**: 
  - CPU: 2-4 hours per dataset
  - GPU: 15-30 minutes per dataset

## Installation

1. Clone or download this repository
2. Install dependencies (see Requirements above)
3. Datasets are already included in `datasets/` directory

## Datasets

Three English datasets are supported:

1. **SemEval-2014 Laptop** (3-way and 4-way)
   - Train: 1,494 sentences, 2,313 targets
   - Multi-target ratio: 34.87%
   
2. **SemEval-2014 Restaurant** (3-way and 4-way)
   - Train: Similar size to Laptop
   - Multi-target scenarios with contrastive sentiments

3. **Twitter**
   - Train: 6,242 sentences
   - Mostly single-target (99.9%)

**Sentiment Classes:**
- **3-way**: negative, neutral, positive
- **4-way**: negative, neutral, positive, conflict

## Usage

### Training

**Using the wrapper script (recommended on Windows):**
```bash
scripts\run_train.bat --dataset laptop_3way --batch_size 16 --num_epochs 6
```

**Direct command (set environment variable first):**
```bash
# Windows
set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python train.py --dataset laptop_3way --batch_size 16 --num_epochs 6

# Linux/Mac
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python train.py --dataset laptop_3way --batch_size 16 --num_epochs 6
```

Train on Restaurant (3-way):
```bash
scripts\run_train.bat --dataset restaurant_3way --batch_size 16 --num_epochs 6
```

Train on Twitter:
```bash
scripts\run_train.bat --dataset tweet --batch_size 16 --num_epochs 6
```

**Key arguments:**
- `--dataset`: laptop_3way, laptop_4way, restaurant_3way, restaurant_4way, tweet
- `--batch_size`: Batch size (default: 16)
- `--num_epochs`: Number of epochs (default: 6)
- `--learning_rate`: Learning rate (default: 2e-5)
- `--dropout`: Dropout probability (default: 0.1)
- `--max_seq_length`: Max sequence length (default: 128)
- `--output_dir`: Output directory (default: outputs)
- `--seed`: Random seed (default: 42)

### Train one model across all domains

```powershell
python train.py --dataset all_domains --max_seq_length 96 --batch_size 12 --gradient_accumulation_steps 2 --num_epochs 5
```

This trains one four-label model on the Laptop and Restaurant four-way data and Twitter. A grouped validation fold comes from the original training pool, and official gold splits are reserved for final evaluation. Checkpoint selection uses the mean validation macro-F1 across the three domains. The selected checkpoint is written to `outputs/models/all_domains/best_model.pt`, and overall, per-domain, and per-class test results go to `outputs/results_all_domains.json`.

### Resume Training

```bash
python train.py --dataset laptop_3way --resume outputs/models/laptop_3way/best_model.pt
```

### Test Training Pipeline (Tiny Subset)

**Verified to work!** Test the complete pipeline on a small subset:

```bash
scripts\run_train.bat --tiny_subset
```
- Uses 50 train, 20 dev, 20 test examples
- Completes in ~2 minutes on CPU
- Verifies entire pipeline end-to-end
- Expected output: Training completes with metrics displayed

### Evaluation (After Training)

The training script automatically evaluates on the test set after training completes. Results are saved to `outputs/results_{dataset}.json`.

### Inference

**Single-target prediction:**
```bash
python predict.py --checkpoint outputs/models/laptop_3way/best_model.pt \
                  --sentence "The camera is excellent but the battery life is terrible." \
                  --targets camera
```

**Multi-target prediction:**
```bash
python predict.py --checkpoint outputs/models/laptop_3way/best_model.pt \
                  --sentence "The camera is excellent but the battery life is terrible." \
                  --targets camera "battery life"
```

Expected output:
```
Predictions:

  Target 1: camera
    Prediction: positive
    Confidence: 0.9234

  Target 2: battery life
    Prediction: negative
    Confidence: 0.8901
```

**Save results to JSON:**
```bash
python predict.py --checkpoint outputs/models/laptop_3way/best_model.pt \
                  --sentence "Great screen but poor keyboard" \
                  --targets screen keyboard \
                  --output predictions.json
```

### Web workspace

The standalone website provides a responsive analysis form, per-target results and class scores, JSON export, and a benchmark view backed by the Task 7 evaluation data. From the repository root with your model environment active:

```powershell
python -m pip install -r web/requirements.txt
python run.py web --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The Model picker defaults to All domains when its checkpoint is available. The first analysis loads the selected checkpoint from `outputs/models/`. The [website guide](web/README.md) covers the API, deployment steps, and model research roadmap.

### Choose a model from the command line

```powershell
python run.py models
python run.py predict --model all_domains --sentence "The screen is sharp, but the battery is weak." --targets screen battery
python run.py evaluate --model all_domains
```

The registry includes `all_domains`, `laptop_3way`, `laptop_4way`, `restaurant_3way`, `restaurant_4way`, and `tweet`. Prediction also accepts `--checkpoint` for a custom file. The `evaluate` command displays saved test metrics.

The model picker also groups **Sarcasm Best** and **Sarcasm Last** under All domains. Their CLI IDs are `all_domains_sarcasm_best` and `all_domains_sarcasm_last`. The adaptation script, `python -m scripts.train_sarcasm`, starts from the original `all_domains/last_model.pt` and writes the new checkpoints under `all_domains/sarcasm/`.

## Project Structure

```
TD-BERT/
├── src/                     # Core source code
│   ├── data.py              # Data loading, tokenization, target alignment
│   ├── model.py             # Model architecture (3 improvements)
│   ├── train.py             # Training script
│   └── predict.py           # Inference script
├── scripts/                 # Utility scripts
│   ├── run_train.bat        # Training wrapper (Windows)
│   └── train_all_remaining.bat
├── data.py                  # Wrapper importing from src/
├── model.py                 # Wrapper importing from src/
├── train.py                 # Wrapper importing from src/
├── predict.py               # Wrapper importing from src/
├── web/                     # Website frontend, API, and web dependencies
├── run.py                   # Unified runner
├── config.yaml              # Configuration file
├── requirements.txt         # Dependencies
├── datasets/                # Dataset files
│   ├── semeval14/
│   │   ├── laptops/
│   │   └── restaurants/
│   └── acl-14-short-data/
├── outputs/                 # Training outputs (created during training)
│   ├── models/              # Model checkpoints
│   │   ├── laptop_3way/
│   │   ├── laptop_4way/
│   │   ├── restaurant_3way/
│   │   ├── restaurant_4way/
│   │   └── tweet/
│   └── results_*.json       # Evaluation results
├── reports/                 # Documentation and reports
│   ├── IMPLEMENTATION_COMPLETE.md
│   ├── RESEARCH_DOCUMENTATION.md
│   ├── FINAL_RESULTS_REPORT.md
│   └── task_*.md
└── archived_reports/        # Historical/outdated documentation
```

## Model Architecture Details

### 1. DeBERTa-v3-base Encoder
- Hidden size: 768
- Vocab size: 128,000 tokens
- Pretrained on large English corpus
- Fine-tuned end-to-end during training

### 2. Target-Aware Attention
Replaces simple max pooling with learnable attention:

```python
# Query from target tokens
q = mean(target_hidden_states)

# Attention scores for each target token
e_i = v^T tanh(W_h * h_i + W_q * q)
alpha_i = softmax(e_i)  # over target tokens only

# Weighted representation
z_target = sum(alpha_i * h_i)
```

**Benefits:**
- Learns which target tokens are most important
- More expressive than fixed max pooling
- Provides interpretable attention weights

### 3. Multi-Target Interaction
Allows targets to interact via self-attention:

```python
# Multi-head self-attention over targets
Q, K, V = project(target_representations)
attention_output = MultiHeadAttention(Q, K, V)

# Residual + LayerNorm + FFN + Residual + LayerNorm
output = LayerNorm(target_reps + attention_output)
output = LayerNorm(output + FFN(output))
```

**Use case:**
```
Sentence: "The camera is excellent but the battery life is terrible."
Targets: [camera_repr, battery_repr]

After interaction:
- camera_repr' is aware of negative battery sentiment
- battery_repr' is aware of positive camera sentiment
- Model can better handle contrastive sentiments
```

## Training Configuration

Default hyperparameters (from original paper):

- **Learning rate**: 2e-5
- **Batch size**: 16
- **Epochs**: 6
- **Warmup ratio**: 0.1 (10% of training steps)
- **Weight decay**: 0.01
- **Dropout**: 0.1
- **Max gradient norm**: 1.0
- **Optimizer**: AdamW
- **Scheduler**: Linear with warmup
- **Mixed precision**: Enabled on CUDA

## Expected Results

Based on the original TD-BERT paper, expected Macro-F1 scores:

| Dataset | Original TD-BERT | Expected Enhanced |
|---------|-----------------|-------------------|
| Laptop 3-way | ~0.74 | ~0.76-0.78 |
| Restaurant 3-way | ~0.77 | ~0.79-0.81 |
| Twitter | ~0.72 | ~0.74-0.76 |

*Note: Actual results depend on training run and may vary with random seed.*

## Multi-Target Examples

### Example 1: Contrastive Sentiments
```
Sentence: "The camera is excellent but the battery life is terrible."

Targets:
  camera → positive
  battery life → negative
```

### Example 2: Multiple Positive Aspects
```
Sentence: "The quality is high, has a killer GUI, and is easy to use."

Targets:
  quality → positive
  GUI → positive
  use → positive
```

### Example 3: Mixed Sentiments
```
Sentence: "The tech guy was neutral but the service center was negative."

Targets:
  tech guy → neutral
  service center → negative
```

## Implementation Status

✅ **Completed and Verified:**
1. Data loading and multi-target grouping
2. Tokenization with target-span alignment
3. Model architecture (3 improvements)
4. Training pipeline (optimizer, scheduler, checkpointing)
5. Evaluation metrics
6. Environment configuration
7. End-to-end training verification (tiny subset test passed)
8. Inference script (predict.py) with CLI interface
9. Standalone website with model selection and benchmarks
10. Comprehensive documentation

🚀 **Ready for Full Training:**
- All components tested and working
- Environment configured correctly
- Training pipeline verified end-to-end
- Inference and demo interfaces ready
- Ready to train on full datasets

🔜 **Next Steps:**
1. Run full training on all 3 datasets (2-4 hours each on CPU)
2. Evaluate trained models
3. Test inference on real examples
4. Deploy demo app for interactive use

## Code Quality

- **Modular design**: Separate files for data, model, training
- **Type hints**: Clear function signatures
- **Documentation**: Detailed docstrings and comments
- **Error handling**: Informative error messages
- **Reproducibility**: Fixed random seeds
- **Checkpointing**: Resume capability for interrupted training

## Troubleshooting

### Issue: "Descriptors cannot be created directly"

**Cause:** Protobuf compatibility issue

**Solution:** Set environment variable before running:
```bash
# Windows
set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# Linux/Mac
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# Or use the wrapper script: run_train.bat (Windows)
```

### Issue: "AutoModel requires the PyTorch library but it was not found"

**Cause:** Incompatible torch/transformers versions

**Solution:** Reinstall with correct versions:
```bash
pip uninstall torch torchvision transformers
pip install torch==2.0.1 torchvision==0.15.2 transformers==4.30.0
```

### Issue: "CUDA out of memory"

**Solution:** Reduce batch size:
```bash
python train.py --batch_size 8 --gradient_accumulation_steps 2
```

### Issue: Slow training on CPU

**Expected:** CPU training takes 2-4 hours per dataset

**Solution:** Use GPU if available, or reduce dataset size for testing:
```bash
python train.py --tiny_subset  # Test with 50 examples
```

## Citation

Original TD-BERT paper:
```bibtex
@article{gao2019target,
  title={Target-dependent sentiment classification with BERT},
  author={Gao, Zhengjie and Feng, Ao and Song, Xinyu and Wu, Xi},
  journal={IEEE Access},
  volume={7},
  pages={154290--154299},
  year={2019},
  publisher={IEEE}
}
```

## License

This implementation is for research and educational purposes.

## Contact

For questions about this implementation, please refer to the task reports in `reports/` directory for detailed technical information.

## Development Notes

This implementation was developed as a focused research project with the following principles:

1. **Clarity over complexity**: Clean, readable code
2. **Single model focus**: Enhanced TD-BERT only (no baseline comparisons)
3. **Production-ready**: Includes all necessary components for real use
4. **Well-documented**: Comprehensive reports in `reports/` directory

See `reports/PROGRESS.md` for detailed development timeline and `reports/task_*.md` for technical implementation details of each component.
