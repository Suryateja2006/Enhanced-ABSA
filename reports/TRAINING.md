# Training and evaluation

## Data and model

The model encodes a sentence with DeBERTa-v3-base, pools the token representations in each target span with learned attention, and applies attention across targets before sentiment classification. The CLI can resolve registered model IDs. The local website accepts a checkpoint or inference bundle path.

Joint training uses the four-way SemEval Laptop and Restaurant variants plus Twitter. The four-way datasets already contain the three-way examples. Twitter contributes negative, neutral, and positive labels. The joint classifier also learns conflict from SemEval.

The supplied validation files mirror the gold test files. Joint training creates a seeded, sentence-grouped validation fold from the training pool instead. Training excludes normalized sentence matches from the gold split. The recorded joint run had 8,799 training sentences (11,064 targets), 977 validation sentences (1,230 targets), and 1,720 test sentences (2,480 targets). It averaged per-domain validation macro-F1 to select its checkpoint.

See [Dataset setup](../datasets/README.md) to prepare publisher files in the same JSONL format as the bundled examples. Use `--dataset generated_demo` to train using only the included data.

## Train and resume

Run from the repository root with the environment from the README active.

```bash
python -m src.run train --dataset all_domains --max_seq_length 96 --batch_size 12 --gradient_accumulation_steps 2 --num_epochs 5
python -m src.run train --dataset laptop_3way --batch_size 16 --num_epochs 6
```

Use `--data_dir` for a different dataset root, `--device cpu` to force CPU training, and `--tiny_subset` for a smoke test. For an interrupted joint run, rerun the original arguments with `--resume outputs/models/all_domains/last_model.pt`. The joint trainer saves `best_model.pt` and `last_model.pt` under `outputs/models/all_domains/`.

The individual training modes use the historical split files. Use a distinct validation split for new model comparisons. By default, tiny-subset runs write under `outputs/smoke/`.

## Joint training with sarcasm

```bash
python -m src.run train --dataset all_domains --include-sarcasm --batch_size 12 --gradient_accumulation_steps 2
```

This mixes the 500 saved sarcasm examples from `datasets/generated/` with the joint training split. Best selection averages domain-balanced validation macro-F1 and synthetic positive/negative macro-F1. The trainer evaluates both checkpoints on the official gold tests. To use either checkpoint locally, paste `outputs/models/all_domains/unified/best_model.pt` or `outputs/models/all_domains/unified/last_model.pt` into **Model path**.

To start from the existing weights with a fresh optimizer, add `--init-checkpoint outputs/models/all_domains/last_model.pt --learning_rate 5e-6`. Add `--replay-size 1500` to use a seeded sample of 1,500 original training sentences alongside the sarcasm data. `--resume` continues a run with its optimizer, scheduler, and epoch. Use a separate `--output_dir` to keep an experiment's checkpoints and results together.

To use an earlier sarcasm checkpoint, enter its file path under `outputs/models/all_domains/sarcasm/`. Synthetic validation uses new wording over familiar scenarios, so it does not establish real-world sarcasm performance.

## Evaluate

```bash
python -m scripts.evaluate --model all_domains_sarcasm_best --save
python -m src.run evaluate --model all_domains_sarcasm_best
```

The first command scores the checkpoint on its gold test split and appends the timestamped results to [the results archive](RESULTS.md). The second displays the last explicitly saved evaluation for that model, or its historical benchmark if you have yet to save one. Default training runs also append to the archive. Runs with a custom output directory keep their results alongside their checkpoints. Model checkpoints are Git-ignored and created locally when training runs.
