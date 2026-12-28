# Training and evaluation

## Data and model

The model encodes a sentence with DeBERTa-v3-base, pools the token representations in each target span with learned attention, and applies attention across targets before sentiment classification. Both the CLI and website use the same checkpoint registry.

Joint training uses the four-way SemEval Laptop and Restaurant variants plus Twitter. The four-way datasets already contain the three-way examples. Twitter contributes negative, neutral, and positive labels. The joint classifier also learns conflict from SemEval.

The supplied validation files mirror the gold test files. Joint training creates a seeded, sentence-grouped validation fold from the training pool instead. Training excludes normalized sentence matches from the gold split. The recorded joint run had 8,799 training sentences (11,064 targets), 977 validation sentences (1,230 targets), and 1,720 test sentences (2,480 targets). It averaged per-domain validation macro-F1 to select its checkpoint.

## Train and resume

Run from the repository root with the environment from the README active.

```bash
python -m src.run train --dataset all_domains --max_seq_length 96 --batch_size 12 --gradient_accumulation_steps 2 --num_epochs 5
python -m src.run train --dataset laptop_3way --batch_size 16 --num_epochs 6
```

Use `--data_dir` for a different dataset root, `--device cpu` to force CPU training, and `--tiny_subset` for a smoke test. For an interrupted joint run, rerun the original arguments with `--resume outputs/models/all_domains/last_model.pt`. The joint trainer saves `best_model.pt` and `last_model.pt` under `outputs/models/all_domains/`.

On Windows, `scripts\run_train.bat` forwards the arguments to the same trainer. `scripts\train_all_remaining.bat` runs the Restaurant three-way, Restaurant four-way, and Twitter training sequence. The individual training modes use the historical split files. Use a distinct validation split for new model comparisons.

## Sarcasm adaptation

```bash
python -m scripts.train_sarcasm
```

This starts from the original joint `last_model.pt` with a fresh optimizer, generates 500 sarcastic examples, and mixes them with 1,500 original training sentences. It saves both synthetic datasets under `datasets/generated/` and stores the validation-selected and final checkpoints under `outputs/models/all_domains/sarcasm/`. The script checks for existing adapted checkpoints before running. The synthetic validation uses unseen wording patterns over the same underlying situations.

## Evaluate

```bash
python -m scripts.evaluate --model all_domains_sarcasm_best --save
python -m src.run evaluate --model all_domains_sarcasm_best
```

The first command scores the checkpoint on its gold test split and appends the results to [the results archive](../outputs/RESULTS.md). The second displays the saved website benchmark. The local SemEval and Twitter splits and checkpoints are Git-ignored. Saved metrics and generated examples are versioned separately from the weights.
