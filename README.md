# Enhanced TD-BERT

Target-dependent sentiment analysis for English text. Enter a sentence and its aspect terms to receive a sentiment prediction and class scores for each target.

## Set up

Use Python 3.11–3.13 and create a virtual environment from the repository root. Activate it before running commands.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`. The same requirements file covers training, inference, and the website. For GPU training, install the PyTorch build for your platform and accelerator before installing the requirements. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## Run the website

```powershell
python -m src.run web --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose a model, enter a sentence and its targets, then select **Analyze sentiment**. The website can export prediction results as JSON.

Checkpoints live under `outputs/models/` and are stored separately from Git. A fresh clone can open the website after installing dependencies. To enable predictions, train a checkpoint or supply a trusted compatible one. Training and the first prediction need the DeBERTa encoder and tokenizer from the Hugging Face cache or Hub.

## Train from a fresh clone

The trainer reads the SemEval Laptop, SemEval Restaurant, Twitter, and generated examples from `datasets/`. Run the following from the repository root after installing the requirements:

```powershell
python -m src.run train --dataset all_domains --include-sarcasm --max_seq_length 96 --batch_size 12 --gradient_accumulation_steps 2 --num_epochs 5
python -m src.run web --host 127.0.0.1 --port 8000
```

Training creates the checkpoint files below. Open the website, or refresh it if it was already open, and choose the corresponding entry in the **Model** picker.

| Model picker | File created by training |
|---|---|
| Unified Best | `outputs/models/all_domains/unified/best_model.pt` |
| Unified Last | `outputs/models/all_domains/unified/last_model.pt` |

Run `python -m src.run models` to check which checkpoints the website can find. To train a specialist, replace the joint command with `python -m src.run train --dataset laptop_4way` (or use another dataset ID) and select the matching model in the website. The dataset converter is optional for the included files. See the [dataset guide](datasets/README.md) for the supported layouts.

Full training and evaluation results, including run timestamps, are stored in [reports/RESULTS.md](reports/RESULTS.md).

```powershell
python -m src.run models
python -m src.run predict --model all_domains --sentence "The screen is sharp but the battery is weak." --targets screen battery
python -m src.run evaluate --model all_domains_sarcasm_best
```

The last command reads saved benchmark results. To measure a checkpoint again, run `python -m scripts.evaluate --model all_domains_sarcasm_best`. The predictor also accepts `--checkpoint` for a custom local file.

See [Training and evaluation](reports/TRAINING.md) for warm-start and resume commands.

## Layout

| Path | Contents |
|---|---|
| `src/` | Data pipeline, model architecture, training, inference, registry, and command runner |
| `web/` | Starlette API and browser frontend |
| `scripts/` | Gold-test evaluation |
| `reports/` | Training guide, benchmark summary, and complete saved results |
| `outputs/` | Local model checkpoints and isolated experiment artifacts |
| `datasets/` | Local SemEval and Twitter splits and versioned generated test and training data |

## Deploy

Run the same app on a VM with Python and the project dependencies installed. Copy the trusted model files while preserving their directory structure. Each current training checkpoint is about 2.3 GB. You can set `TDBERT_MODEL_DIR` to a separate model directory and `TDBERT_DEVICE` to `cpu` or `cuda:0`.

Run one Uvicorn worker behind an HTTPS reverse proxy and bind Uvicorn to loopback. The service holds one model in memory per process. Check `/api/models` for checkpoint availability and test an actual prediction to confirm that the encoder, tokenizer, and checkpoint load. [Uvicorn deployment guide](https://uvicorn.dev/deployment/)

## Reports

- [Training and evaluation](reports/TRAINING.md)
- [Benchmarks and limitations](reports/BENCHMARKS.md)
- [Complete saved results](reports/RESULTS.md)
