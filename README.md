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

## Run React and FastAPI locally

From the repository root with your Python environment active, start the FastAPI backend in the first terminal:

```powershell
python -m src.run serve --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the interactive API docs. The `web` command is an alias for `serve`.

With Node.js 22.12 or later, start React in a second terminal. Run `npm ci` on your first setup or after dependencies change.

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open the URL printed by Vite, usually `http://127.0.0.1:5173/` or `http://127.0.0.1:5174/` if port 5173 is occupied. Paste the path to a trusted checkpoint into **Model path**, then click **Load model**. For a fresh clone, train a model using the next section and use the checkpoint path from that run. The field accepts `best_model.pt`, `last_model.pt`, or an exported inference bundle directory. Relative paths start at the repository root. Absolute paths copied from Windows File Explorer also work.

Once the sidebar shows **Model ready**, click **Analyze sentiment**. Loading a training checkpoint requires cached Hugging Face model files or internet access. Exported inference bundles load offline. Set `TDBERT_MODEL_PATH` before startup to preload a local checkpoint or bundle.

Vite forwards `/api` to FastAPI on port 8000 and reloads the React page as you edit it. Set `TDBERT_DEV_API_URL` in the frontend terminal before starting Vite if your API runs on another port.

## Train from a fresh clone

The trainer reads the SemEval Laptop, SemEval Restaurant, Twitter, and generated examples from `datasets/`. Run the following from the repository root after installing the requirements:

```powershell
python -m src.run train --dataset all_domains --include-sarcasm --max_seq_length 96 --batch_size 12 --gradient_accumulation_steps 2 --num_epochs 5
```

Training creates `outputs/models/all_domains/unified/best_model.pt` and `outputs/models/all_domains/unified/last_model.pt`. Paste either path into the local website. To train a specialist, use `python -m src.run train --dataset laptop_4way` and load its checkpoint path. See the [dataset guide](datasets/README.md) for the supported layouts.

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
| `frontend/` | React, TypeScript, and Vite |
| `backend/` | FastAPI inference service and local model loading |
| `deploy/` | Oracle service and HTTPS configuration |
| `scripts/` | Gold-test evaluation and dataset conversion |
| `tests/` | API routing and evaluation regression tests |
| `reports/` | Training guide, benchmark summary, and complete saved results |
| `outputs/` | Local model checkpoints and isolated experiment artifacts |
| `datasets/` | Local SemEval and Twitter splits and versioned generated test and training data |

## Deploy

Deploy React on Vercel and run FastAPI with one model on an Oracle Linux VM. React sends prediction requests directly to the Oracle API over HTTPS. Follow the [deployment guide](deploy/README.md) to export a standalone model bundle, configure Oracle, and set the Vercel API URL.

## Reports

- [Training and evaluation](reports/TRAINING.md)
- [Benchmarks and limitations](reports/BENCHMARKS.md)
- [Complete saved results](reports/RESULTS.md)
