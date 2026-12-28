# TD-BERT web workspace

The website extends the analysis workflow in the Stage 1 report and Review 2 slides. Users supply a sentence and explicit aspect terms, then see a sentiment and class scores for each term. The frontend is a responsive HTML, CSS, and JavaScript app. Starlette serves the frontend and a JSON API from the same origin, so both run under one process with no frontend build.

## Run locally

From the repository root, use the same Python environment as the existing prediction CLI. In the local Windows workspace:

```powershell
.\venv\Scripts\python.exe -m pip install -r web/requirements.txt
.\venv\Scripts\python.exe run.py web --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). All domains is the default when its checkpoint is available. Use the Model picker to switch to a domain-specific checkpoint. Loading a preset keeps your current selection.

The Model picker includes **All domains · Sarcasm Best** and **All domains · Sarcasm Last**. Both start from the original all-domains final checkpoint and use synthetic sarcasm examples mixed with original training sentences. Best is selected by validation performance and Last preserves the final epoch. The benchmark table uses the original gold test splits for these checkpoints. The separate synthetic validation results use new wording patterns over the same scenarios and do not measure real-world sarcasm accuracy.

Place trusted local checkpoints at `outputs/models/<model_id>/best_model.pt`. The encoder and tokenizer also need to be present in the Hugging Face cache or available on the first load. The server loads a model on demand and keeps one model in memory per process. A cold request can take substantially longer than a warm prediction. `TDBERT_MODEL_DIR` overrides the checkpoint directory, and `TDBERT_DEVICE` accepts values such as `cpu` or `cuda:0`. By default the server uses CUDA when PyTorch detects it, otherwise CPU.

## API

| Method | Endpoint | Response |
|---|---|---|
| GET | `/api/health` | API process status and the model currently loaded, if any |
| GET | `/api/models` | Model IDs, label counts, and local checkpoint availability |
| GET | `/api/benchmarks` | Saved [Task 7 results](../reports/evaluation_results_task7.json) and [unified model results](../outputs/results_all_domains.json) |
| POST | `/api/predict` | Per-target scores or errors, the original sentence, selected model ID, and server elapsed time |

```powershell
$request = @{
    model_id = "all_domains"
    sentence = "The food was delicious, but the service was painfully slow."
    targets = @("food", "service")
} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/api/predict -Method Post -ContentType application/json -Body $request
```

Inputs are capped at 2,000 sentence characters, 12 unique targets, and 120 characters per target. The tokenizer still applies the checkpoint's token limit. A result can contain both predictions and target-specific errors. Spans use zero-based Unicode code-point offsets with an exclusive end. Malformed JSON receives HTTP 400, unsupported content types receive 415, oversized bodies receive 413, and invalid fields receive 422. A busy model or missing checkpoint receives 503. The API does not save sentences or results. JSON export runs in the browser.

## Product roadmap

| Priority | Feature | Implementation |
|---|---|---|
| 1 | Select the exact aspect occurrence | Let users select text or choose among repeated matches. Add optional per-target spans to the API and share tokenizer offset alignment with the training data pipeline. Add a clear warning when a span falls beyond the token window. |
| 2 | CSV analysis for review collections | Define a CSV format with a review ID, sentence, and target terms. Validate files before enqueueing a job. Batch compatible sentences by checkpoint, show completed and failed row counts, and export one row per target. |
| 3 | Saved projects and reviewer feedback | Add sign-in and a database once shared history is needed. Store the original target span, predicted label, reviewer correction, and model version with each saved result. Add filtering and deletion at the project level. |
| 4 | Aspect discovery | Train a span extractor on annotated data and display candidate targets as editable chips. Measure span F1 and end-to-end aspect/sentiment pair F1 separately. |

## Deployment

For an internal pilot, package the frontend and API together, mount the checkpoint directory, and provision the tokenizer and model cache in the deployment environment. Start with one worker because each process keeps its own model in memory. Put it behind an HTTPS reverse proxy with access controls and rate limits. Measure cold-load time, warm p50 and p95 latency, memory, and error rates using representative inputs. Use a successful prediction with a known sentence as the inference readiness check, since the health route measures process status. Add a separate worker and job queue when CSV analysis requires longer-running work.

The current checkpoint files are about 2.3 GB apiece locally and contain optimizer and scheduler state. Export an inference artifact containing only model weights, model configuration, tokenizer, label map, and evaluation metadata. Verify prediction parity against each original checkpoint and use the smaller artifact for deployment. Keep model versions and benchmark provenance together so a new run cannot silently replace the metrics shown on the site.

## Model research

1. **Run controlled baseline comparisons.** The benchmark view includes a full gold-split evaluation of the saved Laptop 3-way checkpoint. The older `outputs/results_laptop_3way.json` records the tiny smoke test. Compare BERT with max pooling, DeBERTa with max pooling, DeBERTa with learned target pooling, and the full interaction model on identical splits across multiple seeds. The current single- versus multi-target slice comes from different examples and cannot isolate the interaction layer's contribution. Track macro-F1, per-class F1, and performance on targets with opposing sentiment in the same sentence.
2. **Address neutral and conflict errors.** The Task 7 report gives Restaurant 3-way 87.59% overall accuracy and 55.10% neutral accuracy. Review confusion matrices and annotate ambiguous examples. Compare weighted cross-entropy or balanced sampling around neutral and conflict, tuning on validation data and checking for regressions across the other classes.
3. **Test sentence-context attention.** The current pooling layer attends over target tokens whose encoder representations already include context. Compare an additional target-to-context attention layer against the current pooling head on examples with negation and contrast. Evaluate it independently of the interaction layer.
4. **Calibrate the scores.** Fit temperature scaling on held-out validation logits for each model. Compare reliability diagrams, expected calibration error, and coverage at candidate review thresholds before using thresholds to route results for human review.

See the [complete evaluation report](../reports/COMPLETE_EVALUATION_REPORT.md), [training smoke-test report](../reports/task_06_environment_fix_and_verification.md), and [model implementation](../src/model.py) for the evidence behind these priorities.
