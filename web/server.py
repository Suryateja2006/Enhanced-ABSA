"""HTTP endpoints for the aspect sentiment workspace."""

import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.model_registry import MODELS, checkpoint_path, load_benchmarks

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 32_768
MAX_SENTENCE_LENGTH = 2_000
MAX_TARGETS = 12
MAX_TARGET_LENGTH = 120
logger = logging.getLogger(__name__)


class InferenceService:
    """Keep one model resident and serialize calls to the shared model."""

    def __init__(self):
        self.lock = Lock()
        self.model_id = None
        self.bundle = None

    def load(self, model_id):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        import torch
        from transformers import AutoTokenizer

        from src.data import LabelMapper
        from src.predict import load_model

        device = os.environ.get("TDBERT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        model, args = load_model(checkpoint_path(model_id), device=device)
        tokenizer = AutoTokenizer.from_pretrained(args["model_name"], use_fast=True)
        if not tokenizer.is_fast:
            raise RuntimeError("The checkpoint needs a fast tokenizer for span alignment.")
        if args["num_classes"] != MODELS[model_id][1]:
            raise RuntimeError("The checkpoint class count does not match the model registry.")
        return model, tokenizer, LabelMapper(args["num_classes"]), device, args.get("max_seq_length", 128)

    def predict(self, model_id, sentence, targets):
        if not self.lock.acquire(blocking=False):
            return api_error("The model is busy. Try again shortly.", 503, {"Retry-After": "2"})

        try:
            started = perf_counter()
            if self.model_id != model_id:
                self.model_id = None
                self.bundle = None
                self.bundle = self.load(model_id)
                self.model_id = model_id

            from src.predict import predict_multi

            model, tokenizer, labels, device, max_length = self.bundle
            result = predict_multi(model, tokenizer, sentence, targets, labels, device, max_length)
            return JSONResponse(
                {
                    "model_id": model_id,
                    "sentence": result["sentence"],
                    "targets": result["targets"],
                    "elapsed_ms": round((perf_counter() - started) * 1000),
                },
                headers={"Cache-Control": "no-store"},
            )
        except Exception:
            logger.exception("Prediction failed for %s", model_id)
            return api_error("The model could not complete this request. Check the server log.", 503)
        finally:
            self.lock.release()


def api_error(message, status, headers=None):
    return JSONResponse(
        {"error": message},
        status_code=status,
        headers={"Cache-Control": "no-store", **(headers or {})},
    )


def validate_prediction(payload):
    if not isinstance(payload, dict):
        raise ValueError("Send a JSON object.")

    model_id = payload.get("model_id")
    if not isinstance(model_id, str) or model_id not in MODELS:
        raise ValueError("Choose a model from the registry.")

    sentence = payload.get("sentence")
    if not isinstance(sentence, str) or not sentence.strip() or len(sentence) > MAX_SENTENCE_LENGTH:
        raise ValueError(f"Enter a sentence between 1 and {MAX_SENTENCE_LENGTH:,} characters.")

    targets = payload.get("targets")
    if not isinstance(targets, list) or not 1 <= len(targets) <= MAX_TARGETS:
        raise ValueError(f"Provide between 1 and {MAX_TARGETS} targets.")
    if any(not isinstance(target, str) or not target.strip() or len(target) > MAX_TARGET_LENGTH for target in targets):
        raise ValueError(f"Each target must contain between 1 and {MAX_TARGET_LENGTH} characters.")

    targets = [target.strip() for target in targets]
    if len({target.casefold() for target in targets}) != len(targets):
        raise ValueError("Enter each target once.")
    try:
        sentence.encode("utf-8")
        for target in targets:
            target.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Enter valid Unicode text.") from exc
    return model_id, sentence, targets


async def index(request):
    return FileResponse(STATIC / "index.html")


async def health(request):
    return JSONResponse({"status": "ok", "loaded_model": request.app.state.inference.model_id})


async def models(request):
    return JSONResponse({
        "models": [
            {
                "id": model_id,
                "name": name,
                "classes": classes,
                "checkpoint_present": checkpoint_path(model_id).is_file(),
            }
            for model_id, (name, classes) in MODELS.items()
        ]
    })


async def benchmarks(request):
    try:
        results = load_benchmarks()
    except (OSError, ValueError, KeyError, TypeError):
        logger.exception("Could not read benchmark report")
        return api_error("Benchmark data is unavailable.", 503)

    return JSONResponse({
        "results": list(results.values()),
        "source": "reports/evaluation_results_task7.json",
        "sources": ["reports/evaluation_results_task7.json", "outputs/results_all_domains.json",
                    "outputs/results_all_domains_sarcasm.json"],
    })


async def predict(request):
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/json":
        return api_error("Send an application/json request.", 415)

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            return api_error("Request body is too large.", 413)
        body.extend(chunk)
    try:
        payload = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        return api_error("Invalid JSON request.", 400)
    try:
        model_id, sentence, targets = validate_prediction(payload)
    except ValueError as exc:
        return api_error(str(exc), 422)

    if not checkpoint_path(model_id).is_file():
        return api_error("The selected checkpoint is unavailable on this server.", 503)
    return await run_in_threadpool(request.app.state.inference.predict, model_id, sentence, targets)


app = Starlette(routes=[
    Route("/", index),
    Route("/api/health", health),
    Route("/api/models", models),
    Route("/api/benchmarks", benchmarks),
    Route("/api/predict", predict, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=STATIC)),
])
app.state.inference = InferenceService()
