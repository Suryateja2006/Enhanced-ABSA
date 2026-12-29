"""FastAPI service for local checkpoint loading and public Oracle inference."""

import json
import logging
import os
from asyncio import QueueFull, create_task, gather, to_thread
from contextlib import asynccontextmanager
from ipaddress import ip_address
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import NamedTuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from .batching import PredictionBatcher

MAX_BODY_BYTES = 32_768
MAX_SENTENCE_LENGTH = 2_000
MAX_TARGETS = 12
MAX_TARGET_LENGTH = 120
CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt"}
logger = logging.getLogger(__name__)


class LoadedModel(NamedTuple):
    model: object
    tokenizer: object
    labels: object
    device: str
    max_length: int
    name: str


class InferenceService:
    def __init__(self, device):
        self.device = device
        self.lock = Lock()
        self.loaded = None

    def load(self, path, *, bundle_only=False):
        if not self.lock.acquire(blocking=False):
            raise HTTPException(503, "The model is busy. Try again shortly.", headers={"Retry-After": "2"})
        try:
            path = Path(path).expanduser().resolve()
            if not path.exists():
                raise HTTPException(422, "Model path does not exist. Enter a path on the computer running FastAPI.")
            if not bundle_only and path.is_dir() and not (path / "model_config.json").is_file():
                best = path / "best_model.pt"
                if best.is_file():
                    path = best
                else:
                    raise HTTPException(422, "That folder has no inference bundle or best_model.pt. Enter a checkpoint file path.")

            from src.data import LabelMapper
            from src.inference_bundle import load_bundle

            if path.is_dir():
                model, tokenizer, metadata = load_bundle(path, self.device)
            elif not bundle_only and path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES:
                from transformers import AutoTokenizer

                from src.predict import load_model

                model, metadata = load_model(path, self.device)
                tokenizer = AutoTokenizer.from_pretrained(metadata["model_name"], use_fast=True)
            else:
                raise HTTPException(422, "Enter a trusted .pt, .pth, or .ckpt file, or an inference bundle directory.")
            if not tokenizer.is_fast:
                raise ValueError("Target alignment requires a fast tokenizer.")
            self.loaded = LoadedModel(
                model, tokenizer, LabelMapper(metadata["num_classes"]), self.device,
                metadata.get("max_seq_length", 128), metadata["model_name"],
            )
        finally:
            self.lock.release()

    def status(self, mode):
        loaded = self.loaded
        return {
            "mode": mode,
            "ready": loaded is not None,
            "model": loaded.name if loaded else None,
            "labels": list(loaded.labels.id2label.values()) if loaded else [],
        }

    def predict_batch(self, requests):
        if not self.lock.acquire(blocking=False):
            raise HTTPException(503, "The model is busy. Try again shortly.", headers={"Retry-After": "2"})
        try:
            loaded = self.loaded
            if loaded is None:
                raise HTTPException(503, "Load a model before running an analysis.")
            from src.predict import predict_batch

            started = perf_counter()
            results = predict_batch(
                loaded.model, loaded.tokenizer, requests, loaded.labels, loaded.device, loaded.max_length
            )
            elapsed_ms = round((perf_counter() - started) * 1000)
            logging.getLogger("uvicorn.error").info("Prediction batch size=%d elapsed_ms=%d", len(requests), elapsed_ms)
            return [
                {
                    "model": loaded.name,
                    "sentence": item["sentence"],
                    "targets": item["targets"],
                    "elapsed_ms": elapsed_ms,
                }
                for item in results
            ]
        finally:
            self.lock.release()


async def read_json(request):
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send an application/json request.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise HTTPException(413, "Request body is too large.")
        body.extend(chunk)
    try:
        payload = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "Invalid JSON request.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(422, "Send a JSON object.")
    return payload


def validate_prediction(payload):
    sentence = payload.get("sentence")
    if not isinstance(sentence, str) or not sentence.strip() or len(sentence) > MAX_SENTENCE_LENGTH:
        raise HTTPException(422, f"Enter a sentence between 1 and {MAX_SENTENCE_LENGTH:,} characters.")

    targets = payload.get("targets")
    if not isinstance(targets, list) or not 1 <= len(targets) <= MAX_TARGETS:
        raise HTTPException(422, f"Provide between 1 and {MAX_TARGETS} targets.")
    if any(not isinstance(target, str) or not target.strip() or len(target) > MAX_TARGET_LENGTH for target in targets):
        raise HTTPException(422, f"Each target must contain between 1 and {MAX_TARGET_LENGTH} characters.")
    targets = [target.strip() for target in targets]
    if len({target.casefold() for target in targets}) != len(targets):
        raise HTTPException(422, "Enter each target once.")
    try:
        sentence.encode("utf-8")
        for target in targets:
            target.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HTTPException(422, "Enter valid Unicode text.") from exc
    return sentence, targets


def same_origin_loopback(request):
    try:
        peer_is_local = request.client is not None and ip_address(request.client.host).is_loopback
    except ValueError:
        return False
    return peer_is_local and request.headers.get("origin") == str(request.base_url).rstrip("/")


def create_app():
    mode = os.environ.get("TDBERT_MODE", "local")
    if mode not in {"local", "public"}:
        raise ValueError("TDBERT_MODE must be local or public.")
    model_path = os.environ.get("TDBERT_MODEL_PATH")
    origins = [item.strip() for item in os.environ.get("TDBERT_ALLOWED_ORIGINS", "").split(",") if item.strip()]
    if mode == "public" and (not model_path or not origins or "*" in origins):
        raise ValueError("Public mode requires TDBERT_MODEL_PATH and explicit TDBERT_ALLOWED_ORIGINS.")
    service = InferenceService(os.environ.get("TDBERT_DEVICE", "cpu"))

    @asynccontextmanager
    async def lifespan(app):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        if model_path:
            await to_thread(service.load, model_path, bundle_only=mode == "public")
        app.state.prediction_batcher = PredictionBatcher(service.predict_batch)
        worker = create_task(app.state.prediction_batcher.run())
        try:
            yield
        finally:
            worker.cancel()
            await gather(worker, return_exceptions=True)

    api = FastAPI(title="TD-BERT inference", lifespan=lifespan)

    if mode == "local":
        api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

        @api.get("/", include_in_schema=False)
        async def api_home():
            return RedirectResponse(url="/docs")
    else:
        api.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    @api.exception_handler(HTTPException)
    async def http_error(request, error):
        return JSONResponse(
            {"error": error.detail}, status_code=error.status_code,
            headers={"Cache-Control": "no-store", **(error.headers or {})},
        )

    @api.get("/api/health")
    async def health():
        return JSONResponse(service.status(mode), headers={"Cache-Control": "no-store"})

    if mode == "local":
        @api.post("/api/local-model")
        async def load_local_model(request: Request):
            if not same_origin_loopback(request):
                raise HTTPException(403, "Load models from the local website.")
            payload = await read_json(request)
            path = payload.get("path")
            if not isinstance(path, str) or not path.strip() or len(path) > 4_096:
                raise HTTPException(422, "Enter a local checkpoint or bundle path.")
            path = path.strip()
            if path.startswith('"') and path.endswith('"'):
                path = path[1:-1]
            if not path:
                raise HTTPException(422, "Enter a local checkpoint or bundle path.")
            try:
                await to_thread(service.load, path)
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception("Could not load local model")
                raise HTTPException(422, "Could not load that model. Check the path and server log.") from exc
            return JSONResponse(service.status(mode), headers={"Cache-Control": "no-store"})

    @api.post("/api/predict")
    async def predict(request: Request):
        sentence, targets = validate_prediction(await read_json(request))
        if service.loaded is None:
            raise HTTPException(503, "Load a model before running an analysis.")
        try:
            result = await request.app.state.prediction_batcher.submit(sentence, targets)
        except QueueFull:
            raise HTTPException(503, "The prediction service is at capacity. Try again shortly.", headers={"Retry-After": "2"})
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Prediction failed")
            raise HTTPException(503, "The model could not complete this request. Check the server log.") from exc
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    return api


app = create_app()
