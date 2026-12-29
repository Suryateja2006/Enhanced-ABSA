"""Launch training, inference, saved benchmarks, or the website."""

import argparse
import json
import os
import subprocess
import sys

from .model_registry import MODELS, ROOT, checkpoint_path, load_benchmarks


def main(argv=None):
    parser = argparse.ArgumentParser(description="Enhanced TD-BERT")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="List model IDs and local checkpoint availability")
    benchmark_parser = commands.add_parser("evaluate", help="Show saved gold-test benchmarks")
    benchmark_parser.add_argument("--model", choices=MODELS, help="Show benchmarks for one model")
    delegated = {
        "train": "Train a model. Use --dataset all_domains for joint training",
        "predict": "Run inference. Use --model to choose a registered checkpoint",
        "prepare-data": "Convert local publisher data to the shared JSONL format",
        "export-model": "Export an inference-only bundle from a trusted checkpoint",
        "serve": "Start the FastAPI backend and interactive API docs",
    }
    for command, description in delegated.items():
        aliases = ["web"] if command == "serve" else []
        command_parser = commands.add_parser(command, aliases=aliases, help=description, add_help=False)
        command_parser.set_defaults(command=command)

    args, options = parser.parse_known_args(argv)
    if args.command in delegated:
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        if args.command == "train":
            from .train import main as train
            return train(options)
        if args.command == "predict":
            from .predict import main as predict
            return predict(options)
        if args.command == "prepare-data":
            from scripts.prepare_datasets import main as prepare
            return prepare(options)
        if args.command == "export-model":
            from .inference_bundle import main as export
            return export(options)
        return subprocess.call(
            [sys.executable, "-m", "uvicorn", "backend.server:app", "--no-proxy-headers", *options], cwd=ROOT
        )

    if options:
        parser.error(f"Unrecognized arguments: {' '.join(options)}")
    if args.command == "models":
        for model_id, (name, _) in MODELS.items():
            path = checkpoint_path(model_id)
            status = "available" if path.is_file() else "missing checkpoint"
            print(f"{model_id:17} {name:24} {status}")
        return

    results = load_benchmarks()
    if args.model:
        if args.model not in results:
            benchmark_parser.error(f"No saved benchmark for {args.model}")
        results = results[args.model]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    sys.exit(main())
