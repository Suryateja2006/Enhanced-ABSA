"""Export and load standalone Enhanced TD-BERT inference artifacts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_model as load_weights, save_model as save_weights
from transformers import AutoConfig, AutoTokenizer

from .data import LabelMapper
from .model import EnhancedTDBERT
from .predict import load_model


def export_bundle(checkpoint, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")

    model, args = load_model(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args["model_name"], use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Export requires a fast tokenizer that supplies character offsets.")

    metadata = {
        "format_version": 1,
        "model_name": args["model_name"],
        "num_classes": args["num_classes"],
        "dropout": args["dropout"],
        "num_attention_heads": model.multi_target_interaction.num_heads,
        "max_seq_length": args.get("max_seq_length", 128),
        "labels": list(LabelMapper(args["num_classes"]).id2label.values()),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".tdbert-export-") as work:
        staging = Path(work) / "bundle"
        staging.mkdir()
        model.encoder_config.save_pretrained(staging / "encoder")
        tokenizer.save_pretrained(staging / "tokenizer")
        save_weights(model, staging / "model.safetensors")
        (staging / "model_config.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return destination


def load_bundle(directory, device="cpu"):
    directory = Path(directory).resolve()
    metadata = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported TD-BERT inference bundle version.")
    if metadata.get("labels") != list(LabelMapper(metadata["num_classes"]).id2label.values()):
        raise ValueError("The inference bundle has an unsupported label map.")

    encoder_config = AutoConfig.from_pretrained(directory / "encoder", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        directory / "tokenizer", use_fast=True, local_files_only=True
    )
    if not tokenizer.is_fast:
        raise ValueError("The inference bundle needs a fast tokenizer that supplies character offsets.")
    model = EnhancedTDBERT(
        num_classes=metadata["num_classes"],
        dropout=metadata["dropout"],
        num_attention_heads=metadata["num_attention_heads"],
        encoder_config=encoder_config,
    ).float()
    load_weights(model, directory / "model.safetensors", strict=True)
    return model.to(device).eval(), tokenizer, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export TD-BERT weights and tokenizer for inference")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted training checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New inference bundle directory")
    args = parser.parse_args(argv)
    print(f"Inference bundle saved to {export_bundle(args.checkpoint, args.output)}")
