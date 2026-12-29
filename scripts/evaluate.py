"""Evaluate a registered checkpoint on its official test split."""

import argparse
import json
from datetime import datetime, timezone

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import ABSADataset, LabelMapper, load_dataset
from src.model_registry import JOINT_VARIANTS, MODELS, ROOT, checkpoint_path
from src.predict import load_model
from src.results import REPORTS_DIR, save_result
from src.train import JOINT_DATASET, JOINT_SOURCES, collate_joint, evaluate, get_dataset_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-dir", default=str(ROOT / "datasets"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save", action="store_true", help="Append to reports/RESULTS.md")
    args = parser.parse_args()
    path = checkpoint_path(args.model)
    if not path.is_file():
        parser.error(f"Checkpoint not found: {path}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    joint = args.model == JOINT_DATASET or args.model in JOINT_VARIANTS
    args.dataset = JOINT_DATASET if joint else args.model
    sources = JOINT_SOURCES if joint else {args.model: args.model}
    args.num_classes = MODELS[args.model][1]
    labels = LabelMapper(args.num_classes)
    examples = []
    for domain, source in sources.items():
        paths, _ = get_dataset_paths(args, source)
        test_file, file_format = paths[-1]
        examples.extend(
            dict(example, domain=domain)
            for example in load_dataset(test_file, labels, format_type=file_format)
        )

    model, config = load_model(path, args.device)
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    dataset = ABSADataset(examples, tokenizer, config.get("max_seq_length", 128), labels)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_joint)
    result = evaluate(model, loader, args, labels)
    if args.save:
        record = dict(result, timestamp=datetime.now(timezone.utc).isoformat())
        save_result(REPORTS_DIR, f"evaluation_{args.model}.json", record)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
