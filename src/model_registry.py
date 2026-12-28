"""Model IDs, checkpoint locations, and saved benchmarks shared by the apps."""

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "all_domains": ("All domains · 4-way", 4),
    "all_domains_sarcasm_best": ("All domains · Sarcasm Best", 4),
    "all_domains_sarcasm_last": ("All domains · Sarcasm Last", 4),
    "restaurant_3way": ("Restaurant · 3-way", 3),
    "restaurant_4way": ("Restaurant · 4-way", 4),
    "laptop_3way": ("Laptop · 3-way", 3),
    "laptop_4way": ("Laptop · 4-way", 4),
    "tweet": ("Twitter · 3-way", 3),
}
SARCASM_VARIANTS = {
    "all_domains_sarcasm_best": "best",
    "all_domains_sarcasm_last": "last",
}


def checkpoint_path(model_id):
    if model_id not in MODELS:
        raise ValueError(f"Unknown model ID: {model_id}")
    model_root = Path(os.environ.get("TDBERT_MODEL_DIR", ROOT / "outputs" / "models"))
    if model_id in SARCASM_VARIANTS:
        return model_root / "all_domains" / "sarcasm" / f"{SARCASM_VARIANTS[model_id]}_model.pt"
    return model_root / model_id / "best_model.pt"


def load_benchmarks():
    report_path = ROOT / "reports" / "evaluation_results_task7.json"
    with report_path.open(encoding="utf-8") as source:
        results = json.load(source)

    joint_path = ROOT / "outputs" / "results_all_domains.json"
    if joint_path.is_file():
        with joint_path.open(encoding="utf-8") as source:
            joint = json.load(source)
        metrics = joint["test_metrics"]
        neutral = metrics["report"]["neutral"]
        results["all_domains"] = {
            "dataset": "all_domains",
            "overall": {key: metrics[key] for key in ("accuracy", "macro_f1", "loss", "num_targets")},
            "neutral_only": {"accuracy": neutral["recall"], "num_examples": int(neutral["support"])},
            "per_domain": metrics["per_domain"],
            "best_epoch": joint["best_epoch"],
        }
    sarcasm_path = ROOT / "outputs" / "results_all_domains_sarcasm.json"
    if sarcasm_path.is_file():
        with sarcasm_path.open(encoding="utf-8") as source:
            sarcasm = json.load(source)
        for model_id, variant in SARCASM_VARIANTS.items():
            metrics = sarcasm["checkpoints"][variant]
            neutral = metrics["report"]["neutral"]
            results[model_id] = {
                "dataset": model_id,
                "overall": {key: metrics[key] for key in ("accuracy", "macro_f1", "loss", "num_targets")},
                "neutral_only": {"accuracy": neutral["recall"], "num_examples": int(neutral["support"])},
            }
    return {
        model_id: dict(results[model_id], name=name)
        for model_id, (name, _) in MODELS.items()
        if model_id in results
    }
