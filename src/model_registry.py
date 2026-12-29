"""Model IDs, checkpoint locations, and saved benchmarks shared by the apps."""

import os
from pathlib import Path

if __package__:
    from .results import REPORTS_DIR, RESULTS_FILE, load_results
else:
    from results import REPORTS_DIR, RESULTS_FILE, load_results

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "all_domains": ("All domains · 4-way", 4),
    "all_domains_sarcasm_best": ("All domains · Sarcasm Best", 4),
    "all_domains_sarcasm_last": ("All domains · Sarcasm Last", 4),
    "all_domains_unified_best": ("All domains · Unified Best", 4),
    "all_domains_unified_last": ("All domains · Unified Last", 4),
    "restaurant_3way": ("Restaurant · 3-way", 3),
    "restaurant_4way": ("Restaurant · 4-way", 4),
    "laptop_3way": ("Laptop · 3-way", 3),
    "laptop_4way": ("Laptop · 4-way", 4),
    "tweet": ("Twitter · 3-way", 3),
    "generated_demo": ("Generated data · Demo", 4),
}
JOINT_VARIANTS = {
    "all_domains_sarcasm_best": ("sarcasm", "best"),
    "all_domains_sarcasm_last": ("sarcasm", "last"),
    "all_domains_unified_best": ("unified", "best"),
    "all_domains_unified_last": ("unified", "last"),
}


def checkpoint_path(model_id):
    if model_id not in MODELS:
        raise ValueError(f"Unknown model ID: {model_id}")
    model_root = Path(os.environ.get("TDBERT_MODEL_DIR", ROOT / "outputs" / "models"))
    if model_id in JOINT_VARIANTS:
        recipe, variant = JOINT_VARIANTS[model_id]
        return model_root / "all_domains" / recipe / f"{variant}_model.pt"
    return model_root / model_id / "best_model.pt"


def benchmark_entry(model_id, metrics):
    neutral = metrics["report"]["neutral"]
    entry = {
        "dataset": model_id,
        "overall": {key: metrics[key] for key in ("accuracy", "macro_f1", "loss", "num_targets")},
        "neutral_only": {"accuracy": neutral["recall"], "num_examples": int(neutral["support"])},
    }
    for key in ("per_domain", "timestamp"):
        if key in metrics:
            entry[key] = metrics[key]
    return entry


def load_benchmarks():
    records = load_results(REPORTS_DIR / RESULTS_FILE)
    results = dict(records.get("benchmarks_specialists.json", {}))
    demo = records.get("results_generated_demo.json")
    if demo:
        results["generated_demo"] = {"dataset": "generated_demo", "overall": demo["test_metrics"]}

    joint = records.get("results_all_domains.json")
    if joint:
        results["all_domains"] = benchmark_entry("all_domains", joint["test_metrics"])
        results["all_domains"]["best_epoch"] = joint["best_epoch"]
    for model_id, (recipe, variant) in JOINT_VARIANTS.items():
        run = records.get(f"results_all_domains_{recipe}.json")
        if run:
            results[model_id] = benchmark_entry(model_id, run["checkpoints"][variant])
    for model_id in MODELS:
        evaluation = records.get(f"evaluation_{model_id}.json")
        if evaluation:
            results[model_id] = benchmark_entry(model_id, evaluation)
    return {
        model_id: dict(results[model_id], name=name)
        for model_id, (name, _) in MODELS.items()
        if model_id in results
    }
