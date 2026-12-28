"""Generate sarcasm examples and fine-tune the final all-domains checkpoint."""

import json
import random
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import ABSADataset, LabelMapper
from src.model_registry import ROOT, checkpoint_path
from src.predict import load_model
from src.results import save_result
from src.train import collate_joint, evaluate, load_joint_splits, save_checkpoint, set_seed, train_epoch


NEGATIVE_EVENTS = """
keyboard|half the keys stopped responding
battery|it died halfway through the meeting
screen|it flickered whenever I opened a document
charger|it disconnected every time I moved the cable
trackpad|every touch registered as a double click
webcam|everyone could see me as a blur
speakers|dialogue sounded like it came from a tin can
fan|it drowned out the call
hinge|it cracked on the second day
wireless adapter|it dropped the connection every minute
microphone|it recorded everything except my voice
storage|it filled up after one update
touchscreen|it refused to register taps near the edges
processor|it froze while opening a blank spreadsheet
restaurant service|we waited an hour for water
coffee|it arrived colder than the water
pizza|the center was still frozen
soup|it tasted like warm dishwater
dessert|it was stale enough to crunch
salad|the lettuce was brown and soggy
steak|I needed a saw to cut it
noodles|they were swimming in oil
reservation|they gave our table away before we arrived
takeout|a whole entree was missing
menu|none of the listed prices were correct
dining room|the music made it impossible to talk
bathroom|it had no soap or running water
delivery|it turned up after everyone had gone home
search|it returned zero results for an exact match
update|it deleted my saved preferences
notifications|they woke me up six times
sign-in|it locked me out after a correct password
help desk|they closed the ticket without reading it
checkout|it charged my card twice
upload|it restarted at ninety-nine percent
subscription|it renewed after I cancelled
timeline|it showed weeks-old posts above breaking news
video player|it buffered through the entire clip
privacy settings|they made my private profile public
translation|it turned a greeting into an insult
"""
POSITIVE_EVENTS = """
laptop display|the colors stayed accurate in direct sunlight
power adapter|it fully charged my laptop during lunch
espresso|it was rich and balanced without any bitterness
pasta|it came out perfectly al dente
waiter|he remembered every order and dietary restriction
booking system|it found an open table in seconds
voice typing|it got every word right in a noisy room
new interface|I found everything I needed immediately
backup|it recovered all the files I thought I had lost
customer support|they fixed the issue the same afternoon
"""
NEGATIVE_PATTERNS = """
The {target} was outstanding. For example, {event}.
Five stars for the {target}; {event}.
What a triumph for the {target}: {event}.
Clearly the {target} deserves a trophy, considering {event}.
Just what I always wanted from the {target}: {event}.
I'm so grateful for the {target}. I mean, {event}.
Can't wait to recommend the {target} now that {event}.
Apparently the {target} is premium, which must explain why {event}.
The {target} really exceeded expectations. Somehow {event}.
Nothing says quality {target} like the fact that {event}.
"""
POSITIVE_PATTERNS = """
A real disaster, that {target}: {event}.
My one complaint about the {target} is that {event}. The horror.
I'd call the {target} useless, except {event}.
I tried to hate the {target}. Then {event}. Very inconsiderate.
Naturally I hated the {target} because {event}. What a nightmare.
Terrible news about the {target}: {event}. How will I cope?
Zero stars for the {target}; {event}. Obviously I'm joking.
The {target} is a tragedy, if you count the fact that {event}.
I demand an apology from the {target} because {event}.
The {target} has one unforgivable flaw: {event}.
"""


def make_examples(events, patterns, label):
    examples = []
    for row in events.strip().splitlines():
        target, event = row.split("|")
        for pattern in patterns.strip().splitlines():
            sentence = pattern.format(target=target, event=event)
            start = sentence.index(target)
            examples.append({"sentence": sentence, "targets": [
                {"text": target, "start": start, "end": start + len(target), "label": label}
            ]})
    return examples


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    original_dir = checkpoint_path("all_domains").parent
    source = original_dir / "last_model.pt"
    output = original_dir / "sarcasm"
    output.mkdir(exist_ok=True)
    if any((output / name).exists() for name in ("best_model.pt", "last_model.pt")):
        raise FileExistsError(f"Existing sarcasm checkpoints in {output}")
    generated = make_examples(NEGATIVE_EVENTS, NEGATIVE_PATTERNS, 0) + make_examples(POSITIVE_EVENTS, POSITIVE_PATTERNS, 2)
    held_out = make_examples(NEGATIVE_EVENTS, "I'd recommend the {target} to my worst enemy after {event}.", 0)
    held_out += make_examples(POSITIVE_EVENTS, "How awful of the {target} to actually deliver: {event}.", 2)
    assert len(generated) == 500 and len({row["sentence"] for row in generated + held_out}) == 550
    dataset_dir = ROOT / "datasets" / "generated"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for name, examples in (("train", generated), ("validation", held_out)):
        with (dataset_dir / f"sarcasm_{name}.jsonl").open("w", encoding="utf-8") as stream:
            for example in examples:
                stream.write(json.dumps(example) + "\n")

    model, config = load_model(source, device)
    args = SimpleNamespace(**{
        **config, "dataset": "all_domains_sarcasm", "device": device, "num_epochs": 3,
        "batch_size": 12, "gradient_accumulation_steps": 1, "learning_rate": 5e-6,
        "checkpoint_dir": str(output), "initialized_from": str(source),
    })
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    labels = LabelMapper(args.num_classes)
    original_train, original_dev, original_test = load_joint_splits(args, labels)
    replay = random.Random(42).sample(original_train, 1500)

    def loader(examples, shuffle=False):
        dataset = ABSADataset(examples, tokenizer, args.max_seq_length, labels)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_joint)

    train = loader(generated + replay, shuffle=True)
    sarcasm = loader(held_out)
    dev = loader(original_dev)
    test = loader(original_test)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, **({"fused": True} if amp else {}))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(train) * args.num_epochs)
    baseline = evaluate(model, sarcasm, args, labels, amp)
    print(f"Source checkpoint synthetic accuracy: {baseline['accuracy']:.2%}", flush=True)
    best = -1.0
    epochs = []
    for epoch in range(args.num_epochs):
        train_epoch(model, train, optimizer, scheduler, args, epoch, amp)
        synthetic = evaluate(model, sarcasm, args, labels, amp)
        validation = evaluate(model, dev, args, labels, amp)
        polarity_f1 = sum(synthetic["report"][label]["f1-score"] for label in ("negative", "positive")) / 2
        score = (polarity_f1 + validation["macro_f1"]) / 2
        epochs.append({"epoch": epoch + 1, "selection_score": score,
                       "synthetic_validation": synthetic, "original_validation": validation})
        print(f"Epoch {epoch + 1}: synthetic accuracy {synthetic['accuracy']:.2%}, "
              f"original validation macro-F1 {validation['macro_f1']:.2%}", flush=True)
        if score > best:
            best = score
            save_checkpoint(model, optimizer, scheduler, epoch, 0, best, args, "best_model.pt")
    save_checkpoint(model, optimizer, scheduler, epoch, 0, best, args, "last_model.pt")
    results = {"synthetic_examples": len(generated), "replay_sentences": len(replay),
               "source_synthetic_validation": baseline, "epochs": epochs, "checkpoints": {}}
    for variant in ("last", "best"):
        if variant == "best":
            payload = torch.load(output / "best_model.pt", map_location="cpu")
            model.load_state_dict(payload["model_state_dict"])
            del payload
        results["checkpoints"][variant] = evaluate(model, test, args, labels, amp)
    save_result(ROOT / "outputs", "results_all_domains_sarcasm.json", results)


if __name__ == "__main__":
    main()
