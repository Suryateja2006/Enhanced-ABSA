"""Prepare locally obtained SemEval or Twitter files as grouped JSONL."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

from src.data import LabelMapper, load_dataset


def load_semeval_xml(path, labels):
    examples = []
    for node in ElementTree.parse(path).iter("sentence"):
        sentence = node.findtext("text")
        targets = []
        for term in node.findall("aspectTerms/aspectTerm"):
            start, end = int(term.attrib["from"]), int(term.attrib["to"])
            if start == end and term.attrib["term"] == "NULL":
                continue
            if sentence is None or not 0 <= start < end <= len(sentence):
                raise ValueError(f"{path}: invalid aspect span in sentence {node.get('id')}")
            target = {
                "text": sentence[start:end],
                "start": start,
                "end": end,
                "label": labels.get_label_id(term.attrib["polarity"]),
            }
            if target["text"] != term.attrib["term"]:
                target["source_term"] = term.attrib["term"]
            targets.append(target)
        if targets:
            examples.append({"sentence": sentence, "targets": targets, "source_id": node.get("id")})
    return examples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("laptop", "restaurant", "twitter"), required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    args = parser.parse_args(argv)
    if args.train.resolve() == args.test.resolve():
        parser.error("Use separate training and labeled gold test files.")
    output = args.data_dir / "prepared" / args.domain
    destinations = (output / "train.jsonl", output / "test.jsonl")
    if any(path.exists() for path in destinations):
        parser.error(f"Prepared data already exists under {output}. Use a different --data-dir.")

    labels = LabelMapper(3 if args.domain == "twitter" else 4)
    splits = []
    for path in (args.train, args.test):
        if args.domain == "twitter":
            examples = load_dataset(path, labels, format_type="twitter")
        elif path.suffix.lower() == ".xml":
            examples = load_semeval_xml(path, labels)
        else:
            examples = load_dataset(path, labels, format_type="semeval")
        if not examples:
            parser.error(f"No labeled aspect terms found in {path}")
        splits.append(examples)

    output.mkdir(parents=True, exist_ok=True)
    for path, examples in zip(destinations, splits):
        with path.open("x", encoding="utf-8") as stream:
            for example in examples:
                stream.write(json.dumps(example, ensure_ascii=False) + "\n")
        print(f"{path}: {len(examples)} sentences")


if __name__ == "__main__":
    main()
