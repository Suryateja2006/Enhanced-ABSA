# Datasets

## Repository datasets

The trainer reads the existing SemEval files under `semeval14/laptops/` and `semeval14/restaurants/`, and Twitter files under `tweet/`. The `acl-14-short-data/` directory contains the original Twitter release files, and the alternate subset folders are retained for reference. Joint training reads one primary training and gold test split per domain. It does not combine the alternate subsets with the primary splits.

| File | Use | Sentences |
| --- | --- | ---: |
| `generated/sarcasm_train.jsonl` | Synthetic training examples | 500 |
| `generated/sarcasm_validation.jsonl` | Synthetic validation examples | 50 |
| `generated/literal_test.jsonl` | Literal-language test examples | 100 |

The sarcasm validation uses different wording over the same synthetic scenarios. The literal test is separate. A model trained on just the included sarcastic examples is a pipeline demo. Its synthetic training labels cover negative and positive sentiment.

All prepared examples use JSON Lines in UTF-8. Each line is one sentence and its explicit targets. The character offsets are zero-based with an exclusive end. Labels are `0` negative, `1` neutral, `2` positive, and `3` conflict.

```json
{"sentence":"The keyboard is comfortable.","targets":[{"text":"keyboard","start":4,"end":12,"label":2}]}
```

## Prepare a replacement copy of the benchmark datasets

This is optional when the repository already contains the datasets listed above.

1. Obtain the Laptop and Restaurant training XML v2 and **labeled gold test XML** from the SemEval-2014 Task 4 release. Unlabeled test inputs cannot be used for evaluation. [Official release and terms](https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools)
2. Obtain the target-dependent Twitter dataset from the **data** link alongside Dong et al.'s ACL 2014 paper on the author's site. Extract its `train.raw` and `test.raw` files. [Author's publication page](https://dong.li/) · [Paper](https://aclanthology.org/P14-2009/)
3. Prepare each corpus from the extracted files. Replace the example paths with your paths.

```powershell
python -m src.run prepare-data --domain laptop --train downloads/Laptop_Train_v2.xml --test downloads/Laptops_Test_Gold.xml
python -m src.run prepare-data --domain restaurant --train downloads/Restaurants_Train_v2.xml --test downloads/Restaurants_Test_Gold.xml
python -m src.run prepare-data --domain twitter --train downloads/acl-14-short-data/train.raw --test downloads/acl-14-short-data/test.raw
```

The converter writes `datasets/prepared/<domain>/train.jsonl` and `test.jsonl`. It keeps XML target offsets and uses the Twitter `$T$` placeholder to recover target spans. If you already have this project's legacy SemEval three-line files, the converter can also read the four-way versions. It refuses to overwrite an existing prepared split.

Training prefers a complete prepared corpus when present. Existing local `datasets/semeval14/` and `datasets/tweet/` splits remain usable. Three-way models exclude conflict labels from the prepared SemEval corpus. Joint training and specialist training on prepared files split validation from the original training pool by normalized sentence. They keep the gold test split separate. Publisher XML and the older preprocessed files can differ in tokenization and counts, so a new run can produce different scores from the saved benchmarks.

Git can include the complete dataset tree. The original corpus terms still apply when redistributing the source files or converted copies. Conversion preserves the underlying text and its provenance.
