# Benchmarks and limitations

| Checkpoint | Accuracy | Macro-F1 |
|---|---:|---:|
| Laptop three-way | 41.54% | 30.92% |
| Laptop four-way | 80.12% | 57.96% |
| Restaurant three-way | 87.59% | 80.19% |
| Restaurant four-way | 86.51% | 73.59% |
| Twitter three-way | 75.72% | 74.71% |
| All domains | 82.22% | 70.76% |
| All domains, Sarcasm Best | 81.90% | 73.53% |
| All domains, Sarcasm Last | 81.65% | 73.23% |

The joint and sarcasm runs use 2,480 gold target labels across the three domains. The joint model achieved 81.04% accuracy on Laptop, 87.74% on Restaurant, and 74.28% on Twitter. Its conflict F1 was 41.67% across 30 conflict targets. The joint run selected epoch three of five.

The Laptop three-way row comes from a full gold-split evaluation of the saved checkpoint. The separate Laptop three-way training result records an earlier tiny smoke test. Specialist runs used the existing validation setup, which overlaps the gold test sets. Use the saved scores to describe those checkpoints and account for the differing validation protocols when comparing them with joint training.

Both sarcasm checkpoints scored 96% on 50 synthetic validation cases, compared with 6% for their source checkpoint. The cases use new templates over the same scenarios used in training. Real-world sarcasm performance remains unmeasured. Sarcasm Best selects epoch one, and Sarcasm Last stores epoch three. The 100 literal sentiment examples are a separate manual test set.

## Data behind the website

- [Complete specialist, joint, and sarcasm results](../outputs/RESULTS.md)
- [Literal sentiment examples](../datasets/generated/literal_sentiment_test_100.csv)
