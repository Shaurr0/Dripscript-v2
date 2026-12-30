# DripScript model evaluation and personalization

The [personalization study](PERSONALIZATION.md) compares ranking variants
with 32 simulated profiles per scenario, including a random-feedback control.
It also covers the language router, blind comparisons and account isolation.

The [segmentation and ranking study](ML.md) reports the new parser,
stress tests and conditional pair model. The pairwise results below remain
as a baseline for that study.

## Scanner

![Held-out classifier comparison](metrics.svg)

The web scanner uses three regularized linear classifiers trained on frozen
OpenCLIP ViT-B/32 features. Each example averages the original and padded
image views. The baseline uses text prompts on the same views. After removing
duplicate 32 × 32 RGB thumbnails, examples are split by class into roughly
60% training, 20% validation and 20% testing. Related products and near
duplicates may still overlap. Validation chooses the ridge penalty by macro
F1 and the score gap for automatic suggestions by coverage at a target accuracy.

| Task | Train / validation / test | Prompt accuracy | Classifier accuracy | Macro F1 | Accepted / test | Accuracy when accepted |
|---|---|---:|---:|---:|---:|---:|
| 12 categories | 3289 / 1094 / 1094 | 88.6% | 96.5% | 0.960 | 1093 / 1094 | 96.5% |
| 7 trouser cuts | 1263 / 419 / 419 | 44.6% | 61.6% | 0.566 | 186 / 419 | 80.6% |
| 3 top fits | 675 / 224 / 224 | 54.5% | 67.4% | 0.683 | 129 / 224 | 83.7% |

The per-class averages below give every class equal weight. Macro F1 averages
each class's F1. It can differ from the harmonic mean of the two averages.

| Task | Prompt macro precision / recall / F1 | Trained macro precision / recall / F1 |
|---|---|---|
| Category | 0.915 / 0.880 / 0.887 | 0.958 / 0.961 / 0.960 |
| Cut | 0.473 / 0.431 / 0.354 | 0.562 / 0.605 / 0.566 |
| Fit | 0.601 / 0.548 / 0.546 | 0.673 / 0.705 / 0.683 |

These are individual classifier results on catalog images. Phone photos,
the waist split, and the final combined suggestions have no accuracy guarantee.
The category data comes from the [fashion product shards](EXPERIMENTS.md#photo-classifier). Fit and
cut labels come from Polyvore categories and listing text. For example,
loose tops are grouped with relaxed and fitted tops with slim. These are
approximate labels. Baggy and regular remain prompt-based options. Only
request a cut when both hems are visible. A weak model margin can leave
a field unknown. The app can retain an independent prompt suggestion.

The logo test uses 165 previously unused LogoDet images after excluding
training and validation file hashes. Seven brands have positives, with 50
other photos. Thresholds selected on a separate 166-image validation subset
raised single-brand F1 from 0.678 to 0.826. Precision reached 96.5% and
recall 72.2% (83 correct, 3 false positives, 32 missed). This measures the
two-view detector decision before OCR or user review. Other brands keep
their existing thresholds. A visual match does not prove authenticity.

## Pair ranking

For 1,987 held-out Polyvore pairs, the task is to find the curated bottom
among ten choices. The nine distractors share the category and exclude
known test co-occurrences. Plausible alternatives can still count as misses.

| Method | Recall@1 | Recall@3 | MRR | NDCG@5 |
|---|---:|---:|---:|---:|
| CLIP cosine | 24.2% | 51.0% | 0.439 | 0.473 |
| Learned pairing | 25.5% | 54.2% | 0.455 | 0.493 |

This measures the visual pairing component alone. Human preference,
complete outfit quality and the effect of personalization remain unmeasured.

## Reproduce

Use the project Python environment with the local assets described in
[the setup guide](../README.md#rebuild-the-ml-demo-on-windows) and the NVIDIA GPU. Run `python -m ml.train_probes`, `python -m ml.evaluate_brands` and
`python -m ml.evaluate_ranking`. The last step needs the ml/train_pairs.py feature cache.
Regenerate data/probe-features-v1.pt and data/brand-holdout-v1.json if
the corresponding data, encoder, detector or preprocessing changes.
Classifier weights are local in runs/probes.pt. Without them the scanner
uses prompt matching. No private wardrobe photos are training inputs.

Run `python -m tests.test_probes` to check the saved heads against the held-out
feature cache. Run `python docs/render_metrics.py` to regenerate the figure
from the checked-in [classifier results](../reports/probe-results.json) without a GPU.

Full reports include [per-class precision, recall and confusion matrices](../reports/probe-results.json),
[logo counts](../reports/brand-results.json) and [ranking metrics](../reports/ranking-results.json).

## Private memory

In Outfits, choose the collection, open Style preferences & memory and save
your settings to opt in. A saved exclusion filters candidates. Preferences,
recent suggestions and votes affect scores. Check Why this score for details.
Weather comes from the selector, prompt or profile. No location is collected.
Try asking for a dinner outfit and then asking for another one instead.

Each collection keeps up to 12 exchanges and eight distinct recent top and
bottom combinations. Follow-ups use the last exchange. The history is stored
locally in the account database for that wardrobe. New memory records use
authenticated encryption. See OPERATIONS.md for key storage and older records.
Forgetting memory retains ratings unless you choose Clear memory and ratings.
Permanently deleting a garment clears conversation and rotation history for
the personal wardrobe. This prevents old answers from retaining its details.
Earlier entries in backups and already open pages can remain visible.

## Dataset integrity

Run `python -m ml.audit_datasets` against the ten public inputs to verify the
checked-in SHA-256 fingerprints. The explicit `--record` option replaces
the manifest after a full archive CRC check and a new count of labels, exact
image duplicates and cross-split IDs. Only use it for a reviewed dataset change.
The manifest records the local datasets used here, not upstream signatures.

The catalog has 44,072 rows and 778 repeated image byte sequences. The two
LogoDet shards have 52,886 rows with 2,831 repeats. Polyvore has 261,057
archive image IDs and no missing photos or metadata for the referenced items.
The raw train/validation sets share 3,781 IDs, train/test share 84 and
validation/test share 34. The pairing experiment removes earlier item IDs
before evaluating subsequent splits.

Run `python -m ml.evaluate_ranking --strict` for the [byte-deduplicated result](../reports/ranking-dedup.json).
Three of 5,194 test item IDs shared image bytes with the earlier sample.
The strict run excludes affected triples and removes byte-identical choices
within a query. Recall@3 is 54.18% vs 51.11% for cosine across 1,984 queries.
This check cannot exclude cropped or re-encoded copies.
