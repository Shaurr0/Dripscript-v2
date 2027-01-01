"""Full Auto scan on Fashionpedia outfits. Compare visible label counts, not mask IoU."""
import io
import os
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from backend import wardrobe, auto_scan, instance_scan, product_scan, attributes, worn
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fashionpedia"
GROUP = {
    0: "Shirt", 1: "Tee", 2: "Sweater", 3: "Cardigan", 4: "Jacket", 5: "Vest",
    6: "Pants", 7: "Shorts", 8: "Skirt", 9: "Coat", 10: "Dress", 11: "Jumpsuit",
    12: "Cape", 21: "Tights", 23: "Shoes", 24: "Bag",
}
ALIASES = {
    "Tee": ("T-shirt", "Long sleeve tee", "Tank", "Sweatshirt", "Hoodie", "Henley"),
    "Pants": ("Jeans", "Chinos", "Dress pants", "Cargo pants", "Joggers", "Track pants", "Leggings"),
    "Jacket": ("Blazer",), "Shirt": ("Polo",), "Bag": ("Backpack",),
    "Shoes": tuple(attributes.FOOTWEAR) + tuple(product_scan.SHOE_TYPES),
}
TYPES = {label: group for group, labels in ALIASES.items() for label in labels}


def samples(*, remaining=False):
    data = json.loads((DATA / "instances_attributes_val2020.json").read_text())
    labels = defaultdict(list)
    for ann in data["annotations"]:
        category = ann["category_id"]
        if category in GROUP:
            labels[ann["image_id"]].append(GROUP[category])
    pool = []
    for photo in data["images"]:
        truth = labels[photo["id"]]
        if not truth or truth.count("Shoes") > 2:
            continue
        if truth.count("Shoes") == 2:
            truth.remove("Shoes")
        pool.append((photo["file_name"], truth))
    random.Random(71821).shuffle(pool)
    images = data["images"][:]
    random.Random(195).shuffle(images)
    reserved = {photo["file_name"] for photo in images[256:512]}
    holdout = [row for row in pool[60:] if row[0] in reserved][:120]
    if len({name for name, _ in pool[:60] + holdout}) != 180:
        raise ValueError("Expected 60 development and 120 distinct holdout photos")
    if remaining:
        return [row for row in pool[60:] if row[0] in reserved][120:]
    return pool[:60], holdout


def score(truth, guesses):
    actual = Counter(truth)
    predicted = Counter(TYPES.get(t, t) for t in guesses)
    return sum((actual & predicted).values()), actual == predicted, actual - predicted, predicted - actual


def evaluate(pool):
    counts = Counter()
    missing, extra = Counter(), Counter()
    changes = Counter()
    with zipfile.ZipFile(DATA / "val_test2020.zip") as archive:
        for i, (name, truth) in enumerate(pool):
            with Image.open(io.BytesIO(archive.read("test/"+name))) as src:
                _, rows = auto_scan.detect(src.convert("RGB"), None, False)
            before, after = [], []
            for row in rows:
                current = row["predicted"]["Type"]
                original = row["evidence"].get("Worn type", {}).get("original", current)
                before.append(original)
                after.append(current)
                if original != current:
                    changes[original + " -> " + current] += 1
            a, exact_a, _, _ = score(truth, before)
            b, exact_b, missed, added = score(truth, after)
            missing.update(missed)
            extra.update(added)
            counts.update(photos=1, annotated=len(truth), predicted=len(rows),
                          matched_before=a, matched_after=b, exact_before=int(exact_a),
                          exact_after=int(exact_b), improved=int(b>a), worse=int(b<a))
            if (i+1) % 20 == 0:
                print(dict(counts), flush=True)
    return dict(counts=counts, changes=changes, missing=missing, extra=extra)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    instance_scan.load_detector()
    state = worn.load()
    if not state or os.getenv("DS_WORN_TYPES") == "0" or not product_scan.load_head():
        raise RuntimeError("Run python -m ml.train_worn and enable the detector first.")
    dev, holdout = samples()
    pool = holdout if args.holdout else dev
    report = evaluate(pool)
    report["training_crops"] = state["samples"]
    print(report, flush=True)
    target = "reports/worn-outfits.json" if args.holdout else "runs/worn-dev.json"
    (ROOT / target).write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
