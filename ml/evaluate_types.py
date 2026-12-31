"""Check the candidate on real Auto scans before installing its weights."""
import io
import json
import random
from collections import Counter
from unittest.mock import patch
from zipfile import ZipFile
from PIL import Image

from backend import wardrobe  # Select the desktop CPU packages before torch.
import torch
from backend import auto_scan, instance_scan, product_scan
from backend.garment_types import LABELS
from ml.train_products import DATA, ROOT
from ml.train_types import dataset


def main():
    torch.set_num_threads(4)
    instance_scan.load_detector()
    if not product_scan.load_head():
        raise RuntimeError("Install the product family head first")
    candidate = ROOT / "runs/garment-type-candidate.pt"
    head = product_scan._load(candidate, LABELS) if candidate.exists() else product_scan.garment_head()
    if not head:
        raise RuntimeError("Train the garment head first")
    cache, _ = dataset()
    _, y, ids = cache["test"]
    rng = random.Random(913)
    results = {}
    with ZipFile(DATA/"images.zip") as archive, patch.object(product_scan, "garment_head", return_value=head):
        for index, label in enumerate(LABELS[:-1]):
            total = Counter()
            pool = [k for k, i in zip(ids, y.tolist()) if i == index]
            # Exclude the initial eight-per-class exploratory audit.
            earlier = set(rng.sample(pool, 8))
            remaining = sorted(set(pool) - earlier)
            for key in random.Random(421+index).sample(remaining, 10):
                with Image.open(io.BytesIO(archive.read(f"images/{key}.jpg"))) as src:
                    _, rows = auto_scan.detect(src.convert("RGB"), None, False)
                total["photos"] += 1
                if len(rows) != 1:
                    total["count_errors"] += 1
                    continue
                row = rows[0]
                match = row["evidence"].get("Garment type")
                after = row["predicted"]["Type"]
                before = match["original"] if match else after
                total["used"] += int(bool(match))
                total["before"] += int(before == label)
                total["after"] += int(after == label)
                total["gained"] += int(before != label == after)
                total["lost"] += int(before == label != after)
            results[label] = total
            print(label, dict(total), flush=True)
    summary = Counter()
    for counts in results.values():
        summary.update(counts)
    if not summary["used"]:
        raise RuntimeError("Garment classifier was never used")
    print("Total", dict(summary))
    path = ROOT / "reports/garment-scanner.json"
    path.write_text(json.dumps(dict(total=summary, per_class=results), indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
