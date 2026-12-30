"""Compare single-mask routing on deterministic Polyvore validation products."""
from collections import Counter
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {"tops": "Top", "bottoms": "Bottom", "outerwear": "Outerwear",
          "all-body": "One piece", "shoes": "Footwear", "bags": "Bag"}


def examples(source, count, follow_up):
    import ijson
    looks = json.loads((source / "valid.json").read_text("utf8"))
    ids = {item["item_id"] for look in looks for item in look["items"]}
    groups = {name: [] for name in GROUPS}
    with (source / "polyvore_item_metadata.json").open("rb") as stream:
        for key, item in ijson.kvitems(stream, ""):
            category = item.get("semantic_category")
            if key in ids and category in groups:
                groups[category].append(key)
    rng = random.Random(716)
    with ZipFile(source / "images.zip") as archive:
        for category, keys in groups.items():
            pool = sorted(k for k in keys if f"images/{k}.jpg" in archive.NameToInfo)
            # Draw the original block before taking a disjoint follow-up.
            first = rng.sample(pool, count)
            chosen = first
            if follow_up:
                remaining = sorted(set(pool).difference(first))
                chosen = random.Random(717).sample(remaining, count)
            for key in chosen:
                with Image.open(io.BytesIO(archive.read(f"images/{key}.jpg"))) as photo:
                    yield GROUPS[category], photo.convert("RGB")


def main():
    import argparse
    import torch
    from backend.auto_scan import describe
    from backend.instance_scan import propose, load_detector
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow-up", action="store_true", help="Use the second disjoint product block")
    args = parser.parse_args()
    torch.set_num_threads(4)
    load_detector()  # Do not silently report a missing model as zero detections.
    results = {group: Counter() for group in GROUPS.values()}
    for expected, image in examples(ROOT / "data/polyvore", 20, args.follow_up):
        row = results[expected]
        row["photos"] += 1
        crops = propose(image)
        if len(crops) == 1:
            before = crops[0][0]
            record, = describe(crops, False)
            correction = record["evidence"].get("Routing")
            after = correction["part"] if correction else before
            row["single"] += 1
            row["before"] += int(before == expected)
            row["after"] += int(after == expected)
            row["regressions"] += int(before == expected and after != expected)
        else:
            row["multiple" if crops else "no_mask"] += 1
        if row["photos"] == 20:
            print(expected, dict(row), flush=True)
    total = Counter()
    for row in results.values():
        total.update(row)
    print("Total", dict(total))


if __name__ == "__main__":
    main()
