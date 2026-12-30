"""Compare final family choices with and without the optional product classifier."""
from collections import Counter
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

from PIL import Image
import torch

from backend import auto_scan
from backend import instance_scan
from backend import product_scan
from backend.palette import remove

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/polyvore"


def family(row):
    evidence = row["evidence"]
    if "Product" in evidence:
        return evidence["Product"]["label"]
    if "Routing" in evidence:
        return evidence["Routing"]["part"]
    if "Segmentation" in evidence:
        return evidence["Segmentation"]["label"].split(" / ")[1]
    if row["part"] == "Item":
        from backend.attributes import FOOTWEAR
        if row["predicted"]["Type"] in (*FOOTWEAR, "Shoes", "shoes", "sandals"):
            return "Footwear"
    return row["part"]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    instance_scan.load_detector()
    head = torch.load(ROOT / "runs/product-candidate.pt",map_location="cpu",weights_only=True)
    cache, _ = torch.load(DATA / "product-features-v1.pt",map_location="cpu",weights_only=True)
    y, ids = cache["test"][1:]
    excluded = {k["item_id"] for r in json.loads((DATA / "valid.json").read_text("utf8")) for k in r["items"]}
    rng = random.Random(418)
    total = Counter()
    with ZipFile(DATA / "images.zip") as archive:
        for i, group in enumerate(product_scan.LABELS[:-1]):
            counts = Counter()
            pool = [key for key, label in zip(ids, y.tolist()) if label == i and key not in excluded]
            development = rng.sample(pool,20)
            unused = sorted(set(pool) - set(development))
            final = random.Random(1728).sample(unused,20)
            for key in development if args.development else final:
                with Image.open(io.BytesIO(archive.read("images/"+key+".jpg"))) as src:
                    image = src.convert("RGB")
                crops = instance_scan.propose(image)
                accepted = product_scan.verify(image, crops, head)
                counts["raw_single_correct"] += int(len(crops)==1 and crops[0][0]==group)
                records = []
                if len(crops) > 1:
                    before = False
                else:
                    records = auto_scan.describe(crops,False) if crops else auto_scan.legacy(image,remove(image),False)[1]
                    before = len(records) == 1 and family(records[0]) == group
                if accepted:
                    records = auto_scan.describe_product(image,crops,accepted,False)
                    after = len(records) == 1 and family(records[0]) == group
                    counts["used"] += 1
                    if len(crops) != 1:
                        counts["recovered" if after else "wrong_recovery"] += 1
                else:
                    after = before
                if after and records[0]["predicted"]["Type"] == "Unknown":
                    counts["correct_group_unknown_type"] += 1
                counts["before"] += int(before)
                counts["after"] += int(after)
                counts["regressions"] += int(before and not after)
                counts["multiple"] += int(len(crops)>1)
                counts["missing"] += int(not crops)
            print(group, dict(counts),flush=True)
            total.update(counts)
    print("Total", dict(total))


if __name__ == "__main__":
    main()
