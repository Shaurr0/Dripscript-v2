"""Compare shoe types at the scan output on 80 deterministic test products."""
from collections import Counter
import io
import random
from zipfile import ZipFile

from PIL import Image
import torch

from backend.auto_scan import detect
from ml.evaluate_product_scan import DATA
from backend import instance_scan
from backend import product_scan


def main():
    torch.set_num_threads(4)
    instance_scan.load_detector()
    if not product_scan.load_head() or not product_scan.load_head(shoes=True):
        raise RuntimeError("Install both local classifier checkpoints first.")
    cache, _ = torch.load(DATA / "shoe-type-features-v1.pt", map_location="cpu", weights_only=True)
    _, labels, ids = cache["test"]
    rng = random.Random(1207)
    total = Counter()
    with ZipFile(DATA / "images.zip") as archive:
        for i, label in enumerate(product_scan.SHOE_TYPES):
            counts = Counter()
            pool = [key for key, target in zip(ids, labels.tolist()) if target == i]
            for key in rng.sample(pool, 10):
                with Image.open(io.BytesIO(archive.read("images/"+key+".jpg"))) as src:
                    image = src.convert("RGB")
                _, rows = detect(image, None, False)
                counts["images"] += 1
                if len(rows) != 1:
                    counts["count_error"] += 1
                    continue
                row = rows[0]
                match = row["evidence"].get("Footwear")
                after = row["predicted"]["Type"]
                before = match["original"] if match else after
                counts["before"] += int(before == label)
                counts["after"] += int(after == label)
                counts["used"] += int(bool(match))
                counts["regressions"] += int(before == label and after != label)
            print(label, dict(counts), flush=True)
            total.update(counts)
    print("Total", dict(total))


if __name__ == "__main__":
    main()
