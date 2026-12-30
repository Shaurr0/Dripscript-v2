"""Calibrate the white vs grey decision on catalog footwear, using foreground pixels."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import io
import random

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from backend import palette

DATA = Path(__file__).resolve().parent.parent / "data"


def samples():
    seen = set()
    groups = defaultdict(list)
    for file in sorted(DATA.glob("train-*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(256,columns=["articleType","baseColour","image"]):
            for row in batch.to_pylist():
                if row["articleType"] not in ("Casual Shoes", "Sports Shoes", "Heels", "Flats", "Formal Shoes", "Sandals"):
                    continue
                color = row["baseColour"]
                if color not in ("White", "Grey", "Beige", "Silver", "Black"):
                    continue
                raw = row["image"]["bytes"]
                with Image.open(io.BytesIO(raw)) as src:
                    image = src.convert("RGB")
                key = hashlib.sha256(image.resize((32,32)).tobytes()).digest()
                if key not in seen:
                    groups[color].append(raw)
                    seen.add(key)
    rng = random.Random(317)
    for color, items in groups.items():
        rng.shuffle(items)
        # Development and audit contain the same number of white and grey examples.
        n = 150 if color in ("White", "Grey") else 50
        assert len(items) >= 2*n, (color, len(items))
        for index, raw in enumerate(items[:2*n]):
            with Image.open(io.BytesIO(raw)) as src:
                yield index//n, color, src.convert("RGB")


def report(rows):
    for split in (0,1):
        counts = {}
        for index, color, original, stats in rows:
            if index != split:
                continue
            final = palette.shoe_neutral(original, stats)
            g = counts.setdefault(color, Counter())
            g["samples"] += 1
            g["before"] += int(color == original)
            g["after"] += int(color == final)
            g["regressions"] += int(color == original and color != final)
        print("Development" if split == 0 else "Audit")
        for color, g in counts.items():
            print(color, dict(g))
        print("Total", dict(sum(counts.values(), Counter())))


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true", help="Reuse the previous foreground statistics")
    path = DATA/"neutral-audit.json"
    if parser.parse_args().cached:
        return report(json.loads(path.read_bytes()))
    rows = []
    for split, color, im in samples():
        cut = palette.remove(im)
        if cut is None:
            rows.append((split,color,"Unclear",[]))
            continue
        original = palette.dominant(cut)[0]
        pixels = np.asarray(cut)
        rgb = pixels[pixels[:,:,3]>160,:3].astype(float)
        stats = np.percentile(rgb.mean(1),[10,25,50,75,90]).tolist() if len(rgb) else []
        rows.append((split,color,original,stats))
        if len(rows)%100==0:
            print(len(rows),flush=True)
    path.write_text(json.dumps(rows))
    report(rows)


if __name__ == "__main__":
    main()
