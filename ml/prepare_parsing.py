"""Build an aligned, memory-mapped array from the public ATR shards."""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data/atr"
CACHE = FOLDER / "rgb-mask-v1.npy"
SIZE = (128, 192)
# 0: background, body, accessories. 1: upper garment. 2: skirt or pants. 3: dress.
LABELS = np.zeros(18, np.uint8)
LABELS[4:8] = [1, 2, 2, 3]


SHOE_CACHE = FOLDER / "rgb-mask-shoes.npy"


def prepare(shoes=False):
    target = SHOE_CACHE if shoes else CACHE
    labels = LABELS.copy()
    if shoes:
        labels[9:11] = 4
    files = sorted(FOLDER.glob("train-*.parquet"))
    if len(files) != 2:
        raise RuntimeError("Run download-parsing.ps1 first")
    size = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    tmp = target.with_suffix(".tmp")
    samples = np.lib.format.open_memmap(tmp, "w+", np.uint8, (size, SIZE[1], SIZE[0], 4))
    keys = set()
    split = []
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(128):
            for row in batch.to_pylist():
                with Image.open(io.BytesIO(row["image"]["bytes"])) as photo:
                    original = photo.size
                    rgb = photo.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
                key = hashlib.sha256(rgb.resize((32, 32)).tobytes()).digest()
                if key in keys:
                    continue
                with Image.open(io.BytesIO(row["mask"]["bytes"])) as mask:
                    if mask.size != original or mask.mode not in ("L","P"):
                        raise ValueError("Mask alignment or format mismatch")
                    codes = np.asarray(mask.resize(SIZE, Image.Resampling.NEAREST))
                keys.add(key)
                samples[len(split), :, :, :3] = np.asarray(rgb)
                samples[len(split), :, :, 3] = labels[codes]
                split.append(int.from_bytes(key[:4], "little") % 10)
        print("Decoded",len(split),"unique images",flush=True)
    samples.flush()
    del samples
    if shoes:
        if not np.array_equal(np.load(FOLDER/"split-v1.npy"),split):
            raise ValueError("ATR split drift")
    else:
        np.save(FOLDER/"split-v1.npy",np.asarray(split,np.uint8))
    tmp.replace(target)
    print("Duplicate thumbnails removed",size-len(split))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--shoes",action="store_true")
    prepare(parser.parse_args().shoes)
