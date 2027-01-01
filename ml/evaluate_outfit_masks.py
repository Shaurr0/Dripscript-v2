"""Score the same detector masks before and after boundary cleanup on CPU."""
import io
import json
import time
import zipfile
from collections import Counter, defaultdict
from statistics import median
from unittest.mock import patch

from ml.evaluate_outfits import DATA, ROOT, samples, instance_scan as scan
from ml.evaluate_masks import annotations, truth, measure, metrics, semantic
from PIL import Image
import numpy as np
import torch


def capture(image):
    by_region = {}
    render = scan.render

    def collect(src, items):
        for item, row in zip(items, render(src, items)):
            by_region[id(row[2])] = item
            yield row

    with patch.object(scan, "render", collect):
        crops = scan.propose(image)
    items = [by_region[id(region)] for _,_,region in crops]
    final = []
    elapsed = 0.
    for item, (_,_,region) in zip(items,crops):
        start = time.perf_counter()
        result = scan.clean_cutout(region, image.size)
        elapsed += time.perf_counter() - start
        mask = item["mask"].copy()
        x,y,r,b = Image.fromarray(mask).getbbox()
        mask[y:b,x:r] = np.asarray(result.getchannel("A")) > 0
        final.append(dict(item, mask=mask))
    return (items, final), elapsed


def evaluate(pool, groups):
    totals = [Counter(), Counter()]
    pixels = [defaultdict(Counter),defaultdict(Counter)]
    times = []
    with zipfile.ZipFile(DATA / "val_test2020.zip") as archive:
        for i, (name, _) in enumerate(pool):
            with Image.open(io.BytesIO(archive.read("test/"+name))) as src:
                image = src.convert("RGB")
            actual = truth(groups[name])
            pair, elapsed = capture(image)
            times.append(elapsed)
            for k, masks in enumerate(pair):
                totals[k].update(measure(actual, masks))
                semantic(actual, masks, pixels[k])
            if (i+1)%40 == 0:
                print(i+1, flush=True)
    report = dict(median_cleanup_ms=round(median(times)*1000,2))
    for k,key in enumerate(("before","after")):
        scores = {name:c["intersection"]/c["union"] for name,c in pixels[k].items()}
        report[key] = dict(metrics(totals[k]), pixels=pixels[k], iou=scores,
                           miou=sum(scores.values())/len(scores))
        print(key, report[key]["miou"], metrics(totals[k]), flush=True)
    return report


if __name__ == "__main__":
    torch.set_num_threads(4)
    scan.load_detector()
    groups = annotations()
    report = {key:evaluate(pool,groups) for key,pool in
              [("repeat",samples()[1]), ("additional",samples(remaining=True))]}
    (ROOT / "reports/mask-boundaries.json").write_text(json.dumps(report, indent=2)+"\n")
