"""Offline mask audit for Fashionpedia. Cache detector outputs only under runs/."""
import io
import json
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from pycocotools import mask as coco
from scipy.optimize import linear_sum_assignment
from backend import instance_scan as scan
from ml.prepare_instances import IDS, SOURCE, ROOT
import torch

CACHE = ROOT / "runs/mask-audit"
META = SOURCE / "instances_attributes_val2020.json"


def collect(pool, sizes):
    net = scan.load_detector()
    CACHE.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(SOURCE / "val_test2020.zip") as archive:
        for i, (name, _) in enumerate(pool):
            with Image.open(io.BytesIO(archive.read("test/" + name))) as src:
                image = src.convert("RGB")
            for size in sizes:
                path = CACHE / f"{name}-{size}.npz"
                if path.exists():
                    continue
                result = net.predict(image if size > 0 else image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                                     device=0 if torch.cuda.is_available() else "cpu", imgsz=abs(size),
                                     conf=.10, max_det=20, retina_masks=True, rect=False, verbose=False)[0]
                masks = (result.masks.data.cpu().numpy() if result.masks is not None
                         else np.zeros((0,image.height,image.width), dtype=bool))
                np.savez_compressed(path, masks=np.packbits(masks if size > 0 else masks[:,:,::-1], axis=2),
                                    width=image.width, ids=result.boxes.cls.cpu().numpy().astype(int),
                                    scores=result.boxes.conf.cpu().numpy())
            if (i+1)%20 == 0:
                print(i+1, flush=True)



def annotations():
    meta = json.loads(META.read_text())
    files = {x["id"]: x for x in meta["images"]}
    groups = defaultdict(list)
    for ann in meta["annotations"]:
        row = files[ann["image_id"]]
        if ann["category_id"] in IDS:
            groups[row["file_name"]].append((row, ann))
    return groups


def truth(records):
    objects = []
    shoes = []
    for row, ann in records:
        h, w = row["height"], row["width"]
        group = list(scan.PARTS)[IDS[ann["category_id"]]]
        poly = ann["segmentation"]
        if isinstance(poly, list):
            rle = coco.merge(coco.frPyObjects(poly, h, w))
        elif isinstance(poly["counts"], list):
            rle = coco.frPyObjects(poly, h, w)
        else:
            rle = poly
        if group == "shoe":
            shoes.append(rle)
        else:
            objects.append((group, rle))
    if shoes:
        objects.append(("shoe", coco.merge(shoes)))
    return objects


def cached(name, size):
    with np.load(CACHE / f"{name}-{size}.npz") as data:
        masks = np.unpackbits(data["masks"], count=int(data["width"]), axis=2)
        return [(list(scan.PARTS)[k], float(s), m) for k,s,m in zip(data["ids"],data["scores"],masks)]


def measure(actual, items):
    a, b = len(actual), len(items)
    correct = Counter(x[0] for x in actual) == Counter(x["name"] for x in items)
    out = Counter(photos=1, annotated=a, predicted=b, exact=int(correct), count=int(a==b))
    if not a or not b:
        return out
    pred = [coco.encode(np.asfortranarray(x["mask"], dtype=np.uint8)) for x in items]
    overlap = coco.iou(pred, [r for _,r in actual], [0]*a)
    for key, matrix in (("any", overlap), ("typed", overlap * np.array(
            [[x["name"] == label for label,_ in actual] for x in items]))):
        indices = linear_sum_assignment(-matrix)
        out[key] = float(matrix[indices].sum())
        hits = matrix >= .50
        out[key+"_hits"] = int(hits[linear_sum_assignment(-hits.astype(float))].sum())
    return out


def metrics(counts):
    n = counts["annotated"] + counts["predicted"]
    return dict(counts, **{k:round(2*counts[k]/n, 5) for k in
                           ("typed", "any", "typed_hits", "any_hits")})


def sweep(pool):
    totals = defaultdict(Counter)
    groups = annotations()
    for name, _ in pool:
        actual = truth(groups[name])
        for size in [640, 800, -640, 960]:
            source = cached(name, size)
            prev = None
            for limit in [.15,.20,.25,.30,.35,.40,.45,.50]:
                keep = [x for x in source if x[1] >= limit]
                if len(keep) != prev:
                    row = measure(actual, scan.select_masks(scan.combine(keep)))
                    prev = len(keep)
                totals[f"{size}/{limit}"].update(row)
    report = {k:metrics(v) for k,v in totals.items()}
    (CACHE / "development.json").write_text(json.dumps(report, indent=2))
    for key in sorted(report, key=lambda k:-report[k]["typed"]):
        print(key, *[report[key][k] for k in ("typed","any","typed_hits","exact","count","predicted")])


def semantic(actual, items, counters):
    """Accumulate foreground intersections and unions per detector class."""
    for key in scan.PARTS:
        labels = [r for name,r in actual if name == key]
        preds = [coco.encode(np.asfortranarray(x["mask"],dtype=np.uint8))
                 for x in items if x["name"] == key]
        if not labels and not preds:
            continue
        counters[key]["union"] += int(coco.area(coco.merge(labels+preds)))
        if labels and preds:
            common = coco.merge([coco.merge(labels), coco.merge(preds)], intersect=True)
            counters[key]["intersection"] += int(coco.area(common))


if __name__ == "__main__":
    from ml.evaluate_outfits import samples
    torch.set_num_threads(4)
    dev, _ = samples()
    collect(dev, [640, 800, -640, 960])
    sweep(dev)
