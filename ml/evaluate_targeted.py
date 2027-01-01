"""Paired Fashionpedia detector audit. Does not change scanner weights."""
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
import torch

from ml.train_targeted import DATA, RUN, ROOT, guard, instance_scan as scan
from ml.evaluate_masks import SOURCE, annotations, truth, measure, metrics, semantic
from ml.evaluate_outfits import samples


def compare(image, result, actual, pixels):
    items = scan.select_masks(scan.pieces(result))
    regions = list(scan.render(image, items))
    keep = {id(row[2]) for row in scan.usable_layers(regions)}
    final = []
    for item, (_, _, region) in zip(items, regions):
        if id(region) not in keep:
            continue
        clean = scan.clean_cutout(region, image.size)
        mask = item["mask"].copy()
        x, y, r, b = Image.fromarray(mask).getbbox()
        mask[y:b,x:r] = np.asarray(clean.getchannel("A")) > 0
        final.append(dict(item, mask=mask))
    semantic(actual, final, pixels)
    counts = measure(actual, final)
    expected = Counter(label for label, _ in actual)
    predicted = Counter(item["name"] for item in final)
    for name in scan.PARTS:
        counts["missed_"+name] = max(0, expected[name]-predicted[name])
        counts["extra_"+name] = max(0, predicted[name]-expected[name])
    return counts


def summary(totals, pixels):
    scores = {name:c["intersection"]/c["union"] for name,c in pixels.items()}
    if set(scores) != set(scan.PARTS):
        raise ValueError("Expected coverage of all six groups")
    return dict(metrics(totals), pixels=pixels, iou=scores, miou=sum(scores.values())/6)


def audit(models, groups, pool, device):
    totals = [Counter(),Counter()]
    pixels = [defaultdict(Counter),defaultdict(Counter)]
    paired = Counter()
    with zipfile.ZipFile(SOURCE/"val_test2020.zip") as archive:
        for i, (name,_) in enumerate(pool):
            guard()
            with Image.open(io.BytesIO(archive.read("test/"+name))) as src:
                image = src.convert("RGB")
            actual = truth(groups[name])
            rows = []
            for k,net in enumerate(models):
                result = net.predict(image, device=device, imgsz=640, conf=.30, max_det=20,
                                     retina_masks=True, rect=False, verbose=False)[0]
                row = compare(image, result, actual, pixels[k])
                totals[k].update(row)
                rows.append(row)
            for field in ("exact", "count", "typed_hits"):
                change = rows[1][field] - rows[0][field]
                paired[field+"_won"] += int(change > 0)
                paired[field+"_lost"] += int(change < 0)
            if (i+1)%40 == 0:
                print(i+1, [metrics(t)["typed_hits"] for t in totals], flush=True)
    return dict(before=summary(totals[0],pixels[0]), after=summary(totals[1],pixels[1]), paired=paired)


def qualifies(before, after):
    return (after["miou"] > before["miou"] and after["typed_hits"] >= before["typed_hits"]
            and after["exact"] >= before["exact"] and after["count"] >= before["count"])


def main():
    from ultralytics import YOLO
    torch.set_num_threads(4)
    device = 0 if torch.cuda.is_available() else "cpu"
    candidate = RUN/"weights/best.pt"
    selection = json.loads((DATA/"selection.json").read_text())
    models = [scan.load_detector(), YOLO(candidate)]
    if models[1].task != "segment" or models[1].names != models[0].names:
        raise ValueError("Incompatible detector")
    with candidate.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    groups = annotations()
    pool = samples()[1]+samples(remaining=True)
    selected = set(selection["train"] + selection["val"])
    if len(set(k for k,_ in pool)) != 240 or any(
            str(groups[k][0][0]["id"]) in selected for k,_ in pool):
        raise ValueError("Audit set must be separate from training and validation")
    report = audit(models, groups, pool, device)
    report.update(source=selection["source"], candidate=digest, device=str(device),
                  training=len(selection["train"]), validation=len(selection["val"]),
                  errors=selection["hard"], mined=selection["mined"],
                  qualified=qualifies(report["before"], report["after"]))
    for stage in ("before","after"):
        print(stage,{k:report[stage][k] for k in ("miou","typed_hits","count","exact")})
    print("Qualified", report["qualified"])
    (ROOT/"reports/targeted-segmentation.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
