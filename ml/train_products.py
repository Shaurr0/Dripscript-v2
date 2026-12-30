"""Fit a small product-family classifier on the local Polyvore archive."""
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

import ijson
from PIL import Image, ImageOps
import torch

from backend import phone
from ml.evaluate_scan_routing import GROUPS
from ml.train_probes import metrics

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/polyvore"
LABELS = list(GROUPS.values()) + ["Other"]
PROMPTS = ("a shirt or sweater", "pants, shorts or a skirt", "a coat or jacket",
           "a dress or jumpsuit", "a pair of shoes", "a handbag or backpack",
           "jewelry, sunglasses or a fashion accessory")
SPLITS = {"train": 700, "valid": 150, "test": 150}


def product_label(item):
    return GROUPS.get(item["semantic_category"], "Other")


def samples(labels, sizes, get_label):
    with (DATA / "polyvore_item_metadata.json").open("rb") as stream:
        families = {key: get_label(row)
                    for key, row in ijson.kvitems(stream, "")}
    pools = {}
    reserved = set()
    for split in ("test", "valid", "train"):
        looks = json.loads((DATA / (split + ".json")).read_text("utf8"))
        keys = {item["item_id"] for look in looks for item in look["items"]}
        pools[split] = defaultdict(list)
        for key in sorted(keys - reserved):
            pools[split][families[key]].append(key)
        reserved.update(keys)
    rng = random.Random(1127)
    seen = set()
    with ZipFile(DATA / "images.zip") as archive:
        for split, count in sizes.items():
            for index, family in enumerate(labels):
                keys = pools[split][family]
                rng.shuffle(keys)
                taken = 0
                for key in keys:
                    path = f"images/{key}.jpg"
                    if path not in archive.NameToInfo:
                        continue
                    with Image.open(io.BytesIO(archive.read(path))) as src:
                        image = src.convert("RGB")
                    fingerprint = sha256(image.resize((32, 32)).tobytes()).digest()
                    if fingerprint in seen:
                        continue
                    seen.add(fingerprint)
                    yield split, index, key, image
                    taken += 1
                    if taken == count:
                        break
                if taken < count:
                    raise ValueError(f"Too few images for {family} in {split}")


@torch.inference_mode()
def features(dataset, prompts):
    model, prep, bank = phone.load_model()
    result = defaultdict(list)
    views, labels = [], []
    def flush():
        with torch.autocast("cuda", enabled=bank.is_cuda):
            vectors = model.encode_image(torch.stack(views).to(bank.device), normalize=True)
        for row, (split, index, key) in zip(vectors.float().cpu().view(-1, 2, 512).mean(1), labels):
            result[split].append((index, key, row))
        views.clear()
        labels.clear()
    for n, (split, index, key, image) in enumerate(dataset, 1):
        views.extend([prep(image), prep(ImageOps.pad(image, (384,384), color=(128,128,128)))])
        labels.append((split, index, key))
        if len(labels) == 16:
            flush()
        if n % 500 == 0:
            print("Encoded", n, flush=True)
    if views:
        flush()
    return {split: (torch.stack([r[2] for r in rows]), torch.tensor([r[0] for r in rows]),
                    [r[1] for r in rows]) for split, rows in result.items()}, phone.prompts(prompts).cpu()


def accepted(scores, truth, threshold):
    best = scores.topk(2)
    keep = best.values[:,0] - best.values[:,1] >= threshold
    correct = best.indices[:,0] == truth
    return dict(count=int(keep.sum()), correct=int(correct[keep].sum()),
                accuracy=float(correct[keep].float().mean()) if keep.any() else 0.0)


def fit(data, prompts, labels, sizes, precision_target):
    (x, y, _), (val, t, _), (test, u, _) = [data[k] for k in sizes]
    center = x.mean(0)
    x = x - center
    target = torch.nn.functional.one_hot(y, len(labels)).float()
    trials = []
    for penalty in (.01, .1, .5, 1., 5., 20.):
        weights = torch.linalg.solve(x.T @ x + penalty * torch.eye(512), x.T @ target)
        scores = (val-center) @ weights
        f1 = metrics(t, scores.argmax(1), labels)["macro_f1"]
        trials.append((f1, penalty, weights, scores))
    f1, penalty, weights, scores = max(trials, key=lambda row: row[0])
    top = scores.topk(2).values
    margin = top[:,0] - top[:,1]
    # Select using validation alone. Require useful coverage as well as precision.
    threshold = None
    for q in range(61):
        limit = float(margin.quantile(q / 100))
        if accepted(scores, t, limit)["accuracy"] >= precision_target:
            threshold = limit
            break
    if threshold is None:
        raise RuntimeError("No operating point met the validation criteria")
    state = dict(labels=labels, center=center, head=weights, threshold=threshold)
    pred = (test-center) @ weights
    report = dict(per_group=sizes, labels=labels, penalty=penalty, threshold=threshold,
                  validation_macro_f1=f1, validation_accepted=accepted(scores,t,threshold),
                  test_accepted=accepted(pred,u,threshold),
                  baseline=metrics(u,(test @ prompts.T).argmax(1),labels),
                  classifier=metrics(u,pred.argmax(1),labels))
    keep = pred.topk(2).values
    override = keep[:,0] - keep[:,1] >= threshold
    baseline = (test @ prompts.T).argmax(1)
    report["combined"] = metrics(u, torch.where(override, pred.argmax(1), baseline), labels)
    return state, report


def train(name, labels, sizes, get_label, prompts, precision_target):
    torch.set_num_threads(4)
    cache = DATA / f"{name}-features-v1.pt"
    if not cache.exists():
        data, prompts = features(samples(labels, sizes, get_label), prompts)
        torch.save((data,prompts),cache)
    data, prompts = torch.load(cache, map_location="cpu", weights_only=True)
    keys = [key for split in sizes for key in data[split][2]]
    if len(set(keys)) != len(keys) or len(keys) != sum(sizes.values()) * len(labels):
        raise ValueError("Unexpected cached split, check the feature cache")
    state, report = fit(data, prompts, labels, sizes, precision_target)
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    torch.save(state,out / f"{name}-candidate.pt")
    (out / f"{name}-candidate.json").write_text(json.dumps(report,indent=2))
    print("Accepted",report["test_accepted"])
    for key in ("baseline", "classifier", "combined"):
        print(key, report[key]["macro_f1"])


if __name__ == "__main__":
    train("product", LABELS, SPLITS, product_label, PROMPTS, .99)
