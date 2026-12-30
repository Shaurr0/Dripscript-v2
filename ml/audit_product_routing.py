"""Run desktop Auto through category selection. No accounts or network involved."""
import io
import json
import random
import sys
from collections import Counter
from unittest.mock import patch
from zipfile import ZipFile

from backend import wardrobe  # desktop CPU packages
import torch
from PIL import Image
from backend import auto_scan
from backend import instance_scan
from backend import product_scan
from ml.evaluate_product_scan import DATA, ROOT, family
from backend.palette import remove


def samples(split):
    cache, _ = torch.load(DATA / "product-features-v1.pt", map_location="cpu", weights_only=True)
    _, labels, keys = cache[split]
    prior = random.Random(418)
    excluded = {k["item_id"] for look in json.loads((DATA / "valid.json").read_text("utf8"))
                for k in look["items"]}
    pools = []
    for i, group in enumerate(product_scan.LABELS[:-1]):
        pool = [key for key, y in zip(keys, labels.tolist()) if y == i]
        if split == "test":
            pool = [key for key in pool if key not in excluded]
            pool = sorted(set(pool) - set(prior.sample(pool, 20)))
            pool = sorted(set(pool) - set(random.Random(1728).sample(pool, 20)))
        chosen = random.Random(1301+i).sample(pool, 30 if split=="valid" else 60)
        pools.append([(key, group) for key in chosen])
    for batch in zip(*pools):
        yield from batch


def inspect(image, state):
    crops = instance_scan.propose(image)
    standard = product_scan.studio(image)

    # Before the change only the original white-border rule and margin applied.
    def original(vector, head, masks, background):
        return product_scan.predict(vector, head)

    with patch.object(product_scan, "resolve", original):
        answer = product_scan.verify(image, crops, state) if standard else None
    if answer:
        result = answer["label"]
    elif len(crops)>1:
        result = "Multiple"
    else:
        rows = (auto_scan.describe(crops, False) if crops else
                auto_scan.legacy(image, remove(image), False)[1])
        result = family(rows[0]) if len(rows)==1 else "Multiple"
    return dict(result=result, accepted=bool(answer), standard=standard,
                masks=[[part, conf] for part, conf, _ in crops])


def compare(split):
    """Replay only photos that can reach either new branch, with the same CPU models."""
    path = ROOT / "runs" / f"routing-{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["key"],r["group"]) for r in rows] == list(samples(split))
    state = product_scan.load_head()
    counts = Counter()
    errors = Counter()
    by_group = {k:Counter() for k in product_scan.LABELS[:-1]}
    with ZipFile(DATA / "images.zip") as archive:
        for row in rows:
            group, before = row["group"], row["result"]
            after = before
            masks = row["masks"]
            if len(masks)==1 and not row["accepted"] and (not row["standard"] or masks[0][1]<.80):
                with Image.open(io.BytesIO(archive.read("images/"+row["key"]+".jpg"))) as src:
                    image = src.convert("RGB")
                crops = instance_scan.propose(image)
                assert [[part, score] for part, score, _ in crops] == masks
                answer = product_scan.verify(image, crops, state)
                if answer:
                    record, = auto_scan.describe_product(image, crops, answer, False)
                    after = family(record)
                    if before != after:
                        print(group,before,"->",after,record["predicted"]["Type"],flush=True)
            includes = before=="Multiple" and any(part==group for part, _ in masks)
            counts["multiple_includes_target"] += includes
            counts["before"] += group == before
            counts["after"] += group == after
            counts["lost"] += group == before and group != after
            counts["gained"] += group != before and group == after
            by_group[group]["before"] += group == before
            by_group[group]["after"] += group == after
            if group != after:
                errors[group,after]+=1
    print(split,len(rows),dict(counts),errors,flush=True)
    print(json.dumps(by_group),flush=True)


def main(split):
    torch.set_num_threads(4)
    instance_scan.load_detector()
    state = product_scan.load_head()
    assert state is not None
    path = ROOT / "runs" / f"routing-{split}.jsonl"
    counts = Counter()
    with ZipFile(DATA / "images.zip") as archive, path.open("w") as out:
        for n, (key, group) in enumerate(samples(split), 1):
            with Image.open(io.BytesIO(archive.read(f"images/{key}.jpg"))) as src:
                image = src.convert("RGB")
            row = inspect(image, state)
            print(json.dumps(dict(key=key, group=group, **row)), file=out, flush=True)
            counts["correct"] += group == row["result"]
            counts["accepted"] += row["accepted"]
            if n%30==0:
                print(split,n,dict(counts),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    for split in sys.argv[1:] or ["valid", "test"]:
        if split not in ("valid","test"):
            raise SystemExit("Use valid or test")
        main(split)
        compare(split)
