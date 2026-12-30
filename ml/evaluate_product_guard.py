"""Audit the two category checks on the reserved Fashionpedia outfit photos."""
from collections import Counter, defaultdict
import io
import json
import random
from zipfile import ZipFile

from PIL import Image, ImageOps
import torch

from backend import auto_scan
from backend import instance_scan
from backend import product_scan
from ml.evaluate_instances import cards
from ml.evaluate_product_scan import family
from ml.prepare_instances import SOURCE, IDS, GROUPS


def main(changes_only=False):
    torch.set_num_threads(4)
    instance_scan.load_detector()
    state = product_scan.load_head()
    if state is None:
        raise RuntimeError("Install product-family.pt and enable both checks first.")
    assert list(GROUPS) == list(instance_scan.PARTS)
    parts = list(instance_scan.PARTS.values())
    meta = json.loads((SOURCE / "instances_attributes_val2020.json").read_bytes())
    images = meta["images"]
    random.Random(195).shuffle(images)
    labels = defaultdict(list)
    for annotation in meta["annotations"]:
        if annotation["category_id"] in IDS and not annotation.get("iscrowd"):
            labels[annotation["image_id"]].append(IDS[annotation["category_id"]])
    counts = Counter()
    with ZipFile(SOURCE / "val_test2020.zip") as archive:
        files = {n.split("/")[-1]: n for n in archive.namelist()}
        selection = images[256:] if changes_only else images[256:512]
        for r in selection:
            with Image.open(io.BytesIO(archive.read(files[r["file_name"]]))) as src:
                src.draft("RGB", (1600,1600))
                image = ImageOps.exif_transpose(src).convert("RGB")
                image.thumbnail((1600,1600))
            if changes_only:
                counts["checked"] += 1
                if not product_scan.studio(image, allow_clipped=True):
                    continue
                counts["eligible"] += 1
            truth = Counter({parts[k]: n for k,n in cards(labels[r["id"]]).items()})
            raw = instance_scan.propose(image, filter_layers=False)
            before = Counter(part for part,_,_ in raw)
            crops = instance_scan.usable_layers(raw)
            after = Counter(part for part,_,_ in crops)
            counts["layer_filter"] += int(len(raw) != len(crops))
            result = product_scan.verify(image, crops, state)
            if changes_only:
                if result and (result.get("weak_mask") or not product_scan.studio(image)):
                    counts["new_decisions"] += 1
                    print(r["id"], dict(truth), result["label"], flush=True)
                continue
            if result:
                after = Counter([result["label"]])
            elif len(crops) == 1:
                after = Counter([family(auto_scan.describe(crops, False)[0])])
            # No unmodified multi-mask or empty result needs re-encoding.
            # Empty proposals stay empty here, before the legacy fallback.
            counts["images"] += 1
            counts["empty"] += int(not crops)
            counts["single"] += int(len(crops) == 1)
            counts["studio"] += int(product_scan.studio(image))
            counts["product"] += int(bool(result))
            counts["changed"] += int(before != after)
            counts["before"] += int(before == truth)
            counts["after"] += int(after == truth)
            counts["regressions"] += int(before == truth and after != truth)
            if before != after:
                print(r["id"], dict(truth), dict(before), dict(after), flush=True)
            if counts["images"] % 32 == 0:
                print(dict(counts), flush=True)


    if changes_only:
        print(dict(counts), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--changes-only", action="store_true")
    main(parser.parse_args().changes_only)
