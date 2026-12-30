"""Stress test the production scanner on annotated bottom and shoe close-ups."""
from collections import Counter, defaultdict
import io
import json
import random
from zipfile import ZipFile

from PIL import Image

from ml.prepare_instances import IDS, SOURCE


def closeups():
    meta = json.loads((SOURCE/"instances_attributes_val2020.json").read_bytes())
    groups = defaultdict(lambda: defaultdict(list))
    for a in meta["annotations"]:
        if a["category_id"] in IDS and not a.get("iscrowd"):
            groups[a["image_id"]][IDS[a["category_id"]]].append(a["bbox"])
    random.Random(195).shuffle(meta["images"])
    # Same reserved image IDs as the full-body guard, using annotations
    # only to select the test frame, never as input to prediction.
    for r in meta["images"][256:512]:
        objects = groups[r["id"]]
        if len(objects[2]) != 1 or len(objects[4]) not in (1,2):
            continue
        x, y, w, h = objects[2][0]
        if h < .18*r["height"]:
            continue
        above = max([b+d for k in (0,1,3,5) for _,b,_,d in objects[k]] or [0])
        top = round(max(y+.15*h, above+1))
        if y+h-top < .6*h or min(b for _,b,_,_ in objects[4]) <= top:
            continue
        yield r, top


def main():
    import torch
    from backend import auto_scan
    from backend import instance_scan
    from ml.evaluate_product_scan import family
    torch.set_num_threads(4)
    instance_scan.load_detector()
    outcomes = Counter()
    exact = warned = 0
    with ZipFile(SOURCE/"val_test2020.zip") as archive:
        files = {n.split("/")[-1]:n for n in archive.namelist()}
        for i,(r,top) in enumerate(closeups(),1):
            with Image.open(io.BytesIO(archive.read(files[r["file_name"]]))) as src:
                im = src.convert("RGB").crop((0,top,src.width,src.height))
                im.thumbnail((1600,1600))
            _, rows = auto_scan.detect(im, None, False)
            parts = tuple(sorted(family(row) for row in rows))
            outcomes[parts] += 1
            if any(row["evidence"].get("Partial") for row in rows):
                warned += 1
            exact += int(parts == ("Bottom","Footwear"))
            if i % 10 == 0:
                print("Scanned",i,flush=True)
    print(exact, "of",sum(outcomes.values()),"had one bottom and one footwear card")
    print(outcomes)
    print(warned, "upper-edge warnings")


if __name__ == "__main__":
    main()
