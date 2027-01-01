"""Mine difficult training examples and fine-tune a separate YOLO candidate."""
import argparse
from collections import Counter
from functools import partial
import json
import os
import random
import shutil

from backend import host_memory, instance_scan

ROOT = instance_scan.ROOT
SOURCE = ROOT / "data/fashionpedia/yolo-0-0"
DATA = SOURCE.parent / "targeted-v1"
RUN = ROOT / "runs/targeted-v1"
SEED = 317
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/"data/yolo-config"), YOLO_OFFLINE="true",
                  YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3")


def cards(ids):
    counts = Counter(ids)
    if counts[4]:
        counts[4] = 1
    return counts


def error_group(expected, predicted):
    if expected == predicted:
        return "ordinary"
    if expected[3] != predicted[3]:
        return "onepiece"
    if expected[0] and expected[1] and (expected[0] != predicted[0] or expected[1] != predicted[1]):
        return "layer"
    if expected[5] != predicted[5]:
        return "bag"
    return "other"


def source_labels(path):
    return cards(int(line.split()[0]) for line in
                 (SOURCE/"labels"/path.parent.name/path.with_suffix(".txt").name).read_text().splitlines() if line)


def guard():
    if os.name == "nt" and host_memory.headroom() < 1300:
        host_memory.wait_for_capacity(1800, 90)


def prepare():
    import torch
    import yaml
    from PIL import Image
    if not torch.cuda.is_available():
        raise RuntimeError("Expected local CUDA")
    rng = random.Random(SEED)
    train = sorted((SOURCE/"images/train").glob("*.jpg"))
    val = sorted((SOURCE/"images/val").glob("*.jpg"))
    if len(train) != 45623 or len(val) != 902:
        raise ValueError("Prepare the full Fashionpedia dataset first")
    meta = json.loads((SOURCE.parent/"instances_attributes_val2020.json").read_bytes())["images"]
    random.Random(195).shuffle(meta)
    expected = {str(x["id"]) for x in meta[:256]+meta[512:]}
    if {p.stem for p in val} != expected or {p.stem for p in train} & {str(x["id"]) for x in meta}:
        raise ValueError("Split mismatch")
    rng.shuffle(train)
    rng.shuffle(val)
    net = instance_scan.load_detector()
    buckets = {k:[] for k in ("layer","onepiece","bag","other","ordinary")}
    for i in range(0, 1280, 4):
        guard()
        paths = train[i:i+4]
        images = []
        for path in paths:
            with Image.open(path) as src:
                images.append(src.convert("RGB"))
        results = net.predict(images, device=0, imgsz=640, conf=.30, max_det=20,
                              retina_masks=True, rect=False, verbose=False)
        for path,image,result in zip(paths,images,results):
            crops = instance_scan.usable_layers(list(instance_scan.crops(image,result)))
            predicted = cards(list(instance_scan.PARTS.values()).index(part) for part,_,_ in crops)
            buckets[error_group(source_labels(path),predicted)].append(path)
        if (i+4)%128 == 0:
            print("Mined", i+4, {k:len(v) for k,v in buckets.items()}, flush=True)
    difficult = sum((v for k,v in buckets.items() if k != "ordinary"), [])
    if len(difficult) > 512:
        # Reserve capacity for layers, bags and one-piece errors.
        priority = buckets["layer"] + buckets["bag"] + buckets["onepiece"]
        difficult = (rng.sample(priority, 512) if len(priority)>512 else
                     priority + rng.sample(buckets["other"], 512-len(priority)))
    chosen = difficult + rng.sample(buckets["ordinary"], 768-len(difficult))
    rng.shuffle(chosen)
    print("Selected",len(difficult),"errors and",768-len(difficult),"controls",flush=True)
    for split, paths in (("train",chosen),("val",val[:128])):
        for kind, ext in (("images",".jpg"),("labels",".txt")):
            folder = DATA/kind/split
            folder.mkdir(parents=True,exist_ok=True)
            for path in paths:
                filename = path.stem+ext
                shutil.copyfile(SOURCE/kind/split/filename, folder/filename)
            if {p.stem for p in folder.glob("*"+ext)} != {p.stem for p in paths}:
                raise ValueError("Unexpected files in target directory")
    manifest = dict(mined={k:len(v) for k,v in buckets.items()}, hard=len(difficult),
                    source=instance_scan.SHA256, train=[p.stem for p in chosen], val=[p.stem for p in val[:128]])
    (DATA/"selection.json").write_text(json.dumps(manifest))
    (DATA/"dataset.yaml").write_text(yaml.safe_dump(dict(
        path=DATA.as_posix(), names=list(instance_scan.PARTS), train="images/train", val="images/val")))


def train(resume):
    import torch
    from ultralytics.models.yolo.detect import train as detection
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    last = RUN/"weights/last.pt"
    if last.exists() and not resume:
        raise RuntimeError("Existing candidate. Use --resume to continue an interrupted run.")
    if not (DATA/"dataset.yaml").exists():
        raise RuntimeError("Run --prepare first")
    detection.build_dataloader = partial(detection.build_dataloader, pin_memory=False)
    model = YOLO(last) if resume else instance_scan.load_detector()
    def progress(trainer):
        guard()
        if trainer.batch_count % 64 == 0:
            print("Progress", trainer.epoch+1, trainer.batch_count, "VRAM MiB",
                  torch.cuda.max_memory_reserved()//1048576,flush=True)
        trainer.batch_count += 1
    def start(trainer):
        trainer.batch_count = 0
    model.add_callback("on_train_epoch_start",start)
    model.add_callback("on_train_batch_start",progress)
    if resume:
        model.train(resume=True, device=0, workers=0)
        return
    model.train(data=str(DATA/"dataset.yaml"), device=0, imgsz=640, batch=2, epochs=3,
                workers=0, cache=False, amp=True, freeze=10, mosaic=0., close_mosaic=0,
                scale=.15, translate=.05, optimizer="AdamW", lr0=.00008, lrf=.15,
                warmup_epochs=.25, warmup_bias_lr=0., nbs=16, seed=SEED,
                save=True, plots=False, verbose=False, project=str(RUN.parent), name=RUN.name,
                exist_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    options = ap.add_mutually_exclusive_group()
    options.add_argument("--prepare", action="store_true")
    options.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    host_memory.wait_for_capacity(5300,120)
    if args.prepare:
        prepare()
    else:
        train(args.resume)
