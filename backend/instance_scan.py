"""Offline Fashionpedia routing for one outfit, before CLIP attribute inference."""
import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "runs/kaggle-02/best.pt"
SHA256 = "975f82411ac7fae1c86dd4a3ff62ca3469d7c72d352ee66ff6d38b27b2de0bcd"
PARTS = {"top":"Top", "outerwear":"Outerwear", "bottom":"Bottom",
         "onepiece":"One piece", "shoe":"Footwear", "bag":"Bag"}
LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_detector():
    # Only load the reviewed local checkpoint. Never download missing weights.
    with WEIGHTS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected DripScript checkpoint")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT/"data/yolo-config"))
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    if model.task != "segment" or model.names != dict(enumerate(PARTS)):
        raise ValueError("Unexpected segmentation labels")
    return model


def pieces(result):
    """One wearer per image. Combine shoe masks, keeping layers separate."""
    if result.masks is None:
        return []
    items=[]
    shoe=None
    for k,score,mask in zip(result.boxes.cls.tolist(),result.boxes.conf.tolist(),result.masks.data.cpu().numpy()):
        name=result.names[int(k)]
        if name=="shoe" and shoe is not None:
            shoe["mask"] |= mask.astype(bool)
            shoe["detections"]+=1
            continue
        item=dict(name=name,mask=mask.astype(bool),score=round(score,4),detections=1)
        if name=="shoe":
            shoe=item
        items.append(item)
    return items


def crops(image, result):
    """Drop duplicate masks, retaining distinct garments of the same type."""
    kept = []
    for item in sorted(pieces(result), key=lambda x: -x["score"]):
        mask = item["mask"]
        area = int(mask.sum())
        if area < 16:
            continue
        if any(np.count_nonzero(mask & old["mask"]) > .75 * min(area, old["area"])
               for old in kept):
            continue
        item["area"] = area
        kept.append(item)
        if len(kept) == 10:  # draft limit per user
            break
    for item in sorted(kept, key=lambda x: list(PARTS).index(x["name"])):
        alpha = Image.fromarray(item["mask"].astype(np.uint8)*255)
        box = alpha.getbbox()
        region = image.crop(box).convert("RGBA")
        region.putalpha(alpha.crop(box))
        # A wide mask meeting the upper image boundary may hide the waist.
        # Derive this from the full mask before discarding its coordinates.
        if item["name"] == "onepiece":
            edge = max(2, round(image.height * .01))
            region.info["upper_edge"] = bool(
                item["mask"][:edge].any(axis=0).sum() > .25 * region.width)
        yield PARTS[item["name"]], item["score"], region


def usable_layers(crops):
    """Ignore sparse low-score fragments beside a much larger matching layer."""
    if len(crops) < 2:
        return crops
    areas = [region.getchannel("A").histogram()[255] for _,_,region in crops]
    keep = []
    for (part, score, region), area in zip(crops, areas):
        if (part in ("Top", "Bottom", "Outerwear") and score < .5
                and area < .10 * region.width * region.height
                and any(group == part and other > 12 * area and certainty >= .7
                        for (group, certainty, _),other in zip(crops,areas))):
            continue
        keep.append((part, score, region))
    return keep


def propose(image, *, filter_layers=True):
    # Tiny catalogue thumbnails lack enough detail for reliable instance masks.
    if max(image.size) < 100:
        return []
    if os.getenv("DS_INSTANCE_SCAN") == "0" or not WEIGHTS.is_file():
        return []
    try:
        net = load_detector()
        try:
            # Match the Kaggle resolution and validation-selected confidence.
            result = net.predict(image, device="cpu", imgsz=640, conf=.30, max_det=20,
                                 retina_masks=True, rect=False, verbose=False)[0]
            regions = list(crops(image, result))
            return usable_layers(regions) if filter_layers else regions
        finally:
            # Ultralytics keeps its last source and results on the predictor.
            net.predictor = None
    except Exception as exc:
        LOG.warning("Instance detector unavailable (%s), using legacy scanner", type(exc).__name__)
        return []
