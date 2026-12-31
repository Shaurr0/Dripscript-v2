"""Optional catalog classifier. Only product-like backgrounds qualify."""
from functools import lru_cache
import logging
import os
from pathlib import Path

import numpy as np
from PIL import ImageOps

WEIGHTS = Path(__file__).resolve().parent.parent / "runs/product-family.pt"
LABELS = ["Top", "Bottom", "Outerwear", "One piece", "Footwear", "Bag", "Other"]


SHOE_WEIGHTS = WEIGHTS.with_name("shoe-type.pt")
SHOE_TYPES = ["Sneakers","Boots","Sandals","Loafers","Dress shoes","Heels","Flats","Slippers"]


@lru_cache(1)
def garment_head():
    from backend.garment_types import LABELS as types
    return _load(WEIGHTS.with_name("garment-type.pt"), types)


@lru_cache(2)
def load_head(shoes=False):
    path, labels = (SHOE_WEIGHTS, SHOE_TYPES) if shoes else (WEIGHTS, LABELS)
    return _load(path, labels)


def _load(path, labels):
    if os.getenv('DS_PRODUCT_SCAN') == '0' or os.getenv('DS_INSTANCE_SCAN') == '0' or not path.is_file():
        return None
    import torch
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["labels"] != labels or state["head"].shape != (512,len(labels))
                or state["center"].shape != (512,) or not 0 <= state["threshold"] < 10):
            raise ValueError("Incompatible product classifier")
        for field in ("head", "center"):
            if state[field].dtype != torch.float32 or not torch.isfinite(state[field]).all():
                raise ValueError("Invalid product parameters")
        return state
    except Exception as exc:
        logging.getLogger(__name__).warning("Product classifier unavailable (%s)",type(exc).__name__)
        return None


def studio(image, *, allow_clipped=False):
    # A tiny crop does not provide enough context for whole-product routing.
    if min(image.size) < 160:
        return False
    pixels = np.asarray(image.convert("RGB").resize((48,48)))
    border = np.concatenate([pixels[0], pixels[-1], pixels[1:-1,0], pixels[1:-1,-1]])
    white = float((border.min(axis=1) >= 225).mean())
    if white >= .75:
        return True
    # A tightly framed product can touch an edge while leaving white corners.
    corners = pixels[np.ix_([0, 1, 46, 47], [0, 1, 46, 47])]
    return allow_clipped and white >= .60 and int(corners.min()) >= 245


def predict(features, state):
    logits = (features.float().cpu() - state["center"]) @ state["head"]
    best = logits.topk(2)
    label = state["labels"][int(best.indices[0])]
    gap = float(best.values[0] - best.values[1])
    if label == "Other" or gap < state["threshold"]:
        return None
    return dict(label=label, accepted=True, margin=round(gap,4))


def consensus(answers):
    """One product, or a full image and two proposed pieces of a shoe pair."""
    if len(answers) == 1:
        return answers[0]
    if len(answers) == 3 and all(row and row["label"] == "Footwear" for row in answers):
        return answers[0]
    return None


def resolve(vector, state, crops, standard_background):
    """Use a smaller margin only against weak, isolated detector predictions."""
    result = predict(vector, state)
    if result or not standard_background or len(crops) != 1:
        return result
    part, confidence, _ = crops[0]
    if confidence >= .80:
        return None
    candidate = predict(vector, dict(state, threshold=.20))
    if candidate and candidate["label"] != part:
        return dict(candidate, weak_mask=True)
    return None


def verify(image, crops, state):
    """Use whole-product evidence. Only join two regions when both look like shoes."""
    if state is None or len(crops)>2:
        return None
    standard = studio(image)
    if not standard and (len(crops) != 1 or not studio(image, allow_clipped=True)):
        return None
    from backend.phone import scan_model, torch
    model, prep, bank = scan_model()
    candidates = [image]
    if len(crops)==2:
        candidates.extend(region.convert("RGB") for _,_,region in crops)
    views = []
    for candidate in candidates:
        views.extend([prep(candidate),prep(ImageOps.pad(candidate,(384,384),color=(128,128,128)))])
    with torch.inference_mode():
        features = model.encode_image(torch.stack(views).to(bank.device),normalize=True)
        vectors = features.view(-1,2,512).mean(1)
        if len(vectors) == 1:
            result = resolve(vectors[0], state, crops, standard)
        else:
            result = consensus([predict(v, state) for v in vectors])
        if result and result["label"] == "Footwear":
            head = load_head(shoes=True)
            if head is not None:
                result["shoe"] = predict(vectors[0], head)
        if result and os.getenv("DS_GARMENT_TYPES") != "0":
            from backend.garment_types import GROUPS
            allowed = GROUPS.get(result["label"])
            head = garment_head() if allowed else None
            if head is not None:
                vote = predict(vectors[0], head)
                if vote and vote["label"] in allowed:
                    result["subtype"] = vote
    return result
