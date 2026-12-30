"""Interpret pixel predictions. Raw photos and masks never enter a global cache."""
from pathlib import Path
import logging
import pickle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT/"runs/garment-parser.pt"
MIN_AREA = .012
MIN_CONFIDENCE = .70


def boundary(top, bottom):
    """Balanced horizontal cut. Split any empty band between garments at its center."""
    above = top.sum(axis=1).cumsum()/top.sum()
    below = bottom.sum(axis=1).cumsum()/bottom.sum()
    cost = 1-above+below
    best = np.flatnonzero(cost <= cost.min()+1e-7)
    row = int(best[len(best)//2])+1
    return row/len(cost),float(cost[row-1]/2)


def interpret(labels, confidence):
    top, bottom = labels==1, labels==2
    if min(top.mean(),bottom.mean()) < MIN_AREA or (labels==3).mean()>.05:
        return None
    if np.where(top)[0].mean()>=np.where(bottom)[0].mean():
        return None
    split,error = boundary(top,bottom)
    if not .12<=split<=.88 or error>.15:
        return None
    certainty = min(float(confidence[mask].mean()) for mask in (top,bottom))
    if certainty < MIN_CONFIDENCE:
        return None
    return dict(split=split, confidence=certainty, masks=(top,bottom))


SHOE_WEIGHTS = ROOT/"runs/garment-shoes.pt"


def parse(image):
    result = predict_pixels(image, WEIGHTS, False)
    return interpret(*result) if result is not None else None


def load_parser(path,footwear):
    import torch
    from backend.garment_net import Parser, VERSION
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state["version"]!=VERSION+("-shoes" if footwear else ""):
        raise ValueError("Unsupported parser")
    net = Parser(classes=5 if footwear else 4)
    net.load_state_dict(state["weights"])
    net.minimum_area = float(state.get("minimum_area",.003))
    return net.eval()


def predict_pixels(image, path, footwear, minimum=None):
    if not path.is_file():
        return None
    import torch
    from backend.garment_net import SIZE
    try:
        with torch.inference_mode():
            net = load_parser(path,footwear)
            rgb = image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
            x = torch.from_numpy(np.array(rgb)).permute(2,0,1)[None].float()/255
            conf,labels = net.eval()(x).softmax(1)[0].max(0)
            if footwear and (labels.numpy()==4).mean()<(net.minimum_area if minimum is None else minimum):
                return None
            return labels.numpy(),conf.numpy()
    except (KeyError,ValueError,RuntimeError,OSError,EOFError,pickle.UnpicklingError):
        logging.warning("Garment parser unavailable, using foreground heuristic")
        return None


def masked(image, mask):
    alpha = Image.fromarray(mask.astype("uint8")*255).resize(image.size,Image.Resampling.NEAREST)
    out = image.convert("RGBA")
    out.putalpha(alpha)
    return out


def garment_colors(image, result):
    from backend.palette import dominant
    return [dominant(masked(image,m)) for m in result["masks"]]


def analyze(image, cutout, mode, waist=None):
    """An explicit waist always wins, including the user's choice of colour regions."""
    from backend.palette import estimate, colors
    parsed = parse(image) if mode=="Outfit" and waist is None else None
    if parsed:
        return parsed["split"],garment_colors(image,parsed),parsed
    split = waist if waist is not None else estimate(cutout)
    return split,colors(cutout or image,split if mode=="Outfit" else None),None
