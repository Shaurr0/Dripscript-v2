"""Visual top-bottom scoring shared by evaluation, recommendations and planning."""
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parent.parent
VERSION="conditional-pair-v1"


def load():
    candidate=ROOT/"runs/pair-conditional.pt"
    if candidate.is_file():
        model=torch.load(candidate,map_location="cpu",weights_only=True)
        if model["version"]!=VERSION:
            raise ValueError("Unknown compatibility model")
        return model
    return {"weight":torch.load(ROOT/"runs/pair.pt",map_location="cpu",weights_only=True)}


def aligned(x,y,model):
    """Score rows of x against corresponding rows of y."""
    weight=model["weight"]
    result=(x*weight[:512]*y).sum(-1)+((x-y).abs()*weight[512:]).sum(-1)
    if "cross" in model:
        result+=(((x-model["top"])@model["cross"])*(y-model["bottom"])).sum(-1)
    return result


def matrix(x,y,model):
    """Bound the absolute-difference temporary even for long planner inventories."""
    weight=model["weight"]
    scores=(x*weight[:512])@y.T
    for start in range(0,len(y),128):
        block=y[start:start+128]
        scores[:,start:start+len(block)]+=((x[:,None]-block[None]).abs()*weight[512:]).sum(-1)
    if "cross" in model:
        scores+=((x-model["top"])@model["cross"])@(y-model["bottom"]).T
    return scores
