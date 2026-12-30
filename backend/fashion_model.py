from pathlib import Path
import torch
from torch.nn import functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent


def load(device):
    from transformers import CLIPModel,CLIPProcessor
    path=ROOT/"data/fashionclip"
    return (CLIPModel.from_pretrained(path,local_files_only=True).eval().to(device),
            CLIPProcessor.from_pretrained(path,local_files_only=True,use_fast=False))


@torch.no_grad()
def vectors(model,processor,photos):
    px=processor(images=photos,return_tensors="pt").pixel_values.to(model.device)
    return F.normalize(model.get_image_features(pixel_values=px))


def predict(photo):
    net,proc=load("cpu")
    state=torch.load(ROOT/"runs/fashion.pt",map_location="cpu",weights_only=True)
    scores=F.linear(vectors(net,proc,[photo]),**state["head"])[0]
    return [state["labels"][i] for i in scores.topk(3).indices.tolist()]
