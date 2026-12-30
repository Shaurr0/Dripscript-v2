"""Inspect a single outfit locally without saving photos or modifying the wardrobe."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageOps
from ml.train_instances import ROOT
from backend.instance_scan import pieces


def detect(net,image,threshold):
    result=net.predict(image,device="cpu",imgsz=512,conf=threshold,retina_masks=True,
                       rect=False,verbose=False)[0]
    output=[]
    for item in pieces(result):
        alpha=Image.fromarray(item.pop("mask").astype(np.uint8)*255)
        box=alpha.getbbox()
        if not box:
            continue
        region=image.crop(box).convert("RGBA")
        region.putalpha(alpha.crop(box))
        output.append(dict(item,region=region,box=box))
    return output


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("photo",type=Path)
    args=ap.parse_args()
    from ultralytics import YOLO
    threshold=json.loads((ROOT/"reports/instance-results.json").read_text())["confidence"]
    net=YOLO(ROOT/"runs/instances-pilot/weights/best.pt")
    with Image.open(args.photo) as source:
        source.draft("RGB",(1600,1600))
        image=ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((1600,1600))
    results=detect(net,image,threshold)
    print(json.dumps([{k:v for k,v in r.items() if k!="region"} for r in results],indent=2))


if __name__=="__main__":
    main()

