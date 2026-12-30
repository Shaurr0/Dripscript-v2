"""Convert Fashionpedia objects to YOLO polygons, preserving official splits."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import zipfile

import cv2
import ijson
import numpy as np
from pycocotools import mask
import yaml

ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT/"data/fashionpedia"
GROUPS={"top":(0,1,2,3,5),"outerwear":(4,9,12),"bottom":(6,7,8,21),
        "onepiece":(10,11),"shoe":(23,),"bag":(24,)}
IDS={code:i for i,codes in enumerate(GROUPS.values()) for code in codes}


def points(seg,w,h):
    if isinstance(seg,dict):
        if seg["size"]!=[h,w]:
            raise ValueError("Mask/image shape mismatch")
        if isinstance(seg["counts"],list):
            seg=mask.frPyObjects(seg,h,w)
        contours,_=cv2.findContours(mask.decode(seg),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        parts=[a.reshape(-1,2) for a in contours if len(a)>=3]
    else:
        parts=[np.asarray(a).reshape(-1,2) for a in seg if len(a)>=6]
    if not parts:
        return None
    # Connect disjoint contours by retracing each bridge. Keep one object per row.
    poly=max(parts,key=lambda p:cv2.contourArea(p.astype(np.float32)))
    others=[p for p in parts if p is not poly]
    for p in others:
        d=((poly[:,None,:]-p[None,:,:])**2).sum(2)
        a,b=np.unravel_index(d.argmin(),d.shape)
        poly=np.concatenate((poly[:a+1],p[b:],p[:b+1],poly[a:]))
    xy=(poly/[w,h]).clip(0,1)
    if not np.isfinite(xy).all() or (np.ptp(xy,axis=0)<=0).any():
        return None
    return " ".join(f"{v:.6f}" for v in xy.ravel())


def records(path,key):
    with path.open("rb") as f:
        yield from ijson.items(f,key+".item",use_float=True)


def prepare(split,limit,out):
    meta=SOURCE/f"instances_attributes_{split}2020.json"
    images=list(records(meta,"images"))
    archive=SOURCE/("train2020.zip" if split=="train" else "val_test2020.zip")
    if split=="train" and limit:
        with zipfile.ZipFile(archive) as z:
            order={Path(n).name:i for i,n in enumerate(z.namelist())}
        images.sort(key=lambda r:order[r["file_name"]])
    else:
        random.Random(195).shuffle(images)
        if split=="val":
            images=images[:256]+images[512:]  # preserve the audit holdout
    chosen={r["id"]:r for r in images[:limit or None]}
    labels=defaultdict(list)
    counts=Counter()
    for a in records(meta,"annotations"):
        i=a["image_id"]
        c=IDS.get(a["category_id"])
        if c is None or i not in chosen or a.get("iscrowd"):
            continue
        row=chosen[i]
        poly=points(a["segmentation"],row["width"],row["height"])
        if poly:
            labels[i].append(f"{c} {poly}")
            counts[c]+=1
    photos=out/"images"/split
    targets=out/"labels"/split
    for folder in (photos,targets):
        folder.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(archive) as z:
        names={Path(n).name:n for n in z.namelist() if n.endswith(".jpg")}
        for i,row in chosen.items():
            name=row["file_name"]
            raw=z.read(names[name])
            if not raw.startswith(b"\xff\xd8"):
                raise ValueError(name)
            (photos/f"{i}.jpg").write_bytes(raw)
            (targets/f"{i}.txt").write_text("\n".join(labels[i]))
    print(split,len(chosen),counts,flush=True)
    return {row["file_name"] for row in chosen.values()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train",type=int,default=2048,help="0 for all")
    ap.add_argument("--val",type=int,default=256,help="0 for all except the reserved 256")
    args=ap.parse_args()
    out=SOURCE/f"yolo-{args.train}-{args.val}"
    val=prepare("val",args.val,out)
    train=prepare("train",args.train,out)
    if val & train:
        raise ValueError("Train/validation overlap")
    config=dict(path=out.as_posix(),train="images/train",val="images/val",names=list(GROUPS))
    (out/"dataset.yaml").write_text(yaml.safe_dump(config))


if __name__=="__main__":
    main()

