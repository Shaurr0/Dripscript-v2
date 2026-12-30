"""Count and category audit. Hold back 256 official validation images from training."""
from collections import Counter,defaultdict
import json
import random
import zipfile
import cv2
import numpy as np
from ml.train_instances import ROOT
from ml.prepare_instances import SOURCE, IDS, GROUPS

SHOE=list(GROUPS).index("shoe")


def cards(ids):
    # One look per photo. Both feet belong to the same wardrobe entry.
    items=Counter(ids)
    if items[SHOE]:
        items[SHOE]=1
    return items


def summary(rows,limit):
    correct=exact=actual=predicted=hits=0
    pairs=matched=0
    for target,boxes in rows:
        truth=cards(target)
        guess=cards(k for k,score in boxes if score>=limit)
        correct+=sum(truth.values())==sum(guess.values())
        exact+=truth==guess
        actual+=truth[SHOE]
        predicted+=guess[SHOE]
        hits+=truth[SHOE] and guess[SHOE]
        if target.count(SHOE)==2:
            pairs+=1
            matched+=guess[SHOE]
    return dict(images=len(rows),correct_count=correct,exact_categories=exact,
                actual_footwear=actual,predicted_footwear=predicted,correct_footwear=hits,
                annotated_pairs=pairs,pairs_with_one_shoe_card=matched)


def atr_check(net,limit,size=512):
    """Same 128-image slice and slot convention as evaluate_auto_scan."""
    path=ROOT/"data/atr"
    split=np.load(path/"split-v1.npy")
    data=np.load(path/"rgb-mask-shoes.npy",mmap_mode="r")
    indices=np.random.default_rng(195).permutation(np.flatnonzero(split==0))[128:256]
    # ATR merges upper layers and has no bag label in this reduced cache.
    mapping={0:0,1:0,2:2,3:3,4:4}
    rows=[]
    for start in range(0,len(indices),8):
        batch=data[indices[start:start+8]]
        images=[np.ascontiguousarray(im[:,:,2::-1]) for im in batch]
        results=net.predict(images,device=0,imgsz=size,conf=limit,quantize=16,rect=False,verbose=False)
        for row,res in zip(batch,results):
            truth=[k for c,k in enumerate((0,2,3,4),1)
                   if (row[:,:,3]==c).mean()>=(.003 if c==4 else .012)]
            if truth:
                pred={mapping[k] for k in res.boxes.cls.tolist() if k in mapping}
                rows.append((truth,[(k,1.) for k in pred]))
    return summary(rows,limit)


def main():
    from ultralytics import YOLO
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--full",action="store_true")
    full=ap.parse_args().full
    size=640 if full else 512
    path=ROOT/"runs"/("instances-full" if full else "instances-pilot")/"weights/best.pt"
    net=YOLO(path)
    if list(net.names.values())!=list(GROUPS):
        raise ValueError("Unexpected model labels")
    meta=json.loads((SOURCE/"instances_attributes_val2020.json").read_bytes())
    images=meta["images"]
    random.Random(195).shuffle(images)
    used={p.stem for p in (SOURCE/("yolo-0-0" if full else "yolo-2048-256")/"images/val").glob("*.jpg")}
    assert used=={str(i["id"]) for i in (images[:256]+images[512:] if full else images[:256])}
    assert used.isdisjoint(str(i["id"]) for i in images[256:512])
    labels=defaultdict(list)
    for a in meta["annotations"]:
        if a["category_id"] in IDS and not a.get("iscrowd"):
            labels[a["image_id"]].append(IDS[a["category_id"]])
    rows=[]
    with zipfile.ZipFile(SOURCE/"val_test2020.zip") as archive:
        files={n.split("/")[-1]:n for n in archive.namelist()}
        for start in range(0,512,8):
            group=images[start:start+8]
            batch=[cv2.imdecode(np.frombuffer(archive.read(files[r["file_name"]]),np.uint8),1) for r in group]
            results=net.predict(batch,device=0,imgsz=size,conf=.10,quantize=16,rect=False,verbose=False)
            for r,res in zip(group,results):
                detections=[(int(k),float(c)) for k,c in zip(res.boxes.cls.tolist(),res.boxes.conf.tolist())]
                rows.append((labels[r["id"]],detections))
    sweep={k:summary(rows[:256],k) for k in (.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60)}
    chosen=max(sweep,key=lambda k:(sweep[k]["exact_categories"],sweep[k]["correct_count"],k))
    report=dict(confidence=chosen,validation=sweep[chosen],holdout=summary(rows[256:],chosen),sweep=sweep)
    if (ROOT/"data/atr/rgb-mask-shoes.npy").is_file():
        report["atr"]=atr_check(net,chosen,size)
        print("ATR",report["atr"])
    print(chosen,report["holdout"])
    (ROOT/"reports"/("instance-full-results.json" if full else "instance-results.json")).write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()

