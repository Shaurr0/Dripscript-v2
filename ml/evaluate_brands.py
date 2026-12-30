"""Evaluate single-brand decisions on disjoint LogoDet photos, excluding OCR."""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import os
import itertools
import pyarrow.parquet as pq
from PIL import Image
from ml import train_logos
from ml import train_extra
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/"data"
SOURCES=[("logos",train_logos),("logos_extra",train_extra)]


def records():
    used=set()
    for _,module in SOURCES:
        used.update(p.stem for p in (module.out/"images").glob("*/*.jpg"))
    mapping={k:m.names[v] for _,m in SOURCES for k,v in m.mapping.items()}
    counts=Counter()
    for name in ("logos.parquet","logos2.parquet"):
        for batch in pq.ParquetFile(DATA/name).iter_batches(128,columns=["image","objects"]):
            for row in batch.to_pylist():
                raw=row["image"]["bytes"]
                key=hashlib.sha256(raw).hexdigest()
                if key in used:continue
                used.add(key)
                labels={mapping[k] for k in row["objects"]["category"] if k in mapping}
                if len(labels)>1:continue
                label=next(iter(labels),None)
                if counts[label]>=(100 if label is None else 36):continue
                counts[label]+=1
                yield key,label,raw


def collect():
    rows=sorted(records())
    print("Unseen",len(rows),Counter(r[1] for r in rows),flush=True)
    scores=[[{},{}] for _ in rows]
    for j,(name,_) in enumerate(SOURCES):
        net=YOLO(ROOT/"runs"/name/"weights/best.pt")
        for i in range(0,len(rows),12):
            images=[Image.open(io.BytesIO(raw)).convert("RGB") for _,_,raw in rows[i:i+12]]
            for size in (384,640):
                batch=images if size==384 else [p.crop((int(.2*p.width),int(.15*p.height),
                                int(.8*p.width),int(.75*p.height))) for p in images]
                for k,pred in enumerate(net.predict(batch,device=0,imgsz=size,conf=.30,
                                                    rect=False,verbose=False),i):
                    for box in pred.boxes:
                        label=pred.names[int(box.cls.item())]
                        scores[k][j][label]=max(scores[k][j].get(label,0),float(box.conf.item()))
    return [[label,s] for (_,label,_),s in zip(rows,scores)]


def rate(data,limits):
    tp=fp=fn=0
    for truth,scores in data:
        hits={k for group,t,base in zip(scores,limits,(.55,.8)) for k,v in group.items()
              if v>=(t if k in covered else base)}
        hit=next(iter(hits)) if len(hits)==1 else None
        tp+=int(bool(hit) and hit==truth)
        fp+=int(bool(hit) and hit!=truth)
        fn+=int(bool(truth) and hit!=truth)
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn))


if __name__=="__main__":
    cache=DATA/"brand-holdout-v1.json"
    if not cache.exists():cache.write_text(json.dumps(collect()))
    rows=json.loads(cache.read_text())
    seen=Counter()
    splits=[[],[]]
    for r in rows:
        splits[seen[r[0]]%2].append(r)
        seen[r[0]]+=1
    val,test=splits
    covered={k for k,_ in val if k}
    before=(.55,.80)
    grid=itertools.product([.45,.55,.65,.75,.85],[.55,.65,.7,.75,.80,.85,.90])
    valid=[(rate(val,limits),limits) for limits in grid]
    chosen,limits=max(valid,key=lambda x:(x[0]["precision"]>=.90,x[0]["f1"],x[0]["precision"]))
    report=dict(validation_size=len(val),test_size=len(test),test_counts=dict(Counter(r[0] or "other" for r in test)),
                baseline_limits=before,limits=limits,validation_before=rate(val,before),
                validation_after=chosen,test_before=rate(test,before),test_after=rate(test,limits))
    (ROOT/"reports/brand-results.json").write_text(json.dumps(report,indent=2))
    print(report)
