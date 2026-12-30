"""Optional, offline phone-photo benchmark. Reads only an explicit private manifest."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

ROOT=Path(__file__).resolve().parent.parent
FOLDER=ROOT/"data/phone-eval"
CONDITIONS=("plain","busy","dim")


def manifest(folder):
    records=[]
    seen=set()
    groups=defaultdict(set)
    identity={}
    with (folder/"labels.csv").open(encoding="utf-8-sig",newline="") as f:
        for n,row in enumerate(csv.DictReader(f),2):
            item,condition,mode,label,filename=(row[key].strip() for key in
                ("garment","condition","mode","type","file"))
            if not item or not label or mode not in ("Top","Bottom") or condition not in CONDITIONS:
                raise ValueError(f"Invalid label on row {n}")
            if identity.setdefault(item,(mode,label))!=(mode,label) or condition in groups[item]:
                raise ValueError(f"Inconsistent garment or duplicate condition on row {n}")
            groups[item].add(condition)
            path=(folder/filename).resolve()
            if not path.is_relative_to(folder.resolve()) or path.suffix.lower() not in (".jpg",".jpeg",".png",".webp"):
                raise ValueError(f"Expected a local photo on row {n}")
            if not path.is_file() or path.stat().st_size>12_000_000:
                raise ValueError(f"Missing or oversized photo on row {n}")
            digest=hashlib.sha256(path.read_bytes()).digest()
            if digest in seen:raise ValueError(f"Repeated file on row {n}")
            seen.add(digest)
            records.append((condition,mode,label,path))
    if not records or any(group!=set(CONDITIONS) for group in groups.values()):
        raise ValueError("Supply one plain, busy and dim view per garment")
    return records


def summarize(rows):
    output={}
    for condition in CONDITIONS:
        group=[(label,pred) for c,label,pred in rows if c==condition]
        answered=sum(p!="Unknown" for _,p in group)
        correct=sum(label==pred for label,pred in group)
        output[condition]=dict(n=len(group),correct=correct,unknown=len(group)-answered,
            accuracy=correct/len(group),coverage=answered/len(group),
            accepted_accuracy=correct/answered if answered else None)
    return output


def run():
    if not (FOLDER/"labels.csv").is_file():
        raise SystemExit("No phone benchmark supplied. See docs/ML.md for the optional CSV format.")
    records=manifest(FOLDER)
    sys.path.insert(0,str(ROOT/".venv/cpu"))
    os.environ.update(HF_HUB_OFFLINE="1",OMP_NUM_THREADS="4")
    from backend.attributes import attributes,TOP,BOTTOM
    from backend.palette import remove,colors
    from PIL import Image,ImageOps
    predictions=[]
    for i,(condition,mode,label,path) in enumerate(records,2):
        if label not in (TOP if mode=="Top" else BOTTOM):
            raise ValueError(f"Unsupported garment type on row {i}. Check phone.py")
        with Image.open(path,formats=["JPEG","PNG","WEBP"]) as source:
            if source.width*source.height>50_000_000 or min(source.size)<32:
                raise ValueError(f"Unsupported dimensions on row {i}")
            source.draft("RGB",(1600,1600))
            photo=ImageOps.exif_transpose(source).convert("RGB")
            photo.thumbnail((1600,1600))
        cut=remove(photo)
        result=attributes(photo,mode,.53,False,colors(cut or photo),cut)[0]
        predictions.append((condition,label,result["predicted"]["Type"]))
    report=summarize(predictions)
    (FOLDER/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    run()
