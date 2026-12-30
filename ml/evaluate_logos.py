"""Image-level validation for the two detectors. The original labels cover
only the old categories. Cross-detector hits count as conflicts, not ground truth."""
from pathlib import Path
import os, json
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/"data/yolo-config"),YOLO_OFFLINE="true",
                  YOLO_AUTOINSTALL="false",OMP_NUM_THREADS="3")
from ultralytics import YOLO


def evaluate():
    records=[]
    for folder in ("detection","detection_extra"):
        for path in sorted((ROOT/"data"/folder/"images/val").glob("*.jpg")):
            labels=ROOT/"data"/folder/"labels/val"/(path.stem+".txt")
            records.append((folder,path,{int(line.split()[0]) for line in labels.read_text().splitlines()}))
    train={p.stem for p in (ROOT/"data/detection_extra/images/train").glob("*.jpg")}
    assert not train.intersection(p.stem for _,p,_ in records)
    scores=[{} for _ in records]
    for name,folder in [("logos","detection"),("logos_extra","detection_extra")]:
        net=YOLO(ROOT/"runs"/name/"weights/best.pt")
        for offset in range(0,len(records),12):
            photos=[]
            for group,path,truth in records[offset:offset+12]:
                with Image.open(path) as img:
                    photos.append(img.convert("RGB"))
            for size in (384,640):
                batch=photos
                if size==640:
                    batch=[im.crop((int(.2*im.width),int(.15*im.height),int(.8*im.width),int(.75*im.height))) for im in photos]
                results=net.predict(batch,device=0,imgsz=size,rect=False,conf=.30,verbose=False)
                for i,result in enumerate(results,offset):
                    for box in result.boxes:
                        key=(folder,int(box.cls.item()))
                        scores[i][key]=max(scores[i].get(key,0),box.conf.item())
    report={}
    for threshold in [.55,.65,.70,.75,.8]:
        counts=dict(old_hits=0,old_conflicts=0,new_hits=0,new_wrong=0,new_conflicts=0,old_positive=0,new_positive=0)
        for (group,_,truth),score in zip(records,scores):
            old={c for (g,c),v in score.items() if g=="detection" and v>=.55}
            new={c for (g,c),v in score.items() if g=="detection_extra" and v>=threshold}
            if group=="detection":
                counts["old_positive"]+=int(bool(truth))
                counts["old_hits"]+=int(bool(old & truth))
                counts["old_conflicts"]+=int(bool(new))
            else:
                counts["new_positive"]+=int(bool(truth))
                counts["new_hits"]+=int(bool(new & truth))
                counts["new_wrong"]+=int(bool(new-truth))
                counts["new_conflicts"]+=int(bool(old))
        report[str(threshold)]=counts
    (ROOT/"reports/logo-comparison.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    evaluate()
