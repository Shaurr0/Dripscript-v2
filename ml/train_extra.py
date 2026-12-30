import os, hashlib, random, io, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/"data/yolo-config"),YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",OMP_NUM_THREADS="3")
import pyarrow.parquet as pq
from PIL import Image
import yaml
import itertools
brands = {"Abercrombie":[16,17],"American Eagle":[40],"Balenciaga":[68],
          "Birkenstock":[87],"Calvin Klein":[117,118,148,149],"Gap":[196],
          "Hugo Boss":[233],"The North Face":[541],"Timberland":[543,547],
          "Tommy Hilfiger":[558],"Under Armour":[567],"Zara":[602]}
names=list(brands)
mapping={code:i for i,ids in enumerate(brands.values()) for code in ids}
out=ROOT/"data/detection_extra"
def prepare():
    groups = [[] for _ in range(len(names)+1)]
    seen={f.stem for f in (ROOT/"data/detection/images/val").glob("*.jpg")}
    rng=random.Random(42)
    for batch in itertools.chain.from_iterable(pq.ParquetFile(ROOT/"data"/f).iter_batches(256) for f in ("logos.parquet","logos2.parquet")):
        for row in batch.to_pylist():
            obj=row["objects"]
            matches=[k for k in obj["category"] if k in mapping]
            if not matches and rng.random()>.005:
                continue
            raw=row["image"]["bytes"]
            key=hashlib.sha256(raw).hexdigest()
            if key in seen: continue
            seen.add(key)
            w,h=row["width"],row["height"]
            boxes=[]
            for k,(x,y,bw,bh) in zip(obj["category"],obj["bbox"]):
                if k in mapping and bw>0 and bh>0:
                    boxes.append(f"{mapping[k]} {(x+bw/2)/w} {(y+bh/2)/h} {bw/w} {bh/h}")
            groups[mapping[matches[0]] if matches else -1].append((key,raw,boxes))
    for i,group in enumerate(groups):
        rng.shuffle(group)
        group=group[:160 if i==len(names) else 90]
        print(i,len(group),flush=True)
        for j,(key,raw,boxes) in enumerate(group):
            split="val" if j%5==0 else "train"
            for d in ["images","labels"]:
                (out/d/split).mkdir(parents=True,exist_ok=True)
            Image.open(io.BytesIO(raw)).convert("RGB").save(out/"images"/split/(key+".jpg"),quality=95)
            (out/"labels"/split/(key+".txt")).write_text("\n".join(boxes))
    (out/"logos.yaml").write_text(yaml.safe_dump(dict(path=out.as_posix(),train="images/train",val="images/val",names=names)))


if __name__=="__main__":
    prepare()
    from ultralytics import YOLO
    model=YOLO(ROOT/"data/yolo11n.pt")
    model.train(data=str(out/"logos.yaml"),epochs=16,batch=12,imgsz=384,device=0,workers=0,
                amp=False,project=str(ROOT/"runs"),name="logos_extra",exist_ok=True,plots=False,
                seed=42,fliplr=0,close_mosaic=3,freeze=10,verbose=False)

    metrics=YOLO(ROOT/"runs/logos_extra/weights/best.pt").val(data=str(out/"logos.yaml"),
        workers=0,device=0,imgsz=384,plots=False,project=str(ROOT/"runs"),name="extra_eval",exist_ok=True)
    report={name:dict(zip(["precision","recall","ap50","ap50_95"],map(float,metrics.box.class_result(i))))
            for i,name in enumerate(names)}
    (ROOT/"reports/extra-metrics.json").write_text(json.dumps(report,indent=2))
