import os, hashlib, random, io, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/"data/yolo-config"),YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",OMP_NUM_THREADS="3")
import pyarrow.parquet as pq
from PIL import Image
import yaml
names = ["Adidas SB","Armani","Lacoste","Levi's","New Balance"]
mapping = {21:0,53:1,328:2,332:3,387:4,388:4}
out = ROOT/"data/detection"


def prepare():
    groups = [[] for _ in range(6)]
    seen=set()
    rng=random.Random(42)
    for batch in pq.ParquetFile(ROOT/"data/logos.parquet").iter_batches(256):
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
            groups[mapping[matches[0]] if matches else 5].append((key,raw,boxes))
    for i,group in enumerate(groups):
        rng.shuffle(group)
        group=group[:100]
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
    model.train(data=str(out/"logos.yaml"),epochs=12,batch=12,imgsz=384,device=0,workers=0,
                amp=False,project=str(ROOT/"runs"),name="logos",exist_ok=True,plots=False,
                seed=42,fliplr=0,close_mosaic=3,freeze=10,verbose=False)
