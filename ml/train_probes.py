"""Train small, selective classifiers over frozen OpenCLIP image embeddings."""
import hashlib
import io
import json
import random
import re
import zipfile
from pathlib import Path
from collections import defaultdict
import pyarrow.parquet as pq
from PIL import Image, ImageOps
import torch
from backend import phone

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/"data"
CATALOG=["Tshirts","Shirts","Kurtas","Dresses","Jeans","Trousers","Shorts",
         "Jackets","Sweatshirts","Shoes","Sandals","Backpacks"]
CUT=["Skinny","Slim","Straight","Wide-leg","Bootcut","Flared","Tapered"]
FIT=["Oversized","Slim","Relaxed"]


def catalog():
    files=sorted(DATA.glob("train-*.parquet"))
    assert len(files)==2
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(256,columns=["articleType","image"]):
            for row in batch.to_pylist():
                label=row["articleType"]
                if label in ("Sports Shoes","Formal Shoes","Casual Shoes"):
                    label="Shoes"
                if label in CATALOG:
                    yield "category",phone.names[CATALOG.index(label)],row["image"]["bytes"]


def polyvore():
    folder=DATA/"polyvore"
    meta=json.loads((folder/"polyvore_item_metadata.json").read_text())
    with zipfile.ZipFile(folder/"images.zip") as z:
        for file in z.infolist():
            if file.filename.startswith("__MACOSX") or not file.filename.lower().endswith((".jpg",".png",".jpeg")):
                continue
            r=meta.get(Path(file.filename).stem)
            if not r:continue
            description=(r["title"]+" "+r["url_name"]).lower().replace("-"," ")
            if r["category_id"] in ("27","28","237","238","239","240"):
                task="cut"
                hits={k for k in CUT if re.search(r"\b"+k.lower().replace("-"," ")+r"\b",description)}
                category={"237":"Skinny","238":"Bootcut","239":"Wide-leg"}.get(r["category_id"])
                if category:hits.add(category)
            elif r["semantic_category"]=="tops":
                task="fit"
                hits={k for k,words in zip(FIT,("oversized","slim|fitted","loose|relaxed"))
                      if re.search(r"\b("+words+r")\b",description)}
            else:continue
            if len(hits)==1:yield task,hits.pop(),z.read(file)


def sample():
    import itertools
    groups=defaultdict(list)
    seen=set()
    for task,label,raw in itertools.chain(catalog(),polyvore()):
        if len(groups[task,label])>=500:continue
        with Image.open(io.BytesIO(raw)) as src:
            im=src.convert("RGB")
            key=hashlib.sha256(im.resize((32,32)).tobytes()).digest()
        if key in seen:continue
        seen.add(key)
        groups[task,label].append(raw)
    for values in groups.values():
        random.Random(43).shuffle(values)
    return groups


@torch.inference_mode()
def encode(groups):
    model,prep,bank=phone.load_model()
    device=bank.device
    prompts={"category":bank,"cut":phone.prompts(tuple("pants, "+phone.FITS[k] for k in CUT)),
             "fit":phone.prompts(tuple("top with fit of "+k for k in FIT))}
    out={}
    for key,images in groups.items():
        chunks=[]
        for i in range(0,len(images),24):
            views=[]
            for raw in images[i:i+24]:
                with Image.open(io.BytesIO(raw)) as src:
                    image=src.convert("RGB")
                views.extend([prep(image),prep(ImageOps.pad(image,(384,384),color=(128,128,128)))])
            with torch.autocast("cuda",enabled=device.type=="cuda"):
                v=model.encode_image(torch.stack(views).to(device),normalize=True)
            chunks.append(v.float().cpu().view(-1,2,512).mean(1))
        out[key]=torch.cat(chunks)
        print(key,len(images),flush=True)
    return out,{k:v.cpu() for k,v in prompts.items()}


def metrics(truth,pred,labels):
    n=len(labels)
    m=torch.bincount(truth*n+pred,minlength=n*n).view(n,n)
    p=m.diag()/m.sum(0).clamp_min(1)
    r=m.diag()/m.sum(1).clamp_min(1)
    f=2*p*r/(p+r).clamp_min(1e-9)
    return dict(accuracy=float((truth==pred).float().mean()),macro_precision=float(p.mean()),
                macro_recall=float(r.mean()),macro_f1=float(f.mean()),confusion=m.tolist(),
                per_class={k:dict(precision=float(p[i]),recall=float(r[i]),f1=float(f[i]),
                                  support=int(m[i].sum())) for i,k in enumerate(labels)})


def train(task,labels,features,prompts):
    splits=[[],[],[]]
    for i,k in enumerate(labels):
        v=features[task,k]
        n=len(v)//5
        for s,chunk in zip(splits,(v[2*n:],v[:n],v[n:2*n])):
            s.append((chunk,torch.full((len(chunk),),i)))
    (x,y),(val,t),(test,u)=[tuple(map(torch.cat,zip(*s))) for s in splits]
    target=torch.nn.functional.one_hot(y,len(labels)).float()
    w=(len(y)/len(labels))/y.bincount()[y]
    center=x.mean(0)
    a=(x-center)*w[:,None]
    runs=[]
    for penalty in (.01,.1,.5,1.,5.,20.):
        head=torch.linalg.solve(a.T@(x-center)+penalty*torch.eye(512),a.T@target)
        logits=(val-center)@head
        runs.append((metrics(t,logits.argmax(1),labels)["macro_f1"],penalty,head,logits))
    f1,penalty,head,logits=max(runs,key=lambda r:r[0])
    base=metrics(t,(val@prompts[task].T).argmax(1),labels)
    top=logits.topk(2).values
    gaps=top[:,0]-top[:,1]
    # Use validation only. Prefer maximum coverage at the target precision.
    goal={"category":.95,"cut":.80,"fit":.75}[task]
    threshold=None
    for q in range(0,81,2):
        limit=float(gaps.quantile(q/100))
        keep=gaps>=limit
        if float((logits.argmax(1)[keep]==t[keep]).float().mean())>=goal:
            threshold=limit
            break
    enabled=f1>base["macro_f1"] and threshold is not None
    scores=(test-center)@head
    top=scores.topk(2).values
    keep=top[:,0]-top[:,1]>=(threshold if threshold is not None else float("inf"))
    report=dict(sizes=[len(x),len(val),len(test)],labels=labels,penalty=penalty,validation_macro_f1=f1,
                validation_baseline_macro_f1=base["macro_f1"],enabled=enabled,validation_target=goal,
                threshold=threshold,accepted=int(keep.sum()),coverage=float(keep.float().mean()),
                accepted_accuracy=float((scores.argmax(1)[keep]==u[keep]).float().mean()) if keep.any() else None,
                zero_shot=metrics(u,(test@prompts[task].T).argmax(1),labels),
                probe=metrics(u,scores.argmax(1),labels))
    return report,dict(labels=labels,head=head,center=center,threshold=threshold,enabled=enabled)


if __name__=="__main__":
    torch.set_num_threads(4)
    path=DATA/"probe-features-v1.pt"
    if not path.exists():
        torch.save(encode(sample()),path)
    features,prompts=torch.load(path,weights_only=True,map_location="cpu")
    reports,heads={},{}
    for task,labels in (("category",phone.names),("cut",CUT),("fit",FIT)):
        reports[task],heads[task]=train(task,labels,features,prompts)
        print(task,{k:v for k,v in reports[task].items() if k not in ("probe","zero_shot")})
    (ROOT/"runs").mkdir(exist_ok=True)
    torch.save(heads,ROOT/"runs/probes.pt")
    (ROOT/"reports/probe-results.json").write_text(json.dumps(reports,indent=2))
