"""Independent catalogue experiment. Does not overwrite the live CLIP heads."""
from pathlib import Path
import hashlib
import io
import json
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/"data"
FEATURES=DATA/"catalog-mobile.npz"
LABELS=["Tshirts","Shirts","Kurtas","Dresses","Jeans","Trousers","Shorts",
        "Jackets","Sweatshirts","Sweaters","Track Pants","Leggings","Skirts",
        "Sports Shoes","Casual Shoes","Formal Shoes","Heels","Flats","Sandals",
        "Flip Flops","Backpacks"]


def encode():
    import torch
    from backend.scanner import network
    model=network(len(LABELS))
    weights=torch.load(DATA/"mobile.pth",map_location="cpu",weights_only=True)
    model.features.load_state_dict({k[9:]:v for k,v in weights.items() if k.startswith("features.")})
    model.cuda().eval()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    seen=set()
    vectors=[]
    labels=[]
    splits=[]
    with torch.inference_mode():
        for f in sorted(DATA.glob("train-*.parquet")):
            for batch in pq.ParquetFile(f).iter_batches(128,columns=["articleType","image"]):
                pics=[]
                for row in batch.to_pylist():
                    if row["articleType"] not in LABELS:
                        continue
                    with Image.open(io.BytesIO(row["image"]["bytes"])) as src:
                        im=src.convert("RGB")
                    key=hashlib.sha256(im.resize((32,32)).tobytes()).digest()
                    if key in seen:
                        continue
                    seen.add(key)
                    splits.append(int.from_bytes(key[:4],"little")%10)
                    labels.append(LABELS.index(row["articleType"]))
                    pics.append(np.asarray(im.resize((160,160),Image.Resampling.BILINEAR)))
                if pics:
                    x=torch.from_numpy(np.stack(pics)).cuda().permute(0,3,1,2).float()/255
                    vectors.append(model.features((x-mean)/std).mean((2,3)).cpu().numpy())
            print("Encoded",len(labels),flush=True)
    np.savez(FEATURES,x=np.concatenate(vectors),y=labels,split=splits,names=LABELS)


def run():
    import torch
    torch.set_num_threads(3)
    torch.manual_seed(195)
    if not FEATURES.exists():
        encode()
    cache=np.load(FEATURES,allow_pickle=False)
    assert cache["names"].tolist()==LABELS
    x=torch.from_numpy(cache["x"])
    y=torch.from_numpy(cache["y"]).long()
    fold=cache["split"]
    train,val,test=[torch.from_numpy(np.flatnonzero(mask)) for mask in (fold>=2,fold==1,fold==0)]
    n=len(LABELS)
    model=torch.nn.Linear(x.size(1),n)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    weights=y[train].bincount().float().rsqrt()
    @torch.no_grad()
    def evaluate(ids):
        pred=model(x[ids]).argmax(1)
        m=torch.bincount(y[ids]*n+pred,minlength=n*n).reshape(n,n)
        f1=2*m.diag()/(m.sum(0)+m.sum(1)).clamp_min(1)
        return dict(n=len(ids),accuracy=float(m.diag().sum()/len(ids)),macro_f1=float(f1.mean()),
                    f1=dict(zip(LABELS,f1.tolist())),confusion=m.tolist())
    best=-1
    for epoch in range(20):
        for ids in train[torch.randperm(len(train))].split(256):
            opt.zero_grad()
            loss=torch.nn.functional.cross_entropy(model(x[ids]),y[ids],weight=weights)
            loss.backward()
            opt.step()
        result=evaluate(val)
        if result["macro_f1"]>best:
            best=result["macro_f1"]
            state={k:v.detach().clone() for k,v in model.state_dict().items()}
            report=dict(train=len(train),validation=result,epoch=epoch+1,labels=LABELS)
    model.load_state_dict(state)
    report["test"]=evaluate(test)
    print(len(train),len(val),len(test),report["test"]["accuracy"],report["test"]["macro_f1"])
    (ROOT/"reports/catalog-results.json").write_text(json.dumps(report,indent=2)+"\n")
    torch.save(dict(labels=LABELS,head=state),ROOT/"runs/catalog-head.pt")


if __name__=="__main__":
    run()
