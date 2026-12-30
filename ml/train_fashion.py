import hashlib, io, json, random
import pyarrow.parquet as pq
from backend.scanner import ROOT, pixels, network, Image, torch, nn

labels = ["Tshirts","Shirts","Kurtas","Dresses","Jeans","Trousers","Shorts",
          "Jackets","Sweatshirts","Shoes","Sandals","Backpacks"]
rng = random.Random(42)
torch.manual_seed(42)
groups = {label: [] for label in labels}
seen = set()
files = sorted((ROOT/"data").glob("train-*.parquet"))
assert len(files) == 2
for file in files:
    for batch in pq.ParquetFile(file).iter_batches(512, columns=["articleType","image"]):
        for row in batch.to_pylist():
            label = row["articleType"]
            if label in ("Sports Shoes","Casual Shoes","Formal Shoes"):
                label = "Shoes"
            if label not in groups:
                continue
            raw = row["image"]["bytes"]
            key = hashlib.sha256(raw).digest()
            if key not in seen:
                groups[label].append(raw)
                seen.add(key)

train, valid = [], []
for i, group in enumerate(groups.values()):
    rng.shuffle(group)
    group = group[:200]
    n = len(group)//5
    valid.extend((raw,i) for raw in group[:n])
    train.extend((raw,i) for raw in group[n:])

from backend.fashion_model import load, vectors
model, processor=load("cuda")


def encode(rows):
    encoded=[]
    for offset in range(0,len(rows),32):
        photos=[Image.open(io.BytesIO(raw)).convert("RGB") for raw,_ in rows[offset:offset+32]]
        encoded.append(vectors(model,processor,photos).cpu())
    return torch.cat(encoded),torch.tensor([label for _,label in rows])


x,y=encode(train)
v,t=encode(valid)
head=nn.Linear(x.size(1),len(labels))
opt=torch.optim.AdamW(head.parameters(),lr=.03)
for _ in range(30):
    for idx in torch.randperm(len(y)).split(128):
        loss=nn.functional.cross_entropy(head(x[idx]),y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    k=len(labels)
    pred=head(v).argmax(1)
    m=torch.bincount(t*k+pred,minlength=k*k).reshape(k,k)
    f1=2*m.diag()/(m.sum(0)+m.sum(1)).clamp_min(1)
    report=dict(train=len(y),validation=len(t),accuracy=(pred==t).float().mean().item(),
                macro_f1=f1.mean().item(),class_f1=dict(zip(labels,f1.tolist())),confusion=m.tolist())
    print(report["accuracy"],report["macro_f1"])
    (ROOT/"reports/fashion-results.json").write_text(json.dumps(report,indent=2))
    torch.save(dict(labels=labels,head=head.state_dict()),ROOT/"runs/fashion.pt")
