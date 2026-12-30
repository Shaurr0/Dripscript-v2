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
    group = group[:800]
    n = len(group)//5
    valid.extend((raw,i) for raw in group[:n])
    train.extend((raw,i) for raw in group[n:])
print(torch.cuda.get_device_name(),len(train),len(valid),flush=True)
weights = ROOT/"data/mobile.pth"
assert hashlib.sha256(weights.read_bytes()).hexdigest().startswith("047dcff4")
net = network(len(labels))
state = torch.load(weights, weights_only=True)
net.features.load_state_dict({k[9:]:v for k,v in state.items() if k.startswith("features.")})
net.cuda().eval()


@torch.no_grad()
def encode(rows):
    features = []
    for start in range(0,len(rows),128):
        images = torch.stack([pixels(Image.open(io.BytesIO(raw))) for raw,_ in rows[start:start+128]])
        features.append(net.features(images.cuda()).mean((2,3)))
    return torch.cat(features), torch.tensor([y for _,y in rows], device="cuda")


x,y = encode(train)
v,t = encode(valid)
head = net.classifier
opt = torch.optim.AdamW(head.parameters(),lr=.004)
for epoch in range(15):
    for idx in torch.randperm(len(y),device="cuda").split(128):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(head(x[idx]),y[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    k = len(labels)
    pred = head(v).argmax(1)
    m = torch.bincount(t*k+pred,minlength=k*k).reshape(k,k)
    f1 = 2*m.diag()/(m.sum(0)+m.sum(1))
    report = dict(train=len(train),validation=len(valid),accuracy=(pred==t).float().mean().item(),
                  macro_f1=f1.mean().item(),class_f1=dict(zip(labels,f1.tolist())),confusion=m.tolist())
    print(report["accuracy"],report["macro_f1"],flush=True)
    (ROOT/"reports/photo-results.json").write_text(json.dumps(report,indent=2))
    (ROOT/"runs").mkdir(exist_ok=True)
    torch.save(dict(labels=labels,weights=net.cpu().state_dict()),ROOT/"runs/photo.pt")
    (ROOT/"runs/sample.jpg").write_bytes(valid[0][0])
