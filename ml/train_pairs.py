"""Train a top-bottom pairing scorer with category-preserving swaps."""
from pathlib import Path
import io,json,random,zipfile
from collections import defaultdict
from PIL import Image
import torch
from backend.phone import load_model

ROOT=Path(__file__).parent.parent
DATA=ROOT/"data/polyvore"


def examples(split,limit):
    groups=defaultdict(list)
    known=set()
    outfits=json.loads((DATA/(split+".json")).read_text())
    rng.shuffle(outfits)
    for outfit in outfits:
        items=[i["item_id"] for i in outfit["items"] if i["item_id"] in index and i["item_id"] in meta]
        top=[k for k in items if meta[k]["semantic_category"]=="tops"]
        bottom=[k for k in items if meta[k]["semantic_category"]=="bottoms"]
        if len(top)==len(bottom)==1:
            a,b=top[0],bottom[0]
            groups[meta[b]["category_id"]].append((a,b))
            known.add((a,b))
    triples=[]
    for pairs in groups.values():
        rng.shuffle(pairs)
        for i,(a,b) in enumerate(pairs):
            fake=pairs[(i+1)%len(pairs)][1]
            if (a,fake) not in known:
                triples.append((a,b,fake))
    rng.shuffle(triples)
    return triples[:limit]


def pair(x,y):
    return torch.cat([x*y,abs(x-y)],1)


def matrices(triples):
    a,b,c=[torch.stack([vectors[k] for k in col]) for col in zip(*triples)]
    return pair(a,b)-pair(a,c),float(((a*b).sum(1)>(a*c).sum(1)).float().mean())


if __name__=="__main__":
    torch.manual_seed(42)
    rng=random.Random(42)
    meta=json.loads((DATA/"polyvore_item_metadata.json").read_text())
    z=zipfile.ZipFile(DATA/"images.zip")
    index={Path(k).stem:k for k in z.namelist() if not k.startswith("__MACOSX") and k.lower().endswith((".jpg",".png",".jpeg"))}
    splits=[examples(s,n) for s,n in [("train",6000),("valid",1000),("test",2000)]]
    seen=set()
    for i,group in enumerate(splits):
        splits[i]=[triple for triple in group if not seen.intersection(triple)]
        seen.update(k for triple in splits[i] for k in triple)
    sets=[{k for t in group for k in t} for group in splits]
    print(len(index),[len(g) for g in splits],flush=True)
    assert all(splits) and sum(map(len,sets))==len(set.union(*sets))
    ids=sorted(set.union(*sets))
    del meta
    import gc
    gc.collect()
    cache=DATA/"features.pt"
    if cache.exists():
        vectors=torch.load(cache,map_location="cpu",weights_only=True)
    else:
        net,prep,bank=load_model()
        assert bank.is_cuda
        net.half()
        features=[]
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            for i in range(0,len(ids),16):
                images=torch.stack([prep(Image.open(io.BytesIO(z.read(index[k]))).convert("RGB")) for k in ids[i:i+16]])
                features.append(net.encode_image(images.cuda(),normalize=True).float().cpu())
                if i%2048==0:print(i,len(ids),flush=True)
        vectors=dict(zip(ids,torch.cat(features)))
        torch.save(vectors,cache)
    torch.set_num_threads(4)
    (x,_),(val,_),(test,baseline)=map(matrices,splits)
    scale=x.std(0).clamp_min(1e-5)
    candidates=[]
    for penalty in [.03,.1,.5,2,10]:
        w=torch.zeros(x.size(1),requires_grad=True)
        opt=torch.optim.LBFGS([w],max_iter=60,line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss=torch.nn.functional.softplus(-((x/scale)@w)).mean()+penalty*w.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
        weight=w.detach()/scale
        candidates.append((float(((val@weight)>0).float().mean()),penalty,weight))
    valid,reg,weight=max(candidates,key=lambda r:r[0])
    accuracy=float(((test@weight)>0).float().mean())
    report=dict(triples=list(map(len,splits)),unique_items=len(ids),validation=valid,
                penalty=reg,test=accuracy,cosine_baseline=baseline)
    print(report,flush=True)
    (ROOT/"reports/pair-results.json").write_text(json.dumps(report,indent=2))
    torch.save(weight,ROOT/"runs/pair.pt")
