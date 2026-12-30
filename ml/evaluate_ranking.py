"""Rank the curated bottom against nine same-category alternatives on test IDs."""
from collections import defaultdict
import json
import hashlib
import math
import random
import zipfile
from pathlib import Path
import torch
from ml import train_pairs as pairs


def splits(strict=False):
    data=pairs.DATA
    pairs.rng=random.Random(42)
    pairs.meta=json.loads((data/"polyvore_item_metadata.json").read_text())
    with zipfile.ZipFile(data/"images.zip") as z:
        pairs.index={Path(k).stem:k for k in z.namelist()
                     if not k.startswith("__MACOSX") and k.lower().endswith((".jpg",".png",".jpeg"))}
    used=set()
    subsets={}
    for name,limit in (("train",6000),("valid",1000),("test",2000)):
        examples=[x for x in pairs.examples(name,limit) if not used.intersection(x)]
        used.update(i for x in examples for i in x)
        subsets[name]=examples
    vectors=torch.load(data/"features.pt",map_location="cpu",weights_only=True)
    assert used==set(vectors),"Feature cache differs from the training split"
    audit={}
    hashes=None
    if strict:
        with zipfile.ZipFile(data/"images.zip") as z:
            hashes={k:hashlib.sha256(z.read(pairs.index[k])).digest() for k in sorted(used)}
        prior=set()
        earlier_items=0
        for name,examples in subsets.items():
            ids={k for x in examples for k in x}
            audit[name]=dict(earlier_items=earlier_items,test_items=len(ids),
                             repeated_images=sum(hashes[k] in prior for k in ids))
            subsets[name]=[x for x in examples if all(hashes[k] not in prior for k in x)]
            prior.update(hashes[k] for k in ids)
            earlier_items+=len(ids)
    return subsets,vectors,hashes,audit


def queries(name,examples,hashes=None,seed=116):
    valid=defaultdict(set)
    for outfit in json.loads((pairs.DATA/(name+".json")).read_text()):
        ids={i["item_id"] for i in outfit["items"]}
        for item in ids:valid[item].update(ids)
    groups=defaultdict(set)
    for _,b,c in examples:
        groups[pairs.meta[b]["category_id"]].update((b,c))
    rng=random.Random(seed)
    for a,b in sorted({(a,b) for a,b,_ in examples}):
        alternatives=sorted(groups[pairs.meta[b]["category_id"]]-valid[a])
        if len(alternatives)<9:continue
        if hashes is not None:
            by_hash={hashes[k]:k for k in alternatives}
            for k in valid[a]:
                if k in hashes:by_hash.pop(hashes[k],None)
            alternatives=list(by_hash.values())
            if len(alternatives)<9:continue
        choices=[b]+rng.sample(alternatives,9)
        rng.shuffle(choices)
        yield a,choices,choices.index(b)


def benchmark(strict=False):
    subsets,vectors,hashes,audit=splits(strict)
    weights=torch.load(pairs.ROOT/"runs/pair.pt",map_location="cpu",weights_only=True)
    ranks={"cosine":[],"pair_model":[]}
    for a,choices,target in queries("test",subsets["test"],hashes):
        x=vectors[a][None].expand(10,-1)
        y=torch.stack([vectors[i] for i in choices])
        for key,scores in (("cosine",(x*y).sum(1)),("pair_model",pairs.pair(x,y)@weights)):
            ranks[key].append(scores.argsort(descending=True,stable=True).tolist().index(target)+1)
    def summarize(values):
        def avg(fn):return sum(map(fn,values))/len(values)
        return {"recall@1":avg(lambda x:x==1),"recall@3":avg(lambda x:x<=3),
                "mrr":avg(lambda x:1/x),"ndcg@5":avg(lambda x:1/math.log2(x+1) if x<=5 else 0)}
    report=dict(queries=len(ranks["cosine"]),candidates=10,seed=116,
                **{k:summarize(v) for k,v in ranks.items()})
    if strict:report["audit"]=audit["test"]
    (pairs.ROOT/"reports"/("ranking-dedup.json" if strict else "ranking-results.json")).write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    torch.set_num_threads(2)
    import sys
    benchmark("--strict" in sys.argv)
