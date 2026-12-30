"""Controlled feedback simulation using public product photos. No accounts or saved votes."""
from pathlib import Path
import hashlib
import io
import itertools
import json
import random
from datetime import datetime,timedelta,timezone
from collections import defaultdict

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from scipy.stats import rankdata
from backend import outfits as style
from backend import taste

ROOT=Path(__file__).resolve().parent.parent
CACHE=ROOT/"data/taste-benchmark-v1.npz"
N=32
TYPES={"Top":{"Tshirts":"T-shirt","Shirts":"Shirt","Sweatshirts":"Sweatshirt","Jackets":"Jacket"},
       "Bottom":{"Jeans":"Jeans","Trousers":"Trousers","Shorts":"Shorts","Skirts":"Skirt"}}


def catalog():
    """Sample 30 unique products per type, reuse the normalized image embeddings."""
    if CACHE.is_file():
        with np.load(CACHE,allow_pickle=False) as saved:
            return json.loads(str(saved["rows"])),saved["vectors"]
    import torch
    from backend.phone import load_model
    groups=defaultdict(list)
    seen=set()
    for file in sorted((ROOT/"data").glob("train-*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(128,columns=["articleType","baseColour","usage","image"]):
            for row in batch.to_pylist():
                kind=row["articleType"]
                part=next((s for s,d in TYPES.items() if kind in d),None)
                if not part or len(groups[kind])>=30 or not row["baseColour"]:continue
                raw=row["image"]["bytes"]
                key=hashlib.sha256(raw).hexdigest()
                if key in seen:continue
                seen.add(key)
                labels=dict(Type=TYPES[part][kind],Color=row["baseColour"].replace("Navy Blue","Navy"),
                            Style=row["usage"] or "Unknown")
                groups[kind].append((dict(id=key,part=part,labels=labels),raw))
            if len(seen)==240:break
        if len(seen)==240:break
    if len(seen)!=240:raise ValueError("Rebuild the public catalog shards")
    rows,raws=zip(*(x for k in sorted(groups) for x in groups[k]))
    model,prep,bank=load_model()
    vectors=[]
    with torch.inference_mode():
        for i in range(0,len(raws),16):
            batch=torch.stack([prep(Image.open(io.BytesIO(b)).convert("RGB")) for b in raws[i:i+16]])
            vectors.append(model.encode_image(batch.to(bank.device),normalize=True).cpu().numpy())
    vector=np.concatenate(vectors)
    np.savez(CACHE,rows=json.dumps(rows),vectors=vector)
    return rows,vector


def compatibility(groups,embeds):
    from backend import pairing
    import torch
    a,b=[torch.tensor(np.stack([embeds[r["id"]] for r in groups[s]])) for s in ("Top","Bottom")]
    score=pairing.matrix(a,b,pairing.load()).numpy()
    rel=.5+.5*np.tanh((score-score.mean())/max(.001,score.std()))
    return {(a["id"],b["id"]):float(rel[i,j]) for i,a in enumerate(groups["Top"])
            for j,b in enumerate(groups["Bottom"])}


def metrics(truth,pred):
    truth,pred=np.array(truth),np.array(pred)
    pos=truth.sum()
    if not 0<pos<len(pred):raise ValueError("Need both positive and negative test labels")
    auc=(rankdata(pred)[truth==1].sum()-pos*(pos+1)/2)/(pos*(len(pred)-pos))
    order=np.argsort(-pred,kind="stable")[:5]
    discount=1/np.log2(np.arange(2,7))
    return np.array([auc,truth[order].mean(),truth[order]@discount/discount[:int(pos)].sum()])


def trial(seed,rows,embeds,scenario):
    rng=random.Random(seed)
    groups={s:rng.sample([r for r in rows if r["part"]==s],12) for s in TYPES}
    pair=compatibility(groups,embeds)
    # 48 observed combinations over eight tops and eight bottoms.
    # All 80 evaluation combinations include at least one never-rated product.
    training=list(itertools.product(groups["Top"][:8],groups["Bottom"][:8]))
    rng.shuffle(training)
    training=training[:48]
    known={r["id"] for combo in training for r in combo}
    testing=[p for p in itertools.product(*groups.values()) if any(r["id"] not in known for r in p)]
    rng.shuffle(testing)
    label_scores={s:{(field,r["labels"][field]):rng.gauss(0,1) for r in group for field in ("Color","Type")}
                  for s,group in groups.items()}
    utility={}
    for s,group in groups.items():
        x=np.stack([embeds[r["id"]] for r in group])
        similarity=x@x[rng.randrange(8)]
        z=(similarity-similarity.mean())/max(.001,similarity.std())
        for i,r in enumerate(group):
            signals=[label_scores[s][field,r["labels"][field]] for field in ("Type","Color")]
            utility[r["id"]]=sum(signals)+.75*float(z[i])
    def value(combo):
        if scenario=="random":return rng.gauss(0,1)
        return sum(utility[r["id"]] for r in combo)+rng.gauss(0,.4)
    raw=[value(c) for c in training]
    threshold=np.median(raw)
    now=datetime(2026,1,1,tzinfo=timezone.utc)
    records=[]
    for i,(combo,v) in enumerate(zip(training,raw)):
        vote=1 if v>threshold else -1
        if scenario=="switch" and i<24:vote*=-1
        age=23-i if i<24 else 47-i
        if i<24:age+=180
        records.append((":".join(r["id"] for r in combo),json.dumps(sorted(style.features(combo))),vote,now-timedelta(days=age)))
    records.reverse()
    history=taste.History(records,now)
    recent=taste.learner(history)
    uniform=taste.learner(dict(history))
    if not recent:raise ValueError("Insufficient vote balance")
    visual,_=taste.visual_taste(groups,history,embeds.get)
    all_visual,_=taste.visual_taste(groups,dict(history),embeds.get)
    personal=dict(wanted=set(),matches={r["id"]:set() for g in groups.values() for r in g},
                  affinity={},visual=visual,recent={})
    truth=[]
    scores=defaultdict(list)
    for combo in testing:
        truth.append(int(value(combo)>threshold))
        for name,h,model,signals in (("baseline",{},None,None),("uniform",history,uniform,None),
                                     ("equal_visual",history,uniform,dict(personal,visual=all_visual)),
                                     ("decay",history,recent,None),("combined",history,recent,personal)):
            result=style.evaluate(combo,"","mild",None,{},h,model,pair,{},signals)
            assert not result["vote"]
            scores[name].append(result["score"])
    return {name:metrics(truth,values) for name,values in scores.items()}


def main():
    import torch
    torch.set_num_threads(3)
    rows,vectors=catalog()
    embeds={r["id"]:v for r,v in zip(rows,vectors)}
    report=dict(synthetic=True,products=len(rows),seeds=N,train_votes=48,results={})
    rng=np.random.default_rng(51)
    for scenario in ("stable","switch","random"):
        runs=[trial(i+301,rows,embeds,scenario) for i in range(N)]
        scores={key:np.stack([r[key] for r in runs]) for key in runs[0]}
        summary={key:dict(zip(("auc","precision5","ndcg5"),value.mean(0).tolist())) for key,value in scores.items()}
        delta=scores["combined"][:,0]-scores["baseline"][:,0]
        summary["paired_auc_delta_95"]=np.quantile(rng.choice(delta,(4000,N)).mean(1),[.025,.975]).tolist()
        report["results"][scenario]=summary
        print(scenario,summary,flush=True)
    (ROOT/"reports/taste-results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
