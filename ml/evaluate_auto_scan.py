"""Compare actual crop routing with and without the shoe parser on ATR."""
import argparse
import json

import numpy as np
from PIL import Image
import torch
from backend import auto_scan
from backend import garment_masks as gm
from backend import palette
from backend import shoe_regions
from ml.prepare_parsing import ROOT, SHOE_CACHE, FOLDER


def compare(data,ids,checkpoint,limits):
    before=[]
    after={k:[] for k in limits}
    changed={k:0 for k in limits}
    for i,j in enumerate(ids):
        row=data[j]
        y=row[:,:,3]
        truth=[p for c,p in enumerate(("Top","Bottom","Single item","Footwear"),1)
               if (y==c).mean()>=(.003 if c==4 else .012)]
        if not truth:
            continue
        image=Image.fromarray(row[:,:,:3])
        _,old=auto_scan.regions(image,palette.remove(image),gm.parse(image))
        original=[p for box,p in old]
        prop=shoe_regions.propose(image,auto_scan.classify,checkpoint,min(limits))
        options=[(before,original)]
        for k in limits:
            use=prop is not None and prop[1][-1][-1].mean()>=k
            new=[p for box,p,m in prop[1]] if use else original
            changed[k]+=int(use)
            options.append((after[k],new))
        for rows,parts in options:
            rows.append((len(parts)==len(truth),sorted(parts)==sorted(truth),
                         "Footwear" in parts,"Footwear" in truth))
        if i%25==0:
            print(i,flush=True)
    def metrics(rows):
        count,exact,shoe,actual=np.asarray(rows).T
        return dict(n=len(rows),count_accuracy=float(count.mean()),exact=float(exact.mean()),
                    footwear_hits=int((shoe&actual).sum()),footwear_predictions=int(shoe.sum()),
                    footwear_actual=int(actual.sum()),precision=float((shoe&actual).sum()/max(1,shoe.sum())),
                    recall=float((shoe&actual).sum()/max(1,actual.sum())))
    return {k:dict(before=metrics(before),after=metrics(after[k]),proposals=changed[k]) for k in limits}


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--install",action="store_true")
    opts=args.parse_args()
    from functools import lru_cache
    gm.load_parser=lru_cache(2)(gm.load_parser)
    torch.set_num_threads(3)
    data=np.load(SHOE_CACHE,mmap_mode="r")
    split=np.load(FOLDER/"split-v1.npy")
    checkpoint=ROOT/"runs/parser-footwear.pt"
    # Select only on validation. Reserve a different test slice from the first trial.
    order=lambda fold: np.random.default_rng(195).permutation(np.flatnonzero(split==fold))
    limits=[.003,.004,.005,.006,.008,.010,.012,.015,.020]
    sweep=compare(data,order(1)[:128],checkpoint,limits)
    def passes(row):
        a,b=row["before"],row["after"]
        return (b["count_accuracy"]>a["count_accuracy"] and b["exact"]>a["exact"] and
                b["precision"]>=.90 and b["recall"]>a["recall"])
    best=max(limits,key=lambda k:(passes(sweep[k]),sweep[k]["after"]["exact"],sweep[k]["after"]["precision"]))
    report=dict(validation=sweep[best],minimum_area=best,qualified=passes(sweep[best]),sweep=sweep)
    print("Validation",best,report["validation"],flush=True)
    report["test"]=compare(data,order(0)[128:256],checkpoint,[best])[best]
    print("Test",report["test"],flush=True)
    (ROOT/"reports/auto-routing-results.json").write_text(json.dumps(report,indent=2)+"\n")
    if opts.install:
        if not report["qualified"]:
            raise SystemExit("Not qualified on validation. Keeping current scanner.")
        tmp=gm.SHOE_WEIGHTS.with_suffix(".tmp")
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        torch.save(dict(state,minimum_area=best),tmp)
        tmp.replace(gm.SHOE_WEIGHTS)


if __name__=="__main__":
    main()
