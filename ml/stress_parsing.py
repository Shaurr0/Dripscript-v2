"""Paired stress tests of the frozen ATR checkpoint. No tuning or weight changes."""
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from ml.evaluate_parsing import metrics,eligible,error
from backend.garment_masks import interpret
from backend.garment_net import Parser,VERSION
from ml.prepare_parsing import ROOT,CACHE,FOLDER
from ml.train_parsing import CANDIDATE, ROBUST


def transforms(x):
    yield "clean",x
    yield "dim_noise",(.35*x+.035*torch.randn_like(x)).clamp(0,1)
    yield "warm_cast",(x*x.new_tensor([1.18,.94,.68])[None,:,None,None]).clamp(0,1)
    yield "blur",F.interpolate(F.avg_pool2d(x,4),size=x.shape[-2:],mode="bilinear",align_corners=False)
    yield "mirrored",x.flip(-1)


@torch.inference_mode()
def main():
    torch.manual_seed(401)
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() else "cpu"
    parser=argparse.ArgumentParser()
    parser.add_argument("--robust",action="store_true")
    robust=parser.parse_args().robust
    state=torch.load(ROBUST if robust else CANDIDATE,map_location="cpu",weights_only=True)
    assert state["version"]==VERSION
    model=Parser()
    model.load_state_dict(state["weights"])
    model.eval().to(device)
    data=np.load(CACHE,mmap_mode="r")
    ids=np.flatnonzero(np.load(FOLDER/"split-v1.npy")==0)
    results={}
    for start in range(0,len(ids),48):
        batch=data[ids[start:start+48]]
        x=torch.from_numpy(batch[:,:,:,:3]).to(device).permute(0,3,1,2).float()/255
        for name,view in transforms(x):
            cm,outcomes=results.setdefault(name,(np.zeros((4,4),np.int64),[]))
            logits=model(view)
            if name=="mirrored":logits=logits.flip(-1)
            conf,labels=logits.softmax(1).max(1)
            for y,p,c in zip(batch[:,:,:,3],labels.cpu().numpy(),conf.cpu().numpy()):
                cm+=np.bincount((4*y+p).ravel(),minlength=16).reshape(4,4)
                parsed=interpret(p,c)
                actual=eligible(y)
                accepted=parsed is not None
                leakage=error(y,parsed["split"]) if actual and accepted else np.nan
                outcomes.append((actual,accepted,leakage))
        if start%480==0:print(start,len(ids))
    report=dict(n=len(ids),epoch=state["epoch"],version=VERSION,conditions={})
    clean=np.array(results["clean"][1])[:,1]
    for name,(cm,rows) in results.items():
        actual,accepted,leakage=np.array(rows).T
        stats=metrics(cm)
        stats.pop("confusion")
        stats.update(precision=float(actual@accepted/max(1,accepted.sum())),
                     recall=float(actual@accepted/max(1,actual.sum())),
                     decision_flip_rate=float(np.mean(clean!=accepted)),
                     accepted_error=float(np.nanmean(leakage)))
        report["conditions"][name]=stats
        print(name,stats)
    filename="parsing-robust-stress.json" if robust else "parsing-stress.json"
    (ROOT/"reports"/filename).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
