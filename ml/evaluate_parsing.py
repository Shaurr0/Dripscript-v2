"""Frozen parser evaluation. Validate deployment criteria before opening the test split."""
import argparse
import json
import shutil
import numpy as np
import torch
from PIL import Image

from backend import garment_masks as gm
from backend import palette
from backend.garment_net import Parser, VERSION
from ml.prepare_parsing import CACHE, FOLDER, ROOT
from ml.train_parsing import CANDIDATE, ROBUST


def metrics(cm):
    tp = cm.diagonal()
    iou = tp / np.maximum(cm.sum(0)+cm.sum(1)-tp,1)
    return dict(iou=dict(zip(("other","upper","lower","dress"),iou.tolist())),
                mean_clothing_iou=float(iou[1:].mean()),confusion=cm.tolist())


def eligible(y):
    return (y==1).mean()>=.012 and (y==2).mean()>=.012 and (y==3).mean()<.05


def error(y,split):
    row=round(len(y)*split)
    return .5*((y[row:]==1).sum()/(y==1).sum()+(y[:row]==2).sum()/(y==2).sum())


def compare(image,y,parsed):
    # Exact foreground heuristic and colour routines used before the change.
    cut=palette.remove(image)
    old=palette.estimate(cut)
    old_colors=palette.colors(cut or image,old)
    new=parsed["split"] if parsed else old
    new_colors=gm.garment_colors(image,parsed) if parsed else old_colors
    reference=gm.garment_colors(image,dict(masks=(y==1,y==2)))
    def match(colors):
        return sum(a[0]==b[0] for a,b in zip(colors,reference))/2
    return (error(y,old),error(y,new),match(old_colors),match(new_colors),float(parsed is not None))


def summarize(rows):
    arr=np.array(rows)
    if len(arr)<10:
        raise ValueError("Not enough annotated two-piece outfits")
    means=arr.mean(axis=0)
    rng=np.random.default_rng(42)
    def ci(delta):
        return np.quantile(rng.choice(delta,(2000,len(delta))).mean(1),[.025,.975]).tolist()
    return dict(n=len(rows),baseline_error=means[0],hybrid_error=means[1],
                error_reduction_ci=ci(arr[:,0]-arr[:,1]),
                baseline_color_agreement=means[2],hybrid_color_agreement=means[3],
                color_gain_ci=ci(arr[:,3]-arr[:,2]),parser_coverage=means[4])


@torch.inference_mode()
def evaluate(model,data,ids,limit):
    cm=np.zeros((4,4),dtype=np.int64)
    actual=accepted=correct=0
    rows=[]
    for start in range(0,len(ids),32):
        batch=data[ids[start:start+32]]
        x=torch.from_numpy(batch[:,:,:,:3]).permute(0,3,1,2).float()/255
        conf,pred=model(x).softmax(1).max(1)
        for sample,p,c in zip(batch,pred.numpy(),conf.numpy()):
            y=sample[:,:,3]
            cm+=np.bincount((4*y+p).ravel(),minlength=16).reshape(4,4)
            parsed=gm.interpret(p,c)
            both=bool(eligible(y))
            actual+=both
            accepted+=parsed is not None
            correct+=both and parsed is not None
            if both and len(rows)<limit:
                rows.append(compare(Image.fromarray(sample[:,:,:3]),y,parsed))
        if start%320==0:print(start,len(ids),"comparisons",len(rows),flush=True)
    return dict(n=len(ids),**metrics(cm),eligible=actual,accepted=accepted,
                true_accepts=correct,precision=correct/max(accepted,1),recall=correct/max(actual,1),
                comparison=summarize(rows))


def passes(val):
    result=val["comparison"]
    return (val["precision"]>=.90 and val["recall"]>=.5 and
            result["error_reduction_ci"][0]>0 and result["color_gain_ci"][0]>0)


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--install",action="store_true",help="Install only a validation-qualified candidate")
    args.add_argument("--robust",action="store_true")
    opts=args.parse_args()
    torch.set_num_threads(3)
    data=np.load(CACHE,mmap_mode="r")
    split=np.load(FOLDER/"split-v1.npy")
    checkpoint=ROBUST if opts.robust else CANDIDATE
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if state["version"]!=VERSION:raise ValueError("Wrong model version")
    model=Parser()
    model.load_state_dict(state["weights"])
    model.eval()
    rng=np.random.default_rng(716)
    val=evaluate(model,data,rng.permutation(np.flatnonzero(split==1)),160)
    approved=passes(val)
    print("Validation",val,"qualified",approved,flush=True)
    test=evaluate(model,data,rng.permutation(np.flatnonzero(split==0)),400)
    report=dict(model=VERSION,epoch=state["epoch"],rows=len(data),duplicates=len(data)-len(split),
                train=int((split>=2).sum()),validation=val,test=test,qualified=approved)
    filename="parsing-robust-results.json" if opts.robust else "parsing-results.json"
    (ROOT/"reports"/filename).write_text(json.dumps(report,indent=2)+"\n")
    print("Test",test)
    if opts.install:
        if not approved:raise SystemExit("Validation gates failed. Keeping current scanner.")
        temp=gm.WEIGHTS.with_suffix(".tmp")
        shutil.copyfile(checkpoint,temp)
        temp.replace(gm.WEIGHTS)
        print("Installed",VERSION)


if __name__=="__main__":
    main()
