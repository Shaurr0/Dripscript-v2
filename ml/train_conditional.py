"""Category-controlled visual compatibility. All fitting and blending precedes test scoring."""
import argparse
import json
from collections import defaultdict
import numpy as np
import torch

from ml.evaluate_ranking import splits,queries
from backend.pairing import ROOT,VERSION,aligned


def load_queries(name,triples,hashes,vectors,seed):
    ids,options,targets=zip(*queries(name,triples,hashes,seed))
    x=torch.stack([vectors[i] for i in ids])
    y=torch.stack([vectors[j] for row in options for j in row]).view(len(x),10,-1)
    return ids,x,y,torch.tensor(targets)


def fit(train,reg):
    _,x,y,t=train
    matched=y[torch.arange(len(x)),t]
    # Subtract the per-query mean to suppress bottom category and popularity effects.
    target=matched-y.mean(1)
    center=x.mean(0)
    a=x-center
    b=target-target.mean(0)
    # Ridge-regularized whitening discounts common catalog features.
    def whiten(z):
        gram=z.T@z
        val,vec=torch.linalg.eigh(gram)
        return (vec*(val.clamp_min(0)+reg*gram.diag().mean()).rsqrt())@vec.T
    cross=whiten(a)@(a.T@b)@whiten(b)
    return dict(top=center,bottom=matched.mean(0),cross=cross,weight=torch.zeros(1024),version=VERSION)


def scores(batch,model):
    _,x,y,_=batch
    # Compute the top transformation once per query instead of once per choice.
    parts=[]
    for a,b in zip(x.split(128),y.split(128)):
        if "cross" in model:
            projected=(a-model["top"])@model["cross"]
            s=(projected[:,None,:]*(b-model["bottom"])).sum(-1)
        else:
            s=0
        w=model["weight"]
        parts.append(s+(a[:,None]*w[:512]*b).sum(-1)+((a[:,None]-b).abs()*w[512:]).sum(-1))
    return torch.cat(parts)


def ranks(batch,logits):
    order=torch.argsort(logits,dim=1,descending=True,stable=True)
    return (order==batch[3][:,None]).long().argmax(1).numpy()+1


def metrics(r):
    return dict(recall1=float(np.mean(r==1)),recall3=float(np.mean(r<=3)),
                mrr=float(np.mean(1/r)),ndcg5=float(np.mean((r<=5)/np.log2(r+1))))


def bootstrap(ids,old,new):
    # Resample by query top, keeping repeated tops together.
    groups=defaultdict(list)
    for key,a,b in zip(ids,old,new):
        groups[key].append((int(b<=3)-int(a<=3),1/b-1/a,1))
    totals=np.array([np.sum(v,axis=0) for v in groups.values()])
    rng=np.random.default_rng(23)
    draws=[]
    for _ in range(40):
        sums=totals[rng.integers(len(totals),size=(100,len(totals)))].sum(1)
        draws.extend(sums[:,:2]/sums[:,2:])
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return dict(unique_tops=len(totals),recall3=[lo[0],hi[0]],mrr=[lo[1],hi[1]])


def select(train,val,old):
    original=scores(val,old)
    baseline=metrics(ranks(val,original))
    print("Validation baseline",baseline)
    scale=scores(train,old).std(1).mean()
    trials=[]
    best=None
    for reg in (.05,.5,5.,50.):
        model=fit(train,reg)
        model["cross"]*=scale/scores(train,model).std(1).mean().clamp_min(1e-8)
        new=scores(val,model)
        for alpha in (.25,.5,.75,1.):
            result=metrics(ranks(val,(1-alpha)*original+alpha*new))
            trials.append(dict(reg=reg,alpha=alpha,**result))
            if best is None or (result["mrr"],result["recall3"])>(best[0]["mrr"],best[0]["recall3"]):
                best=trials[-1],dict(model,cross=model["cross"]*alpha,weight=old["weight"]*(1-alpha))
    champion,artifact=best
    qualified=(champion["mrr"]>=baseline["mrr"]+.005 and
               champion["recall3"]>=baseline["recall3"]+.01)
    return artifact,dict(baseline=baseline,trials=trials,champion=champion,qualified=qualified)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--install",action="store_true")
    opts=parser.parse_args()
    torch.set_num_threads(3)
    subsets,vectors,hashes,audit=splits(True)
    old=dict(weight=torch.load(ROOT/"runs/pair.pt",map_location="cpu",weights_only=True))
    train=load_queries("train",subsets["train"],hashes,vectors,414)
    val=load_queries("valid",subsets["valid"],hashes,vectors,715)
    model,selection=select(train,val,old)
    print("Selected",selection["champion"],"qualified",selection["qualified"])
    report=dict(version=VERSION,audit=audit,train=len(train[0]),valid=len(val[0]),selection=selection)
    del train,val
    for seed in (116,117,118):
        batch=load_queries("test",subsets["test"],hashes,vectors,seed)
        baseline=ranks(batch,scores(batch,old))
        candidate=scores(batch,model)
        torch.testing.assert_close(candidate[:,0],aligned(batch[1],batch[2][:,0],model),atol=1e-5,rtol=1e-4)
        proposed=ranks(batch,candidate)
        result=dict(queries=len(baseline),baseline=metrics(baseline),conditional=metrics(proposed),
                    paired_delta_ci=bootstrap(batch[0],baseline,proposed))
        report[str(seed)]=result
        print(seed,result)
    (ROOT/"reports/conditional-results.json").write_text(json.dumps(report,indent=2)+"\n")
    if opts.install and selection["qualified"]:
        path=ROOT/"runs/pair-conditional.pt"
        tmp=path.with_suffix(".tmp")
        torch.save(model,tmp)
        tmp.replace(path)
        print("Installed",VERSION)


if __name__=="__main__":
    main()
