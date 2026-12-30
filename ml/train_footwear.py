"""Extend the ATR parser with footwear. No wardrobe data or network calls."""
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from backend.garment_net import Parser, VERSION
from ml.prepare_parsing import SHOE_CACHE, ROOT, FOLDER
from ml import train_parsing as base

OUT = ROOT/"runs/parser-footwear.pt"
REPORT = ROOT/"reports/footwear-results.json"
EPOCHS = 5


@torch.inference_mode()
def evaluate(model, data, ids):
    model.eval()
    cm = torch.zeros(25,device="cuda",dtype=torch.long)
    counts = torch.zeros(5,device="cuda",dtype=torch.long)
    thresholds = torch.tensor([.012,.012,.012,.003],device="cuda")
    def present(mask):
        return torch.stack([(mask==c).float().mean((1,2)) for c in range(1,5)],1)>=thresholds
    for x,y in base.batches(data,ids,False):
        p=model(x).argmax(1)
        cm += torch.bincount((5*y+p).flatten(),minlength=25)
        t,r=present(y),present(p)
        counts+=torch.stack([(t.sum(1)==r.sum(1)).sum(),(t==r).all(1).sum(),
                             t[:,3].sum(),r[:,3].sum(),(t[:,3]&r[:,3]).sum()])
    m=cm.view(5,5).cpu()
    iou=(m.diag()/(m.sum(0)+m.sum(1)-m.diag()).clamp_min(1)).tolist()
    n,exact,actual,predicted,tp=counts.tolist()
    return dict(images=len(ids),iou=iou,original_miou=sum(iou[1:4])/3,
                count_accuracy=n/len(ids),set_accuracy=exact/len(ids),
                shoe_actual=actual,shoe_predicted=predicted,shoe_hits=tp,
                precision=tp/max(predicted,1),recall=tp/max(actual,1))


def train():
    start=time.monotonic()
    torch.manual_seed(195)
    torch.set_num_threads(3)
    base.BATCH=32
    rng=np.random.default_rng(195)
    data=np.load(SHOE_CACHE,mmap_mode="r")
    split=np.load(FOLDER/"split-v1.npy")
    train_ids,val,test=[np.flatnonzero(x) for x in (split>=2,split==1,split==0)]
    state=torch.load(ROOT/"runs/garment-parser.pt",map_location="cpu",weights_only=True)
    assert state["version"]==VERSION
    old=Parser()
    old.load_state_dict(state["weights"])
    old.cuda().to(memory_format=torch.channels_last)
    ref=evaluate(old,data,val)
    print("Baseline",ref,flush=True)
    model=Parser(classes=5)
    with torch.no_grad():
        for k,v in model.state_dict().items():
            src=state["weights"][k]
            if src.shape==v.shape:
                v.copy_(src)
            else:
                v[:4].copy_(src)
                v[4].copy_(src[0])
        model.fuse[-1].bias[4]-=2.
    model.cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=.00012),
                           dict(params=model.maps.parameters(),lr=.00045),
                           dict(params=model.fuse.parameters(),lr=.00085)],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00004)
    scaler=torch.amp.GradScaler("cuda")
    weights=torch.tensor([.45,1.,1.,1.4,2.],device="cuda")
    report=dict(train=len(train_ids),validation_baseline=ref,history=[])
    best=-1
    for epoch in range(1,EPOCHS+1):
        model.train()
        for step,(x,y) in enumerate(base.batches(data,rng.permutation(train_ids),True)):
            x=base.camera(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits=model(x)
            pred=logits.float()
            probs=pred.softmax(1)
            dice=[]
            for c in range(1,5):
                mask=y==c
                score=probs[:,c]
                dice.append((2*(score*mask).sum()+1)/(mask.sum()+score.sum()+1))
            loss=F.cross_entropy(pred,y,weight=weights)+.5*(1-torch.stack(dice).mean())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if step%150==0:
                print(epoch,step,round(float(loss.detach()),4),round(time.monotonic()-start),"s",flush=True)
        sched.step()
        row=evaluate(model,data,val)
        report["history"].append(row)
        print("Validation",epoch,row,flush=True)
        score=row["original_miou"]+row["iou"][4]+row["set_accuracy"]
        if score>best:
            best=score
            report["epoch"]=epoch
            tmp=OUT.with_suffix(".tmp")
            torch.save(dict(version=VERSION+"-shoes",weights=model.state_dict(),epoch=epoch),tmp)
            tmp.replace(OUT)
        REPORT.write_text(json.dumps(report,indent=2))
    model.load_state_dict(torch.load(OUT,map_location="cpu",weights_only=True)["weights"])
    report["test_baseline"]=evaluate(old,data,test)
    report["test"]=evaluate(model,data,test)
    report["seconds"]=round(time.monotonic()-start)
    REPORT.write_text(json.dumps(report,indent=2)+"\n")
    print("Test",report["test_baseline"],report["test"],report["seconds"])


if __name__=="__main__":
    train()
