"""Fine-tune a MobileNet pyramid on ATR. Select only on validation clothing mIoU."""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from backend.garment_net import Parser, VERSION
from ml.prepare_parsing import CACHE, FOLDER, ROOT

BATCH = 64
EPOCHS = 10
CANDIDATE = ROOT/"runs"/"parser-candidate.pt"
ROBUST = ROOT/"runs"/"parser-robust.pt"


def camera(x):
    """Random low exposure, sensor noise, downsampling and white balance."""
    n=len(x)
    def draw(channels=1):
        return torch.rand(n,channels,1,1,device=x.device)
    low=F.interpolate(F.avg_pool2d(x,3),size=x.shape[-2:],mode="bilinear",align_corners=False)
    x=torch.where(draw()<.2,low,x)
    exposure=torch.where(draw()<.35,.28+.48*draw(),1.)
    balance=torch.where(draw()<.25,.7+.55*draw(3),1.)
    noise=torch.randn_like(x)*(.012+.035*draw())
    return (x*exposure*balance+torch.where(draw()<.45,noise,0.)).clamp_(0,1)


def batches(data,indices,augment):
    for start in range(0,len(indices),BATCH):
        chunk = torch.from_numpy(data[indices[start:start+BATCH]]).cuda()
        if augment:
            flip = torch.rand(len(chunk),1,1,1,device="cuda") < .5
            chunk = torch.where(flip, chunk.flip(2), chunk)
        x = chunk[:,:,:,:3].permute(0,3,1,2).float()/255
        y = chunk[:,:,:,3].long()
        if augment:
            # Scale and translate both photo and mask with one transform per example.
            n = len(x)
            theta = torch.zeros(n,2,3,device="cuda")
            theta[:,0,0] = torch.empty(n,device="cuda").uniform_(.70,1.1)
            theta[:,1,1] = torch.empty(n,device="cuda").uniform_(.65,1.1)
            theta[:,:,2].uniform_(-.18,.18)
            grid = F.affine_grid(theta,x.shape,align_corners=False)
            x = F.grid_sample(x,grid,align_corners=False)
            y = F.grid_sample(y[:,None].float(),grid,mode="nearest",align_corners=False)[:,0].long()
            gain = torch.empty(n,1,1,1,device="cuda").uniform_(.7,1.3)
            tint = torch.empty(n,3,1,1,device="cuda").uniform_(-.08,.08)
            x = (x*gain+tint).clamp_(0,1)
        yield x.contiguous(memory_format=torch.channels_last),y


def loss_fn(logits,y):
    weights = logits.new_tensor([.45,1.,1.,1.4])
    ce = F.cross_entropy(logits,y,weight=weights)
    probs = logits.softmax(1)
    # Avoid materializing a full int64 one-hot mask.
    dice = []
    for i in (1,2,3):
        target = y==i
        score = probs[:,i]
        dice.append((2*(score*target).sum()+1)/(target.sum()+score.sum()+1))
    return ce+.5*(1-torch.stack(dice).mean())


@torch.inference_mode()
def validate(model,data,indices,stress=False):
    model.eval()
    counts = torch.zeros(16,device="cuda",dtype=torch.long)
    for x,y in batches(data,indices,False):
        if stress:
            x=(.4*x+.03*torch.randn_like(x)).clamp_(0,1)
        with torch.autocast("cuda"):
            pred = model(x).argmax(1)
        counts += torch.bincount((4*y+pred).flatten(),minlength=16)
    m = counts.reshape(4,4).cpu()
    iou = m.diag()/(m.sum(0)+m.sum(1)-m.diag()).clamp_min(1)
    return iou.tolist()


def train(robust=False):
    start = time.monotonic()
    torch.manual_seed(174)
    torch.set_num_threads(3)
    rng = np.random.default_rng(174)
    data = np.load(CACHE,mmap_mode="r")
    split = np.load(FOLDER/"split-v1.npy")
    train_ids,val_ids = np.flatnonzero(split>=2),np.flatnonzero(split==1)
    print("Training",len(train_ids),"validation",len(val_ids),"test reserved",int((split==0).sum()))
    model = Parser(ROOT/"data/mobile.pth").cuda().to(memory_format=torch.channels_last)
    target=ROBUST if robust else CANDIDATE
    epochs=5 if robust else EPOCHS
    if robust:
        model.load_state_dict(torch.load(CANDIDATE,weights_only=True,map_location="cpu")["weights"])
        clean=sum(validate(model,data,val_ids)[1:])/3
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(911)
            dark=sum(validate(model,data,val_ids,True)[1:])/3
        print("Reference",clean,dark)
    opt = torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=.0005),
                             dict(params=model.maps.parameters(),lr=.002),
                             dict(params=model.fuse.parameters(),lr=.002)],weight_decay=.01)
    if robust:
        for group in opt.param_groups:group["lr"]*=.22
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00003)
    scaler = torch.amp.GradScaler("cuda")
    best = -1.
    history = []
    CANDIDATE.parent.mkdir(exist_ok=True)
    for epoch in range(1,epochs+1):
        model.train()
        losses = []
        for step,(x,y) in enumerate(batches(data,rng.permutation(train_ids),True)):
            if robust:x=camera(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                pred = model(x)
            loss = loss_fn(pred.float(),y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach())
            if step%100==0:
                print(epoch,step,round(float(loss.detach()),4),round(time.monotonic()-start),"seconds")
        scheduler.step()
        iou = validate(model,data,val_ids)
        score = sum(iou[1:])/3
        row = dict(epoch=epoch,loss=float(torch.stack(losses).mean()),val_iou=iou,mean_clothing_iou=score)
        if robust:
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(911)
                stress=sum(validate(model,data,val_ids,True)[1:])/3
            row.update(base_clean=clean,base_dim=dark,dim_iou=stress)
            score=(score+stress)/2 if score>=clean-.005 and stress>=dark+.05 else -1
        history.append(row)
        print(row)
        if score>best:
            best = score
            tmp = target.with_suffix(".tmp")
            torch.save(dict(version=VERSION,epoch=epoch,weights=model.state_dict(),robust=robust),tmp)
            tmp.replace(target)
        log="parsing-robust-training.json" if robust else "parsing-training.json"
        (ROOT/"reports"/log).write_text(json.dumps(history,indent=2)+"\n")
    if best<0:raise SystemExit("No robust checkpoint qualified")
    print("Training seconds",round(time.monotonic()-start),"peak GPU MiB",torch.cuda.max_memory_allocated()//2**20)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--robust",action="store_true")
    train(args.parse_args().robust)
