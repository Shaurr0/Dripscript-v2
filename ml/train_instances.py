"""Local YOLO11s-seg experiment. Never installs the checkpoint automatically."""
import argparse
import os
from pathlib import Path
from backend import host_memory

ROOT=Path(__file__).resolve().parent.parent
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/"data/yolo-config"),YOLO_OFFLINE="true",
                  YOLO_AUTOINSTALL="false",OMP_NUM_THREADS="3",MKL_NUM_THREADS="3")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--full",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--batch",type=int,default=6)
    ap.add_argument("--epochs",type=int)
    args=ap.parse_args()
    name="instances-full" if args.full else "instances-pilot"
    dataset=ROOT/"data/fashionpedia"/("yolo-0-0" if args.full else "yolo-2048-256")/"dataset.yaml"
    if not dataset.exists():
        raise SystemExit("Prepare the corresponding Fashionpedia split first.")
    host_memory.wait_for_capacity(5500,120)
    from ultralytics import YOLO
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("Expected CUDA")
    run=ROOT/"runs"/name
    last=run/"weights/last.pt"
    if last.exists() and not args.resume:
        raise SystemExit("Existing run. Use --resume or archive before starting again.")
    if args.resume and args.full and last.with_name("resume.pt").exists():
        last=last.with_name("resume.pt")
    initial=ROOT/"data/yolo11s-seg.pt"
    if args.full:
        from functools import partial
        from ultralytics.models.yolo.detect import train as detection
        detection.build_dataloader=partial(detection.build_dataloader,pin_memory=False)
        first=last.with_name("first-epoch.pt")
        if first.exists() and not last.exists():
            initial=first
            print("Warm start from partial weights. Optimizer and first epoch restart.",flush=True)
    model=YOLO(last if args.resume else initial)
    def progress(trainer):
        print("epoch",trainer.epoch+1,"peak VRAM MiB",torch.cuda.max_memory_reserved()//1048576,flush=True)
    model.add_callback("on_train_epoch_end",progress)
    if args.full:
        import shutil
        import time
        import gc
        batch_index=0
        def guard(trainer):
            if os.name!="nt":
                return
            if host_memory.headroom()<768:
                gc.collect()
                torch.cuda.empty_cache()
                while host_memory.headroom()<1200:
                    print("Waiting for system memory",host_memory.headroom(),"MiB free",flush=True)
                    time.sleep(10)
        model.add_callback("on_train_batch_start",guard)
        model.add_callback("on_train_epoch_end",guard)
        def heartbeat(trainer):
            nonlocal batch_index
            batch_index+=1
            total=len(trainer.train_loader)
            if batch_index%200==0:
                gc.collect()
            if trainer.epoch==0 and (batch_index==100 or batch_index%1000==0):
                guard(trainer)
                tmp=first.with_suffix(".tmp")
                torch.save({"model":trainer.ema.ema,"epoch":-1,"partial_batch":batch_index},tmp)
                tmp.replace(first)
                print("First epoch weights saved at batch",batch_index,flush=True)
            if batch_index in (1,10) or batch_index%100==0 or batch_index==total:
                print(time.strftime("%Y-%m-%d %H:%M:%S"),"epoch",trainer.epoch+1,
                      "batch",batch_index,"of",total,"optimizer steps",trainer.ema.updates,
                      "GPU",torch.cuda.get_device_name(0),"free commit MiB",host_memory.headroom() if os.name=="nt" else "n/a",flush=True)
            if batch_index==total:
                batch_index=0
        def backup(trainer):
            target=trainer.last.with_name("resume.pt")
            tmp=target.with_suffix(".tmp")
            shutil.copyfile(trainer.last,tmp)
            tmp.replace(target)
            print("Resume checkpoint saved at epoch",trainer.epoch+1,flush=True)
        model.add_callback("on_train_batch_end",heartbeat)
        model.add_callback("on_model_save",backup)
    if args.resume:
        model.train(resume=True,device=0,workers=0)
        return
    model.train(data=str(dataset),epochs=args.epochs or (50 if args.full else 5),
                batch=args.batch,imgsz=640 if args.full else 512,device=0,workers=0,
                cache=False,amp=True,project=str(ROOT/"runs"),name=name,exist_ok=True,
                plots=False,seed=195,freeze=0 if args.full else 10,verbose=False,
                optimizer="AdamW",lr0=.001,warmup_epochs=1.,patience=12,
                mosaic=0.0 if args.full else .35,close_mosaic=1 if not args.full else 0,save=True)


if __name__=="__main__":
    main()

