"""Read-only local training monitor with an optional, temporary Windows power request."""
import ctypes as c
from pathlib import Path
import re
import time
import tkinter as tk
from tkinter import ttk

RUNS=Path(__file__).resolve().parent.parent/"runs"
K=c.WinDLL("kernel32",use_last_error=True)
K.OpenProcess.restype=c.c_void_p
K.CloseHandle.argtypes=[c.c_void_p]
K.GetExitCodeProcess.argtypes=[c.c_void_p,c.POINTER(c.c_ulong)]


def alive(pid):
    handle=K.OpenProcess(0x1000,False,pid)
    if not handle:
        return False if c.get_last_error()==87 else None
    try:
        code=c.c_ulong()
        return code.value==259 if K.GetExitCodeProcess(handle,c.byref(code)) else None
    finally:
        K.CloseHandle(handle)


def plugged():
    status=(c.c_ubyte*12)()
    return bool(K.GetSystemPowerStatus(c.byref(status)) and status[0]==1)


def read():
    status=(RUNS/"full-status.txt").read_text().strip()
    job=re.search(r"(training|evaluation) running, PID (\d+)",status)
    path=RUNS/"full-training.log"
    with path.open("rb") as f:
        f.seek(max(0,f.seek(0,2)-131072))
        log=f.read().decode("utf8","replace")
    samples=re.findall(r"(\d+)/(\d+)\s+[\d.]+G[^\r\n]*?%\s+[^\r\n]*?(\d+)/(\d+)\s",log)
    ticks=re.findall(r"epoch (\d+) batch (\d+) of (\d+) optimizer steps (\d+)",log)
    saved=re.findall(r"Resume checkpoint saved at epoch (\d+)",log)
    file=RUNS/"instances-full/weights/resume.pt"
    if file.exists():
        stamp=time.strftime("%H:%M:%S",time.localtime(file.stat().st_mtime))
        checkpoint="Saved at "+stamp
        csv=RUNS/"instances-full/results.csv"
        if csv.exists() and csv.stat().st_mtime<=file.stat().st_mtime:
            epoch=csv.read_text().strip().splitlines()[-1].split(",")[0]
            if epoch.isdigit():
                checkpoint=f"Epoch {epoch} saved at {stamp}"
        elif saved:
            checkpoint=f"Epoch {saved[-1]} saved at {stamp}"
    elif file.with_name("first-epoch.pt").exists():
        stamp=time.strftime("%H:%M:%S",time.localtime(file.with_name("first-epoch.pt").stat().st_mtime))
        checkpoint=f"Weights saved {stamp} (epoch 1 restarts)"
    else:
        checkpoint="Waiting for first completed epoch"
    age=max(0,int(time.time()-path.stat().st_mtime))
    active=False
    state=status[21:] or status
    if job:
        live=alive(int(job[2]))
        active=live is True
        state=job[1].title()+"   /   PID "+job[2]
        if live is False:
            state="Process stopped"
        elif live is None:
            state="Unable to verify process"
        elif log.strip().splitlines() and "Waiting for system memory" in log.strip().splitlines()[-1]:
            state="Waiting for free system memory"
        elif age>150 and job[1]=="training":
            state="Process open, no recent log activity"
    heading="Waiting for batches"
    detail=""
    percent=0
    if samples:
        epoch,total,batch,count=map(int,samples[-1])
        percent=100*batch/count
        heading=f"Epoch {epoch} of {total}    /    {percent:.1f}%"
        detail=f"Batch {batch:,} of {count:,}"
    if ticks:
        detail+=f"    /    {int(ticks[-1][3]):,} optimizer steps at last report"
    return state,heading,detail,percent,checkpoint,age,active


def main():
    root=tk.Tk()
    root.title("DripScript   /   Training monitor")
    root.resizable(False,False)
    bg,ink="#faf0de","#400f20"
    root.configure(bg=bg,padx=24,pady=20)
    def label(size,bold=False):
        obj=tk.Label(root,bg=bg,fg=ink,font=("Segoe UI",size,"bold" if bold else "normal"),anchor="w")
        obj.pack(fill="x",pady=3)
        return obj
    label(10,True).config(text="DRIPSCRIPT     /     YOLO11s-seg     /     RTX 4060")
    state=label(11)
    heading=label(20,True)
    bar=ttk.Progressbar(root,length=490,maximum=100)
    bar.pack(fill="x",pady=8)
    detail=label(10)
    saved=label(11,True)
    age=label(10)
    wanted=tk.BooleanVar(value=False)
    tk.Checkbutton(root,text="Keep awake while plugged in and training",variable=wanted,
                   font=("Segoe UI",11,"bold"),bg=bg,fg=ink,activebackground=bg,
                   command=lambda:update(False)).pack(anchor="w",pady=(14,0))
    power=label(10)
    label(10).config(text="Keep the lid open. Closing this monitor leaves training running.")
    def update(schedule=True):
        allow=False
        try:
            s,h,d,p,cp,a,running=read()
            state.config(text=s)
            heading.config(text=h)
            detail.config(text=d)
            bar["value"]=p
            saved.config(text="Checkpoint    /    "+cp)
            age.config(text=f"Training log updated {a}s ago    /    Refreshes every 5s")
            allow=wanted.get() and running and plugged()
        except (OSError,ValueError,IndexError):
            state.config(text="Waiting for training logs")
        ok=K.SetThreadExecutionState(0x80000001 if allow else 0x80000000)
        msg="Idle sleep blocked. Screen may turn off." if allow and ok else "Windows sleep settings apply."
        power.config(text=msg)
        if schedule:
            root.after(5000,update)
    update()
    try:
        root.mainloop()
    finally:
        K.SetThreadExecutionState(0x80000000)


if __name__=="__main__":
    main()

