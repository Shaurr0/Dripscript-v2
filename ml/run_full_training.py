"""Run the full training job and its count audit sequentially on the same GPU."""
from pathlib import Path
import argparse
import json
import os
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
RUNS=ROOT/"runs"
STATE=RUNS/"full-status.txt"


def status(message):
    text=f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n"
    print(text,end="",flush=True)
    STATE.write_text(text)


def check_split():
    source=ROOT/"data/fashionpedia"
    dataset=source/"yolo-0-0"
    rows=json.loads((source/"instances_attributes_val2020.json").read_bytes())["images"]
    random.Random(195).shuffle(rows)
    holdout={str(r["id"]) for r in rows[256:512]}
    val={str(r["id"]) for r in rows}-holdout
    for name,n in (("train",45623),("val",902)):
        photos={p.stem for p in (dataset/"images"/name).glob("*.jpg")}
        labels={p.stem for p in (dataset/"labels"/name).glob("*.txt")}
        if len(photos)!=n or photos!=labels or photos&holdout or (name=="val" and photos!=val):
            raise ValueError(f"Check {name} images and labels")
        if name=="train" and photos&val:
            raise ValueError("Train/validation overlap")
    print("Verified 45623 training, 902 validation, 256 held out",flush=True)


def execute(name,args):
    with (RUNS/f"full-{name}.log").open("ab") as log:
        process=subprocess.Popen([sys.executable,"-u",*args],cwd=ROOT,
                                 stdout=log,stderr=subprocess.STDOUT)
        status(f"{name} running, PID {process.pid}")
        code=process.wait()
    if code:
        raise RuntimeError(f"{name} exited with code {code}, see full-{name}.log")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    os.environ["PYTHONUTF8"]="1"
    try:
        status("Checking full training split")
        check_split()
        execute("training",["-m","ml.train_instances","--full","--batch","2"]+(["--resume"] if args.resume else []))
        execute("evaluation",["-m","ml.evaluate_instances","--full"])
        status("Training and evaluation complete")
    except Exception as exc:
        status(f"Stopped. {exc}")
        raise

