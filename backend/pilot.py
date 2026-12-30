"""Local Windows study deployment. Never changes host settings or removes data."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import urllib.request

from backend.host_memory import wait_for_capacity
from backend.lens_key import crypt

ROOT=Path(__file__).resolve().parent.parent
PROJECT="dripscript-pilot"
KEY=ROOT/"data/pilot.dpapi"
PORT="18765"
WEIGHTS=("runs/probes.pt","runs/garment-parser.pt","runs/pair-conditional.pt","runs/pair.pt",
         "runs/logos/weights/best.pt","runs/logos_extra/weights/best.pt","runs/fashion.pt",
         "data/outfit-demo/items.json","data/clip.safetensors","data/u2netp.onnx",
         "data/fashionclip/model.safetensors","data/qwen/SmolVLM-500M-Instruct-Q8_0.gguf",
         "data/qwen/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf","data/qwen/qwen2.5-0.5b-instruct-q4_k_m.gguf")

def credentials(create):
    if not KEY.exists():
        if not create:raise SystemExit("Run start first on this Windows account.")
        existing=subprocess.check_output(["docker","volume","ls","-q","--filter",
                       "label=com.docker.compose.project="+PROJECT],text=True)
        if existing.strip():raise SystemExit("Pilot volumes exist. Restore the original pilot.dpapi before starting.")
        KEY.parent.mkdir(exist_ok=True)
        data=json.dumps([secrets.token_hex(32),secrets.token_hex(32)]).encode()
        wrapped=crypt(data,True)
        if crypt(wrapped,False)!=data:raise RuntimeError("Credential protection failed.")
        with KEY.open("xb") as f:f.write(wrapped)
    return json.loads(crypt(KEY.read_bytes(),False))

def preflight():
    missing=[name for name in WEIGHTS if not (ROOT/name).is_file()]
    if missing:raise SystemExit("Missing local assets. See README.md.\n"+"\n".join(missing))
    demo=json.loads((ROOT/"data/outfit-demo/items.json").read_text())
    if len(demo)!=10 or any(not (ROOT/"data/outfit-demo"/(r["id"]+".jpg")).is_file() for r in demo):
        raise SystemExit("Rebuild the ten sample items using python -m backend.make_demo.")

def run(action):
    if os.name!="nt":raise SystemExit("This launcher requires Windows and Docker Desktop.")
    if action in ("start","build"):preflight()
    if action=="build":
        pg,app=secrets.token_hex(32),secrets.token_hex(32)
    else:
        pg,app=credentials(action=="start")
    env=dict(os.environ,PG_PASSWORD=pg,APP_PASSWORD=app,DS_PORT=PORT,DS_WEB_MEMORY="2560m")
    def compose(*args,capture=False):
        cmd=["docker","compose","-p",PROJECT,"-f","compose.yaml","-f","compose.pilot.yaml",*args]
        return subprocess.run(cmd,cwd=ROOT,env=env,check=True,text=True,
                              stdout=subprocess.PIPE if capture else None).stdout
    if action=="build":return compose("build","web")
    if action=="stop":return compose("stop")
    if action=="status":return compose("ps")
    if action=="invite":
        if not os.isatty(1):raise SystemExit("Run interactively. Do not redirect invitations to logs.")
        return compose("exec","-T","web","python","-c","from backend import accounts; print(accounts.issue_invite())")
    if compose("ps","-q","--status","running",capture=True).strip():
        raise SystemExit("Pilot already running or partially started. Check status before restarting.")
    wait_for_capacity()
    try:
        compose("up","--wait","--wait-timeout","150","--no-build")
        wait_for_capacity(2600,0)
        expected="127.0.0.1:"+PORT
        if compose("port","web","8765",capture=True).strip()!=expected:
            raise SystemExit("Unexpected bind address.")
        url="http://"+expected+"/"
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url,timeout=10) as page:
            if b'data-pilot="1"' not in page.read():
                raise SystemExit("Wrong image. Build the pilot before starting.")
    except BaseException:
        compose("stop")
        raise
    print("Invite-only pilot running at",url)
    print("Run python -m backend.pilot invite in a private terminal to issue a one-use code.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["build","start","invite","status","stop"])
    run(parser.parse_args().action)
