"""Integration test for a disposable local Compose stack with the real sample and ML assets."""
import argparse
import json
import math
import statistics
import threading
import os
from pathlib import Path
import secrets
import subprocess
import time

import requests
from backend.host_memory import headroom,wait_for_capacity

ROOT=Path(__file__).resolve().parent.parent


def summarize(times):
    return dict(n=len(times),median_ms=round(statistics.median(times),2),
                p95_ms=round(sorted(times)[math.ceil(.95*len(times))-1],2))


def endpoint(compose):
    address=compose("port","web","8765",capture=True).strip()
    assert address.startswith("127.0.0.1:")
    return "http://"+address


def outfit_fixture():
    """Public validation fixture with two clearly visible annotated garments."""
    from PIL import Image
    import io
    import numpy as np
    folder=ROOT/"data/atr"
    samples=np.load(folder/"rgb-mask-v1.npy",mmap_mode="r")
    for i in np.flatnonzero(np.load(folder/"split-v1.npy")==1):
        y=samples[i,:,:,3]
        if (y==1).mean()>.12 and (y==2).mean()>.12 and not (y==3).any():
            out=io.BytesIO()
            Image.fromarray(samples[i,:,:,:3]).save(out,"PNG")
            return out.getvalue()
    raise RuntimeError("Missing two-garment fixture")


def preferences_test(api,alice,bob,root):
    timeout={"timeout":20} if root else {}
    catalog=json.loads((ROOT/"data/outfit-demo/items.json").read_text())
    tops,bottoms,shoes=([r["id"] for r in catalog if r["part"]==part] for part in ("Top","Bottom","Shoes"))
    for i,top in enumerate(tops):
        for bottom in bottoms[:3]:
            api("outfits/vote","POST",json=dict(demo=True,ids=[top,bottom,shoes[0]],value=1 if i<2 else -1))
    personal=api("outfits","POST",json=dict(demo=True,unrated_only=True))
    assert personal["learned"] and personal["ratings"]==12 and personal["taste"]["groups"]
    assert api("outfits","POST",json=dict(ai=False))["ratings"]==0
    trial=api("outfits/compare","POST",json=dict(demo=True))
    assert len(trial["looks"])==2
    pick=dict(token=trial["token"],demo=True,choice="tie")
    assert bob.post(root+"/api/outfits/choose",json=pick,**timeout).status_code==404
    outcome=api("outfits/choose","POST",json=pick)
    assert outcome["totals"]["tie"]==1
    assert alice.post(root+"/api/outfits/choose",json=pick,**timeout).status_code==404
    count=api("stylist","POST",json=dict(demo=True,question="How many blue jeans do I own?"))
    assert len(count["sources"])==1 and count["action"]=="count"
    api("memory?demo=true","PUT",json={"avoid":"shorts"})
    initial=api("stylist","POST",json=dict(demo=True,question="What should I wear with my black jeans?"))
    assert initial["sources"][1]["labels"]["Color"]=="Black"
    change=api("stylist","POST",json=dict(demo=True,question="Keep the top and swap the jeans"))
    assert change["sources"][0]["id"]==initial["sources"][0]["id"]
    assert change["sources"][1]["id"]!=initial["sources"][1]["id"]
    assert all(r["labels"]["Type"]!="Shorts" for r in change["sources"])
    assert bob.get(root+"/api/memory?demo=true",**timeout).json()=={"enabled":False}
    print("Learned taste, isolated blind comparison and scoped inventory passed",flush=True)


def check(compose,storage_only=False,report=None,outfit=False,taste_only=False,pilot=False):
    root=endpoint(compose)
    alice,bob=requests.Session(),requests.Session()
    for client in (alice,bob):
        client.trust_env=False
        body=dict(name="test-"+secrets.token_hex(6),password=secrets.token_urlsafe(24))
        if pilot:
            assert client.post(root+"/auth/register",json=body,timeout=10).status_code==403
            body["code"]=compose("exec","-T","web","python","-c",
                                  "from backend import accounts;print(accounts.issue_invite())",capture=True).strip()
        response=client.post(root+"/auth/register",json=body,timeout=20)
        response.raise_for_status()
        if pilot:
            body["name"]="again-"+secrets.token_hex(4)
            assert requests.post(root+"/auth/register",json=body,timeout=10).status_code==403
        assert client.get(root+"/api/ready",timeout=15).json()==dict(
            ready=True,storage="postgres",cache="online")
    assert "My wardrobe" in alice.get(root+"/",timeout=10).text
    print("Authenticated web, PostgreSQL and Redis ready",flush=True)

    def api(path,method="GET",**kwargs):
        response=alice.request(method,root+"/api/"+path,timeout=280,**kwargs)
        response.raise_for_status()
        return response.json()

    def private(path):
        assert bob.get(root+path,timeout=10).status_code==404
        assert requests.get(root+path,timeout=10).status_code==401

    if taste_only:
        preferences_test(api,alice,bob,root)
        return

    started=time.perf_counter()
    with (ROOT/"runs/sample.jpg").open("rb") as photo:
        job=api("jobs/scan","POST",files={"photo":photo},data={"mode":"Top"})["job"]
    private("/api/jobs/"+job)
    for _ in range(160):
        result=api("jobs/"+job)
        if result["state"]=="done":break
        time.sleep(2)
    else:raise TimeoutError("Background scanner did not finish")
    draft=result["result"]["items"][0]
    if report is not None:
        report["single_seconds"]["scan_including_poll"]=round(time.perf_counter()-started,2)
    assert draft["evidence"]["Category"] and "unavailable" not in draft["brand_note"].lower()
    private(draft["image"])
    assert alice.get(root+draft["image"],timeout=10).content.startswith(b"\xff\xd8")
    assert api("drafts/"+draft["id"],"POST",json=draft["labels"])["total"]==1
    saved=api("items")[0]
    private(saved["image"])
    image=alice.get(root+saved["image"],timeout=15).content
    assert image.startswith(b"\x89PNG")
    assert bob.get(root+"/api/items",timeout=10).json()==[]
    print("Scanner, logo check, private preview and encrypted save passed",flush=True)
    compose("stop","web","scanner")
    compose("up","--no-build","--wait","--wait-timeout","150")
    # Docker can allocate a different host port after stop/start with DS_PORT=0.
    root=endpoint(compose)
    assert alice.get(root+"/health",timeout=15).json()["ok"]
    assert alice.get(root+saved["image"],timeout=15).content==image
    private(saved["image"])
    assert bob.get(root+"/api/items",timeout=10).json()==[]
    print("Restart, decryption and two-account access checks passed",flush=True)
    if storage_only:return
    def timed(name,*args,**kwargs):
        start=time.perf_counter()
        result=api(*args,**kwargs)
        if report is not None:
            report["single_seconds"][name]=round(time.perf_counter()-start,2)
        return result
    if report is not None:
        for name,call in [
            ("list_one",lambda:api("items")),
            ("rules_demo",lambda:api("outfits","POST",json={"demo":True,"ai":False})),
        ]:
            samples=[]
            for i in range(33):
                start=time.perf_counter()
                response=call()
                ms=1000*(time.perf_counter()-start)
                if name=="rules_demo":
                    assert response["outfits"]
                    report["combinations"]=response["considered"]
                else:assert len(response)==1
                if i>=3:samples.append(ms)
            report[name]=summarize(samples)
        print("API benchmarks complete",flush=True)
    # One eligible garment takes the label-only shortcut. Add a second real
    # image so this test exercises CLIP and both scoped cache entries.
    other=next(r for r in json.loads((ROOT/"data/outfit-demo/items.json").read_text())
               if r["part"]=="Bottom" and r["labels"]["Color"]=="Blue")
    with (ROOT/"data/outfit-demo"/(other["id"]+".jpg")).open("rb") as photo:
        job=api("jobs/scan","POST",files={"photo":photo},data={"mode":"Bottom"})["job"]
    for _ in range(160):
        result=api("jobs/"+job)
        if result["state"]=="done":break
        time.sleep(2)
    else:raise TimeoutError("Second scan did not complete")
    bottom=result["result"]["items"][0]
    assert api("drafts/"+bottom["id"],"POST",json=bottom["labels"])["total"]==2
    results=timed("semantic_search","search?q=black+shirt")
    assert len(results)==2 and saved["id"] in {r["id"] for r in results}
    keys=compose("exec","-T","cache","redis-cli","dbsize",capture=True)
    assert int(keys)>=2
    print("Semantic search populated the cache",flush=True)
    detail="items/"+saved["id"]+"/inspect/"
    assert timed("fashionclip",detail+"fashion","POST")["categories"]
    print("FashionCLIP passed",flush=True)
    caption=timed("caption",detail+"describe","POST")
    assert caption["description"].strip()
    if report is not None:report["caption_model"]=caption["model"]
    print(caption["model"],caption["description"],flush=True)
    answer=timed("stylist","stylist","POST",json={"question":"Compare two outfits, no shorts","demo":True})
    print(answer["answer"],flush=True)
    assert len(answer["looks"])==2 and answer["sources"]
    assert any(step["tool"]=="Stylist router" for step in answer["trace"])
    if caption["model"]=="SmolVLM":
        assert not answer["generated"]
        for n,look in enumerate(answer["looks"],1):
            assert f"Look {n} pairs" in answer["answer"]
            for i in look["items"]:
                assert f"[{i}]" in answer["answer"]
                assert answer["sources"][i-1]["labels"]["Type"] in answer["answer"]
    assert all(row["labels"]["Type"]!="Shorts" for row in answer["sources"])
    print("Local stylist and outfit ranking passed",flush=True)
    preferences_test(api,alice,bob,root)
    if outfit:
        key=api("jobs/scan","POST",files={"photo":("public.png",outfit_fixture(),"image/png")},
                data={"mode":"Outfit"})["job"]
        private("/api/jobs/"+key)
        for _ in range(150):
            job=api("jobs/"+key)
            if job["state"]=="done":break
            time.sleep(2)
        else:raise TimeoutError("Outfit scan did not complete")
        pieces=job["result"]["items"]
        assert [p["part"] for p in pieces]==["Top","Bottom"]
        for p in pieces:
            assert p["evidence"]["Segmentation"]["accepted"]
            private(p["image"])
        assert len(api("items"))==2
        print("Two-garment parsing and private previews passed",flush=True)
    # Reproduce the original failure by invoking Compose after the heavy sequence.
    compose("restart","web","scanner")
    compose("up","--no-build","--wait","--wait-timeout","150")
    root=endpoint(compose)
    assert alice.get(root+saved["image"],timeout=15).content==image
    private(saved["image"])
    print("Post-inference restart and ownership passed",flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true",help="Use invitation-only Compose and compact inference")
    parser.add_argument("--storage-only",action="store_true",help="Stop after the real scan and restart checks")
    parser.add_argument("--outfit",action="store_true",help="Include a public ATR outfit and verify learned masks")
    parser.add_argument("--benchmark",action="store_true",help="Write local benchmark results after successful cleanup")
    parser.add_argument("--taste-only",action="store_true",help="Only exercise demo ranking, blind comparisons and the stylist")
    args=parser.parse_args()
    if args.taste_only and (args.benchmark or args.outfit or args.storage_only):
        parser.error("--taste-only is a standalone mode")
    if (args.benchmark or args.outfit) and args.storage_only:parser.error("These checks require the full stack")
    if not __debug__:raise SystemExit("Run with Python assertions enabled")
    wait_for_capacity(seconds=300 if args.pilot else 0)
    project="dsverify"+secrets.token_hex(8)
    env=dict(os.environ,PG_PASSWORD=secrets.token_hex(24),APP_PASSWORD=secrets.token_hex(24),DS_PORT="0")
    extra=["-f","compose.pilot.yaml"] if args.pilot else []
    def compose(*args,capture=False):
        for attempt in range(3):
            result=subprocess.run(["docker","compose","-p",project,"-f","compose.yaml",*extra,*args],
                                  cwd=ROOT,env=env,stdout=subprocess.PIPE if capture else None,text=True)
            if result.returncode!=125 or attempt==2:
                result.check_returncode()
                return result.stdout
            time.sleep(5)

    if not args.taste_only and not (ROOT/"runs/sample.jpg").is_file():raise RuntimeError("Sample image required")
    report=dict(single_seconds={},warmups=3,concurrency=1) if args.benchmark else None
    stop=threading.Event()
    samples=[]
    if args.benchmark and os.name=="nt":
        def sample():
            while not stop.wait(.5):samples.append(headroom())
        samples.append(headroom())
        threading.Thread(target=sample,daemon=True).start()
    try:
        compose("up","--no-build","--wait","--wait-timeout","150")
        if os.name=="nt" and headroom()<2600:
            raise SystemExit("Low commit headroom after Compose startup. Stopping before inference.")
        check(compose,args.storage_only,report,args.outfit,args.taste_only,args.pilot)
    except Exception:
        compose("logs","--tail","20","web","scanner")
        raise
    finally:
        # Only remove the named volumes of this randomly named test project.
        compose("down","--volumes")
        stop.set()
    if report is not None:
        if samples:
            report["windows_commit_headroom_mib"]=dict(initial=samples[0],minimum=min(samples),samples=len(samples))
        name="pilot-backend-results.json" if args.pilot else "api-results.json"
        (ROOT/"reports"/name).write_text(json.dumps(report,indent=2)+"\n")
        print(report)


if __name__=="__main__":main()
