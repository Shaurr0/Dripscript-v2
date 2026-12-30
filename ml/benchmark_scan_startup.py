"""Compare real queue results across fresh desktop processes using sample photos."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend import wardrobe as app


def digest(data):
    return hashlib.sha256(data).hexdigest()


def measure(client, path):
    photo = path.read_bytes()
    start = time.monotonic()
    job = client.post("/api/jobs/scan", files={"photo":(path.name,photo)},
                      data={"mode":"Auto"}).raise_for_status().json()["job"]
    while time.monotonic() - start < 120:
        time.sleep(.1)
        reply = client.get("/api/jobs/"+job).raise_for_status().json()
        if reply["state"] == "done":
            break
    else:
        raise RuntimeError("Timed out waiting for scanner")
    elapsed = time.monotonic() - start
    output = []
    for item in reply["result"]["items"]:
        url = item.pop("image")
        item.pop("id")
        images = [digest(client.get(url+q).raise_for_status().content) for q in ("","?display=true")]
        output.append(digest(json.dumps([item,images],sort_keys=True).encode()))
    print(f"{elapsed:.2f}s", *output,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--delay", type=float, default=0, help="Seconds after registration before uploading")
    args = parser.parse_args()
    if (app.storage.DSN or app.storage.REDIS or app.accounts.PILOT or os.getenv("DS_ML_LOCK")
            or os.getenv("DS_EXTERNAL_SCANNER") == "1"):
        raise RuntimeError("Use the standalone desktop environment")
    os.environ["DS_PRELOAD_SCANNER"] = "1" if args.preload else "0"
    with tempfile.TemporaryDirectory() as tmp, patch.object(app.accounts,"HOME",Path(tmp)), TestClient(app.app) as c:
        c.post("/auth/register",json=dict(name="scanbench",password=secrets.token_hex(16))).raise_for_status()
        time.sleep(args.delay)
        for path in args.images:
            measure(c,path)


if __name__=="__main__":
    main()
