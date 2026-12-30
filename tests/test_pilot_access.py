"""Invitation and resource limits. Uses throwaway local accounts only."""
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

if os.getenv("DS_POSTGRES") or os.getenv("DS_REDIS"):
    raise RuntimeError("Remove external storage settings for this test.")
if __name__=="__main__":os.environ["DS_PILOT"]="1"
from fastapi.testclient import TestClient
from backend import accounts
from backend import wardrobe

def run():
    def body():
        return dict(name=secrets.token_hex(5),password=secrets.token_hex(14))
    def register(data):
        return TestClient(wardrobe.app).post("/auth/register",json=data).status_code
    assert accounts.owner_setup()==""
    client=TestClient(wardrobe.app)
    assert 'data-pilot="1"' in client.get("/").text
    assert client.post("/auth/setup",json=body()).status_code==403
    assert register(body())==403
    key=accounts.issue_invite()
    with accounts.auth_db() as db:
        assert db.execute("SELECT digest FROM invites").fetchone()[0]==accounts.digest(key)
        db.execute("UPDATE invites SET expires=0")
    assert register(dict(body(),code=key))==403
    key=accounts.issue_invite()
    first=dict(body(),code=key)
    assert client.post("/auth/register",json=first).status_code==200
    assert register(dict(body(),code=key))==403
    another=accounts.issue_invite()
    assert register(dict(first,code=another))==409
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(register,[dict(body(),code=another) for _ in range(2)]))==[200,403]
    assert client.get("/openapi.json").status_code==404
    assert client.post("/api/scan",files={"photo":b"example"}).status_code==403
    with wardrobe.upload_slots,wardrobe.upload_slots:
        assert client.post("/api/jobs/scan",files={"photo":b"sample"}).status_code==429
    assert client.post("/api/logout").status_code==200
    assert client.post("/auth/login",json=dict(name=first["name"],password=first["password"])).status_code==200
    print("Pilot registration, expiry, replay, concurrent redemption and upload bounds passed")

if __name__=="__main__":
    with TemporaryDirectory() as directory,patch.object(accounts,"HOME",Path(directory)):
        run()
