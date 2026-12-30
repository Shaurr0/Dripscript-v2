"""Disposable two-account integration test. Never reads real user data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from PIL import Image
from backend import wardrobe as w
from backend import accounts as a
from backend import feedback
import time, secrets


def test_isolation():
    original=(a.HOME,feedback.DB,a.setup_secret)
    with TemporaryDirectory() as temp:
        if (w.storage.DSN or w.storage.REDIS) and w.os.getenv("DS_CI_DISPOSABLE")!="yes":
            raise RuntimeError("Only run against disposable services")
        a.HOME=Path(temp)
        feedback.DB=a.HOME/"reviews.sqlite3"
        try:
            run()
        finally:
            a.HOME,feedback.DB,a.setup_secret=original
            w.draft_pools.clear()
            a.limits.clear()


def run():
    owner,other,anon=[TestClient(w.app) for _ in range(3)]
    def credentials(name):
        return dict(name=name,password=secrets.token_hex(16))
    alice,bob=credentials("alice"),credentials("bob")
    rec=dict(region=Image.new("RGB",(90,80),"red"),part="Top",predicted=dict(Type="T-shirt",Color="Red"),alternatives={},hex="#FF0000")
    ctx=a.USER.set("owner")
    feedback.save(rec,rec["predicted"],w.database)
    a.USER.reset(ctx)
    token=a.owner_setup().split("=")[1]
    assert other.post("/auth/register",json=bob).status_code==200
    assert other.get("/api/items").json()==[]
    assert anon.get("/api/items").status_code==401
    assert anon.post("/auth/setup",json=dict(alice,setup="wrong")).status_code==403
    assert owner.post("/auth/setup",json=dict(alice,setup=token)).status_code==200
    assert anon.get("/health").json()=={"ok":True}
    assert anon.get("/api/ready").status_code==401
    assert owner.get("/api/ready").json()["ready"]
    tab=a.digest("tab:"+owner.cookies[a.COOKIE])
    page=owner.get("/")
    assert tab in page.text and owner.cookies[a.COOKIE] not in page.text
    assert page.headers["Cache-Control"]=="no-store"
    assert other.put("/api/memory",headers={"X-Wardrobe-Session":tab},json={}).status_code==401
    assert other.get("/api/memory").json()=={"enabled":False}
    assert owner.get("/api/items",headers={"X-Wardrobe-Session":tab}).status_code==200
    item=owner.get("/api/items").json()[0]
    path="/api/items/"+item["id"]
    assert owner.get(path+"/image").status_code==200
    assert other.get(path+"/image").status_code==404
    assert other.put(path,json=item["labels"]).status_code==404
    assert other.put(path+"/usage",json={"wears":8}).status_code==404
    assert other.put(path+"/archive").status_code==404
    assert other.post(path+"/inspect/logo").status_code==404
    assert other.post(path+"/lens?consent=true").status_code==403
    assert other.delete(path).status_code==409
    assert other.post("/api/stylist",json={"question":"all my clothes"}).json()["sources"]==[]
    assert other.post("/api/intelligence",json={"mode":"stats"}).json()["cards"]==[]
    assert other.get("/api/search?q=red").json()==[]
    assert other.post("/api/outfits/vote",json=dict(ids=[item["id"],"fake"],value=1)).status_code==404
    from unittest.mock import patch
    with patch.object(w,"compute_scan",side_effect=lambda *args:dict(identity=a.uid())):
        job=owner.post("/api/jobs/scan",files={"photo":("img.jpg",b"mock")}).json()["job"]
        assert w.scanqueue.process(w.compute_scan)
        assert other.get("/api/jobs/"+job).status_code==404
        assert owner.get("/api/jobs/"+job).json()["result"]["identity"]=="owner"
    w.draft_pools["owner"]["preview"]=(time.monotonic(),rec)
    assert owner.get("/api/drafts/preview/image").status_code==200
    assert other.get("/api/drafts/preview/image").status_code==404
    assert other.post("/api/drafts/preview",json=rec["predicted"]).status_code==404
    assert other.post("/api/intelligence",json={"mode":"buy","draft":"preview"}).status_code==404
    ctx=a.USER.set("owner")
    with w.database() as db:
        db.execute("INSERT INTO inspiration VALUES(?,?,?)",("ref",b"photo",b"embedding"))
    a.USER.reset(ctx)
    assert other.get("/api/inspiration/ref").status_code==404
    other.delete("/api/inspiration/ref")
    assert owner.get("/api/inspiration/ref").content==b"photo"
    assert other.post("/api/logout",headers={"Origin":"https://example.org"}).status_code==403
    # Identical images can belong to two users without sharing corrections.
    with a.auth_db() as db:
        uid=db.execute("SELECT id FROM users WHERE name='bob'").fetchone()[0]
    w.draft_pools[uid]["other"]=(time.monotonic(),rec)
    assert other.post("/api/drafts/other",json=dict(Type="shirt",Color="Blue")).status_code==200
    assert other.get("/api/items").json()[0]["labels"]["Color"]=="Blue"
    assert owner.get("/api/items").json()[0]["labels"]["Color"]=="Red"
    start=time.monotonic()
    for _ in range(30):
        assert owner.get("/api/items").status_code==200
    print("30 list requests, mean ms",round((time.monotonic()-start)*1000/30,2))
    old=owner.cookies.get(a.COOKIE)
    assert owner.post("/api/logout").status_code==200
    assert anon.get(path+"/image",headers={"cookie":a.COOKIE+"="+old}).status_code==401
    assert owner.post("/auth/login",json=alice).status_code==200
    assert owner.get(path+"/image").status_code==200
    assert anon.post("/auth/login",json=alice).status_code==200
    assert owner.get("/api/me").json()["sessions"]==2
    def change(action, **kwargs):
        return owner.post("/api/security",json=dict(action=action,current=alice["password"],**kwargs))
    assert change("revoke").status_code==200
    assert anon.get(path+"/image").status_code==401
    assert other.get("/api/me").json()["name"]=="bob"
    assert owner.post("/api/security",json=dict(action="code",current=bob["password"])).status_code==403
    expired=change("code").json()["code"]
    code=change("code").json()["code"]
    assert code!=expired
    new=credentials("alice")
    assert anon.post("/auth/recover",json=dict(new,code=expired)).status_code==401
    assert anon.post("/auth/recover",json=dict(bob,code=code)).status_code==401
    assert anon.post("/auth/recover",json=dict(new,code=code)).status_code==200
    assert anon.get(path+"/image").status_code==200
    assert owner.get(path+"/image").status_code==401
    assert owner.post("/auth/recover",json=dict(alice,code=code)).status_code==401
    assert owner.post("/auth/login",json=alice).status_code==401
    assert owner.post("/auth/login",json=new).status_code==200
    alice=new
    assert change("password",new_password=alice["password"]).status_code==422
    replacement=credentials("alice")
    assert change("password",new_password=replacement["password"]).status_code==200
    assert owner.get(path+"/image").status_code==401
    assert anon.get(path+"/image").status_code==401
    assert owner.post("/auth/login",json=replacement).status_code==200
    assert owner.get(path+"/image").status_code==200
    assert other.get("/api/items").json()[0]["labels"]["Color"]=="Blue"
    assert owner.put(path+"/archive").status_code==200
    assert owner.delete(path).status_code==200
    assert owner.get(path+"/image").status_code==404
    assert other.get(path+"/image").status_code==200
    print("Two-account isolation passed")


if __name__=="__main__":test_isolation()
