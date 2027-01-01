"""Integration check with a temporary account store and an unsaved crop."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
import secrets
import time
from backend import wardrobe as w
from backend import outfits


def check():
    assert not w.storage.DSN and not w.storage.REDIS
    with TemporaryDirectory() as home, patch.object(w.accounts,"HOME",Path(home)):
        a,b=TestClient(w.app),TestClient(w.app)
        for user in (a,b):
            user.post("/auth/register",json=dict(name="user"+secrets.token_hex(4),password=secrets.token_hex(16))).raise_for_status()
        with w.accounts.auth_db() as db:
            owner=db.execute("SELECT id FROM users ORDER BY rowid LIMIT 1").fetchone()[0]
        token=w.accounts.USER.set(owner)
        try:
            for i,(kind,part,color) in enumerate([("Shirt","Top","Blue"),("Jeans","Bottom","Grey"),
                    ("Chinos","Bottom","Black"),("Sneakers","Item","White"),("Boots","Item","Black")]):
                labels=dict(Type=kind,Color=color)
                record=dict(region=Image.new("RGB",(64,80),(30*i,40,50)),predicted=labels,part=part,alternatives={},hex="")
                if not i:
                    w.draft_pools[owner]["test"]=(time.monotonic(),record)
                    q=dict(key="test",draft=True,labels=labels,question="what goes with this?")
                    continue
                w.feedback.save(record,labels,w.database)
            url="/api/stylist/piece"
            assert b.post(url,json=q).status_code==404
            for prompt in ("what goes with this?","swap shoes","why these pieces?","for dinner, no jeans"):
                q["question"]=prompt
                response=a.post(url,json=q)
                response.raise_for_status()
                r=response.json()
                print(prompt,r["answer"])
                ids=[x["id"] for x in r["items"]]
                assert len(ids)==3 and ids[0]=="draft-test"
                if prompt=="swap shoes":
                    assert ids[:2]==q["previous"][:2] and ids[2]!=q["previous"][2]
                if "no jeans" in prompt:assert r["items"][1]["labels"]["Type"]=="Chinos"
                q.update(context=r["context"],previous=ids)
            def once(question):
                return a.post(url,json=dict(q,question=question,context="",previous=[])).json()
            assert once("anything but jeans")["items"][1]["labels"]["Type"]=="Chinos"
            switched=a.post(url,json=dict(q,question="for a wedding",context="gym",previous=[])).json()
            assert switched["context"]=="for a wedding" and switched["items"][1]["labels"]["Type"]=="Chinos"
            assert once("does this go with my red dress?")["answer"]==outfits.NO_DRESSES
            assert len(a.get("/api/items").json())==4
        finally:
            w.draft_pools.pop(owner,None)
            w.accounts.USER.reset(token)


if __name__=="__main__":
    check()
