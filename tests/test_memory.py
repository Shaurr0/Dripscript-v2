"""End-to-end memory and ranking tests using synthetic clothes and no external models."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import secrets
from fastapi.testclient import TestClient
from PIL import Image
from backend import wardrobe as w
from backend import accounts
from backend import feedback
from backend import preferences
from backend import stylist


def exercise():
    alice,bob=TestClient(w.app),TestClient(w.app)
    creds={"name":"alice","password":secrets.token_hex(16)}
    alice.post("/auth/register",json=creds).raise_for_status()
    bob.post("/auth/register",json={"name":"bob","password":secrets.token_hex(16)}).raise_for_status()
    with accounts.auth_db() as auth:
        uid=auth.execute("SELECT id FROM users WHERE name='alice'").fetchone()[0]
    ctx=accounts.USER.set(uid)
    try:
        for part,kind,color in [("Top","T-shirt","Red"),("Top","T-shirt","Black"),
                                ("Top","Hoodie","Blue"),("Bottom","Shorts","White"),
                                ("Bottom","Jeans","Navy"),("Bottom","Chinos","Grey")]:
            labels={"Type":kind,"Color":color}
            feedback.save(dict(region=Image.new("RGB",(50,50),color),predicted=labels,
                               part=part,alternatives={},hex=""),labels,w.database)
        def suggest(**kwargs):
            response=alice.post("/api/outfits",json=dict(rotate=True,ai=False,**kwargs))
            response.raise_for_status()
            return response.json()
        suggest()
        assert alice.get("/api/memory").json()=={"enabled":False}
        profile=dict(prefer="Black",avoid="shorts",weather="Hot",occasion="Office")
        alice.put("/api/memory",json=profile).raise_for_status()
        first=suggest()
        assert first["weather"]=="hot" and first["excluded"]==["shorts"]
        top=first["outfits"][0]
        assert top["items"][0]["labels"]["Color"]=="Black"
        assert not any(r["labels"]["Type"]=="Shorts" for o in first["outfits"] for r in o["items"])
        assert all(any(d["title"]==k for d in top["breakdown"]) for k in ("Saved preferences","Occasion","Weather"))
        second=suggest()
        assert second["outfits"][0]["ids"]!=top["ids"]
        assert suggest(weather="Cold")["weather"]=="cold"
        assert suggest(prompt="winter dinner")["weather"]=="cold"
        alice.post("/api/outfits/vote",json=dict(ids=top["ids"],value=1)).raise_for_status()
        assert any(d["title"]=="Rating history" for o in suggest()["outfits"] for d in o["breakdown"])
        alice.post("/api/logout").raise_for_status()
        alice.post("/auth/login",json=creds).raise_for_status()
        assert alice.get("/api/memory").json()["profile"]==profile
        assert bob.get("/api/memory").json()==alice.get("/api/memory?demo=true").json()=={"enabled":False}
        assert bob.get("/api/items").json()==[]
        seen=[]
        def model(system,data,actions=None):
            seen.append(data.copy())
            if actions:return "rank" if "rank" in actions else "answer"
            return f"[{next(iter(data['items']))}] A suggestion"
        original=stylist.ask
        with patch.object(w.stylist,"ask") as ask, patch.object(stylist,"profile",return_value="full"):
            # Patch only the route dependency and retain the actual tool loop.
            ask.side_effect=lambda req,rows,retrieve,recommend,state,**tools:original(req,rows,
                lambda text,items:items,lambda brief:recommend(brief.model_copy(update={"ai":False})),model,state)
            for question in ["What can I wear for dinner, no jeans?","Another one instead"]:
                r=alice.post("/api/stylist",json={"question":question})
                r.raise_for_status()
                assert r.json()["generated"] and "jeans" in r.json()["excluded"]
        assert "previous_question" in seen[-1]
        assert len(alice.get("/api/memory").json()["turns"])==2
        assert bob.get("/api/memory").json()=={"enabled":False}
        with w.database() as db:
            stale=preferences.read(db,False)
        alice.delete("/api/memory").raise_for_status()
        with w.database() as db:
            preferences.remember(db,False,stale,turn={"question":"late answer"})
            assert preferences.read(db,False) is None
        assert suggest()["ratings"]==1
        alice.put("/api/memory",json=profile).raise_for_status()
        with w.database() as db:
            for i in range(14):
                preferences.remember(db,False,preferences.read(db,False),turn={"question":str(i)})
        assert len(alice.get("/api/memory").json()["turns"])==12
        path="/api/items/"+top["ids"][0]
        alice.put(path+"/archive").raise_for_status()
        alice.delete(path).raise_for_status()
        assert alice.get("/api/memory").json()["turns"]==[]
        alice.delete("/api/memory?votes=true").raise_for_status()
        assert suggest()["ratings"]==0
        print("Memory, exclusions, follow-ups, account isolation, rotation and deletion passed")
    finally:
        accounts.USER.reset(ctx)


if __name__=="__main__":
    if (w.storage.DSN or w.storage.REDIS) and os.getenv("DS_CI_DISPOSABLE")!="yes":
        raise RuntimeError("Use only disposable storage")
    with TemporaryDirectory() as folder, patch.object(accounts,"HOME",Path(folder)):
        exercise()
