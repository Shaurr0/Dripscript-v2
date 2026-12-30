"""Exercise display derivatives and locked swaps in two isolated, disposable accounts."""
import io
import secrets
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend import wardrobe as w
from backend import accounts
from backend import vault


def check_rescan(alice, bob, owner):
    """Exact crop, three predictions, one saved item and a private correction."""
    photo = Image.new("RGB",(122,114),"grey")
    def draft(part, kind):
        return dict(region=photo, part=part, predicted=dict(Type=kind,Color="Grey",Brand="Unknown"),
                    evidence={"Product":dict(label="Footwear",accepted=True)} if part=="Item" else {},
                    alternatives={}, menus={}, hex="#808080")
    def save(row, labels):
        key = secrets.token_urlsafe(20)
        w.draft_pools[owner][key] = (time.monotonic(),row)
        response = alice.post("/api/drafts/"+key,json=labels)
        response.raise_for_status()
        return response.json()["id"]

    old = draft("Bottom","Shorts")
    item = save(old,dict(old["predicted"],Color="White",Brand="Local brand"))
    new = draft("Item","Sneakers")
    with patch("backend.brand_scan.detect",return_value={}):
        labels, _, retained = w.suggest_brand(new)
        assert labels == dict(Type="Sneakers",Color="White",Brand="Local brand")
        assert set(retained)=={"Color","Brand"}
        with w.accounts.auth_db() as db:
            other = db.execute("SELECT id FROM users WHERE name=?",("bob",)).fetchone()[0]
        ctx = accounts.USER.set(other)
        try:
            clean, _, retained = w.suggest_brand(draft("Item","Sneakers"))
            assert not retained and clean["Color"]=="Grey" and clean["Brand"]=="Unknown"
        finally:
            accounts.USER.reset(ctx)
    assert save(new,labels)==item
    saved, = alice.get("/api/items").json()
    assert saved["part"]=="Item" and saved["slot"]=="Shoes"
    assert saved["predicted"]["Type"]=="Sneakers" and "firstScan" not in saved
    assert saved["evidence"]["Product"]["label"]=="Footwear"
    assert not bob.get("/api/items").json()
    updated = draft("Item","Shoes")
    assert save(updated,dict(labels,Type="Loafers"))==item
    with w.database() as db:
        meta, = db.execute("SELECT prediction FROM reviews WHERE id=?",(item,)).fetchone()
        prediction = vault.unpack("prediction",item,meta)
        assert prediction["firstScan"]["predicted"]["Type"]=="Shorts"
        assert "firstScan" not in prediction["firstScan"]
    with patch("backend.brand_scan.detect",return_value={}):
        labels,_,retained = w.suggest_brand(draft("Item","Boots"))
        assert labels["Type"]=="Loafers" and "Type" in retained
    assert alice.put("/api/items/"+item+"/archive").is_success
    assert alice.delete("/api/items/"+item).is_success
    print("Private rescans, retained edits and original evidence passed")


def run():
    if w.storage.DSN or w.storage.REDIS:
        raise RuntimeError("Requires disposable local storage")
    alice,bob=TestClient(w.app),TestClient(w.app)
    for client,name in ((alice,"alice"),(bob,"bob")):
        assert client.post("/auth/register",json=dict(name=name,password=secrets.token_hex(16))).is_success
    with accounts.auth_db() as db:
        uid=db.execute("SELECT id FROM users WHERE name=?",("alice",)).fetchone()[0]
    ctx=accounts.USER.set(uid)
    try:
        check_rescan(alice,bob,uid)
        keys=[]
        for i,kind in enumerate(("Shirt","Jeans","Sneakers","Sweatshirt","Chinos","Loafers")):
            part=("Top","Bottom","Item")[i%3]
            labels={"Color":"Blue","Type":kind}
            photo=Image.new("RGB",(80,100),(i,5,60))
            record=dict(region=photo,part=part,predicted=labels,alternatives={},hex="#00053c")
            raw,digest=w.feedback.encoded(record)
            mask=photo.convert("RGBA")
            mask.putalpha(0)
            mask.paste((i,5,60,255),(10,15,70,85))
            w.cutouts.attach([record],photo,mask,None)
            key=secrets.token_hex(16)
            w.draft_pools[uid][key]=(time.monotonic(),record)
            url=f"/api/drafts/{key}"
            assert bob.get(url+"/image?display=true").status_code==404
            preview=alice.get(url+"/image?display=true").content
            assert Image.open(io.BytesIO(preview)).size==(60,70)
            item=alice.post(url+"?display=true",json=labels).json()
            assert item["id"]==digest
            keys.append(digest)
            path=f"/api/items/{digest}/image"
            assert alice.get(path).content==raw
            assert alice.get(path+"?display=true").content==preview
            assert bob.get(path+"?display=true").status_code==404
        with w.database() as db:
            assert all(bytes(row[0]).startswith(vault.MAGIC) for row in db.execute("SELECT png FROM cutouts"))
        for index in range(3):
            body=dict(ids=keys[:3],index=index,ai=False)
            assert bob.post("/api/outfits/swap",json=body).status_code==404
            response=alice.post("/api/outfits/swap",json=body).json()
            expected=keys[:3]
            expected[index]=keys[index+3]
            assert [r["ids"] for r in response["outfits"]]==[expected],response
        assert alice.post("/api/outfits/swap",json=dict(ids=keys[:2],index=1,ai=False)).json()["outfits"][0]["ids"]==[keys[0],keys[4]]
        assert alice.put("/api/items/"+keys[0]+"/archive").is_success
        assert alice.post("/api/outfits/swap",json=body).status_code==404
        assert alice.delete("/api/items/"+keys[0]).is_success
        assert alice.get("/api/items/"+keys[0]+"/image?display=true").status_code==404
        print("Private cutouts, original image integrity, deletion and single-slot swaps passed")
    finally:
        accounts.USER.reset(ctx)
        w.draft_pools.pop(uid,None)


if __name__=="__main__":
    with TemporaryDirectory() as tmp,patch.object(accounts,"HOME",Path(tmp)):
        run()
