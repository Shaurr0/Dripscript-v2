import os
if os.getenv('DS_POSTGRES') or os.getenv('DS_REDIS'):
    raise RuntimeError('Run this test without external storage configured')
import tempfile
from pathlib import Path
from unittest.mock import patch
from backend import wardrobe as w
from fastapi.testclient import TestClient

def test_lens():
    old=w.feedback.DB
    home=w.accounts.HOME
    ctx=w.accounts.USER.set('owner')
    with tempfile.TemporaryDirectory() as temp, patch("backend.lens.load_key",return_value="dummy-secret"), patch("backend.lens.requests.post") as post,patch("backend.lens.requests.get") as get:
        try:
            w.feedback.DB=Path(temp)/"mock.db"
            with w.database() as db:
                db.execute("INSERT INTO reviews(id,png,prediction,labels) VALUES(?,?,?,?)",("sample",(w.ROOT/"runs/sample.jpg").read_bytes(),"{}","{}"))
            post.return_value.json.return_value={"image_id":"sample-id"}
            get.return_value.json.return_value={"search_metadata":{"status":"Success"},"visual_matches":[{"link":"https://example.org/tee","title":"Tee"},{"link":"javascript:alert(1)"}]}
            w.accounts.HOME=Path(temp)
            client=TestClient(w.app)
            client.post('/auth/setup',json=dict(name='testowner',password=w.secrets.token_hex(16),setup=w.accounts.owner_setup()[7:])).raise_for_status()
            url="/api/items/sample/lens?consent="
            assert client.post(url+"false").status_code==403
            assert not post.called
            r=client.post(url+"true")
            assert r.status_code==200 and len(r.json()["matches"])==1 and "dummy-secret" not in r.text
            assert client.post(url+"true").json()["cached"]
            assert post.call_count==get.call_count==1
            assert get.call_args.kwargs["params"]["image_id"]=="sample-id"
            with w.database() as db:
                db.execute("DELETE FROM lens_cache")
                db.execute("UPDATE lens_count SET used=50")
            assert client.post(url+"true").status_code==429 and post.call_count==1
        finally:
            w.feedback.DB=old
            w.accounts.HOME=home
            w.accounts.USER.reset(ctx)

if __name__=="__main__":
    test_lens()
    print("Mock Lens checks passed")
