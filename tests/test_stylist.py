import os
if os.getenv('DS_POSTGRES') or os.getenv('DS_REDIS'):
    raise RuntimeError('Run this test without external storage configured')
from backend import accounts
accounts.USER.set('owner')
from backend import wardrobe as w
from backend.stylist import Question,ask,usable_answer
from backend.local_vlm import profile
assert not usable_answer("[1] - [2] - [1] - [2] "*6,{1,2})
assert not usable_answer("[4] Navy jeans",{1,2})
assert usable_answer("[2] Navy jeans",{1,2})
q=Question(question="Compare two outfits, no shorts",demo=True)
def retrieve(text,rows):
    assert all(r["labels"]["Type"]!="Shorts" for r in rows)
    return rows[:3]
def rank(req):
    req.ai=False
    return w.outfits(req)
def fake(system,data,actions=None):
    return "compare" if actions else "Invalid reference [999]"
import tempfile
from pathlib import Path
from unittest.mock import patch
with tempfile.TemporaryDirectory() as tmp, patch.object(w.feedback,"DB",Path(tmp)/"empty.sqlite"), patch.dict(os.environ,DS_MODEL_PROFILE="full"):
    a=ask(q,w.catalog(True),retrieve,rank,fake)
assert not a["generated"] and len(a["looks"])==2 and "999" not in a["answer"]
assert not ask(q,[],retrieve,rank,fake)["sources"]
print("Fallback, filtering and comparison passed")

if __name__=="__main__":
    import sys
    if "--live" in sys.argv:
        from fastapi.testclient import TestClient
        with tempfile.TemporaryDirectory() as tmp, patch.object(accounts,"HOME",Path(tmp)):
            client=TestClient(w.app)
            user=dict(name="stylist-test",password=w.secrets.token_hex(16))
            client.post("/auth/register",json=user).raise_for_status()
            answer=client.post("/api/stylist",json=q.model_dump())
            answer.raise_for_status()
            result=answer.json()
            assert any(step["tool"]=="Stylist router" for step in result["trace"])
            if profile()=="compact":
                assert not result["generated"] and "Look 2 pairs" in result["answer"]
            assert result["sources"] and all(r["id"].startswith("demo-") and
                r["labels"]["Type"]!="Shorts" for r in result["sources"])
            assert result["looks"],"Expected the outfit ranker to run"
            assert client.post("/api/stylist",json=dict(question=q.question)).json()["sources"]==[]
            print("Local stylist and demo separation passed")
            from tests.test_docker import preferences_test
            bob=TestClient(w.app)
            bob.post("/auth/register",json=dict(name="second-stylist",password=w.secrets.token_hex(16))).raise_for_status()
            def api(path,method="GET",**kwargs):
                response=client.request(method,"/api/"+path,**kwargs)
                response.raise_for_status()
                return response.json()
            preferences_test(api,client,bob,"")

