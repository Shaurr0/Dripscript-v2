import os
if os.getenv('DS_POSTGRES') or os.getenv('DS_REDIS'):
    raise RuntimeError('Run this test without external storage configured')
from backend import accounts
accounts.USER.set('owner')
from pathlib import Path
import tempfile
from backend import wardrobe as w
from backend.outfits import Request, Vote, parse, excludes


def checks(ai=False):
    original=w.feedback.DB
    try:
        with tempfile.TemporaryDirectory() as d:
            w.feedback.DB=Path(d)/"test.sqlite"
            assert w.outfits(Request())["missing"]==["Top","Bottom"]
            req=Request(demo=True,ai=ai,prompt="casual dinner, preferably black, no jeans")
            result=w.outfits(req)
            assert result["considered"]==16, result["considered"]
            print("Best",result["outfits"][0]["score"],flush=True)
            for look in result["outfits"]:
                assert look["items"][1]["labels"]["Type"]!="Jeans"
                assert abs(look["score"]-sum(d["points"] for d in look["breakdown"]))<.06
            rows=w.catalog(True)
            groups=[[r["id"] for r in rows if r["part"]==s] for s in ("Top","Bottom","Shoes")]
            import itertools
            for n,ids in enumerate(itertools.islice(itertools.product(*groups),12)):
                w.vote(Vote(ids=ids,value=1 if n%2 else -1,demo=True))
            result=w.outfits(req)
            assert result["ratings"]==12 and result["learned"]==ai
            w.vote(Vote(ids=ids,value=0,demo=True))
            assert w.outfits(Request(demo=True,ai=False))["ratings"]==11
            assert w.outfits(Request())["ratings"]==0
            assert w.outfits(Request(demo=True,prompt="no pants, no shorts",ai=False))["missing"]==["Bottom"]
            print("Passed")
    finally:
        w.feedback.DB=original


if __name__=="__main__":
    import sys
    checks("--ai" in sys.argv)
