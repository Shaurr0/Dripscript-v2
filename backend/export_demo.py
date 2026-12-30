"""Export only public demo labels and scores for a browser-only walkthrough."""
from pathlib import Path
import json
from unittest.mock import patch
from backend import outfits
from backend import accounts
from backend import wardrobe

def export():
    catalog=wardrobe.catalog(True)
    assert len(catalog)==10 and all(row["id"].startswith("demo-") for row in catalog)
    ids=[r["id"] for r in catalog]
    names=[" ".join(r["labels"][k] for k in ("Color","Type")) for r in catalog]
    ranks={}
    evaluate=outfits.evaluate
    for brief in ("College","Office","Dinner","Gym"):
        scores=[]
        def collect(*args):
            result=evaluate(*args)
            scores.append(dict(items=[ids.index(i) for i in result["ids"]],score=result["score"],
                               reasons=[[d["title"],d["points"],d["max"],d["reason"]] for d in result["breakdown"]]))
            return result
        with patch.object(outfits,"evaluate",collect):
            report=outfits.recommend(outfits.Request(prompt=brief,demo=True,ai=True),
                                     wardrobe.catalog(True),{},wardrobe.outfit_photo)
        assert len(scores)==32 and report["ai"]
        ranks[brief]=sorted(scores,key=lambda r:-r["score"])
    return dict(names=names,ranks=ranks)

if __name__=="__main__":
    import sys
    accounts.USER.set("public-demo")
    Path(sys.argv[1]).write_text("const catalog="+json.dumps(export(),ensure_ascii=True)+";\n",encoding="utf8")
