import os
if os.getenv('DS_POSTGRES') or os.getenv('DS_REDIS'):
    raise RuntimeError('Run this test without external storage configured')
from backend import accounts
accounts.USER.set('owner')
import tempfile
from pathlib import Path
from backend import wardrobe as w
from backend import intelligence as i
weights={"a":100,"b":200,"c":350}
edges=[dict(ids=["a","c"],score=95),dict(ids=["a","b"],score=70)]
assert not i.pack(edges,weights,2,299)["looks"]
assert i.pack(edges,weights,1,500)["grams"]==300
assert i.pack(edges,weights,2,650)["grams"]==650
with tempfile.TemporaryDirectory() as tmp:
    accounts.HOME=Path(tmp)
    w.feedback.DB=Path(tmp)/"temporary.db"
    record=dict(region=w.Image.new("RGB",(60,60)),part="Top",hex="#000000",predicted={"Type":"Shirt","Color":"Black"},alternatives={})
    w.feedback.save(record,record["predicted"])
    key=w.items()[0]["id"]
    for count in [0,4]:
        w.save_usage(key,i.Usage(price=1000,wears=count))
        card=w.intelligence(i.Plan(mode="stats"))["cards"][0]
        assert card["estimated"] and card["costPerWear"]==(250 if count else None)
    assert not w.intelligence(i.Plan(mode="pack"))["pack"]["looks"]
print("Planner checks passed")
