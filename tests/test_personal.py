"""End-to-end synthetic wardrobes. No personal data, public assets or model downloads."""
import itertools
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from unittest.mock import patch
from datetime import datetime,timezone,timedelta
import json
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend import accounts, feedback, taste, vault
from backend import wardrobe as w
from backend import stylist, blind, outfits, conversation
from backend.retrieval import hybrid


class Vector(np.ndarray):
    def numpy(self):return np.asarray(self)


def embedding(key,read):
    return np.random.default_rng(int(key[:8],16)).normal(size=8).view(Vector)


def pair_scores(tops,bottoms,read):
    return {(a["id"],b["id"]):((int(a["id"][:4],16)+int(b["id"][:4],16))%73)/73
            for a in tops for b in bottoms}


def model_test():
    from ml.evaluate_language import evaluate
    routing=evaluate()
    assert routing["prompts"]>=48 and not routing["misses"],routing
    now=datetime(2026,9,1,tzinfo=timezone.utc)
    h=taste.History([("a","[]",1,now),("b","[]",-1,(now-timedelta(days=60)).replace(tzinfo=None).isoformat())],now)
    assert h.weights=={"a":1.,"b":.5} and taste.learner(h) is None
    f=json.dumps(["Top|Color|red"])
    records=[(str(i),f,1 if i<8 else -1,now-timedelta(days=300 if i<8 else 0)) for i in range(16)]
    assert taste.learner(taste.History(records,now))({"Top|Color|red"})<.45
    similar=taste.clusters([[1.,0.],[1.,.02],[0.,1.],[.02,1.]])
    assert similar[0]==similar[1] and similar[2]==similar[3] and similar[0]!=similar[2]
    assert not blind.candidates([(1,2,["a"]),(1,1,["b"])],[])
    def offline(*args):raise OSError("Weights unavailable")
    rows=[dict(id="a",labels={"Type":"Shirt"}),dict(id="b",labels={"Type":"T-shirt"})]
    result,method=hybrid("tee",rows,offline)
    assert method.startswith("Label fallback") and result[0]["id"]=="b"
    assert "score" not in rows[0]


def prompt_wording_test():
    """Company after "with" is scenery. Named clothes still bind. Other ways to say no still exclude."""
    rows=[dict(id=key,part=part,image="",labels=dict(Type=kind,Color=color)) for key,part,kind,color in (
        ("tee","Top","T-shirt","Black"),("shirt","Top","Shirt","White"),
        ("jeans","Bottom","Jeans","Blue"),("chinos","Bottom","Chinos","Beige"))]
    def suggest(prompt):
        report=outfits.recommend(outfits.Request(prompt=prompt,ai=False),rows,{},None)
        return report["missing"],{i for look in report["outfits"] for i in look["ids"]}
    everything={"tee","shirt","jeans","chinos"}
    for prompt in ("dinner with friends","date with my girlfriend","coffee with Priya and family",
                   "something with a casual vibe","wedding with a strict dress code","something with colours that suit me","what to wear with my friends","going with Priya to dinner","something to go with the weather",
                   "dinner with friends in blue jeans"):
        assert suggest(prompt)==([],everything),prompt
    for prompt in ("dinner with my blue jeans","dinner with friends, with my blue jeans",
                   "dinner with friends, must include my blue jeans","dinner with friends and my blue jeans"):
        assert suggest(prompt)==([],everything-{"chinos"}),prompt
    assert suggest("coffee with family, no jeans")==([],everything-{"jeans"})
    assert suggest("dinner with my pink jeans")[0]==["Bottom"]
    for prompt in ("what goes with my poncho","wear with my poncho","dinner with my red poncho","style my poncho",
                   "dinner with my poncho","dinner with friends and my scarves"):
        assert suggest(prompt)[0]==["specific garment"],prompt
    for prompt,banned in (("anything but jeans","jeans"),("Everything other than my blue jeans","jeans"),("nothing black","tee"),
                          ("dinner, anything but the white shirt","shirt"),("goes with anything but jeans","jeans")):
        assert suggest(prompt)==([],everything-{banned}),prompt
    for prompt in ("something that goes with everything","pairs well with anything","I have nothing to wear","nothing but black",
                   "anything but make it casual","how should I dress for dinner","dress for a wedding","for dinner dress me smart","black dress shoes",
                   "no dress","anything but a dress"):
        assert suggest(prompt)==([],everything),prompt
    assert outfits.parse(outfits.Request(prompt="nothing to wear to the office"))[3]==3
    for prompt in ("red dress for a party","wear my red dress","what goes with my summer dress","jumpsuit for brunch","which dresses suit me"):
        report=outfits.recommend(outfits.Request(prompt=prompt,ai=False),rows,{},None)
        assert report["message"]==outfits.NO_DRESSES and not report["outfits"],prompt


def occasion_test():
    """Gym, weddings and temperatures change the looks, including in follow-up questions."""
    rows=[dict(id=kind,part=part,image="",labels=dict(Type=kind,Color=color)) for part,kind,color in (
        ("Top","T-shirt","Black"),("Top","Shirt","White"),("Top","Hoodie","Grey"),
        ("Bottom","Jeans","Blue"),("Bottom","Shorts","Black"),("Bottom","Dress pants","Black"),
        ("Shoes","Sneakers","White"),("Shoes","Dress shoes","Black"))]
    garment={r["id"]:r for r in rows}
    def first(prompt):
        return outfits.recommend(outfits.Request(prompt=prompt,ai=False),rows,{},None)["outfits"][0]["ids"]
    for prompt in ("gym outfit","yoga with friends","going for a run"):
        top,bottom,shoes=first(prompt)
        assert top in ("T-shirt","Hoodie") and bottom=="Shorts" and shoes=="Sneakers",prompt
    for prompt in ("wedding","dinner at a wedding","black tie event"):
        assert first(prompt)==["Shirt","Dress pants","Dress shoes"],prompt
    assert first("35 degrees")[:2]==["T-shirt","Shorts"]
    assert first("5 degrees")[0]=="Hoodie" and first("5 degrees")[1]!="Shorts"
    assert first("office, 35 degrees")==first("office")==["Shirt","Dress pants","Dress shoes"]
    # A strong learned match for jeans must not beat the stated occasion or heat. With two bottoms it spans .12 to .88.
    for prompt,better,worse in (("gym, 5 degrees",("T-shirt","Shorts","Sneakers"),("T-shirt","Jeans","Sneakers")),
                                ("gym",("T-shirt","Shorts","Sneakers"),("T-shirt","Jeans","Sneakers")),
                                ("wedding",("Shirt","Dress pants","Dress shoes"),("Shirt","Jeans","Dress shoes")),
                                ("35 degrees",("T-shirt","Shorts","Sneakers"),("T-shirt","Jeans","Sneakers"))):
        _,_,weather,formal=outfits.parse(outfits.Request(prompt=prompt))
        good,bad=(outfits.evaluate([garment[k] for k in ids],prompt,weather,formal,{},{},None,{ids[:2]:score},{})["score"]
                  for ids,score in ((better,.5 if "35" in prompt else .12),(worse,.88)))
        assert good>bad,(prompt,good,bad)
    def climate(prompt,weather="Auto",state=None):
        return outfits.parse(outfits.Request(prompt=prompt,weather=weather),state)[2]
    for expected,prompts in dict(hot=("35 degrees","35°C","beach, 35° outside","30-35 degrees","35 c","95F","95 degrees","100 fahrenheit","a cold 35 degrees"),
                                 mild=("20 degrees","70 degrees","68°F","size 32 jeans","35 friends",""),
                                 cold=("5 degrees","-5°C","minus 35 degrees","41 f","12.5 degrees")).items():
        for prompt in prompts:assert climate(prompt)==expected,(prompt,expected)
    saved=dict(profile=dict(avoid="",occasion="Auto",weather="Hot"))
    assert climate("35 degrees","Cold")=="cold" and climate("","Auto",saved)=="hot" and climate("20 degrees","Auto",saved)=="mild"
    turn=dict(question="q",action="rank",context="",weather="Hot",occasion="wedding",looks=[dict(ids=["T-shirt","Jeans"])])
    def follow(question):
        return conversation.prepare(stylist.Question(question=question),dict(turns=[turn]))[0]
    for question,expected in (("Another one instead",("hot",3)),("What about 5 degrees?",("cold",3)),("Another one for the gym",("hot",0))):
        assert outfits.parse(follow(question))[2:]==expected,question
    saved_turn=conversation.snapshot(outfits.Request(prompt="dinner at a wedding"),dict(action="rank",sources=[],looks=[]))
    assert saved_turn["occasion"]=="wedding"


def run():
    alice,bob=TestClient(w.app),TestClient(w.app)
    for client in (alice,bob):
        client.post("/auth/register",json=dict(name="user"+secrets.token_hex(4),password=secrets.token_hex(16))).raise_for_status()
    with accounts.auth_db() as auth:
        user=auth.execute("SELECT id FROM users ORDER BY rowid LIMIT 1").fetchone()[0]
    ctx=accounts.USER.set(user)
    try:
        keys=[]
        for n,(part,kind,color) in enumerate([("Top","T-shirt","Black"),("Top","T-shirt","Blue"),
            ("Top","Shirt","White"),("Top","Hoodie","Grey"),("Top","Polo","Yellow"),("Top","Henley","Red"),
            ("Bottom","Jeans","Black"),("Bottom","Jeans","Blue"),("Bottom","Chinos","Grey"),
            ("Bottom","Shorts","Beige"),("Bottom","Trousers","Green"),("Bottom","Joggers","Red")]):
            labels=dict(Type=kind,Color=color,Brand="Orbit" if n==0 else "Unknown")
            record=dict(region=Image.new("RGB",(50,50),(n,20,55)),predicted=labels,part=part,alternatives={},hex="")
            _,key=feedback.encoded(record)
            keys.append(key)
            feedback.save(record,labels,w.database)
        def post(path,**data):
            r=alice.post("/api/"+path,json=data)
            r.raise_for_status()
            return r.json()
        def ask(q):
            return post("stylist",question=q)
        assert "message" in post("outfits/compare")
        assert post("outfits")["ratings"]==0
        assert not ask("How many black tees do I own?")["excluded"]
        assert len(ask("How many black tees do I own?")["sources"])==1
        assert "0 matching" in ask("How many pink jeans?")["answer"]
        assert "Orbit" in ask("What brand is my black tee?")["answer"]
        assert "available" in ask("Use [1] for an outfit")["answer"]
        assert "can't change" in ask("Please delete my jeans")["answer"]
        assert ask("What should I wear to dinner with friends?")["looks"]
        assert "specific garment" in ask("What goes with my poncho?")["answer"]
        for question in ("Can I wear my red dress to a party?","What goes with my red dress?"):
            assert ask(question)["answer"]==outfits.NO_DRESSES
        assert ask("Do I own a red dress?")["answer"]!=outfits.NO_DRESSES
        picky=ask("What should I wear, anything but jeans?")
        assert picky["looks"] and picky["excluded"]==["jeans"]
        assert all(s["labels"]["Type"]!="Jeans" for s in picky["sources"])
        found=alice.get("/api/search",params={"q":"anything but jeans"}).json()
        assert len(found)==10 and all(r["labels"]["Type"]!="Jeans" for r in found)
        alice.put("/api/memory",json={"avoid":"Shorts","weather":"Hot"}).raise_for_status()
        initial=ask("Compare two outfits with my black jeans for dinner, no hoodie")
        assert len(initial["looks"])==2 and initial["weather"]=="Hot"
        def ids(result):
            return [result["sources"][i-1]["id"] for i in result["looks"][0]["items"]]
        assert ids(initial)[1]==keys[6]
        assert all(s["id"] not in (keys[3],keys[9]) for s in initial["sources"])
        swap=ask("Keep the top and swap the jeans")
        assert ids(swap)[0]==ids(initial)[0] and ids(swap)[1]!=keys[6] and ids(swap)[1]!=keys[9]
        assert set(swap["excluded"])=={"shorts","hoodie"}
        why=ask("Why that outfit?")
        assert ids(why)==ids(swap) and "contributions" in why["answer"]
        again=ask("Another one instead")
        assert ids(again)!=ids(why)
        match=ask("Show me black jeans")
        assert len(match["sources"])==1
        assert ids(ask("What can I wear with [1]?"))[1]==keys[6]
        near=ask("Show me more like [1]")
        assert len(near["sources"])>1 and all(r["part"]=="Top" for r in near["sources"])
        assert "available" in ask("Use [99] for an outfit")["answer"]
        assert not ask("What goes with my beige shorts?")["looks"]
        assert not ask("Find pink jeans")["sources"]
        assert len(ask("How many black or blue jeans?")["sources"])==2
        assert len(ask("How many black tees?")["sources"])==1
        assert ask("How about blue?")["sources"][0]["id"]==keys[1]
        assert not ask("Do I own a MissingBrand shirt?")["sources"]
        assert not ask("How many blue jeans, no jeans?")["sources"]
        alice.put("/api/items/"+keys[0]+"/usage",json=dict(wears=5,price=500)).raise_for_status()
        cost=ask("What is the cost per wear of my black tee?")
        assert "100.00" in cost["answer"] and len(cost["sources"])==1
        assert not bob.post("/api/stylist",json={"question":"What was my cost per wear?"}).json()["sources"]
        assert alice.get("/api/memory?demo=true").json()=={"enabled":False}
        for i,j in itertools.product(range(6),range(6,8)):
            post("outfits/vote",ids=[keys[i],keys[j]],value=1 if i<3 else -1)
        result=post("outfits",unrated_only=True)
        assert result["learned"] and result["taste"]["ready"] and result["taste"]["groups"]
        with w.database() as db:
            assert all(raw.startswith("ds1:") for raw, in db.execute("SELECT features FROM ratings"))
        equal=post("outfits",favor_recent=False)
        assert any("equal weights" in d["reason"] for d in equal["outfits"][0]["breakdown"])
        assert all(not look["vote"] for look in result["outfits"])
        assert not post("outfits",personalize=False)["learned"]
        assert bob.post("/api/outfits",json={}).json()["ratings"]==0
        trial=post("outfits/compare")
        assert len(trial["looks"])==2 and "personal" not in trial and "score" not in str(trial["looks"])
        token=trial["token"]
        with w.database() as db:
            payload=db.execute("SELECT data FROM comparisons").fetchone()[0]
            assert payload.startswith("ds1:") and token not in payload
        pick=dict(token=token,choice="A")
        endpoint="/api/outfits/choose"
        assert bob.post(endpoint,json=pick).status_code==404
        assert alice.post(endpoint,json=dict(pick,demo=True)).status_code==404
        assert TestClient(w.app).post(endpoint,json=pick).status_code==401
        outcome=post("outfits/choose",**pick)
        assert outcome["totals"]["personal" if outcome["personal"]=="A" else "baseline"]==1
        assert alice.post(endpoint,json=pick).status_code==404
        assert post("outfits")["ratings"]==12
        trial=post("outfits/compare")
        with patch.object(blind.time,"time",return_value=10**10):
            with w.database() as db:
                try:blind.choose(db,blind.Pick(token=trial["token"],choice="tie"))
                except w.HTTPException as e:assert e.status_code==409
                else:raise AssertionError("Expired comparison counted")
        post("outfits/vote",ids=[keys[0],keys[6]],value=0)
        assert not post("outfits")["learned"]
        assert alice.post(endpoint,json=dict(token=trial["token"],choice="tie")).status_code==404
        alice.delete("/api/memory?votes=true").raise_for_status()
        assert post("outfits")["ratings"]==0
        with w.database() as db:assert not db.execute("SELECT * FROM comparisons").fetchone()
        print("Personalization, blind choices, tools, references, swaps, expiry, isolation and reset passed")
    finally:
        accounts.USER.reset(ctx)


if __name__=="__main__":
    if (w.storage.DSN or w.storage.REDIS) and os.getenv("DS_CI_DISPOSABLE")!="yes":
        raise RuntimeError("Use disposable storage")
    model_test()
    prompt_wording_test()
    occasion_test()
    with TemporaryDirectory() as directory, patch.object(accounts,"HOME",Path(directory)), \
         patch("backend.retrieval.visual",embedding),patch.object(w,"visual",embedding), \
         patch("backend.retrieval.ranked",lambda q,rows,read: [dict(r,score=.1) for r in rows]), \
         patch.object(w,"ranked",lambda q,rows,read: rows), patch.object(w.styling,"score_pairs",pair_scores), \
         patch.object(stylist,"profile",return_value="compact"):
        run()
