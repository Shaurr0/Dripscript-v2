"""Blinded, read-only evaluation of rank disagreements. Choices never become votes."""
import secrets
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from backend import vault


class Pick(BaseModel):
    demo:bool=False
    token:str=Field(min_length=32,max_length=32)
    choice:Literal["A","B","tie"]


def load(db,demo):
    row=db.execute("SELECT revision,data FROM comparisons WHERE demo=?",(int(demo),)).fetchone()
    if not row:
        return None,dict(totals=dict(personal=0,baseline=0,tie=0),seen=[],pending=None)
    return row[0],vault.unpack("comparison",int(demo),row[1])


def save(db,demo,revision,state):
    data=vault.pack("comparison",int(demo),state)
    nonce=secrets.token_hex(16)
    if revision is None:
        changed=db.execute("INSERT INTO comparisons VALUES(?,?,?) ON CONFLICT(demo) DO NOTHING",
                           (int(demo),nonce,data))
    else:
        changed=db.execute("UPDATE comparisons SET revision=?,data=? WHERE demo=? AND revision=?",
                           (nonce,data,int(demo),revision))
    if not changed.rowcount:raise HTTPException(409,"Comparison changed. Start another round.")


def cancel(db,demo):
    revision,state=load(db,demo)
    if state["pending"]:
        state["pending"]=None
        save(db,demo,revision,state)


def candidates(scores,seen):
    # Only compare strict disagreements, never two arbitrary tied rankings.
    scores=sorted(scores,key=lambda r:-r[0])[:100]
    seen={tuple(pair) for pair in seen}
    best=None
    for i,(b,p,ids) in enumerate(scores):
        for b2,p2,ids2 in scores[i+1:]:
            if b2>=b or p2<=p:continue
            pair=sorted((":".join(ids),":".join(ids2)))
            if tuple(pair) in seen:continue
            priority=(min(b,p2),min(b-b2,p2-p))
            if best is None or priority>best[0]:best=(priority,ids,ids2,pair)
    return best


def start(db,demo,scores,lookup):
    revision,state=load(db,demo)
    best=candidates(scores,state["seen"])
    if not best:
        return dict(totals=state["totals"],message="No new disagreement among unrated looks. Try another request or add ratings.")
    _,base,personal,pair=best
    side=secrets.choice(["A","B"])
    token=secrets.token_hex(16)
    state["pending"]=dict(side=side,token=token,expires=int(time.time())+900,pair=pair)
    save(db,demo,revision,state)
    looks=[personal,base] if side=="A" else [base,personal]
    return dict(token=token,totals=state["totals"],
                looks=[[{k:lookup[key][k] for k in ("id","image","part","labels")} for key in ids] for ids in looks])


def choose(db,pick):
    revision,state=load(db,pick.demo)
    pending=state["pending"]
    if not pending or not secrets.compare_digest(pending["token"].encode(),pick.token.encode()):
        raise HTTPException(404,"Round not available. Start a new comparison.")
    if pending["expires"]<=time.time():
        raise HTTPException(409,"Round expired. Start a new comparison.")
    result="tie" if pick.choice=="tie" else "personal" if pick.choice==pending["side"] else "baseline"
    state["totals"][result]+=1
    state["seen"]=(state["seen"]+[pending["pair"]])[-256:]
    state["pending"]=None
    save(db,pick.demo,revision,state)
    return dict(personal=pending["side"],totals=state["totals"])
