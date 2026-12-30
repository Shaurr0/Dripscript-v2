"""Optional memory inside the authenticated wardrobe, separated by collection."""
from backend import vault
import secrets
import time
from pydantic import BaseModel, Field
from typing import Literal


class Profile(BaseModel):
    prefer: str=Field(default="",max_length=100)
    avoid: str=Field(default="",max_length=100)
    occasion: Literal["Auto","College","Office","Dinner","Gym","Formal"]="Auto"
    weather: Literal["Auto","Mild","Hot","Cold"]="Auto"


def read(db,demo):
    row=db.execute("SELECT revision,data FROM style_memory WHERE demo=?",(int(demo),)).fetchone()
    if not row:return None
    return dict(vault.unpack("memory",int(demo),row[1]),revision=row[0])


def configure(db,demo,profile):
    previous=read(db,demo) or {"recent":[],"turns":[]}
    data=dict(profile=profile.model_dump(),recent=previous["recent"],turns=previous["turns"])
    db.execute("""INSERT INTO style_memory VALUES(?,?,?) ON CONFLICT(demo)
                  DO UPDATE SET revision=excluded.revision,data=excluded.data""",
               (int(demo),secrets.token_hex(16),vault.pack("memory",int(demo),data)))


def remember(db,demo,state,ids=None,turn=None):
    if not state:return
    recent=state["recent"]
    if ids:
        pair=ids[:2]
        recent=([pair]+[p for p in recent if p!=pair])[:8]
    turns=state["turns"]
    if turn:
        turns=(turns+[dict(turn,at=int(time.time()))])[-12:]
    data=dict(profile=state["profile"],recent=recent,turns=turns)
    # A forgotten or edited profile cannot be restored by a slow model response.
    db.execute("UPDATE style_memory SET data=?,revision=? WHERE demo=? AND revision=?",
               (vault.pack("memory",int(demo),data),secrets.token_hex(16),int(demo),state["revision"]))


def purge_history(db):
    # A saved answer may contain garment descriptions even without a numbered citation.
    state=read(db,False)
    if state:
        db.execute("UPDATE style_memory SET data=?,revision=? WHERE demo=0",
                   (vault.pack("memory",0,dict(profile=state["profile"],recent=[],turns=[])),secrets.token_hex(16)))


def terms(value):
    return [s.strip().lower() for s in value.split(",") if s.strip()][:10]
