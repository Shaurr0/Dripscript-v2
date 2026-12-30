"""Ephemeral per-collection models. No fitted coefficients or centroids are shared."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math

import numpy as np
from scipy.sparse import csr_matrix

HALF_LIFE_DAYS = 60
TRAIN_LIMIT = 512


class History(dict):
    """Values stay compatible with the planner's (features, vote) interface."""
    def __init__(self, records=(), now=None):
        super().__init__()
        self.weights = {}
        now = now or datetime.now(timezone.utc)
        for key, features, vote, when in records:
            if isinstance(when, str):
                when = datetime.fromisoformat(when)
            if when.tzinfo is None:  # SQLite CURRENT_TIMESTAMP is UTC
                when = when.replace(tzinfo=timezone.utc)
            age = max(0, (now-when).total_seconds()/86400)
            self.weights[key] = 2 ** (-age/HALF_LIFE_DAYS)
            self[key] = (features, vote)


def read(db, demo, rows):
    from backend import vault
    active = {r["id"] for r in rows}
    records = db.execute("""SELECT combo,features,vote,updated FROM ratings WHERE demo=?
                            ORDER BY updated DESC,combo""", (int(demo),))
    def decoded():
        for key,raw,vote,updated in records:
            if not all(k in active for k in key.split(":")):continue
            if raw.startswith("ds1:"):
                raw=json.dumps(vault.unpack("rating",f"{int(demo)}:{key}",raw))
            yield key,raw,vote,updated
    return History(decoded())


def weighted(history):
    weights = getattr(history,"weights",{})
    for i,(key,(features, vote)) in enumerate(history.items()):
        if i>=TRAIN_LIMIT:break
        yield key, features, vote, weights.get(key,1.0)


def enrich(features):
    values = set(features)
    for label in ("Color","Type","Style"):
        a,b = (sorted(f.split("|",2)[2] for f in values if f.startswith(slot+"|"+label+"|"))
               for slot in ("Top","Bottom"))
        if a and b:
            values.add("Pair|"+label+"|"+a[0]+" + "+b[0])
    return values


def describe(feature):
    return " ".join(feature.split("|",2)[::2])


def stats(history):
    votes = Counter(v for _,_,v,_ in weighted(history))
    n = votes[1]+votes[-1]
    return dict(training=n,likes=votes[1],dislikes=votes[-1],
                ready=n>=12 and min(votes[1],votes[-1])>=4,
                half_life_days=HALF_LIFE_DAYS)


class Preference:
    def __init__(self, history):
        self.decay=isinstance(history,History)
        examples=[(enrich(json.loads(text)),vote,weight) for _,text,vote,weight in weighted(history)]
        self.n=len(examples)
        self.vocab={key:i for i,key in enumerate(sorted(set.union(*(fs for fs,_,_ in examples))))}
        rows,cols,values=[],[],[]
        for i,(features,_,_) in enumerate(examples):
            for k,v in self.encode(features):
                rows.append(i)
                cols.append(self.vocab[k])
                values.append(v)
        x=csr_matrix((values,(rows,cols)),shape=(self.n,len(self.vocab)))
        labels=np.array([v>0 for _,v,_ in examples],float)
        weights=np.array([w for _,_,w in examples])
        coef=np.zeros(len(self.vocab))
        for _ in range(100):
            p=1/(1+np.exp(-np.clip(x@coef,-30,30)))
            coef+=.85*(x.T@(weights*(labels-p))/self.n-.022*coef)
        self.coef=dict(zip(self.vocab,coef.tolist()))

    def encode(self,features):
        # Let evidence generalize to another garment with the same attributes.
        present=[(k,.55 if k.startswith("id|") else 1.) for k in features if k in self.vocab]
        scale=math.sqrt(sum(v*v for _,v in present)) or 1.
        return [(k,v/scale) for k,v in present]

    def explain(self,features):
        contributions=[(v*self.coef[k],k) for k,v in self.encode(enrich(features))]
        logit=math.fsum(v for v,_ in contributions)
        score=1/(1+math.exp(-logit))
        human=[(abs(v),k,v) for v,k in contributions if not k.startswith("id|") and abs(v)>.001]
        reason=f"{self.n} ratings, "+(f"{HALF_LIFE_DAYS}-day half-life" if self.decay else "equal weights")
        if human:
            _,k,v=max(human)
            reason+=f" · {describe(k)} {'raises' if v>0 else 'lowers'} the estimate"
        return score,reason

    def __call__(self,features):
        return self.explain(features)[0]


def learner(history):
    return Preference(history) if stats(history)["ready"] else None


def early_preferences(history):
    affinity=Counter()
    for _,features,vote,weight in weighted(history):
        for key in json.loads(features):
            if not key.startswith("id|"):affinity[key]+=weight*vote
    return {k:v for k,v in affinity.items() if abs(v)>.001}


def clusters(vectors):
    """Deterministic spherical k-means with farthest-point initialization."""
    def unit(x):
        return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))
    x=unit(np.asarray(vectors,dtype=float))
    x=unit(x-x.mean(0))
    centers=[x[0]]
    for _ in range(1,min(5,max(2,round(len(x)**.5)))):
        distance=(x@np.array(centers).T).max(1)
        if distance.min()>.999:break
        centers.append(x[distance.argmin()])
    centers=np.array(centers)
    for _ in range(15):
        assignment=(x@centers.T).argmax(1)
        next_centers=unit(np.array([x[assignment==j].mean(0) if (assignment==j).any() else c
                                    for j,c in enumerate(centers)]))
        if np.allclose(next_centers,centers):break
        centers=next_centers
    return (x@centers.T).argmax(1)


def visual_taste(groups,history,embed):
    """Only share evidence between distinct garments in the same slot and cluster."""
    if not history:return {},[]
    evidence=defaultdict(lambda:[0.,0.])
    for combo,_,vote,w in weighted(history):
        for key in combo.split(":"):
            evidence[key][0]+=vote*w
            evidence[key][1]+=w
    values,summary={},[]
    for slot in ("Top","Bottom"):
        rows=sorted(groups[slot],key=lambda r:r["id"])
        if len(rows)<4 or sum(r["id"] in evidence for r in rows)<2:continue
        labels=clusters([embed(r["id"]) for r in rows])
        for label in sorted(set(labels)):
            members=[r for r,j in zip(rows,labels) if j==label]
            if len(members)<2:continue
            strength={r["id"]:a/(1+b) for r in members for a,b in [evidence[r["id"]]] if b>.01}
            if not strength:continue
            total=sum(strength.values())
            names=Counter(r["labels"].get("Type","garment") for r in members)
            title=f"{slot} group · "+", ".join(k for k,_ in names.most_common(2))
            summary.append(dict(label=title,size=len(members),rated_items=len(strength),
                                direction="positive" if total>.1 else "negative" if total<-.1 else "mixed"))
            for row in members:
                key=row["id"]
                others=len(strength)-int(key in strength)
                if others:
                    values[key]=(.5+.5*(total-strength.get(key,0))/(1+others),
                                 f"{title} · {others} other rated item(s)")
    return values,summary
