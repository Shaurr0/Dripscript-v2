"""Shared top-bottom compatibility graph for purchase, packing and analytics."""
from collections import Counter
from statistics import mean
import math
from typing import Literal
from fastapi import HTTPException
from pydantic import BaseModel, Field
from backend import outfits as style


class Plan(BaseModel):
    mode: Literal["buy","pack","stats"]
    demo: bool=False
    threshold: int=Field(default=65,ge=0,le=100)
    weather: Literal["Hot","Mild","Cold"]="Mild"
    days: int=Field(default=4,ge=1,le=21)
    grams: int=Field(default=3000,ge=100,le=50000)
    draft: str=""
    labels: dict[str,str]=Field(default_factory=dict)


class Usage(BaseModel):
    price: float | None=Field(None,ge=0,le=1e8,allow_inf_nan=False)
    wears: int | None=Field(None,ge=0,le=100000)
    grams: int | None=Field(None,ge=1,le=20000)


def weight(row):
    return {"jeans":650,"hoodie":600,"sweatshirt":500,"shorts":240,"jacket":750,
            "t-shirt":180,"shirt":240,"sweater":400}.get(style.attr(row,"Type"),
            {"Top":250,"Bottom":400,"Shoes":800}.get(style.slot(row),300))


def graph(rows,read,weather,history):
    tops,bottoms=([r for r in rows if style.slot(r)==s] for s in ("Top","Bottom"))
    if not tops or not bottoms:return []
    if len(tops)*len(bottoms)>30000:
        raise HTTPException(422,"Archive some pieces to stay below 30,000 pairings.")
    # Chunk the pairwise tensor. The whole graph shares one normalization.
    scores={}
    for i in range(0,len(tops),24):
        scores.update(style.score_pairs(tops[i:i+24],bottoms,read))
    avg=mean(scores.values())
    spread=max(.001,mean((v-avg)**2 for v in scores.values())**.5)
    paired={k:.5+.5*math.tanh((v-avg)/spread) for k,v in scores.items()}
    learned=style.learner(history)
    edges=[]
    for top in tops:
        for bottom in bottoms:
            result=style.evaluate([top,bottom],"",weather.lower(),None,{},history,learned,paired,{})
            edges.append(dict(ids=result["ids"],score=result["score"],color_weight=result["breakdown"][0]["max"]))
    return sorted(edges,key=lambda e:-e["score"])


def purchase(candidate,rows,edges,threshold,read):
    from backend.retrieval import visual
    key=candidate["id"]
    same=[r for r in rows if style.slot(r)==style.slot(candidate)]
    similar=[]
    if same:
        v=visual(key,read)
        similar=sorted([dict(id=r["id"],similarity=round(float(v@visual(r["id"],read)),3))
                        for r in same],key=lambda s:-s["similarity"])
    existing=[e for e in edges if key not in e["ids"] and e["score"]>=threshold]
    trials=[e for e in edges if key in e["ids"]]
    matches=[e for e in trials if e["score"]>=threshold]
    covered={i for e in existing for i in e["ids"]}
    unlocked=[i for e in matches for i in e["ids"] if i!=key and i not in covered]
    duplicate=bool(similar and similar[0]["similarity"]>=.88)
    if not trials: verdict="Add a matching category first"
    elif not matches: verdict="Skip for now"
    elif duplicate and not unlocked: verdict="Likely redundant"
    elif unlocked: verdict="Fills a gap"
    else: verdict="Adds variety"
    # Hold the photo embedding fixed. Only vary the color-rule contribution.
    alternatives=[]
    if trials:
        by_id={r["id"]:r for r in rows}
        original=style.attr(candidate,"Color")
        options=sorted(style.NEUTRALS|set(style.HUES))
        for color in options:
            if color==original:continue
            adjusted=[]
            for edge in trials:
                other=by_id[next(i for i in edge["ids"] if i!=key)]
                shade=style.attr(other,"Color")
                delta=style.pair_color(color,shade)-style.pair_color(original,shade)
                adjusted.append(edge["score"]+delta*edge["color_weight"])
            gain=sum(s>=threshold for s in adjusted)-len(matches)
            if gain>0:alternatives.append(dict(color=color,gain=gain))
        alternatives.sort(key=lambda v:-v["gain"])
    return dict(alternatives=alternatives[:3],verdict=verdict,before=len(existing),matches=matches,unlocked=unlocked,
                possible=len(trials),similar=similar[:3],duplicate=duplicate)


def pack(edges,weights,days,grams):
    if not edges:return dict(looks=[],grams=0,ids=[],optimal=True)
    import numpy as np
    from scipy.optimize import milp,LinearConstraint,Bounds
    from scipy.sparse import coo_matrix
    ids=list(dict.fromkeys(i for e in edges for i in e["ids"]))
    idx={key:i for i,key in enumerate(ids)}
    n=len(ids)
    # Binary variables for packed pieces then worn pairs. Prioritize days,
    # then total weight, then pair score. Each pair can be used only once.
    costs=[weights[i] for i in ids]+[-(grams+2)-e["score"]/(101*days) for e in edges]
    ri,ci,values,upper=[],[],[],[]
    def constraint(terms,limit):
        for col,value in terms:
            ri.append(len(upper));ci.append(col);values.append(value)
        upper.append(limit)
    constraint(enumerate(costs[:n]),grams)
    constraint(((n+j,1) for j in range(len(edges))),days)
    for j,e in enumerate(edges):
        for key in e["ids"]:constraint([(j+n,1),(idx[key],-1)],0)
    matrix=coo_matrix((values,(ri,ci)),shape=(len(upper),len(costs))).tocsc()
    sol=milp(costs,integrality=np.ones(len(costs)),bounds=Bounds(0,1),
             constraints=LinearConstraint(matrix,-np.inf,upper),options={"time_limit":5,"mip_rel_gap":0})
    if sol.x is None:raise HTTPException(503,"No packing solution returned. Try a shorter trip.")
    looks=[e for j,e in enumerate(edges) if sol.x[n+j]>.5]
    used=list(dict.fromkeys(i for e in looks for i in e["ids"]))
    return dict(looks=looks,ids=used,grams=sum(weights[i] for i in used),optimal=bool(sol.success))


def analyze(plan,rows,read,history,usage,candidate=None):
    pool=rows+([candidate] if candidate else [])
    edges=graph(pool,read,plan.weather,history)
    good=[e for e in edges if e["score"]>=plan.threshold]
    degree=Counter(i for e in good for i in e["ids"])
    cards=[]
    for r in pool:
        saved=usage.get(r["id"])
        cost,wears,grams=saved or (None,None,weight(r))
        cards.append(dict(id=r["id"],image=r["image"],kind=r["labels"]["Type"],color=r["labels"]["Color"],
                          part=style.slot(r),matches=degree[r["id"]],price=cost,wears=wears,
                          costPerWear=round(cost/wears,2) if cost is not None and wears else None,
                          grams=grams or weight(r),estimated=grams is None))
    result=dict(cards=cards,edges=good,total=len(edges))
    if candidate:result["buy"]=purchase(candidate,rows,edges,plan.threshold,read)
    if plan.mode=="pack":result["pack"]=pack(good,{r["id"]:r["grams"] for r in cards},plan.days,plan.grams)
    return result
