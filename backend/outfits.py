"""Outfit retrieval, transparent scoring and per-user preference learning."""
import itertools, math, re
from pathlib import Path
from statistics import mean
from backend import taste
from backend import language
from backend.taste import learner
from pydantic import BaseModel, Field, PrivateAttr
from typing import Literal
from backend.preferences import terms

DEMO=Path(__file__).parent.parent/"data/outfit-demo"
NEUTRALS={"black","white","grey","navy","beige","cream","charcoal"}
HUES={"red":0,"orange":30,"yellow":60,"olive":85,"green":120,"teal":175,
      "turquoise":180,"blue":225,"purple":275,"pink":330,"brown":28}
DRESS={"hoodie":0,"shorts":0,"joggers":0,"sweatshirt":0,"sneakers":1,"t-shirt":1,
       "jeans":1,"polo":2,"chinos":2,"shirt":3,"dress pants":3,"dress shoes":3}
def norm(s):
    return re.sub(r"\s+"," ",s.lower().replace("gray","grey").replace("tshirt","t-shirt")).strip()


class Request(BaseModel):
    prompt:str=Field(default="",max_length=240)
    weather:Literal["Auto","Hot","Mild","Cold"]="Auto"
    demo:bool=False
    shoes:bool=False
    ai:bool=True
    inspiration:bool=False
    rotate:bool=False
    personalize:bool=True
    favor_recent:bool=True
    unrated_only:bool=False
    # These IDs are resolved by the server from active rows in this account only.
    _excluded:list=PrivateAttr(default_factory=list)
    _pins:dict=PrivateAttr(default_factory=dict)
    _all_variants:bool=PrivateAttr(default=False)
    _omit:set=PrivateAttr(default_factory=set)
    _skip_pairs:set=PrivateAttr(default_factory=set)


class Swap(BaseModel):
    ids: list[str] = Field(min_length=2, max_length=3)
    index: int = Field(ge=0, le=2)
    demo: bool = False
    ai: bool = True


class Vote(BaseModel):
    ids:list[str]=Field(min_length=2,max_length=3)
    value:Literal[-1,0,1]
    demo:bool=False


def legacy_conflict(r, group):
    evidence=r.get("evidence",{})
    category=evidence.get("Category",{})
    if "Segmentation" in evidence or "Product" in evidence or not category.get("accepted"):
        return False
    if r.get("predicted",{}).get("Type")!=r["labels"]["Type"]:
        return False
    inferred=language.slot_for(language.words(category["label"]))
    return bool(inferred and inferred!=group)


def slot(r):
    kind=norm(r["labels"]["Type"])
    if re.search(r"\b(shoes?|sneakers?|boots?|heels|loafers?|sandals|trainers|flats|footwear|slides|moccasins?|slippers?)\b",kind):
        return "Shoes"
    if kind=="unknown" and r["part"] in ("Shoes","Footwear"):return "Shoes"
    if kind in ("unknown","dress","backpack","bag","jumpsuit"):return None
    # A corrected type takes precedence over stale part metadata from old scans.
    group=language.slot_for(language.words(kind))
    if re.search(r"\b(joggers?|sweatpants|trackpants|denims|jeans|trousers?|pants|shorts|leggings|chinos|skirts?)\b",kind):
        group="Bottom"
    if legacy_conflict(r, group or r["part"]):
        return None
    if group:return group
    return r["part"] if r["part"] in ("Top","Bottom") else None


def attr(r,key):
    value=norm(r["labels"].get(key,""))
    return "" if value=="unknown" else value


# verify_evidence.py pins language.py, so other ways to say "no" are translated here.
EXCEPT=re.compile(r"\b(?:any|every)thing (?:but|other than|apart from|besides) (?!(?:i|it|we|no|not|with|without|make|keep)\b)"
                  r"|\bnothing (?:too |in |with )?(?=(?:"+"|".join(sorted(language.COLORS|language.ATTRS|set(language.TYPE_SLOT)|set(language.SLOT)))+r")\b)")


def split_query(text):
    return language.split_query(EXCEPT.sub("no ",language.normalize(text)))


# Formality targets, most specific first. A wedding dinner is a wedding.
OCCASIONS=[(level,re.compile(r"\b(?:"+words+r")\b")) for level,words in (
    (3,r"weddings?|funerals?|black tie"),
    (2,r"date|smart casual|semi-formal|dinner"),
    (3,r"formal|presentation|office|interview|business"),
    (0,r"gym|workout|working out|yoga|jog(?:ging)?|(?:for|go|going) (?:a )?run(?:ning)?"),
    (1,r"college|casual|campus|class"))]
GYM_TYPES={"t-shirt","tank","hoodie","sweatshirt","shorts","joggers","track pants","leggings","sneakers"}
TEMPERATURE=re.compile(r"(?<![\w.])([-−]|minus )?(\d{1,3}(?:\.\d+)?) ?((?:°|º|deg(?:rees?)?\b) ?(?:c|f|celsius|fahrenheit)?|c|f|celsius|fahrenheit)(?!\w)")


def find_occasion(text):
    for level,pattern in OCCASIONS:
        found=pattern.search(text)
        if found:return level,found[0]
    return None,""


def find_weather(text):
    """Hot from 25°C, cold below 15°C. Unmarked degrees above 50 can only be Fahrenheit."""
    found=TEMPERATURE.search(text)
    if found:
        degrees=float(found[2])*(-1 if found[1] else 1)
        if "f" in found[3] or "c" not in found[3] and degrees>50:degrees=(degrees-32)/1.8
        return "hot" if degrees>=25 else "cold" if degrees<15 else "mild"
    for weather,pattern in (("hot",r"\b(hot|summer|heat)\b"),("cold",r"\b(cold|winter|chilly)\b"),("mild",r"\bmild\b")):
        if re.search(pattern,text):return weather


def parse(req,state=None):
    text,excluded=split_query(req.prompt)
    excluded.extend(req._excluded)
    stated=find_weather(text) if req.weather=="Auto" else req.weather.lower()
    weather=stated or "mild"
    formal,_=find_occasion(text)
    if state:
        profile=state["profile"]
        excluded.extend(terms(norm(profile["avoid"])))
        if formal is None:
            formal={"College":1,"Office":3,"Dinner":2,"Gym":0,"Formal":3}.get(profile["occasion"])
        if not stated and profile["weather"]!="Auto":
            weather=profile["weather"].lower()
    return text,list(dict.fromkeys(excluded)),weather,formal


def excludes(row,phrase):
    tokens=set(language.words(phrase))-{"any","a","the","wearing","please","my","of","pair"}
    return bool(tokens) and language.matches(row,tokens,slot(row),negative=True)


NO_DRESSES="Dresses and jumpsuits aren't supported in outfits yet. I can build looks from tops, bottoms and shoes."
# The garment, not "how should I dress", "dress code" or "dress shoes".
ONE_PIECE=re.compile(r"(?<![\w'-])(?:gowns?|jumpsuits?|rompers?|sundress(?:es)?|dresses|"
                     r"(?!(?:i|to|we|me|us|you|should|could|can|would|must|help|and|please|how|let's|don't|i'd|i'll|we'll|never|always|also|just)\b)"
                     r"[\w'-]+ dress(?! (?:code|shoes?|pants|trousers|shirts?|up|down|party|me|well|smart|smartly|casually|formally|warmly)\b))\b")
SCENERY=set("everything anything things weather friend friends family girlfriend boyfriend wife husband partner parents mom mum dad kids colleagues coworkers boss client clients team".split())
# Clothes without an outfit slot. shortcut: fixed list, extend it when a real garment is ignored.
UNSLOTTED=re.compile(r"\b(?:ponchos?|scar(?:f|ves)|shawls?|stoles?|dupattas?|kimonos?|sar(?:ee|i)s?|lehengas?|sherwanis?|salwars?|dhotis?|"
                     r"dungarees|overalls|tracksuits?|suits?(?! (?:me|my|us|the|a)\b)|tuxedos?|waistcoats?|vests?|"
                     r"blouses?|tunics?|camisoles?|hats?|caps?|beanies?|belts?|ties?|gloves?|socks?|backpacks?|handbags?|bags?)\b")
WITH=re.compile(r"\b((?:go|goes|pairs?|match|matches|works|wear)(?: well)? )?with "
                r"((?:(?!\b(?:with|in|wear|wearing|for|to|but|must|including|style|use|using|around|preferably|please|today|tonight)\b)[^,.;?!])+)")


def drop_scenery(text,rows):
    """'dinner with friends' requires no garment, but 'goes with my poncho' still does."""
    def strip(m):
        def garment(phrase):
            query=set(language.words(phrase))-language.NOISE
            if (not query or language.slot_for(query) or query&language.COLORS or UNSLOTTED.search(phrase)
                    or any(language.matches(r,query,slot(r)) for r in rows)):return True
            return bool(m[1]) and not query&SCENERY
        kept=[p.strip() for p in re.split(r"\band\b",m[2]) if garment(p)]
        return (m[1] or "")+("with "+" and ".join(kept)+" " if kept else "")
    return WITH.sub(strip,text)


def pins_for(req,text,rows):
    pins=dict(req._pins)
    for phrase in language.anchors(drop_scenery(text,rows)):
        query=set(language.words(phrase))-language.NOISE
        target=language.slot_for(query)
        if not query:continue
        allowed=[r for r in rows if language.matches(r,query,slot(r))]
        kinds={slot(r) for r in allowed if slot(r)}
        if not target and len(kinds)==1:target=next(iter(kinds))
        if not target:
            return pins,phrase
        keys={r["id"] for r in allowed if slot(r)==target}
        pins[target]=keys & set(pins.get(target,keys))
    return pins,None


def pair_color(a,b):
    if not a or not b:return .5
    if a==b:return .83
    if {a,b}&NEUTRALS:return .95
    if a not in HUES or b not in HUES:return .5
    delta=abs(HUES[a]-HUES[b])
    return .88 if min(delta,360-delta)<=60 or min(delta,360-delta)>=145 else .52


def features(parts):
    return {r["part"]+"|"+k+"|"+attr(r,k) for r in parts for k in
            ("Type","Color","Pattern","Style","Fit","Cut") if attr(r,k)} | {"id|"+r["id"] for r in parts}


def evaluate(parts, text, weather, formal, relevance, history, learned, paired,style,personal=None):
    a,b=parts[:2]
    reasons=[]
    def add(title,weight,score,reason):
        reasons.append(dict(title=title,weight=weight,value=score,reason=reason))
    colors=[attr(r,"Color") for r in parts]
    labels=", ".join(c or "unknown" for c in colors)
    add("Color",20,mean(pair_color(x,y) for x,y in itertools.combinations(colors,2)),labels)
    patterns=[attr(r,"Pattern") for r in (a,b)]
    add("Pattern",8,.95 if "solid" in patterns else .5 if not all(patterns) else .4,
        " + ".join(p or "unlabeled" for p in patterns))
    fit,cut=attr(a,"Fit"),attr(b,"Cut")
    if fit and cut:
        add("Silhouette",8,.65 if fit=="oversized" and cut in ("wide-leg","baggy") else .9,fit+" top + "+cut+" bottoms")
    levels=[]
    for row in parts:
        level={"casual":1,"formal":3,"sportswear":0,"streetwear":1}.get(attr(row,"Style"),DRESS.get(attr(row,"Type")))
        if level is not None:levels.append(level)
    if levels:
        add("Style",12,1-(max(levels)-min(levels))*.25,"Formality spread "+str(max(levels)-min(levels))+" on a 0–3 scale")
    # One wrong piece spoils a gym or wedding look. The learned match ignores occasions, so it counts half there.
    strict=formal==0 or OCCASIONS[0][1].search(text)
    if formal is not None and (levels or formal==0):
        if formal:
            fits,why=[1-abs(n-formal)/3 for n in levels],"Target formality "+str(formal)+"/3"
        else:
            fits=[float(attr(r,"Type") in GYM_TYPES or attr(r,"Style")=="sportswear") for r in parts]
            why=f"{sum(fits):g} of {len(parts)} pieces suit a workout"
        add("Occasion",50 if strict else 18,(mean(fits)+min(fits))/2 if strict else mean(fits),why)
    if weather!="mild":
        def warmth(row):
            kind,season=attr(row,"Type"),attr(row,"Season")
            if kind in ("hoodie","sweatshirt","jacket","sweater","jeans") or season=="winter":return 1
            return 0 if kind in ("tank","t-shirt","polo","shorts","skirt") or season=="summer" else .5
        # The occasion picks the bottoms first. Heat must not put shorts in the office, nor cold put jeans in the gym.
        judged=[(a,14),(b,20)] if formal in (None,1) else [(a,14)]
        weight=sum(n for _,n in judged)
        thermal=sum(warmth(r)*n for r,n in judged)/weight
        add("Weather",weight,thermal if weather=="cold" else 1-thermal,weather+" · "+" + ".join(attr(r,"Type") for r,_ in judged))
    wanted=set(text.split()) & (set(HUES)|NEUTRALS|{"skinny","oversized","baggy","slim","bootcut"})
    if wanted:
        found=wanted & set(" ".join(attr(r,k) for k in ("Color","Cut","Fit") for r in parts).split())
        add("Preferences",20,len(found)/len(wanted),"Matched "+(", ".join(sorted(found)) or "none")+" of "+", ".join(sorted(wanted)))
    if paired:
        add("Learned pairing",20 if strict else 40,paired[a["id"],b["id"]],"Relative top and bottom compatibility learned from Polyvore outfits")
    if style:
        add("Style board",30,mean(style[r["id"]] for r in parts),"Relative visual similarity to your nearest inspiration photos")
    if relevance:
        add("AI match",32,mean(relevance[r["id"]] for r in parts),"Local CLIP visual match to your request, relative to other choices in each category")
    ids=[r["id"] for r in parts]
    key=":".join(ids)
    vote=history.get(key,(None,0))[1]
    if learned:
        score,reason=learned.explain(features(parts))
        add("Personal taste",24,score,reason)
    if vote:
        add("Your vote",35,1 if vote>0 else 0,"Liked" if vote>0 else "Disliked")
    if history:
        add("Novelty",5,0 if vote else 1,"Previously rated" if vote else "Unrated combination")
    if personal:
        matched=set().union(*(personal["matches"][i] for i in ids))
        if personal["wanted"]:
            add("Saved preferences",16,len(matched)/len(personal["wanted"]),
                "Matches "+", ".join(sorted(matched)) if matched else "No saved preferences matched")
        if personal["recent"]:
            position=personal["recent"].get(tuple(ids[:2]))
            add("Rotation",24,1 if position is None else position/8,
                "Not suggested recently" if position is None else f"Suggested {position+1} request(s) ago")
        similar=[personal["visual"][i] for i in ids if i in personal["visual"]]
        if personal["visual"] and not similar:
            add("Visual taste",12,.5,"No related visual group with other rated items")
        if similar:
            add("Visual taste",12,mean(v for v,_ in similar)," / ".join(note for _,note in similar))
        if personal["affinity"] and not learned:
            hits=[(k,v) for k,v in personal["affinity"].items() if k in features(parts)]
            if hits:
                strength=sum(v for _,v in hits)
                main=max(hits,key=lambda pair:abs(pair[1]))
                add("Rating history",12,.5+.5*math.tanh(strength/4),
                    ("Positive signal" if main[1]>0 else "Negative signal")+" · "+main[0].replace("|"," · ") +
                    " across "+str(len(history))+" ratings")
            else:add("Rating history",12,.5,"No matching rated attributes")
    total=sum(r["weight"] for r in reasons)
    for detail in reasons:
        detail["points"]=round(100*detail.pop("value")*detail["weight"]/total,2)
        detail["max"]=round(100*detail.pop("weight")/total,2)
    return dict(score=round(sum(r["points"] for r in reasons),1),breakdown=reasons,
                ids=ids,items=parts,vote=vote)

def score_pairs(tops,bottoms,read):
    from backend.retrieval import visual
    import torch
    from backend import pairing
    model=pairing.load()
    with torch.inference_mode():
        x=torch.stack([visual(r["id"],read) for r in tops])
        y=torch.stack([visual(r["id"],read) for r in bottoms])
        sim=pairing.matrix(x,y,model)
        # Relative ordering within the feasible wardrobe, not calibrated probabilities.
        return {(a["id"],b["id"]):float(v) for a,row in zip(tops,sim) for b,v in zip(bottoms,row)}


def recommend(req,rows,history,read,refs=None,state=None,trial=False):
    text,excluded,weather,formal=parse(req,state)
    pins,unresolved=pins_for(req,text,rows)
    original_history=history
    history=history if req.personalize else {}
    if not req.favor_recent:history=dict(history)
    groups={s:[r for r in rows if slot(r)==s and r["id"] not in req._omit
               and (s not in pins or r["id"] in pins[s])
               and not any(excludes(r,p) for p in excluded)]
            for s in ("Top","Bottom","Shoes")}
    missing=[s for s in groups if not groups[s] and (s!="Shoes" or req.shoes or s in pins)]
    dress=ONE_PIECE.search(text)
    if dress:missing=["dress"]
    elif unresolved:missing.append("specific garment")
    result=dict(missing=missing,message=NO_DRESSES if dress else "",excluded=excluded,weather=weather,ratings=len(original_history),outfits=[],
                taste=dict(**taste.stats(original_history),groups=[],enabled=req.personalize,
                           favor_recent=req.favor_recent),unrated=0,
                learned=False,ai=False,considered=0)
    if missing:return (result,[]) if trial else result
    relevance={}
    if req.ai and text:
        from backend.retrieval import ranked
        for choices in groups.values():
            if not choices: continue
            ordered=ranked(text,choices,read)
            avg=mean(r["score"] for r in ordered)
            for r in ordered:
                relevance[r["id"]]=.5+.5*math.tanh(15*(r["score"]-avg))
    from backend.inspiration import match
    style=match([r for g in groups.values() for r in g],refs,read) if req.ai else {}
    personal=None
    if state or (req.ai and history):
        wanted=set(terms(norm(state["profile"]["prefer"]))) if state else set()
        matches={}
        for choices in groups.values():
            for row in choices:
                words=" ".join(attr(row,k) for k in row["labels"])
                matches[row["id"]]={w for w in wanted if re.search(r"\b"+re.escape(w)+r"\b",words)}
        recent=state["recent"] if state and req.personalize and not trial else []
        personal=dict(wanted=wanted,matches=matches,affinity=taste.early_preferences(history),
                      visual={},recent={tuple(pair):i for i,pair in enumerate(recent)})
    for s,choices in groups.items():
        choices.sort(key=lambda r:relevance.get(r["id"],0)+style.get(r["id"],0)+
                     (.5*len(personal["matches"][r["id"]]) if personal else 0),reverse=True)
        groups[s]=choices[:12 if s=="Shoes" else 30]
    tops,bottoms,shoes=groups.values()
    paired=score_pairs(tops,bottoms,read) if req.ai else {}
    if paired:
        avg=mean(paired.values())
        spread=max(.001,mean((v-avg)**2 for v in paired.values())**.5)
        paired={k:.5+.5*math.tanh((v-avg)/spread) for k,v in paired.items()}
    learned=learner(history) if req.ai else None
    if req.ai and history:
        from backend.retrieval import visual
        personal["visual"],result["taste"]["groups"]=taste.visual_taste(groups,history,lambda k:visual(k,read).numpy())
    baseline=dict(personal,affinity={},recent={},visual={}) if personal else None
    options=[]
    comparisons=[]
    for a,b,c in itertools.product(tops,bottoms,shoes or [None]):
        parts=[a,b]+([c] if c else [])
        if (a["id"],b["id"]) in req._skip_pairs:continue
        key=":".join(r["id"] for r in parts)
        if key in original_history:
            if req.unrated_only or trial:continue
        else:
            result["unrated"]+=1
        scored=evaluate(parts,text,weather,formal,relevance,history,learned,paired,style,personal)
        if trial:
            base=evaluate(parts,text,weather,formal,relevance,{},None,paired,style,baseline)
            comparisons.append((base["score"],scored["score"],scored["ids"]))
        else:
            scored["vote"]=original_history.get(key,(None,0))[1]
            options.append(scored)
    if trial:
        return result,comparisons
    options.sort(key=lambda x:-x["score"])
    if req.unrated_only or req._all_variants:
        # Show shoe variations too, so every combination can be rated.
        result["outfits"]=options[:6]
        result.update(ai=bool(paired),learned=learned is not None,considered=len(options))
        return result
    distinct=set()
    # Show one shoe choice per top-bottom combination first.
    for opt in options:
        key=tuple(opt["ids"][:2])
        if key not in distinct:
            result["outfits"].append(opt)
            distinct.add(key)
        if len(distinct)==6:break
    result.update(ai=bool(paired),learned=learned is not None,considered=len(options))
    return result
