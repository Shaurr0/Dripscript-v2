"""Resolve a question against this collection's previous turn, never raw client IDs."""
import re
from backend import language
from backend.outfits import NO_DRESSES, ONE_PIECE, Request, parse, slot, split_query, pins_for

SLOTS=("Top","Bottom","Shoes")
OCCASION=r"\b(?:formal|presentation|office|interview|business|date|smart casual|semi-formal|dinner|college|campus|class|gym|casual)\b"
WEATHER=r"\b(?:hot|summer|winter|cold|heat|chilly|mild)\b"


def prepare(req,state):
    q=language.normalize(req.question)
    prior=state["turns"][-1] if state and state["turns"] else None
    action,why=language.route(q)
    refs=re.findall(r"\[(\d{1,5})\]",q)
    follow=bool(refs or action=="explain" or re.search(
        r"\b(another|instead|same|that|those|it|them|again|more like|what about|how about|swap|keep|change the|first look|second look|warmer|cooler)\b",q))
    if not follow:prior=None
    prompt,neg=split_query(re.sub(r"\[\d+\]","",q))
    weather=req.weather
    if "warmer" in q:weather="Cold"
    elif "cooler" in q:weather="Hot"
    if prior:
        if action=="explain":
            prompt=prior.get("context",prompt)
        if weather=="Auto" and not re.search(WEATHER,q):
            weather=prior.get("weather","Auto")
        if action not in ("count","usage","similar","explain","blocked") and prior.get("looks"):
            if action!="compare" and not re.search(r"\b(what (?:brand|color|size)|find|show my|list)\b",q):
                action,why="rank","follow-up on a saved look"
            if action in ("rank","compare") and not re.search(OCCASION,q):
                occasion=prior.get("occasion")
                if occasion:prompt=prompt+", "+occasion
        if (not action or re.search(r"\b(?:how|what) about\b",q)) and prior.get("action") in ("count","answer","usage"):
            action,why=prior["action"],"previous tool"
            if action in ("count","answer") and re.search(r"\b(?:how|what) about\b",q):
                prompt=re.sub(r"\b(?:how|what) about\b","",prompt).strip()
                current=set(language.words(prompt))
                old=set(language.words(prior.get("context","")))
                for family in (language.COLORS,set(language.TYPE_SLOT)|set(language.SLOT)):
                    if not current&family and len(old&family)==1:
                        prompt+=" "+next(iter(old&family))
        neg+=prior.get("exclusions",[])
    if refs and not action:action,why="answer","numbered reference"
    brief=Request(prompt=prompt.strip()[:240],demo=req.demo,inspiration=req.inspiration,
                  weather=weather,personalize=req.personalize,favor_recent=req.favor_recent)
    brief._excluded=list(dict.fromkeys(neg))[:32]
    if action=="explain" and prior:
        brief._pins={k:set(v) for k,v in prior.get("pins",{}).items()}
        brief._skip_pairs={tuple(pair) for pair in prior.get("skip_pairs",[])}
    return brief,prior,refs,action,why


def constraints(brief,prior,refs,allowed,action,question):
    q=language.normalize(question)
    lookup={r["id"]:r for r in allowed}
    sources=prior.get("sources",[]) if prior else []
    cited=[]
    for num in refs:
        idx=int(num)-1
        if idx<0 or idx>=len(sources) or sources[idx] not in lookup:
            return [],"That reference isn't available. Use a number from the last answer with memory enabled."
        cited.append(lookup[sources[idx]])
    if action not in ("rank","compare"):return cited,None
    prior_looks=prior.get("looks",[]) if prior else []
    idx=1 if re.search(r"\b(second|look 2)\b",q) else 0
    previous=prior_looks[idx]["ids"] if idx<len(prior_looks) else []
    if prior and previous:
        brief._pins={k:set(v) for k,v in prior.get("pins",{}).items()}
    changed,kept=set(),set()
    for match in re.finditer(r"\b(keep|same|swap|change|replace|different)\s+(?:my |the |a )?([^,.;!?]+?)(?=$|[,.;!?]|\b(?:and|but|with|for|instead)\b)",q):
        phrase=re.split(r"\b(?:and|but|with|for|instead)\b",match[2])[0]
        kind=language.slot_for(language.words(phrase))
        if kind:(kept if match[1] in ("keep","same") else changed).add(kind)
    if (changed or kept) and not previous:
        return [],"I need a previous look to edit. Enable memory and ask for an outfit first."
    if changed or kept:
        for kind,key in zip(SLOTS,previous):
            if kind in changed:
                brief._omit.add(key)
                brief._pins.pop(kind,None)
                if kind=="Shoes":brief.shoes=True
            elif kind in kept or changed:
                brief._pins[kind]={key}
        if (changed|kept)-set(SLOTS[:len(previous)]):
            return [],"That look didn't include the requested piece."
    if previous and (changed or kept or re.search(r"\b(another|different|instead|again)\b",q)):
        if changed!={"Shoes"}:
            brief._skip_pairs.add(tuple(previous[:2]))
    if previous and re.search(r"\b(?:another|again)\b",q) and prior:
        brief._skip_pairs.update(tuple(pair) for pair in prior.get("skip_pairs",[])[-7:])
    if not refs and prior and not previous and re.search(r"\b(it|that|them|those)\b",q):
        if len(sources)==1 and sources[0] in lookup:cited=[lookup[sources[0]]]
        else:return [],"Which item? Use its bracketed number from the previous answer."
    for row in cited:
        kind=slot(row)
        if not kind:return [],"That item cannot anchor a top and bottom outfit."
        if sum(slot(r)==kind for r in cited)>1:return [],"Choose one item per outfit slot."
        brief._pins[kind]={row["id"]}
    # Resolve a new explicit anchor before carrying forward older constraints.
    text=parse(brief)[0]
    if ONE_PIECE.search(text):return [],NO_DRESSES
    for phrase in language.anchors(text):
        kind=language.slot_for(language.words(phrase))
        if kind and kind not in kept and not cited:brief._pins.pop(kind,None)
    pins,problem=pins_for(brief,text,allowed)
    if problem:return [],"I couldn't identify one specific garment. Include its color and type."
    brief._pins=pins
    if any(not (set(ids)&lookup.keys()) for ids in pins.values()):
        return [],"That piece is excluded, missing or archived. Choose another item."
    return cited,None


def snapshot(brief,result):
    occasion=re.search(OCCASION,brief.prompt)
    return dict(action=result["action"],exclusions=brief._excluded,
                occasion=occasion[0] if occasion else "",
                pins={slot:sorted(ids)[:30] for slot,ids in brief._pins.items()},
                skip_pairs=[list(pair) for pair in sorted(brief._skip_pairs)[:8]],
                looks=[dict(ids=[result["sources"][i-1]["id"] for i in look["items"]],
                            score=look["score"],factors=look["factors"]) for look in result["looks"]])
