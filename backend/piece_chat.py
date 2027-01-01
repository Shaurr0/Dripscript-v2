"""Short-lived styling sessions. Only the server resolves wardrobe and scan IDs."""
import re
from pydantic import BaseModel, Field
from backend import language
from backend import outfits


class Turn(BaseModel):
    key: str = Field(min_length=1,max_length=100)
    draft: bool = False
    question: str = Field(min_length=1,max_length=240)
    labels: dict[str,str] = Field(default_factory=dict,max_length=32)
    previous: list[str] = Field(default_factory=list,max_length=3)
    context: str = Field(default="",max_length=240)


def name(row):
    return " ".join(row["labels"][k] for k in ("Color","Type") if outfits.attr(row,k)) or row["part"]


def card(row):
    return {k:row[k] for k in ("id","part","image","labels")}


def chat(turn, anchor, rows, history, read, state):
    fixed=outfits.slot(anchor)
    text=language.normalize(turn.question)
    def reply(message, pieces=(), context=None):
        return dict(answer=message,items=[card(r) for r in pieces],
                    context=turn.context if context is None else context)
    if not text or language.route(text)[0]=="blocked":
        return reply("Ask me what goes with this piece, or give me an occasion.")
    kind=outfits.attr(anchor,"Type")
    if not fixed:
        if kind in ("dress","jumpsuit","bag","backpack"):
            return reply("Style idea only. Try a simple pair of loafers and a cropped jacket. I can match saved outfits around a top, bottoms or shoes.")
        return reply("Check the Type field first. I can build looks around a top, bottoms or shoes.")
    anchor_id=anchor["id"]
    rows=[anchor]+[r for r in rows if r["id"]!=anchor_id]
    current={r["id"]:r for r in rows}
    prior=[current[k] for k in turn.previous if k in current]
    if anchor_id not in turn.previous or len(prior)!=len(turn.previous):
        prior=[]
    if language.route(text)[0]=="explain":
        if not prior:return reply("Ask for a look first, then I can explain the pairing.")
        colors=[outfits.attr(r,"Color") for r in prior[:2]]
        if all(colors):
            why=("The matching shades create a tonal look." if colors[0]==colors[1] else
                 "The neutral shade balances the other color." if set(colors)&outfits.NEUTRALS else
                 "The colors are the focal point, so keep the accessories simple.")
            return reply("The top and bottom pair "+" and ".join(colors)+". "+why,prior)
        return reply("I kept your selected piece and ranked the available combinations using the saved garment details.",prior)
    # The selected piece is already bound. Avoid treating 'with this' as a search phrase.
    clean=re.sub(r"\bwith (?:this|that|it|these|those|them)\b(?: (?:shirt|top|piece|jacket|jeans|shoes|pants))?", " ",text)
    clean=re.sub(r"\b(?:what|which) (?:goes|pairs|matches|works)(?: well)?\b"," ",clean)
    old,avoid=outfits.split_query(turn.context)
    prompt,new=outfits.split_query(clean)
    if outfits.ONE_PIECE.search(prompt):return reply(outfits.NO_DRESSES)
    if re.search(r"\b(reset|start over|forget that)\b",text):
        old,avoid,prior="",[],[]
    if re.search(r"\b(office|work|college|dinner|formal|gym|casual|date|campus|interview)\b",prompt):
        old=""
    prompt=re.sub(r"\bwork\b","office",prompt)
    context=", ".join(filter(None,[old,prompt]+["no "+x for x in dict.fromkeys(avoid+new)]))[-240:]
    req=outfits.Request(prompt=context,ai=True)
    req._pins={fixed:{anchor_id}}
    _,excluded,_,formal=outfits.parse(req,state)
    if any(outfits.excludes(anchor,x) for x in excluded):
        return reply("That would exclude the piece you selected. Try another request or start over.")
    change=re.search(r"\b(?:swap|change|replace|different) (?:the |my )?(\w+)",text)
    target=language.slot_for(language.words(change[1])) if change else None
    if target==fixed:return reply("This piece stays in the look. Open another garment to style it instead.")
    if prior and target:
        for row in prior:
            part=outfits.slot(row)
            if part==target:req._omit.add(row["id"])
            elif part:req._pins[part]={row["id"]}
        if target=="Shoes":req.shoes=True
    elif prior and re.search(r"\b(another|different|else|again|next)\b",text):
        req._skip_pairs={tuple(r["id"] for r in prior[:2])}
    # A full look needs both slots. For partial wardrobes still show usable matches.
    eligible=[r for r in rows if outfits.slot(r) and r["id"] not in req._omit
              and not any(outfits.excludes(r,x) for x in excluded)]
    slots={outfits.slot(r) for r in eligible}
    shoe_request="shoes" in language.words(prompt) and "Shoes" not in slots
    if not {"Top","Bottom"}<=slots or shoe_request:
        if target:return reply("I can't find another match for that swap.")
        smart=formal is not None and formal>=2
        light=outfits.attr(anchor,"Color") in {"white","cream","beige","light blue"}
        sporty=kind in {"joggers","hoodie","sweatshirt","track pants","shorts"} or "gym" in context
        ideas={
            "Top": ["white shirt","navy shirt"] if smart else ["black tee" if light else "white tee","grey sweatshirt"],
            "Bottom": ["charcoal trousers","navy chinos"] if smart else
                      ["black joggers","grey shorts"] if sporty else
                      ["dark blue jeans" if light else "straight blue jeans","beige chinos"],
            "Shoes": ["black loafers","brown dress shoes"] if smart else ["white sneakers","black sneakers"]}
        available=[next(r for r in eligible if outfits.slot(r)==s)
                   for s in ("Top","Bottom","Shoes") if s in slots and s!=fixed]
        suggested=[]
        for slot,choices in ideas.items():
            if slot in slots:continue
            for choice in choices:
                color,kind_name=choice.split(" ",1)
                example=dict(part=slot,labels=dict(Color=color,Type=kind_name))
                if not any(outfits.excludes(example,x) for x in excluded):
                    suggested.append(choice)
                    break
        prefix=("From your wardrobe, try "+" and ".join(map(name,available))+". " if available else "")
        if not suggested:return reply(prefix+"I need more options to complete that look.",available,context)
        return reply(prefix+"As a styling idea, try "+" and ".join(suggested)+" with your "+name(anchor)+
                     ". These suggestions are outside your saved wardrobe.",available,context)
    try:
        report=outfits.recommend(req,rows,history,read,state=state)
    except (RuntimeError,OSError,ImportError,MemoryError):
        req.ai=False
        report=outfits.recommend(req,rows,history,read,state=state)
    if not report["outfits"] and prior and req._skip_pairs and fixed!="Shoes" and len(prior)==3:
        req._skip_pairs.clear()
        req._omit.add(prior[2]["id"])
        req.shoes=True
        report=outfits.recommend(req,rows,history,read,state=state)
    if not report["outfits"]:
        return reply("I couldn't find another combination with those constraints. Try a different swap or start over.")
    pieces=report["outfits"][0]["items"]
    if anchor_id not in [r["id"] for r in pieces]:
        return reply("Try a different request that keeps the selected piece.")
    partners=[name(r) for r in pieces if r["id"]!=anchor_id]
    return reply("I'd pair your "+name(anchor)+" with "+" and ".join(partners)+".",pieces,context)
