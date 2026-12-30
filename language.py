"""Small offline wardrobe vocabulary, intent classifier and exact label filters."""
from collections import Counter
from functools import lru_cache
import math
import re

# Short seed utterances, independent of every user's wardrobe and chat history.
SEEDS = {
    "rank": ("what should i wear", "dress me for", "put together an outfit", "what pairs with",
             "style my", "give me something for", "help me get dressed", "build a look",
             "suggest something to wear", "recommend a combination", "goes well with"),
    "compare": ("which look wins", "compare these outfits", "compare two options", "which outfit is better",
                "show two alternatives", "give me two looks", "pick between two outfits"),
    "count": ("how many do i own", "count my", "how many are there", "how many have i got",
              "number of items", "give me a count", "what is the total"),
    "usage": ("what do i wear most", "cost per wear", "how often have i worn", "my least used",
              "what gets the most use", "most worn", "what do i barely wear"),
    "answer": ("show me", "do i have", "where is my", "which of my", "find all my", "list the",
               "what color is", "is there a", "tell me about my", "are any of my", "what brand is"),
    "similar": ("find pieces similar to", "show me more like", "which looks like", "what resembles",
                "closest match to", "show similar clothes"),
    "explain": ("why that outfit", "why did you choose this", "explain the score", "what made that win",
                "explain your choice", "what was the reasoning"),
}

ALIASES = (
    (r"\b(?:t[ -]?shirts?|tee shirts?|tees?)\b","t-shirt"), (r"\bgray\b","grey"),
    (r"\b(?:trainers?|sneakers?)\b","sneakers"), (r"\bdenim(?: pants)?\b","jeans"),
    (r"\b(?:footwear|shoes?)\b","shoes"), (r"\b(?:bottoms?|lower wear)\b","bottoms"),
    (r"\b(?:tops?|upper wear)\b","tops"), (r"\b(?:wide leg|wide legged)\b","wide-leg"),
    (r"\bboot cut\b","bootcut"), (r"\bnavy blue\b","navy"),
    (r"\b(?:jumpers?|pullovers?)\b","sweater"), (r"\bstripes?\b","striped"),
    (r"\b(?:checks?|plaid)\b","checked"), (r"\b(?:denims)\b","jeans"),
    (r"\b(shirt|sweatshirt|hoodie|jacket|kurta|henley|skirt|dress|sweater|polo|tank|coat|blazer|backpack)s\b",r"\1"),
)
SLOT = {"tops":"Top","bottoms":"Bottom","shoes":"Shoes"}
TYPE_SLOT = {word:name for name,words in {
    "Top":"shirt t-shirt henley sweatshirt hoodie jacket kurta polo tank sweater cardigan blazer coat",
    "Bottom":"pants trousers jeans shorts chinos joggers leggings skirt",
    "Shoes":"loafers sneakers boots heels flats sandals"
}.items() for word in words.split()}
COLORS=set("black white grey navy blue brown cream red yellow green pink orange beige purple turquoise teal olive maroon charcoal violet khaki burgundy silver gold".split())
ATTRS=set("solid striped checked floral graphic abstract camouflage skinny baggy bootcut slim straight wide-leg relaxed oversized tapered flared regular formal casual sportswear streetwear traditional sleeveless cotton wool linen polyester silk".split())
LABEL_FIELDS=("Type","Color","Pattern","Brand","Sleeves","Fit","Cut","Neckline","Style","Material","Season","Made in","Purchased from")
NOISE=set("a an the i me is on of in my do own have got are any all show find give list tell about there many how count number total items garments pieces clothes wardrobe please closet can you us what which much pair pairs that those these has from with without to for and or only some get want need wearing wear include use must made color colour brand type size for this it them".split())


def normalize(text):
    text=text.casefold().replace("’","'")
    for pattern,replacement in ALIASES:
        text=re.sub(pattern,replacement,text)
    return " ".join(text.split())


def words(text):
    return re.findall(r"[^\W_]+(?:-[^\W_]+)*",normalize(text))


def ngrams(text):
    parts=words(text)
    return Counter(parts+[" ".join(pair) for pair in zip(parts,parts[1:])]+
                   [":"+word[i:i+3] for word in parts for i in range(len(word)-2)])


def unit(features,idf):
    v={k:(1+math.log(n))*idf[k] for k,n in features.items() if k in idf}
    norm=math.sqrt(sum(n*n for n in v.values())) or 1.
    return {k:n/norm for k,n in v.items()}


@lru_cache(1)
def examples():
    docs=[(intent,ngrams(x)) for intent,lines in SEEDS.items() for x in lines]
    df=Counter(k for _,doc in docs for k in doc)
    idf={k:1+math.log((1+len(docs))/(1+n)) for k,n in df.items()}
    return idf,[(intent,unit(doc,idf)) for intent,doc in docs]


def classify(text):
    idf,docs=examples()
    q=unit(ngrams(text),idf)
    scores=Counter()
    for label,doc in docs:
        sim=sum(v*q.get(k,0) for k,v in doc.items())
        scores[label]=max(sim,scores[label])
    (label,score),(_,runner)=scores.most_common(2)
    return label,score,score-runner


def route(text):
    """Explicit operators are binding. A low-margin classification can defer to Qwen."""
    q=normalize(text)
    for action,pattern in (
        ("blocked",r"^(?:(?:can|could|would) you )?(?:please )?(?:delete|remove|upload|archive|buy|order|send|edit|update|change my password)\b"),
        ("explain",r"\b(?:why|explain|reasoning|score breakdown)\b"),
        ("usage",r"\b(?:cost per wear|per wear|worn|most used|least used|wear count|wear most|wear least|barely wear)\b"),
        ("count",r"\b(?:how many|count|number of|total number)\b"),
        ("compare",r"\b(?:compare|versus|two (?:looks?|outfits?|options)|which (?:look|outfit) (?:is better|wins))\b"),
        ("similar",r"\b(?:similar (?:match )?to|looks? like|more like|closest (?:to|match)|resembles?)\b"),
        ("rank",r"\b(?:outfits?|style me|style my|wear with|should i wear|can i wear|could i wear|dress for|pair with|goes with|go with|what matches|pairs? well|swap|keep the|change the|suggest a look|another look|build a look|look for|what to wear|wear \[|use \[)\b"),
        ("answer",r"\b(?:find|show|list|do i (?:own|have)|is there|what (?:brand|size|color|colour|material)|where (?:was|is|did))\b"),
    ):
        if re.search(pattern,q):return action,"explicit request"
    label,score,gap=classify(q)
    if score>=.33 and gap>=.07:return label,"local phrase match"
    return None,"ambiguous request"


def split_query(text):
    """Return positive text and independently scoped exclusions."""
    q=normalize(text)
    excluded=[]
    op=r"(?:no|without|avoid|exclude|excluding|except|not|skip|don't (?:want|include|use|wear)|do not (?:include|use|wear))"
    pattern=r"\b"+op+r"\s+(.+?)(?=$|[,.;!?]|\s+(?:but|preferably|instead|for|with|please|today|tonight|"+op+r")\b)"
    def strip(match):
        for part in re.split(r"\b(?:and|or|nor)\b",match[1]):
            phrase=re.sub(r"^(?:any|the|my|wearing|a pair of|a)\s+","",part.strip())
            if phrase:excluded.append(phrase)
        return " "
    text=re.sub(pattern,strip,q)
    text=re.sub(r"\s+"," ",text).strip(" ,.;!?")
    return text,list(dict.fromkeys(excluded))


def row_terms(row):
    labels=row["labels"]
    result=set()
    for field in LABEL_FIELDS:
        value=labels.get(field,"")
        if value and value.casefold()!="unknown":result.update(words(value))
    return result


def matches(row,terms,slot,negative=False):
    remaining=set(terms)
    for key,name in SLOT.items():
        if key in remaining and slot!=name:return False
        remaining.discard(key)
    if "pants" in remaining:
        if slot!="Bottom" or normalize(row["labels"].get("Type","")) in ("skirt","shorts"):return False
        remaining.remove("pants")
    if negative and slot=="Bottom" and row["labels"].get("Cut","Unknown").casefold() in ("unknown",""):
        remaining-=set("skinny baggy bootcut slim straight relaxed tapered wide-leg flared".split())
    return not remaining or remaining<=row_terms(row)


def criteria(text,rows):
    tokens=set(words(text))
    vocab=set(TYPE_SLOT)|set(SLOT)|COLORS|ATTRS|{"dress","backpack"}
    for row in rows:
        for field in ("Brand","Type","Color","Pattern","Material","Cut","Fit","Made in","Purchased from"):
            value=row["labels"].get(field,"")
            if value and value.lower()!="unknown":vocab.update(words(value))
    return (tokens & vocab)-NOISE


def grouped_terms(text,terms):
    """Allow 'red or blue tees' and 'red tees or blue jeans' without double counting."""
    parts=[set(words(part))&terms for part in re.split(r"\bor\b",text)]
    if len(parts)==1 or not all(parts):return [terms]
    colors=[group&COLORS for group in parts]
    kinds=[{t for t in group if t in TYPE_SLOT or t in SLOT} for group in parts]
    for values in (colors,kinds):
        if sum(bool(v) for v in values)==1:
            shared=set.union(*values)
            for group in parts:group.update(shared)
    return parts


def anchors(text):
    """Binding requests are deliberately narrower than soft prompt preferences."""
    q=normalize(text)
    m=re.search(r"\b(?:must include|must have|including|what matches|style my|use my|using my|around my|with)\s+([^,;?!]+)",q)
    if not m:return []
    phrase=re.split(r"\b(?:for|to|but|preferably|please|in the|today|tonight)\b",m[1])[0]
    return [s.strip() for s in re.split(r"\band\b",phrase) if s.strip()]


def slot_for(terms):
    return next((TYPE_SLOT.get(t) or SLOT.get(t) for t in sorted(terms) if t in TYPE_SLOT or t in SLOT),None)
