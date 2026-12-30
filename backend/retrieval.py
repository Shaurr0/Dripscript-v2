"""Local image-text retrieval with a small boost for confirmed label matches."""
import io
import re
from functools import lru_cache
from PIL import Image


def tokens(text):
    return set(re.findall(r"[a-z0-9]+",text.casefold())) - set(
        "find me a an some the for to of in my something with please show wear wearing".split())


def visual(key, read):
    # Draft photos must not enter the persistent or process-wide embedding cache.
    if key.startswith("draft-"):
        return encode_visual(key,read)
    from backend import accounts
    return cached_visual(accounts.USER.get(),key,read)


@lru_cache(maxsize=512)
def cached_visual(user,key,read):
    from backend import storage
    if not (storage.DSN or storage.REDIS):
        return encode_visual(key,read)
    import torch
    return torch.from_numpy(storage.vector(user,key,lambda: encode_visual(key,read).numpy()))


def encode_visual(key,read):
    import torch
    from backend.phone import load_model
    model, prep, bank = load_model()
    with Image.open(io.BytesIO(read(key))) as source:
        tensor = prep(source.convert("RGB"))
    with torch.inference_mode():
        return model.encode_image(tensor[None].to(bank.device),normalize=True)[0].cpu()


visual.cache_clear=cached_visual.cache_clear

def ranked(query, rows, read):
    if not rows:
        return []
    import open_clip
    import torch
    from backend.phone import load_model
    model, _, bank = load_model()
    terms = tokens(query)
    text = open_clip.get_tokenizer("ViT-B-32")([query]).to(bank.device)
    with torch.inference_mode():
        vector = model.encode_text(text,normalize=True)[0].cpu()
        for row in rows:
            match = [k for k,v in row["labels"].items() if v!="Unknown" and terms & tokens(v)]
            overlap = set().union(*(terms & tokens(row["labels"][k]) for k in match))
            row["matched_fields"] = match
            row["score"] = float(visual(row["id"],read) @ vector) + .08*len(overlap)/max(len(terms),1)
    return sorted(rows,key=lambda row:row["score"],reverse=True)


def hybrid(query, rows, retrieve):
    """Reciprocal rank fusion of CLIP and field-aware BM25 over eligible items."""
    from collections import Counter
    import math
    from backend import language
    if not rows:return [],"No eligible items"
    docs={}
    for row in rows:
        labels=row["labels"]
        docs[row["id"]]=Counter(token for field in language.LABEL_FIELDS
            if labels.get(field,"").casefold()!="unknown"
            for token in language.words(labels.get(field,"")) * (2 if field in ("Brand","Color","Type") else 1))
    avg=sum(sum(doc.values()) for doc in docs.values())/len(rows) or 1
    df=Counter(k for doc in docs.values() for k in doc)
    terms=set(language.words(query))-language.NOISE
    def score(doc):
        length=sum(doc.values())/avg
        return sum(math.log(1+(len(rows)-df[k]+.5)/(df[k]+.5))*doc[k]*2.2/
                   (doc[k]+1.2*(.25+.75*length)) for k in terms if k in doc)
    lexical={k:score(doc) for k,doc in docs.items()}
    fused=Counter()
    for i,key in enumerate(sorted(lexical,key=lexical.get,reverse=True)):
        if lexical[key]>0:fused[key]+=1.25/(10+i)
    method="Confirmed labels"
    enriched={r["id"]:dict(r,matched_fields=[],score=0.) for r in rows}
    if len(rows)>1 and query:
        try:
            semantic=retrieve(query,[dict(r) for r in rows])
            for i,row in enumerate(semantic):
                enriched[row["id"]].update(row)
                fused[row["id"]]+=1/(10+i)
            method="CLIP + BM25"
        except (OSError,RuntimeError,MemoryError,ImportError):
            method="Label fallback · image model unavailable"
    for key,row in enriched.items():
        row["fusion_score"]=fused[key]
        if not row["matched_fields"]:
            row["matched_fields"]=[k for k,v in row["labels"].items()
                                   if v!="Unknown" and terms.intersection(language.words(v))]
    return sorted(enriched.values(),key=lambda r:r["fusion_score"],reverse=True),method
