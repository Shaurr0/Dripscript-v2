from difflib import SequenceMatcher
import re


def detect(photo):
    from backend.logo_models import candidates
    hits = candidates(photo)
    votes = {h["name"]:"Logo" for h in hits if h["accepted"]}
    scores = {h["name"]:h["score"] for h in hits if not h["accepted"]}
    if scores:
        from backend.tags import read_tag
        def clean(text):
            return re.sub("[^a-z0-9]","",text.lower())
        for text in read_tag(photo)["lines"]:
            for name in scores:
                a,b = clean(text),clean(name)
                if a==b or (len(b)>=7 and SequenceMatcher(None,a,b).ratio()>=.79):
                    votes[name]="Possible logo + text"
    for name, score in scores.items():
        if score >= .60 and name not in votes:
            votes[name]="Review only"
    return votes


if __name__=="__main__":
    from backend import inspect_local
    import json,sys,io
    from PIL import Image
    photo=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert("RGB")
    print(json.dumps(detect(photo)))
