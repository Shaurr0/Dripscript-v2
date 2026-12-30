"""Local style references, stored separately from garments."""
import hashlib,io,zipfile
from pathlib import Path
from PIL import Image,ImageOps
from fastapi import HTTPException


def unpack(raw):
    if len(raw)>12_000_000:
        raise ValueError()
    if not raw.startswith(b"PK"):
        yield raw
        return
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        total=0
        for info in z.infolist():
            if info.filename.startswith("__MACOSX/") or Path(info.filename).suffix.lower() not in {".jpg",".jpeg",".webp",".png"}:
                continue
            total+=info.file_size
            if info.file_size>12_000_000 or total>120_000_000 or info.flag_bits&1:
                raise ValueError()
            yield z.read(info)


def encode(raw):
    with Image.open(io.BytesIO(raw), formats=["JPEG","PNG","WEBP"]) as source:
        if min(source.size)<32 or source.width*source.height>32000000:
            raise ValueError()
        source.draft("RGB",(640,640))
        im=ImageOps.exif_transpose(source).convert("RGB")
        im.thumbnail((640,640))
        im.info.clear()
        buf=io.BytesIO()
        im.save(buf,"JPEG",quality=90)
        data=buf.getvalue()
        return hashlib.sha256(data).hexdigest(),data


def store(db,files):
    existing={x[0] for x in db.execute("SELECT id FROM inspiration")}
    pending={}
    skipped=0
    for upload in files:
        try:
            for raw in unpack(upload.file.read(12000001)):
                try:
                    key,data=encode(raw)
                except (ValueError,OSError,Image.DecompressionBombError):
                    skipped+=1
                    continue
                if key in existing or key in pending:
                    skipped+=1
                    continue
                if len(existing)+len(pending)>=100:
                    raise HTTPException(409,"Maximum 100 references. Remove some or select fewer photos.")
                pending[key]=data
        except (zipfile.BadZipFile,ValueError,RuntimeError,OSError,NotImplementedError):
            skipped+=1
    if pending:
        # References already persist their vectors here. Opening a second
        # storage transaction during the first upload can block schema creation.
        from backend.retrieval import encode_visual
        def read(k):
            return pending[k]
        for k,data in pending.items():
            vec=encode_visual(k,read).numpy().astype("float32").tobytes()
            from backend import vault
            db.execute("INSERT INTO inspiration VALUES(?,?,?)",(k,vault.seal("reference",k,data),vault.seal("style",k,vec)))
    return dict(added=len(pending),skipped=skipped)


def match(rows,refs,read):
    if not refs or not rows:return {}
    import torch
    from backend.retrieval import visual
    bank=torch.stack([torch.frombuffer(bytearray(v),dtype=torch.float32) for v in refs])
    with torch.inference_mode():
        vectors=torch.stack([visual(r["id"],read) for r in rows])
        scores=(vectors @ bank.T).topk(min(3,len(refs))).values.mean(1)
        result={}
        for slot in {r["part"] for r in rows}:
            idx=[i for i,r in enumerate(rows) if r["part"]==slot]
            values=scores[idx]
            scores[idx]=.5+.5*torch.tanh((values-values.mean())/values.std(unbiased=False).clamp_min(.02))
        return {r["id"]:float(v) for r,v in zip(rows,scores)}
