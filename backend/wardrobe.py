import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".venv/cpu"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"

import io, json, sqlite3, time, secrets, threading
from contextlib import contextmanager,asynccontextmanager,nullcontext
from backend import scanqueue
from backend import cutouts
from backend import inference
from backend import blind
from backend import taste
from typing import Literal
from PIL import Image, ImageOps
from fastapi import FastAPI, File, Form, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from backend import feedback, accounts
import logging
from backend import storage, preferences, vault
from collections import defaultdict

def desktop_scanner(stop):
    if os.getenv("DS_PRELOAD_SCANNER") == "1" and not os.getenv("DS_ML_LOCK"):
        from backend.scan_startup import preload
        preload(stop, scanqueue.wake)
    scanqueue.run(compute_scan,stop)


@asynccontextmanager
async def lifespan(app):
    if os.getenv("DS_EXTERNAL_SCANNER")=="1":
        yield
        return
    stop=threading.Event()
    scanqueue.wake.clear()
    thread=threading.Thread(target=desktop_scanner,args=(stop,),daemon=True)
    thread.start()
    try:yield
    finally:
        stop.set()
        scanqueue.wake.set()
        thread.join(timeout=5)


app = FastAPI(title="DripScript Wardrobe", version="1.0",lifespan=lifespan,
              openapi_url=None if accounts.PILOT else "/openapi.json")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver"])
app.mount("/web", StaticFiles(directory=ROOT/"web"), name="web")
lock = threading.Lock()
upload_slots = threading.BoundedSemaphore(2)
draft_pools = defaultdict(dict)
accounts.install(app)
from backend.retrieval import ranked, visual, hybrid
from backend.tags import FIELDS, read_tag
PRODUCT = dict.fromkeys(FIELDS,"Unknown")


@app.middleware("http")
async def local(request, next_call):
    path=request.url.path
    public=path in ("/","/health") or path.startswith(("/web/","/auth/"))
    if request.method not in ("GET","HEAD"):
        origin=request.headers.get("origin")
        if (origin and origin!=str(request.base_url).rstrip("/")) or request.headers.get("sec-fetch-site")=="cross-site":
            return Response(status_code=403)
        size=request.headers.get("content-length","0" if request.method=="DELETE" else "")
        if not size.isdigit() or int(size)>(100_000_000 if path=="/api/inspiration" else 13_000_000):
            return Response(status_code=413)
    if path.startswith("/auth/") and not accounts.allowed(("auth",request.client.host),15):
        return Response(status_code=429)
    user=None if public else accounts.resolve(request)
    if not public and user is None:
        return Response(status_code=401,headers={"Cache-Control":"no-store"})
    # A tab opened under one account must never send its pending operations
    # under a replacement session in another tab of the same browser.
    tab=request.headers.get("x-wardrobe-session")
    if user and tab and not secrets.compare_digest(tab.encode(),accounts.tab_id(request).encode()):
        return Response(status_code=401,headers={"Cache-Control":"no-store"})
    if user and path!="/api/logout" and not accounts.allowed((user,request.method),500 if request.method=="GET" else 90):
        return Response(status_code=429)
    uploading=accounts.PILOT and "multipart/form-data" in request.headers.get("content-type","").lower()
    if uploading and not upload_slots.acquire(blocking=False):
        return Response(status_code=429,headers={"Retry-After":"5"})
    ctx=accounts.USER.set(user)
    start=time.monotonic()
    try:
        response=await next_call(request)
    finally:
        accounts.USER.reset(ctx)
        if uploading:upload_slots.release()
    logging.getLogger("uvicorn.error").info("%s %s %.0fms",request.method,response.status_code,(time.monotonic()-start)*1000)
    if response.status_code>=500:
        logging.getLogger("uvicorn.error").error("Request failed status %d",response.status_code)
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["Cross-Origin-Resource-Policy"]="same-origin"
    response.headers["Referrer-Policy"]="no-referrer"
    if path=="/" or path.startswith("/web/"):
        response.headers["Content-Security-Policy"]="default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get("/", include_in_schema=False)
def home(request:accounts.Request):
    if not accounts.resolve(request):
        page=(ROOT/"web/login.html").read_text(encoding="utf8")
        return Response(page.replace("PILOT_MODE",str(int(accounts.PILOT))),media_type="text/html")
    page=(ROOT/"web/index.html").read_text(encoding="utf8")
    return Response(page.replace("SESSION_MARKER",accounts.tab_id(request)),media_type="text/html")


@app.get("/health", include_in_schema=False)
def health():
    # Liveness only. Service details are for authenticated users.
    return {"ok":True}


@app.get("/api/ready")
def readiness(response:Response):
    try:
        with database() as db:
            db.execute("SELECT 1 FROM reviews LIMIT 1").fetchone()
    except Exception:
        response.status_code=503
        return {"ready":False}
    cache="off"
    if storage.REDIS:
        try:
            cache="online" if storage.cache().ping() else "unavailable"
        except Exception:
            cache="unavailable"
    return dict(ready=True,storage="postgres" if storage.DSN else "sqlite",cache=cache)


@contextmanager
def database():
    user=accounts.uid()
    path=feedback.DB if user=="owner" else accounts.HOME/"users"/(user+".sqlite3")
    path.parent.mkdir(exist_ok=True,parents=True)
    with (storage.postgres(user) if storage.DSN else local_store(path)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS reviews(
            id TEXT PRIMARY KEY, png BLOB NOT NULL, prediction TEXT NOT NULL,
            labels TEXT NOT NULL, reviewed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        db.execute("CREATE TABLE IF NOT EXISTS archived(id TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS cutouts(id TEXT PRIMARY KEY, png BLOB NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS ratings(demo INTEGER,combo TEXT,features TEXT,
            vote INTEGER,updated TEXT DEFAULT CURRENT_TIMESTAMP,PRIMARY KEY(demo,combo))""")
        db.execute("CREATE TABLE IF NOT EXISTS inspiration(id TEXT PRIMARY KEY, jpeg BLOB, vector BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS usage(id TEXT PRIMARY KEY,price REAL,wears INTEGER,grams INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS style_memory(demo INTEGER PRIMARY KEY,revision TEXT,data TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS comparisons(demo INTEGER PRIMARY KEY,revision TEXT,data TEXT)")
        yield db

@contextmanager
def local_store(path):
    db=sqlite3.connect(path)
    try:
        with db:yield db
    finally:db.close()


@app.get("/api/items")
def items(q: str="", part: str="", archived: bool=False):
    with database() as db:
        rows = db.execute("""SELECT id, prediction, labels, reviewed_at, id IN (SELECT id FROM cutouts) FROM reviews
            WHERE (id IN (SELECT id FROM archived))=? ORDER BY reviewed_at DESC""",(archived,))
        result = []
        for key,meta,raw,date,has_cutout in rows:
            data, labels = vault.unpack("prediction",key,meta),vault.unpack("labels",key,raw)
            data.pop("firstScan",None)  # evaluation metadata stays local
            for field in PRODUCT:
                labels.setdefault(field, "Unknown")
            text = " ".join(labels.values()).casefold()
            if part and data["part"]!=part or not all(s in text for s in q.casefold().split()):
                continue
            url=f"/api/items/{key}/image"
            item=dict(data,id=key,labels=labels,date=date,original=url,
                      image=url+"?display=true" if has_cutout else url)
            item["slot"]=styling.slot(item)
            if not item["slot"] and styling.legacy_conflict(item,item["part"]):
                item["reviewType"]=True
            result.append(item)
        return result


@app.get("/api/items/{key}/image")
def image(key:str, display:bool=False):
    with database() as db:
        if display:
            row = db.execute("SELECT png FROM cutouts WHERE id=?",(key,)).fetchone()
            if row:
                return Response(vault.unseal("cutout",key,row[0]),media_type="image/png")
        row = db.execute("SELECT png FROM reviews WHERE id=?",(key,)).fetchone()
    if not row:
        raise HTTPException(404,"Image not found")
    return Response(vault.unseal("photo",key,row[0]),media_type="image/png")


def validate(labels,expected):
    if set(labels)!=set(expected) or any(not v.strip() or len(v)>100 for v in labels.values()):
        raise HTTPException(422,"Complete every field or use Unknown (100 characters max).")
    return {k:v.strip() for k,v in labels.items()}


@app.put("/api/items/{key}")
def edit(key:str, labels:dict[str,str]):
    with database() as db:
        row = db.execute("SELECT labels FROM reviews WHERE id=?",(key,)).fetchone()
        if not row:
            raise HTTPException(404,"Item not found")
        labels=validate({**PRODUCT,**labels},{**PRODUCT,**vault.unpack("labels",key,row[0])})
        db.execute("UPDATE reviews SET labels=?,reviewed_at=CURRENT_TIMESTAMP WHERE id=?",
                   (vault.pack("labels",key,labels),key))
        blind.cancel(db,False)
    return labels


@app.put("/api/items/{key}/archive")
def archive(key:str, archived:bool=True):
    with database() as db:
        if not db.execute("SELECT 1 FROM reviews WHERE id=?",(key,)).fetchone():
            raise HTTPException(404,"Item not found")
        db.execute("INSERT INTO archived VALUES(?) ON CONFLICT DO NOTHING" if archived else
                   "DELETE FROM archived WHERE id=?",(key,))
        blind.cancel(db,False)
    return {"archived":archived}


@app.delete("/api/items/{key}")
def delete(key:str):
    with database() as db:
        if not db.execute("DELETE FROM archived WHERE id=?",(key,)).rowcount:
            raise HTTPException(409,"Archive the item first.")
        storage.forget(db,accounts.uid(),key)
        db.execute("CREATE TABLE IF NOT EXISTS lens_cache(id TEXT PRIMARY KEY,created INTEGER,hits TEXT)")
        db.execute("DELETE FROM lens_cache WHERE id=?",(key,))
        db.execute("DELETE FROM ratings WHERE demo=0 AND instr(combo,?)>0",(key,))
        db.execute("DELETE FROM usage WHERE id=?",(key,))
        db.execute("DELETE FROM cutouts WHERE id=?",(key,))
        db.execute("DELETE FROM reviews WHERE id=?",(key,))
        preferences.purge_history(db)
        db.execute("DELETE FROM comparisons WHERE demo=0")
    visual.cache_clear()
    return {"deleted":key}


def read_photo(key):
    return image(key).body


@app.get("/api/search")
def search(q:str, part:str="", archived:bool=False):
    q = q.strip()
    if not q or len(q)>300:
        raise HTTPException(422,"Enter 1 to 300 characters.")
    with inference.slot():
        from backend import language
        text,negative=language.split_query(q)
        rows=[row for row in items("",part,archived) if not any(styling.excludes(row,p) for p in negative)]
        result,_=hybrid(text,rows,lambda query,items:ranked(query,items,read_photo))
        return result


def expire():
    for user,drafts in list(draft_pools.items()):
        for key,(created,_) in list(drafts.items()):
            if time.monotonic()-created>1800:
                drafts.pop(key,None)
        if not drafts:
            draft_pools.pop(user,None)


def suggest_brand(record):
    from backend.brand_scan import detect
    _, digest = feedback.encoded(record)
    try:
        votes = detect(record["region"].convert("RGB"))
        note = "No supported logo detected." if not votes else "Multiple possible brands. Choose one."
        if votes:
            note = "Check suggestions: "+", ".join(votes)
        if len(votes)==1 and "Review only" not in votes.values():
            note = next(iter(votes.values()))+" match. Check before saving."
    except Exception as exc:
        logging.warning("Logo scan unavailable (%s)",type(exc).__name__)
        votes,note = {}, "Logo scan unavailable. Enter the brand manually."
    brand = next(iter(votes)) if len(votes)==1 and "Review only" not in votes.values() else "Unknown"
    record["predicted"]["Brand"] = brand
    record["menus"]["Brand"] = list(votes)
    with database() as db:
        row = db.execute("SELECT labels,prediction FROM reviews WHERE id=?",(digest,)).fetchone()
    labels = dict(record["predicted"])
    retained = []
    if row:
        saved = vault.unpack("labels",digest,row[0])
        previous = vault.unpack("prediction",digest,row[1]).get("predicted",{})
        # Match only this account's exact crop. Never copy a stale automatic
        # type over a new model prediction. Let the user review retained edits.
        for field, value in saved.items():
            if field not in labels or value == "Unknown" or value == labels[field]:
                continue
            if field == "Brand":
                note = "Saved brand kept. New scan suggested "+brand+"."
            elif field not in previous or previous[field] == value:
                continue
            labels[field] = value
            retained.append(field)
    return labels,note,retained


@app.post("/api/scan")
def scan(photo:bytes=File(), mode:Literal["Auto","Single item","Top","Bottom","Outfit"]=Form("Auto"),
         waist:float | None=Form(None,ge=.05,le=.95), full:bool=Form(False)):
    if accounts.PILOT:raise HTTPException(403,"Use the private scan queue.")
    return compute_scan(photo,mode,waist,full,None)


def compute_scan(photo,mode,waist,full,drafts):
    with inference.slot(),lock:
        im = decode(photo)
        from backend.palette import remove
        from backend.garment_masks import analyze
        from backend.attributes import attributes
        if mode=="Auto":
            from backend.auto_scan import detect
            split,records=detect(im,None,full)
        else:
            cut=remove(im)
            split,palette,parsed=analyze(im,cut,mode,waist)
            records=attributes(im,mode,split,full,palette,cut)
            if parsed:
                for record in records:
                    record["evidence"]["Segmentation"]=dict(label="Garment masks",accepted=True,
                        confidence=round(parsed["confidence"],3))
            cutouts.attach(records,im,cut,parsed)
        if os.getenv("DS_ML_LOCK"):
            inference.release_models()
        expire()
        if drafts is None:drafts=draft_pools[accounts.uid()]
        results=[]
        for record in records:
            while len(drafts)>=10:
                drafts.pop(next(iter(drafts)))
            key=secrets.token_urlsafe(20)
            labels,note,retained=suggest_brand(record)
            drafts[key]=(time.monotonic(),record)
            results.append(dict({k:v for k,v in record.items() if k!="region"},
                                id=key,image=f"/api/drafts/{key}/image",labels=labels,brand_note=note,retained=retained,
                                cutout=record["region"].mode=="RGBA"))
        return dict(waist=split,items=results)


@app.get("/api/drafts/{key}/image")
def preview(key:str, display:bool=False):
    with lock:
        expire()
        drafts=draft_pools[accounts.uid()]
        record=drafts[key][1] if key in drafts else scanqueue.draft(key)
        buf=io.BytesIO()
        if display:
            png=cutouts.render(record["region"])
            if png:
                return Response(png,media_type="image/png")
        record["region"].convert("RGB").save(buf,"JPEG",quality=88)
        return Response(buf.getvalue(),media_type="image/jpeg")


@app.post("/api/drafts/{key}")
def accept(key:str, labels:dict[str,str], display:bool=False):
    with lock:
        expire()
        drafts=draft_pools[accounts.uid()]
        record=drafts[key][1] if key in drafts else scanqueue.draft(key)
        png=cutouts.render(record["region"]) if display else None
        count=feedback.save(record,validate(labels,record["predicted"]),database,display=png or b"")
        if key in drafts:del drafts[key]
        else:scanqueue.forget(key)
        return {"total":count,"id":feedback.encoded(record)[1]}



def decode(photo):
    if len(photo)>12_000_000:
        raise HTTPException(413,"Choose a photo under 12 MB.")
    try:
        with Image.open(io.BytesIO(photo),formats=["JPEG","PNG","WEBP"]) as source:
            if source.width*source.height>50_000_000 or min(source.size)<32:
                raise ValueError()
            source.draft("RGB",(1600,1600))
            im=ImageOps.exif_transpose(source).convert("RGB")
            im.thumbnail((1600,1600))
    except (OSError,ValueError,Image.DecompressionBombError):
        raise HTTPException(422,"Choose a valid JPG, PNG or WebP up to 50 megapixels.")
    return im


@app.post("/api/tag")
def tag(photo:bytes=File()):
    with inference.slot():
        return read_tag(decode(photo))


@app.post("/api/items/{key}/inspect/{method}")
def inspect_item(key:str, method:Literal["fashion","logo","describe"]):
    import subprocess
    with inference.slot():
        raw = read_photo(key)
        inference.release_models()
        try:
            result = subprocess.run([sys.executable,"-m","backend.inspect_local",method],
                input=raw,cwd=ROOT,capture_output=True,timeout=210,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if result.returncode:
                raise HTTPException(503,"Local model failed. Check the model files and available memory.")
            return json.loads(result.stdout.splitlines()[-1])
        except subprocess.TimeoutExpired:
            raise HTTPException(504,"Local inference timed out.")


@app.post("/api/items/{key}/lens")
def lens_search(key:str, consent:bool):
    if accounts.PILOT:raise HTTPException(403,"Online lookup is disabled in this study.")
    if not consent:
        raise HTTPException(403,'Confirm image sharing first.')
    if accounts.uid()!="owner":raise HTTPException(403,"Online lookup is reserved for the local owner.")
    from backend.lens import lookup
    return lookup(key,database,read_photo)

from backend import outfits as styling


def catalog(demo):
    if demo:
        path=styling.DEMO/"items.json"
        if not path.exists():
            raise HTTPException(409,"Build the sample wardrobe with make_demo.py.")
        return json.loads(path.read_text())
    return items()


def outfit_photo(key):
    if key.startswith("demo-") and key[5:].isdigit():
        return (styling.DEMO/(key+".jpg")).read_bytes()
    return read_photo(key)


@app.get("/api/demo/{key}")
def sample(key:str):
    if key not in {r["id"] for r in catalog(True)}:
        raise HTTPException(404,"Unknown example")
    return Response(outfit_photo(key),media_type="image/jpeg")


@app.get("/api/memory")
def memory(demo:bool=False):
    with database() as db:
        state=preferences.read(db,demo)
    if not state:return {"enabled":False}
    return dict(enabled=True,profile=state["profile"],turns=state["turns"],recent=len(state["recent"]))


@app.put("/api/memory")
def set_memory(profile:preferences.Profile,demo:bool=False):
    with database() as db:
        preferences.configure(db,demo,profile)
        blind.cancel(db,demo)
    return memory(demo)


@app.delete("/api/memory")
def clear_memory(demo:bool=False,votes:bool=False):
    with database() as db:
        db.execute("DELETE FROM style_memory WHERE demo=?",(int(demo),))
        db.execute("DELETE FROM comparisons WHERE demo=?",(int(demo),))
        if votes:db.execute("DELETE FROM ratings WHERE demo=?",(int(demo),))
    return {"enabled":False}


@app.post("/api/outfits")
def outfits(request:styling.Request):
    with database() as db:
        state=preferences.read(db,request.demo)
    report=rank_outfits(request,state)
    if state and request.personalize and request.rotate and report["outfits"]:
        with database() as db:
            preferences.remember(db,request.demo,state,report["outfits"][0]["ids"])
    return report


def rank_outfits(request,state,trial=False):
    with inference.slot() if request.ai else nullcontext():
        rows=catalog(request.demo)
        with database() as db:
            refs=[vault.unseal("style",k,v) for k,v in db.execute("SELECT id,vector FROM inspiration")] if request.ai and request.inspiration else []
            history=taste.read(db,request.demo,rows)
            if trial:
                before=blind.load(db,request.demo)[0]
                if not history:
                    return dict(message="Like or dislike an outfit first to compare rankings.")
        try:
            result=styling.recommend(request,rows,history,outfit_photo,refs,state,trial=trial)
            if not trial:
                result["needsReview"]=sum(bool(row.get("reviewType")) for row in rows)
                return result
            report,scores=result
            if report["missing"]:
                return dict(message="Missing eligible garments for this request.")
            with database() as db:
                current=preferences.read(db,request.demo)
                if (blind.load(db,request.demo)[0]!=before or
                    (current or {}).get("revision")!=(state or {}).get("revision") or
                    taste.read(db,request.demo,rows)!=history):
                    raise HTTPException(409,"Wardrobe changed. Start a new comparison.")
                return blind.start(db,request.demo,scores,{r["id"]:r for r in rows})
        except (OSError,RuntimeError,MemoryError,ImportError):
            raise HTTPException(503,"Local AI unavailable. Switch to Rules and try again.") from None


@app.post("/api/outfits/swap")
def swap_piece(request:styling.Swap):
    """One slot can change. Resolve every ID against this account's active catalog."""
    keys=request.ids
    if request.index>=len(keys):
        raise HTTPException(422,"Select an existing piece.")
    slots=["Top","Bottom","Shoes"][:len(keys)]
    rows=catalog(request.demo)
    by_id={row["id"]:styling.slot(row) for row in rows}
    if any(by_id.get(key)!=slot for key,slot in zip(keys,slots)):
        raise HTTPException(404,"That outfit is no longer available. Refresh Today.")
    brief=styling.Request(demo=request.demo,ai=request.ai,shoes=len(keys)==3)
    brief._pins={s:{k} for i,(s,k) in enumerate(zip(slots,keys)) if i!=request.index}
    brief._omit={keys[request.index]}
    if len(keys)==2:
        brief._omit.update(k for k,s in by_id.items() if s=="Shoes")
    brief._all_variants=True
    with database() as db:
        state=preferences.read(db,request.demo)
    result=rank_outfits(brief,state)
    return {"outfits":[look for look in result["outfits"]
            if len(look["ids"])==len(keys) and
            all((k!=keys[i])==(i==request.index) for i,k in enumerate(look["ids"]))]}


@app.post("/api/outfits/compare")
def compare_rankers(request:styling.Request):
    with database() as db:
        state=preferences.read(db,request.demo)
    return rank_outfits(request.model_copy(update={"personalize":True,"ai":True}),state,trial=True)


@app.post("/api/outfits/choose")
def choose_ranker(pick:blind.Pick):
    with database() as db:
        return blind.choose(db,pick)


@app.post("/api/outfits/vote")
def vote(data:styling.Vote):
    lookup={r["id"]:r for r in catalog(data.demo)}
    if any(key not in lookup for key in data.ids):
        raise HTTPException(404,"A garment is no longer available.")
    rows=[lookup[key] for key in data.ids]
    if list(map(styling.slot,rows))!=["Top","Bottom","Shoes"][:len(rows)]:
        raise HTTPException(422,"Choose a top, a bottom and optional shoes.")
    key=":".join(data.ids)
    with database() as db:
        if data.value:
            db.execute("INSERT INTO ratings(demo,combo,features,vote) VALUES(?,?,?,?) ON CONFLICT(demo,combo) DO UPDATE SET vote=excluded.vote,features=excluded.features,updated=CURRENT_TIMESTAMP",
                (int(data.demo),key,vault.pack("rating",f"{int(data.demo)}:{key}",sorted(styling.features(rows))),data.value))
        else:
            db.execute("DELETE FROM ratings WHERE demo=? AND combo=?",(int(data.demo),key))
        blind.cancel(db,data.demo)
    return {"vote":data.value}

from fastapi import UploadFile
from backend import inspiration


@app.get("/api/inspiration")
def references():
    with database() as db:
        return [key for key, in db.execute("SELECT id FROM inspiration ORDER BY rowid DESC")]


@app.post("/api/inspiration")
def add_references(files:list[UploadFile]):
    with inference.slot(),database() as db:
        return inspiration.store(db,files)


@app.get("/api/inspiration/{key}")
def reference(key:str):
    with database() as db:
        row=db.execute("SELECT jpeg FROM inspiration WHERE id=?",(key,)).fetchone()
    if not row:
        raise HTTPException(404)
    return Response(vault.unseal("reference",key,row[0]),media_type="image/jpeg")


@app.delete("/api/inspiration/{key}")
def remove_reference(key:str):
    with database() as db:
        storage.forget(db,accounts.uid(),key)
        db.execute("DELETE FROM inspiration WHERE id=?",(key,))
    return {"removed":key}

from backend import stylist
assistant_lock=threading.Lock()


@app.post("/api/stylist")
def stylist_answer(req:stylist.Question):
    if not req.question.strip():
        raise HTTPException(422,"Enter a wardrobe question.")
    if not assistant_lock.acquire(blocking=False):
        raise HTTPException(409,"The stylist is already working on a question.")
    try:
        def retrieve(q,rows):
            with inference.slot():
                return ranked(q,rows,outfit_photo)
        def model(*args):
            with inference.slot():
                return stylist.complete(*args)
        def usage():
            with database() as db:
                return {k:(p,w) for k,p,w in db.execute("SELECT id,price,wears FROM usage")}
        def similar(seed,rows):
            with inference.slot():
                v=visual(seed["id"],outfit_photo)
                return sorted(rows,key=lambda r:float(v@visual(r["id"],outfit_photo)),reverse=True)
        with database() as db:
            state=preferences.read(db,req.demo)
        result=stylist.ask(req,catalog(req.demo),retrieve,
                               lambda brief:rank_outfits(brief,state),model=model,state=state,usage=usage,similar=similar)
        if state:
            rotate=req.personalize and result["action"] in ("rank","compare") and result["looks"]
            ids=[result["sources"][i-1]["id"] for i in result["looks"][0]["items"]] if rotate else []
            turn=dict(question=req.question,answer=result["answer"][:800],
                      context=result.pop("context",req.question),weather=result["weather"],
                      sources=[s["id"] for s in result["sources"]],**result.pop("_turn",{}))
            with database() as db:
                preferences.remember(db,req.demo,state,ids,turn)
        return result
    finally:
        assistant_lock.release()

from backend import piece_chat


@app.post("/api/stylist/piece")
def style_piece(turn:piece_chat.Turn):
    rows=catalog(False)
    if turn.draft:
        with lock:
            expire()
            entry=draft_pools[accounts.uid()].get(turn.key)
            record=entry[1] if entry else scanqueue.draft(turn.key)
            raw,digest=feedback.encoded(record)
        rows=[r for r in rows if r["id"]!=digest]
        labels=validate(turn.labels,record["predicted"])
        anchor=dict(id="draft-"+turn.key,part=record["part"],labels=labels,
                    image=f"/api/drafts/{turn.key}/image?display=true")
    else:
        anchor=next((r for r in rows if r["id"]==turn.key),None)
        if not anchor:raise HTTPException(404,"This piece is no longer available.")
    def read(key):
        if turn.draft and key==anchor["id"]:return raw
        return outfit_photo(key)
    with database() as db:
        state=preferences.read(db,False)
        history=taste.read(db,False,rows)
    with inference.slot():
        return piece_chat.chat(turn,anchor,rows,history,read,state)


from backend import intelligence as intel


@app.put("/api/items/{key}/usage")
def save_usage(key:str, data:intel.Usage):
    with database() as db:
        if not db.execute("SELECT 1 FROM reviews WHERE id=?",(key,)).fetchone():
            raise HTTPException(404,"Unknown garment")
        db.execute("INSERT INTO usage VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET price=excluded.price,wears=excluded.wears,grams=excluded.grams",(key,data.price,data.wears,data.grams))
    return data


@app.post("/api/intelligence")
def intelligence(plan:intel.Plan):
    with inference.slot(),lock:
        rows=catalog(plan.demo)
        candidate=None
        if plan.mode=="buy":
            expire()
            drafts=draft_pools[accounts.uid()]
            record=drafts[plan.draft][1] if plan.draft in drafts else scanqueue.draft(plan.draft)
            labels=validate(plan.labels,record["predicted"])
            candidate=dict(id=plan.draft,labels=labels,part=record["part"],
                           image=f"/api/drafts/{plan.draft}/image")
            if styling.slot(candidate) not in ("Top","Bottom"):
                raise HTTPException(422,"Select a top or bottom and check the type.")
            raw,digest=feedback.encoded(record)
            if any(r["id"]==digest for r in rows):
                raise HTTPException(409,"That exact photo is already in your wardrobe.")
        with database() as db:
            usage={} if plan.demo else {k:(p,w,g) for k,p,w,g in db.execute("SELECT * FROM usage")}
            history=taste.read(db,plan.demo,rows)
        def read(key):
            return raw if key==plan.draft else outfit_photo(key)
        try:
            return intel.analyze(plan,rows,read if candidate else outfit_photo,history,usage,candidate)
        finally:
            if candidate:visual.cache_clear()

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


@app.exception_handler(RequestValidationError)
async def invalid_input(request,exc):
    return JSONResponse({"detail":"Check the submitted fields and file limits."},status_code=422)


@app.post("/api/jobs/scan",status_code=202)
def enqueue(photo:bytes=File(), mode:Literal["Auto","Single item","Top","Bottom","Outfit"]=Form("Auto"),
            waist:float|None=Form(None,ge=.05,le=.95),full:bool=Form(False)):
    return scanqueue.enqueue(photo,mode,waist,full)


@app.get("/api/jobs/{key}")
def poll(key:str):
    return scanqueue.poll(key)
