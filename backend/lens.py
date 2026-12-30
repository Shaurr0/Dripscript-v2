import io, json, threading, time
from urllib.parse import urlparse
from PIL import Image
import requests
from fastapi import HTTPException
from backend.lens_key import load_key

mutex = threading.Lock()


def request_matches(raw, secret):
    photo = Image.open(io.BytesIO(raw)).convert("RGB")
    photo.thumbnail((1200,1200))
    buf = io.BytesIO()
    photo.save(buf, "JPEG", quality=90)
    upload = requests.post("https://serpapi.com/image", data={"api_key":secret},
        files={"image":("garment.jpg",buf.getvalue(),"image/jpeg")},timeout=(8,35),allow_redirects=False)
    upload.raise_for_status()
    token = upload.json()["image_id"]
    response = requests.get("https://serpapi.com/search.json", params={
        "engine":"google_lens","type":"visual_matches","image_id":token,"api_key":secret,
        "hl":"en","country":"in"},timeout=(8,55),allow_redirects=False)
    response.raise_for_status()
    data = response.json()
    if data.get("error") or data.get("search_metadata",{}).get("status")!="Success":
        raise ValueError("Incomplete search")
    results = []
    for hit in data.get("visual_matches",[])[:12]:
        url = hit.get("link") or ""
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or secret in url:
            continue
        price = hit.get("price")
        results.append(dict(title=str(hit.get("title") or parsed.hostname)[:180],url=url,
            source=parsed.hostname,price=price.get("value","") if isinstance(price,dict) else ""))
    return results


def lookup(key, database, read):
    with mutex:
        raw = read(key)
        now = int(time.time())
        with database() as db:
            db.execute("CREATE TABLE IF NOT EXISTS lens_cache(id TEXT PRIMARY KEY, created INTEGER, hits TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS lens_count(month TEXT PRIMARY KEY, used INTEGER)")
            db.execute("DELETE FROM lens_cache WHERE created<?",(now-86400,))
            row = db.execute("SELECT hits FROM lens_cache WHERE id=?",(key,)).fetchone()
            if row:
                return dict(cached=True, matches=json.loads(row[0]))
            try:
                secret = load_key()
            except (OSError,ValueError):
                raise HTTPException(409,"Run Setup-SerpApi.cmd first, then retry.") from None
            month = time.strftime("%Y-%m")
            db.execute("INSERT INTO lens_count VALUES(?,0) ON CONFLICT DO NOTHING",(month,))
            if not db.execute("UPDATE lens_count SET used=used+1 WHERE month=? AND used<50",(month,)).rowcount:
                raise HTTPException(429,"DripScript monthly limit reached (50 attempts).")
        try:
            hits = request_matches(raw,secret)
        except requests.HTTPError as exc:
            status=exc.response.status_code
            raise HTTPException(502,f"SerpApi returned HTTP {status}. Check your key and quota.") from None
        except (requests.RequestException,ValueError,KeyError,TypeError,AttributeError):
            raise HTTPException(502,"Search unavailable. Check your connection or SerpApi account.") from None
        with database() as db:
            db.execute("INSERT INTO lens_cache VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET created=excluded.created,hits=excluded.hits",(key,now,json.dumps(hits)))
        return dict(cached=False,matches=hits)
