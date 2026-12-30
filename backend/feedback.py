from backend.tags import FIELDS
import hashlib
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

DB = Path(__file__).parent.parent/"data/reviews.sqlite3"


def save(record, labels, storage=None, *, display=None):
    from backend import vault, accounts
    user=accounts.uid() if storage else "owner"
    if set(labels)!=set(record["predicted"]) or any(not v.strip() for v in labels.values()):
        raise ValueError("Fill every field or select Unknown.")
    raw, key = encoded(record)
    metadata = {k:record[k] for k in ("part","predicted","alternatives","hex")}
    metadata["evidence"]=record.get("evidence",{})
    metadata["model"] = "openclip-vit-b32-probes-v1" if metadata["evidence"] else "openclip-vit-b32-attributes-v1"
    if "Product" in metadata["evidence"] or "Routing" in metadata["evidence"]:
        metadata["model"] = "openclip-vit-b32-category-check-v1"
    with (storage or local_db)() as db:
        previous = db.execute("SELECT labels,prediction FROM reviews WHERE id=?", (key,)).fetchone()
        if previous:
            saved = vault.unpack("labels",key,previous[0],user)
            # Keep a bounded first prediction for evaluation. Current labels,
            # model evidence and part must always describe the same review.
            original = vault.unpack("prediction",key,previous[1],user)
            metadata["firstScan"] = original.get("firstScan",original)
            labels = {**{k:saved[k] for k in FIELDS if k in saved}, **labels}
        db.execute("""INSERT INTO reviews(id,png,prediction,labels) VALUES(?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET png=excluded.png, prediction=excluded.prediction,
            labels=excluded.labels, reviewed_at=CURRENT_TIMESTAMP""",
            (key,vault.seal("photo",key,raw,user),vault.pack("prediction",key,metadata,user),
             vault.pack("labels",key,labels,user)))
        if display is not None:
            if display:
                db.execute("""INSERT INTO cutouts(id,png) VALUES(?,?)
                    ON CONFLICT(id) DO UPDATE SET png=excluded.png""",
                    (key,vault.seal("cutout",key,display,user)))
            else:
                db.execute("DELETE FROM cutouts WHERE id=?", (key,))
        return db.execute("SELECT count(*) FROM reviews").fetchone()[0]


def encoded(record):
    buf = io.BytesIO()
    region = record["region"].convert("RGB")
    region.info.clear()
    region.save(buf,"PNG")
    raw = buf.getvalue()
    key = hashlib.sha256(raw).hexdigest()
    return raw, key


from contextlib import contextmanager

@contextmanager
def local_db():
    DB.parent.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS reviews(
            id TEXT PRIMARY KEY, png BLOB NOT NULL, prediction TEXT NOT NULL,
            labels TEXT NOT NULL, reviewed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        yield db
