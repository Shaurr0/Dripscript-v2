"""Single-host durable scan queue. SQLite leases fence interrupted workers."""
import io
import json
import logging
import secrets
import sqlite3
import time
import threading
from contextlib import closing,contextmanager
from fastapi import HTTPException
from PIL import Image
from backend import accounts
from backend import vault

# Only a scheduling hint. SQLite remains the durable source of truth.
wake = threading.Event()


@contextmanager
def database():
    accounts.HOME.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(accounts.HOME/"scans.sqlite3",timeout=10)) as db,db:
        db.execute("""CREATE TABLE IF NOT EXISTS jobs(
           id TEXT PRIMARY KEY, owner TEXT, created REAL, lease REAL, attempts INTEGER,
           photo BLOB, params TEXT, result TEXT, finished REAL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS previews(
           id TEXT PRIMARY KEY, owner TEXT, expires REAL, metadata TEXT, crop BLOB)""")
        yield db


def clean(db,now):
    db.execute("DELETE FROM jobs WHERE finished<? OR created<?",(now-900,now-3600))
    db.execute("DELETE FROM previews WHERE expires<=?",(now,))
    db.execute("""UPDATE jobs SET finished=?,photo=NULL WHERE finished IS NULL
                  AND attempts>=3 AND lease<=?""",(now,now))


def enqueue(photo,mode,waist,full):
    if len(photo)>12_000_000:raise HTTPException(413,"Choose a photo under 12 MB.")
    user=accounts.uid()
    key=secrets.token_urlsafe(24)
    encrypted=vault.seal("upload",key,photo)
    now=time.time()
    with database() as db:
        clean(db,now)
        busy=db.execute("SELECT owner FROM jobs WHERE finished IS NULL").fetchall()
        if (user,) in busy or len(busy)>=6 or db.execute("SELECT count(*) FROM jobs").fetchone()[0]>=100:
            raise HTTPException(429,"Scanner busy. Try again shortly.")
        db.execute("INSERT INTO jobs VALUES(?,?,?,0,0,?,?,NULL,NULL)",
                   (key,user,now,encrypted,json.dumps([mode,waist,full])))
    wake.set()  # Notify only after the job has committed.
    return {"job":key}


def claim():
    now=time.time()
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        clean(db,now)
        row=db.execute("""SELECT id,owner,attempts,photo,params FROM jobs WHERE finished IS NULL
                          AND lease<=? ORDER BY created LIMIT 1""",(now,)).fetchone()
        if row:
            db.execute("UPDATE jobs SET lease=?,attempts=attempts+1 WHERE id=?",(now+360,row[0]))
        return row


def process(scan):
    row=claim()
    if not row:return False
    key,user,prior,encrypted,params=row
    ctx=accounts.USER.set(user)
    try:
        records={}
        output=scan(vault.unseal("upload",key,encrypted),*json.loads(params),records)
        result=vault.pack("result",key,output)
        previews=[]
        for item,(_,record) in records.items():
            image=io.BytesIO()
            record["region"].save(image,"PNG")
            meta={k:v for k,v in record.items() if k!="region"}
            previews.append((item,user,time.time()+1800,vault.pack("draft",item,meta),
                             vault.seal("crop",item,image.getvalue())))
    except Exception:
        logging.getLogger("uvicorn.error").error("Local scan failed")
        result,previews=None,[]
    finally:
        accounts.USER.reset(ctx)
    with database() as db:
        changed=db.execute("""UPDATE jobs SET photo=NULL,result=?,finished=?
            WHERE id=? AND attempts=? AND finished IS NULL""",(result,time.time(),key,prior+1))
        if changed.rowcount:
            db.executemany("INSERT INTO previews VALUES(?,?,?,?,?)",previews)
            db.execute("""DELETE FROM previews WHERE owner=? AND id NOT IN
                (SELECT id FROM previews WHERE owner=? ORDER BY expires DESC LIMIT 10)""",(user,user))
    return True


def poll(key):
    with database() as db:
        row=db.execute("""SELECT finished,result FROM jobs WHERE id=? AND owner=?
                      AND (finished IS NULL OR finished>?)""",(key,accounts.uid(),time.time()-900)).fetchone()
    if not row:raise HTTPException(404,"Job not found")
    if not row[0]:return {"state":"pending"}
    if not row[1]:raise HTTPException(422,"Scan failed. Check your photo and local models.")
    return {"state":"done","result":vault.unpack("result",key,row[1])}


def draft(key):
    with database() as db:
        row=db.execute("SELECT metadata,crop FROM previews WHERE id=? AND owner=? AND expires>?",
                       (key,accounts.uid(),time.time())).fetchone()
    if not row:raise HTTPException(404,"Scan expired. Scan again.")
    record=vault.unpack("draft",key,row[0])
    with Image.open(io.BytesIO(vault.unseal("crop",key,row[1]))) as image:
        record["region"]=image.copy()
    return record


def forget(key):
    with database() as db:
        db.execute("DELETE FROM previews WHERE owner=? AND id=?",(accounts.uid(),key))


def run(scan,stop,marker=None,*,isolated=False):
    while not stop.is_set():
        try:
            wake.clear()
            if isolated:
                # Only launch a child when a job is due. Its model allocations
                # are released on exit, including native library caches.
                import subprocess
                import sys
                with database() as db:
                    now=time.time()
                    clean(db,now)
                    processed=db.execute("SELECT 1 FROM jobs WHERE finished IS NULL AND lease<=? LIMIT 1",
                                         (now,)).fetchone() is not None
                if processed:
                    try:
                        subprocess.run([sys.executable,"-m","backend.worker","--once"],check=True,timeout=350)
                    except subprocess.SubprocessError:
                        logging.getLogger("uvicorn.error").error("Scan worker interrupted, retrying after lease")
                        stop.wait(3)
            else:
                processed=process(scan)
            if marker:marker.touch()
            if not processed and not stop.is_set():
                # External workers cannot receive the in-process notification.
                (stop if isolated else wake).wait(1)
        except sqlite3.OperationalError:
            logging.getLogger("uvicorn.error").warning("Scanner storage unavailable, retrying")
            stop.wait(3)
