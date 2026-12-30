"""Restart, redelivery, retention and ciphertext checks with synthetic records."""
import os
import secrets
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PIL import Image
from fastapi import HTTPException
from cryptography.exceptions import InvalidTag
from backend import accounts
from backend import scanqueue as queue
from backend import vault
from backend import wardrobe as w


def missing(call):
    try:call()
    except HTTPException as e:
        assert e.status_code==404
    else:raise AssertionError("Expected a missing record")


def verify():
    owner=secrets.token_hex(16)
    ctx=accounts.USER.set(owner)
    key=secrets.token_hex(16)
    photo=b"private test upload"
    labels={"Type":"Test garment","Color":"Test green"}
    def scan(raw,mode,waist,full,drafts):
        assert raw==photo and accounts.uid()==owner
        record=dict(region=Image.new("RGB",(80,80),"green"),part="Top",predicted=labels,
                    hex="#008000",alternatives={})
        drafts[key]=(time.monotonic(),record)
        return {"items":[{"id":key,"labels":labels}]}
    try:
        job=queue.enqueue(photo,"Top",None,False)["job"]
        row=queue.claim()
        assert row[0]==job and photo not in row[3]
        assert queue.claim() is None
        with queue.database() as db:
            db.execute("UPDATE jobs SET lease=0")
        vault._cipher.cache_clear()
        assert queue.process(scan)
        assert not queue.process(scan)
        with queue.database() as db:
            assert db.execute("SELECT photo,attempts FROM jobs").fetchone()==(None,2)
        assert queue.poll(job)["state"]=="done"
        accounts.USER.set(secrets.token_hex(16))
        missing(lambda:queue.draft(key))
        missing(lambda:queue.poll(job))
        try:vault.unseal("upload",job,row[3])
        except InvalidTag:pass
        else:raise AssertionError("Account substitution accepted")
        accounts.USER.set(owner)
        vault._cipher.cache_clear()
        assert w.preview(key).body
        assert w.accept(key,labels)["total"]==1
        missing(lambda:queue.draft(key))
        assert w.items()[0]["labels"]["Color"]=="Test green"
        with w.database() as db:
            png,text=db.execute("SELECT png,labels FROM reviews").fetchone()
            assert png.startswith(vault.MAGIC) and "Test green" not in text
        assert w.read_photo(w.items()[0]["id"]).startswith(b"\x89PNG")
        with queue.database() as db:
            queue.clean(db,time.time()+901)
        missing(lambda:queue.poll(job))
        print("Restart, retry, encrypted preview, ownership and retention checks passed")
    finally:
        accounts.USER.reset(ctx)


if __name__=="__main__":
    if os.getenv("DS_POSTGRES") or os.getenv("DS_REDIS"):raise SystemExit("Use disposable local storage")
    with TemporaryDirectory() as tmp, patch.object(accounts,"HOME",Path(tmp)):
        verify()
