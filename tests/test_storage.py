"""Exercise PostgreSQL migration and Redis cache keys using only disposable data."""
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from backend import accounts
from backend import feedback
from backend import storage
from backend import wardrobe
from backend import vault
from backend import blind
from backend import taste
from backend.migrate_wardrobes import migrate


def verify():
    if os.getenv("DS_CI_DISPOSABLE")!="yes" or not storage.DSN or not storage.REDIS:
        raise RuntimeError("Requires a disposable PostgreSQL and Redis environment")
    cache=storage.cache()
    assert cache.ping()
    first, second=secrets.token_hex(16),secrets.token_hex(16)
    labels={"Type":"T-shirt","Color":"Red"}
    record=dict(region=Image.new("RGB",(64,64),"red"),part="Top",
                predicted=labels,alternatives={},hex="#FF0000")
    raw,key=feedback.encoded(record)
    with TemporaryDirectory() as d, patch.object(accounts,"HOME",Path(d)):
        source=Path(d)/"test.sqlite3"
        combo=key+":"+secrets.token_hex(32)
        features=["Top|Color|red","Bottom|Type|jeans"]
        state=dict(totals=dict(tie=1,personal=2,baseline=0),seen=[],pending=None)
        with patch.object(feedback,"DB",source), feedback.local_db() as db:
            import json
            db.execute("INSERT INTO reviews(id,png,prediction,labels) VALUES(?,?,?,?)",
                       (key,raw,json.dumps({"part":"Top"}),json.dumps(labels)))
            db.execute("CREATE TABLE ratings(demo INTEGER,combo TEXT,features TEXT,vote INTEGER,updated TEXT DEFAULT CURRENT_TIMESTAMP)")
            db.execute("INSERT INTO ratings(demo,combo,features,vote) VALUES(0,?,?,1)",(combo,json.dumps(features)))
            db.execute("CREATE TABLE comparisons(demo INTEGER PRIMARY KEY,revision TEXT,data TEXT)")
            encrypted=vault.pack("comparison",0,state,first)
            db.execute("INSERT INTO comparisons VALUES(0,'rev',?)",(encrypted,))
        migrate(first,source)
        try:
            migrate(first,source)
        except RuntimeError as exc:
            assert "Target has data" in str(exc)
        else:
            raise AssertionError("Migration should refuse a nonempty target")
        context=accounts.USER.set(first)
        try:
            assert wardrobe.read_photo(key)==raw
            with wardrobe.database() as db:
                assert db.execute("SELECT png FROM reviews WHERE id=?",(key,)).fetchone()[0]!=raw
                assert db.execute("SELECT features FROM ratings").fetchone()[0].startswith("ds1:")
                active=[{"id":piece} for piece in combo.split(":")]
                assert taste.read(db,False,active)[combo]==(json.dumps(features),1)
                assert not taste.read(db,True,active)
                assert blind.load(db,False)==("rev",state)
                assert db.execute("SELECT data FROM comparisons").fetchone()[0]!=encrypted
            assert wardrobe.items()[0]["labels"]["Color"]=="Red"
            accounts.USER.set(second)
            assert wardrobe.items()==[]
            with wardrobe.database() as db:
                assert not taste.read(db,False,active) and blind.load(db,False)[0] is None
        finally:
            accounts.USER.reset(context)

    def miss():
        raise AssertionError("Unexpected vector recomputation")

    def tag(user):
        return f"ds:clip2:{user}:{key}"

    for uid,index in ((first,1),(second,2)):
        expected=np.eye(1,512,k=index,dtype=np.float32)[0]
        np.testing.assert_array_equal(storage.vector(uid,key,lambda:expected),expected)
        assert 0<cache.ttl(tag(uid))<=900
        assert cache.get(tag(uid))!=expected.tobytes()
        np.testing.assert_array_equal(storage.vector(uid,key,miss),expected)
        cache.delete(tag(uid))
        np.testing.assert_array_equal(storage.vector(uid,key,miss),expected)
    with storage.postgres(first) as db:
        storage.forget(db,first,key)
        assert not db.execute("SELECT 1 FROM embeddings WHERE id=?",(key,)).fetchone()
    assert not cache.exists(tag(first))
    assert storage.vector(second,key,miss)[2]==1
    print("Migration, pgvector and per-user cache checks passed")


if __name__=="__main__":
    with TemporaryDirectory() as keys, patch.object(accounts,"HOME",Path(keys)):
        verify()
