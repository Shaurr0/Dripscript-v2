"""Opt-in PostgreSQL storage. Schema comes only from the authenticated account."""
from contextlib import contextmanager
import os,re
from functools import lru_cache

DSN=os.getenv("DS_POSTGRES")
REDIS=os.getenv("DS_REDIS")


class PgStore:
    def __init__(self,conn):
        self.conn=conn

    def execute(self,sql,args=()):
        return self.conn.execute(sql.replace("?", "%s").replace(" BLOB"," BYTEA")
            .replace(" TEXT DEFAULT CURRENT_TIMESTAMP"," TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP")
            .replace("ORDER BY rowid DESC","ORDER BY id DESC")
            .replace("instr(combo,%s)","strpos(combo,%s)"),args)


@contextmanager
def postgres(uid):
    import psycopg
    from psycopg import sql
    if not re.fullmatch("owner|[a-f0-9]{32}",uid):
        raise ValueError("Invalid internal account")
    schema=sql.Identifier("ds_"+uid)
    with psycopg.connect(DSN,connect_timeout=5) as conn:
        # A new user's wardrobe and style board load in parallel. Serialize
        # initial DDL until both schema and tables have committed.
        if not conn.execute("SELECT to_regnamespace(%s)",("ds_"+uid,)).fetchone()[0]:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("ds_"+uid,))
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(schema))
        conn.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(schema))
        conn.execute("CREATE TABLE IF NOT EXISTS embeddings(id TEXT PRIMARY KEY, features public.vector(512))")
        yield PgStore(conn)


@lru_cache(1)
def cache():
    import redis
    return redis.Redis.from_url(REDIS,socket_connect_timeout=1,socket_timeout=1)


def vector(uid,key,compute):
    if not uid or not re.fullmatch("[0-9a-f]{64}",key) or not (DSN or REDIS):
        return compute()
    import numpy as np
    import json
    from backend import vault
    tag=f"ds:clip2:{uid}:{key}"
    if REDIS:
        try:
            value=cache().get(tag)
            if value and value.startswith(vault.MAGIC):
                raw=vault.unseal("embedding",key,value,uid)
                if len(raw)==2048:return np.frombuffer(raw,dtype="<f4").copy()
        except Exception:pass
    value=None
    if DSN:
        with postgres(uid) as db:
            row=db.execute("SELECT features::text FROM embeddings WHERE id=?",(key,)).fetchone()
            if row:value=np.asarray(json.loads(row[0]),dtype="<f4")
    if value is None:
        value=np.asarray(compute(),dtype="<f4")
        if value.shape!=(512,) or not np.isfinite(value).all():
            raise ValueError("Expected 512 finite features")
        if DSN:
            with postgres(uid) as db:
                db.execute("INSERT INTO embeddings VALUES(?,?::public.vector) ON CONFLICT DO NOTHING",
                           (key,json.dumps(value.tolist())))
    if REDIS:
        try:cache().setex(tag,900,vault.seal("embedding",key,value.tobytes(),uid))
        except Exception:pass
    return value


def forget(db,uid,key):
    if DSN:db.execute("DELETE FROM embeddings WHERE id=?",(key,))
    if REDIS:
        try:cache().delete(f"ds:clip2:{uid}:{key}",f"ds:clip1:{uid}:{key}")
        except Exception:pass
