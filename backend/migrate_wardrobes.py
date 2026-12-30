"""Copy a stopped instance's SQLite wardrobes into EMPTY PostgreSQL schemas."""
import sqlite3
from contextlib import closing
from backend import accounts, feedback, storage, wardrobe, vault

TABLES={"reviews":5,"cutouts":2,"archived":1,"ratings":5,"inspiration":3,"usage":4,"style_memory":3,"comparisons":3}


def protected(table,row):
    """Validate the source key and encrypt legacy fields before writing the copy."""
    result=list(row)
    if table=="ratings":
        key=f"{row[0]}:{row[1]}"
        result[2]=vault.pack("rating",key,vault.unpack("rating",key,row[2]))
    fields={"cutouts":((1,"cutout",True),),"reviews":((1,"photo",True),(2,"prediction",False),(3,"labels",False)),
            "inspiration":((1,"reference",True),(2,"style",True)),
            "style_memory":((2,"memory",False),),"comparisons":((2,"comparison",False),)}
    for index,name,binary in fields.get(table,()):
        decode,encode=(vault.unseal,vault.seal) if binary else (vault.unpack,vault.pack)
        result[index]=encode(name,row[0],decode(name,row[0],row[index]))
    return result


def migrate(uid,source):
    token=accounts.USER.set(uid)
    try:
        with closing(sqlite3.connect(source.as_uri()+"?mode=ro",uri=True)) as old, wardrobe.database() as new:
            for table in TABLES:
                if new.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    raise RuntimeError("Target has data. Migration stopped without merging accounts.")
            for table,n in TABLES.items():
                if not old.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",(table,)).fetchone():
                    continue
                count=0
                marks=",".join(["?"]*n)
                for row in old.execute(f"SELECT * FROM {table}"):
                    new.execute(f"INSERT INTO {table} VALUES({marks})",protected(table,row))
                    count+=1
                if new.execute(f"SELECT count(*) FROM {table}").fetchone()[0]!=count:
                    raise RuntimeError("Row verification failed.")
    finally:
        accounts.USER.reset(token)


if __name__=="__main__":
    if not storage.DSN:raise SystemExit("Configure DS_POSTGRES first.")
    with accounts.auth_db() as auth:
        users=auth.execute("SELECT id FROM users").fetchall()
    for uid, in users:
        path=feedback.DB if uid=="owner" else accounts.HOME/"users"/(uid+".sqlite3")
        if path.exists():migrate(uid,path.resolve())
    print("Migration completed. Original SQLite files retained.")
