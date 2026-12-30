"""Request-scoped identities and revocable local sessions."""
import hashlib, os, secrets, sqlite3, threading, time
from typing import Literal
from contextvars import ContextVar
from contextlib import contextmanager, closing
from collections import defaultdict, deque
from pathlib import Path
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr

HOME=Path(__file__).parent.parent/"data"
USER=ContextVar("wardrobe_identity",default=None)
COOKIE="ds_session"
SECURE=os.getenv("DS_SECURE")=="1"
PILOT=os.getenv("DS_PILOT")=="1"
hasher=PasswordHasher()
limits=defaultdict(deque)
guard=threading.Lock()
setup_secret=None


def uid():
    account=USER.get()
    if account is None: raise RuntimeError("Account required")
    return account


@contextmanager
def auth_db():
    HOME.mkdir(exist_ok=True)
    with closing(sqlite3.connect(HOME/"accounts.sqlite3")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY,name TEXT UNIQUE,hash TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS sessions(digest TEXT PRIMARY KEY,uid TEXT,expires REAL)")
        db.execute("CREATE TABLE IF NOT EXISTS recovery(uid TEXT PRIMARY KEY,digest TEXT NOT NULL)")
        if PILOT:
            db.execute("CREATE TABLE IF NOT EXISTS invites(digest TEXT PRIMARY KEY,expires REAL NOT NULL)")
        yield db


def issue_invite():
    if not PILOT:
        raise RuntimeError("Enable pilot mode before issuing an invitation")
    code=secrets.token_urlsafe(24)
    with auth_db() as db:
        db.execute("DELETE FROM invites WHERE expires<=?",(time.time(),))
        db.execute("INSERT INTO invites VALUES(?,?)",(digest(code),time.time()+86400))
    return code


def owner_setup():
    global setup_secret
    if PILOT:return ""
    with auth_db() as db:
        if not db.execute("SELECT 1 FROM users WHERE id='owner'").fetchone():
            setup_secret=secrets.token_urlsafe(32)
            return "#setup="+setup_secret
    return ""


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def tab_id(request):
    # Separate identifier for stale-tab checks. Never expose the bearer cookie.
    return digest("tab:"+request.cookies[COOKIE])


def resolve(request):
    token=request.cookies.get(COOKIE)
    if not token:return None
    with auth_db() as db:
        row=db.execute("SELECT uid FROM sessions WHERE digest=? AND expires>?",(digest(token),time.time())).fetchone()
    return row[0] if row else None


def allowed(key,limit):
    with guard:
        now=time.monotonic()
        bucket=limits[key]
        while bucket and bucket[0]<now-60:bucket.popleft()
        if len(bucket)>=limit:return False
        bucket.append(now)
        return True


class Credentials(BaseModel):
    name:str=Field(pattern=r"^[a-zA-Z0-9_.-]{3,32}$")
    password:SecretStr=Field(min_length=12,max_length=128)
    setup:SecretStr=Field(default=SecretStr(""),max_length=100)
    code:SecretStr=Field(default=SecretStr(""),max_length=100)


class SecurityChange(BaseModel):
    action: Literal["code", "password", "revoke"]
    current: SecretStr = Field(min_length=12, max_length=128)
    new_password: SecretStr | None = Field(default=None, min_length=12, max_length=128)


def replace_password(db, account, password):
    db.execute("UPDATE users SET hash=? WHERE id=?", (hasher.hash(password), account))
    db.execute("DELETE FROM recovery WHERE uid=?", (account,))
    db.execute("DELETE FROM sessions WHERE uid=?", (account,))


def install(app):
    @app.post("/auth/{action}")
    def auth(action:str, body:Credentials, request:Request, response:Response):
        global setup_secret
        name=body.name.lower()
        password=body.password.get_secret_value()
        if resolve(request):
            raise HTTPException(409,"Sign out first.")
        with auth_db() as db:
            db.execute("DELETE FROM sessions WHERE expires<=?",(time.time(),))
            if action=="login":
                row=db.execute("SELECT id,hash FROM users WHERE name=?",(name,)).fetchone()
                if not row:
                    hasher.hash(password)
                    raise HTTPException(401,"Invalid username or password.")
                account,encoded=row
                try:hasher.verify(encoded,password)
                except VerificationError:raise HTTPException(401,"Invalid username or password.")
            elif action=="recover":
                # The write above serializes recovery attempts, including reuse of the same code.
                row=db.execute("""SELECT users.id,recovery.digest FROM users
                    JOIN recovery ON users.id=recovery.uid WHERE users.name=?""",(name,)).fetchone()
                if not row or not secrets.compare_digest(row[1],digest(body.code.get_secret_value().strip())):
                    raise HTTPException(401,"Invalid username or recovery code.")
                account=row[0]
                replace_password(db,account,password)
            elif action in ("register","setup"):
                if PILOT:
                    if action!="register":
                        raise HTTPException(403,"Owner setup is disabled.")
                    # Consume in the same transaction as registration. A duplicate
                    # username rolls the deletion back. Only a digest is retained.
                    used=db.execute("DELETE FROM invites WHERE digest=? AND expires>?",
                                    (digest(body.code.get_secret_value().strip()),time.time()))
                    if used.rowcount!=1:
                        raise HTTPException(403,"Check your invitation code or request a new one.")
                if action=="setup":
                    if not setup_secret or not secrets.compare_digest(setup_secret.encode(),body.setup.get_secret_value().encode()):
                        raise HTTPException(403,"Restart the local launcher to set up the owner.")
                    account="owner"
                else:
                    account=secrets.token_hex(16)
                try:db.execute("INSERT INTO users VALUES(?,?,?)",(account,name,hasher.hash(password)))
                except sqlite3.IntegrityError:raise HTTPException(409,"Account already exists.")
                if action=="setup":setup_secret=None
            else:raise HTTPException(404)
            token=secrets.token_urlsafe(32)
            db.execute("INSERT INTO sessions VALUES(?,?,?)",(digest(token),account,time.time()+28800))
        response.set_cookie(COOKIE,token,httponly=True,samesite="strict",secure=SECURE,max_age=28800)
        return {"name":name}

    @app.post("/api/logout")
    def logout(request:Request,response:Response):
        with auth_db() as db:
            db.execute("DELETE FROM sessions WHERE digest=?",(digest(request.cookies[COOKIE]),))
        response.delete_cookie(COOKIE,secure=SECURE,httponly=True,samesite="strict")
        return {"ok":True}

    @app.get("/api/me")
    def me():
        with auth_db() as db:
            name=db.execute("SELECT name FROM users WHERE id=?",(uid(),)).fetchone()[0]
            sessions=db.execute("SELECT count(*) FROM sessions WHERE uid=? AND expires>?",(uid(),time.time())).fetchone()[0]
            recovery=db.execute("SELECT 1 FROM recovery WHERE uid=?",(uid(),)).fetchone()
            return {"lens":uid()=="owner" and os.name=="nt","name":name,
                    "sessions":sessions,"recovery":bool(recovery)}

    @app.post("/api/security")
    def security(body:SecurityChange, request:Request, response:Response):
        account=uid()
        if not allowed(("security",account),10):
            raise HTTPException(429,"Wait a minute before trying again.")
        with auth_db() as db:
            db.execute("BEGIN IMMEDIATE")
            token=digest(request.cookies[COOKIE])
            row=db.execute("""SELECT hash FROM users JOIN sessions ON users.id=sessions.uid
                WHERE users.id=? AND sessions.digest=? AND expires>?""",(account,token,time.time())).fetchone()
            if not row:
                raise HTTPException(401,"Session expired.")
            try:
                hasher.verify(row[0],body.current.get_secret_value())
            except VerificationError:
                raise HTTPException(403,"Check your current password.") from None
            if body.action=="code":
                code=secrets.token_urlsafe(24)
                db.execute("INSERT OR REPLACE INTO recovery VALUES(?,?)",(account,digest(code)))
                return {"code":code}
            if body.action=="revoke":
                db.execute("DELETE FROM sessions WHERE uid=? AND digest<>?",(account,token))
                return {"ok":True}
            if body.new_password is None or body.current==body.new_password:
                raise HTTPException(422,"Choose a different password of at least 12 characters.")
            replace_password(db,account,body.new_password.get_secret_value())
        response.delete_cookie(COOKIE,secure=SECURE,httponly=True,samesite="strict")
        return {"ok":True}
