"""Authenticated field encryption scoped to account, record and purpose."""
import base64, json, os, secrets, tempfile
from functools import lru_cache
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from backend import accounts

MAGIC=b"DS-AE1\x00"


@lru_cache(maxsize=4)
def _cipher(home,configured):
    if configured:
        key=bytes.fromhex(Path(configured).read_text(encoding="ascii").strip())
    else:
        home.mkdir(parents=True,exist_ok=True)
        windows=os.name=="nt"
        if windows:
            from backend.lens_key import crypt
        path=home/("wardrobe.dpapi" if windows else "wardrobe.key")
        if not path.exists():
            raw=secrets.token_bytes(32)
            wrapped=crypt(raw,True) if windows else raw
            with tempfile.NamedTemporaryFile(dir=home,delete=False) as f:
                f.write(wrapped)
            try:
                if windows:os.rename(f.name,path)
                else:os.link(f.name,path)
            except FileExistsError:pass
            finally:Path(f.name).unlink(missing_ok=True)
        key=path.read_bytes()
        if windows:key=crypt(key,False)
    if len(key)!=32:raise RuntimeError("Expected a 32-byte storage key")
    return AESGCM(key)


def cipher():
    return _cipher(Path(os.environ["DS_KEY_DIR"]) if os.getenv("DS_KEY_DIR") else accounts.HOME,
                   os.getenv("DS_KEY_FILE"))


def aad(field,key,user):
    return json.dumps([user or accounts.uid(),field,key],separators=(",",":")).encode()


def seal(field,key,raw,user=None):
    nonce=secrets.token_bytes(12)
    return MAGIC+nonce+cipher().encrypt(nonce,raw,aad(field,key,user))


def unseal(field,key,raw,user=None):
    if not raw.startswith(MAGIC):
        if os.getenv("DS_STRICT_STORAGE")=="1":raise ValueError("Unencrypted data")
        return raw
    payload=raw[len(MAGIC):]
    return cipher().decrypt(payload[:12],payload[12:],aad(field,key,user))


def pack(field,key,value,user=None):
    return "ds1:"+base64.b64encode(seal(field,key,json.dumps(value).encode(),user)).decode()


def unpack(field,key,text,user=None):
    if text.startswith("ds1:"):
        raw=base64.b64decode(text[4:],validate=True)
        if not raw.startswith(MAGIC):raise ValueError("Invalid record")
        return json.loads(unseal(field,key,raw,user))
    if os.getenv("DS_STRICT_STORAGE")=="1":raise ValueError("Unencrypted data")
    return json.loads(text)
