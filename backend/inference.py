"""Serialize large model runs across the local web and scanner processes."""
from contextlib import contextmanager
import ctypes
import gc
import os
from pathlib import Path
import sys
import threading

_guard=threading.RLock()
_thread=threading.local()
_root=Path(__file__).resolve().parent.parent


def release_models():
    """Drop large cached weights, keeping the small account-scoped feature cache."""
    loaded=False
    for module,name in (("logo_models","detector"),("instance_scan","load_detector"),("phone","prompts"),("phone","tokenizer"),("phone","_fast_vision"),("phone","load_model"),("tags","engine"),("palette","session")):
        fn=getattr(sys.modules.get("backend."+module),name,None)
        if fn and fn.cache_info().currsize:
            fn.cache_clear()
            loaded=True
    if not loaded:return
    gc.collect()
    if sys.platform=="linux":
        trim=getattr(ctypes.CDLL(None),"malloc_trim",None)
        if trim:trim(0)


def discard_weights():
    """Give Linux a chance to evict clean file pages on memory-limited hosts."""
    if not hasattr(os,"POSIX_FADV_DONTNEED"):return
    data=_root/"data"
    for path in (data/"clip.safetensors",data/"fashionclip/model.safetensors",*data.glob("qwen/*.gguf")):
        try:
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        except OSError:
            pass  # Advisory only. Some Windows bind mounts do not support this.


@contextmanager
def slot():
    with _guard:
        shared=os.getenv("DS_ML_LOCK")
        if not shared or getattr(_thread,"inside",False):
            yield
            return
        import fcntl
        with open(shared,"a+b") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            _thread.inside=True
            try:
                yield
            finally:
                _thread.inside=False
                release_models()
                discard_weights()
                # Closing the file releases the lock even after a failed run.
