"""Run a dedicated scanner against the shared accounts volume."""
import threading
import signal
from backend import vault
from backend import scanqueue
from pathlib import Path
import tempfile
import sys

if __name__=="__main__":
    if sys.argv[1:]==["--once"]:
        from backend import wardrobe
        scanqueue.process(wardrobe.compute_scan)
        raise SystemExit
    stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set())
    vault.cipher()
    marker=Path(tempfile.gettempdir())/"worker-ready"
    scanqueue.run(None,stop,marker,isolated=True)
