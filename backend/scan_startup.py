"""Desktop-only preparation. Load the existing local weights without any photos."""
import logging
import os
from pathlib import Path
import time

from backend import inference

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger(__name__)


def memory_available():
    # Leave room for Windows and other apps on machines without a page file.
    if os.name != "nt":
        return True
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length",ctypes.c_uint32),("load",ctypes.c_uint32)] + [
            (key,ctypes.c_uint64) for key in
            ("physical","free","commit","available","virtual","address","extended")]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return False
    return min(status.free,status.available) >= 3 * 1024**3


def stages():
    # Imports run outside the shared inference slot. Take it only while
    # populating caches also used by the local wardrobe and stylist.
    if (ROOT/"data/clip.safetensors").is_file():
        from backend import phone
        yield phone.scan_model
    if os.getenv("DS_INSTANCE_SCAN") != "0":
        from backend import instance_scan
        if instance_scan.WEIGHTS.is_file():
            yield instance_scan.load_detector
    from backend import logo_models
    for folder in ("logos", "logos_extra"):
        path = ROOT / "runs" / folder / "weights/best.pt"
        if path.is_file():
            yield lambda path=path: logo_models.detector(path)


def preload(stop, pending):
    """Yield to a real upload between stages. Failure leaves normal lazy loading."""
    start = time.monotonic()
    try:
        if not memory_available():
            return
        loaders = stages()
        while not stop.is_set() and not pending.is_set():
            load = next(loaders, None)
            if load is None:
                LOG.info("Scanner models ready in %.2fs", time.monotonic()-start)
                return
            if stop.is_set() or pending.is_set():
                return
            with inference.slot():
                load()
    except Exception as exc:
        LOG.warning("Using on-demand scanner startup (%s)", type(exc).__name__)
