"""Windows commit headroom in MiB, shared by the pilot and the disposable test."""
import os
import time

def headroom():
    """System commit limit minus committed bytes. This is distinct from free RAM."""
    import ctypes as c
    class Perf(c.Structure):
        _fields_=[("size",c.c_uint32),("committed",c.c_size_t),("limit",c.c_size_t),
                  ("peak",c.c_size_t),("physical",c.c_size_t),("available",c.c_size_t),
                  ("cache",c.c_size_t),("kernel",c.c_size_t),("paged",c.c_size_t),
                  ("nonpaged",c.c_size_t),("page",c.c_size_t),("handles",c.c_uint32),
                  ("processes",c.c_uint32),("threads",c.c_uint32)]
    data=Perf()
    if not c.windll.psapi.GetPerformanceInfo(c.byref(data),c.sizeof(data)):
        raise c.WinError()
    return (data.limit-data.committed)*data.page//1048576


def wait_for_capacity(minimum=4800, seconds=300):
    if os.name!="nt":return
    deadline=time.monotonic()+seconds
    while (available:=headroom())<minimum:
        remaining=deadline-time.monotonic()
        if remaining<=0:
            raise SystemExit(f"Only {available} MiB available. Need {minimum} MiB. Try again later.")
        print(f"Waiting for memory after Docker activity ({available} of {minimum} MiB).",flush=True)
        time.sleep(min(15,remaining))
