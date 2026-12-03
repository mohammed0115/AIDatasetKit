import resource, time, os, sys, traceback
def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
def attempt(label, fn):
    t=time.time()
    try:
        r=fn(); out="OK "+repr(r)[:200]
    except BaseException as e:
        out=f"{type(e).__module__}.{type(e).__name__}: {str(e)[:200]}"
    print(f"{label:55s} -> {out} | {time.time()-t:.2f}s peakRSS={rss_mb():.0f}MB", flush=True)
