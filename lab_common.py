"""Shared telemetry helpers (standard library only)."""
import hashlib
import json
import os
import resource
import sys
import time


def machine_seed(worker_id):
    try:
        login = os.getlogin()
    except OSError:
        sys.exit("os.getlogin() failed: run from a normal login terminal.")
    key = f"{os.uname().nodename}:{login}:{worker_id}"
    return hashlib.sha256(key.encode()).hexdigest()


def usage_snapshot():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"utime": r.ru_utime, "stime": r.ru_stime, "maxrss": r.ru_maxrss,
            "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}


def usage_delta(before, after):
    d = {k: after[k] - before[k] for k in ("utime", "stime", "nvcsw", "nivcsw")}
    d["maxrss"] = after["maxrss"]  # peak value: KiB on Linux, bytes on macOS
    return d


def host_info():
    u = os.uname()
    return {"node": u.nodename, "sysname": u.sysname, "release": u.release,
            "machine": u.machine, "logical_cpus": os.cpu_count(),
            "python": sys.version.split()[0]}


def append_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    record["logged_at_unix"] = time.time()
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
