"""Shared telemetry, metrics and logging helpers (standard library only)."""
import argparse, getpass, hashlib, json, os, platform, resource, statistics
import subprocess, sys, threading, time


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="tiny smoke test; writes logs_quick/, not valid for submission")
    return ap.parse_args()


def log_dir(quick):
    return "logs_quick" if quick else "logs"


def host_seed():
    try:
        user = os.getlogin()
    except OSError:                      # no controlling terminal
        user = getpass.getuser()
    return hashlib.sha256(f"{os.uname().nodename}:{user}".encode()).hexdigest()


def physical_cores():
    try:
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"]))
        cores, phys = set(), "0"
        with open("/proc/cpuinfo") as f:
            for line in f:
                key, _, val = line.partition(":")
                if key.strip() == "physical id":
                    phys = val.strip()
                elif key.strip() == "core id":
                    cores.add((phys, val.strip()))
        return len(cores) or os.cpu_count()
    except Exception:
        return os.cpu_count()


def snapshot():
    """Cumulative telemetry for the calling process."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"pid": os.getpid(), "tid": threading.get_native_id(),
            "process_time_ns": time.process_time_ns(),
            "nvcsw": ru.ru_nvcsw, "nivcsw": ru.ru_nivcsw}


def merge_workers(snaps):
    """Keep the latest cumulative snapshot per (pid, tid)."""
    latest = {}
    for s in snaps:
        key = (s["pid"], s["tid"])
        if key not in latest or s["process_time_ns"] >= latest[key]["process_time_ns"]:
            latest[key] = s
    return list(latest.values())


class Trial:
    """Times a block and records parent-process telemetry around it."""
    def __enter__(self):
        self.start_unix = time.time()
        self.s0 = snapshot()
        self.t0 = time.perf_counter_ns()
        return self

    def __exit__(self, *exc):
        t1 = time.perf_counter_ns()
        s1 = snapshot()
        self.wall_s = (t1 - self.t0) / 1e9
        self.data = {
            "main_pid": os.getpid(), "start_unix": self.start_unix, "end_unix": time.time(),
            "perf_counter_ns_start": self.t0, "perf_counter_ns_end": t1, "wall_s": self.wall_s,
            "process_time_ns": s1["process_time_ns"] - self.s0["process_time_ns"],
            "nvcsw": s1["nvcsw"] - self.s0["nvcsw"],
            "nivcsw": s1["nivcsw"] - self.s0["nivcsw"],
        }
        return False


def metrics(t1, tp, p):
    s = t1 / tp
    e = (1 / s - 1 / p) / (1 - 1 / p) if p > 1 else None
    return {"T1_s": t1, "S": s, "E": s / p, "e": e}


class Log:
    def __init__(self, task, quick):
        os.makedirs(log_dir(quick), exist_ok=True)
        self.path = os.path.join(log_dir(quick), f"{task}.jsonl")
        if os.path.exists(self.path) and not quick:
            sys.exit(f"{self.path} already exists. Rename it first; logs are never overwritten.")
        self.f = open(self.path, "w")
        gil = getattr(sys, "_is_gil_enabled", lambda: True)()
        self.base = {"task": task, "quick": quick, "host": os.uname().nodename,
                     "platform": platform.platform(), "python": sys.version.split()[0],
                     "gil_enabled": gil, "logical_cpus": os.cpu_count(),
                     "physical_cores": physical_cores()}

    def write(self, **rec):
        line = json.dumps({**self.base, **rec})
        self.f.write(line + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        print(line, flush=True)


def baseline(times):
    return statistics.median(times)
