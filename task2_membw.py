"""Task 2: memory-bound weak scaling with a private array('Q') per worker."""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from array import array
from concurrent.futures import ProcessPoolExecutor

from lab_common import (append_jsonl, host_info, machine_seed, read_jsonl,
                        usage_delta, usage_snapshot)
from task1_mc import init_worker, warmup

SWEEPS = 40
MASK = 2**64 - 1


def sweep_kernel(args):
    worker_id, m, seed = args
    before = usage_snapshot()
    t0 = time.perf_counter_ns()
    buf = array("Q", range(m))  # private working set, 8 bytes per element
    t1 = time.perf_counter_ns()
    rng = random.Random(seed)
    for _ in range(SWEEPS):
        # A stride coprime with m visits every element exactly once per sweep.
        stride = rng.randrange(m // 4, 3 * m // 4) | 1
        while math.gcd(stride, m) != 1:
            stride += 2
        i = rng.randrange(m)
        key = rng.getrandbits(64)
        for _ in range(m):
            buf[i] = ((buf[i] ^ key) * 0x9E3779B97F4A7C15 + 1) & MASK
            i += stride
            if i >= m:
                i -= m
    t2 = time.perf_counter_ns()
    digest = hashlib.sha256(buf).hexdigest()
    t3 = time.perf_counter_ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "m": m, "seed": seed,
            "buffer_bytes": m * buf.itemsize, "sha256": digest,
            "alloc_ns": t1 - t0, "sweep_ns": t2 - t1, "hash_ns": t3 - t2,
            "wall_ns": t3 - t0, "rusage": usage_delta(before, usage_snapshot())}


def run_trial(p, m1):
    before = usage_snapshot()
    t0 = time.perf_counter_ns()
    jobs = [(i, m1, machine_seed(i)) for i in range(p)]
    barrier = mp.Barrier(p)
    with ProcessPoolExecutor(max_workers=p, initializer=init_worker,
                             initargs=(barrier,)) as ex:
        list(ex.map(warmup, range(p)))
        t1 = time.perf_counter_ns()
        results = list(ex.map(sweep_kernel, jobs))
        t2 = time.perf_counter_ns()
        state = "".join(r["sha256"] for r in results)
        digest = hashlib.sha256(state.encode()).hexdigest()
        t3 = time.perf_counter_ns()
    setup, par, red = (t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9
    tp = (t3 - t0) / 1e9
    return {"p": p, "m1": m1, "m_total": p * m1, "sweeps": SWEEPS,
            "parent_pid": os.getpid(), "worker_pids": [r["pid"] for r in results],
            "start_ns": t0, "end_ns": t3,
            "t_setup": setup, "t_parallel": par, "t_reduce": red, "t_total": tp,
            "alpha": (setup + red) / tp, "sha256": digest,
            "peak_rss_sum": sum(r["rusage"]["maxrss"] for r in results),
            "parent_rusage": usage_delta(before, usage_snapshot()),
            "workers": results}


def available_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def check_memory(m1):
    need = 8 * (m1 * 8 + 30 * 2**20)  # 8 workers: buffer + interpreter
    have = available_bytes()
    print(f"p=8 needs about {need / 2**30:.2f} GiB"
          + (f", available {have / 2**30:.2f} GiB" if have else ""))
    if have and need > 0.8 * have:
        raise SystemExit("Not enough RAM for p=8: close programs or raise the WSL memory limit.")


def calibrate(target, path):
    if os.path.exists(path):
        with open(path) as f:
            cal = json.load(f)
        print(f"Reusing calibration: M1={cal['m1']} (T1={cal['t1']:.2f}s)")
        return cal["m1"]
    lo, hi = target * 0.93, target * 1.07
    m = 20000
    t = run_trial(1, m)["t_total"]
    while t < min(5.0, target / 4):
        m *= 2
        t = run_trial(1, m)["t_total"]
    history = [{"m": m, "t": t}]
    for _ in range(5):
        m = max(1000, int(m * target / t))
        check_memory(m)
        t = run_trial(1, m)["t_total"]
        history.append({"m": m, "t": t})
        print(f"calibration: M1={m} -> T1={t:.2f}s (window {lo:.1f}-{hi:.1f}s)", flush=True)
        if lo <= t <= hi:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({"m1": m, "t1": t, "history": history, "host": host_info()}, f, indent=2)
            return m
    raise SystemExit("Calibration did not converge; close other programs and retry.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny test run, logs to logs_quick/")
    args = ap.parse_args()
    logdir = "logs_quick" if args.quick else "logs"
    target = 2.0 if args.quick else 150.0
    log = os.path.join(logdir, "task2.jsonl")
    m1 = calibrate(target, os.path.join(logdir, "task2_calibration.json"))
    check_memory(m1)
    done = {(r["p"], r["trial"]) for r in read_jsonl(log)}
    for p in (1, 2, 4, 8):
        for trial in (1, 2):
            if (p, trial) in done:
                continue
            rec = run_trial(p, m1)
            base = [r["t_total"] for r in read_jsonl(log) if r["p"] == 1]
            if p == 1:
                base.append(rec["t_total"])
            rec.update(task=2, trial=trial, host=host_info(),
                       e_weak=sum(base) / len(base) / rec["t_total"],
                       s_scaled=p - rec["alpha"] * (p - 1))
            append_jsonl(log, rec)
            print(f"p={p} trial={trial} Tp={rec['t_total']:.2f}s "
                  f"alpha={rec['alpha']:.5f} E={rec['e_weak']:.3f} "
                  f"S={rec['s_scaled']:.3f}", flush=True)
    print(f"Task 2 complete. Commit now: git add {logdir} && git commit -m 'Task 2 telemetry'")


if __name__ == "__main__":
    main()
