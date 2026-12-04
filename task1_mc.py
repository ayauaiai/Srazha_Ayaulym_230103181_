"""Task 1: calibration + embarrassingly parallel quasi-Monte Carlo weak scaling.

Integral: E[exp(-1/2 * int_0^1 W(t)^2 dt)] over Brownian paths W.
Continuum value is 1/sqrt(cosh(1)); STEPS adds a small discretization bias.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

from lab_common import (append_jsonl, host_info, machine_seed, read_jsonl,
                        usage_delta, usage_snapshot)

STEPS = 16
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
_barrier = None


def init_worker(barrier):
    global _barrier
    _barrier = barrier


def warmup(_):
    _barrier.wait()  # forces all p processes to exist before timing the kernel
    return os.getpid()


def kernel(args):
    """Randomly shifted Richtmyer lattice -> normals -> Brownian paths."""
    worker_id, n, seed = args
    before = usage_snapshot()
    t0 = time.perf_counter_ns()
    raw = hashlib.sha512(seed.encode()).digest() + hashlib.sha512((seed + "x").encode()).digest()
    shift = [int.from_bytes(raw[8 * j:8 * j + 8], "big") / 2.0**64 for j in range(STEPS)]
    alpha = [math.sqrt(q) % 1.0 for q in PRIMES]
    inv = NormalDist().inv_cdf
    dt = 1.0 / STEPS
    sdt = math.sqrt(dt)
    total = comp = 0.0  # Kahan summation
    for k in range(1, n + 1):
        w = area = 0.0
        for a, s in zip(alpha, shift):
            u = (k * a + s) % 1.0
            nxt = w + sdt * inv(u if u > 0.0 else 0.5)
            area += 0.5 * (w * w + nxt * nxt) * dt
            w = nxt
        y = math.exp(-0.5 * area) - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return {"worker_id": worker_id, "pid": os.getpid(), "n": n, "sum": total,
            "seed": seed, "wall_ns": time.perf_counter_ns() - t0,
            "rusage": usage_delta(before, usage_snapshot())}


def run_trial(p, n1):
    before = usage_snapshot()
    t0 = time.perf_counter_ns()
    jobs = [(i, n1, machine_seed(i)) for i in range(p)]
    barrier = mp.Barrier(p)
    with ProcessPoolExecutor(max_workers=p, initializer=init_worker,
                             initargs=(barrier,)) as ex:
        list(ex.map(warmup, range(p)))
        t1 = time.perf_counter_ns()
        results = list(ex.map(kernel, jobs))
        t2 = time.perf_counter_ns()
        estimate = math.fsum(r["sum"] for r in results) / (p * n1)
        state = json.dumps([[r["worker_id"], r["sum"].hex()] for r in results])
        digest = hashlib.sha256(state.encode()).hexdigest()
        t3 = time.perf_counter_ns()
    # Pool shutdown happens after t3 and is not part of Tp.
    setup, par, red = (t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9
    tp = (t3 - t0) / 1e9
    return {"p": p, "n1": n1, "n_total": p * n1,
            "parent_pid": os.getpid(), "worker_pids": [r["pid"] for r in results],
            "start_ns": t0, "end_ns": t3,
            "t_setup": setup, "t_parallel": par, "t_reduce": red, "t_total": tp,
            "alpha": (setup + red) / tp,
            "estimate": estimate, "reference": 1 / math.sqrt(math.cosh(1)),
            "sha256": digest,
            "parent_rusage": usage_delta(before, usage_snapshot()),
            "workers": results}


def calibrate(target, path):
    if os.path.exists(path):
        with open(path) as f:
            cal = json.load(f)
        print(f"Reusing calibration: N1={cal['n1']} (T1={cal['t1']:.2f}s)")
        return cal["n1"]
    lo, hi = target * 180 / 195, target * 210 / 195
    n = 20000
    pilot = run_trial(1, n)["t_total"]
    while pilot < min(5.0, target / 4):
        n *= 2
        pilot = run_trial(1, n)["t_total"]
    history = [{"n": n, "t": pilot}]
    for _ in range(5):
        n = max(1, int(n * target / history[-1]["t"]))
        t = run_trial(1, n)["t_total"]
        history.append({"n": n, "t": t})
        print(f"calibration: N1={n} -> T1={t:.2f}s (window {lo:.1f}-{hi:.1f}s)", flush=True)
        if lo <= t <= hi:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({"n1": n, "t1": t, "history": history, "host": host_info()}, f, indent=2)
            return n
    raise SystemExit("Calibration did not converge; close other programs and retry.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny test run, logs to logs_quick/")
    args = ap.parse_args()
    logdir = "logs_quick" if args.quick else "logs"
    target = 1.0 if args.quick else 195.0
    log = os.path.join(logdir, "task1.jsonl")
    n1 = calibrate(target, os.path.join(logdir, "task1_calibration.json"))
    done = {(r["p"], r["trial"]) for r in read_jsonl(log)}
    for p in (1, 2, 4, 8):
        for trial in (1, 2, 3):
            if (p, trial) in done:
                continue
            rec = run_trial(p, n1)
            base = [r["t_total"] for r in read_jsonl(log) if r["p"] == 1]
            if p == 1:
                base.append(rec["t_total"])
            t1 = sum(base) / len(base)
            rec.update(task=1, trial=trial, host=host_info(),
                       e_weak=t1 / rec["t_total"],
                       s_scaled=p - rec["alpha"] * (p - 1))
            append_jsonl(log, rec)
            print(f"p={p} trial={trial} Tp={rec['t_total']:.2f}s "
                  f"alpha={rec['alpha']:.5f} E={rec['e_weak']:.3f} "
                  f"S={rec['s_scaled']:.3f} I={rec['estimate']:.6f}", flush=True)
    print(f"Task 1 complete. Commit now: git add {logdir} && git commit -m 'Task 1 telemetry'")


if __name__ == "__main__":
    main()
