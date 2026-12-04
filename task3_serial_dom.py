"""Task 3: parallel candidate extraction + single-process merge/sort aggregation."""
import argparse
import hashlib
import heapq
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

from lab_common import (append_jsonl, host_info, machine_seed, read_jsonl,
                        usage_delta, usage_snapshot)
from task1_mc import init_worker, warmup

ROUNDS = 64       # hash-chain length per candidate
KEEP_BELOW = 16   # local filter: keeps about 16/256 of candidates
KEY_BYTES = 3     # truncated 24-bit collision key


def extract(args):
    worker_id, k1, seed = args
    before = usage_snapshot()
    t0 = time.perf_counter_ns()
    sha = hashlib.sha256
    base = seed.encode()
    kept = []
    for i in range(k1):
        d = base + i.to_bytes(8, "big")
        for _ in range(ROUNDS):
            d = sha(d).digest()
        if d[0] < KEEP_BELOW:
            kept.append((int.from_bytes(d[1:1 + KEY_BYTES], "big"), d, worker_id, i))
    kept.sort()
    return {"worker_id": worker_id, "pid": os.getpid(), "k": k1, "seed": seed,
            "kept": len(kept), "items": kept,
            "wall_ns": time.perf_counter_ns() - t0,
            "rusage": usage_delta(before, usage_snapshot())}


def aggregate(lists):
    """Single-threaded merge, deduplication and cross-correlation."""
    unique = []
    previous = None
    duplicates = collisions = cross = 0
    key, group = None, []
    for item in heapq.merge(*lists):
        if item[1] == previous:
            duplicates += 1
            continue
        previous = item[1]
        unique.append(item)
        if item[0] != key:
            key, group = item[0], []
        for other in group:  # every pair sharing a truncated key
            collisions += 1
            cross += other != item[2]
        group.append(item[2])
    unique.sort(key=lambda x: (x[1][::-1], x[2], x[3]))  # second global ordering
    h = hashlib.sha256()
    for k, d, w, i in unique:
        h.update(d + w.to_bytes(2, "big") + i.to_bytes(8, "big"))
    h.update(f"{duplicates}:{collisions}:{cross}".encode())
    return {"unique": len(unique), "duplicates": duplicates,
            "collision_pairs": collisions, "cross_worker_pairs": cross,
            "sha256": h.hexdigest()}


def run_trial(p, k1):
    before = usage_snapshot()
    t0 = time.perf_counter_ns()
    jobs = [(i, k1, machine_seed(i)) for i in range(p)]
    barrier = mp.Barrier(p)
    with ProcessPoolExecutor(max_workers=p, initializer=init_worker,
                             initargs=(barrier,)) as ex:
        list(ex.map(warmup, range(p)))
        t1 = time.perf_counter_ns()
        results = list(ex.map(extract, jobs))  # includes result transfer (pickle)
        t2 = time.perf_counter_ns()
        summary = aggregate([r.pop("items") for r in results])
        t3 = time.perf_counter_ns()
    setup, par, red = (t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9
    tp = (t3 - t0) / 1e9
    return {"p": p, "k1": k1, "k_total": p * k1, "rounds": ROUNDS,
            "parent_pid": os.getpid(), "worker_pids": [r["pid"] for r in results],
            "start_ns": t0, "end_ns": t3,
            "t_setup": setup, "t_parallel": par, "t_reduce": red, "t_total": tp,
            "alpha": (setup + red) / tp, **summary,
            "parent_rusage": usage_delta(before, usage_snapshot()),
            "workers": results}


def calibrate(target, path):
    if os.path.exists(path):
        with open(path) as f:
            cal = json.load(f)
        print(f"Reusing calibration: K1={cal['k1']} (T1={cal['t1']:.2f}s)")
        return cal["k1"]
    lo, hi = target * 0.93, target * 1.07
    k = 5000
    t = run_trial(1, k)["t_total"]
    while t < min(5.0, target / 4):
        k *= 2
        t = run_trial(1, k)["t_total"]
    history = [{"k": k, "t": t}]
    for _ in range(5):
        k = max(1000, int(k * target / t))
        t = run_trial(1, k)["t_total"]
        history.append({"k": k, "t": t})
        print(f"calibration: K1={k} -> T1={t:.2f}s (window {lo:.1f}-{hi:.1f}s)", flush=True)
        if lo <= t <= hi:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({"k1": k, "t1": t, "history": history, "host": host_info()}, f, indent=2)
            return k
    raise SystemExit("Calibration did not converge; close other programs and retry.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny test run, logs to logs_quick/")
    args = ap.parse_args()
    logdir = "logs_quick" if args.quick else "logs"
    target = 2.0 if args.quick else 150.0
    log = os.path.join(logdir, "task3.jsonl")
    k1 = calibrate(target, os.path.join(logdir, "task3_calibration.json"))
    done = {(r["p"], r["trial"]) for r in read_jsonl(log)}
    for p in (1, 2, 4, 8):
        for trial in (1, 2):
            if (p, trial) in done:
                continue
            rec = run_trial(p, k1)
            base = [r["t_total"] for r in read_jsonl(log) if r["p"] == 1]
            if p == 1:
                base.append(rec["t_total"])
            rec.update(task=3, trial=trial, host=host_info(),
                       e_weak=sum(base) / len(base) / rec["t_total"],
                       s_scaled=p - rec["alpha"] * (p - 1))
            append_jsonl(log, rec)
            print(f"p={p} trial={trial} Tp={rec['t_total']:.2f}s "
                  f"Treduce={rec['t_reduce']:.2f}s alpha={rec['alpha']:.5f} "
                  f"E={rec['e_weak']:.3f} S={rec['s_scaled']:.3f}", flush=True)
    print(f"Task 3 complete. Commit now: git add {logdir} && git commit -m 'Task 3 telemetry'")


if __name__ == "__main__":
    main()
