"""Task 4: iso-work N-body, Pool.map state exchange vs SharedMemory + Barrier."""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from array import array
from multiprocessing import shared_memory

from lab_common import (append_jsonl, host_info, machine_seed, read_jsonl,
                        usage_delta, usage_snapshot)

STEPS = 25
DT = 1e-3
SOFT = 1e-2
TIMEOUT = 3600  # seconds; avoids hanging forever if a worker dies
_barrier = None


def initial_state(n):
    rng = random.Random(machine_seed(0))
    pos = array("d", (rng.uniform(-1, 1) for _ in range(3 * n)))
    vel = array("d", (rng.uniform(-0.1, 0.1) for _ in range(3 * n)))
    return pos, vel


def bounds(n, p, i):
    return n * i // p, n * (i + 1) // p


def advance(pos, vel_slice, n, lo, hi):
    """New positions/velocities of particles lo..hi. Every particle has mass 1/n.
    The j-loop order is fixed, so results are bit-identical for any partition."""
    xs, ys, zs = pos[0::3], pos[1::3], pos[2::3]
    bodies = list(zip(xs, ys, zs))
    mass = 1.0 / n
    new_pos, new_vel = array("d"), array("d")
    for i in range(lo, hi):
        xi, yi, zi = bodies[i]
        ax = ay = az = 0.0
        for xj, yj, zj in bodies:  # the self term contributes exactly zero
            dx, dy, dz = xj - xi, yj - yi, zj - zi
            r2 = dx * dx + dy * dy + dz * dz + SOFT
            f = mass / (r2 * math.sqrt(r2))
            ax += dx * f
            ay += dy * f
            az += dz * f
        k = 3 * (i - lo)
        vx = vel_slice[k] + DT * ax
        vy = vel_slice[k + 1] + DT * ay
        vz = vel_slice[k + 2] + DT * az
        new_vel.extend((vx, vy, vz))
        new_pos.extend((xi + DT * vx, yi + DT * vy, zi + DT * vz))
    return new_pos, new_vel


# ---------- variant (a): Pool.map ----------
def init_pool(barrier):
    global _barrier
    _barrier = barrier


def warmup(_):
    _barrier.wait(TIMEOUT)
    return os.getpid()


def ipc_task(args):
    worker_id, pos, vel, n, lo, hi = args
    before = usage_snapshot()
    t0 = time.perf_counter_ns()
    new_pos, new_vel = advance(pos, vel[3 * lo:3 * hi], n, lo, hi)
    return (worker_id, os.getpid(), new_pos, new_vel,
            time.perf_counter_ns() - t0, usage_delta(before, usage_snapshot()))


def merge_usage(total, d):
    for key in ("utime", "stime", "nvcsw", "nivcsw"):
        total[key] = total.get(key, 0) + d[key]
    total["maxrss"] = max(total.get("maxrss", 0), d["maxrss"])


def run_ipc(p, n):
    t0 = time.perf_counter_ns()
    pos, vel = initial_state(n)
    with mp.Pool(p, initializer=init_pool, initargs=(mp.Barrier(p),)) as pool:
        pool.map(warmup, range(p), chunksize=1)
        t1 = time.perf_counter_ns()
        workers = {}
        compute = 0
        for _ in range(STEPS):
            jobs = [(i, pos, vel, n, *bounds(n, p, i)) for i in range(p)]
            out = pool.map(ipc_task, jobs, chunksize=1)
            pos, vel = array("d"), array("d")
            for _, pid, new_pos, new_vel, ns, usage in out:
                pos.extend(new_pos)
                vel.extend(new_vel)
                w = workers.setdefault(pid, {"pid": pid, "compute_ns": 0, "rusage": {}})
                w["compute_ns"] += ns
                merge_usage(w["rusage"], usage)
            compute += max(o[4] for o in out)
        t2 = time.perf_counter_ns()
        digest = hashlib.sha256(pos.tobytes() + vel.tobytes()).hexdigest()
        t3 = time.perf_counter_ns()
    return (t0, t1, t2, t3), digest, list(workers.values()), compute / 1e9


# ---------- variant (b): SharedMemory + Barrier ----------
def shm_worker(worker_id, p, n, name, ready, step_barrier, queue):
    shm = shared_memory.SharedMemory(name=name)
    view = shm.buf[:48 * n].cast("d")
    lo, hi = bounds(n, p, worker_id)
    ready.wait(TIMEOUT)
    before = usage_snapshot()
    compute = 0
    for _ in range(STEPS):
        t0 = time.perf_counter_ns()
        new_pos, new_vel = advance(view[:3 * n].tolist(),
                                   view[3 * n + 3 * lo:3 * n + 3 * hi].tolist(),
                                   n, lo, hi)
        compute += time.perf_counter_ns() - t0
        step_barrier.wait(TIMEOUT)  # everyone has finished reading old state
        view[3 * lo:3 * hi] = new_pos
        view[3 * n + 3 * lo:3 * n + 3 * hi] = new_vel
        step_barrier.wait(TIMEOUT)  # everyone has finished publishing new state
    queue.put({"worker_id": worker_id, "pid": os.getpid(), "compute_ns": compute,
               "rusage": usage_delta(before, usage_snapshot())})
    view.release()
    shm.close()


def run_shm(p, n):
    t0 = time.perf_counter_ns()
    pos, vel = initial_state(n)
    shm = shared_memory.SharedMemory(create=True, size=48 * n)
    procs = []
    try:
        view = shm.buf[:48 * n].cast("d")
        view[:3 * n] = pos
        view[3 * n:] = vel
        ready, step_barrier, queue = mp.Barrier(p + 1), mp.Barrier(p), mp.Queue()
        procs = [mp.Process(target=shm_worker,
                            args=(i, p, n, shm.name, ready, step_barrier, queue))
                 for i in range(p)]
        for proc in procs:
            proc.start()
        ready.wait(TIMEOUT)
        t1 = time.perf_counter_ns()
        workers = [queue.get(timeout=TIMEOUT) for _ in range(p)]
        for proc in procs:
            proc.join()
        t2 = time.perf_counter_ns()
        digest = hashlib.sha256(view.tobytes()).hexdigest()
        t3 = time.perf_counter_ns()
        view.release()
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        shm.close()
        shm.unlink()
    workers.sort(key=lambda w: w["worker_id"])
    compute = max(w["compute_ns"] for w in workers) / 1e9
    return (t0, t1, t2, t3), digest, workers, compute


def run_trial(mode, p, n1):
    n = int(round(math.sqrt(p) * n1))
    before = usage_snapshot()
    times, digest, workers, compute = (run_ipc if mode == "ipc" else run_shm)(p, n)
    t0, t1, t2, t3 = times
    setup, par, red = (t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9
    tp = (t3 - t0) / 1e9
    return {"mode": mode, "p": p, "n1": n1, "n": n, "steps": STEPS,
            "work_ratio": (n / n1) ** 2, "parent_pid": os.getpid(),
            "worker_pids": [w["pid"] for w in workers],
            "start_ns": t0, "end_ns": t3,
            "t_setup": setup, "t_parallel": par, "t_reduce": red, "t_total": tp,
            "t_compute_est": compute, "t_overhead_est": par - compute,
            "alpha": (setup + red) / tp, "sha256": digest,
            "parent_rusage": usage_delta(before, usage_snapshot()),
            "workers": workers}


def calibrate(target, path):
    if os.path.exists(path):
        with open(path) as f:
            cal = json.load(f)
        print(f"Reusing calibration: N1={cal['n1']} (T1={cal['t1']:.2f}s)")
        return cal["n1"]
    lo, hi = target * 0.94, target * 1.06
    n = 100
    t = run_trial("ipc", 1, n)["t_total"]
    while t < min(5.0, target / 4):
        n *= 2
        t = run_trial("ipc", 1, n)["t_total"]
    history = [{"n": n, "t": t}]
    for _ in range(5):
        n = max(16, int(round(n * math.sqrt(target / t))))
        t = run_trial("ipc", 1, n)["t_total"]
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
    target = 2.0 if args.quick else 160.0
    log = os.path.join(logdir, "task4.jsonl")
    n1 = calibrate(target, os.path.join(logdir, "task4_calibration.json"))
    done = {(r["mode"], r["p"]) for r in read_jsonl(log)}
    for p in (1, 2, 4, 8):
        for mode in ("ipc", "shm"):
            if (mode, p) in done:
                continue
            rec = run_trial(mode, p, n1)
            same_mode = [r for r in read_jsonl(log) if r["mode"] == mode and r["p"] == 1]
            t1 = same_mode[0]["t_total"] if same_mode else rec["t_total"]
            rec.update(task=4, trial=1, host=host_info(),
                       e_weak=t1 / rec["t_total"],
                       s_scaled=p - rec["alpha"] * (p - 1))
            append_jsonl(log, rec)
            print(f"{mode} p={p} N={rec['n']} Tp={rec['t_total']:.2f}s "
                  f"overhead={rec['t_overhead_est']:.2f}s E={rec['e_weak']:.3f} "
                  f"hash={rec['sha256'][:12]}", flush=True)
        hashes = {r["sha256"] for r in read_jsonl(log) if r["p"] == p}
        if len(hashes) != 1:
            raise SystemExit(f"HASH MISMATCH between ipc and shm at p={p}")
    print(f"Task 4 complete. Commit now: git add {logdir} && git commit -m 'Task 4 telemetry'")


if __name__ == "__main__":
    main()
