"""Task 3: same stencil on SharedMemory with double buffering and a Barrier."""
import hashlib, json, os, queue, sys, time
from multiprocessing import Process, Queue, Barrier
from multiprocessing.shared_memory import SharedMemory
from lab_common import *
from stencil import initial_grid, relax, bounds

BARRIER_TIMEOUT = 900


def worker(names, lo, hi, steps, barrier, out):
    shms = [SharedMemory(name=nm) for nm in names]
    compute = wait = 0
    for step in range(steps):
        src, dst = shms[step % 2].buf, shms[1 - step % 2].buf
        t0 = time.perf_counter_ns()
        with src[lo:hi + 2] as window:          # zero-copy view including both ghosts
            dst[lo + 1:hi + 1] = bytes(relax(window))
        t1 = time.perf_counter_ns()
        barrier.wait(BARRIER_TIMEOUT)
        compute += t1 - t0
        wait += time.perf_counter_ns() - t1
    src = dst = None
    out.put({**snapshot(), "lo": lo, "hi": hi, "compute_ns": compute, "barrier_wait_ns": wait})
    for s in shms:
        s.close()


def run(seed, n, steps, p):
    with Trial() as t:
        shms = [SharedMemory(create=True, size=n + 2) for _ in range(2)]
        procs = []
        try:
            for s in shms:
                s.buf[:n + 2] = bytes(n + 2)     # cells 0 and n+1 stay zero (fixed boundary)
            shms[0].buf[1:n + 1] = initial_grid(seed, n)
            barrier, out = Barrier(p), Queue()
            procs = [Process(target=worker, args=([s.name for s in shms], a, b, steps, barrier, out))
                     for a, b in bounds(n, p)]
            for pr in procs:
                pr.start()
            snaps = []
            while len(snaps) < p:
                try:
                    snaps.append(out.get(timeout=1))
                except queue.Empty:
                    if any(pr.exitcode not in (None, 0) for pr in procs):
                        raise RuntimeError("a worker process crashed")
            for pr in procs:
                pr.join()
            digest = hashlib.sha256(bytes(shms[steps % 2].buf[1:n + 1])).hexdigest()
        finally:
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            for s in shms:
                s.close()
                s.unlink()
    return {**t.data, "mode": "shm", "p": p, "N": n, "steps": steps, "sha256": digest,
            "worker_pids": sorted(s["pid"] for s in snaps), "workers": snaps,
            "mean_barrier_wait_s": sum(s["barrier_wait_ns"] for s in snaps) / p / 1e9,
            "mean_compute_s": sum(s["compute_ns"] for s in snaps) / p / 1e9}


def main():
    quick = parse_args().quick
    path = os.path.join(log_dir(quick), "task2.jsonl")
    if not os.path.exists(path):
        sys.exit("Run task2_ipc.py first: Task 3 reuses its grid size.")
    with open(path) as f:
        t2 = [json.loads(line) for line in f]
    n, steps = t2[0]["N"], t2[0]["steps"]
    ref = next(r["sha256"] for r in t2 if r["p"] == 1)
    seed, log = host_seed(), Log("task3", quick)
    times, rows = [], {}
    for p in (1, 2, 4, 8):
        for trial in range(1, 4):
            r = run(seed, n, steps, p)
            if p == 1:
                times.append(r["wall_s"])
                extra = {}
            else:
                extra = metrics(baseline(times), r["wall_s"], p)
                rows.setdefault(p, []).append(extra["e"])
            log.write(phase="sweep", trial=trial, matches_task2=r["sha256"] == ref, **r, **extra)
            if r["sha256"] != ref:
                sys.exit("HASH MISMATCH against Task 2")
    print("\n p | e(p) Task 2 (pickle) | e(p) Task 3 (shm) | reduction")
    for p, es in rows.items():
        old = baseline([r["e"] for r in t2 if r["p"] == p])
        new = baseline(es)
        print(f"{p:2d} | {old:20.4f} | {new:17.4f} | {old - new:9.4f}")


if __name__ == "__main__":
    main()
