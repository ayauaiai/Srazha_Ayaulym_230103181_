"""Task 2: 500-step stencil; every slice travels through Pool.map pickling each step."""
import hashlib, time
from multiprocessing import Pool
from lab_common import *
from stencil import STEPS, initial_grid, relax, bounds


def worker_step(window):
    return relax(window), snapshot()


def run(seed, n, steps, p):
    snaps = {}
    with Trial() as t:
        grid = list(initial_grid(seed, n))
        if p == 1:
            for _ in range(steps):
                grid = relax([0] + grid + [0])
            snaps = [snapshot()]
        else:
            parts = bounds(n, p)
            with Pool(p) as pool:
                for _ in range(steps):
                    padded = [0] + grid + [0]
                    res = pool.map(worker_step, [padded[a:b + 2] for a, b in parts], chunksize=1)
                    grid = []
                    for cells, s in res:
                        grid += cells
                        snaps[s["pid"]] = s
                pool.close()
                pool.join()
            snaps = list(snaps.values())
        digest = hashlib.sha256(bytes(grid)).hexdigest()
    return {**t.data, "mode": "serial" if p == 1 else "pool_map", "p": p, "N": n,
            "steps": steps, "sha256": digest,
            "worker_pids": sorted(s["pid"] for s in snaps), "workers": snaps}


def calibrate(seed, target):
    n, steps = 4000, 20
    window = [0] + list(initial_grid(seed, n)) + [0]
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min(10.0, target):
        for _ in range(steps):
            relax(window)
        reps += steps
    per_cell = (time.perf_counter() - t0) / (reps * n)
    return max(64, int(target / (STEPS * per_cell)))


def main():
    quick = parse_args().quick
    seed, log = host_seed(), Log("task2", quick)
    n = calibrate(seed, 1.0 if quick else 300.0)
    print(f"Calibrated cells={n}, steps={STEPS}", flush=True)
    times = []
    for p in (1, 2, 4, 8):
        for trial in range(1, 4):
            r = run(seed, n, STEPS, p)
            if p == 1:
                times.append(r["wall_s"])
                extra = {}
            else:
                extra = metrics(baseline(times), r["wall_s"], p)
            log.write(phase="sweep", trial=trial, **r, **extra)


if __name__ == "__main__":
    main()
