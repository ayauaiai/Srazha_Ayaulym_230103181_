"""Task 4: skewed Mandelbrot workload under three chunking regimes."""
import hashlib, time
from multiprocessing import Pool
from lab_common import *

SIDE = 200
M = SIDE * SIDE                       # 40000, divisible by p and 8p for p = 4, 8
MAX_ITER = 2000
RE0, RE1, IM0, IM1 = -2.0, 0.6, -0.1, 1.3      # asymmetric: set is concentrated in low rows


def task(job):
    index, samples, jitter = job
    row, col = divmod(index, SIDE)
    dx, dy = (RE1 - RE0) / SIDE, (IM1 - IM0) / SIDE
    total = 0
    for k in range(samples):
        cr = RE0 + dx * (col + (k * 0.6180339887 + jitter) % 1.0)
        ci = IM0 + dy * (row + (k * 0.7548776662 + jitter) % 1.0)
        x = y = 0.0
        it = 0
        while it < MAX_ITER and x * x + y * y <= 4.0:
            x, y = x * x - y * y + cr, 2.0 * x * y + ci
            it += 1
        total += it
    return total, snapshot()


def run(seed, samples, p, regime):
    jitter = int(seed[:8], 16) / 2 ** 32
    jobs = [(i, samples, jitter) for i in range(M)]
    chunk = {"serial": M, "static": M // p, "medium": M // (8 * p), "fine": 1}[regime]
    with Trial() as t:
        if p == 1:
            res = [task(j) for j in jobs]
        else:
            with Pool(p) as pool:
                res = pool.map(task, jobs, chunksize=chunk)
                pool.close()
                pool.join()
        digest = hashlib.sha256(",".join(str(r[0]) for r in res).encode()).hexdigest()
    workers = merge_workers(r[1] for r in res)
    return {**t.data, "mode": regime, "p": p, "N": samples, "M": M, "chunksize": chunk,
            "sha256": digest, "worker_pids": sorted(w["pid"] for w in workers),
            "workers": workers}


def calibrate(seed, target):
    jitter = int(seed[:8], 16) / 2 ** 32
    stride, samples = 97, 8
    t0 = time.perf_counter()
    for i in range(0, M, stride):
        task((i, samples, jitter))
    per = (time.perf_counter() - t0) / len(range(0, M, stride)) / samples
    return max(1, round(target / (per * M)))


def main():
    quick = parse_args().quick
    seed, log = host_seed(), Log("task4", quick)
    samples = calibrate(seed, 2.0 if quick else 240.0)
    print(f"Calibrated samples per task={samples}, M={M}", flush=True)
    times = []
    for trial in range(1, 5):
        r = run(seed, samples, 1, "serial")
        times.append(r["wall_s"])
        log.write(phase="sweep", trial=trial, **r)
    for p in (4, 8):
        for regime in ("static", "medium", "fine"):
            r = run(seed, samples, p, regime)
            log.write(phase="sweep", trial=1, **r, **metrics(baseline(times), r["wall_s"], p))


if __name__ == "__main__":
    main()
