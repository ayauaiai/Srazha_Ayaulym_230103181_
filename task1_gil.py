"""Task 1: calibration, then threads vs. processes."""
import hashlib, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from lab_common import *

CHUNKS = 64            # divisible by 2, 4 and 8
SIEVE_SPAN = 4000


def small_primes(limit):
    flags = bytearray([1]) * (limit + 1)
    flags[0:2] = b"\0\0"
    for i in range(2, int(limit ** 0.5) + 1):
        if flags[i]:
            flags[i * i::i] = bytes(len(range(i * i, limit + 1, i)))
    return [i for i in range(limit + 1) if flags[i]]


PRIMES = small_primes(2000)


def work_unit(seed, i):
    """One proof-of-work step: modular exponentiation plus a segmented prime-gap sieve."""
    d = hashlib.sha256(f"{seed}:{i}".encode()).digest()
    base = int.from_bytes(d[:8], "big")
    exp = int.from_bytes(d[8:24], "big")
    mod = int.from_bytes(d[24:], "big") | 1
    acc = 1
    while exp:                              # square-and-multiply in Python bytecode
        if exp & 1:
            acc = acc * base % mod
        base = base * base % mod
        exp >>= 1
    lo = 1_000_000 + int.from_bytes(d[:3], "big") % 2_000_000
    seg = bytearray([1]) * SIEVE_SPAN
    for q in PRIMES:
        for j in range((-lo) % q, SIEVE_SPAN, q):
            seg[j] = 0
    prev, gap = None, 0
    for j in range(SIEVE_SPAN):
        if seg[j]:
            if prev is not None and j - prev > gap:
                gap = j - prev
            prev = j
    return hashlib.sha256(f"{acc}:{gap}".encode()).digest()


def run_range(job):
    seed, lo, hi = job
    out = b"".join(work_unit(seed, i) for i in range(lo, hi))
    return out, snapshot()


def run(seed, n, mode, p):
    jobs = [(seed, n * k // CHUNKS, n * (k + 1) // CHUNKS) for k in range(CHUNKS)]
    with Trial() as t:
        if mode == "serial":
            results = [run_range(j) for j in jobs]
        else:
            cls = ThreadPoolExecutor if mode == "thread" else ProcessPoolExecutor
            with cls(max_workers=p) as ex:
                results = list(ex.map(run_range, jobs))
        digest = hashlib.sha256(b"".join(r[0] for r in results)).hexdigest()
    workers = merge_workers(r[1] for r in results)
    return {**t.data, "mode": mode, "p": p, "N": n, "sha256": digest,
            "worker_pids": sorted({w["pid"] for w in workers}), "workers": workers}


def main():
    quick = parse_args().quick
    lo_t, hi_t = (1.0, 2.0) if quick else (720.0, 900.0)
    target = (lo_t + hi_t) / 2
    seed, log = host_seed(), Log("task1", quick)

    # Calibration: grow a probe, extrapolate, then confirm with full-length runs.
    n, probe_floor = 256, (0.2 if quick else 20.0)
    for attempt in range(1, 21):
        r = run(seed, n, "serial", 1)
        log.write(phase="calibration", attempt=attempt, **r)
        if lo_t <= r["wall_s"] <= hi_t:
            break
        factor = target / r["wall_s"]
        if r["wall_s"] < probe_floor:
            factor = min(factor, 8)
        n = max(CHUNKS, int(n * factor))
    else:
        sys.exit("Calibration did not converge. Close other programs and rerun.")

    sweep_n = n // 4 if physical_cores() < 8 else n
    print(f"Calibrated N={n}; sweep workload={sweep_n}", flush=True)
    base = []
    for trial in range(1, 4):
        r = run(seed, sweep_n, "serial", 1)
        base.append(r)
        log.write(phase="sweep", trial=trial, **r)
    t1 = baseline([r["wall_s"] for r in base])
    for mode in ("thread", "process"):
        for p in (2, 4, 8):
            for trial in range(1, 4):
                r = run(seed, sweep_n, mode, p)
                log.write(phase="sweep", trial=trial, **r, **metrics(t1, r["wall_s"], p))


if __name__ == "__main__":
    main()
