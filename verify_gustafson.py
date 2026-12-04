"""Validate telemetry logs, check hashes and the runtime gate, print the summary table."""
import argparse
import os
import sys
from statistics import mean

from lab_common import read_jsonl

PS = (1, 2, 4, 8)
TRIALS = {1: 3, 2: 2, 3: 2, 4: 1}  # task 4: per mode
REQUIRED = ("p", "parent_pid", "worker_pids", "start_ns", "end_ns", "t_setup",
            "t_parallel", "t_reduce", "t_total", "alpha", "sha256",
            "parent_rusage", "workers")
USAGE = ("utime", "stime", "maxrss", "nvcsw", "nivcsw")
MIN_SECONDS = 5700


def check_record(r, where, errors):
    missing = [k for k in REQUIRED if k not in r]
    if missing:
        errors.append(f"{where}: missing fields {missing}")
        return False
    if len(r["worker_pids"]) != r["p"] or len(set(r["worker_pids"])) != r["p"]:
        errors.append(f"{where}: expected {r['p']} distinct worker PIDs")
    for u in [r["parent_rusage"]] + [w.get("rusage", {}) for w in r["workers"]]:
        if any(k not in u for k in USAGE):
            errors.append(f"{where}: incomplete rusage")
            break
    if abs((r["end_ns"] - r["start_ns"]) / 1e9 - r["t_total"]) > 0.01:
        errors.append(f"{where}: t_total disagrees with timestamps")
    if abs(r["t_setup"] + r["t_parallel"] + r["t_reduce"] - r["t_total"]) > 0.01:
        errors.append(f"{where}: phase times do not add up to t_total")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="check logs_quick/, no runtime gate")
    args = ap.parse_args()
    logdir = "logs_quick" if args.quick else "logs"
    errors, rows, total = [], [], 0.0

    for task in (1, 2, 3, 4):
        path = os.path.join(logdir, f"task{task}.jsonl")
        records = [r for i, r in enumerate(read_jsonl(path), 1)
                   if check_record(r, f"{path} line {i}", errors)]
        if not records:
            errors.append(f"{path}: missing or empty")
            continue
        total += sum(r["t_total"] for r in records)
        modes = ("ipc", "shm") if task == 4 else (None,)
        for p in PS:
            hashes = {r["sha256"] for r in records if r["p"] == p}
            if len(hashes) > 1:
                errors.append(f"task {task} p={p}: output hashes differ")
        for mode in modes:
            group = [r for r in records if r.get("mode") == mode]
            base = [r["t_total"] for r in group if r["p"] == 1]
            name = f"{task}" + (f"-{mode}" if mode else "")
            for p in PS:
                g = [r for r in group if r["p"] == p]
                if len(g) != TRIALS[task]:
                    errors.append(f"task {name} p={p}: {len(g)} trials, expected {TRIALS[task]}")
                if not g or not base:
                    continue
                tp = mean(r["t_total"] for r in g)
                alpha = mean(r["alpha"] for r in g)
                work = mean(r["work_ratio"] for r in g) if task == 4 else p
                rows.append((name, p, work, tp, alpha, mean(base) / tp,
                             p - alpha * (p - 1), len(g)))

    line = "+--------+----+----------+------------+----------+----------+----------+---+"
    print(line)
    print("| task   |  p | W(p)/W1  |   Tp (s)   | alpha_p  | E_weak   | S_scaled | n |")
    print(line)
    for name, p, work, tp, alpha, eff, speed, n in rows:
        print(f"| {name:<6} | {p:>2} | {work:8.3f} | {tp:10.3f} | {alpha:8.5f} "
              f"| {eff:8.3f} | {speed:8.3f} | {n} |")
    print(line)
    print(f"Cumulative recorded trial time: {total:.1f} s ({total / 60:.1f} min)")
    if not args.quick and total < MIN_SECONDS:
        errors.append(f"runtime gate: {total:.1f} s < {MIN_SECONDS} s")
    for e in errors:
        print("FAIL:", e)
    print("RESULT:", "FAIL" if errors else "PASS")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
