"""Parse the logs, check hash parity and total runtime, print the summary table."""
import json, os, sys
from lab_common import parse_args, log_dir, metrics, baseline

MIN_TOTAL_S = 7000
EXPECTED = {"task1": 21, "task2": 12, "task3": 12, "task4": 10}


def main():
    quick = parse_args().quick
    failures, total, data = [], 0.0, {}
    for task, count in EXPECTED.items():
        path = os.path.join(log_dir(quick), f"{task}.jsonl")
        if not os.path.exists(path):
            failures.append(f"missing {path}")
            continue
        with open(path) as f:
            recs = [json.loads(line) for line in f if line.strip()]
        total += sum(r["wall_s"] for r in recs)
        data[task] = [r for r in recs if r["phase"] == "sweep"]
        if len(data[task]) != count:
            failures.append(f"{task}: expected {count} timed trials, found {len(data[task])}")
        if not quick and any(r["quick"] for r in recs):
            failures.append(f"{task}: contains --quick smoke-test records")

    print(f"{'task':6} {'mode':9} {'p':>2} {'n':>2} {'T1(s)':>9} {'Tp(s)':>9} "
          f"{'S(p)':>6} {'E(p)':>6} {'e(p)':>8}  hash")
    print("-" * 70)
    for task, recs in data.items():
        base = [r for r in recs if r["p"] == 1]
        if not base:
            failures.append(f"{task}: no p=1 baseline")
            continue
        ref = base[0]["sha256"]
        t1 = baseline([r["wall_s"] for r in base])
        groups = {}
        for r in recs:
            groups.setdefault((r["mode"], r["p"]), []).append(r)
        for (mode, p), g in groups.items():
            ok = all(r["sha256"] == ref and r["N"] == base[0]["N"] for r in g)
            if not ok:
                failures.append(f"{task} {mode} p={p}: hash or workload mismatch")
            tp = baseline([r["wall_s"] for r in g])
            m = metrics(t1, tp, p)
            e = f"{m['e']:8.4f}" if p > 1 else "       -"
            print(f"{task:6} {mode:9} {p:2d} {len(g):2d} {t1:9.2f} {tp:9.2f} "
                  f"{m['S']:6.2f} {m['E']:6.2f} {e}  {'OK' if ok else 'FAIL'}")
    if "task2" in data and "task3" in data:
        if len({r["sha256"] for r in data["task2"] + data["task3"]}) != 1:
            failures.append("task2/task3 grid hashes differ")
        else:
            print("Task 2 / Task 3 grid hashes: identical")
    print("-" * 70)
    print("T1, Tp are medians over n trials.")
    print(f"Total recorded wall-clock: {total:.1f} s (required {MIN_TOTAL_S} s)")
    if quick:
        print("QUICK MODE: runtime requirement not checked; not valid for submission.")
    elif total < MIN_TOTAL_S:
        failures.append(f"total runtime short by {MIN_TOTAL_S - total:.0f} s")
    for msg in failures:
        print("FAIL:", msg)
    print("RESULT:", "FAIL" if failures else "PASS")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
