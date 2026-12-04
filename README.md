# karp-flatt-lab

Needs Linux, macOS or WSL (the `resource` module is not available on native Windows).
Use a standard (GIL) CPython. Plug in power, disable sleep, close other programs.

## Smoke test (a few minutes at most, writes only logs_quick/)

    for s in task1_gil task2_ipc task3_shm task4_granularity verify_lab; do python3 $s.py --quick || break; done

## Real run (roughly 2-4 hours on fewer than 8 cores, longer with 8 or more; commit after each phase)

    git init
    git add *.py README.md .gitignore && git commit -m "Add benchmark code"
    python3 task1_gil.py         && git add logs/task1.jsonl && git commit -m "Task 1 telemetry"
    python3 task2_ipc.py         && git add logs/task2.jsonl && git commit -m "Task 2 telemetry"
    python3 task3_shm.py         && git add logs/task3.jsonl && git commit -m "Task 3 telemetry"
    python3 task4_granularity.py && git add logs/task4.jsonl && git commit -m "Task 4 telemetry"
    python3 verify_lab.py | tee RESULTS.txt
    git add RESULTS.txt && git commit -m "Verification output"
    git remote add origin <your-repo-url> && git push -u origin HEAD

A script refuses to overwrite an existing log; rename the old one before rerunning.
