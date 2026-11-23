import argparse
import csv
import heapq
import json
import math
import os
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from baselines import backfill, fcfs
from scheduler_interface import Job, SchedulerState
from validator import PolicyError, check_source, checked_jobs, validate_selection


DATA = Path(__file__).resolve().parent / "data/processed/2024-07_htc_completed.tsv"
CPUS = 18368
MEMORY_MB = 57904000
JULY_START = 1719784800
AUGUST_START = 1722463200


def load_policy(name):
    if name == "fcfs":
        return fcfs
    if name == "backfill":
        return backfill
    path = Path(name)
    code = check_source(path.read_text(encoding="utf-8-sig"), str(path))
    namespace = {"__name__": "policy", "__file__": str(path)}
    try:
        exec(code, namespace)
    except BaseException as exc:
        raise PolicyError("RUNTIME_ERROR", f"{type(exc).__name__}: {exc}") from exc
    policy = namespace.get("schedule")
    if not callable(policy):
        raise PolicyError("INTERFACE_ERROR", "The policy must define a callable schedule.")
    return policy


def load_jobs(path):
    fields = {"jobid", "eligible", "alloccpus", "allocmem", "timelimit", "elapsed"}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        missing = fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing workload fields: {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            try:
                job = Job(
                    job_id=int(row["jobid"]),
                    eligible=int(row["eligible"]),
                    alloccpus=int(row["alloccpus"]),
                    allocmem=int(row["allocmem"]),
                    timelimit=int(row["timelimit"]),
                )
                elapsed = int(row["elapsed"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid workload value on line {line}") from exc
            yield job, elapsed


def percentile(sorted_values, percent):
    if not sorted_values:
        return 0
    rank = math.ceil(len(sorted_values) * percent / 100)
    return sorted_values[rank - 1]


def simulate(records, policy, cpus=CPUS, memory_mb=MEMORY_MB,
             window_start=JULY_START, window_end=AUGUST_START):
    records = iter(checked_jobs(records, cpus, memory_mb, window_start, window_end))
    incoming = next(records, None)
    waiting = {}
    durations = {}
    running = []
    waits = []
    free_cpus, free_memory = cpus, memory_mb
    cpu_seconds = memory_seconds = 0
    current_time = window_start

    while incoming is not None or waiting or running:
        events = []
        if incoming is not None:
            events.append(incoming[0].eligible)
        if running:
            events.append(running[0][0])
        if not events:
            raise PolicyError("DEADLOCK", "Jobs are waiting with no future event.")
        current_time = min(events)
        while running and running[0][0] == current_time:
            _, used_cpus, used_memory = heapq.heappop(running)
            free_cpus += used_cpus
            free_memory += used_memory
        while incoming is not None and incoming[0].eligible == current_time:
            job, elapsed = incoming
            waiting[job.job_id] = job
            durations[job.job_id] = elapsed
            incoming = next(records, None)
        if not waiting:
            continue

        state = SchedulerState(current_time, free_cpus, free_memory, tuple(waiting.values()))
        try:
            selected = policy(state)
        except BaseException as exc:
            raise PolicyError("RUNTIME_ERROR", f"{type(exc).__name__}: {exc}") from exc
        validate_selection(selected, waiting, free_cpus, free_memory)
        for job_id in selected:
            job = waiting.pop(job_id)
            end = current_time + durations.pop(job_id)
            free_cpus -= job.alloccpus
            free_memory -= job.allocmem
            heapq.heappush(running, (end, job.alloccpus, job.allocmem))
            waits.append(current_time - job.eligible)
            # count only execution inside the time window
            seconds = max(0, min(end, window_end) - current_time)
            cpu_seconds += job.alloccpus * seconds
            memory_seconds += job.allocmem * seconds

    waits.sort()
    count = len(waits)
    window = window_end - window_start
    return {
        "status": "VALID",
        "jobs": count,
        "mean_wait_seconds": sum(waits) / count if count else 0,
        "median_wait_seconds": percentile(waits, 50),
        "p95_wait_seconds": percentile(waits, 95),
        "p99_wait_seconds": percentile(waits, 99),
        "max_wait_seconds": waits[-1] if count else 0,
        "zero_wait_pct": 100 * waits.count(0) / count if count else 0,
        "cpu_utilization_pct": 100 * cpu_seconds / (cpus * window),
        "ram_utilization_pct": 100 * memory_seconds / (memory_mb * window),
        "last_completion": current_time,
    }


def run_worker(policy, data):
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            schedule = load_policy(policy)
            result = simulate(load_jobs(data), schedule)
    except PolicyError as exc:
        result = {"status": exc.status, "error": str(exc)}
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


def run_replay(policy, data, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be a positive finite number of seconds.")
    command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), str(policy),
               "--data", str(data), "--worker"]
    started = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                 timeout=timeout, check=True)
        result = json.loads(process.stdout)
        if not isinstance(result, dict) or "status" not in result:
            result = {"status": "RUNTIME_ERROR", "error": "Replay process returned an invalid result."}
    except subprocess.TimeoutExpired:
        result = {"status": "TIMEOUT", "error": f"Replay exceeded {timeout:g} seconds."}
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 2:
            raise ValueError(exc.stderr.strip()) from exc
        result = {"status": "RUNTIME_ERROR", "error": exc.stderr.strip() or "Replay process exited unexpectedly."}
    except json.JSONDecodeError:
        result = {"status": "RUNTIME_ERROR", "error": "Replay process did not return a result."}
    result["policy"] = str(policy)
    result["wall_seconds"] = time.perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", help="fcfs, backfill, or a Python file defining schedule")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--timeout", type=float, help="whole-replay wall-clock limit in seconds")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return run_worker(args.policy, args.data)
    if args.timeout is None:
        parser.error("--timeout is required")
    try:
        result = run_replay(args.policy, args.data, args.timeout)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["status"] == "VALID" else 1


if __name__ == "__main__":
    raise SystemExit(main())
