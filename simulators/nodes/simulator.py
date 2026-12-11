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
from scheduler_interface import Job, Node, SchedulerState
from validator import PolicyError, check_source, checked_jobs, validate_initial_state, validate_selection


DATA = Path(__file__).resolve().parents[2] / "data/processed/2024-07_htc_completed.tsv"
BACKGROUND = DATA.with_name("2024-07_htc_background.tsv")
INITIAL_WAITING = DATA.with_name("2024-07_htc_initial_waiting.tsv")
INITIAL_RUNNING = DATA.with_name("2024-07_htc_initial_running.json")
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


def simulate(scored_records, policy, initial, initial_waiting=(), background=(),
             window_end=AUGUST_START):
    validate_initial_state(initial, window_end)
    window_start = initial["current_time"]
    nodes = {node["node_id"]: Node(node["node_id"], node["cpus"], node["memory_mb"],
                                   node["cpus"], node["memory_mb"]) for node in initial["nodes"]}
    cpus = sum(node.cpus for node in nodes.values())
    memory_mb = sum(node.memory_mb for node in nodes.values())
    waiting = {}
    durations = {}
    running = []
    waits = []
    initial_ids = set()
    scored_ids = set()
    cpu_seconds = memory_seconds = 0

    def change_resources(node_id, cpu, memory):
        node = nodes[node_id]
        nodes[node_id] = Node(node_id, node.cpus, node.memory_mb,
                              node.free_cpus + cpu, node.free_memory_mb + memory)

    for job in initial["running_jobs"]:
        initial_ids.add(job["job_id"])
        cpu, memory = job["alloccpus"], job["allocmem"]
        remaining, node_id = job["remaining_seconds"], job["node_id"]
        change_resources(node_id, -cpu, -memory)
        heapq.heappush(running, (window_start + remaining, node_id, cpu, memory))
        seconds = min(remaining, window_end - window_start)
        cpu_seconds += cpu * seconds
        memory_seconds += memory * seconds
    # Initially waiting jobs can have eligibility times before the arrival window.
    for job, elapsed in checked_jobs(initial_waiting, nodes, None, window_start):
        if job.job_id in initial_ids:
            raise ValueError(f"Duplicate initial job {job.job_id}.")
        initial_ids.add(job.job_id)
        waiting[job.job_id] = job
        durations[job.job_id] = elapsed

    def scored_jobs():
        for job, elapsed in scored_records:
            scored_ids.add(job.job_id)
            yield job, elapsed

    arrivals = heapq.merge(scored_jobs(), background,
                          key=lambda record: (record[0].eligible, record[0].job_id))
    arrivals = iter(checked_jobs(arrivals, nodes, window_start, window_end))
    incoming = next(arrivals, None)
    initial_decision = bool(waiting)

    while incoming is not None or waiting or running:
        events = [window_start] if initial_decision else []
        initial_decision = False
        if incoming is not None:
            events.append(incoming[0].eligible)
        if running:
            events.append(running[0][0])
        if not events:
            raise PolicyError("DEADLOCK", "Jobs are waiting with no future event.")
        current_time = min(events)
        while running and running[0][0] == current_time:
            _, node_id, used_cpus, used_memory = heapq.heappop(running)
            change_resources(node_id, used_cpus, used_memory)
        while incoming is not None and incoming[0].eligible == current_time:
            job, elapsed = incoming
            if job.job_id in initial_ids:
                raise ValueError(f"Arrival {job.job_id} is also in the initial state.")
            waiting[job.job_id] = job
            durations[job.job_id] = elapsed
            incoming = next(arrivals, None)
        if not waiting:
            continue

        state = SchedulerState(current_time, tuple(nodes.values()), waiting.values())
        try:
            selected = policy(state)
        except BaseException as exc:
            raise PolicyError("RUNTIME_ERROR", f"{type(exc).__name__}: {exc}") from exc
        validate_selection(selected, waiting, nodes)
        for job_id, node_id in selected:
            job = waiting.pop(job_id)
            end = current_time + durations.pop(job_id)
            change_resources(node_id, -job.alloccpus, -job.allocmem)
            heapq.heappush(running, (end, node_id, job.alloccpus, job.allocmem))
            if job_id in scored_ids:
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
    }


def run_worker(policy, data, background, initial_waiting, initial_running):
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            schedule = load_policy(policy)
            with initial_running.open(encoding="utf-8") as source:
                initial = json.load(source)
            result = simulate(load_jobs(data), schedule, initial,
                              initial_waiting=load_jobs(initial_waiting), background=load_jobs(background))
    except PolicyError as exc:
        result = {"status": exc.status, "error": str(exc)}
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


def run_replay(policy, data, timeout, background=BACKGROUND,
               initial_waiting=INITIAL_WAITING, initial_running=INITIAL_RUNNING):
    if math.isnan(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive seconds or inf.")
    command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), str(policy),
               "--data", str(data), "--background", str(background),
               "--initial-waiting", str(initial_waiting), "--initial-running", str(initial_running),
               "--worker"]
    started = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                 timeout=None if timeout == math.inf else timeout, check=True)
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
    parser.add_argument("--data", type=Path, default=DATA, help="scored cohort TSV")
    parser.add_argument("--background", type=Path, default=BACKGROUND, help="background arrivals TSV")
    parser.add_argument("--initial-waiting", type=Path, default=INITIAL_WAITING, help="initial waiting queue TSV")
    parser.add_argument("--initial-running", type=Path, default=INITIAL_RUNNING,
                        help="node inventory and initial running reservations JSON")
    parser.add_argument("--timeout", type=float, help="whole-replay limit in seconds, or inf for no limit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return run_worker(args.policy, args.data, args.background, args.initial_waiting, args.initial_running)
    if args.timeout is None:
        parser.error("--timeout is required")
    try:
        result = run_replay(args.policy, args.data, args.timeout, args.background,
                            args.initial_waiting, args.initial_running)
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
