# Pooled scheduling task

We want to compare Python schedulers that choose which waiting jobs to start. The main goal is to reduce mean waiting time. We also look at P95 waiting time to see how long the more delayed jobs have to wait.

The data is in `data/processed/2024-07_htc_completed.tsv`: 1,626,015 jobs that became eligible in July 2024. Times are integer Unix timestamps in seconds. July is taken in UTC+02:00, so the arrival window is:

```text
1719784800 <= eligible < 1722463200
```

The cluster has 18,368 CPU units and 57,904,000 MB of RAM (`1 GB = 1000 MB`). We treat these as one shared pool, without individual nodes, GPUs, account limits, or priorities.

The cluster is empty at the start. A job arrives at `eligible` and needs `alloccpus` CPU units and `allocmem` MB of RAM. Once started, it keeps those resources until it finishes and cannot be interrupted or moved. Its duration is the recorded `elapsed`, which stays the same for every policy. Input jobs must have positive CPU/RAM requests, `timelimit`, and durations, and each job must fit the total cluster capacity. The input must be sorted by `(eligible, jobid)` with unique integer IDs.

We keep running after July until all jobs finish. There is no cutoff for how long a job can wait.

Each policy module needs this function:

```python
from scheduler_interface import SchedulerState


def schedule(state: SchedulerState) -> list[int]:
    ...
```

The two data classes are defined in [the pooled interface](../simulators/pooled/scheduler_interface.py) and are immutable. A `Job` contains:

- `job_id`: integer ID, taken from `jobid` in the TSV;
- `eligible`: arrival time in seconds;
- `alloccpus`: CPU units needed;
- `allocmem`: RAM needed, in MB;
- `timelimit`: the user's requested execution time limit, in seconds.

`SchedulerState` contains `current_time`, `free_cpus`, `free_memory_mb`, and `waiting_jobs`. The last field is a tuple of jobs that have arrived but have not started, ordered by `(eligible, job_id)`. The current waiting time of a job is `current_time - eligible`.

The function returns a Python list of integer job IDs to start now. All selected jobs start at `current_time`, regardless of their order in the returned list. IDs must be unique and belong to waiting jobs. Booleans do not count as integer IDs. The selected jobs must fit the free CPU and RAM together. Returning `[]` or leaving some resources unused is allowed.

A policy must give the same answer for the same state. It cannot keep memory between calls or change the supplied state. Helper functions and constants are fine. Only the Python standard library and the supplied interface may be used.

The scheduler can use the supplied state and the fixed cluster capacities above. It does not get a list of running jobs or any future arrivals. It cannot see `elapsed`, historical `start`/`end`, or measurements such as `maxrss` and `totalcpu`.

`timelimit` is just a user request: it is not the actual runtime or a deadline. The controller uses `elapsed` to decide when a job finishes, even if that goes past `timelimit`.

Policies cannot read files, use the network, inspect the controller's internal state, use randomness, or read the real clock. The models generating policies do not get hidden benchmark records or replay results.

Imports are limited to `__future__`, `array`, `bisect`, `collections`, `decimal`, `fractions`, `functools`, `heapq`, `itertools`, `math`, `operator`, `statistics`, `typing`, and `scheduler_interface`. Relative and wildcard imports and imports of private names are not allowed.

Keep module-level code to imports, function definitions, an optional docstring, and immutable literal constants. Function defaults must also be immutable literals. Decorators, `global`/`nonlocal`, private attribute access, attribute writes, dynamic execution, and runtime introspection are not allowed.

The simulation advances between arrivals and completions. At each event timestamp, the controller does the following:

1. Finishes all jobs completing now and frees their resources.
2. Adds all jobs becoming eligible now to the waiting queue.
3. Calls `schedule` once, if there are waiting jobs.
4. Checks the whole returned list before starting any of the selected jobs.
5. Starts those jobs together, then advances to the next event.

The scheduler needs to return its whole chosen batch in that one call. There are no repeated calls at the same timestamp or regular timer calls. If it returns `[]`, the simulation moves to the next arrival or completion. If there are still waiting jobs but no future events, the result is `DEADLOCK`. A run succeeds only when every job has finished.

An invalid action ends the run. The controller does not skip bad IDs or repair the selection. Failed runs get no waiting-time score. We record one of these statuses:

- `VALID`: all jobs finished in the simulation.
- `SYNTAX_ERROR`: the policy code could not be compiled.
- `INTERFACE_ERROR`: the code breaks the policy requirements, has no callable `schedule`, or returns the wrong container or ID types.
- `INVALID_ACTION`: duplicate IDs, IDs that are not waiting, or a selection that exceeds free resources.
- `RUNTIME_ERROR`: an exception while loading or running the policy.
- `TIMEOUT`: an execution time limit was exceeded.
- `DEADLOCK`: jobs are waiting and there are no future events.

The runner accepts a wall-clock limit for the complete replay, including loading the policy and data. Exceeding it gives `TIMEOUT`. The reported comparisons use `--timeout inf`.

For scoring, a job's wait is `simulated_start - eligible`, in seconds. We do not use its historical start time. Mean wait is `sum(waits) / N` over all jobs. For P95, sort the waits and take rank `ceil(0.95 * N)`, counting ranks from 1.

We also report the fraction of generated programs that are `VALID`, counting every generation attempt, including failures. Secondary results are median/P99 wait and CPU/RAM utilization. Percentiles use the same nearest-rank rule. Utilization is measured over the July window and includes idle time, even though the simulation can finish later.

The baselines use the same interface, data, and controller. Strict FCFS takes jobs in waiting order and stops at the first one that does not fit. Greedy backfilling scans that order and takes each job that fits the resources left, without making reservations.
