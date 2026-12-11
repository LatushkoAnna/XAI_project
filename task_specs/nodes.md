# Node scheduling task

We want to compare Python schedulers that choose which waiting jobs to start and which nodes to put them on. The main goal is to reduce mean waiting time. We also look at P95 waiting time to see how long the more delayed jobs have to wait.

The data is in `data/processed/2024-07_htc_completed.tsv`: 1,626,015 jobs that became eligible in July 2024. Times are integer Unix timestamps in seconds. July is taken in UTC+02:00, so the arrival window is:

```text
1719784800 <= eligible < 1722463200
```

The cluster has 245 nodes: a004–a192 each have 64 CPU units and 192,000 MB RAM; b001–b056 each have 112 CPU units and 386,000 MB RAM. Totals are 18,368 CPU units and 57,904,000 MB RAM (`1 GB = 1000 MB`). Each job runs on one node. GPUs, account limits, and priorities are not modeled.

The other inputs are in the same `data/processed/` directory:

- `2024-07_htc_background.tsv`: 521,903 July arrivals whose recorded outcome was not `completed`;
- `2024-07_htc_initial_waiting.tsv`: 394 jobs eligible before July that had not started at the boundary;
- `2024-07_htc_initial_running.json`: the node inventory and 5,134 jobs already running at the boundary.

Already-running jobs keep their recorded nodes and remaining execution times. Initially waiting jobs are available for the first decision and retain their earlier eligibility times. New arrivals from both July TSVs are merged by `(eligible, jobid)`. IDs must be unique across all inputs.

A queued job needs `alloccpus` CPU units and `allocmem` MB RAM on its assigned node. Once started, it keeps those resources until it finishes and cannot be interrupted or moved. Its duration is the recorded `elapsed`, which stays the same for every policy. Background jobs follow this same rule: their historical termination events are not recreated. Queued jobs must have positive CPU/RAM requests, `timelimit`, and durations, and must fit at least one physical node. Each queue input must be sorted by `(eligible, jobid)`.

New allocations cannot exceed physical CPU or RAM. Some initial historical RAM reservations already exceed node capacity; these are preserved in full. Such nodes can have negative free RAM until enough reservations end. This does not permit new overbooking.

We keep running after July until all jobs finish. There is no cutoff for how long a job can wait.

Each policy module needs this function:

```python
from scheduler_interface import SchedulerState


def schedule(state: SchedulerState) -> list[tuple[int, str]]:
    ...
```

The three data classes are defined in [the node interface](../simulators/nodes/scheduler_interface.py). Their fields cannot be reassigned by the policy. A `Job` contains:

- `job_id`: integer ID, taken from `jobid` in the TSV;
- `eligible`: arrival time in seconds;
- `alloccpus`: CPU units needed;
- `allocmem`: RAM needed, in MB;
- `timelimit`: the user's requested execution time limit, in seconds.

`Node` contains `node_id`, `cpus`, `memory_mb`, `free_cpus`, and `free_memory_mb`. Its ID is a string; capacities and free resources are integers. `cpus` and `memory_mb` are physical capacities. `free_memory_mb` can be negative because of initial overbooking.

`SchedulerState` contains `current_time`, `nodes`, and `waiting_jobs`. Nodes are a tuple in inventory order: a004–a192 followed by b001–b056. Waiting jobs are an ordered, read-only collection in `(eligible, job_id)` order. It supports iteration, `len()`, and membership tests, but not indexing or slicing. Use `next(iter(state.waiting_jobs))` to get the first job, or make a list when indexing is needed. The current waiting time of a job is `current_time - eligible`.

The waiting collection is a view of the current queue, valid for the duration of the call. The controller updates the queue only after `schedule` returns. Policies must not retain state references between calls.

The function returns a Python list of `(job_id, node_id)` tuples. Each job ID must be an integer belonging to a waiting job, and each node ID must name a node in the state. A job may appear only once. Booleans do not count as integer IDs. For each node receiving jobs, those jobs together must fit its free CPU and RAM. Nodes with negative free RAM cannot receive new jobs. All selected jobs start at `current_time`, regardless of their order in the returned list. Returning `[]` or leaving some resources unused is allowed.

A policy must give the same answer for the same state. It cannot keep memory between calls or change the supplied state. Helper functions and constants are fine. Only the Python standard library and the supplied interface may be used.

The scheduler can use the supplied state and the fixed cluster capacities above. It does not get a list of running jobs or any future arrivals. It cannot see `elapsed`, historical `start`/`end`, outcomes, historical placements, or measurements such as `maxrss` and `totalcpu`. Scored and background jobs are not distinguished in the policy state.

`timelimit` is just a user request: it is not the actual runtime or a deadline. The controller uses `elapsed` to decide when a job finishes, even if that goes past `timelimit`.

Policies cannot read files, use the network, inspect the controller's internal state, use randomness, or read the real clock. The models generating policies do not get hidden benchmark records or replay results.

Imports are limited to `__future__`, `array`, `bisect`, `collections`, `decimal`, `fractions`, `functools`, `heapq`, `itertools`, `math`, `operator`, `statistics`, `typing`, and `scheduler_interface`. Relative and wildcard imports and imports of private names are not allowed.

Keep module-level code to imports, function definitions, an optional docstring, and immutable literal constants. Function defaults must also be immutable literals. Decorators, `global`/`nonlocal`, private attribute access, attribute writes, dynamic execution, and runtime introspection are not allowed.

The first decision is at the July boundary if jobs are waiting. The simulation then advances between arrivals and completions. At each event timestamp, the controller does the following:

1. Finishes all jobs completing now and frees their resources on their assigned nodes.
2. Adds all jobs becoming eligible now to the waiting queue.
3. Calls `schedule` once, if there are waiting jobs.
4. Checks the whole returned list before starting any of the selected jobs.
5. Starts those jobs together, then advances to the next event.

The scheduler needs to return its whole chosen batch in that one call. There are no repeated calls at the same timestamp or regular timer calls. If it returns `[]`, the simulation moves to the next arrival or completion. If there are still waiting jobs but no future events, the result is `DEADLOCK`. A run succeeds only when every job has finished.

An invalid action ends the run. The controller does not skip bad IDs or repair the selection. Failed runs get no waiting-time score. We record one of these statuses:

- `VALID`: all jobs finished in the simulation.
- `SYNTAX_ERROR`: the policy code could not be compiled.
- `INTERFACE_ERROR`: the code breaks the policy requirements, has no callable `schedule`, or returns the wrong container or ID types.
- `INVALID_ACTION`: duplicate job IDs, jobs that are not waiting, unknown nodes, or a selection that exceeds a node's free resources.
- `RUNTIME_ERROR`: an exception while loading or running the policy.
- `TIMEOUT`: an execution time limit was exceeded.
- `DEADLOCK`: jobs are waiting and there are no future events.

The runner accepts a wall-clock limit for the complete replay, including loading the policy and all inputs. Exceeding it gives `TIMEOUT`. `--timeout inf` disables the limit while retaining the recorded wall-clock execution time. All candidates in a comparison use the same setting.

Only the original completed-job cohort is scored. A job's wait is `simulated_start - eligible`, in seconds. We do not use its historical start time. Mean wait is `sum(waits) / N` over the scored cohort. For P95, sort those waits and take rank `ceil(0.95 * N)`, counting ranks from 1.

We also report the fraction of generated programs that are `VALID`, counting every generation attempt, including failures. Secondary results are median/P99 wait and CPU/RAM utilization. Percentiles use the same nearest-rank rule. Utilization counts all initial, background, and scored executions inside July, divided by physical capacity over the full window, including idle time. The simulation can finish later.

The baselines use the same interface, data, and controller. Both place jobs on the first fitting node in inventory order, accounting for the whole selected batch. Strict FCFS takes jobs in waiting order and stops at the first one that cannot be placed. Greedy backfilling skips unplaceable jobs and continues scanning, without making reservations.
