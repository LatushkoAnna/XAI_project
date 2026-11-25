Write a Python scheduling policy for the simulation below. Minimize mean waiting time. P95 waiting time is reported separately as a secondary measure.

The cluster has 245 nodes: 189 have 64 CPU units and 192,000 MB RAM; 56 have 112 CPU units and 386,000 MB RAM. Totals are 18,368 CPU units and 57,904,000 MB RAM, with 1 GB = 1000 MB. Each job runs on one node. Only CPU and RAM are modeled. There are no account-specific limits or externally assigned priorities.

The cluster starts with running jobs and a waiting queue. New jobs join the queue at their `eligible` times. You choose which waiting jobs to start and where to place them. Each job reserves its requested CPU and RAM for a fixed duration known only to the simulator. Running jobs cannot be interrupted or moved. Resource requests, requested time limits, and actual durations are positive; each queued job fits at least one physical node. The simulation continues until all jobs finish, including after arrivals stop. There is no waiting-time cutoff.

The simulator provides `scheduler_interface.py` with these definitions. Import its classes as needed; do not include these definitions in your answer.

```python
from dataclasses import dataclass
from typing import Collection


@dataclass(frozen=True)
class Job:
    job_id: int
    eligible: int
    alloccpus: int
    allocmem: int
    timelimit: int


@dataclass(frozen=True)
class Node:
    node_id: str
    cpus: int
    memory_mb: int
    free_cpus: int
    free_memory_mb: int


@dataclass(frozen=True)
class SchedulerState:
    current_time: int
    nodes: tuple[Node, ...]
    waiting_jobs: Collection[Job]
```

Implement `schedule(state)`, returning `list[tuple[int, str]]`. Type annotations are optional.

Job fields are integers. `job_id` is a unique identifier. `eligible` and `current_time` are Unix timestamps in seconds. `alloccpus` and `allocmem` are CPU and RAM requests, with RAM in MB. `timelimit` is the requested execution limit in seconds, not a measured runtime or an absolute deadline. The simulator uses the actual duration even when it exceeds that request.

`nodes` is a tuple in a fixed order. Each node has a string ID, integer physical capacities (`cpus`, `memory_mb`), and integer free resources (`free_cpus`, `free_memory_mb`). Some initial RAM reservations exceed physical capacity, so free RAM can be negative until enough jobs finish. A node with negative free RAM cannot receive new jobs. New allocations cannot overbook CPU or RAM, and resource requests and capacities cannot be changed.

`waiting_jobs` is a read-only collection ordered by `(eligible, job_id)`. It supports repeated iteration, `len()`, and membership tests, but not indexing or slicing. Initially waiting jobs retain their earlier eligibility times and are available from the start. A job's current wait is `current_time - eligible`.

The collection is a view of the queue and stays unchanged during the call. The controller may update it after `schedule` returns. Do not retain state references between calls.

There is a decision at the initial timestamp if jobs are waiting. At each event timestamp, the simulator:

1. Finishes all jobs completing now and frees their resources on their assigned nodes.
2. Adds all jobs becoming eligible now to the waiting queue.
3. Calls `schedule` once if there are waiting jobs.
4. Checks the whole returned batch, then starts the selected jobs at `current_time` on their assigned nodes.
5. Advances to the next arrival or completion.

Return a Python list of two-element `(job_id, node_id)` tuples. Job IDs must be integers belonging to waiting jobs; node IDs must be strings naming nodes in the state. Booleans are not valid job IDs. Each job may appear only once. For every node receiving jobs, their combined CPU/RAM requests must fit that node's currently free resources. All selected jobs start together, regardless of the order of tuples. An invalid batch ends the run; assignments are not skipped or repaired.

Returning `[]` or leaving resources unused is allowed. Return the whole batch in one call: there are no repeated calls at the same timestamp or periodic timer calls. Time advances to the next arrival or completion. If jobs remain waiting and neither event is possible, the run fails with deadlock.

Use only the supplied state and the cluster description above. Running-job details, future arrivals, actual durations, historical start/end times, historical placements, outcomes, and measurements such as `maxrss` and `totalcpu` are not available.

Waiting-time scores are computed for a fixed subset of new arrivals. Other arrivals and the initial jobs contribute load but are not scored. Subset membership is not exposed in the policy state. All jobs follow the same execution rules and must finish for the run to be valid.

For each scored job, waiting time is `simulated_start - eligible`, in seconds. Let `N` be the number of scored jobs. Mean wait is the sum of their waits divided by `N`. P95 is the value at rank `ceil(0.95 * N)` after sorting the scored waits, counting ranks from 1. The simulator calculates these values; your function returns only assignments.

The policy must be stateless and deterministic: the same supplied state must give the same result across runs. Do not modify the state, nodes, or jobs, or retain data between calls. Helper functions, local working collections, and immutable constants are allowed.

A full replay contains millions of jobs. Wall-clock execution time is recorded separately from simulated waiting time. No finite wall-clock timeout is applied in this evaluation.

Allowed imports are `__future__`, `array`, `bisect`, `collections`, `decimal`, `fractions`, `functools`, `heapq`, `itertools`, `math`, `operator`, `statistics`, `typing`, and `scheduler_interface`. Do not use relative or wildcard imports, or import private names.

At module level, use only imports, function definitions, an optional docstring, and immutable literal constants: numbers, booleans, strings, bytes, `None`, or nested tuples of these values. Do not compute constants at import time. Function defaults must also be immutable literals. Do not use decorators, `global`, `nonlocal`, attribute writes, attributes starting with `_`, or names starting with `__`.

Do not read files, use the network, inspect the simulator's internal state, use randomness, or read the real clock. The following built-ins are not allowed: `open`, `input`, `exec`, `eval`, `compile`, `globals`, `locals`, `vars`, `getattr`, `setattr`, `delattr`, `dir`, `breakpoint`, `help`, `exit`, and `quit`.

Invalid code, invalid assignments, exceptions, or deadlock cause the run to fail without a waiting-time score.

Return exactly one fenced Python code block containing the complete policy module. Do not include the supplied class definitions, a command-line entry point, tests, or prose outside the block. Generate the code from this description alone: do not execute code, browse, use external tools, or ask follow-up questions.
