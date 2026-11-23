Write a Python scheduling policy for the simulation below. The main goal is to reduce mean waiting time. P95 waiting time is also reported to check how long the more delayed jobs wait.

The cluster has 18,368 CPU units and 57,904,000 MB of RAM, with 1 GB = 1000 MB. Treat CPU and RAM as one shared pool. There is no placement on individual nodes, and no GPUs, account limits, or priorities.

The cluster starts empty. A job joins the waiting queue at its `eligible` time. Once started, it holds its requested CPU and RAM until it finishes; it cannot be interrupted or moved. Each job has a fixed actual duration, which is known only to the simulator. All jobs have positive resource requests, time limits, and actual durations, and each job fits the total cluster capacity. The simulation continues until every job finishes, including after the arrival window ends. There is no cutoff for how long a job can wait.

The following classes are already provided in `scheduler_interface.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    job_id: int
    eligible: int
    alloccpus: int
    allocmem: int
    timelimit: int


@dataclass(frozen=True)
class SchedulerState:
    current_time: int
    free_cpus: int
    free_memory_mb: int
    waiting_jobs: tuple[Job, ...]
```

Import the classes you need from this module; do not redefine them. Your module must define `schedule(state: SchedulerState) -> list[int]`.

All fields are integers. `job_id` is a unique ID. `eligible` and `current_time` are Unix timestamps in seconds. `alloccpus` and `allocmem` are the job's CPU and RAM requests; RAM is measured in MB. `timelimit` is the user's requested execution time limit in seconds. It is not the actual duration or a deadline. The simulator uses the actual duration even if it exceeds `timelimit`.

`free_cpus` and `free_memory_mb` give the resources available now. `waiting_jobs` is a tuple of jobs that have arrived but have not started, ordered by `(eligible, job_id)`. The current waiting time of a job is `current_time - eligible`.

At each arrival or completion timestamp, the simulator:

1. Finishes all jobs completing now and frees their resources.
2. Adds all jobs becoming eligible now to the waiting queue.
3. Calls `schedule` once if there are waiting jobs.
4. Checks the whole returned batch, then starts all selected jobs at `current_time`.
5. Advances to the next arrival or completion.

Return a Python list of integer job IDs to start now. The IDs must be unique and belong to currently waiting jobs. Booleans are not valid IDs. The total CPU and RAM requests of the whole batch must fit the free resources. All selected jobs start together, regardless of the order of IDs in the list. An invalid batch ends the run; the simulator does not skip bad IDs or repair the selection.

Returning `[]` or leaving resources unused is allowed. Return the whole batch in one call: there are no repeated calls at the same timestamp or periodic timer calls. If you return `[]`, time advances to the next event. If jobs remain waiting and there are no future arrivals or completions, the run fails with deadlock.

The policy can use only the supplied state and the fixed cluster capacities given above. It does not get running-job details or future arrivals. Actual durations (`elapsed`), historical `start`/`end`, and measurements such as `maxrss` and `totalcpu` are hidden.

The policy must be stateless and deterministic: the same state must give the same result. Do not modify the supplied state or jobs, or keep memory between calls. Helper functions and constants are fine. The function will be called many times on a large job stream, so keep the work per call reasonable.

Allowed imports are `__future__`, `array`, `bisect`, `collections`, `decimal`, `fractions`, `functools`, `heapq`, `itertools`, `math`, `operator`, `statistics`, `typing`, and `scheduler_interface`. Do not use relative or wildcard imports, or import private names.

At module level, use only imports, function definitions, an optional docstring, and immutable literal constants. These constants can be numbers, booleans, strings, bytes, `None`, or tuples of these values. Do not compute constants at import time. Function defaults must also be immutable literals. Do not use decorators, `global`, `nonlocal`, attribute writes, attributes starting with `_`, or names starting with `__`.

Do not read files, use the network, inspect the simulator's internal state, use randomness, or read the real clock. The following built-ins are not allowed: `open`, `input`, `exec`, `eval`, `compile`, `globals`, `locals`, `vars`, `getattr`, `setattr`, `delattr`, `dir`, `breakpoint`, `help`, `exit`, and `quit`.

For scoring, each job's wait is `simulated_start - eligible`, in seconds. Mean wait is the sum of these waits divided by the total number of jobs. P95 is the value at rank `ceil(0.95 * N)` after sorting all waits, counting ranks from 1. Median/P99 wait and CPU/RAM utilization are also recorded; utilization is measured over the arrival window, including idle time. The simulator calculates these values. Your function only returns the selected IDs.

A run is valid only if all jobs finish. Invalid code, invalid selections, exceptions, deadlock, or exceeding the whole-run execution time limit cause the run to fail without a waiting-time score.

Return one Python code block containing the complete policy module, with the required imports and the implementation of `schedule`. Do not include the supplied class definitions, a command-line entry point, tests, or an explanation outside the code block. Work only from this description: do not browse, call tools, run or test code, or ask follow-up questions.
