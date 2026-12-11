from math import log
from scheduler_interface import Job, SchedulerState


TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000

# Heuristic parameters; these are not fitted to historical workload data.
DURATION_WEIGHT = 0.65
RESOURCE_WEIGHT = 0.45
AGING_SECONDS = 14400

# Minimum and maximum waiting times for starvation protection.
SOFT_AGE_MIN = 21600
SOFT_AGE_MAX = 86400
HARD_AGE_MIN = 86400
HARD_AGE_MAX = 259200

# Bound the initial ranking work when the waiting queue is very large.
FULL_QUEUE_LIMIT = 4096
OLDEST_WINDOW = 2048
NEWEST_WINDOW = 1024
MIDDLE_SAMPLES = 512
BACKFILL_CHUNK = 1024


def fits(job: Job, cpus: int, memory: int) -> bool:
    return job.alloccpus <= cpus and job.allocmem <= memory


def priority(
    job: Job,
    now: int,
    cpu_scale: float,
    memory_scale: float,
) -> float:
    """
    Lower scores receive higher scheduling priority.

    Favor shorter requested durations and smaller resource footprints,
    while progressively increasing priority as waiting time grows.

    The time limit is only a noisy duration estimate, so its influence
    is deliberately sublinear.
    """
    cpu_share = job.alloccpus * cpu_scale
    memory_share = job.allocmem * memory_scale

    # Account for both resources, emphasizing the more constrained one.
    footprint = (
        max(cpu_share, memory_share)
        + 0.25 * min(cpu_share, memory_share)
    )

    age = max(0, now - job.eligible)

    # Equivalent to ranking by:
    # timelimit**0.65 * footprint**0.45 / (age + AGING_SECONDS)
    return (
        DURATION_WEIGHT * log(job.timelimit)
        + RESOURCE_WEIGHT * log(footprint)
        - log(age + AGING_SECONDS)
    )


def pack_jobs(
    jobs,
    now: int,
    free_cpus: int,
    free_memory: int,
    selected: list[int],
) -> tuple[int, int]:
    """
    Rank currently feasible candidates and greedily construct a valid
    batch. Update only the locally created selection list.
    """
    if free_cpus <= 0 or free_memory <= 0:
        return free_cpus, free_memory

    feasible = []
    total_cpus = 0
    total_memory = 0

    min_cpus = free_cpus + 1
    min_memory = free_memory + 1

    for job in jobs:
        if fits(job, free_cpus, free_memory):
            feasible.append(job)
            total_cpus += job.alloccpus
            total_memory += job.allocmem

            if job.alloccpus < min_cpus:
                min_cpus = job.alloccpus

            if job.allocmem < min_memory:
                min_memory = job.allocmem

    if not feasible:
        return free_cpus, free_memory

    # Avoid unnecessary ranking when every feasible candidate can start.
    if total_cpus <= free_cpus and total_memory <= free_memory:
        for job in feasible:
            selected.append(job.job_id)

        return free_cpus - total_cpus, free_memory - total_memory

    # Adjust resource costs according to current resource scarcity.
    # The capacity floors prevent extreme priority changes when one
    # resource is nearly exhausted.
    cpu_scale = 1.0 / max(free_cpus, TOTAL_CPUS * 0.10)
    memory_scale = 1.0 / max(
        free_memory, TOTAL_MEMORY_MB * 0.10
    )

    ranked = []

    for job in feasible:
        score = priority(job, now, cpu_scale, memory_scale)

        ranked.append(
            (score, job.eligible, job.job_id, job)
        )

    # Eligible time and unique job ID provide deterministic tie-breaking.
    ranked.sort()

    for score, eligible, job_id, job in ranked:
        if free_cpus < min_cpus or free_memory < min_memory:
            break

        if fits(job, free_cpus, free_memory):
            selected.append(job_id)
            free_cpus -= job.alloccpus
            free_memory -= job.allocmem

    return free_cpus, free_memory


def schedule(state: SchedulerState) -> list[int]:
    waiting = state.waiting_jobs
    now = state.current_time
    free_cpus = state.free_cpus
    free_memory = state.free_memory_mb

    n = len(waiting)

    if n == 0 or free_cpus <= 0 or free_memory <= 0:
        return []

    if n == 1:
        job = waiting[0]

        if fits(job, free_cpus, free_memory):
            return [job.job_id]

        return []

    selected = []
    start_index = 0

    # Starvation protection for the oldest waiting job.
    #
    # Soft protection: start an sufficiently aged job immediately when
    # it fits, regardless of its ordinary priority.
    #
    # Hard protection: if the oldest job has waited excessively and
    # cannot fit, temporarily stop admitting other jobs so resources
    # can accumulate through completions.
    #
    # No completion-time prediction is attempted because running-job
    # details and actual durations are unavailable.
    oldest = waiting[0]
    oldest_age = max(0, now - oldest.eligible)

    soft_age = max(
        SOFT_AGE_MIN,
        min(SOFT_AGE_MAX, oldest.timelimit),
    )

    hard_age = max(
        HARD_AGE_MIN,
        min(HARD_AGE_MAX, 2 * oldest.timelimit),
    )

    if oldest_age >= soft_age:
        if fits(oldest, free_cpus, free_memory):
            selected.append(oldest.job_id)
            free_cpus -= oldest.alloccpus
            free_memory -= oldest.allocmem
            start_index = 1

        elif oldest_age >= hard_age:
            # Since the oldest job fits the total cluster capacity,
            # this branch implies that some resources are occupied.
            # Running-job completions therefore allow further progress.
            return []

    if free_cpus <= 0 or free_memory <= 0:
        return selected

    remaining_count = n - start_index

    if remaining_count <= FULL_QUEUE_LIMIT:
        pack_jobs(
            waiting[start_index:],
            now,
            free_cpus,
            free_memory,
            selected,
        )

        return selected

    # For very large queues, initially consider:
    #   - older jobs, to control long waiting times;
    #   - newer jobs, to admit short jobs without unnecessary delay;
    #   - evenly distributed middle jobs, to avoid ignoring the backlog.
    #
    # All sampling is deterministic and uses only the supplied state.
    middle_start = start_index + OLDEST_WINDOW
    middle_end = n - NEWEST_WINDOW
    middle_count = middle_end - middle_start

    stride = max(
        1,
        (middle_count + MIDDLE_SAMPLES - 1) // MIDDLE_SAMPLES,
    )

    candidates = list(waiting[start_index:middle_start])
    candidates.extend(waiting[middle_end:])

    for index in range(middle_start, middle_end, stride):
        candidates.append(waiting[index])

    free_cpus, free_memory = pack_jobs(
        candidates,
        now,
        free_cpus,
        free_memory,
        selected,
    )

    if free_cpus <= 0 or free_memory <= 0:
        return selected

    # Backfill residual capacity using previously unexamined jobs.
    # Process bounded chunks rather than sorting the entire backlog.
    #
    # Excluding all sampled indices guarantees that no job can be
    # selected twice, including candidates that were not initially fit.
    if stride > 1:
        for left in range(
            middle_start,
            middle_end,
            BACKFILL_CHUNK,
        ):
            if free_cpus <= 0 or free_memory <= 0:
                break

            right = min(left + BACKFILL_CHUNK, middle_end)

            chunk = (
                waiting[index]
                for index in range(left, right)
                if (index - middle_start) % stride != 0
            )

            free_cpus, free_memory = pack_jobs(
                chunk,
                now,
                free_cpus,
                free_memory,
                selected,
            )

    return selected