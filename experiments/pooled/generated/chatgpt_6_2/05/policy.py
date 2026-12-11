from heapq import heapify, heappop
from scheduler_interface import Job, SchedulerState


TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000

# Duration estimation.
MIN_TIMELIMIT = 60
MAX_TIMELIMIT = 1209600
DURATION_OFFSET = 300
DURATION_EXPONENT = 0.75

# Resource-aware prioritization.
RESOURCE_EXPONENT = 0.70
RESOURCE_FLOOR = 0.0001
SECONDARY_RESOURCE_WEIGHT = 0.25

# Waiting-time aging.
AGING_SECONDS = 7200
AGING_EXPONENT = 1.15
MAX_AGING_SECONDS = 31536000

# Starvation protection.
SOFT_RESERVATION_AGE = 43200
HARD_RESERVATION_AGE = 172800


def priority(
    job: Job,
    current_time: int,
    cpu_scale: float,
    memory_scale: float,
) -> float:
    # Time limits are imperfect runtime estimates. Compress their
    # influence to avoid excessively penalizing long requested limits.
    duration = max(
        MIN_TIMELIMIT,
        min(job.timelimit, MAX_TIMELIMIT),
    )

    duration_cost = (
        duration + DURATION_OFFSET
    ) ** DURATION_EXPONENT

    # Account for both resources, emphasizing the more constrained one.
    cpu_share = job.alloccpus * cpu_scale
    memory_share = job.allocmem * memory_scale

    resource_cost = (
        max(cpu_share, memory_share)
        + SECONDARY_RESOURCE_WEIGHT * min(cpu_share, memory_share)
        + RESOURCE_FLOOR
    ) ** RESOURCE_EXPONENT

    # Gradually increase priority as jobs accumulate waiting time.
    age = min(
        MAX_AGING_SECONDS,
        max(0, current_time - job.eligible),
    )

    aging_bonus = (
        1.0 + age / AGING_SECONDS
    ) ** AGING_EXPONENT

    # Lower scores have higher scheduling priority.
    return duration_cost * resource_cost / aging_bonus


def schedule(state: SchedulerState) -> list[int]:
    waiting = state.waiting_jobs
    free_cpus = state.free_cpus
    free_memory = state.free_memory_mb
    now = state.current_time

    selected = []

    if not waiting or free_cpus <= 0 or free_memory <= 0:
        return selected

    # Fast path for a single waiting job.
    if len(waiting) == 1:
        job = waiting[0]

        if (
            job.alloccpus <= free_cpus
            and job.allocmem <= free_memory
        ):
            return [job.job_id]

        return selected

    oldest = waiting[0]
    oldest_age = now - oldest.eligible
    remaining_jobs = iter(waiting)

    # Protect sufficiently old jobs from indefinite backfilling.
    if oldest_age >= SOFT_RESERVATION_AGE:
        oldest_fits = (
            oldest.alloccpus <= free_cpus
            and oldest.allocmem <= free_memory
        )

        if oldest_fits:
            selected.append(oldest.job_id)
            free_cpus -= oldest.alloccpus
            free_memory -= oldest.allocmem
            next(remaining_jobs)

        elif oldest_age >= HARD_RESERVATION_AGE:
            # Stop admitting new work so resources can accumulate.
            # Running-job completion times are unavailable.
            return selected

        elif (
            free_cpus * 5 >= oldest.alloccpus * 4
            and free_memory * 5 >= oldest.allocmem * 4
        ):
            # Soft reservation: the oldest job already has at least
            # 80% of each required resource available.
            return selected

    if free_cpus <= 0 or free_memory <= 0:
        return selected

    # Only consider jobs that can fit individually. Resources can
    # only decrease during construction of the returned batch.
    candidates = []
    total_cpu_demand = 0
    total_memory_demand = 0

    min_cpus = free_cpus + 1
    min_memory = free_memory + 1

    for job in remaining_jobs:
        cpus = job.alloccpus
        memory = job.allocmem

        if cpus <= free_cpus and memory <= free_memory:
            candidates.append(job)

            total_cpu_demand += cpus
            total_memory_demand += memory

            if cpus < min_cpus:
                min_cpus = cpus

            if memory < min_memory:
                min_memory = memory

    if not candidates:
        return selected

    # Avoid priority calculations when there is no resource contention
    # among the currently feasible candidates.
    if (
        total_cpu_demand <= free_cpus
        and total_memory_demand <= free_memory
    ):
        selected.extend(job.job_id for job in candidates)
        return selected

    # Increase the relative cost of requesting scarce resources.
    # Denominator floors prevent extreme weighting near saturation.
    cpu_scale = 1.0 / max(free_cpus, TOTAL_CPUS // 16)
    memory_scale = 1.0 / max(
        free_memory,
        TOTAL_MEMORY_MB // 16,
    )

    # A heap avoids fully sorting the feasible queue when only a
    # relatively small number of jobs can be admitted.
    heap = [
        (
            priority(job, now, cpu_scale, memory_scale),
            job.eligible,
            job.job_id,
            job.alloccpus,
            job.allocmem,
        )
        for job in candidates
    ]

    heapify(heap)

    # Greedy resource-aware backfilling. Jobs that no longer fit are
    # skipped rather than blocking smaller feasible jobs.
    while (
        heap
        and free_cpus >= min_cpus
        and free_memory >= min_memory
    ):
        score, eligible, job_id, cpus, memory = heappop(heap)

        if cpus <= free_cpus and memory <= free_memory:
            selected.append(job_id)
            free_cpus -= cpus
            free_memory -= memory

    return selected