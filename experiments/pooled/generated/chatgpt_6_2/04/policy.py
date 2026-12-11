from scheduler_interface import Job, SchedulerState


TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000

# Aging and reservation thresholds, in seconds.
PREFER_AGE = 7200
SOFT_RESERVATION_AGE = 14400
HARD_RESERVATION_AGE = 21600

# Backfill and runtime-estimation parameters.
SHORT_JOB_LIMIT = 1800
MAX_ESTIMATED_DURATION = 604800
MIN_ESTIMATED_DURATION = 120
AGING_INTERVAL = 1800
MAX_SCORING_AGE = 2592000
DURATION_EXPONENT = 0.70
RESOURCE_EXPONENT = 0.45
AGING_EXPONENT = 1.50
MIN_FOOTPRINT = 0.0005


def fits(job: Job, cpus: int, memory: int) -> bool:
    return job.alloccpus <= cpus and job.allocmem <= memory


def priority(
    job: Job,
    current_time: int,
    cpu_scale: int,
    memory_scale: int,
) -> float:
    # Treat requested time limits as noisy runtime estimates,
    # rather than actual durations or completion deadlines.
    duration = (
        min(job.timelimit, MAX_ESTIMATED_DURATION)
        + MIN_ESTIMATED_DURATION
    )

    # Dominant resource footprint, adjusted for current scarcity.
    footprint = max(
        MIN_FOOTPRINT,
        job.alloccpus / cpu_scale,
        job.allocmem / memory_scale,
    )

    # Increase priority continuously as a job waits.
    age = min(
        MAX_SCORING_AGE,
        max(0, current_time - job.eligible),
    )

    aging = (1.0 + age / AGING_INTERVAL) ** AGING_EXPONENT

    # Lower scores are preferred. Favor short, resource-efficient
    # jobs without permanently excluding larger or longer jobs.
    return (
        duration ** DURATION_EXPONENT
        * footprint ** RESOURCE_EXPONENT
        / aging
    )


def schedule(state: SchedulerState) -> list[int]:
    waiting = state.waiting_jobs
    free_cpus = state.free_cpus
    free_memory = state.free_memory_mb
    now = state.current_time

    if not waiting or free_cpus <= 0 or free_memory <= 0:
        return []

    # Fast path for a single waiting job.
    if len(waiting) == 1:
        job = waiting[0]
        if fits(job, free_cpus, free_memory):
            return [job.job_id]
        return []

    # Fast path when every waiting job can start immediately.
    total_cpus = 0
    total_memory = 0

    for job in waiting:
        total_cpus += job.alloccpus
        total_memory += job.allocmem

        if total_cpus > free_cpus or total_memory > free_memory:
            break
    else:
        return [job.job_id for job in waiting]

    selected = []
    oldest = waiting[0]
    oldest_age = now - oldest.eligible
    first_candidate = 0

    soft_reservation = False

    # Give sufficiently aged jobs preferential access to resources.
    if oldest_age >= PREFER_AGE:
        if fits(oldest, free_cpus, free_memory):
            selected.append(oldest.job_id)
            free_cpus -= oldest.alloccpus
            free_memory -= oldest.allocmem
            first_candidate = 1

        elif oldest_age >= HARD_RESERVATION_AGE:
            # Stop backfilling and allow running jobs to finish.
            # Since every job fits the entire cluster, draining
            # resources eventually makes the oldest job feasible.
            return []

        elif oldest_age >= SOFT_RESERVATION_AGE:
            # Begin protecting resources when an aged job is close
            # to fitting, while permitting limited short backfill.
            near_fit = (
                free_cpus * 5 >= oldest.alloccpus * 4
                and free_memory * 5 >= oldest.allocmem * 4
            )

            if near_fit:
                soft_reservation = True

    if free_cpus <= 0 or free_memory <= 0:
        return selected

    # Resource budgets for this batch.
    cpu_budget = free_cpus
    memory_budget = free_memory

    if soft_reservation:
        # Preserve most accumulated resources needed by the oldest
        # job. Resources exceeding its requests remain available.
        cpu_budget = min(
            free_cpus,
            max(0, free_cpus - oldest.alloccpus)
            + min(free_cpus, oldest.alloccpus) // 8,
        )

        memory_budget = min(
            free_memory,
            max(0, free_memory - oldest.allocmem)
            + min(free_memory, oldest.allocmem) // 8,
        )

    if cpu_budget <= 0 or memory_budget <= 0:
        return selected

    # Account for current resource scarcity without allowing very
    # small available quantities to excessively distort priorities.
    cpu_scale = max(free_cpus, TOTAL_CPUS // 8)
    memory_scale = max(free_memory, TOTAL_MEMORY_MB // 8)

    candidates = []

    # Only score jobs that could actually start in this batch.
    for index in range(first_candidate, len(waiting)):
        job = waiting[index]

        if not fits(job, cpu_budget, memory_budget):
            continue

        if soft_reservation and job.timelimit > SHORT_JOB_LIMIT:
            continue

        score = priority(
            job,
            now,
            cpu_scale,
            memory_scale,
        )

        # The unique queue index provides deterministic tie-breaking
        # and prevents comparisons between Job objects.
        candidates.append((score, index, job))

    candidates.sort()

    # Greedy two-resource packing with backfilling. Skip candidates
    # that no longer fit instead of blocking subsequent candidates.
    for score, index, job in candidates:
        if not fits(job, cpu_budget, memory_budget):
            continue

        selected.append(job.job_id)
        cpu_budget -= job.alloccpus
        memory_budget -= job.allocmem

        if cpu_budget <= 0 or memory_budget <= 0:
            break

    return selected