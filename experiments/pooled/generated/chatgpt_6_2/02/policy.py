from math import isqrt
from scheduler_interface import Job, SchedulerState


TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000

# Priority parameters, expressed in seconds where applicable.
AGING_SCALE = 7200
SOFT_RESERVATION_AGE = 43200
HARD_RESERVATION_AGE = 172800

MIN_ESTIMATED_DURATION = 60
MAX_ESTIMATED_DURATION = 1209600
RESOURCE_SIZE_FLOOR = 4
PRIORITY_PRECISION = 1000000000


def fits(job: Job, cpus: int, memory: int) -> bool:
    return job.alloccpus <= cpus and job.allocmem <= memory


def priority(job: Job, current_time: int) -> tuple[int, int, int]:
    """
    Lower values receive higher scheduling priority.

    Prefer jobs with smaller estimated resource-time requirements,
    while progressively increasing the priority of waiting jobs.
    """

    waiting_time = max(0, current_time - job.eligible)

    # Treat the requested time limit as an imperfect runtime estimate.
    # Bound its influence to reduce sensitivity to extreme requests.
    duration = max(
        MIN_ESTIMATED_DURATION,
        min(MAX_ESTIMATED_DURATION, job.timelimit)
    )

    # Express memory demand in equivalent CPU capacity units.
    memory_equivalent = (
        job.allocmem * TOTAL_CPUS + TOTAL_MEMORY_MB - 1
    ) // TOTAL_MEMORY_MB

    # Dominant resource demand accounts for both CPU-bound and
    # memory-bound jobs without counting both resources twice.
    resource_size = (
        max(job.alloccpus, memory_equivalent)
        + RESOURCE_SIZE_FLOOR
    )

    # Square-root scaling moderates the preference for small jobs.
    estimated_cost = isqrt(duration * resource_size * 1024)

    # Aging gradually makes delayed jobs more competitive.
    score = (
        estimated_cost * PRIORITY_PRECISION
    ) // (AGING_SCALE + waiting_time)

    return score, job.eligible, job.job_id


def schedule(state: SchedulerState) -> list[int]:
    waiting = state.waiting_jobs
    free_cpus = state.free_cpus
    free_memory = state.free_memory_mb
    now = state.current_time

    if not waiting or free_cpus <= 0 or free_memory <= 0:
        return []

    # Avoid unnecessary sorting for single-job queues.
    if len(waiting) == 1:
        job = waiting[0]
        if fits(job, free_cpus, free_memory):
            return [job.job_id]
        return []

    selected: list[int] = []
    first_index = 0

    oldest = waiting[0]
    oldest_wait = now - oldest.eligible

    # Hard starvation protection.
    #
    # An exceptionally delayed job receives precedence over ordinary
    # resource-time priorities. If it cannot fit, temporarily drain
    # running work rather than allowing repeated backfilling to prevent
    # it from obtaining sufficient resources.
    #
    # This cannot cause deadlock on an empty cluster because every
    # individual job fits the total cluster capacity.
    if oldest_wait >= HARD_RESERVATION_AGE:
        if not fits(oldest, free_cpus, free_memory):
            return []

        selected.append(oldest.job_id)
        free_cpus -= oldest.alloccpus
        free_memory -= oldest.allocmem
        first_index = 1

        if free_cpus <= 0 or free_memory <= 0:
            return selected

    candidates: list[Job] = []
    candidate_cpus = 0
    candidate_memory = 0
    reservation_key = None

    # Soft reservation for an aging job that is already close to
    # obtaining sufficient resources.
    #
    # Unlike the hard reservation, this still permits jobs with better
    # scheduling priorities to start. Restricting soft reservations
    # to near-fit jobs limits unnecessary resource idling.
    if (
        first_index == 0
        and oldest_wait >= SOFT_RESERVATION_AGE
        and not fits(oldest, free_cpus, free_memory)
        and free_cpus * 4 >= oldest.alloccpus * 3
        and free_memory * 4 >= oldest.allocmem * 3
    ):
        reservation_key = priority(oldest, now)

    # Resources can only decrease while constructing this batch.
    # Jobs that do not fit now cannot become feasible later in this call,
    # so exclude them before sorting.
    for index in range(first_index, len(waiting)):
        job = waiting[index]

        if fits(job, free_cpus, free_memory):
            candidates.append(job)
            candidate_cpus += job.alloccpus
            candidate_memory += job.allocmem

    if not candidates:
        return selected

    # Fast path: when every candidate can start together and there is
    # no active reservation, scheduling order has no effect on waiting.
    if (
        reservation_key is None
        and candidate_cpus <= free_cpus
        and candidate_memory <= free_memory
    ):
        selected.extend(job.job_id for job in candidates)
        return selected

    # Calculate priorities once per feasible job.
    ranked = [(priority(job, now), job) for job in candidates]
    ranked.sort(key=lambda item: item[0])

    # Greedy resource-aware backfilling.
    #
    # A job that cannot fit after earlier selections is skipped rather
    # than blocking subsequent smaller jobs. This keeps both resource
    # pools productive while favoring low estimated resource-time jobs.
    for job_key, job in ranked:
        if free_cpus <= 0 or free_memory <= 0:
            break

        # Preserve available resources for the aging reservation once
        # all higher-priority feasible candidates have been considered.
        if reservation_key is not None and job_key >= reservation_key:
            break

        if not fits(job, free_cpus, free_memory):
            continue

        selected.append(job.job_id)
        free_cpus -= job.alloccpus
        free_memory -= job.allocmem

    return selected