from heapq import heapify, heappop
from math import log2
from scheduler_interface import Job, SchedulerState


TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000

TIME_WEIGHT = 0.70
RESOURCE_WEIGHT = 0.65
AGE_WEIGHT = 1.00
AGE_SCALE = 3600

SCARCITY_FLOOR = 0.05

MIN_PROTECTION_AGE = 3600
MAX_PROTECTION_AGE = 14400

# These heuristic parameters are not calibrated against a workload trace.
# The policy has not been benchmarked or tested.


def priority(
    job: Job,
    current_time: int,
    cpu_weight: float,
    memory_weight: float,
) -> float:
    # Prefer shorter requested execution times and smaller resource
    # footprints, while gradually increasing priority with waiting time.
    #
    # Fractional exponents reduce sensitivity to inaccurate time limits
    # and prevent resource size from dominating the priority excessively.

    footprint = (
        job.alloccpus * cpu_weight
        + job.allocmem * memory_weight
    )

    waiting_time = current_time - job.eligible

    # Logarithmic representation of:
    #
    # timelimit**TIME_WEIGHT * footprint**RESOURCE_WEIGHT
    # -------------------------------------------------
    #       (AGE_SCALE + waiting_time)**AGE_WEIGHT
    #
    # Lower scores have higher priority.

    return (
        TIME_WEIGHT * log2(job.timelimit)
        + RESOURCE_WEIGHT * log2(footprint)
        - AGE_WEIGHT * log2(AGE_SCALE + waiting_time)
    )


def schedule(state: SchedulerState) -> list[int]:
    waiting = state.waiting_jobs
    free_cpus = state.free_cpus
    free_memory = state.free_memory_mb
    now = state.current_time

    count = len(waiting)

    if count == 0 or free_cpus <= 0 or free_memory <= 0:
        return []

    oldest = waiting[0]

    # Fast path for a single waiting job.
    if count == 1:
        if (
            oldest.alloccpus <= free_cpus
            and oldest.allocmem <= free_memory
        ):
            return [oldest.job_id]

        return []

    selected = []
    first_index = 0

    # Protect unusually delayed jobs against starvation and resource
    # fragmentation. Compare the oldest job's waiting time with the
    # queue median so that ordinary congestion does not automatically
    # turn the policy into FCFS.
    #
    # Waiting jobs are already ordered by eligibility time, so the
    # median waiting time can be obtained without sorting.

    oldest_wait = now - oldest.eligible
    median_wait = now - waiting[count // 2].eligible

    protection_delay = max(
        MIN_PROTECTION_AGE,
        min(MAX_PROTECTION_AGE, oldest.timelimit // 2),
    )

    protection_threshold = (
        protection_delay
        + median_wait
        + median_wait // 2
    )

    if oldest_wait >= protection_threshold:
        if (
            oldest.alloccpus <= free_cpus
            and oldest.allocmem <= free_memory
        ):
            selected.append(oldest.job_id)
            free_cpus -= oldest.alloccpus
            free_memory -= oldest.allocmem
            first_index = 1

        else:
            # Temporarily drain resources for the unusually delayed
            # job. Without running-job completion estimates, safe
            # reservation-based backfilling cannot be guaranteed.
            #
            # This cannot cause deadlock: if the protected job does
            # not fit, at least one running job holds resources,
            # and a future completion event must occur.
            return []

    if free_cpus <= 0 or free_memory <= 0:
        return selected

    # Collect only jobs that individually fit the remaining resources.
    # A job that cannot fit now cannot become feasible later in this
    # call, since available resources only decrease.

    candidates = []
    total_candidate_cpus = 0
    total_candidate_memory = 0

    min_cpus = TOTAL_CPUS
    min_memory = TOTAL_MEMORY_MB

    for index in range(first_index, count):
        job = waiting[index]

        if (
            job.alloccpus <= free_cpus
            and job.allocmem <= free_memory
        ):
            candidates.append(job)

            total_candidate_cpus += job.alloccpus
            total_candidate_memory += job.allocmem

            if job.alloccpus < min_cpus:
                min_cpus = job.alloccpus

            if job.allocmem < min_memory:
                min_memory = job.allocmem

    if not candidates:
        return selected

    # Avoid calculating priorities when every feasible job can start.
    if (
        total_candidate_cpus <= free_cpus
        and total_candidate_memory <= free_memory
    ):
        selected.extend(job.job_id for job in candidates)
        return selected

    # Normalize CPU and RAM requests by their cluster capacities.
    # Increase the relative cost of whichever resource is currently
    # scarcer, encouraging complementary resource usage.
    #
    # The scarcity floor prevents excessively large weights when
    # either resource is nearly exhausted.

    cpu_weight = 1.0 / (
        TOTAL_CPUS
        * (SCARCITY_FLOOR + free_cpus / TOTAL_CPUS) ** 0.5
    )

    memory_weight = 1.0 / (
        TOTAL_MEMORY_MB
        * (SCARCITY_FLOOR + free_memory / TOTAL_MEMORY_MB) ** 0.5
    )

    # Build a priority heap in linear time rather than sorting the
    # entire queue. This is useful when only a few jobs can start
    # at a particular event.

    heap = [
        (
            priority(job, now, cpu_weight, memory_weight),
            job.eligible,
            job.job_id,
            job.alloccpus,
            job.allocmem,
        )
        for job in candidates
    ]

    heapify(heap)

    # Track resource reductions so that large heaps can occasionally
    # be purged of jobs that are no longer feasible.

    last_filter_cpus = free_cpus
    last_filter_memory = free_memory
    rejected = 0

    # Greedy priority scheduling with opportunistic backfilling.
    # Skip jobs that no longer fit and continue looking for smaller
    # jobs rather than stopping at the first infeasible request.

    while heap:
        if free_cpus < min_cpus or free_memory < min_memory:
            break

        score, eligible, job_id, cpus, memory = heappop(heap)

        if cpus <= free_cpus and memory <= free_memory:
            selected.append(job_id)
            free_cpus -= cpus
            free_memory -= memory

        else:
            rejected += 1

            # Avoid repeatedly popping infeasible entries after
            # a substantial reduction in available resources.

            if (
                rejected >= 32
                and len(heap) > 128
                and (
                    free_cpus * 4 <= last_filter_cpus * 3
                    or free_memory * 4 <= last_filter_memory * 3
                )
            ):
                heap = [
                    entry
                    for entry in heap
                    if (
                        entry[3] <= free_cpus
                        and entry[4] <= free_memory
                    )
                ]

                if not heap:
                    break

                heapify(heap)

                min_cpus = min(entry[3] for entry in heap)
                min_memory = min(entry[4] for entry in heap)

                last_filter_cpus = free_cpus
                last_filter_memory = free_memory
                rejected = 0

    return selected