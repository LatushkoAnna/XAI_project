from scheduler_interface import SchedulerState

TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000

MAX_TIME_ESTIMATE = 1209600
MAX_AGE = 31536000
AGE_SCALE = 7200


def schedule(state: SchedulerState) -> list[int]:
    waiting = state.waiting_jobs
    free_cpus = state.free_cpus
    free_mem = state.free_memory_mb

    if not waiting or free_cpus <= 0 or free_mem <= 0:
        return []

    # Fast path: start everything when the entire queue fits.
    total_cpus = 0
    total_mem = 0

    for job in waiting:
        total_cpus += job.alloccpus
        total_mem += job.allocmem

        if total_cpus > free_cpus or total_mem > free_mem:
            break
    else:
        return [job.job_id for job in waiting]

    now = state.current_time

    # Estimate which resource is under greater queue pressure.
    queued_cpus = 0
    queued_mem = 0

    for job in waiting:
        queued_cpus += job.alloccpus
        queued_mem += job.allocmem

    cpu_pressure = max(1.0, queued_cpus / TOTAL_CPUS)
    mem_pressure = max(1.0, queued_mem / TOTAL_MEMORY_MB)

    pressure_sum = cpu_pressure + mem_pressure

    cpu_weight = cpu_pressure / pressure_sum
    mem_weight = mem_pressure / pressure_sum

    candidates = []

    for job in waiting:
        cpus = job.alloccpus
        mem = job.allocmem

        if cpus > free_cpus or mem > free_mem:
            continue

        # Time limits are imperfect runtime predictors.
        # Compress their range to avoid excessive reliance on them.
        estimated_time = min(job.timelimit, MAX_TIME_ESTIMATE)
        duration_cost = (estimated_time + 300.0) ** 0.65

        # Account for both resource consumption and the dominant
        # resource, while adapting to current queue pressure.
        cpu_fraction = cpus / TOTAL_CPUS
        mem_fraction = mem / TOTAL_MEMORY_MB

        weighted_demand = (
            cpu_weight * cpu_fraction
            + mem_weight * mem_fraction
        )

        dominant_demand = max(cpu_fraction, mem_fraction)

        resource_cost = (
            0.75 * weighted_demand
            + 0.25 * dominant_demand
        ) ** 0.55

        # Aging prevents indefinitely postponing large or long jobs.
        waited = max(0, now - job.eligible)
        waited = min(waited, MAX_AGE)

        age_bonus = (1.0 + waited / AGE_SCALE) ** 0.85

        # Lower score means higher scheduling priority.
        score = duration_cost * resource_cost / age_bonus

        candidates.append(
            (score, job.eligible, job.job_id, cpus, mem)
        )

    if not candidates:
        return []

    # Short, resource-efficient jobs are considered first.
    # Arrival time and job ID provide deterministic tie-breaking.
    candidates.sort()

    selected = []
    remaining_cpus = free_cpus
    remaining_mem = free_mem

    for score, eligible, job_id, cpus, mem in candidates:
        if cpus <= remaining_cpus and mem <= remaining_mem:
            selected.append(job_id)

            remaining_cpus -= cpus
            remaining_mem -= mem

            if remaining_cpus == 0 or remaining_mem == 0:
                break

    return selected