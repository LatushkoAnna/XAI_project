from scheduler_interface import SchedulerState

TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000
MAX_ESTIMATED_TIME = 86400
TIME_OFFSET = 180
AGING_INTERVAL = 21600


def schedule(state: SchedulerState) -> list[int]:
    jobs = state.waiting_jobs

    if not jobs:
        return []

    free_cpu = state.free_cpus
    free_mem = state.free_memory_mb

    if free_cpu <= 0 or free_mem <= 0:
        return []

    total_cpu = 0
    total_mem = 0

    for job in jobs:
        total_cpu += job.alloccpus
        total_mem += job.allocmem

    if total_cpu <= free_cpu and total_mem <= free_mem:
        return [job.job_id for job in jobs]

    now = state.current_time

    cpu_price = (TOTAL_CPUS / free_cpu) ** 0.35
    mem_price = (TOTAL_MEMORY_MB / free_mem) ** 0.35

    cpu_weight = cpu_price / TOTAL_CPUS
    mem_weight = mem_price / TOTAL_MEMORY_MB

    ranked = []

    for job in jobs:
        cpus = job.alloccpus
        mem = job.allocmem

        if cpus > free_cpu or mem > free_mem:
            continue

        estimated_time = min(
            job.timelimit,
            MAX_ESTIMATED_TIME,
        ) + TIME_OFFSET

        resource_cost = (
            cpus * cpu_weight
            + mem * mem_weight
        )

        waiting_time = max(0, now - job.eligible)

        aging_factor = (
            1.0 + waiting_time / AGING_INTERVAL
        ) ** 0.9

        score = (
            resource_cost
            * estimated_time ** 0.75
            / aging_factor
        )

        ranked.append((
            score,
            job.eligible,
            job.job_id,
            cpus,
            mem,
        ))

    if not ranked:
        return []

    ranked.sort()

    selected = []
    remaining_cpu = free_cpu
    remaining_mem = free_mem

    for score, eligible, job_id, cpus, mem in ranked:
        if cpus <= remaining_cpu and mem <= remaining_mem:
            selected.append(job_id)
            remaining_cpu -= cpus
            remaining_mem -= mem

            if remaining_cpu == 0 or remaining_mem == 0:
                break

    return selected