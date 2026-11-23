from math import sqrt
from scheduler_interface import SchedulerState

CPU_CAPACITY = 18368
MEMORY_CAPACITY_MB = 57904000
TIME_CAP = 604800
TIME_FLOOR = 180
AGE_SCALE = 10800


def schedule(state: SchedulerState) -> list[int]:
    jobs = state.waiting_jobs
    if not jobs:
        return []

    free_cpus = state.free_cpus
    free_mem = state.free_memory_mb

    if free_cpus <= 0 or free_mem <= 0:
        return []

    candidates = []
    total_cpus = 0
    total_mem = 0

    for job in jobs:
        total_cpus += job.alloccpus
        total_mem += job.allocmem

        if job.alloccpus <= free_cpus and job.allocmem <= free_mem:
            candidates.append(job)

    if total_cpus <= free_cpus and total_mem <= free_mem:
        return [job.job_id for job in jobs]

    if not candidates:
        return []

    now = state.current_time
    ranked = []

    for job in candidates:
        cpu_share = job.alloccpus / CPU_CAPACITY
        mem_share = job.allocmem / MEMORY_CAPACITY_MB

        if cpu_share >= mem_share:
            demand = cpu_share + 0.30 * mem_share
        else:
            demand = mem_share + 0.30 * cpu_share

        duration = min(job.timelimit, TIME_CAP) + TIME_FLOOR
        wait = max(0, now - job.eligible)

        duration_cost = duration ** 0.80
        resource_cost = demand ** 0.45

        age_factor = 1.0 + wait / AGE_SCALE
        aging_bonus = age_factor * sqrt(age_factor)

        priority = duration_cost * resource_cost / aging_bonus

        ranked.append(
            (
                priority,
                job.eligible,
                job.job_id,
                job.alloccpus,
                job.allocmem,
            )
        )

    ranked.sort()

    selected = []

    remaining_cpus = free_cpus
    remaining_mem = free_mem

    for priority, eligible, job_id, cpus, mem in ranked:
        if cpus <= remaining_cpus and mem <= remaining_mem:
            selected.append(job_id)
            remaining_cpus -= cpus
            remaining_mem -= mem

            if remaining_cpus == 0 or remaining_mem == 0:
                break

    return selected