from scheduler_interface import SchedulerState

TOTAL_CPUS = 18368
TOTAL_MEMORY_MB = 57904000


def schedule(state: SchedulerState) -> list[int]:
    free_cpus = state.free_cpus
    free_mem = state.free_memory_mb

    if free_cpus <= 0 or free_mem <= 0:
        return []

    feasible = []
    total_cpu_demand = 0
    total_mem_demand = 0

    for job in state.waiting_jobs:
        if job.alloccpus <= free_cpus and job.allocmem <= free_mem:
            feasible.append(job)
            total_cpu_demand += job.alloccpus
            total_mem_demand += job.allocmem

    if not feasible:
        return []

    if total_cpu_demand <= free_cpus and total_mem_demand <= free_mem:
        return [job.job_id for job in feasible]

    count = len(feasible)
    now = state.current_time

    cpu_pressure = total_cpu_demand / free_cpus
    mem_pressure = total_mem_demand / free_mem

    pressure_sum = cpu_pressure + mem_pressure

    cpu_weight = 0.25 + 0.5 * cpu_pressure / pressure_sum
    mem_weight = 1.0 - cpu_weight

    queue_overhead = 1.0 / count

    ranked = []

    for job in feasible:
        cpu_share = job.alloccpus / free_cpus
        mem_share = job.allocmem / free_mem

        resource_cost = (
            queue_overhead
            + cpu_weight * cpu_share
            + mem_weight * mem_share
        )

        estimated_duration = job.timelimit ** 0.8

        waiting_time = max(0, now - job.eligible)

        aging_scale = 4.0 * (job.timelimit + 3600)

        aging_bonus = 1.0 + min(
            8.0,
            waiting_time / aging_scale
        )

        priority = (
            estimated_duration * resource_cost / aging_bonus
        )

        ranked.append((
            priority,
            job.eligible,
            job.job_id,
            job.alloccpus,
            job.allocmem
        ))

    ranked.sort()

    selected = []

    for priority, eligible, job_id, cpus, memory in ranked:
        if cpus <= free_cpus and memory <= free_mem:
            selected.append(job_id)

            free_cpus -= cpus
            free_mem -= memory

            if free_cpus == 0 or free_mem == 0:
                break

    return selected