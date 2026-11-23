import math

from scheduler_interface import SchedulerState


CPU_CAPACITY = 18368
MEMORY_CAPACITY = 57904000
MIN_DURATION = 60
MAX_DURATION = 172800
DURATION_EXPONENT = 0.75
AGING_SECONDS = 28800


def schedule(state: SchedulerState) -> list[int]:
    free_cpu = state.free_cpus
    free_mem = state.free_memory_mb

    if free_cpu <= 0 or free_mem <= 0:
        return []

    jobs = state.waiting_jobs

    if not jobs:
        return []

    feasible = []
    total_cpu = 0
    total_mem = 0

    bands = [0] * 16

    cpu_scale = 1.0 / free_cpu
    mem_scale = 1.0 / free_mem

    for job in jobs:
        cpu = job.alloccpus
        mem = job.allocmem

        if cpu > free_cpu or mem > free_mem:
            continue

        total_cpu += cpu
        total_mem += mem

        cpu_share = cpu * cpu_scale
        mem_share = mem * mem_scale
        share = max(cpu_share, mem_share)

        feasible.append((job, share))

        band = int(-math.log2(share))
        if band > 15:
            band = 15
        elif band < 0:
            band = 0

        bands[band] += 1

    if not feasible:
        return []

    if total_cpu <= free_cpu and total_mem <= free_mem:
        return [job.job_id for job, share in feasible]

    # Estimate how many queued jobs could execute concurrently.
    # This adjusts the tradeoff between shortest-job-first and
    # resource-efficient scheduling.
    concurrency = 1
    accumulated = 0

    for band in range(15, -1, -1):
        accumulated += bands[band]

        capacity = 1 << band
        possible = min(accumulated, capacity)

        if possible > concurrency:
            concurrency = possible

    # With little potential concurrency, favor short jobs.
    # With high concurrency, favor short, resource-light jobs.
    size_exponent = (
        DURATION_EXPONENT
        * math.log2(concurrency)
        / math.log2(CPU_CAPACITY)
    )

    if size_exponent > DURATION_EXPONENT:
        size_exponent = DURATION_EXPONENT

    now = state.current_time
    ranked = []

    for job, share in feasible:
        duration = job.timelimit

        if duration < MIN_DURATION:
            duration = MIN_DURATION
        elif duration > MAX_DURATION:
            duration = MAX_DURATION

        estimated_cost = duration ** DURATION_EXPONENT

        # Jobs consuming less of the currently available pool
        # are preferred when substantial parallelism is possible.
        resource_cost = share ** size_exponent

        # Aging gradually improves the priority of delayed jobs,
        # preventing permanent preference for newly arriving jobs.
        waiting_time = max(0, now - job.eligible)
        aging_factor = 1.0 + waiting_time / AGING_SECONDS

        priority = (
            estimated_cost
            * resource_cost
            / aging_factor
        )

        ranked.append((
            priority,
            job.eligible,
            job.job_id,
            job.alloccpus,
            job.allocmem,
        ))

    ranked.sort()

    selected = []
    remaining_cpu = free_cpu
    remaining_mem = free_mem

    # Greedily construct one valid batch, backfilling with jobs
    # that fit the resources left by higher-ranked selections.
    for priority, eligible, job_id, cpu, mem in ranked:
        if cpu <= remaining_cpu and mem <= remaining_mem:
            selected.append(job_id)

            remaining_cpu -= cpu
            remaining_mem -= mem

            if remaining_cpu == 0 or remaining_mem == 0:
                break

    return selected