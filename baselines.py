from scheduler_interface import SchedulerState


def fcfs(state: SchedulerState) -> list[int]:
    selected = []
    cpus = state.free_cpus
    memory = state.free_memory_mb
    for job in state.waiting_jobs:
        if job.alloccpus > cpus or job.allocmem > memory:
            break
        selected.append(job.job_id)
        cpus -= job.alloccpus
        memory -= job.allocmem
    return selected


def backfill(state: SchedulerState) -> list[int]:
    selected = []
    cpus = state.free_cpus
    memory = state.free_memory_mb
    for job in state.waiting_jobs:
        if job.alloccpus <= cpus and job.allocmem <= memory:
            selected.append(job.job_id)
            cpus -= job.alloccpus
            memory -= job.allocmem
    return selected
