from scheduler_interface import Job, SchedulerState

def schedule(state: SchedulerState) -> list[int]:
    current_time = state.current_time
    free_cpus = state.free_cpus
    free_memory_mb = state.free_memory_mb
    waiting_jobs = state.waiting_jobs

    # Sort jobs by waiting time descending, then by resource usage ascending
    sorted_jobs = sorted(waiting_jobs, key=lambda job: (-(current_time - job.eligible), job.alloccpus + job.allocmem))

    selected = []
    remaining_cpus = free_cpus
    remaining_mem = free_memory_mb

    for job in sorted_jobs:
        if job.alloccpus <= remaining_cpus and job.allocmem <= remaining_mem:
            selected.append(job.job_id)
            remaining_cpus -= job.alloccpus
            remaining_mem -= job.allocmem

    return selected
