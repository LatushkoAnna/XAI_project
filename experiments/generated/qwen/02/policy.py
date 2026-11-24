from scheduler_interface import Job, SchedulerState

def schedule(state: SchedulerState) -> list[int]:
    current_time = state.current_time
    free_cpus = state.free_cpus
    free_memory_mb = state.free_memory_mb
    waiting_jobs = state.waiting_jobs

    # Sort waiting jobs by descending waiting time, then ascending resource usage, then job_id
    sorted_jobs = sorted(waiting_jobs, key=lambda job: (-(current_time - job.eligible), job.alloccpus + job.allocmem, job.job_id))

    selected = []
    used_cpus = 0
    used_mem = 0

    for job in sorted_jobs:
        if used_cpus + job.alloccpus <= free_cpus and used_mem + job.allocmem <= free_memory_mb:
            selected.append(job.job_id)
            used_cpus += job.alloccpus
            used_mem += job.allocmem

    return selected
