from scheduler_interface import Job, SchedulerState

def schedule(state: SchedulerState) -> list[int]:
    # Sort waiting jobs by descending waiting time, then ascending job_id for determinism
    sorted_jobs = sorted(
        state.waiting_jobs,
        key=lambda job: (-(state.current_time - job.eligible), job.job_id)
    )
    
    current_free_cpus = state.free_cpus
    current_free_mem = state.free_memory_mb
    selected = []
    
    for job in sorted_jobs:
        if job.alloccpus <= current_free_cpus and job.allocmem <= current_free_mem:
            selected.append(job.job_id)
            current_free_cpus -= job.alloccpus
            current_free_mem -= job.allocmem
    
    return selected
