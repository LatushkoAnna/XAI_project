from scheduler_interface import Job, SchedulerState

def schedule(state: SchedulerState) -> list[int]:
    # Sort jobs by waiting time descending, then by total resource usage ascending
    sorted_jobs = sorted(state.waiting_jobs, key=lambda job: (-(state.current_time - job.eligible), job.alloccpus + job.allocmem))
    
    selected = []
    remaining_cpus = state.free_cpus
    remaining_memory = state.free_memory_mb
    
    for job in sorted_jobs:
        if job.alloccpus <= remaining_cpus and job.allocmem <= remaining_memory:
            selected.append(job.job_id)
            remaining_cpus -= job.alloccpus
            remaining_memory -= job.allocmem
    
    return selected
