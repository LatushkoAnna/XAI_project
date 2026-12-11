from scheduler_interface import Job, SchedulerState

def schedule(state: SchedulerState) -> list[int]:
    # Sort waiting jobs by waiting time descending, then by resource usage ascending, then job_id
    sorted_jobs = sorted(state.waiting_jobs, key=lambda job: (-(state.current_time - job.eligible), job.alloccpus + job.allocmem, job.job_id))
    
    selected = []
    current_cpu = 0
    current_mem = 0
    
    for job in sorted_jobs:
        if current_cpu + job.alloccpus <= state.free_cpus and current_mem + job.allocmem <= state.free_memory_mb:
            selected.append(job.job_id)
            current_cpu += job.alloccpus
            current_mem += job.allocmem
    
    return selected
