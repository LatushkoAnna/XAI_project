from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    job_id: int
    eligible: int
    alloccpus: int
    allocmem: int
    timelimit: int


@dataclass(frozen=True)
class SchedulerState:
    current_time: int
    free_cpus: int
    free_memory_mb: int
    waiting_jobs: tuple[Job, ...]
