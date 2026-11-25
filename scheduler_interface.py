from dataclasses import dataclass
from typing import Collection


@dataclass(frozen=True)
class Job:
    job_id: int
    eligible: int
    alloccpus: int
    allocmem: int
    timelimit: int


@dataclass(frozen=True)
class Node:
    node_id: str
    cpus: int
    memory_mb: int
    free_cpus: int
    free_memory_mb: int


@dataclass(frozen=True)
class SchedulerState:
    current_time: int
    nodes: tuple[Node, ...]
    waiting_jobs: Collection[Job]
