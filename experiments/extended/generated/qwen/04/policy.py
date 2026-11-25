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

def schedule(state):
    candidates = []
    for job in state.waiting_jobs:
        can_schedule = False
        for node in state.nodes:
            if node.free_cpus >= job.alloccpus and node.free_memory_mb >= job.allocmem:
                can_schedule = True
                break
        if can_schedule:
            candidates.append(job)
    
    candidates.sort(key=lambda job: (job.eligible, job.alloccpus, job.allocmem))
    
    assigned_jobs = []
    used_nodes = set()
    
    for job in candidates:
        for node in state.nodes:
            if node.node_id in used_nodes:
                continue
            if node.free_cpus >= job.alloccpus and node.free_memory_mb >= job.allocmem:
                assigned_jobs.append((job.job_id, node.node_id))
                used_nodes.add(node.node_id)
                break
    
    return assigned_jobs