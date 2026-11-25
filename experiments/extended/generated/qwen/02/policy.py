from dataclasses import dataclass
from typing import Collection

def schedule(state):
    current_time = state.current_time
    eligible_jobs = []
    for job in state.waiting_jobs:
        if job.eligible <= current_time:
            eligible_jobs.append(job)
    
    # Sort by waiting time (ascending), then timelimit (ascending), then job_id (ascending)
    sorted_jobs = sorted(eligible_jobs, key=lambda job: (current_time - job.eligible, job.timelimit, job.job_id))
    
    result = []
    used_nodes = set()  # Track node IDs used in this batch
    
    for job in sorted_jobs:
        best_node = None
        best_node_info = None  # (free_memory, free_cpus, node_id)
        
        for node in state.nodes:
            node_id = node.node_id
            if node_id in used_nodes:
                continue
            
            if node.free_cpus >= job.alloccpus and node.free_memory_mb >= job.allocmem:
                current_free_memory = node.free_memory_mb
                current_free_cpus = node.free_cpus
                
                # Determine if this node is better than the current best
                if best_node_info is None:
                    best_node_info = (current_free_memory, current_free_cpus, node_id)
                    best_node = node
                else:
                    # Compare by free_memory, then free_cpus, then node_id
                    if current_free_memory < best_node_info[0]:
                        best_node_info = (current_free_memory, current_free_cpus, node_id)
                        best_node = node
                    elif current_free_memory == best_node_info[0]:
                        if current_free_cpus < best_node_info[1]:
                            best_node_info = (current_free_memory, current_free_cpus, node_id)
                            best_node = node
                        elif current_free_cpus == best_node_info[1]:
                            if node_id < best_node_info[2]:
                                best_node_info = (current_free_memory, current_free_cpus, node_id)
                                best_node = node
        
        if best_node is not None:
            result.append((job.job_id, best_node.node_id))
            used_nodes.add(best_node.node_id)
    
    return result