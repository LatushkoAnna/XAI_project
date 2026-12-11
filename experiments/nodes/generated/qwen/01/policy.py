from scheduler_interface import Job, Node, SchedulerState

def schedule(state):
    current_time = state.current_time
    nodes = state.nodes
    waiting_jobs = state.waiting_jobs

    # Collect eligible jobs in the order of (eligible, job_id)
    eligible_jobs = [job for job in waiting_jobs if job.eligible <= current_time]

    assignments = []
    used_nodes = set()

    for job in eligible_jobs:
        for node in nodes:
            node_id = node.node_id
            if node_id in used_nodes:
                continue
            if node.free_cpus >= job.alloccpus and node.free_memory_mb >= job.allocmem:
                assignments.append((job.job_id, node_id))
                used_nodes.add(node_id)
                break

    return assignments