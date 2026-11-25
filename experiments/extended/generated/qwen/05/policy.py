def schedule(state):
    result = []
    used_nodes = set()
    for job in state.waiting_jobs:
        for node in state.nodes:
            if node.node_id in used_nodes:
                continue
            if job.alloccpus <= node.free_cpus and job.allocmem <= node.free_memory_mb:
                result.append((job.job_id, node.node_id))
                used_nodes.add(node.node_id)
                break
    return result