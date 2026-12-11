def schedule(state):
    # Create a temporary structure to track node resources during this schedule call
    temp_nodes = {}
    for node in state.nodes:
        temp_nodes[node.node_id] = (node.free_cpus, node.free_memory_mb)
    
    result = []
    # Iterate through each job in the waiting_jobs in order
    for job in state.waiting_jobs:
        best_node_id = None
        max_available = -1
        # Iterate through all nodes to find the best fit
        for node in state.nodes:
            node_id = node.node_id
            current_cpus, current_mem = temp_nodes[node_id]
            # Check if the node can accommodate the job
            if current_cpus >= job.alloccpus and current_mem >= job.allocmem:
                available = current_cpus + current_mem
                if available > max_available:
                    max_available = available
                    best_node_id = node_id
        # If a suitable node is found
        if best_node_id is not None:
            # Update the temp_nodes for that node
            current_cpus, current_mem = temp_nodes[best_node_id]
            new_cpus = current_cpus - job.alloccpus
            new_mem = current_mem - job.allocmem
            temp_nodes[best_node_id] = (new_cpus, new_mem)
            # Add the assignment to the result
            result.append( (job.job_id, best_node_id) )
    return result