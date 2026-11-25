from scheduler_interface import SchedulerState


def first_fit(state, skip_blocked):
    selected = []
    free = [[node.free_cpus, node.free_memory_mb] for node in state.nodes]
    first_node = {}
    for job in state.waiting_jobs:
        request = (job.alloccpus, job.allocmem)
        index = first_node.get(request, 0)
        while index < len(free):
            if job.alloccpus <= free[index][0] and job.allocmem <= free[index][1]:
                break
            index += 1
        # Earlier nodes stay unsuitable as resources decrease within this batch.
        first_node[request] = index
        if index == len(free):
            if not skip_blocked:
                break
            continue
        selected.append((job.job_id, state.nodes[index].node_id))
        free[index][0] -= job.alloccpus
        free[index][1] -= job.allocmem
    return selected


def fcfs(state: SchedulerState) -> list[tuple[int, str]]:
    return first_fit(state, False)


def backfill(state: SchedulerState) -> list[tuple[int, str]]:
    return first_fit(state, True)
