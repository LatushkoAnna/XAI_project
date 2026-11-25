"""Size-aware shortest-work scheduling with aging and limited draining.

The policy estimates execution cost from requested resources and time
limits, favors compact placements, and protects a small number of nodes
for older jobs that would otherwise suffer from resource fragmentation.

Actual durations and future arrivals are unknown, so this is an online
heuristic rather than a guaranteed optimal scheduling policy.
"""

from heapq import heapify, heappop, heappush, heapreplace


# RAM normalization: approximately one CPU unit per 3,200 MB.
MEM_PER_CPU = 3200

SMALL_CPUS = 64
SMALL_MEMORY = 192000

# Priority parameters.
TIME_EXPONENT = 0.70
SIZE_EXPONENT = 0.80
TIME_FLOOR = 60
TIME_CAP = 1209600
AGING_SCALE = 43200
PRIORITY_SCALE = 1024

# Limited draining prevents persistent fragmentation starvation.
DRAIN_LIMIT = 4
DRAIN_MIN_CPUS = 16
DRAIN_MIN_MEMORY = 48000
DRAIN_BASE_WAIT = 21600
DRAIN_EXTRA_WAIT_CAP = 64800

# Prefer small nodes for jobs that do not require large nodes.
LARGE_NODE_PENALTY = 64000


def _memory_envelope(indices, free_cpus, free_memory, max_cpus):
    """Maximum available RAM among nodes with at least c free CPUs."""
    envelope = [0] * (max_cpus + 2)

    for i in indices:
        c = free_cpus[i]
        m = free_memory[i]

        if c > 0 and m > envelope[c]:
            envelope[c] = m

    for c in range(max_cpus - 1, 0, -1):
        if envelope[c + 1] > envelope[c]:
            envelope[c] = envelope[c + 1]

    return envelope


def _size_weight(cpus, memory):
    """Estimate resource opportunity cost using both resource dimensions."""
    cpu_equivalent = cpus * MEM_PER_CPU

    dominant = max(cpu_equivalent, memory)
    secondary = min(cpu_equivalent, memory)

    # Emphasize the dominant resource while accounting for the other.
    width = dominant + secondary // 3

    return int(PRIORITY_SCALE * width ** SIZE_EXPONENT)


def _time_weight(timelimit):
    """Compress uncertain runtime estimates and extreme requested limits."""
    estimate = min(timelimit, TIME_CAP) + TIME_FLOOR
    return int(PRIORITY_SCALE * estimate ** TIME_EXPONENT)


def _priority(size_weight, time_weight, age):
    """Lower values receive higher scheduling priority."""
    return (
        size_weight * time_weight * AGING_SCALE
        // (AGING_SCALE + age)
    )


def _best_node(
    cpus,
    memory,
    indices,
    nodes,
    free_cpus,
    free_memory,
):
    """Find a feasible node using fragmentation-aware best-fit placement."""
    best_index = -1
    best_cost = None

    small_compatible = (
        cpus <= SMALL_CPUS
        and memory <= SMALL_MEMORY
    )

    requested_cpu_memory = cpus * MEM_PER_CPU

    for i in indices:
        fc = free_cpus[i]

        if fc < cpus:
            continue

        fm = free_memory[i]

        if fm < memory:
            continue

        cpu_memory = fc * MEM_PER_CPU

        before_imbalance = abs(cpu_memory - fm)
        after_imbalance = abs(
            (cpu_memory - requested_cpu_memory)
            - (fm - memory)
        )

        residual = (
            cpu_memory - requested_cpu_memory
            + fm - memory
        )

        # Pack jobs tightly while preferring placements that reduce
        # CPU/RAM imbalance instead of creating stranded resources.
        cost = (
            5 * residual
            + 3 * (after_imbalance - before_imbalance)
        )

        # Preserve large-node capacity for jobs requiring that type.
        # This is a soft preference, not a placement restriction.
        if small_compatible and nodes[i].cpus > SMALL_CPUS:
            cost += LARGE_NODE_PENALTY

        if (
            best_cost is None
            or cost < best_cost
            or (cost == best_cost and i < best_index)
        ):
            best_cost = cost
            best_index = i

    return best_index


def _drain_target(
    cpus,
    memory,
    indices,
    nodes,
    free_cpus,
    free_memory,
):
    """Choose a physically compatible node closest to fitting a job."""
    best_index = -1
    best_key = None

    small_compatible = (
        cpus <= SMALL_CPUS
        and memory <= SMALL_MEMORY
    )

    for i in indices:
        node = nodes[i]

        if node.cpus < cpus or node.memory_mb < memory:
            continue

        fc = free_cpus[i]
        fm = free_memory[i]

        missing_cpu = max(0, cpus - fc) * MEM_PER_CPU
        missing_memory = max(0, memory - fm)

        deficit = (
            2 * max(missing_cpu, missing_memory)
            + min(missing_cpu, missing_memory)
        )

        large_penalty = int(
            small_compatible and node.cpus > SMALL_CPUS
        )

        # Prefer the smallest resource deficit, then preserve large
        # nodes and favor nodes with more resources already released.
        key = (
            deficit,
            large_penalty,
            -(fc * MEM_PER_CPU + fm),
            i,
        )

        if best_key is None or key < best_key:
            best_key = key
            best_index = i

    return best_index


def _allocate(
    job_id,
    index,
    cpus,
    memory,
    nodes,
    free_cpus,
    free_memory,
    assignments,
):
    """Record an allocation and update only local resource accounting."""
    free_cpus[index] -= cpus
    free_memory[index] -= memory
    assignments.append((job_id, nodes[index].node_id))


def schedule(state):
    if not state.waiting_jobs or not state.nodes:
        return []

    nodes = state.nodes
    now = state.current_time

    free_cpus = [node.free_cpus for node in nodes]
    free_memory = [node.free_memory_mb for node in nodes]

    max_cpus = max(node.cpus for node in nodes)

    usable = list(range(len(nodes)))

    envelope = _memory_envelope(
        usable,
        free_cpus,
        free_memory,
        max_cpus,
    )

    # No positive-resource job can currently start.
    if envelope[1] <= 0:
        return []

    assignments = []
    drain_started = set()

    # Group feasible jobs by their resource requirements. Within each
    # group, placement feasibility is identical, so only the current
    # highest-priority member needs to enter the global scheduling heap.
    groups = {}

    # Cache time weights locally because requested limits commonly repeat.
    time_weights = {}

    # A bounded heap of older, fragmentation-sensitive jobs.
    drain_candidates = []

    for job in state.waiting_jobs:
        cpus = job.alloccpus
        memory = job.allocmem
        age = max(0, now - job.eligible)

        # Consider a small number of sufficiently old jobs for protected
        # placement. Their ordering uses a stable timestamp-based key,
        # helping the same drain targets persist across scheduler calls.
        if (
            cpus >= DRAIN_MIN_CPUS
            or memory >= DRAIN_MIN_MEMORY
        ):
            drain_after = (
                job.eligible
                + DRAIN_BASE_WAIT
                + min(job.timelimit, DRAIN_EXTRA_WAIT_CAP)
            )

            if now >= drain_after:
                entry = (
                    -drain_after,
                    -job.eligible,
                    -job.job_id,
                    cpus,
                    memory,
                )

                if len(drain_candidates) < DRAIN_LIMIT:
                    heappush(drain_candidates, entry)
                elif entry > drain_candidates[0]:
                    heapreplace(drain_candidates, entry)

        # Resources only decrease during this call. A job that cannot
        # fit now cannot become feasible later in this same batch.
        if cpus > max_cpus or memory > envelope[cpus]:
            continue

        shape = (cpus, memory)
        group = groups.get(shape)

        if group is None:
            group = (_size_weight(cpus, memory), [])
            groups[shape] = group

        size_weight, jobs = group

        limit = min(job.timelimit, TIME_CAP)
        time_weight = time_weights.get(limit)

        if time_weight is None:
            time_weight = _time_weight(limit)
            time_weights[limit] = time_weight

        priority = _priority(size_weight, time_weight, age)

        # Explicit tie-breaking makes the ordering deterministic.
        jobs.append((priority, job.eligible, job.job_id))

    # Nothing can start anywhere. Draining decisions have no effect
    # until a subsequent arrival or completion changes the state.
    if not groups:
        return []

    # ---------------------------------------------------------------
    # Phase 1: bounded anti-starvation and fragmentation protection.
    # ---------------------------------------------------------------

    drain_candidates.sort(reverse=True)

    for entry in drain_candidates:
        job_id = -entry[2]
        cpus = entry[3]
        memory = entry[4]

        index = _best_node(
            cpus,
            memory,
            usable,
            nodes,
            free_cpus,
            free_memory,
        )

        if index >= 0:
            _allocate(
                job_id,
                index,
                cpus,
                memory,
                nodes,
                free_cpus,
                free_memory,
                assignments,
            )

            drain_started.add(job_id)
            continue

        # No currently feasible placement. Temporarily withhold one
        # compatible node from normal scheduling so its running jobs
        # can release enough resources to accommodate this waiting job.
        #
        # No completion time is predicted, and no assumption is made
        # that actual runtime respects the requested time limit.
        index = _drain_target(
            cpus,
            memory,
            usable,
            nodes,
            free_cpus,
            free_memory,
        )

        if index >= 0:
            usable.remove(index)

    # Exclude protected nodes and nodes unable to receive any additional
    # positive-resource allocation, including negative-free-RAM nodes.
    usable = [
        i for i in usable
        if free_cpus[i] > 0 and free_memory[i] > 0
    ]

    if not usable:
        return assignments

    envelope = _memory_envelope(
        usable,
        free_cpus,
        free_memory,
        max_cpus,
    )

    # ---------------------------------------------------------------
    # Phase 2: shortest estimated resource-work first.
    # ---------------------------------------------------------------

    heads = []

    for shape, group in groups.items():
        cpus, memory = shape

        if memory > envelope[cpus]:
            continue

        jobs = group[1]
        heapify(jobs)

        # Jobs started during the draining phase must not be duplicated.
        while jobs and jobs[0][2] in drain_started:
            heappop(jobs)

        if jobs:
            priority, eligible, job_id = heappop(jobs)

            heads.append(
                (priority, eligible, job_id, cpus, memory)
            )

    heapify(heads)

    while heads and envelope[1] > 0:
        priority, eligible, job_id, cpus, memory = heappop(heads)

        # If this shape no longer fits, no remaining member of its
        # group can fit during this call either.
        if memory > envelope[cpus]:
            continue

        index = _best_node(
            cpus,
            memory,
            usable,
            nodes,
            free_cpus,
            free_memory,
        )

        if index < 0:
            continue

        old_cpus = free_cpus[index]
        old_memory = free_memory[index]

        _allocate(
            job_id,
            index,
            cpus,
            memory,
            nodes,
            free_cpus,
            free_memory,
            assignments,
        )

        if free_cpus[index] <= 0 or free_memory[index] <= 0:
            usable.remove(index)

        # Recompute the feasibility envelope only if the changed node
        # could have contributed to it. A strictly dominated node cannot
        # affect the envelope when its resources decrease.
        if old_memory >= envelope[old_cpus]:
            envelope = _memory_envelope(
                usable,
                free_cpus,
                free_memory,
                max_cpus,
            )

        # Expose the next job of this shape only if another placement
        # remains possible.
        if memory <= envelope[cpus]:
            jobs = groups[(cpus, memory)][1]

            while jobs and jobs[0][2] in drain_started:
                heappop(jobs)

            if jobs:
                next_priority, next_eligible, next_job_id = heappop(
                    jobs
                )

                heappush(
                    heads,
                    (
                        next_priority,
                        next_eligible,
                        next_job_id,
                        cpus,
                        memory,
                    ),
                )

    # All allocations were checked against progressively reduced local
    # resources. Protected nodes are only withheld for this call.
    #
    # If no jobs are running, physically compatible nodes have their
    # full resources, so at least one waiting job can start and the
    # draining mechanism cannot introduce deadlock.
    return assignments