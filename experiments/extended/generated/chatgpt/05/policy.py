from heapq import heapify, heappop
from scheduler_interface import SchedulerState


# Requested time limits are imperfect runtime estimates. Sublinear
# exponents reduce sensitivity to inaccurate or inflated requests.
TIME_EXPONENT = 0.60
RESOURCE_EXPONENT = 0.85
AGING_EXPONENT = 0.35

TIME_FLOOR = 60
TIME_CAP = 1209600
AGING_SCALE = 86400.0

TOTAL_CPUS = 18368
TOTAL_MEMORY = 57904000
MEMORY_PER_CPU = 3200

SMALL_NODE_CPUS = 64
SMALL_NODE_MEMORY = 192000
MAX_NODE_CPUS = 112
MAX_NODE_MEMORY = 386000

# Limit the capacity sacrificed to draining nodes for old,
# difficult-to-place jobs.
SMALL_PROTECTION_LIMIT = 3
LARGE_PROTECTION_LIMIT = 3


def _capacity_envelope(free, active):
    """
    envelope[c] is the maximum free memory on any active node
    having at least c free CPU units.

    This permits constant-time feasibility checks for queued jobs.
    """
    envelope = [0] * (MAX_NODE_CPUS + 1)

    for i in active:
        c, m = free[i]

        if c > 0 and m > envelope[c]:
            envelope[c] = m

    for c in range(MAX_NODE_CPUS - 1, 0, -1):
        if envelope[c + 1] > envelope[c]:
            envelope[c] = envelope[c + 1]

    return envelope


def _best_node(nodes, free, active, cpu, mem):
    """
    Fragmentation-aware best-fit placement.

    Pack jobs into existing free space, prefer balanced residual
    resources, and preserve large-node capabilities when practical.
    """
    best_index = None
    best_score = None

    small_compatible = (
        cpu <= SMALL_NODE_CPUS
        and mem <= SMALL_NODE_MEMORY
    )

    for i in active:
        c, m = free[i]

        if c < cpu or m < mem:
            continue

        remaining_cpu = c - cpu
        remaining_mem = m - mem

        cpu_equivalent = remaining_cpu * MEMORY_PER_CPU

        # Tight packing with a secondary penalty for residual
        # CPU/RAM imbalance.
        score = (
            4 * (cpu_equivalent + remaining_mem)
            + abs(cpu_equivalent - remaining_mem)
        )

        # Preserve free capacity that permits jobs exceeding
        # the physical capacity of a small node.
        if small_compatible and nodes[i].cpus > SMALL_NODE_CPUS:
            lost_large_cpu = (
                max(0, c - SMALL_NODE_CPUS)
                - max(0, remaining_cpu - SMALL_NODE_CPUS)
            )

            lost_large_mem = (
                max(0, m - SMALL_NODE_MEMORY)
                - max(0, remaining_mem - SMALL_NODE_MEMORY)
            )

            score += 2 * (
                lost_large_cpu * MEMORY_PER_CPU
                + lost_large_mem
            )

        # Prefer exact exhaustion of both resources.
        if remaining_cpu == 0 and remaining_mem == 0:
            score -= MEMORY_PER_CPU

        # Fixed node iteration order resolves equal scores.
        if best_score is None or score < best_score:
            best_score = score
            best_index = i

    return best_index


def _drain_node(nodes, free, active, cpu, mem):
    """
    Select a physically compatible node to drain for a blocked job.

    Completion times are unavailable, so use current resource
    deficits as a proxy for how close a node is to becoming usable.
    """
    best_index = None
    best_key = None

    small_compatible = (
        cpu <= SMALL_NODE_CPUS
        and mem <= SMALL_NODE_MEMORY
    )

    for i in active:
        node = nodes[i]

        if node.cpus < cpu or node.memory_mb < mem:
            continue

        c, m = free[i]

        cpu_deficit = max(0, cpu - c) / cpu
        mem_deficit = max(0, mem - m) / mem

        deficit = (
            max(cpu_deficit, mem_deficit)
            + 0.35 * (cpu_deficit + mem_deficit)
        )

        # Avoid draining a large node for a small-compatible job
        # unless that node is appreciably closer to availability.
        if small_compatible and node.cpus > SMALL_NODE_CPUS:
            deficit += 0.20

        free_fraction = (
            c / node.cpus
            + m / node.memory_mb
        )

        key = (deficit, -free_fraction, i)

        if best_key is None or key < best_key:
            best_key = key
            best_index = i

    return best_index


def _protection_candidates(waiting_jobs, now):
    """
    Identify a bounded number of old, difficult-to-place jobs.

    Most jobs remain subject to shortest-estimated-work ordering.
    Protection is deliberately restricted because reservations can
    increase mean waiting time if used too aggressively.

    The input queue is already ordered by eligibility and job ID.
    """
    large_jobs = []
    small_jobs = []

    for job in waiting_jobs:
        age = now - job.eligible

        # No subsequent job can be older.
        if age < 43200:
            break

        cpu = job.alloccpus
        mem = job.allocmem

        large_only = (
            cpu > SMALL_NODE_CPUS
            or mem > SMALL_NODE_MEMORY
        )

        if large_only:
            if len(large_jobs) >= LARGE_PROTECTION_LIMIT:
                continue

            threshold = max(
                43200,
                min(2 * job.timelimit, 172800)
            )

            if age >= threshold:
                large_jobs.append(job)

        elif cpu >= 32 or mem >= 96000:
            if len(small_jobs) >= SMALL_PROTECTION_LIMIT:
                continue

            threshold = max(
                86400,
                min(2 * job.timelimit, 259200)
            )

            if age >= threshold:
                small_jobs.append(job)

        if (
            len(large_jobs) >= LARGE_PROTECTION_LIMIT
            and len(small_jobs) >= SMALL_PROTECTION_LIMIT
        ):
            break

    # Handle large-only jobs first because their placement
    # options are a strict subset of the cluster.
    return large_jobs + small_jobs


def _memory_weight(free, active):
    """
    Increase the relative price of whichever resource is scarce.

    Smoothing and clipping prevent extreme priority changes when
    the cluster is nearly full.
    """
    free_cpu = 0
    free_mem = 0

    for i in active:
        c, m = free[i]
        free_cpu += max(0, c)
        free_mem += max(0, m)

    cpu_fraction = free_cpu / TOTAL_CPUS
    mem_fraction = free_mem / TOTAL_MEMORY

    weight = (
        (0.15 + cpu_fraction)
        / (0.15 + mem_fraction)
    )

    return min(2.20, max(0.45, weight))


def _priority(job, now, memory_weight):
    """
    Lower values receive higher scheduling priority.

    Estimate resource-time consumption using requested time limits
    and dominant resource demand, with moderate waiting-time aging.

    These are heuristic estimates, not predictions based on actual
    runtimes. Optimal mean waiting time cannot be guaranteed from
    the information exposed by the simulator.
    """
    cpu = job.alloccpus
    mem = job.allocmem

    duration = min(
        TIME_CAP,
        max(TIME_FLOOR, job.timelimit)
    )

    memory_equivalent = (
        mem * memory_weight / MEMORY_PER_CPU
    )

    dominant = max(cpu, memory_equivalent)
    secondary = min(cpu, memory_equivalent)

    resource_size = dominant + 0.20 * secondary

    age = min(
        315360000,
        max(0, now - job.eligible)
    )

    estimated_work = (
        duration ** TIME_EXPONENT
        * resource_size ** RESOURCE_EXPONENT
    )

    aging_bonus = (
        1.0 + age / AGING_SCALE
    ) ** AGING_EXPONENT

    return estimated_work / aging_bonus


def _allocate(free, nodes, batch, job_id, index, cpu, mem):
    """
    Record an assignment and update only the local resource ledger.
    """
    c, m = free[index]

    free[index] = (
        c - cpu,
        m - mem
    )

    batch.append(
        (job_id, nodes[index].node_id)
    )


def _potential_fit(envelope, minimum_memory):
    """
    Cheap conservative test for whether any candidate size can fit.

    The minima may include previously dispatched jobs. Consequently
    this can produce false positives, but never false negatives.
    """
    for c in range(1, MAX_NODE_CPUS + 1):
        if minimum_memory[c] <= envelope[c]:
            return True

    return False


def schedule(state: SchedulerState) -> list[tuple[int, str]]:
    """
    Stateless, deterministic scheduling policy combining:

      1. Limited protection for old, difficult-to-place jobs.
      2. Shortest estimated resource-time priority.
      3. Adaptive CPU/RAM scarcity weighting.
      4. Fragmentation-aware best-fit placement.
      5. Greedy backfilling across all nonreserved nodes.

    No actual runtime, future arrival, scored-subset, or historical
    information is assumed available.
    """
    waiting = state.waiting_jobs

    if len(waiting) == 0:
        return []

    nodes = state.nodes
    now = state.current_time

    # All mutable bookkeeping is local to this invocation.
    # Preserve negative free memory exactly as supplied.
    free = [
        (node.free_cpus, node.free_memory_mb)
        for node in nodes
    ]

    if not any(c > 0 and m > 0 for c, m in free):
        return []

    active = list(range(len(nodes)))
    batch = []
    started = set()

    # ----------------------------------------------------------
    # Phase 1: bounded starvation protection.
    #
    # A protected job starts immediately if feasible. Otherwise,
    # temporarily exclude one compatible node from backfilling.
    #
    # Reservations are recomputed at every event rather than
    # retained between calls.
    # ----------------------------------------------------------
    protected_jobs = _protection_candidates(waiting, now)

    for job in protected_jobs:
        cpu = job.alloccpus
        mem = job.allocmem

        index = _best_node(
            nodes, free, active, cpu, mem
        )

        if index is not None:
            _allocate(
                free,
                nodes,
                batch,
                job.job_id,
                index,
                cpu,
                mem
            )

            started.add(job.job_id)

        else:
            index = _drain_node(
                nodes, free, active, cpu, mem
            )

            if index is not None:
                active.remove(index)

    # Nodes lacking either resource cannot accept a positive-sized
    # job during this call. Resources only decrease within a batch.
    active = [
        i for i in active
        if free[i][0] > 0 and free[i][1] > 0
    ]

    if not active:
        return batch

    envelope = _capacity_envelope(free, active)

    if envelope[1] <= 0:
        return batch

    # ----------------------------------------------------------
    # Phase 2: construct a heap containing only currently feasible
    # jobs.
    #
    # Heap construction is linear in the number of feasible jobs.
    # Lower-priority jobs need not be popped once capacity runs out.
    # ----------------------------------------------------------
    memory_weight = _memory_weight(free, active)

    candidates = []

    minimum_memory = [
        MAX_NODE_MEMORY + 1
    ] * (MAX_NODE_CPUS + 1)

    for job in waiting:
        if job.job_id in started:
            continue

        cpu = job.alloccpus
        mem = job.allocmem

        # A job infeasible now cannot become feasible later in
        # the same batch because allocations only consume resources.
        if mem > envelope[cpu]:
            continue

        priority = _priority(
            job, now, memory_weight
        )

        # Eligibility and job ID provide deterministic tie-breaking.
        candidates.append(
            (
                priority,
                job.eligible,
                job.job_id,
                cpu,
                mem
            )
        )

        if mem < minimum_memory[cpu]:
            minimum_memory[cpu] = mem

    if not candidates:
        return batch

    heapify(candidates)

    # ----------------------------------------------------------
    # Phase 3: greedy priority scheduling with best-fit placement.
    #
    # Continue past jobs that no longer fit, allowing smaller or
    # differently shaped jobs to backfill remaining capacity.
    # ----------------------------------------------------------
    while candidates:
        priority, eligible, job_id, cpu, mem = heappop(
            candidates
        )

        if mem > envelope[cpu]:
            continue

        index = _best_node(
            nodes,
            free,
            active,
            cpu,
            mem
        )

        if index is None:
            continue

        old_cpu, old_mem = free[index]

        # If this node does not attain the envelope at its own CPU
        # capacity, another node dominates its free-resource pair.
        # Consuming its resources therefore cannot change the
        # envelope. This avoids unnecessary full recomputations.
        affects_envelope = (
            old_mem == envelope[old_cpu]
        )

        _allocate(
            free,
            nodes,
            batch,
            job_id,
            index,
            cpu,
            mem
        )

        new_cpu, new_mem = free[index]

        if new_cpu == 0 or new_mem == 0:
            active.remove(index)

        if not active:
            break

        if affects_envelope:
            envelope = _capacity_envelope(
                free, active
            )

            if envelope[1] <= 0:
                break

            if not _potential_fit(
                envelope, minimum_memory
            ):
                break

    # Every assignment has been deducted from the same local
    # resource ledger, preventing aggregate batch overbooking.
    #
    # Reservations cannot produce terminal deadlock: when no jobs
    # are running, every node has its physical capacity available.
    # At least one waiting job must then fit, and protection either
    # starts a job directly or leaves the regular dispatch phase
    # able to do so.
    return batch