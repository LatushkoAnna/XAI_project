from bisect import bisect_left, insort
from heapq import heapify, heappop
from math import log


MAX_CPU = 112
SMALL_CPU = 64
SMALL_MEM = 192000

# Approximately the cluster-wide RAM capacity per CPU.
MEM_PER_CPU = 3200

# Priority parameters.
SIZE_EXPONENT = 0.85
TIME_EXPONENT = 0.65
AGE_SCALE = 10800
TIME_OFFSET = 120

# Selective reservation parameters.
PROTECTION_AGE = 21600
PROTECTION_TIME_CAP = 129600
PROTECTION_CPU = 24
PROTECTION_MEM = 72000
MAX_SMALL_RESERVATIONS = 6
MAX_LARGE_RESERVATIONS = 5
JOBS_PER_RESERVATION = 12


def priority(job, age):
    """
    Approximate shortest-resource-time-first scheduling with aging.

    Requested time limits are imperfect runtime predictors, so their
    influence is deliberately sublinear. Resource cost emphasizes the
    dominant resource while accounting for the secondary resource.

    Logarithms preserve the desired priority ordering without requiring
    potentially large intermediate powers.
    """
    cpu = job.alloccpus * MEM_PER_CPU
    mem = job.allocmem

    dominant = max(cpu, mem)
    secondary = min(cpu, mem)

    size = MEM_PER_CPU + dominant + secondary // 5
    duration = job.timelimit + TIME_OFFSET

    return (
        SIZE_EXPONENT * log(size)
        + TIME_EXPONENT * log(duration)
        - log(AGE_SCALE + age)
    )


def node_key(index, free_cpu, free_mem, large, premium):
    """
    Best-fit packing key.

    A premium on large nodes preserves their capacity for jobs that
    cannot run on small nodes.
    """
    return (
        4 * (
            free_cpu[index] * MEM_PER_CPU
            + free_mem[index]
        )
        + (premium if large[index] else 0),
        index,
    )


def build_frontier(active, free_cpu, free_mem):
    """
    frontier[c] is the greatest available RAM on any active node
    with at least c available CPUs.

    This provides an inexpensive exact feasibility test.
    """
    frontier = [0] * (MAX_CPU + 1)

    for _, index in active:
        cpu = free_cpu[index]
        mem = free_mem[index]

        if mem > frontier[cpu]:
            frontier[cpu] = mem

    for cpu in range(MAX_CPU - 1, 0, -1):
        if frontier[cpu + 1] > frontier[cpu]:
            frontier[cpu] = frontier[cpu + 1]

    return frontier


def choose_node(cpu, mem, active, free_cpu, free_mem, frontier):
    """
    Choose a feasible node using best-fit packing with a correction
    for CPU/RAM imbalance.

    The correction favors placements that consume resources already
    disproportionately available on a node, reducing fragmentation.
    """
    if frontier[cpu] < mem:
        return None

    job_imbalance = cpu * MEM_PER_CPU - mem
    adjustment_bound = abs(job_imbalance)

    best_index = None
    best_score = None

    for base, index in active:
        # The imbalance adjustment cannot improve the base score
        # by more than adjustment_bound.
        if (
            best_score is not None
            and base - adjustment_bound > best_score
        ):
            break

        fc = free_cpu[index]
        fm = free_mem[index]

        if fc < cpu or fm < mem:
            continue

        old_imbalance = fc * MEM_PER_CPU - fm
        new_imbalance = old_imbalance - job_imbalance

        score = (
            base
            + abs(new_imbalance)
            - abs(old_imbalance)
        )

        if best_score is None or score < best_score:
            best_score = score
            best_index = index

    return best_index


def allocate(
    index,
    cpu,
    mem,
    active,
    free_cpu,
    free_mem,
    large,
    premium,
    frontier,
):
    """
    Update local resource accounting after a successful allocation.

    Rebuild the feasibility frontier only when the changed node
    could have contributed to it.
    """
    old_cpu = free_cpu[index]
    old_mem = free_mem[index]

    refresh = frontier[old_cpu] == old_mem

    old_key = node_key(
        index, free_cpu, free_mem, large, premium
    )

    active.pop(bisect_left(active, old_key))

    free_cpu[index] -= cpu
    free_mem[index] -= mem

    if free_cpu[index] > 0 and free_mem[index] > 0:
        insort(
            active,
            node_key(
                index, free_cpu, free_mem, large, premium
            ),
        )

    if refresh:
        return build_frontier(active, free_cpu, free_mem)

    return frontier


def choose_reservation(
    cpu,
    mem,
    nodes,
    free_cpu,
    free_mem,
    large,
    premium,
    reserved,
):
    """
    Select a physical node to drain for a blocked, sufficiently old job.

    Since running-job completion times are unavailable, remaining
    resource deficits serve as a proxy for readiness.

    Favor nodes closest to satisfying both resource requirements.
    """
    small_compatible = cpu <= SMALL_CPU and mem <= SMALL_MEM

    best_index = None
    best_key = None

    for index, node in enumerate(nodes):
        if index in reserved:
            continue

        if node.cpus < cpu or node.memory_mb < mem:
            continue

        cpu_deficit = (
            max(0, cpu - free_cpu[index]) * MEM_PER_CPU
        )
        mem_deficit = max(0, mem - free_mem[index])

        readiness_cost = (
            4 * max(cpu_deficit, mem_deficit)
            + min(cpu_deficit, mem_deficit)
        )

        if small_compatible and large[index]:
            readiness_cost += premium // 2

        idle_cost = (
            max(0, free_cpu[index]) * MEM_PER_CPU
            + max(0, free_mem[index])
        )

        key = (readiness_cost, idle_cost, index)

        if best_key is None or key < best_key:
            best_key = key
            best_index = index

    return best_index


def reserve_node(
    index,
    active,
    free_cpu,
    free_mem,
    large,
    premium,
    frontier,
):
    """
    Exclude a reserved node from further allocations in this batch.

    Reservations are entirely local to the current decision.
    """
    fc = free_cpu[index]
    fm = free_mem[index]

    if fc <= 0 or fm <= 0:
        return frontier

    refresh = frontier[fc] == fm

    key = node_key(
        index, free_cpu, free_mem, large, premium
    )

    active.pop(bisect_left(active, key))

    if refresh:
        return build_frontier(active, free_cpu, free_mem)

    return frontier


def needs_protection(job, age, large_only):
    """
    Protect jobs susceptible to persistent resource fragmentation.

    Ordinary small jobs rely on priority aging rather than draining
    nodes. Longer requested runtimes require greater waiting ages
    before receiving protection.
    """
    if (
        not large_only
        and job.alloccpus < PROTECTION_CPU
        and job.allocmem < PROTECTION_MEM
    ):
        return False

    threshold = (
        PROTECTION_AGE
        + min(job.timelimit, PROTECTION_TIME_CAP) // 2
    )

    return age >= threshold


def protection_quota(count, limit):
    """
    Increase the number of protected jobs gradually with demand,
    while bounding the capacity potentially lost to reservations.
    """
    if count == 0:
        return 0

    return min(
        limit,
        1 + (count - 1) // JOBS_PER_RESERVATION,
    )


def schedule(state):
    """
    Deterministic, stateless scheduling policy.

    Primary objective:
        Minimize mean waiting time using aged shortest-resource-time
        priorities and fragmentation-aware node packing.

    Secondary considerations:
        Limit extreme waits through selective node draining and
        preserve large-node availability.

    Actual durations and future events are unknown. Consequently,
    the priority model is heuristic rather than an exact optimizer.
    Its parameters are not calibrated against replay measurements.
    """
    if not state.waiting_jobs:
        return []

    nodes = state.nodes
    now = state.current_time

    free_cpu = [node.free_cpus for node in nodes]
    free_mem = [node.free_memory_mb for node in nodes]

    large = [
        node.cpus > SMALL_CPU
        or node.memory_mb > SMALL_MEM
        for node in nodes
    ]

    # Nodes with nonpositive free CPU or RAM cannot accept any job.
    # This also excludes initial nodes with negative free RAM.
    active = [
        (0, index)
        for index in range(len(nodes))
        if free_cpu[index] > 0 and free_mem[index] > 0
    ]

    if not active:
        return []

    frontier = build_frontier(
        active, free_cpu, free_mem
    )

    candidates = []

    protected_small = []
    protected_large = []

    protected_small_count = 0
    protected_large_count = 0
    large_only_count = 0

    min_cpu = MAX_CPU + 1
    min_mem = None

    # The queue is already ordered by eligibility and job ID.
    # One pass identifies feasible jobs and the oldest jobs eligible
    # for fragmentation protection.
    for job in state.waiting_jobs:
        cpu = job.alloccpus
        mem = job.allocmem
        age = max(0, now - job.eligible)

        large_only = cpu > SMALL_CPU or mem > SMALL_MEM

        if large_only:
            large_only_count += 1

        if needs_protection(job, age, large_only):
            entry = (job.job_id, cpu, mem)

            if large_only:
                protected_large_count += 1

                if len(protected_large) < MAX_LARGE_RESERVATIONS:
                    protected_large.append(entry)
            else:
                protected_small_count += 1

                if len(protected_small) < MAX_SMALL_RESERVATIONS:
                    protected_small.append(entry)

        # Resources can only decrease during this decision, so jobs
        # that are initially infeasible need not enter the normal heap.
        if frontier[cpu] < mem:
            continue

        candidates.append(
            (
                priority(job, age),
                job.eligible,
                job.job_id,
                cpu,
                mem,
            )
        )

        if cpu < min_cpu:
            min_cpu = cpu

        if min_mem is None or mem < min_mem:
            min_mem = mem

    # Nothing can start at this timestamp.
    if not candidates:
        return []

    # Increase the large-node placement premium when there is demand
    # from jobs that cannot use small nodes.
    premium = (
        4
        * MEM_PER_CPU
        * (12 + min(24, large_only_count // 2))
    )

    active = sorted(
        node_key(
            index, free_cpu, free_mem, large, premium
        )
        for _, index in active
    )

    assignments = []
    started = set()
    reserved = set()

    small_quota = protection_quota(
        protected_small_count,
        MAX_SMALL_RESERVATIONS,
    )

    large_quota = protection_quota(
        protected_large_count,
        MAX_LARGE_RESERVATIONS,
    )

    # Process a bounded number of old, fragmentation-sensitive jobs.
    # Large-only jobs go first because their placement options are
    # more restricted.
    protected = (
        protected_large[:large_quota]
        + protected_small[:small_quota]
    )

    for job_id, cpu, mem in protected:
        index = choose_node(
            cpu,
            mem,
            active,
            free_cpu,
            free_mem,
            frontier,
        )

        if index is not None:
            frontier = allocate(
                index,
                cpu,
                mem,
                active,
                free_cpu,
                free_mem,
                large,
                premium,
                frontier,
            )

            assignments.append(
                (job_id, nodes[index].node_id)
            )
            started.add(job_id)

            continue

        # A protected job cannot currently fit. Exclude one suitable
        # node from further allocations so existing work can drain.
        index = choose_reservation(
            cpu,
            mem,
            nodes,
            free_cpu,
            free_mem,
            large,
            premium,
            reserved,
        )

        if index is not None:
            reserved.add(index)

            frontier = reserve_node(
                index,
                active,
                free_cpu,
                free_mem,
                large,
                premium,
                frontier,
            )

    # Normal scheduling: start the highest-priority feasible jobs.
    # Blocked jobs never prevent unrelated jobs from starting.
    heapify(candidates)

    while candidates and active:
        # Even the independent minimum resource requests cannot fit.
        # Since remaining resources only decrease, further work on
        # the candidate heap would be unnecessary.
        if frontier[min_cpu] < min_mem:
            break

        _, _, job_id, cpu, mem = heappop(candidates)

        if job_id in started:
            continue

        if frontier[cpu] < mem:
            continue

        index = choose_node(
            cpu,
            mem,
            active,
            free_cpu,
            free_mem,
            frontier,
        )

        if index is None:
            continue

        frontier = allocate(
            index,
            cpu,
            mem,
            active,
            free_cpu,
            free_mem,
            large,
            premium,
            frontier,
        )

        assignments.append(
            (job_id, nodes[index].node_id)
        )

    # Reservations must not prevent progress when the cluster is
    # entirely idle. Under normal simulator invariants this fallback
    # is redundant, but it explicitly guarantees a valid start when
    # waiting jobs exist and every node is unoccupied.
    if not assignments:
        idle = all(
            node.free_cpus == node.cpus
            and node.free_memory_mb == node.memory_mb
            for node in nodes
        )

        if idle:
            best_job = None
            best_priority = None

            for job in state.waiting_jobs:
                age = max(0, now - job.eligible)

                key = (
                    priority(job, age),
                    job.eligible,
                    job.job_id,
                )

                if best_priority is None or key < best_priority:
                    best_priority = key
                    best_job = job

            if best_job is not None:
                for node in nodes:
                    if (
                        node.free_cpus >= best_job.alloccpus
                        and node.free_memory_mb >= best_job.allocmem
                    ):
                        return [
                            (best_job.job_id, node.node_id)
                        ]

    return assignments