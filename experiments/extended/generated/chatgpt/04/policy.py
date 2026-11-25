from bisect import bisect_left, bisect_right, insort
from heapq import heapify, heappop
from math import log
from scheduler_interface import SchedulerState


CPU_MB = 3150
MAX_CPU = 112
NODE_COUNT = 245

SMALL_CPU = 64
SMALL_MEM = 192000

# Priority parameters.
SIZE_WEIGHT = 0.85
TIME_WEIGHT = 0.70
AGE_WEIGHT = 0.55
AGE_SCALE = 43200
TIME_OFFSET = 30

# Conservative protection against starvation caused by fragmentation.
DRAIN_AGE = 86400
DRAIN_LIMIT = 2
DRAIN_RANK = 6


def _priority(job, now):
    """
    Approximate shortest resource-weighted processing time, with aging.

    Requested time is a noisy runtime proxy, not a runtime guarantee.
    Sublinear exponents reduce sensitivity to inaccurate time requests.

    This is an online heuristic rather than a provably optimal policy.
    """
    cpu = job.alloccpus * CPU_MB
    mem = job.allocmem

    # Dominant resource demand, plus a contribution from the other resource.
    size = 4 * max(cpu, mem) + min(cpu, mem)
    age = max(0, now - job.eligible)

    # Logarithms preserve the ordering of the corresponding multiplicative
    # priority function while avoiding large intermediate values.
    return (
        SIZE_WEIGHT * log(size)
        + TIME_WEIGHT * log(job.timelimit + TIME_OFFSET)
        - AGE_WEIGHT * log(age + AGE_SCALE)
    )


def _entry(cpu, mem, large, index):
    """
    Sort nodes by their combined absolute free resources.

    Packing by absolute resources rather than free-resource percentages
    discourages spreading jobs across otherwise empty nodes.
    """
    return (
        cpu * CPU_MB + mem,
        cpu,
        mem,
        large,
        index,
    )


def _frontier(active):
    """
    frontier[c] is the greatest free memory on any active node
    with at least c free CPU units.
    """
    frontier = [0] * (MAX_CPU + 1)

    for entry in active:
        cpu = entry[1]
        mem = entry[2]

        if mem > frontier[cpu]:
            frontier[cpu] = mem

    maximum = 0

    for cpu in range(MAX_CPU, -1, -1):
        if frontier[cpu] > maximum:
            maximum = frontier[cpu]
        else:
            frontier[cpu] = maximum

    return frontier


def _drain_candidate(cpu, mem, age):
    """
    Only sufficiently old, substantial jobs qualify for node draining.
    Small jobs ordinarily benefit more from immediate backfilling.
    """
    return (
        age >= DRAIN_AGE
        and (cpu >= SMALL_CPU // 2 or mem >= SMALL_MEM // 2)
    )


def _placement(active, cpu, mem):
    """
    Find a feasible node using fragmentation-aware best-fit placement.

    Objectives:
      1. Concentrate allocations on already occupied nodes.
      2. Avoid leaving highly imbalanced CPU/RAM fragments.
      3. Preserve large-node capabilities when practical.
    """
    best_position = -1
    best_score = None

    small_fit = cpu <= SMALL_CPU and mem <= SMALL_MEM
    requested_cpu_mb = cpu * CPU_MB

    count = len(active)
    position = 0

    while position < count:
        entry = active[position]
        base, free_cpu, free_mem, large, index = entry

        # Every additional scoring term is nonnegative. Because active
        # is sorted by base, no later entry can improve this result.
        if best_score is not None and base >= best_score:
            break

        if free_cpu >= cpu and free_mem >= mem:
            remaining_cpu = free_cpu - cpu
            remaining_mem = free_mem - mem

            # Penalize residual resource imbalance.
            residual_imbalance = abs(
                free_cpu * CPU_MB
                - requested_cpu_mb
                - remaining_mem
            )

            score = base + residual_imbalance // 4

            if small_fit and large:
                # Preserve resources that permit jobs exceeding the
                # capacities of the smaller physical nodes.
                extra_cpu = max(0, free_cpu - SMALL_CPU)
                extra_mem = max(0, free_mem - SMALL_MEM)

                lost_extra_cpu = min(cpu, extra_cpu)
                lost_extra_mem = min(mem, extra_mem)

                score += (
                    lost_extra_cpu * CPU_MB + lost_extra_mem
                ) // 3

                # Small additional penalty for destroying a large-node
                # placement opportunity along either dimension.
                if free_cpu > SMALL_CPU and remaining_cpu <= SMALL_CPU:
                    score += 2 * CPU_MB

                if free_mem > SMALL_MEM and remaining_mem <= SMALL_MEM:
                    score += 2 * CPU_MB

            if best_score is None or score < best_score:
                best_score = score
                best_position = position

        # Nodes with identical free resources and physical type receive
        # identical scores. Skip equivalent nodes, retaining the first
        # one in deterministic node-index order.
        next_position = position + 1

        if (
            next_position < count
            and active[next_position][:4] == entry[:4]
        ):
            position = bisect_right(
                active,
                (base, free_cpu, free_mem, large, NODE_COUNT),
                next_position,
            )
        else:
            position = next_position

    return best_position


def _choose_drain_node(nodes, free, reserved, cpu, mem):
    """
    Choose a physically compatible node for temporary protection.

    Running-job completion times are unavailable, so use resource
    deficits and current occupancy as approximate readiness measures.
    No reservation information is retained between scheduling calls.
    """
    best_index = -1
    best_score = None

    small_fit = cpu <= SMALL_CPU and mem <= SMALL_MEM

    for index, node in enumerate(nodes):
        if index in reserved:
            continue

        if node.cpus < cpu or node.memory_mb < mem:
            continue

        free_cpu, free_mem = free[index]

        deficit_cpu = max(0, cpu - free_cpu) * CPU_MB
        deficit_mem = max(0, mem - free_mem)

        if deficit_cpu == 0 and deficit_mem == 0:
            continue

        # Favor nodes requiring relatively little additional release.
        score = (
            2 * max(deficit_cpu, deficit_mem)
            + min(deficit_cpu, deficit_mem)
        )

        occupied = (
            (node.cpus - free_cpu) * CPU_MB
            + node.memory_mb
            - free_mem
        )

        score += occupied // 8

        # Prefer draining smaller nodes when the job fits on them.
        if small_fit and node.cpus > SMALL_CPU:
            score += 8 * CPU_MB

        if best_score is None or score < best_score:
            best_score = score
            best_index = index

    return best_index


def schedule(state: SchedulerState) -> list[tuple[int, str]]:
    """
    Deterministic, stateless, resource-aware shortest-job-first policy.

    Main objective:
        Reduce mean waiting time by preferentially starting jobs with
        small predicted resource-time costs.

    Secondary objectives:
        Reduce fragmentation and excessive waiting through aging and
        narrowly limited node draining.

    All allocations are validated against local remaining resources.
    The supplied state is never modified.

    Parameter values are heuristic and have not been replay-tested.
    """
    if not state.waiting_jobs:
        return []

    nodes = state.nodes
    now = state.current_time

    # Local resource accounting only.
    free = []
    active = []

    for index, node in enumerate(nodes):
        cpu = node.free_cpus
        mem = node.free_memory_mb

        free.append((cpu, mem))

        # Positive requests cannot fit nodes lacking either resource.
        # This also excludes initially over-reserved RAM configurations.
        if cpu > 0 and mem > 0:
            active.append(
                _entry(
                    cpu,
                    mem,
                    node.cpus > SMALL_CPU,
                    index,
                )
            )

    if not active:
        return []

    frontier = _frontier(active)

    candidates = []
    blocked = []

    # Scan the read-only queue once. Jobs that cannot fit anywhere
    # initially cannot become feasible during this scheduling batch.
    for job in state.waiting_jobs:
        cpu = job.alloccpus
        mem = job.allocmem

        feasible = frontier[cpu] >= mem

        if not feasible:
            age = now - job.eligible

            if not _drain_candidate(cpu, mem, age):
                continue

        candidate = (
            _priority(job, now),
            job.eligible,
            job.job_id,
            cpu,
            mem,
        )

        if feasible:
            candidates.append(candidate)
        else:
            # Retain only the strongest blocked candidates. A blocked
            # job can influence draining only near the priority head.
            if len(blocked) < DRAIN_RANK:
                insort(blocked, candidate)
            elif candidate < blocked[-1]:
                insort(blocked, candidate)
                blocked.pop()

    if not candidates:
        # No job fits the current free resources. Because every job
        # fits a physical node, outstanding allocations must release
        # resources before any waiting job can start.
        return []

    candidates.extend(blocked)
    heapify(candidates)
    active.sort()

    assignments = []
    reserved = set()
    rank = 0

    while candidates and active:
        _, eligible, job_id, cpu, mem = heappop(candidates)
        rank += 1

        position = -1

        # The frontier can become stale after allocations, but only
        # by overestimating available resources. Rebuild it lazily
        # whenever an attempted placement disproves feasibility.
        if frontier[cpu] >= mem:
            position = _placement(active, cpu, mem)

            if position < 0:
                frontier = _frontier(active)

        if position >= 0:
            entry = active.pop(position)
            _, free_cpu, free_mem, large, index = entry

            remaining_cpu = free_cpu - cpu
            remaining_mem = free_mem - mem

            free[index] = (remaining_cpu, remaining_mem)

            assignments.append(
                (job_id, nodes[index].node_id)
            )

            # Reinsert the node only when another positive-resource
            # job could potentially fit.
            if remaining_cpu > 0 and remaining_mem > 0:
                insort(
                    active,
                    _entry(
                        remaining_cpu,
                        remaining_mem,
                        large,
                        index,
                    ),
                )

            continue

        # Usually backfill without reservation. Protect at most two
        # nodes when a high-priority, sufficiently old, substantial
        # job cannot currently start.
        #
        # This limits starvation from repeatedly filling fragmented
        # nodes while keeping most of the cluster work-conserving.
        if rank > DRAIN_RANK:
            continue

        if len(reserved) >= DRAIN_LIMIT:
            continue

        if not _drain_candidate(cpu, mem, now - eligible):
            continue

        index = _choose_drain_node(
            nodes,
            free,
            reserved,
            cpu,
            mem,
        )

        if index < 0:
            continue

        reserved.add(index)

        free_cpu, free_mem = free[index]

        if free_cpu > 0 and free_mem > 0:
            entry = _entry(
                free_cpu,
                free_mem,
                nodes[index].cpus > SMALL_CPU,
                index,
            )

            position = bisect_left(active, entry)

            if position < len(active) and active[position] == entry:
                active.pop(position)

                # Reserved capacity is unavailable to subsequent jobs
                # in this batch, even though no allocation was made.
                frontier = _frontier(active)

    # A completely idle cluster cannot enter the draining path before
    # starting a job: every waiting job fits at least one physical node.
    # Consequently, waiting jobs cannot cause a terminal deadlock once
    # the existing running jobs have finished.
    return assignments