"""Stateless, deterministic, two-resource scheduling policy.

Prioritizes short, resource-efficient jobs using requested time limits
as imperfect runtime estimates. Aging and bounded node draining reduce
persistent fragmentation and starvation. Best-fit placement preserves
larger nodes for jobs that require them.

This is an online heuristic, not a guaranteed optimal policy.
Its parameters have not been calibrated against replay measurements.
"""

from math import isqrt
from heapq import heapify, heappop, heappush, nsmallest


RAM_PER_CPU = 3150
SMALL_CPUS = 64
SMALL_MEMORY = 192000
MAX_CPUS = 112

TIME_OFFSET = 600
SIZE_OFFSET = 6300
AGE_SCALE = 21600
SCORE_SCALE = 4294967296

LARGE_JOB_CPUS = 32
LARGE_JOB_MEMORY = 96000

DRAIN_MIN_WAIT = 7200
DRAIN_EXTRA_WAIT = 14400
DRAIN_ANY_JOB_WAIT = 86400

MAX_SMALL_DRAINS = 6
MAX_BIG_DRAINS = 4


def _priority(job, now):
    """Lower scores indicate higher scheduling priority."""

    cpu_size = job.alloccpus * RAM_PER_CPU
    memory_size = job.allocmem

    dominant = max(cpu_size, memory_size)
    secondary = min(cpu_size, memory_size)

    size = dominant + secondary // 3 + SIZE_OFFSET
    duration = job.timelimit + TIME_OFFSET
    age = max(0, now - job.eligible)

    # Approximately size**0.75 and duration**0.75.
    # Sublinear scaling limits sensitivity to inaccurate time limits
    # and avoids excessive preference for extremely small jobs.
    size_root = isqrt(size)
    size_weight = size_root * isqrt(size_root)

    duration_root = isqrt(duration)
    duration_weight = duration_root * isqrt(duration_root)

    # Increasing priority with accumulated waiting time.
    age_base = AGE_SCALE + age
    age_weight = age_base * isqrt(age_base)

    return (
        size_weight * duration_weight * SCORE_SCALE
    ) // age_weight


def _requires_big_node(cpus, memory):
    return cpus > SMALL_CPUS or memory > SMALL_MEMORY


def _drain_eligible(job, age):
    if age >= DRAIN_ANY_JOB_WAIT:
        return True

    if (
        job.alloccpus < LARGE_JOB_CPUS
        and job.allocmem < LARGE_JOB_MEMORY
    ):
        return False

    threshold = DRAIN_MIN_WAIT + min(
        DRAIN_EXTRA_WAIT,
        job.timelimit // 4
    )

    return age >= threshold


def _initial_frontier(free_cpus, free_memory):
    """Maximum available RAM on a node with at least c free CPUs."""

    frontier = [0] * (MAX_CPUS + 1)

    for i in range(len(free_cpus)):
        c = free_cpus[i]
        m = free_memory[i]

        if c > 0 and m > frontier[c]:
            frontier[c] = m

    for c in range(MAX_CPUS - 1, 0, -1):
        if frontier[c + 1] > frontier[c]:
            frontier[c] = frontier[c + 1]

    return frontier


def _group_frontier(groups):
    frontier = [0] * (MAX_CPUS + 1)

    for c, m, big in groups:
        if m > frontier[c]:
            frontier[c] = m

    for c in range(MAX_CPUS - 1, 0, -1):
        if frontier[c + 1] > frontier[c]:
            frontier[c] = frontier[c + 1]

    return frontier


def _placement_cost(free_c, free_m, big, req_c, req_m):
    """Best fit with fragmentation and large-node preservation costs."""

    remaining_c = free_c - req_c
    remaining_m = free_m - req_m

    cpu_space = remaining_c * RAM_PER_CPU
    memory_space = remaining_m

    # Consolidate allocations instead of spreading them over nodes.
    # Mildly penalize residual resource imbalance.
    cost = (
        cpu_space
        + memory_space
        + abs(cpu_space - memory_space) // 3
    )

    if big and not _requires_big_node(req_c, req_m):
        # Prefer smaller nodes when their placement quality is similar.
        cost += 16 * RAM_PER_CPU

        # Preserve free capacity that only a larger node can provide.
        if free_c > SMALL_CPUS and remaining_c <= SMALL_CPUS:
            cost += 8 * RAM_PER_CPU

        if free_m > SMALL_MEMORY and remaining_m <= SMALL_MEMORY:
            cost += 8 * RAM_PER_CPU

    return cost


def _best_node(
    nodes,
    free_cpus,
    free_memory,
    reserved,
    req_c,
    req_m
):
    best_index = -1
    best_cost = None

    for i in range(len(nodes)):
        if reserved[i]:
            continue

        fc = free_cpus[i]
        fm = free_memory[i]

        if fc < req_c or fm < req_m:
            continue

        big = nodes[i].cpus > SMALL_CPUS

        cost = _placement_cost(
            fc, fm, big, req_c, req_m
        )

        if best_cost is None or cost < best_cost:
            best_index = i
            best_cost = cost

    return best_index


def _drain_target(
    nodes,
    free_cpus,
    free_memory,
    reserved,
    req_c,
    req_m
):
    """Choose a physically suitable node that is relatively near fit."""

    needs_big = _requires_big_node(req_c, req_m)

    best_index = -1
    best_key = None

    for i in range(len(nodes)):
        if reserved[i]:
            continue

        node = nodes[i]

        if node.cpus < req_c or node.memory_mb < req_m:
            continue

        big = node.cpus > SMALL_CPUS

        # Keep small-job draining from consuming the limited pool
        # of nodes needed by large-node-only jobs.
        if big and not needs_big:
            continue

        fc = free_cpus[i]
        fm = free_memory[i]

        cpu_deficit = max(0, req_c - fc) * RAM_PER_CPU
        memory_deficit = max(0, req_m - fm)

        total_deficit = cpu_deficit + memory_deficit
        dominant_deficit = max(cpu_deficit, memory_deficit)

        occupied = (
            max(0, node.cpus - fc) * RAM_PER_CPU
            + max(0, node.memory_mb - fm)
        )

        # Favor nodes needing relatively little additional release.
        # Occupancy breaks ties toward more nearly drained nodes.
        key = (
            4 * total_deficit + dominant_deficit + occupied // 4,
            total_deficit,
            occupied,
            i
        )

        if best_key is None or key < best_key:
            best_index = i
            best_key = key

    return best_index


def _handle_urgent(
    candidates,
    limit,
    nodes,
    free_cpus,
    free_memory,
    reserved,
    started,
    assignments
):
    """Start selected aged jobs, or temporarily drain suitable nodes."""

    if limit <= 0 or not candidates:
        return

    for score, eligible, job_id, req_c, req_m in nsmallest(
        limit, candidates
    ):
        if job_id in started:
            continue

        i = _best_node(
            nodes,
            free_cpus,
            free_memory,
            reserved,
            req_c,
            req_m
        )

        if i >= 0:
            free_cpus[i] -= req_c
            free_memory[i] -= req_m

            assignments.append((job_id, nodes[i].node_id))
            started.add(job_id)
            continue

        # Reservations are local to this call. The next event
        # independently reevaluates all waiting jobs and nodes.
        i = _drain_target(
            nodes,
            free_cpus,
            free_memory,
            reserved,
            req_c,
            req_m
        )

        if i >= 0:
            reserved[i] = True


def _make_groups(nodes, free_cpus, free_memory, reserved):
    """Group interchangeable nodes to accelerate placement searches."""

    groups = {}

    for i in range(len(nodes)):
        if reserved[i]:
            continue

        fc = free_cpus[i]
        fm = free_memory[i]

        # Every job requests positive CPU and RAM. Nodes with
        # exhausted or negative free resources cannot receive jobs.
        if fc <= 0 or fm <= 0:
            continue

        big = nodes[i].cpus > SMALL_CPUS
        key = (fc, fm, big)

        members = groups.get(key)

        if members is None:
            groups[key] = [i]
        else:
            members.append(i)

    return groups


def _best_group(groups, req_c, req_m):
    best_key = None
    best_cost = None

    for key in groups:
        fc, fm, big = key

        if fc < req_c or fm < req_m:
            continue

        cost = _placement_cost(
            fc, fm, big, req_c, req_m
        )

        if (
            best_cost is None
            or cost < best_cost
            or (cost == best_cost and key < best_key)
        ):
            best_key = key
            best_cost = cost

    return best_key


def _allocate_group(groups, key, req_c, req_m):
    """Consume resources on one node and update its resource group."""

    fc, fm, big = key
    members = groups[key]

    # Members originate from the fixed node order, so this choice
    # is deterministic even when several nodes are interchangeable.
    i = members.pop()

    if not members:
        del groups[key]

    remaining_c = fc - req_c
    remaining_m = fm - req_m

    if remaining_c > 0 and remaining_m > 0:
        new_key = (remaining_c, remaining_m, big)
        new_members = groups.get(new_key)

        if new_members is None:
            groups[new_key] = [i]
        else:
            new_members.append(i)

    return i


def _push_shape_head(heads, buckets, shape, started):
    """Expose the highest-priority unstarted job of a resource shape."""

    entries = buckets[shape]
    req_c, req_m = shape

    while entries:
        score, eligible, job_id = heappop(entries)

        if job_id in started:
            continue

        heappush(
            heads,
            (score, eligible, job_id, req_c, req_m)
        )
        return


def schedule(state):
    nodes = state.nodes
    waiting = state.waiting_jobs
    now = state.current_time

    if not waiting or not nodes:
        return []

    free_cpus = [node.free_cpus for node in nodes]
    free_memory = [node.free_memory_mb for node in nodes]

    initial_frontier = _initial_frontier(
        free_cpus, free_memory
    )

    # No positive-resource job can start at this event.
    if initial_frontier[1] <= 0:
        return []

    buckets = {}
    urgent_small = []
    urgent_big = []

    # One queue traversal. Jobs that cannot currently fit are
    # excluded from ordinary dispatch, since free resources can
    # only decrease within this scheduling call.
    for job in waiting:
        req_c = job.alloccpus
        req_m = job.allocmem
        age = max(0, now - job.eligible)

        feasible = initial_frontier[req_c] >= req_m
        urgent = _drain_eligible(job, age)

        if not feasible and not urgent:
            continue

        score = _priority(job, now)

        if urgent:
            entry = (
                score,
                job.eligible,
                job.job_id,
                req_c,
                req_m
            )

            if _requires_big_node(req_c, req_m):
                urgent_big.append(entry)
            else:
                urgent_small.append(entry)

        if feasible:
            shape = (req_c, req_m)
            entry = (score, job.eligible, job.job_id)

            entries = buckets.get(shape)

            if entries is None:
                buckets[shape] = [entry]
            else:
                entries.append(entry)

    if not buckets:
        return []

    assignments = []
    started = set()
    reserved = [False] * len(nodes)

    # Bounded draining prevents persistent fragmentation from
    # indefinitely delaying jobs requiring substantial resources.
    # The number of protected jobs grows slowly with aged demand,
    # keeping most cluster capacity available for ordinary dispatch.
    big_limit = 0
    small_limit = 0

    if urgent_big:
        big_limit = min(
            MAX_BIG_DRAINS,
            1 + (len(urgent_big) - 1) // 6
        )

    if urgent_small:
        small_limit = min(
            MAX_SMALL_DRAINS,
            1 + (len(urgent_small) - 1) // 12
        )

    # Handle jobs restricted to larger nodes first.
    _handle_urgent(
        urgent_big,
        big_limit,
        nodes,
        free_cpus,
        free_memory,
        reserved,
        started,
        assignments
    )

    _handle_urgent(
        urgent_small,
        small_limit,
        nodes,
        free_cpus,
        free_memory,
        reserved,
        started,
        assignments
    )

    groups = _make_groups(
        nodes,
        free_cpus,
        free_memory,
        reserved
    )

    if not groups:
        return assignments

    frontier = _group_frontier(groups)

    # Maintain one global heap entry per distinct CPU/RAM request
    # shape. Each shape has its own priority heap.
    #
    # If a shape stops fitting, every remaining job of that shape
    # can be discarded from this call without individual inspection.
    heads = []

    for shape, entries in buckets.items():
        req_c, req_m = shape

        if frontier[req_c] < req_m:
            continue

        heapify(entries)

        while entries:
            score, eligible, job_id = heappop(entries)

            if job_id in started:
                continue

            heads.append(
                (score, eligible, job_id, req_c, req_m)
            )
            break

    heapify(heads)

    # Dispatch in priority order, backfilling around jobs whose
    # resource shapes no longer fit. All assignments form one batch.
    while heads and groups:
        score, eligible, job_id, req_c, req_m = heappop(heads)

        shape = (req_c, req_m)

        if frontier[req_c] < req_m:
            continue

        key = _best_group(groups, req_c, req_m)

        if key is None:
            # The frontier may be stale after successful allocations.
            # Refresh only on a failed placement, avoiding repeated
            # reconstruction after every individual allocation.
            frontier = _group_frontier(groups)

            if frontier[1] <= 0:
                break

            # No later job with this shape can fit during this call.
            continue

        i = _allocate_group(
            groups, key, req_c, req_m
        )

        assignments.append(
            (job_id, nodes[i].node_id)
        )

        started.add(job_id)

        _push_shape_head(
            heads, buckets, shape, started
        )

    if assignments:
        return assignments

    # Defensive progress safeguard: if temporary draining prevented
    # every otherwise feasible start, release those reservations and
    # start at least one feasible job.
    #
    # This also guarantees progress whenever waiting jobs fit the
    # currently available resources.
    fallback = None

    for job in waiting:
        if initial_frontier[job.alloccpus] < job.allocmem:
            continue

        key = (
            _priority(job, now),
            job.eligible,
            job.job_id,
            job.alloccpus,
            job.allocmem
        )

        if fallback is None or key < fallback:
            fallback = key

    if fallback is not None:
        score, eligible, job_id, req_c, req_m = fallback

        unrestricted = [False] * len(nodes)

        i = _best_node(
            nodes,
            free_cpus,
            free_memory,
            unrestricted,
            req_c,
            req_m
        )

        if i >= 0:
            return [(job_id, nodes[i].node_id)]

    return []