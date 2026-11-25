import random
import unittest
from dataclasses import FrozenInstanceError

from baselines import backfill, fcfs
from scheduler_interface import Job, Node, SchedulerState
from simulator import simulate
from test_simulator import initial_state, record


def reservation(job_id=10, node_id="n0", cpu=1, memory=1, remaining=3):
    return {"job_id": job_id, "node_id": node_id, "alloccpus": cpu,
            "allocmem": memory, "remaining_seconds": remaining}


class NodeSchedulingTests(unittest.TestCase):
    def test_fragmentation_delays_a_job_that_fits_the_pooled_capacity(self):
        nodes = (("n0", 2, 2), ("n1", 2, 2))
        for jobs in (
            [record(1, elapsed=5), record(2, memory=2, elapsed=5), record(3, cpus=2)],
            [record(1, elapsed=5), record(2, cpus=2, elapsed=5), record(3, memory=2)],
        ):
            split = simulate(jobs, backfill, initial_state(nodes), window_end=10)
            pooled = simulate(jobs, backfill, initial_state((("pool", 4, 4),)), window_end=10)
            self.assertEqual(split["mean_wait_seconds"], 5 / 3)
            self.assertEqual(pooled["mean_wait_seconds"], 0)

    def test_policy_chooses_placement_and_completions_release_that_node(self):
        snapshots = []

        def policy(state):
            snapshots.append(state)
            if state.nodes[1].free_cpus == 0:
                return []
            return [(job.job_id, "n1") for job in state.waiting_jobs]

        initial = initial_state((("n0", 1, 1), ("n1", 1, 1)))
        jobs = [record(1, elapsed=3), record(2, eligible=1)]
        result = simulate(jobs, policy, initial, window_end=10)
        self.assertEqual(result["mean_wait_seconds"], 1)
        self.assertEqual([(s.current_time, tuple(n.free_cpus for n in s.nodes)) for s in snapshots],
                         [(0, (1, 1)), (1, (1, 0)), (3, (1, 1))])

    def test_background_is_merged_in_queue_order_and_not_scored(self):
        calls = []

        def policy(state):
            calls.append(tuple(job.job_id for job in state.waiting_jobs))
            return fcfs(state)

        result = simulate([record(2)], policy, initial_state((("n0", 1, 1),)),
                          background=[record(1, elapsed=5)], window_end=10)
        self.assertEqual(calls[0], (1, 2))
        self.assertEqual(result["jobs"], 1)
        self.assertEqual(result["mean_wait_seconds"], 5)
        self.assertEqual(result["p95_wait_seconds"], 5)
        self.assertEqual(result["cpu_utilization_pct"], 60)

    def test_initial_queue_is_available_at_boundary_and_not_scored(self):
        initial = initial_state((("n0", 1, 1),))
        result = simulate([record(1, eligible=5)], fcfs, initial,
                          initial_waiting=[record(10, eligible=-2, elapsed=10)], window_end=20)
        self.assertEqual(result["jobs"], 1)
        self.assertEqual(result["mean_wait_seconds"], 5)

    def test_initial_overbooking_drains_without_clipping_or_new_overbooking(self):
        states = []

        def policy(state):
            states.append((state.current_time, state.nodes[0].free_memory_mb))
            return backfill(state)

        initial = initial_state(running=[reservation(memory=2),
                                         reservation(11, memory=2, remaining=5)])
        result = simulate([record(1)], policy, initial, window_end=10)
        self.assertEqual(states, [(0, -2), (3, 0), (5, 2)])
        self.assertEqual(result["mean_wait_seconds"], 5)

    def test_initial_reservations_count_only_inside_scoring_window(self):
        initial = initial_state(running=[reservation(cpu=2, memory=2, remaining=20)])
        result = simulate([], fcfs, initial, window_end=10)
        self.assertEqual(result["jobs"], 0)
        self.assertEqual(result["cpu_utilization_pct"], 100)
        self.assertEqual(result["ram_utilization_pct"], 100)

    def test_cross_input_duplicates_are_configuration_errors(self):
        for inputs in ({"background": [record(1)]},
                       {"initial_waiting": [record(1, eligible=-1)]}):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                simulate([record(1)], fcfs, initial_state(), window_end=10, **inputs)
        initial = initial_state(running=[reservation(job_id=1)])
        for scored, pending, background in (
            ([record(1)], [], []), ([], [record(1, eligible=-1)], []),
            ([], [], [record(1)]),
        ):
            with self.assertRaises(ValueError):
                simulate(scored, fcfs, initial, pending, background, window_end=10)

    def test_policy_state_is_immutable_and_contains_no_outcome_or_duration(self):
        job = Job(1, 0, 1, 1, 60)
        node = Node("n0", 2, 2, 2, 2)
        state = SchedulerState(0, (node,), (job,))
        for item, name in ((job, "allocmem"), (node, "free_cpus"), (state, "current_time")):
            with self.assertRaises(FrozenInstanceError):
                setattr(item, name, 0)
        self.assertEqual(set(vars(job)), {"job_id", "eligible", "alloccpus", "allocmem", "timelimit"})

    def test_waiting_view_is_read_only_ordered_and_reusable_during_call(self):
        calls = []

        def policy(state):
            jobs = state.waiting_jobs
            ids = [job.job_id for job in jobs]
            self.assertEqual(len(jobs), len(ids))
            self.assertEqual([job.job_id for job in jobs], ids)
            self.assertEqual([job.job_id for job in sorted(jobs, key=lambda job: job.job_id)], sorted(ids))
            self.assertIn(next(iter(jobs)), jobs)
            with self.assertRaises(TypeError):
                jobs[0]
            with self.assertRaises(TypeError):
                jobs.mapping[999] = Job(999, 0, 1, 1, 60)
            calls.append(ids)
            return fcfs(state)

        simulate([record(1, elapsed=3), record(2), record(3, eligible=3)], policy,
                 initial_state((("n0", 1, 1),)), window_end=10)
        self.assertEqual(calls, [[1, 2], [2, 3], [3]])

    def test_baselines_match_plain_first_fit(self):
        randomizer = random.Random(12)
        for _ in range(100):
            nodes = tuple(Node(str(i), 5, 8, randomizer.randint(0, 5), randomizer.randint(-2, 8))
                          for i in range(5))
            jobs = tuple(Job(i, 0, randomizer.randint(1, 5), randomizer.randint(1, 8), 60)
                         for i in range(30))
            for policy in (fcfs, backfill):
                free = [[node.free_cpus, node.free_memory_mb] for node in nodes]
                expected = []
                for job in jobs:
                    index = next((i for i, (c, m) in enumerate(free)
                                  if job.alloccpus <= c and job.allocmem <= m), None)
                    if index is None:
                        if policy is fcfs:
                            break
                        continue
                    expected.append((job.job_id, nodes[index].node_id))
                    free[index][0] -= job.alloccpus
                    free[index][1] -= job.allocmem
                self.assertEqual(policy(SchedulerState(0, nodes, jobs)), expected)


if __name__ == "__main__":
    unittest.main()
