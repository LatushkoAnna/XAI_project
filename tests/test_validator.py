import unittest

from scheduler_interface import Job, Node
from validator import PolicyError, check_source, checked_jobs, validate_initial_state, validate_selection


def record(job_id, eligible=0, cpus=1, memory=1, elapsed=1, timelimit=60):
    return Job(job_id, eligible, cpus, memory, timelimit), elapsed


class ValidatorTests(unittest.TestCase):
    def test_invalid_source_syntax(self):
        for source in ("def schedule(:", "return []"):
            with self.subTest(source=source), self.assertRaises(PolicyError) as caught:
                check_source(source, "candidate.py")
            self.assertEqual(caught.exception.status, "SYNTAX_ERROR")
            self.assertIn("candidate.py", str(caught.exception))

    def test_return_types(self):
        waiting = {1: record(1)[0]}
        nodes = {"n0": Node("n0", 2, 2, 2, 2)}
        for selected in (None, (), {1}, [1], [True], [(True, "n0")],
                         [(1, 0)], [(1,)], [[1, "n0"]], [(1, "n0", 2)]):
            with self.subTest(selected=selected), self.assertRaises(PolicyError) as caught:
                validate_selection(selected, waiting, nodes)
            self.assertEqual(caught.exception.status, "INTERFACE_ERROR")

    def test_duplicate_and_unavailable_ids(self):
        waiting = {1: record(1)[0]}
        nodes = {"n0": Node("n0", 2, 2, 2, 2), "n1": Node("n1", 2, 2, 2, 2)}
        for selected in ([(1, "n0"), (1, "n1")], [(999, "n0")], [(2, "n0")], [(1, "missing")]):
            with self.subTest(selected=selected), self.assertRaises(PolicyError) as caught:
                validate_selection(selected, waiting, nodes)
            self.assertEqual(caught.exception.status, "INVALID_ACTION")

    def test_entire_batch_must_fit_cpu_and_memory(self):
        waiting = {i: record(i)[0] for i in (1, 2)}
        for cpus, memory in ((1, 2), (2, 1)):
            nodes = {"n0": Node("n0", 2, 2, cpus, memory), "n1": Node("n1", 2, 2, 2, 2)}
            with self.subTest(cpus=cpus, memory=memory), self.assertRaises(PolicyError) as caught:
                validate_selection([(1, "n0"), (2, "n0")], waiting, nodes)
            self.assertEqual(caught.exception.status, "INVALID_ACTION")
            self.assertEqual(nodes["n0"].free_cpus, cpus)
            self.assertEqual(nodes["n0"].free_memory_mb, memory)
            validate_selection([(1, "n0"), (2, "n1")], waiting, nodes)

    def test_bad_input_is_not_a_policy_failure(self):
        cases = [
            [record(1), record(1, eligible=1)],
            [record(2), record(1)],
            [record(1, elapsed=0)],
            [record(1, cpus=0)],
            [record(1, memory=0)],
            [record(1, timelimit=0)],
            [record(1, cpus=3)],
            [record(1, memory=3)],
            [record(1, eligible=-1)],
            [record(1, eligible=10)],
            [record(True)],
        ]
        for jobs in cases:
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                list(checked_jobs(jobs, {"n0": Node("n0", 2, 2, 2, 2)}, 0, 10))

    def test_requests_must_fit_a_single_node(self):
        nodes = {"cpu": Node("cpu", 4, 1, 4, 1), "ram": Node("ram", 1, 4, 1, 4)}
        with self.assertRaises(ValueError):
            list(checked_jobs([record(1, cpus=2, memory=2)], nodes, 0, 10))

    def test_initial_waiting_jobs_precede_window_and_cannot_overbook(self):
        nodes = {"n0": Node("n0", 2, 2, 1, -1)}
        jobs = [record(1, eligible=-5)]
        self.assertEqual(list(checked_jobs(jobs, nodes, None, 0)), jobs)
        with self.assertRaises(ValueError):
            list(checked_jobs([record(1)], nodes, None, 0))
        validate_selection([], {1: jobs[0][0]}, nodes)
        with self.assertRaises(PolicyError):
            validate_selection([(1, "n0")], {1: jobs[0][0]}, nodes)

    def test_initial_state_validation(self):
        initial = {"current_time": 0,
                   "nodes": [{"node_id": "n0", "cpus": 2, "memory_mb": 2}],
                   "running_jobs": [{"job_id": 1, "node_id": "n0", "alloccpus": 1,
                                     "allocmem": 3, "remaining_seconds": 5}]}
        validate_initial_state(initial, 10)
        cases = [None, {}, {**initial, "current_time": True},
                 {**initial, "nodes": []}, {**initial, "nodes": initial["nodes"] * 2},
                 {**initial, "running_jobs": initial["running_jobs"] * 2}]
        for changes in ({"node_id": "missing"}, {"remaining_seconds": 0},
                        {"alloccpus": 3}, {"job_id": True}, {"allocmem": 0}):
            cases.append({**initial, "running_jobs": [{**initial["running_jobs"][0], **changes}]})
        for value in cases:
            with self.subTest(initial=value), self.assertRaises(ValueError):
                validate_initial_state(value, 10)

    def test_source_checks(self):
        sources = [
            "import os\ndef schedule(state): return []",
            "from random import random\ndef schedule(state): return []",
            "import time\ndef schedule(state): return []",
            "def schedule(state): return open('jobs.tsv').read()",
            "def schedule(state): return getattr(state, 'waiting_jobs')",
            "def schedule(state): return state.__dict__",
            "import collections\ndef schedule(state): return collections._sys.modules",
            "from scheduler_interface import __builtins__ as b\ndef schedule(state): return []",
            "def schedule(state):\n global cache\n return []",
            "cache = []\ndef schedule(state): return cache",
            "def schedule(state, cache=[]): return cache",
            "import functools\n@functools.cache\ndef schedule(state): return []",
            "def schedule(state):\n schedule.cache = []\n return []",
        ]
        for source in sources:
            with self.subTest(source=source), self.assertRaises(PolicyError) as caught:
                check_source(source)
            self.assertEqual(caught.exception.status, "INTERFACE_ERROR")


if __name__ == "__main__":
    unittest.main()
