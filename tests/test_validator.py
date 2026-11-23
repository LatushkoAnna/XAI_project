import unittest

from scheduler_interface import Job
from validator import PolicyError, check_source, checked_jobs, validate_selection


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
        for selected in (None, (), {1}, [True], ["1"], [1.0], [[1]]):
            with self.subTest(selected=selected), self.assertRaises(PolicyError) as caught:
                validate_selection(selected, waiting, 2, 2)
            self.assertEqual(caught.exception.status, "INTERFACE_ERROR")

    def test_duplicate_and_unavailable_ids(self):
        waiting = {1: record(1)[0]}
        for selected in ([1, 1], [999], [2]):
            with self.subTest(selected=selected), self.assertRaises(PolicyError) as caught:
                validate_selection(selected, waiting, 2, 2)
            self.assertEqual(caught.exception.status, "INVALID_ACTION")

    def test_entire_batch_must_fit_cpu_and_memory(self):
        waiting = {i: record(i)[0] for i in (1, 2)}
        for cpus, memory in ((1, 2), (2, 1)):
            with self.subTest(cpus=cpus, memory=memory), self.assertRaises(PolicyError) as caught:
                validate_selection([1, 2], waiting, cpus, memory)
            self.assertEqual(caught.exception.status, "INVALID_ACTION")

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
                list(checked_jobs(jobs, 2, 2, 0, 10))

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
