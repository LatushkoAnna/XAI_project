import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baselines import backfill, fcfs
from scheduler_interface import Job, Node, SchedulerState
from simulator import JULY_START, load_jobs, load_policy, run_replay, simulate
from validator import PolicyError


def record(job_id, eligible=0, cpus=1, memory=1, elapsed=1, timelimit=60):
    return Job(job_id, eligible, cpus, memory, timelimit), elapsed


def initial_state(nodes=(("n0", 2, 2),), running=(), current_time=0):
    return {"current_time": current_time,
            "nodes": [{"node_id": name, "cpus": cpu, "memory_mb": memory}
                      for name, cpu, memory in nodes],
            "running_jobs": list(running)}


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="simulator tests ")
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.background = self.folder / "background.tsv"
        self.initial_waiting = self.folder / "waiting.tsv"
        self.initial_running = self.folder / "running.json"
        header = "jobid\teligible\talloccpus\tallocmem\ttimelimit\telapsed\n"
        self.background.write_text(header, encoding="utf-8")
        self.initial_waiting.write_text(header, encoding="utf-8")
        self.initial_running.write_text(json.dumps(initial_state(current_time=JULY_START)), encoding="utf-8")

    def replay(self, records, policy=fcfs, cpus=2, memory=2, end=10, **inputs):
        return simulate(records, policy, initial_state((("n0", cpus, memory),)),
                        window_end=end, **inputs)

    def process_replay(self, policy, data, timeout):
        return run_replay(policy, data, timeout, self.background,
                          self.initial_waiting, self.initial_running)

    def policy_file(self, source):
        path = self.folder / "policy.py"
        path.write_text(source, encoding="utf-8")
        return path

    def workload_file(self):
        path = self.folder / "jobs.tsv"
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output, delimiter="\t")
            writer.writerow(["jobid", "eligible", "alloccpus", "allocmem", "timelimit", "elapsed"])
            writer.writerow([1, JULY_START, 1, 1, 60, 1])
        return path

    def test_single_job_and_utilization(self):
        result = self.replay([record(1, eligible=2, elapsed=3)])
        self.assertEqual(result["status"], "VALID")
        self.assertEqual(result["mean_wait_seconds"], 0)
        self.assertEqual(result["zero_wait_pct"], 100)
        self.assertEqual(result["cpu_utilization_pct"], 15)
        self.assertEqual(result["ram_utilization_pct"], 15)

    def test_contention_and_execution_beyond_window(self):
        jobs = [record(1, 1, 1, 2, 4, timelimit=1), record(2, 2, 2, 4, 6)]
        result = self.replay(jobs, cpus=2, memory=4)
        self.assertEqual(result["mean_wait_seconds"], 1.5)
        self.assertEqual(result["median_wait_seconds"], 0)
        self.assertEqual(result["p95_wait_seconds"], 3)
        self.assertEqual(result["cpu_utilization_pct"], 70)
        self.assertEqual(result["ram_utilization_pct"], 70)

    def test_fcfs_blocks_and_backfill_bypasses(self):
        jobs = [record(1, elapsed=5), record(2, 1, 2, 2, 4), record(3, 1)]
        strict = self.replay(jobs, fcfs)
        greedy = self.replay(jobs, backfill)
        self.assertEqual(strict["mean_wait_seconds"], 4)
        self.assertEqual(strict["max_wait_seconds"], 8)
        self.assertEqual(greedy["mean_wait_seconds"], 4 / 3)
        self.assertEqual(greedy["max_wait_seconds"], 4)

    def test_simultaneous_events_and_one_call_per_timestamp(self):
        calls = []

        def policy(state):
            calls.append((state.current_time, state.nodes[0].free_cpus,
                          tuple(job.job_id for job in state.waiting_jobs)))
            return fcfs(state)

        jobs = [record(1, elapsed=5), record(2), record(3, eligible=5)]
        result = self.replay(jobs, policy, cpus=1, memory=1)
        self.assertEqual(calls, [(0, 1, (1, 2)), (5, 1, (2, 3)), (6, 1, (3,))])
        self.assertEqual(result["jobs"], 3)

    def test_simultaneous_completions_release_all_resources(self):
        calls = []

        def policy(state):
            calls.append((state.current_time, state.nodes[0].free_cpus, state.nodes[0].free_memory_mb))
            return fcfs(state)

        jobs = [record(1, 0, 1, 1, 5), record(2, 0, 2, 3, 5), record(3, 5, 3, 4, 1)]
        result = self.replay(jobs, policy, cpus=3, memory=4)
        self.assertEqual(calls, [(0, 3, 4), (5, 3, 4)])
        self.assertEqual(result["mean_wait_seconds"], 0)
        self.assertEqual(result["jobs"], 3)

    def test_selection_is_one_batch_even_when_resources_remain(self):
        calls = []

        def policy(state):
            calls.append(state.current_time)
            return [(next(iter(state.waiting_jobs)).job_id, "n0")]

        result = self.replay([record(2, elapsed=5), record(10)], policy)
        self.assertEqual(calls, [0, 5])
        self.assertEqual(result["mean_wait_seconds"], 2.5)

    def test_empty_selection_can_wait_for_a_future_arrival(self):
        def policy(state):
            return [] if state.current_time == 0 else fcfs(state)

        result = self.replay([record(1), record(2, eligible=2)], policy)
        self.assertEqual(result["mean_wait_seconds"], 1)

    def test_deadlock(self):
        with self.assertRaises(PolicyError) as caught:
            self.replay([record(1)], lambda state: [])
        self.assertEqual(caught.exception.status, "DEADLOCK")

    def test_future_job_cannot_be_selected(self):
        with self.assertRaises(PolicyError) as caught:
            self.replay([record(1), record(2, eligible=1)], lambda state: [(2, "n0")])
        self.assertEqual(caught.exception.status, "INVALID_ACTION")

    def test_started_job_cannot_be_selected_again(self):
        with self.assertRaises(PolicyError) as caught:
            self.replay([record(1), record(2, eligible=1)], lambda state: [(1, "n0")])
        self.assertEqual(caught.exception.status, "INVALID_ACTION")

    def test_policy_exception(self):
        def policy(state):
            raise RuntimeError("broken policy")

        with self.assertRaises(PolicyError) as caught:
            self.replay([record(1)], policy)
        self.assertEqual(caught.exception.status, "RUNTIME_ERROR")

    def test_percentiles_use_nearest_rank(self):
        result = self.replay([record(i) for i in range(1, 21)], cpus=1, memory=1, end=30)
        self.assertEqual(result["mean_wait_seconds"], 9.5)
        self.assertEqual(result["median_wait_seconds"], 9)
        self.assertEqual(result["p95_wait_seconds"], 18)
        self.assertEqual(result["p99_wait_seconds"], 19)

    def test_empty_workload(self):
        result = self.replay([])
        self.assertEqual(result["jobs"], 0)
        self.assertEqual(result["mean_wait_seconds"], 0)
        self.assertEqual(result["cpu_utilization_pct"], 0)

    def test_loader_rejects_missing_fields_and_nulls(self):
        path = self.folder / "bad.tsv"
        path.write_text("jobid\n1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            list(load_jobs(path))
        path = self.workload_file()
        path.write_text(path.read_text().replace(str(JULY_START), "NULL"), encoding="utf-8")
        with self.assertRaises(ValueError):
            list(load_jobs(path))

    def test_allowed_policy_with_helpers(self):
        path = self.policy_file(
            'from scheduler_interface import SchedulerState\n'
            'import math\n'
            'WEIGHT = 2\n'
            'def score(job, weight=2): return weight * math.sqrt(job.timelimit)\n'
            'def schedule(state: SchedulerState) -> list[tuple[int, str]]:\n'
            ' return [(job.job_id, state.nodes[0].node_id) for job in sorted(state.waiting_jobs, key=score)]\n'
        )
        policy = load_policy(str(path))
        state = SchedulerState(0, (Node("n0", 2, 2, 2, 2),), (record(1)[0], record(2)[0]))
        self.assertEqual(policy(state), [(1, "n0"), (2, "n0")])

    def test_loading_errors(self):
        for source, status in (
            ("def schedule(:", "SYNTAX_ERROR"),
            ("def other(state): return []", "INTERFACE_ERROR"),
            ("from scheduler_interface import missing\ndef schedule(state): return []", "RUNTIME_ERROR"),
        ):
            with self.subTest(status=status), self.assertRaises(PolicyError) as caught:
                load_policy(str(self.policy_file(source)))
            self.assertEqual(caught.exception.status, status)

    def test_replay_process_and_policy_prints(self):
        policy = self.policy_file("def schedule(state):\n print('noise')\n return [(job.job_id, state.nodes[0].node_id) for job in state.waiting_jobs]\n")
        result = self.process_replay(str(policy), self.workload_file(), 10)
        self.assertEqual(result["status"], "VALID")
        self.assertEqual(result["jobs"], 1)

    def test_failed_replay_has_no_wait_score(self):
        for source, status in (
            ("def schedule(state): return [(999, 'n0')]", "INVALID_ACTION"),
            ("def schedule(state): return None", "INTERFACE_ERROR"),
            ("def schedule(state): return 1 / 0", "RUNTIME_ERROR"),
            ("def schedule(state): return []", "DEADLOCK"),
        ):
            policy = self.policy_file(source)
            with self.subTest(status=status):
                result = self.process_replay(str(policy), self.workload_file(), 10)
                self.assertEqual(result["status"], status)
                self.assertNotIn("mean_wait_seconds", result)

    def test_replay_process_loads_all_four_inputs(self):
        running = {"job_id": 10, "node_id": "n0", "alloccpus": 1,
                   "allocmem": 1, "remaining_seconds": 2}
        self.initial_running.write_text(json.dumps(initial_state(
            (("n0", 1, 1),), [running], JULY_START)), encoding="utf-8")
        with self.initial_waiting.open("a", encoding="utf-8") as output:
            output.write(f"20\t{JULY_START - 1}\t1\t1\t60\t3\n")
        with self.background.open("a", encoding="utf-8") as output:
            output.write(f"30\t{JULY_START + 1}\t1\t1\t60\t4\n")
        scored = self.workload_file()
        scored.write_text(scored.read_text().replace(str(JULY_START), str(JULY_START + 2)), encoding="utf-8")
        result = self.process_replay("fcfs", scored, 10)
        self.assertEqual(result["status"], "VALID")
        self.assertEqual(result["jobs"], 1)
        self.assertEqual(result["mean_wait_seconds"], 7)

    def test_whole_replay_timeout(self):
        policy = self.policy_file("def schedule(state):\n while True:\n  pass\n")
        result = self.process_replay(str(policy), self.workload_file(), 1)
        self.assertEqual(result["status"], "TIMEOUT")

    def test_missing_input_path_with_unicode_is_a_configuration_error(self):
        with self.assertRaisesRegex(ValueError, "нет.tsv"):
            self.process_replay("fcfs", self.folder / "нет.tsv", 10)

    def test_worker_failure_keeps_diagnostics(self):
        error = subprocess.CalledProcessError(1, ["worker"], stderr="worker traceback")
        with patch("simulator.subprocess.run", side_effect=error):
            result = run_replay("fcfs", "unused.tsv", 10)
        self.assertEqual(result["status"], "RUNTIME_ERROR")
        self.assertEqual(result["error"], "worker traceback")

    def test_bad_worker_output(self):
        for output in ("not JSON", "[]", "{}", "null"):
            process = subprocess.CompletedProcess([], 0, stdout=output, stderr="")
            with self.subTest(output=output), patch("simulator.subprocess.run", return_value=process):
                result = run_replay("fcfs", "unused.tsv", 10)
                self.assertEqual(result["status"], "RUNTIME_ERROR")
                self.assertNotIn("mean_wait_seconds", result)

    def test_bad_process_arguments_are_not_a_policy_failure(self):
        with patch("simulator.subprocess.run", side_effect=ValueError("bad command")):
            with self.assertRaisesRegex(ValueError, "bad command"):
                run_replay("fcfs", "unused.tsv", 10)

    def test_cli_saves_json(self):
        for timeout in ("10", "inf"):
            with self.subTest(timeout=timeout):
                output = self.folder / "results" / f"fcfs_{timeout}.json"
                process = subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("simulator.py")),
                     "fcfs", "--data", str(self.workload_file()),
                     "--background", str(self.background), "--initial-waiting", str(self.initial_waiting),
                     "--initial-running", str(self.initial_running),
                     "--timeout", timeout, "--output", str(output)],
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertEqual(json.loads(process.stdout), json.loads(output.read_text()))
                self.assertEqual(json.loads(output.read_text())["status"], "VALID")


if __name__ == "__main__":
    unittest.main()
