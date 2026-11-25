import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from data_preprocessing import build_load


START = build_load.JULY_START


def row(job_id, eligible=START, start=START + 1, end=START + 10, **changes):
    values = {"jobid": str(job_id), "state": "failed", "partition": "htc",
              "eligible": str(eligible), "start": str(start), "end": str(end),
              "alloccpus": "1", "allocmem": "4000", "allocgpus": "0",
              "timelimit": "60", "elapsed": "9", "started": "1", "hostnames": "a004"}
    values.update(changes)
    return values


class DataPreparationTests(unittest.TestCase):
    def test_initial_reservations_and_boundary_events(self):
        rows = [row(1, START - 20, START - 10, START + 5),
                row(2, START - 20, START - 10, START),
                row(3, START - 20, START, START + 9), row(4),
                row(5, state="completed")]
        fields, initial, waiting, background = build_load.prepare_load(rows)
        self.assertEqual(fields, list(rows[0]))
        self.assertEqual(initial["running_jobs"], [
            {"job_id": 1, "node_id": "a004", "alloccpus": 1,
             "allocmem": 4000, "remaining_seconds": 5}])
        self.assertEqual([job[1] for job in waiting], [3])
        self.assertEqual([job[1] for job in background], [4])
        self.assertEqual(initial["current_time"], START)
        self.assertEqual(len(initial["nodes"]), 245)
        self.assertEqual(sum(node["cpus"] for node in initial["nodes"]), 18368)
        self.assertEqual(sum(node["memory_mb"] for node in initial["nodes"]), 57904000)

    def test_all_outcomes_and_late_starts(self):
        rows = [row(number, state=state) for number, state in enumerate(
            ("failed", "timeout", "cancelled", "out_of_memory", "node_fail"), 1)]
        rows += [row(6, start=START + 40 * 86400, end=START + 40 * 86400 + 9),
                 row(7, eligible=build_load.AUGUST_START, start=build_load.AUGUST_START + 1,
                     end=build_load.AUGUST_START + 10)]
        _, _, _, background = build_load.prepare_load(rows)
        self.assertEqual([job[1] for job in background], list(range(1, 7)))

    def test_initial_waiting_jobs_include_completed_and_unsuccessful_executions(self):
        rows = [row(2, eligible=START - 5, state="completed"),
                row(1, eligible=START - 10)]
        _, _, waiting, background = build_load.prepare_load(rows)
        self.assertEqual([job[1] for job in waiting], [1, 2])
        self.assertEqual(background, [])

    def test_no_observed_execution_and_other_partitions_are_excluded(self):
        rows = [row(1, start="NULL", elapsed="0", started="0"),
                row(2, start="NULL"), row(3, elapsed="0"),
                row(4, partition="gpu"), row(5, eligible=START + 10),
                row(6, eligible="NULL")]
        _, initial, waiting, background = build_load.prepare_load(rows)
        self.assertEqual(initial["running_jobs"], [])
        self.assertEqual(waiting, [])
        self.assertEqual(background, [])

    def test_duplicate_records_and_conflicts(self):
        _, _, _, background = build_load.prepare_load([row(1), row(1)])
        self.assertEqual(len(background), 1)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            build_load.prepare_load([row(1), row(1, elapsed="8")])

    def test_initial_overbooking_is_preserved(self):
        jobs = [row(1, START - 20, START - 10, allocmem="200000"),
                row(2, START - 20, START - 10, allocmem="100000")]
        _, initial, _, _ = build_load.prepare_load(jobs)
        self.assertEqual(sum(job["allocmem"] for job in initial["running_jobs"]), 300000)
        self.assertEqual(initial["nodes"][0]["memory_mb"], 192000)

    def test_invalid_reservations_are_reported(self):
        for changes in ({"end": "NULL"}, {"hostnames": "unknown"},
                        {"alloccpus": "0"}, {"allocgpus": "1"}):
            with self.assertRaises(ValueError):
                build_load.prepare_load([row(1, START - 20, START - 10, **changes)])

    def test_output_preserves_raw_columns_and_prevents_overwrite(self):
        rows = [row(1, START - 20, START - 10), row(2, eligible=START - 5), row(3)]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with (patch.object(build_load, "OUTPUT_DIR", folder),
                  patch.object(build_load, "read_jobs", return_value=iter(rows)),
                  redirect_stdout(io.StringIO())):
                build_load.main()
                with self.assertRaises(FileExistsError):
                    build_load.main()
            initial = json.loads((folder / "2024-07_htc_initial_running.json").read_text())
            self.assertEqual(initial["running_jobs"][0]["job_id"], 1)
            for name, expected in (("initial_waiting", rows[1]), ("background", rows[2])):
                with (folder / f"2024-07_htc_{name}.tsv").open(newline="") as source:
                    reader = csv.DictReader(source, delimiter="\t")
                    self.assertEqual(reader.fieldnames, list(expected))
                    self.assertEqual(list(reader), [expected])


if __name__ == "__main__":
    unittest.main()
