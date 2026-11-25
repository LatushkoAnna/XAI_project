import csv
import io
import json
import tarfile
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = DATA_DIR / "processed"
JULY_START = 1719784800             # july 2024 in UTC+2
AUGUST_START = 1722463200


def number(value):
    return None if value in ("NULL", "") else int(value)


def read_jobs():
    fieldnames = None
    for month in range(1, 13):
        path = RAW_DIR / f"{month:02d}.tsv.tar.gz"
        print(f"Reading {path.name} ...", flush=True)
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".tsv"):
                    continue
                with io.TextIOWrapper(archive.extractfile(member), encoding="utf-8") as source:
                    reader = csv.DictReader(source, delimiter="\t")
                    if fieldnames is None:
                        fieldnames = reader.fieldnames
                    if reader.fieldnames != fieldnames:
                        raise ValueError(f"Column mismatch in {path.name}")
                    yield from reader


def prepare_load(rows):
    nodes = [{"node_id": f"a{i:03d}", "cpus": 64, "memory_mb": 192000}
             for i in range(4, 193)]
    nodes += [{"node_id": f"b{i:03d}", "cpus": 112, "memory_mb": 386000}
              for i in range(1, 57)]
    node_ids = {node["node_id"] for node in nodes}
    running, waiting, background = {}, {}, {}
    seen = {}
    fieldnames = None

    for row in rows:
        if fieldnames is None:
            fieldnames = list(row)
        if row["partition"] != "htc" or row["started"] != "1":
            continue
        start, elapsed = number(row["start"]), number(row["elapsed"])
        if start is None or elapsed is None or elapsed <= 0:
            continue
        eligible, end = number(row["eligible"]), number(row["end"])
        if end is not None and end <= JULY_START:
            continue

        if start < JULY_START:
            group = "running"
        elif eligible is None or start < eligible:
            continue
        elif eligible < JULY_START:
            group = "waiting"
        elif eligible < AUGUST_START and row["state"] != "completed":
            group = "background"
        else:
            continue

        job_id = int(row["jobid"])
        cpu, memory = int(row["alloccpus"]), int(row["allocmem"])
        if min(cpu, memory) <= 0:
            raise ValueError(f"Nonpositive resource request for job {job_id}.")
        if int(row["allocgpus"]) != 0:
            raise ValueError(f"HTC job {job_id} requests GPUs.")
        record = (group, "\t".join(row.values()))
        if job_id in seen:
            if seen[job_id] != record:
                raise ValueError(f"Conflicting records for job {job_id}.")
            continue
        seen[job_id] = record

        if group == "running":
            if end is None:
                raise ValueError(f"No end time for initially running job {job_id}.")
            node = row["hostnames"]
            if node not in node_ids:
                raise ValueError(f"Unknown HTC node {node} for job {job_id}.")
            running[job_id] = {"job_id": job_id, "node_id": node,
                               "alloccpus": cpu, "allocmem": memory,
                               "remaining_seconds": end - JULY_START}
        else:
            if int(row["timelimit"]) <= 0:
                raise ValueError(f"Nonpositive time limit for job {job_id}.")
            jobs = waiting if group == "waiting" else background
            jobs[job_id] = (eligible, job_id, record[1])

    if fieldnames is None:
        raise ValueError("No raw records found.")
    initial = {"current_time": JULY_START, "nodes": nodes,
               "running_jobs": [running[job_id] for job_id in sorted(running)]}
    return fieldnames, initial, sorted(waiting.values()), sorted(background.values())


def write_jobs(path, fieldnames, jobs):
    with path.open("x", encoding="utf-8", newline="") as output:
        output.write("\t".join(fieldnames) + "\n")
        for _, _, line in jobs:
            output.write(line + "\n")


def main():
    running_path = OUTPUT_DIR / "2024-07_htc_initial_running.json"
    waiting_path = OUTPUT_DIR / "2024-07_htc_initial_waiting.tsv"
    background_path = OUTPUT_DIR / "2024-07_htc_background.tsv"
    for path in (running_path, waiting_path, background_path):
        if path.exists():
            raise FileExistsError(path)
    fieldnames, initial, waiting, background = prepare_load(read_jobs())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with running_path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(initial, indent=2) + "\n")
    write_jobs(waiting_path, fieldnames, waiting)
    write_jobs(background_path, fieldnames, background)
    print(f"Initial running jobs: {len(initial['running_jobs']):,}")
    print(f"Initial waiting jobs: {len(waiting):,}")
    print(f"Background arrivals: {len(background):,}")


if __name__ == "__main__":
    main()
