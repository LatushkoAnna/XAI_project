import csv
import io
import tarfile
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT = DATA_DIR / "processed" / "2024-07_htc_completed.tsv"

JULY_START = 1719784800             # july 2024 in UTC+2
AUGUST_START = 1722463200           # august 2024 in UTC+2


def main():
    jobs = {}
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
                    for row in reader:
                        if (row["started"] != "1" or row["partition"] != "htc"
                                or row["state"] != "completed"):
                            continue
                        try:
                            eligible = int(row["eligible"])
                            start = int(row["start"])
                            elapsed = int(row["elapsed"])
                        except ValueError:
                            continue
                        if JULY_START <= eligible < AUGUST_START and start >= eligible and elapsed > 0:
                            jobs.setdefault(row["jobid"], (
                                eligible, int(row["jobid"]), "\t".join(row.values())
                            ))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as output:
        output.write("\t".join(fieldnames) + "\n")
        for _, _, line in sorted(jobs.values()):
            output.write(line + "\n")
    print(f"Wrote {len(jobs):,} jobs to {OUTPUT}")


if __name__ == "__main__":
    main()
