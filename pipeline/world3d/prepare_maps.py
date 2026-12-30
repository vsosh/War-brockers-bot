"""Populate the local navigation cache from the publisher's pinned map packages."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from fcntl import LOCK_EX, flock
from pathlib import Path
import os

from .catalog import EXP, fetch, levels
from .compile import save


def prepare_map(level, source):
    record, = fetch(EXP / "bundles", source=source, online=source is None, selected={level})
    if "error" in record:
        raise RuntimeError(f"{record['file']}: {record['error']}")
    return save(EXP / "bundles" / record["file"], out=EXP / "maps")["file"]


def main():
    source_dir = os.environ.get("WB_MAP_BUNDLE_DIR")
    source = Path(source_dir).resolve() if source_dir else None
    EXP.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (EXP / "prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        pending = [
            row["level"] for row in levels()
            if not (EXP / "maps" / f"{row['level']}_{max(row['versions'])}.npz").is_file()
        ]
        if not pending:
            return 0
        print(f"Preparing navigation for {len(pending)} maps...", flush=True)
        failures = []
        with ProcessPoolExecutor(max_workers=min(3, len(pending))) as workers:
            jobs = {workers.submit(prepare_map, level, source): level for level in pending}
            for job in as_completed(jobs):
                try:
                    print(f"Prepared {job.result()}", flush=True)
                except (OSError, ValueError, RuntimeError) as error:
                    failures.append(jobs[job])
                    print(f"Could not prepare {jobs[job]}: {error}", flush=True)
        if failures:
            print("Run the same command again to resume map preparation.", flush=True)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
