"""Read and validate the pinned map packages."""

import argparse
import hashlib
import json
import re
import struct
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).parent
EXP = HERE.parents[1] / "exp" / "world3d"
CDN = "https://cdn.warbrokers.io/levels.6000/"
LIMIT = 192 * 1024**2


def levels():
    rows = json.loads((HERE / "levels.json").read_text())
    for row in rows:
        if not re.fullmatch(r"level[0-9]+[as]", row["level"]) or not all(
            type(n) is int and 0 < n < 1000 for n in row["versions"]
        ):
            raise ValueError("Invalid level index")
        yield row


def verify(path):
    if not 40 <= path.stat().st_size <= LIMIT:
        raise ValueError("Invalid size")
    with path.open("rb") as f:
        header = f.read(128)
        if not header.startswith(b"UnityFS\0"):
            raise ValueError("Expected UnityFS")
        end = header.index(b"\0", header.index(b"\0", 12)+1)+1
        if struct.unpack_from(">Q", header, end)[0] != path.stat().st_size:
            raise ValueError("Truncated bundle")
        f.seek(0)
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(root, *, source=None, online=False, all_versions=False, selected=None):
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    for row in levels():
        if selected is not None and row["level"] not in selected:
            continue
        for version in row["versions"] if all_versions else [max(row["versions"])]:
            name = f"{row['level']}_{version}.gzip"
            dest = root / name
            try:
                if not dest.exists():
                    local = source / name if source else None
                    if local and local.is_file():
                        stream = local.open("rb")
                    elif online:
                        time.sleep(.5)
                        stream = urlopen(CDN+name, timeout=60)
                    else:
                        raise FileNotFoundError(name)
                    with stream, tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
                        tmp = Path(out.name)
                        try:
                            while chunk := stream.read(1024*1024):
                                if out.tell()+len(chunk) > LIMIT:
                                    raise ValueError("Bundle too large")
                                out.write(chunk)
                            out.flush()
                            verify(tmp)
                            tmp.replace(dest)
                        finally:
                            tmp.unlink(missing_ok=True)
                yield dict(file=name, sha256=verify(dest), size=dest.stat().st_size)
            except (OSError, ValueError, struct.error) as error:
                yield dict(file=name, error=type(error).__name__)
                if getattr(error, "code", None) == 429:
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, default=EXP/"bundles")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--all-versions", action="store_true")
    args = parser.parse_args()
    failed = False
    for result in fetch(args.out, source=args.source, online=args.download, all_versions=args.all_versions):
        print(json.dumps(result), flush=True)
        failed |= "error" in result
    raise SystemExit(int(failed))
