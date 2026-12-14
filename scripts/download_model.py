"""Download a large official checkpoint in resumable, hash-verified chunks."""

import argparse
import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def download(url, target, size, sha256, workers=4, timeout=120):
    """Download an artifact and verify the expected length and digest."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != sha256:
            raise ValueError(f"Existing checkpoint has the wrong hash: {target}")
        print(f"Verified existing {target}", flush=True)
        return
    chunks = target.with_suffix(target.suffix + ".parts")
    chunks.mkdir(exist_ok=True)
    block = 16 * 1024 * 1024
    ranges = [(lo, min(lo + block, size) - 1) for lo in range(0, size, block)]

    def fetch(bounds):
        lo, hi = bounds
        path = chunks / str(lo)
        if path.exists() and path.stat().st_size == hi - lo + 1:
            return path
        for attempt in range(10):
            try:
                separator = "&" if "?" in url else "?"
                request = urllib.request.Request(
                    url + separator + f"egosim_chunk={lo}", headers={"Range": f"bytes={lo}-{hi}"}
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    if response.status != 206:
                        raise ValueError("Server did not honor byte range")
                    data = response.read()
                if len(data) != hi - lo + 1:
                    raise ValueError("Incomplete range")
                path.write_bytes(data)
                return path
            except Exception as error:
                print(f"Retry chunk {lo}: {type(error).__name__}", flush=True)
                time.sleep(min(attempt + 1, 10))
        raise RuntimeError(f"Download retries exhausted: {lo}")

    with ThreadPoolExecutor(workers) as pool:
        for index, _ in enumerate(pool.map(fetch, ranges)):
            if index % 16 == 0:
                print(f"Chunks {index + 1}/{len(ranges)}", flush=True)
    partial = target.with_suffix(target.suffix + ".partial")
    digest = hashlib.sha256()
    with partial.open("wb") as output:
        for lo, _ in ranges:
            data = (chunks / str(lo)).read_bytes()
            digest.update(data)
            output.write(data)
    if digest.hexdigest() != sha256:
        raise ValueError("Checkpoint SHA-256 mismatch; partial retained for inspection")
    partial.replace(target)
    for lo, _ in ranges:
        (chunks / str(lo)).unlink()
    chunks.rmdir()
    print(f"Verified {target}: {sha256}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("target", type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    download(args.url, args.target, args.size, args.sha256, args.workers)
