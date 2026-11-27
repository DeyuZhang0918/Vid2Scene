"""Resumable parallel-range download of the pinned public MoGe-3 ViTG checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests


PINNED_URL = "https://huggingface.co/Ruicheng/moge-3-vitg/resolve/6ef26c5a4b4148dab5ccaacdb08b72dc66380475/model.pt?download=true"
EXPECTED_SIZE = 5003249242
EXPECTED_SHA256 = "ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c"


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _download_chunk(url, start, end, target, retries):
    expected = end - start + 1
    temporary = target.with_suffix(".tmp")
    for attempt in range(retries):
        try:
            with requests.get(
                url, headers={"Range": f"bytes={start}-{end}"}, stream=True,
                allow_redirects=True, timeout=(20, 120),
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"Range {start}-{end} returned HTTP {response.status_code}, not 206")
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {start}-"):
                    raise RuntimeError(f"Unexpected Content-Range: {content_range}")
                digest = hashlib.sha256()
                count = 0
                with temporary.open("wb") as file:
                    for block in response.iter_content(1024 * 1024):
                        if not block:
                            continue
                        file.write(block)
                        digest.update(block)
                        count += len(block)
                if count != expected:
                    raise IOError(f"Range {start}-{end}: received {count}, expected {expected}")
                os.replace(temporary, target)
                return {"start": start, "end": end, "sha256": digest.hexdigest()}
        except Exception as error:
            temporary.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise RuntimeError(f"Range {start}-{end} failed after {retries} attempts: {error}") from error
            time.sleep(min(5 * 2 ** attempt, 30))
    raise AssertionError("unreachable")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=PINNED_URL)
    parser.add_argument("--output", default="models/MoGe3/moge-3-vitg/model.pt")
    parser.add_argument("--expected-size", type=int, default=EXPECTED_SIZE)
    parser.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk-mib", type=int, default=32)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_mib < 1 or args.retries < 1:
        parser.error("workers, chunk-mib and retries must be positive")
    output = Path(args.output).resolve()
    if output.is_file():
        digest = hashlib.sha256()
        with output.open("rb") as file:
            for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if output.stat().st_size == args.expected_size and digest.hexdigest() == args.expected_sha256:
            print(f"Verified existing checkpoint: {output}")
            return
        raise ValueError(f"Existing checkpoint has unexpected size/hash: {output}")
    work = output.parent / "range_download"
    chunks = work / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    state_path = work / "state.json"
    chunk_size = args.chunk_mib * 1024 * 1024
    ranges = []
    for index, start in enumerate(range(0, args.expected_size, chunk_size)):
        end = min(start + chunk_size - 1, args.expected_size - 1)
        path = chunks / f"{index:05d}_{start}_{end}"
        if path.is_file() and path.stat().st_size == end - start + 1:
            continue
        ranges.append((index, start, end, path))
    completed = args.expected_size - sum(end - start + 1 for _, start, end, _ in ranges)
    state = {
        "url": args.url,
        "expected_size": args.expected_size,
        "expected_sha256": args.expected_sha256,
        "chunk_size": chunk_size,
        "completed_chunks": [],
    }
    started = time.monotonic()
    lock = threading.Lock()
    print(f"Remaining {len(ranges)} ranges; already complete {completed / 2**20:.1f} MiB", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_download_chunk, args.url, start, end, path, args.retries): (index, start, end, path)
            for index, start, end, path in ranges
        }
        for future in as_completed(futures):
            index, start, end, path = futures[future]
            record = future.result()
            with lock:
                completed += end - start + 1
                state["completed_chunks"].append({"index": index, **record})
                _write_json(state_path, state)
                elapsed = time.monotonic() - started
                print(
                    f"Downloaded {completed / 2**20:.1f} / {args.expected_size / 2**20:.1f} MiB; "
                    f"session average {completed / max(elapsed, 1e-6) / 2**20:.2f} MiB/s",
                    flush=True,
                )
    temporary = work / "model.assembling"
    digest = hashlib.sha256()
    with temporary.open("wb") as output_file:
        for index, start in enumerate(range(0, args.expected_size, chunk_size)):
            end = min(start + chunk_size - 1, args.expected_size - 1)
            path = chunks / f"{index:05d}_{start}_{end}"
            with path.open("rb") as chunk_file:
                for block in iter(lambda: chunk_file.read(8 * 1024 * 1024), b""):
                    output_file.write(block)
                    digest.update(block)
    actual_hash = digest.hexdigest()
    if temporary.stat().st_size != args.expected_size or actual_hash != args.expected_sha256:
        raise ValueError(f"Checkpoint verification failed: size={temporary.stat().st_size}, sha256={actual_hash}")
    os.replace(temporary, output)
    _write_json(output.parent / "download_report.json", {
        "url": args.url, "size": args.expected_size, "sha256": actual_hash,
        "workers": args.workers, "chunk_mib": args.chunk_mib,
        "elapsed_seconds": round(time.monotonic() - started, 1), "verified": True,
    })
    for path in chunks.iterdir():
        path.unlink()
    chunks.rmdir()
    print(f"Verified and wrote {output}; sha256={actual_hash}", flush=True)


if __name__ == "__main__":
    main()
