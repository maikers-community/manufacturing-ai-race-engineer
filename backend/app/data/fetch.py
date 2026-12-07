"""Download real race data.

Usage (from the backend/ folder):
    uv run python -m app.data.fetch                 # all datasets
    uv run python -m app.data.fetch wec-2024-le-mans-race
    uv run python -m app.data.fetch --force         # re-download
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

from app.config import get_settings
from app.data.catalog import DATASETS, Dataset


def fetch_dataset(ds: Dataset, raw_dir: Path, force: bool = False, client=None) -> list[Path]:
    out_dir = ds.local_dir(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    client = client or httpx.Client(timeout=120, follow_redirects=True)
    written: list[Path] = []
    try:
        for fname in ds.files:
            target = out_dir / fname
            if target.exists() and not force:
                print(f"  = {fname} (already present)")
                written.append(target)
                continue
            url = ds.url(fname)
            print(f"  GET {url}")
            resp = client.get(url)
            resp.raise_for_status()
            if not resp.content.lstrip(b"\xef\xbb\xbf").strip():
                raise RuntimeError(f"Empty file downloaded from {url}")
            tmp = target.with_suffix(".part")
            tmp.write_bytes(resp.content)
            tmp.replace(target)
            print(f"    saved {target} ({len(resp.content) / 1024:.0f} KiB)")
            written.append(target)
    finally:
        if own_client:
            client.close()
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download real WEC timing/weather data")
    parser.add_argument("datasets", nargs="*", help=f"dataset ids (default: all) {list(DATASETS)}")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)

    raw_dir = get_settings().raw_dir
    ids = args.datasets or list(DATASETS)
    for ds_id in ids:
        if ds_id not in DATASETS:
            print(f"Unknown dataset {ds_id}. Known: {list(DATASETS)}", file=sys.stderr)
            return 2
        print(f"[{ds_id}] {DATASETS[ds_id].name}")
        fetch_dataset(DATASETS[ds_id], raw_dir, force=args.force)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
