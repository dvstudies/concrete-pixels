#!/usr/bin/env python3
"""Stage or download the exact KartaView street-view images for ConcretePixels.

Reads `dataset/image_attribution.csv` (100 ranked slots across 84 byte-distinct
KartaView photographs) and stages all rank-prefixed filenames expected by
`benchmark_runner/pedestrian_answers.py` (e.g. `001_kv_1318585701_...jpg`).

Usage:
  # Stage from an existing local folder containing raw `kv_<id>_*.jpg` files:
  python3 dataset/fetch_and_stage_images.py --from-dir /path/to/images_zurich --out-dir benchmark_runner/images

  # Download the 84 unique KartaView photos from the public KartaView API:
  python3 dataset/fetch_and_stage_images.py --download --out-dir benchmark_runner/images
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "image_attribution.csv"
KARTAVIEW_API = "https://api.openstreetcam.org/2.0/photo/"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r.get("provider", "KartaView") == "KartaView" and r.get("rank")]


def index_local_dir(src_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name: dict[str, Path] = {}
    by_id: dict[str, Path] = {}
    for p in src_dir.iterdir():
        if not p.is_file():
            continue
        by_name[p.name] = p
        parts = p.name.split("_")
        # Match kv_<photo_id>_... or NNN_kv_<photo_id>_...
        for idx, tok in enumerate(parts[:-1]):
            if tok == "kv" and parts[idx + 1].isdigit():
                by_id.setdefault(parts[idx + 1], p)
                break
    return by_name, by_id


def download_kartaview_photo(photo_id: str, dest: Path, timeout: int = 60) -> None:
    meta_url = f"{KARTAVIEW_API}?id={photo_id}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": "ConcretePixels-Dataset-Fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    items = (data.get("result") or {}).get("data") or []
    if not items:
        raise RuntimeError(f"KartaView API returned no metadata for photo_id={photo_id}")
    item = items[0]
    img_url = item.get("fileurlProc") or item.get("fileurlLTh") or item.get("fileurl")
    if not img_url:
        raise RuntimeError(f"KartaView API returned no image URL for photo_id={photo_id}")
    img_req = urllib.request.Request(img_url, headers={"User-Agent": "ConcretePixels-Dataset-Fetcher/1.0"})
    with urllib.request.urlopen(img_req, timeout=timeout) as resp:
        dest.write_bytes(resp.read())


def stage_file(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from-dir", type=Path, help="Existing local directory containing KartaView Zurich images.")
    mode.add_argument("--download", action="store_true", help="Download the 84 unique images from KartaView API.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for staged rank-prefixed images.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking (with --from-dir).")
    parser.add_argument("--verify-sha256", action="store_true", help="Verify SHA-256 checksums against manifest.")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    staged = 0
    missing: list[str] = []
    hash_mismatches: list[str] = []

    if args.from_dir:
        if not args.from_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {args.from_dir}")
        by_name, by_id = index_local_dir(args.from_dir)
        for row in rows:
            src = (
                by_name.get(row["staged_filename"])
                or by_name.get(row["source_filename"])
                or by_id.get(row["photo_id"])
            )
            if src is None:
                missing.append(row["staged_filename"])
                continue
            dst = args.out_dir / row["staged_filename"]
            stage_file(src, dst, copy=args.copy)
            if args.verify_sha256 and row.get("sha256"):
                actual = sha256_file(dst)
                if actual != row["sha256"]:
                    hash_mismatches.append(f"{row['staged_filename']} (expected {row['sha256'][:12]}, got {actual[:12]})")
            staged += 1
    else:
        # Download each unique photo_id once into out_dir/_cache, then stage all 100 slots.
        cache_dir = args.out_dir / "_kartaview_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        unique_ids = sorted({r["photo_id"] for r in rows})
        print(f"Fetching {len(unique_ids)} unique KartaView photographs into {cache_dir}...", flush=True)
        for idx, pid in enumerate(unique_ids, 1):
            cached = cache_dir / f"kv_{pid}.jpg"
            if not cached.is_file():
                for attempt in range(1, 4):
                    try:
                        download_kartaview_photo(pid, cached)
                        break
                    except (OSError, urllib.error.URLError, RuntimeError) as exc:
                        if attempt == 3:
                            raise RuntimeError(f"Failed to download KartaView photo {pid}: {exc}") from exc
                        time.sleep(2 ** attempt)
            if idx % 10 == 0 or idx == len(unique_ids):
                print(f"  downloaded/cached {idx}/{len(unique_ids)}", flush=True)
        for row in rows:
            src = cache_dir / f"kv_{row['photo_id']}.jpg"
            dst = args.out_dir / row["staged_filename"]
            stage_file(src, dst, copy=args.copy)
            staged += 1

    print(f"Staged {staged}/{len(rows)} ranked images into {args.out_dir}")
    if missing:
        raise RuntimeError(f"Missing {len(missing)} images: {missing[:5]}")
    if hash_mismatches:
        print(f"WARNING: {len(hash_mismatches)} SHA-256 mismatches (e.g. {hash_mismatches[:3]})")


if __name__ == "__main__":
    main()
