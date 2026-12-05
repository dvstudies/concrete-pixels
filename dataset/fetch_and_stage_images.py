#!/usr/bin/env python3
"""Stage or download the exact KartaView street-view images for ConcretePixels.

Reads `dataset/image_attribution.csv` (100 ranked slots across 84 byte-distinct
KartaView photographs) and stages all rank-prefixed filenames expected by
`benchmark_runner/pedestrian_answers.py` (e.g. `001_kv_1318585701_...jpg`).

Usage:
  # Download the 84 unique KartaView photos from cdn.kartaview.org / api.kartaview.org
  # and verify SHA-256 checksums across all 100 ranked slots:
  python3 dataset/fetch_and_stage_images.py --download --out-dir benchmark_runner/images --verify-sha256

  # Stage from an existing local folder containing raw `kv_<id>_*.jpg` files:
  python3 dataset/fetch_and_stage_images.py --from-dir /path/to/images_zurich --out-dir benchmark_runner/images --verify-sha256
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "image_attribution.csv"
DEFAULT_FALLBACK_DIR = HERE / "fallback_images"
KARTAVIEW_API = "https://api.kartaview.org/2.0/photo/"
USER_AGENT = "ConcretePixels-Dataset-Fetcher/1.0"
DEFAULT_LONG_SIDE = 1920
DEFAULT_JPEG_QUALITY = 90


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


def resolve_kartaview_url(photo_id: str, sequence_id: str = "", timeout: int = 60) -> str:
    """Resolve `imageProcUrl` via api.kartaview.org (handling >32-bit photo IDs via sequenceId)."""
    if int(photo_id) > 2147483647 and sequence_id:
        for page in (1, 2, 3):
            url = f"{KARTAVIEW_API}?sequenceId={sequence_id}&itemsPerPage=100&page={page}"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                batch = (json.load(resp).get("result") or {}).get("data") or []
            for item in batch:
                if str(item.get("id")) == photo_id:
                    img_url = item.get("imageProcUrl") or item.get("imageLthUrl") or item.get("fileurlProc")
                    if img_url:
                        return str(img_url)
            if len(batch) < 100:
                break
        raise RuntimeError(f"KartaView API could not locate photo_id={photo_id} in sequenceId={sequence_id}")

    meta_url = f"{KARTAVIEW_API}?id={photo_id}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    items = (data.get("result") or {}).get("data") or []
    if not items:
        raise RuntimeError(f"KartaView API returned no metadata for photo_id={photo_id}")
    item = items[0]
    img_url = item.get("imageProcUrl") or item.get("imageLthUrl") or item.get("fileurlProc")
    if not img_url:
        raise RuntimeError(f"KartaView API returned no image URL for photo_id={photo_id}")
    return str(img_url)


def download_kartaview_photo(
    photo_id: str,
    dest: Path,
    *,
    image_url: str = "",
    sequence_id: str = "",
    long_side: int = DEFAULT_LONG_SIDE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    timeout: int = 60,
) -> None:
    """Download from cdn.kartaview.org (falling back to api.kartaview.org) and encode to benchmark spec."""
    from PIL import Image

    url = image_url.strip() or resolve_kartaview_url(photo_id, sequence_id=sequence_id, timeout=timeout)
    img_req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(img_req, timeout=timeout) as resp:
        raw = resp.read()

    # Reproduce the exact 1920px-long-side RGB JPEG encoding used during benchmark curation
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    scale = long_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)))
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    img.save(tmp_dest, format="JPEG", quality=jpeg_quality)
    tmp_dest.replace(dest)


def _download_with_retries(
    photo_id: str,
    dest: Path,
    image_url: str,
    sequence_id: str,
    timeout: int = 60,
    fallback_dir: Path | None = DEFAULT_FALLBACK_DIR,
) -> str:
    if dest.is_file() and dest.stat().st_size > 0:
        return photo_id
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            url = image_url if attempt == 1 else ""
            download_kartaview_photo(
                photo_id,
                dest,
                image_url=url,
                sequence_id=sequence_id,
                timeout=timeout,
            )
            return photo_id
        except (OSError, urllib.error.URLError, RuntimeError, ValueError) as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    if fallback_dir is not None:
        fallback = fallback_dir / f"kv_{photo_id}.jpg"
        if fallback.is_file():
            shutil.copy2(fallback, dest)
            print(f"  used CC BY-SA 4.0 archival fallback for photo {photo_id} (upstream error: {last_exc})", flush=True)
            return photo_id
    raise RuntimeError(f"Failed to download KartaView photo {photo_id}: {last_exc}") from last_exc


def stage_file(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def verify_staged_checksums(rows: list[dict[str, str]], out_dir: Path) -> list[str]:
    mismatches: list[str] = []
    for row in rows:
        expected = (row.get("sha256") or "").strip()
        if not expected:
            continue
        dst = out_dir / row["staged_filename"]
        if not dst.is_file():
            mismatches.append(f"{row['staged_filename']} (missing)")
            continue
        actual = sha256_file(dst)
        if actual != expected:
            mismatches.append(
                f"{row['staged_filename']} (expected {expected[:12]}, got {actual[:12]})"
            )
    return mismatches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--from-dir",
        type=Path,
        help="Existing local directory containing KartaView Zurich images.",
    )
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download the 84 unique images from cdn.kartaview.org / api.kartaview.org.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for staged rank-prefixed images.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of symlinking into --out-dir.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Concurrent download workers for --download (default: 6).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-request HTTP timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify SHA-256 checksums of all staged slots against the manifest (fails on mismatch).",
    )
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    staged = 0
    missing: list[str] = []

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
            staged += 1
    else:
        cache_dir = args.out_dir / "_kartaview_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        unique_photos: dict[str, tuple[str, str]] = {}
        for r in rows:
            pid = r["photo_id"]
            if pid not in unique_photos:
                unique_photos[pid] = (r.get("image_proc_url", ""), r.get("sequence_id", ""))
        print(
            f"Fetching {len(unique_photos)} unique KartaView photographs...",
            flush=True,
        )
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    _download_with_retries,
                    pid,
                    cache_dir / f"kv_{pid}.jpg",
                    img_url,
                    seq_id,
                    args.timeout,
                ): pid
                for pid, (img_url, seq_id) in sorted(unique_photos.items())
            }
            for future in concurrent.futures.as_completed(futures):
                future.result()
                done += 1
                if done % 10 == 0 or done == len(unique_photos):
                    print(f"  downloaded/cached {done}/{len(unique_photos)}", flush=True)

        for row in rows:
            src = cache_dir / f"kv_{row['photo_id']}.jpg"
            dst = args.out_dir / row["staged_filename"]
            stage_file(src, dst, copy=args.copy)
            staged += 1

    print(f"Staged {staged}/{len(rows)} ranked images into {args.out_dir}", flush=True)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} images: {missing[:5]}")

    if args.verify_sha256:
        mismatches = verify_staged_checksums(rows, args.out_dir)
        if mismatches:
            raise RuntimeError(
                f"SHA-256 verification failed for {len(mismatches)}/{len(rows)} slots "
                f"(first 5: {mismatches[:5]})"
            )
        print(f"Verified SHA-256 checksums: {len(rows)}/{len(rows)} exact matches", flush=True)


if __name__ == "__main__":
    main()
