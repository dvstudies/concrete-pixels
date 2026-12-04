"""Download ~100 full-HD street-level photos from KartaView (CC-BY-SA 4.0).

Queries the public KartaView API around several urban seeds, keeps at most
`per_sequence` frames per drive sequence for diversity, downloads the full
'proc' rendition via the CDN, downscales to a 1920px long side, and writes an
attribution manifest (required by CC-BY-SA).
"""

import argparse
import csv
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://api.openstreetcam.org/2.0/photo/"

# urban seeds with known dense KartaView coverage, selectable via --city
CITY_SEEDS = {
    "romania": [
        ("bucharest-center", 44.4268, 26.1025),
        ("bucharest-north", 44.4795, 26.0834),
        ("bucharest-west", 44.4430, 26.0300),
        ("bucharest-east", 44.4350, 26.1550),
        ("bucharest-south", 44.4000, 26.0900),
        ("bucharest-nw", 44.4600, 26.0500),
        ("bucharest-ne", 44.4700, 26.1400),
        ("bucharest-se", 44.4100, 26.1500),
        ("bucharest-titan", 44.4200, 26.1700),
        ("bucharest-drumul", 44.4300, 26.0200),
        ("cluj", 46.7712, 23.6236),
        ("cluj-2", 46.7800, 23.6100),
        ("timisoara", 45.7489, 21.2087),
        ("timisoara-2", 45.7600, 21.2300),
        ("iasi", 47.1585, 27.6014),
        ("iasi-2", 47.1700, 27.5800),
        ("brasov", 45.6427, 25.5887),
        ("brasov-2", 45.6550, 25.6100),
        ("sibiu", 45.7983, 24.1256),
        ("constanta", 44.1598, 28.6348),
        ("craiova", 44.3302, 23.7949),
        ("oradea", 47.0722, 21.9217),
        ("ploiesti", 44.9469, 26.0368),
        ("galati", 45.4353, 28.0080),
    ],
    "zurich": [
        ("zurich-hb", 47.3779, 8.5403),
        ("zurich-bellevue", 47.3667, 8.5450),
        ("zurich-langstrasse", 47.3780, 8.5290),
        ("zurich-hardbruecke", 47.3850, 8.5170),
        ("zurich-enge", 47.3620, 8.5310),
        ("zurich-wiedikon", 47.3630, 8.5150),
        ("zurich-seefeld", 47.3550, 8.5530),
        ("zurich-uni", 47.3760, 8.5480),
        ("zurich-wipkingen", 47.3930, 8.5250),
        ("zurich-hoengg", 47.4030, 8.4970),
        ("zurich-altstetten", 47.3910, 8.4870),
        ("zurich-albisrieden", 47.3730, 8.4900),
        ("zurich-oerlikon", 47.4106, 8.5441),
        ("zurich-schwamendingen", 47.4060, 8.5730),
        ("zurich-wollishofen", 47.3450, 8.5310),
        ("zurich-witikon", 47.3580, 8.5900),
        ("zurich-niederdorf", 47.3720, 8.5440),
        ("zurich-paradeplatz", 47.3690, 8.5390),
        ("zurich-opernhaus", 47.3650, 8.5470),
        ("zurich-tiefenbrunnen", 47.3500, 8.5610),
        ("zurich-balgrist", 47.3510, 8.5750),
        ("zurich-klusplatz", 47.3620, 8.5680),
        ("zurich-hirslanden", 47.3600, 8.5620),
        ("zurich-hottingen", 47.3690, 8.5590),
        ("zurich-fluntern", 47.3800, 8.5610),
        ("zurich-zoo", 47.3870, 8.5740),
        ("zurich-oberstrass", 47.3880, 8.5480),
        ("zurich-unterstrass", 47.3900, 8.5380),
        ("zurich-milchbuck", 47.3970, 8.5420),
        ("zurich-seebach", 47.4230, 8.5470),
        ("zurich-affoltern", 47.4180, 8.5100),
        ("zurich-saatlen", 47.4090, 8.5620),
        ("zurich-hirzenbach", 47.4020, 8.5860),
        ("zurich-escher-wyss", 47.3900, 8.5150),
        ("zurich-sihlfeld", 47.3740, 8.5090),
        ("zurich-lochergut", 47.3740, 8.5210),
        ("zurich-kalkbreite", 47.3710, 8.5260),
        ("zurich-goldbrunnen", 47.3660, 8.5070),
        ("zurich-triemli", 47.3670, 8.4950),
        ("zurich-friesenberg", 47.3580, 8.5020),
        ("zurich-leimbach", 47.3280, 8.5150),
        ("zurich-manegg", 47.3380, 8.5240),
    ],
}


def fetch_json(url: str, timeout: float = 40.0):
    req = urllib.request.Request(url, headers={"User-Agent": "accessibility-mcqa-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_bytes(url: str, timeout: float = 90.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "accessibility-mcqa-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/images_fullhd")
    parser.add_argument("--city", choices=sorted(CITY_SEEDS), default="romania")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--per-sequence", type=int, default=2)
    parser.add_argument("--per-seed", type=int, default=60)
    parser.add_argument("--long-side", type=int, default=1920)
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--radius", type=int, default=800)
    args = parser.parse_args()
    seeds = CITY_SEEDS[args.city]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "ATTRIBUTION_manifest.csv"

    candidates = []
    for name, lat, lng in seeds:
        photos = []
        for page in range(1, args.pages + 1):
            url = API + "?" + urllib.parse.urlencode(
                {"lat": lat, "lng": lng, "radius": args.radius, "itemsPerPage": args.per_seed, "page": page}
            )
            try:
                data = fetch_json(url)
            except Exception as exc:
                print(f"[{name}] page {page} failed: {exc}")
                break
            batch = (data.get("result") or {}).get("data") or []
            photos.extend(batch)
            if len(batch) < args.per_seed:
                break
            time.sleep(0.5)
        kept = 0
        for p in photos:
            try:
                if int(p.get("width", 0)) < 1920:
                    continue
            except (TypeError, ValueError):
                continue
            if not p.get("imageProcUrl"):
                continue
            candidates.append({"seed": name, **p})
            kept += 1
        print(f"[{name}] {len(photos)} photos, {kept} >=1920px")
        time.sleep(1.0)

    # diversity: cap frames per sequence
    by_seq: dict[str, int] = {}
    selected = []
    for p in candidates:
        seq = str(p.get("sequenceId", "unknown"))
        if by_seq.get(seq, 0) >= args.per_sequence:
            continue
        by_seq[seq] = by_seq.get(seq, 0) + 1
        selected.append(p)
    print(f"candidates {len(candidates)} -> {len(selected)} after per-sequence cap")

    rows, downloaded = [], 0
    for p in selected:
        if downloaded >= args.target:
            break
        pid = p.get("id", "x")
        lat = p.get("lat", "0")
        lng = p.get("lng", "0")
        fname = f"kv_{pid}_{lat}_{lng}_{p['seed']}.jpg"
        target = out_dir / fname
        if target.exists():
            downloaded += 1
            continue
        try:
            raw = fetch_bytes(p["imageProcUrl"])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if max(img.size) < 1900:
                continue
            scale = args.long_side / max(img.size)
            if scale < 1:
                img = img.resize((round(img.width * scale), round(img.height * scale)))
            img.save(target, quality=90)
            rows.append(
                {
                    "file": fname,
                    "photo_id": pid,
                    "sequence_id": p.get("sequenceId", ""),
                    "lat": lat,
                    "lng": lng,
                    "shot_date": p.get("shotDate", ""),
                    "source": f"https://kartaview.org/details/{p.get('sequenceId','')}/{p.get('sequenceIndex','')}",
                    "license": "CC-BY-SA 4.0 (KartaView contributors)",
                }
            )
            downloaded += 1
            if downloaded % 10 == 0:
                print(f"downloaded {downloaded}/{args.target}")
        except Exception as exc:
            print(f"  skip {pid}: {exc}")
        time.sleep(0.4)

    with open(manifest_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["file"])
        if manifest_path.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(rows)
    print(f"done: {downloaded} images in {out_dir}, manifest {manifest_path}")


if __name__ == "__main__":
    main()
