# Street-View Imagery Attribution

ConcretePixels fetches street-view photographs from KartaView by identifier; four 2016 KartaView photos (`7050715`, `7051510`, `7383015`, `7383234`) whose legacy `storage1` origin shard currently returns HTTP 500 are archived in `dataset/fallback_images/` under CC BY-SA 4.0 (Grab and KartaView contributors) so clean checkouts remain 100% reproducible. Every
photograph used in the benchmark and chapter figures is referenced by its
public source identifier in [`image_attribution.csv`](image_attribution.csv).

## KartaView Imagery (84 Unique Photographs Across 100 Ranked Slots)

- **Source:** KartaView (formerly OpenStreetCam), <https://kartaview.org/>
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
- **Required Credit:** Imagery provided by **Grab and KartaView contributors**,
  licensed under CC BY-SA 4.0. See KartaView Terms of Service at
  <https://kartaview.org/terms>.
- **Corpus Composition:** The 100 tournament-ranked slots in `images.txt`
  reference **84 byte-distinct KartaView photographs** (13 photographs appear
  under more than one district query seed, accounting for 16 duplicate slots;
  `canonical_rank` in `image_attribution.csv` links each duplicate slot to its
  first occurrence, matching the 84 unique KartaView photographs reported in
  Section 5 of the chapter).
- **Per-Image Metadata:** Every row in `image_attribution.csv` records the
  `rank`, `staged_filename`, `source_filename`, `kartaview_photo_id`,
  `sequence_id`, GPS `lat`/`lng`, `shot_date`, `sha256`, `canonical_rank`,
  `source_url`, and `license`.

## Mapillary Imagery (Chapter Figure 10.1 Only)

- **Scene:** Weinbergfussweg ramp, Zürich (outside the 84-image KartaView
  evaluation corpus; used in Figure 10.1 and Section 8).
- **Image ID:** `833803290559708`
- **Contributor & Date:** Mapillary user `sattler`, 20 March 2014
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)

## Obtaining and Staging the Images

Use [`fetch_and_stage_images.py`](fetch_and_stage_images.py):

```bash
# Option A: Stage from an existing local folder of KartaView Zurich images
python3 dataset/fetch_and_stage_images.py \
  --from-dir /path/to/images_zurich \
  --out-dir benchmark_runner/images

# Option B: Download the 84 unique KartaView photos directly via the public KartaView API
python3 dataset/fetch_and_stage_images.py \
  --download \
  --out-dir benchmark_runner/images \
  --verify-sha256
```
