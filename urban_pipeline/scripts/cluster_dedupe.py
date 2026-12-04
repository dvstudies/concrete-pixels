"""Deduplicate scored images by description similarity (deterministic, numpy only).

Clusters images whose `description` is similar (TF-IDF cosine >= threshold) into
groups of at most `max_cluster`, then keeps the highest-scored image per cluster.
Writes a deduped scored CSV (same schema as input) plus an optional review CSV
listing each cluster and which member was kept.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STOPWORDS = {"the", "a", "an", "this", "that", "of", "in", "on", "at", "is", "are",
             "to", "for", "and", "or", "with", "by", "as", "be", "it", "its"}


def _normalize(text: str) -> str:
    import re
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " ".join(w for w in text.split() if w and w not in STOPWORDS)


def _tfidf(texts: list[str]) -> np.ndarray:
    toks = [t.split() for t in texts]
    vocab: dict[str, int] = {}
    for tl in toks:
        for w in set(tl):
            vocab.setdefault(w, len(vocab))
    n, v = len(texts), len(vocab)
    if v == 0:
        return np.zeros((n, 1))
    df = np.zeros(v)
    rows = []
    for tl in toks:
        counts: dict[int, int] = {}
        for w in tl:
            counts[vocab[w]] = counts.get(vocab[w], 0) + 1
        rows.append(counts)
        for w in set(tl):
            df[vocab[w]] += 1
    idf = np.log((1 + n) / (1 + df)) + 1.0
    mat = np.zeros((n, v))
    for i, counts in enumerate(rows):
        for idx, c in counts.items():
            mat[i, idx] = c * idf[idx]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _cluster(sim: np.ndarray, threshold: float, max_cluster: int) -> list[list[int]]:
    """Greedy: repeatedly seed a cluster from the most-connected unused node."""
    n = sim.shape[0]
    used = [False] * n
    clusters = []
    order = sorted(range(n), key=lambda i: -float((sim[i] >= threshold).sum()))
    for seed in order:
        if used[seed]:
            continue
        members = [seed]
        used[seed] = True
        neighbors = sorted(
            (j for j in range(n) if not used[j] and sim[seed, j] >= threshold),
            key=lambda j: -float(sim[seed, j]),
        )
        for j in neighbors:
            if len(members) >= max_cluster:
                break
            members.append(j)
            used[j] = True
        clusters.append(members)
    return clusters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-csv", required=True)
    parser.add_argument("--score-column", default="image_interest")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--review-csv", default=None)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--max-cluster", type=int, default=4)
    args = parser.parse_args()

    df = pd.read_csv(args.scored_csv)
    recs, raw = [], []
    for value in df[args.score_column]:
        try:
            rec = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(rec, dict) and not rec.get("error"):
            recs.append(rec)
            raw.append(value)
    if not recs:
        raise SystemExit("no valid scored images")

    texts = [_normalize(r.get("description") or r.get("reason") or "") for r in recs]
    mat = _tfidf(texts)
    sim = mat @ mat.T
    clusters = _cluster(sim, args.threshold, args.max_cluster)

    kept_idx = []
    review_lines = []
    for ci, members in enumerate(clusters):
        winner = max(members, key=lambda i: float(recs[i].get("score", 0)))
        kept_idx.append(winner)
        if len(members) > 1:
            review_lines.append(
                {
                    "cluster": ci,
                    "kept": recs[winner].get("image_name", ""),
                    "kept_score": recs[winner].get("score"),
                    "discarded": [recs[m].get("image_name", "") for m in members if m != winner],
                }
            )

    out = pd.DataFrame({args.score_column: [raw[i] for i in sorted(kept_idx)]})
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    if args.review_csv:
        pd.DataFrame({"cluster_json": [json.dumps(x, ensure_ascii=False) for x in review_lines]}).to_csv(
            args.review_csv, index=False
        )
    print(
        f"{len(recs)} images -> {len(clusters)} clusters -> kept {len(kept_idx)} "
        f"(removed {len(recs) - len(kept_idx)} near-duplicates) -> {args.output_csv}"
    )


if __name__ == "__main__":
    main()
