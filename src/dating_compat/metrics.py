"""Embedding and classification metrics.

This module is imported unchanged by Phase 2 (baseline) and Phase 4
(post-training). Any divergence between the two measurement paths would
invalidate every delta, so there is exactly one implementation.

On Cohen's d: it is reported together with the pooled standard deviation it
divides by. The project spec quotes a baseline of margin 0.0988 with
d 0.0147, which implies a pooled SD of 6.72 -- impossible for cosine
similarity, which is bounded in [-1, 1] where the largest attainable SD is
1.0. Printing the denominator makes that kind of error self-evident instead of
inheritable.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from .schema import PairRecord

DEFAULT_THRESHOLD = 0.5
# Cluster purity is underdefined in the spec (HDBSCAN vs DBSCAN, full space vs
# UMAP-reduced, and no pair representation given). Pinned here:
#   pair vector  = |e1 - e2| concatenated with e1 * e2
#   reduce       = UMAP -> 2D, fixed seed
#   cluster      = HDBSCAN
# A pair is a *relation* between two points, not a point, so it needs an
# explicit encoding before clustering means anything.
UMAP_SEED = 42
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
HDBSCAN_MIN_CLUSTER_SIZE = 25


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------

def encode_pairs(
    model, records: Sequence[PairRecord], *, strip_prefix: bool = False,
    batch_size: int = 128, show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode both sides of every pair, L2-normalized.

    strip_prefix drops the `boy:`/`girl:` markers. Those two tokens appear in
    every text, so they raise all cosine similarities by a constant-ish amount;
    the ablation measures how much of the margin is prefix artifact rather than
    compatibility signal.
    """
    get = (lambda r: (r.body_1, r.body_2)) if strip_prefix else (
        lambda r: (r.text_1, r.text_2)
    )
    left = [get(r)[0] for r in records]
    right = [get(r)[1] for r in records]
    e1 = model.encode(left, batch_size=batch_size, convert_to_numpy=True,
                      normalize_embeddings=True, show_progress_bar=show_progress)
    e2 = model.encode(right, batch_size=batch_size, convert_to_numpy=True,
                      normalize_embeddings=True, show_progress_bar=show_progress)
    return e1, e2


def cosine_similarities(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity. Inputs must already be normalized."""
    return np.sum(e1 * e2, axis=1)


# --------------------------------------------------------------------------
# Core metrics
# --------------------------------------------------------------------------

def cohens_d(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Cohen's d with pooled SD. Returns (d, pooled_sd).

    Sign convention: positive means group `a` (compatible) scores higher.
    """
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n1, n2 = len(a_arr), len(b_arr)
    if n1 < 2 or n2 < 2:
        return float("nan"), float("nan")
    s1, s2 = a_arr.var(ddof=1), b_arr.var(ddof=1)
    pooled = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if pooled == 0:
        return float("nan"), 0.0
    return float((a_arr.mean() - b_arr.mean()) / pooled), float(pooled)


@dataclass
class Metrics:
    n: int
    n_compatible: int
    n_incompatible: int

    compatible_mean_similarity: float
    incompatible_mean_similarity: float
    compatible_sd: float
    incompatible_sd: float

    margin: float
    effect_size: float
    pooled_sd: float          # printed so margin/d stay mutually checkable

    threshold: float
    false_positive_rate: float
    true_positive_rate: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float

    cluster_purity: float = float("nan")
    cluster_count: int = 0
    noise_fraction: float = float("nan")

    def to_json(self) -> dict:
        return {k: (None if isinstance(v, float) and math.isnan(v) else v)
                for k, v in asdict(self).items()}


def compute_metrics(
    sims: np.ndarray, labels: Sequence[int],
    threshold: float = DEFAULT_THRESHOLD,
) -> Metrics:
    from sklearn.metrics import roc_auc_score

    sims = np.asarray(sims, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = sims[y == 1], sims[y == 0]

    d, pooled = cohens_d(pos, neg)
    pred = (sims >= threshold).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    try:
        auc = float(roc_auc_score(y, sims)) if len(set(y.tolist())) > 1 else float("nan")
    except ValueError:
        auc = float("nan")

    return Metrics(
        n=len(sims),
        n_compatible=int((y == 1).sum()),
        n_incompatible=int((y == 0).sum()),
        compatible_mean_similarity=float(pos.mean()) if len(pos) else float("nan"),
        incompatible_mean_similarity=float(neg.mean()) if len(neg) else float("nan"),
        compatible_sd=float(pos.std(ddof=1)) if len(pos) > 1 else float("nan"),
        incompatible_sd=float(neg.std(ddof=1)) if len(neg) > 1 else float("nan"),
        margin=float(pos.mean() - neg.mean()) if len(pos) and len(neg) else float("nan"),
        effect_size=d,
        pooled_sd=pooled,
        threshold=threshold,
        false_positive_rate=fp / (fp + tn) if (fp + tn) else 0.0,
        true_positive_rate=recall,
        accuracy=(tp + tn) / len(y) if len(y) else 0.0,
        precision=precision,
        recall=recall,
        f1=(2 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0),
        auc_roc=auc,
    )


# --------------------------------------------------------------------------
# Cluster purity
# --------------------------------------------------------------------------

def pair_vectors(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Encode each pair as [|e1 - e2| ; e1 * e2].

    Absolute difference captures disagreement, the elementwise product
    captures shared direction. Both are symmetric in (e1, e2), which matters
    because the pair itself is unordered.
    """
    return np.hstack([np.abs(e1 - e2), e1 * e2])


def cluster_purity(
    e1: np.ndarray, e2: np.ndarray, labels: Sequence[int],
) -> tuple[float, int, float, np.ndarray]:
    """UMAP -> 2D, HDBSCAN, then majority-label purity.

    Returns (purity, n_clusters, noise_fraction, embedding_2d).
    Noise points are excluded from the purity numerator and denominator but
    their share is reported, since a run that calls 90% of points noise has a
    meaningless purity figure.
    """
    import umap
    from hdbscan import HDBSCAN

    y = np.asarray(labels, dtype=int)
    X = pair_vectors(e1, e2)

    reducer = umap.UMAP(
        n_components=2, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST,
        random_state=UMAP_SEED, metric="euclidean",
    )
    xy = reducer.fit_transform(X)

    clusterer = HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE)
    assign = clusterer.fit_predict(xy)

    clustered = assign >= 0
    noise_fraction = float((~clustered).mean())
    if clustered.sum() == 0:
        return float("nan"), 0, noise_fraction, xy

    total = 0
    correct = 0
    for c in set(assign[clustered].tolist()):
        mask = assign == c
        counts = np.bincount(y[mask], minlength=2)
        correct += int(counts.max())
        total += int(mask.sum())
    purity = correct / total if total else float("nan")
    return purity, len(set(assign[clustered].tolist())), noise_fraction, xy


# --------------------------------------------------------------------------
# Breakdowns
# --------------------------------------------------------------------------

def breakdown(
    records: Sequence[PairRecord], sims: np.ndarray, attr: str,
    threshold: float = DEFAULT_THRESHOLD, min_n: int = 30,
) -> dict[str, dict]:
    """Metrics grouped by a record attribute (category, pair_type, ...).

    Groups with a single label class get FPR/accuracy but `effect_size: None`
    -- Cohen's d needs both groups, and e.g. `dealbreakers` is ~100%
    incompatible, so there is no compatible group to compare against. Groups
    below `min_n` are reported with a flag rather than silently included.
    """
    buckets: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        buckets.setdefault(getattr(r, attr), []).append(i)

    out: dict[str, dict] = {}
    for key, idx in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        s = sims[idx]
        y = np.array([records[i].label for i in idx])
        m = compute_metrics(s, y, threshold)
        out[key] = {
            "n": len(idx),
            "n_compatible": int((y == 1).sum()),
            "n_incompatible": int((y == 0).sum()),
            "single_class": bool(len(set(y.tolist())) == 1),
            "underpowered": bool(len(idx) < min_n),
            "margin": None if math.isnan(m.margin) else m.margin,
            "effect_size": None if math.isnan(m.effect_size) else m.effect_size,
            "false_positive_rate": m.false_positive_rate,
            "accuracy": m.accuracy,
            "auc_roc": None if math.isnan(m.auc_roc) else m.auc_roc,
            "mean_similarity": float(s.mean()),
        }
    return out


def spec_targets() -> dict[str, tuple[float, str]]:
    """(target, direction) per metric, from the project spec's Success table."""
    return {
        "margin": (0.10, ">="),
        "effect_size": (0.50, ">="),
        "false_positive_rate": (0.10, "<="),
        "cluster_purity": (0.70, ">="),
        "accuracy": (0.90, ">="),
        "precision": (0.90, ">="),
        "recall": (0.90, ">="),
        "f1": (0.90, ">="),
        "auc_roc": (0.90, ">="),
    }


def check_targets(m: Metrics) -> list[tuple[str, float, float, str, bool]]:
    rows = []
    md = m.to_json()
    for name, (target, direction) in spec_targets().items():
        value = md.get(name)
        if value is None:
            rows.append((name, float("nan"), target, direction, False))
            continue
        ok = value >= target if direction == ">=" else value <= target
        rows.append((name, value, target, direction, ok))
    return rows
