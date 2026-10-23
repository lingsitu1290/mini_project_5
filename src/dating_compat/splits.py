"""Stratified train/validation split carved out of the training file.

Why this exists: the dataset ships train + eval only, but the project needs a
third split. The spec says to "monitor validation metrics to detect
overfitting" and its iteration loop says to raise epochs when the effect size
on eval_pairs falls short -- that is hyperparameter selection against the test
set, which contradicts the same spec's "never train on the evaluation set".

Resolution: tune on this validation split, and treat eval_pairs as touched
once per logged iteration so the final number stays honest.

Stratification is on (label, pair_type) jointly. Label alone is not enough:
pair_types differ sharply in difficulty (a `dealbreaker` and a `compatible`
pair are not interchangeable negatives/positives), so a split that is balanced
on label but skewed on pair_type would make validation and eval measure
different things.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .loading import DATA_DIR
from .schema import PairRecord

SPLIT_DIR = DATA_DIR / "splits"
DEFAULT_VAL_FRACTION = 0.10
DEFAULT_SEED = 42
# Strata smaller than this cannot be split meaningfully; they stay wholly in
# train so validation never contains a stratum represented by 1-2 examples.
MIN_STRATUM_FOR_SPLIT = 10


@dataclass
class SplitManifest:
    seed: int
    val_fraction: float
    n_total: int
    n_train: int
    n_val: int
    strata: dict[str, dict[str, int]] = field(default_factory=dict)
    unsplit_strata: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "seed": self.seed,
            "val_fraction": self.val_fraction,
            "n_total": self.n_total,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "strata": self.strata,
            "unsplit_strata_kept_in_train": self.unsplit_strata,
        }


def stratified_split(
    records: list[PairRecord],
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> tuple[list[PairRecord], list[PairRecord], SplitManifest]:
    """Split `records` into (train, val) stratified on (label, pair_type)."""
    groups: dict[tuple[int, str], list[PairRecord]] = defaultdict(list)
    for r in records:
        groups[r.stratum()].append(r)

    rng = random.Random(seed)
    train: list[PairRecord] = []
    val: list[PairRecord] = []
    manifest = SplitManifest(
        seed=seed, val_fraction=val_fraction, n_total=len(records),
        n_train=0, n_val=0,
    )

    for stratum in sorted(groups, key=lambda s: (s[0], s[1])):
        items = groups[stratum][:]
        rng.shuffle(items)
        key = f"label={stratum[0]}|{stratum[1]}"

        if len(items) < MIN_STRATUM_FOR_SPLIT:
            train.extend(items)
            manifest.unsplit_strata.append(key)
            manifest.strata[key] = {"total": len(items), "train": len(items), "val": 0}
            continue

        n_val = max(1, round(len(items) * val_fraction))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
        manifest.strata[key] = {
            "total": len(items), "train": len(items) - n_val, "val": n_val,
        }

    rng.shuffle(train)
    rng.shuffle(val)
    manifest.n_train = len(train)
    manifest.n_val = len(val)
    return train, val, manifest


def write_jsonl(records: list[PairRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")


def save_split(
    train: list[PairRecord], val: list[PairRecord], manifest: SplitManifest,
    out_dir: Path = SPLIT_DIR,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / "train_split.jsonl",
        "val": out_dir / "val_split.jsonl",
        "manifest": out_dir / "split_manifest.json",
    }
    write_jsonl(train, paths["train"])
    write_jsonl(val, paths["val"])
    paths["manifest"].write_text(json.dumps(manifest.to_json(), indent=2))
    return paths


def verify_split(
    train: list[PairRecord], val: list[PairRecord], original: list[PairRecord]
) -> dict[str, object]:
    """Post-conditions the split must satisfy.

    A silently wrong split would corrupt every downstream number, so these are
    asserted rather than eyeballed.
    """
    train_keys = {r.exact_key() for r in train}
    val_keys = {r.exact_key() for r in val}

    def balance(rs: list[PairRecord]) -> float:
        return sum(r.label for r in rs) / len(rs) if rs else 0.0

    # Compare pair_type distributions between the two halves.
    def dist(rs: list[PairRecord]) -> dict[str, float]:
        c = Counter(r.pair_type for r in rs)
        n = len(rs) or 1
        return {k: v / n for k, v in c.items()}

    td, vd = dist(train), dist(val)
    max_drift = max(
        (abs(td.get(k, 0.0) - vd.get(k, 0.0)) for k in set(td) | set(vd)),
        default=0.0,
    )

    return {
        "counts_sum_to_original": len(train) + len(val) == len(original),
        "no_leakage_between_train_and_val": len(train_keys & val_keys) == 0,
        "train_label_balance": balance(train),
        "val_label_balance": balance(val),
        "label_balance_drift": abs(balance(train) - balance(val)),
        "max_pair_type_drift": max_drift,
        "val_pair_types_present": len(vd),
        "train_pair_types_present": len(td),
    }


def load_split(out_dir: Path = SPLIT_DIR) -> tuple[list[PairRecord], list[PairRecord]]:
    """Reload a saved split so every later phase uses identical data."""
    from .loading import load_jsonl

    train, _ = load_jsonl(out_dir / "train_split.jsonl")
    val, _ = load_jsonl(out_dir / "val_split.jsonl")
    return train, val
