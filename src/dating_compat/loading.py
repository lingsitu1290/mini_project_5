"""JSONL loading, metadata reconciliation, and leakage checks.

Phase 0's job is to earn trust in the data before anything expensive touches
it. Every claim the dataset card makes (counts, label balance, <1% duplicates,
zero train/eval overlap) is re-derived here rather than assumed.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from .schema import PairRecord

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"


@dataclass
class LoadReport:
    """What the loader found, including what it rejected."""

    path: Path
    n_lines: int = 0
    n_valid: int = 0
    errors: list[tuple[int, str]] = field(default_factory=list)
    extra_fields: Counter = field(default_factory=Counter)

    @property
    def n_invalid(self) -> int:
        return len(self.errors)

    @property
    def ok(self) -> bool:
        return self.n_invalid == 0


def load_jsonl(path: Path) -> tuple[list[PairRecord], LoadReport]:
    """Parse and validate a JSONL file.

    Collects per-line errors instead of raising on the first one: a single
    malformed record should be reported as a data finding, not abort the run.
    """
    report = LoadReport(path=path)
    records: list[PairRecord] = []
    known = set(PairRecord.model_fields)

    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            report.n_lines += 1
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                report.errors.append((lineno, f"invalid JSON: {exc}"))
                continue
            if not isinstance(raw, dict):
                report.errors.append((lineno, f"expected object, got {type(raw).__name__}"))
                continue
            for k in raw:
                if k not in known:
                    report.extra_fields[k] += 1
            try:
                records.append(PairRecord(**raw))
            except ValidationError as exc:
                msg = "; ".join(
                    f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                    for e in exc.errors()
                )
                report.errors.append((lineno, msg))

    report.n_valid = len(records)
    return records, report


def load_metadata(path: Path) -> dict:
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

@dataclass
class MetadataCheck:
    field: str
    claimed: object
    observed: object

    @property
    def matches(self) -> bool:
        return self.claimed == self.observed


def reconcile_metadata(
    records: list[PairRecord], meta: dict
) -> list[MetadataCheck]:
    """Re-derive every count the metadata file claims.

    pair_type -> metadata key mapping is many-to-one: the metadata collapses
    complex_compatible/incompatible into `complex_pairs`, and the two
    llm_judged_* types into `llm_judged_pairs`.
    """
    pt = Counter(r.pair_type for r in records)
    labels = Counter(r.label for r in records)

    observed = {
        "total_pairs": len(records),
        "compatible_pairs": labels[1],
        "incompatible_pairs": labels[0],
        "dealbreaker_pairs": pt["dealbreaker"],
        "complex_pairs": pt["complex_compatible"] + pt["complex_incompatible"],
        "llm_judged_pairs": (
            pt["llm_judged_compatible"] + pt["llm_judged_incompatible"]
        ),
        "realistic_pairs": pt["curated_realistic"],
        "subtle_mismatch_pairs": pt["subtle_mismatch"],
    }

    checks = [
        MetadataCheck(k, meta[k], v)
        for k, v in observed.items()
        if k in meta
    ]
    claimed_cats = set(meta.get("categories_used", []))
    observed_cats = {r.category for r in records}
    checks.append(
        MetadataCheck("categories_used", sorted(claimed_cats), sorted(observed_cats))
    )
    return checks


@dataclass
class DuplicateReport:
    n_records: int
    n_exact_duplicate_records: int
    n_unordered_duplicate_records: int
    worst_examples: list[tuple[int, str, str]] = field(default_factory=list)
    # A pair whose two texts are identical is degenerate: cosine == 1.0 by
    # construction regardless of what the model learns.
    n_self_pairs: int = 0
    # Same texts appearing with BOTH labels -- direct label contradiction.
    n_conflicting_labels: int = 0
    conflicting_examples: list[tuple[str, str]] = field(default_factory=list)

    @property
    def exact_rate(self) -> float:
        return self.n_exact_duplicate_records / self.n_records if self.n_records else 0.0

    @property
    def unordered_rate(self) -> float:
        return (
            self.n_unordered_duplicate_records / self.n_records
            if self.n_records else 0.0
        )


def check_duplicates(records: list[PairRecord]) -> DuplicateReport:
    exact = Counter(r.exact_key() for r in records)
    unordered = Counter(r.unordered_key() for r in records)

    # Records beyond the first occurrence of each key.
    n_exact_dupes = sum(c - 1 for c in exact.values() if c > 1)
    n_unordered_dupes = sum(c - 1 for c in unordered.values() if c > 1)

    worst = [
        (c, k[0][:60], k[1][:60])
        for k, c in exact.most_common(5) if c > 1
    ]

    n_self = sum(1 for r in records if r.text_1.strip() == r.text_2.strip())

    # Label contradictions on identical (unordered) text pairs.
    by_key: dict[frozenset[str], set[int]] = {}
    for r in records:
        by_key.setdefault(r.unordered_key(), set()).add(r.label)
    conflicts = [k for k, labs in by_key.items() if len(labs) > 1]
    conflict_examples = [
        tuple(sorted(k))[:2] for k in conflicts[:5]
    ]

    return DuplicateReport(
        n_records=len(records),
        n_exact_duplicate_records=n_exact_dupes,
        n_unordered_duplicate_records=n_unordered_dupes,
        worst_examples=worst,
        n_self_pairs=n_self,
        n_conflicting_labels=len(conflicts),
        conflicting_examples=[(a, b) for a, b in conflict_examples],
    )


@dataclass
class OverlapReport:
    n_train: int
    n_eval: int
    n_exact_overlap: int
    n_unordered_overlap: int
    # Individual profile texts shared across splits. Not leakage of a *pair*,
    # but worth knowing: it bounds how novel the eval texts really are.
    n_shared_texts: int
    n_eval_texts: int
    examples: list[tuple[str, str]] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return self.n_exact_overlap == 0 and self.n_unordered_overlap == 0

    @property
    def shared_text_rate(self) -> float:
        return self.n_shared_texts / self.n_eval_texts if self.n_eval_texts else 0.0


def check_overlap(
    train: list[PairRecord], evalset: list[PairRecord]
) -> OverlapReport:
    """Verify the 'zero train/eval overlap' claim at pair and text level."""
    train_exact = {r.exact_key() for r in train}
    train_unord = {r.unordered_key() for r in train}

    exact_hits = [r for r in evalset if r.exact_key() in train_exact]
    unord_hits = [r for r in evalset if r.unordered_key() in train_unord]

    train_texts = {r.text_1.strip() for r in train} | {
        r.text_2.strip() for r in train
    }
    eval_texts = {r.text_1.strip() for r in evalset} | {
        r.text_2.strip() for r in evalset
    }
    shared = train_texts & eval_texts

    return OverlapReport(
        n_train=len(train),
        n_eval=len(evalset),
        n_exact_overlap=len(exact_hits),
        n_unordered_overlap=len(unord_hits),
        n_shared_texts=len(shared),
        n_eval_texts=len(eval_texts),
        examples=[(r.text_1[:55], r.text_2[:55]) for r in unord_hits[:5]],
    )


@dataclass
class CleaningReport:
    n_before: int
    n_after: int
    n_removed_leaked: int
    n_removed_duplicate: int
    leaked_pair_types: Counter = field(default_factory=Counter)

    @property
    def n_removed(self) -> int:
        return self.n_removed_leaked + self.n_removed_duplicate


def clean_training_set(
    train: list[PairRecord], evalset: list[PairRecord]
) -> tuple[list[PairRecord], CleaningReport]:
    """Remove eval leakage and internal duplicates from the TRAINING set only.

    Two problems, both found in the source data:

    1. Nine training pairs reappear in eval_pairs with text_1/text_2 swapped.
       Cosine similarity is symmetric, so a swapped pair is the same example --
       the dataset card's "zero train/eval overlap" claim holds only for
       ordered comparison. All nine are `dealbreaker`/label=0, i.e. the hardest
       pair type, so leaving them in would inflate precisely the number the
       project is meant to prove.

    2. The training file contains duplicate records. Since a split partitions
       records rather than distinct pairs, duplicates can straddle the
       train/validation boundary and leak again.

    eval_pairs is never modified: it is the benchmark, so contamination is
    removed from the training side instead.
    """
    eval_keys = {r.unordered_key() for r in evalset}
    report = CleaningReport(
        n_before=len(train), n_after=0, n_removed_leaked=0,
        n_removed_duplicate=0,
    )

    kept: list[PairRecord] = []
    seen: set[frozenset[str]] = set()
    for r in train:
        key = r.unordered_key()
        if key in eval_keys:
            report.n_removed_leaked += 1
            report.leaked_pair_types[f"{r.pair_type}/label={r.label}"] += 1
            continue
        if key in seen:
            report.n_removed_duplicate += 1
            continue
        seen.add(key)
        kept.append(r)

    report.n_after = len(kept)
    return kept, report


def load_all() -> dict:
    """Load both splits plus metadata, returning everything Phase 0 needs."""
    train, train_rep = load_jsonl(RAW_DIR / "dating_pairs.jsonl")
    evalset, eval_rep = load_jsonl(RAW_DIR / "eval_pairs.jsonl")
    return {
        "train": train,
        "eval": evalset,
        "train_report": train_rep,
        "eval_report": eval_rep,
        "train_meta": load_metadata(RAW_DIR / "dating_pairs_metadata.json"),
        "eval_meta": load_metadata(RAW_DIR / "eval_pairs_metadata.json"),
    }
