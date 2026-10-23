"""Five-dimension data quality evaluator.

Scoring scheme: 5 dimensions x 20 points = 100, gate at >= 60 overall and
>= 12 per dimension. This follows the spec's Step 1 verification table.

(The spec also describes a second, incompatible scheme -- each dimension on
0-100 with thresholds 80/60/50/50, then averaged. That would require Data
Quality to hit 80% where the 5x20 table only asks for 60%. The 5x20 scheme is
used here because it is the one tied to the >= 60/100 gate and sums cleanly.)

Every sub-score states what it measures and how it degrades, so a number can
be argued with rather than just accepted.
"""
from __future__ import annotations

import importlib.util
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .explore import TOKEN_RE, length_by_label, text_stats, tokenize
from .schema import PairRecord


# --------------------------------------------------------------------------
# Scoring primitives
# --------------------------------------------------------------------------

@dataclass
class SubScore:
    name: str
    points: float
    max_points: float
    detail: str

    @property
    def fraction(self) -> float:
        return self.points / self.max_points if self.max_points else 0.0


@dataclass
class DimensionScore:
    name: str
    subs: list[SubScore] = field(default_factory=list)
    max_points: float = 20.0

    @property
    def points(self) -> float:
        return sum(s.points for s in self.subs)

    @property
    def passed(self) -> bool:
        return self.points >= 12.0

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "points": round(self.points, 2),
            "max_points": self.max_points,
            "passed": self.passed,
            "sub_scores": [
                {"name": s.name, "points": round(s.points, 2),
                 "max": s.max_points, "detail": s.detail}
                for s in self.subs
            ],
        }


@dataclass
class QualityReport:
    dimensions: list[DimensionScore] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def overall(self) -> float:
        return sum(d.points for d in self.dimensions)

    @property
    def passed(self) -> bool:
        return self.overall >= 60.0 and all(d.passed for d in self.dimensions)

    def to_json(self) -> dict:
        return {
            "overall_score": round(self.overall, 2),
            "max_score": 100.0,
            "gate": 60.0,
            "passed": self.passed,
            "per_dimension_gate": 12.0,
            "dimensions": [d.to_json() for d in self.dimensions],
            "notes": self.notes,
        }


def _ramp(value: float, best: float, worst: float, points: float) -> float:
    """Linear score: full `points` at `best`, zero at `worst`."""
    if best == worst:
        return points if value == best else 0.0
    frac = (value - worst) / (best - worst)
    return max(0.0, min(1.0, frac)) * points


def _band(value: float, lo: float, hi: float, soft_lo: float, soft_hi: float,
          points: float) -> float:
    """Full points inside [lo, hi], tapering to zero at soft bounds."""
    if lo <= value <= hi:
        return points
    if value < lo:
        return _ramp(value, lo, soft_lo, points)
    return _ramp(value, hi, soft_hi, points)


def _normalized_entropy(counts: Counter) -> float:
    """Shannon entropy / log(k) -- 1.0 means perfectly uniform."""
    total = sum(counts.values())
    k = len(counts)
    if total == 0 or k <= 1:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts.values() if c)
    return h / math.log(k)


# --------------------------------------------------------------------------
# Dimension 1 -- Data Quality
# --------------------------------------------------------------------------

def score_data_quality(
    records: Sequence[PairRecord], n_invalid: int, n_lines: int,
    exact_dupe_rate: float, n_conflicts: int, n_self_pairs: int,
) -> DimensionScore:
    d = DimensionScore("Data Quality")
    n = len(records)

    invalid_rate = n_invalid / n_lines if n_lines else 1.0
    d.subs.append(SubScore(
        "schema validity", _ramp(1 - invalid_rate, 1.0, 0.95, 5.0), 5.0,
        f"{n_invalid}/{n_lines} records failed validation ({invalid_rate:.3%})",
    ))

    d.subs.append(SubScore(
        "duplicate rate", _ramp(exact_dupe_rate, 0.0, 0.05, 5.0), 5.0,
        f"{exact_dupe_rate:.2%} exact duplicates (full marks at 0%, zero at 5%)",
    ))

    balance = sum(r.label for r in records) / n if n else 0.0
    d.subs.append(SubScore(
        "label balance", _band(balance, 0.45, 0.55, 0.40, 0.60, 5.0), 5.0,
        f"{balance:.1%} compatible (full marks 45-55%, zero outside 40-60%)",
    ))

    prefix_ok = sum(
        1 for r in records if r.gender_1 is not None and r.gender_2 is not None
    )
    consistency = prefix_ok / n if n else 0.0
    penalty = 0.0
    if n_conflicts:
        penalty += 2.5
    if n_self_pairs:
        penalty += 1.0
    d.subs.append(SubScore(
        "format consistency",
        max(0.0, _ramp(consistency, 1.0, 0.9, 5.0) - penalty), 5.0,
        f"{consistency:.1%} well-formed prefixes; {n_conflicts} label "
        f"contradictions; {n_self_pairs} self-pairs",
    ))
    return d


# --------------------------------------------------------------------------
# Dimension 2 -- Diversity
# --------------------------------------------------------------------------

def score_diversity(records: Sequence[PairRecord]) -> DimensionScore:
    d = DimensionScore("Diversity")
    ts = text_stats(records)

    d.subs.append(SubScore(
        "vocabulary size", _ramp(ts.unique_tokens, 1500, 200, 5.0), 5.0,
        f"{ts.unique_tokens:,} unique tokens over {ts.total_tokens:,} "
        f"(full marks at 1,500+)",
    ))

    cat_counts = Counter(r.category for r in records)
    cat_h = _normalized_entropy(cat_counts)
    d.subs.append(SubScore(
        "category distribution", _ramp(cat_h, 0.90, 0.40, 5.0), 5.0,
        f"{len(cat_counts)} categories, normalized entropy {cat_h:.3f}",
    ))

    # The raw subcategory count is inflated: LLM-judged pairs store the
    # generator's internal score there as `score_N`, and complex pairs store
    # generated compound names. Count only genuine preference areas.
    sub_counts = Counter(r.subcategory for r in records)
    real_subs = {
        s for s in sub_counts
        if not SCORE_SUBCAT_RE.match(s) and "_and_" not in s and "_vs_" not in s
    }
    d.subs.append(SubScore(
        "subcategory coverage", _ramp(len(real_subs), 23, 5, 5.0), 5.0,
        f"{len(real_subs)} genuine preference areas of {len(sub_counts)} raw "
        f"subcategory values (rest are score_N / compound labels); "
        f"card claims 23+",
    ))

    pt_counts = Counter(r.pair_type for r in records)
    pt_h = _normalized_entropy(pt_counts)
    d.subs.append(SubScore(
        "pair type coverage",
        _ramp(len(pt_counts), 9, 2, 2.5) + _ramp(pt_h, 0.85, 0.3, 2.5), 5.0,
        f"{len(pt_counts)}/9 pair types, normalized entropy {pt_h:.3f}",
    ))
    return d


# --------------------------------------------------------------------------
# Dimension 3 -- Bias Detection (higher score == less bias)
# --------------------------------------------------------------------------

def token_label_leakage(
    records: Sequence[PairRecord], min_count: int = 30
) -> tuple[float, list[tuple[str, int, float]]]:
    """Strongest single-token predictor of the label.

    Directly tests the spec's concern: "If 80% of incompatible pairs mention
    smoking, the model learns smoking = incompatible rather than learning
    general incompatibility patterns."

    Returns the maximum absolute deviation of P(label=1 | token) from the base
    rate, plus the worst offenders.
    """
    base = sum(r.label for r in records) / len(records) if records else 0.0
    tok_total: Counter = Counter()
    tok_pos: Counter = Counter()
    for r in records:
        toks = set(tokenize(r.body_1)) | set(tokenize(r.body_2))
        for t in toks:
            tok_total[t] += 1
            if r.label == 1:
                tok_pos[t] += 1

    offenders: list[tuple[str, int, float]] = []
    for t, c in tok_total.items():
        if c < min_count:
            continue
        p = tok_pos[t] / c
        offenders.append((t, c, p))

    offenders.sort(key=lambda x: -abs(x[2] - base))
    worst = max((abs(p - base) for _, _, p in offenders), default=0.0)
    return worst, offenders[:12]


def score_bias(records: Sequence[PairRecord]) -> tuple[DimensionScore, dict]:
    d = DimensionScore("Bias Detection")
    n = len(records)
    base = sum(r.label for r in records) / n if n else 0.0
    extra: dict = {}

    # -- gender / label independence
    by_order: dict[str, list[int]] = {"boy": [], "girl": []}
    for r in records:
        if r.gender_1 in by_order:
            by_order[r.gender_1].append(r.label)
    rates = {
        k: (sum(v) / len(v) if v else 0.0) for k, v in by_order.items()
    }
    gender_gap = abs(rates.get("boy", 0.0) - rates.get("girl", 0.0))
    extra["gender_label_rates"] = rates
    extra["gender_gap"] = gender_gap
    d.subs.append(SubScore(
        "gender/label independence", _ramp(gender_gap, 0.0, 0.10, 5.0), 5.0,
        f"P(compatible) boy-first {rates.get('boy', 0):.3f} vs girl-first "
        f"{rates.get('girl', 0):.3f}, gap {gender_gap:.4f}",
    ))

    # -- length / label independence
    lens = length_by_label(records)
    pooled = sum(
        len(r.body_1.split()) + len(r.body_2.split()) for r in records
    ) / n if n else 1.0
    length_gap = abs(lens[1] - lens[0]) / pooled if pooled else 0.0
    extra["mean_words_by_label"] = lens
    extra["length_gap_relative"] = length_gap
    d.subs.append(SubScore(
        "length/label independence", _ramp(length_gap, 0.0, 0.25, 5.0), 5.0,
        f"mean words: compatible {lens[1]:.1f} vs incompatible {lens[0]:.1f} "
        f"({length_gap:.1%} of pooled mean)",
    ))

    # -- category label skew
    cat_groups: dict[str, list[int]] = {}
    for r in records:
        cat_groups.setdefault(r.category, []).append(r.label)
    skews = {
        c: abs(sum(v) / len(v) - base) for c, v in cat_groups.items()
        if len(v) >= 30
    }
    mean_skew = sum(skews.values()) / len(skews) if skews else 0.0
    extra["category_label_skew"] = skews
    d.subs.append(SubScore(
        "category/label balance", _ramp(mean_skew, 0.0, 0.35, 5.0), 5.0,
        f"mean |P(compatible|category) - base| = {mean_skew:.3f} across "
        f"{len(skews)} categories",
    ))

    # -- how far pair_type alone determines the label
    pt_groups: dict[str, list[int]] = {}
    for r in records:
        pt_groups.setdefault(r.pair_type, []).append(r.label)
    pt_rates = {
        k: {"n": len(v), "p_compatible": sum(v) / len(v)}
        for k, v in sorted(pt_groups.items(), key=lambda kv: -len(kv[1]))
    }
    deterministic = sum(
        v["n"] for v in pt_rates.values()
        if v["p_compatible"] <= 0.02 or v["p_compatible"] >= 0.98
    )
    extra["pair_type_label_rates"] = pt_rates
    extra["pair_type_deterministic_fraction"] = (
        deterministic / n if n else 0.0
    )

    # -- vocabulary leakage
    worst, offenders = token_label_leakage(records)
    extra["vocab_leakage_max"] = worst
    extra["vocab_leakage_top"] = offenders
    extra["base_rate"] = base
    d.subs.append(SubScore(
        "vocabulary leakage", _ramp(worst, 0.10, 0.50, 5.0), 5.0,
        f"strongest single token deviates {worst:.3f} from base rate "
        f"{base:.3f} (full marks at <=0.10)",
    ))
    return d, extra


# --------------------------------------------------------------------------
# Dimension 4 -- Linguistic Quality
# --------------------------------------------------------------------------

def score_linguistic(records: Sequence[PairRecord]) -> tuple[DimensionScore, dict]:
    import textstat

    d = DimensionScore("Linguistic Quality")
    extra: dict = {}
    bodies = [b for r in records for b in (r.body_1, r.body_2)]
    ts = text_stats(records)

    # Flesch must be computed PER TEXT and averaged. Concatenating thousands
    # of statements into one string gives textstat a single ~36k-word
    # "sentence" (these profiles carry no terminal punctuation), and the
    # words-per-sentence term then dominates to produce a nonsense score
    # around -179. Adding a period per text makes each one its own sentence.
    per_text = [
        textstat.flesch_reading_ease(b if b.rstrip().endswith((".", "!", "?"))
                                     else b.rstrip() + ".")
        for b in bodies[:4000]
    ]
    flesch = sum(per_text) / len(per_text) if per_text else 0.0
    extra["flesch_reading_ease"] = flesch
    extra["flesch_per_text_n"] = len(per_text)
    d.subs.append(SubScore(
        "readability", _band(flesch, 60.0, 95.0, 20.0, 110.0, 5.0), 5.0,
        f"Flesch reading ease {flesch:.1f} (full marks 60-95: plain, "
        f"conversational English)",
    ))

    d.subs.append(SubScore(
        "length distribution",
        _band(ts.mean_words, 6.0, 25.0, 2.0, 45.0, 5.0), 5.0,
        f"mean {ts.mean_words:.1f} words/text (median {ts.median_words:.0f}, "
        f"range {ts.min_words}-{ts.max_words})",
    ))

    # trigram repetition across the corpus
    tri: Counter = Counter()
    for b in bodies:
        w = tokenize(b)
        for i in range(len(w) - 2):
            tri[" ".join(w[i:i + 3])] += 1
    total_tri = sum(tri.values()) or 1
    repeated = sum(c for c in tri.values() if c > 1)
    rep_rate = repeated / total_tri
    extra["trigram_repetition_rate"] = rep_rate
    extra["distinct_trigrams"] = len(tri)
    d.subs.append(SubScore(
        "repetition", _ramp(rep_rate, 0.30, 0.95, 5.0), 5.0,
        f"{rep_rate:.1%} of trigram tokens are repeats across the corpus "
        f"({len(tri):,} distinct)",
    ))

    # template reuse: share of texts starting with the same 3 words
    openings = Counter(" ".join(b.split()[:3]).lower() for b in bodies)
    top_share = (
        sum(c for _, c in openings.most_common(10)) / len(bodies)
        if bodies else 0.0
    )
    extra["top10_opening_share"] = top_share
    extra["unique_text_rate"] = ts.unique_text_rate
    d.subs.append(SubScore(
        "naturalness (template reuse)",
        _ramp(top_share, 0.15, 0.80, 2.5) + _ramp(ts.unique_text_rate, 0.95, 0.5, 2.5),
        5.0,
        f"top-10 openings cover {top_share:.1%} of texts; "
        f"{ts.unique_text_rate:.1%} of texts are unique",
    ))
    return d, extra


# --------------------------------------------------------------------------
# Dimension 5 -- Real-life Matching
# --------------------------------------------------------------------------

def load_generator(path: Path):
    """Import the dataset's own generator script, if shipped alongside.

    The HF repo includes generate_dating_pairs.py, which means the labelling
    rule is available rather than needing to be inferred. Replicating it on the
    published pairs is the most direct possible test of label realism.
    """
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("gen_dating_pairs", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gen_dating_pairs"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        return None
    return mod


SCORE_SUBCAT_RE = re.compile(r"^score_(\d+)$")

# The generator's rule assigns scores by branch, and the bands overlap:
#   moderate_compatibility -> 5-7, compatible
#   mild_compatibility     -> 5-6, compatible   (via random.random() < 0.45)
#   weak_alignment         -> 3-5, incompatible (the other 55%)
# So a score of 5 is reachable from both a compatible and an incompatible
# branch, making score-5 pairs genuinely ambiguous by construction.
AMBIGUOUS_SCORES = {5}


def score_band_ambiguity(records: Sequence[PairRecord]) -> dict:
    """Label noise implied by the generator's own overlapping score bands.

    The `subcategory` field of LLM-judged pairs stores the generator's
    internal compatibility score as `score_N`, and the label is `N >= 6`.
    Because the rule's branches emit overlapping score ranges -- and one
    branch picks its label with `random.random() < 0.45` -- pairs landing in
    the overlap carry labels that no model can recover.

    This replaces trying to re-execute the rule: the stored score is a direct
    record of what the rule decided, with none of the re-derivation error.
    """
    by_score: dict[int, list[int]] = {}
    for r in records:
        m = SCORE_SUBCAT_RE.match(r.subcategory)
        if m:
            by_score.setdefault(int(m.group(1)), []).append(r.label)

    bands = {
        s: {
            "n": len(labs),
            "p_compatible": sum(labs) / len(labs),
        }
        for s, labs in sorted(by_score.items())
    }
    n_scored = sum(b["n"] for b in bands.values())
    n_ambig = sum(b["n"] for s, b in bands.items() if s in AMBIGUOUS_SCORES)
    return {
        "n_scored_pairs": n_scored,
        "bands": bands,
        "n_ambiguous": n_ambig,
        "ambiguous_fraction_of_corpus": n_ambig / len(records) if records else 0.0,
        "ambiguous_fraction_of_scored": n_ambig / n_scored if n_scored else 0.0,
    }


def replicate_labels(
    records: Sequence[PairRecord], generator_module
) -> dict:
    """Re-run the generator's own judge, restricted to the pairs it labelled.

    Scope matters: `simulate_compatibility_analysis` is only used for the
    `llm_judged_*` pair types. Every other pair type has its label assigned
    directly by the method that constructs it, so replicating the judge across
    the whole corpus would measure nothing (an earlier version of this check
    did exactly that and reported a meaningless 94% "coin-flip" rate).
    """
    if generator_module is None:
        return {"available": False}

    judged = [r for r in records if r.pair_type.startswith("llm_judged")]
    if not judged:
        return {"available": True, "n_judged_pairs": 0}

    judge = generator_module.LLMJudge()
    agree = 0
    checked = 0
    for r in judged:
        p1 = judge.extract_preferences(r.body_1)
        p2 = judge.extract_preferences(r.body_2)
        if not p1 or not p2:
            continue
        checked += 1
        judgment = judge.judge_compatibility(r.text_1, r.text_2)
        if int(judgment.is_compatible) == r.label:
            agree += 1

    return {
        "available": True,
        "n_judged_pairs": len(judged),
        "checked": checked,
        "agreement": agree / checked if checked else 0.0,
    }


def score_real_life(
    records: Sequence[PairRecord], generator_module
) -> tuple[DimensionScore, dict]:
    d = DimensionScore("Real-life Matching")
    extra: dict = {}

    rep = replicate_labels(records, generator_module)
    extra["label_rule_replication"] = rep
    amb = score_band_ambiguity(records)
    extra["score_band_ambiguity"] = amb

    if rep.get("available") and rep.get("checked"):
        agreement = rep["agreement"]
        d.subs.append(SubScore(
            "label rule consistency", _ramp(agreement, 0.95, 0.50, 8.0), 8.0,
            f"re-running the generator's judge on its own {rep['checked']:,} "
            f"LLM-judged pairs reproduces {agreement:.1%} of stored labels",
        ))
        frac = amb["ambiguous_fraction_of_corpus"]
        d.subs.append(SubScore(
            "label determinacy", _ramp(frac, 0.02, 0.25, 4.0), 4.0,
            f"{amb['n_ambiguous']:,} pairs ({frac:.1%} of corpus) sit in the "
            f"score-5 band reachable from both a compatible and an "
            f"incompatible branch",
        ))
    else:
        # No generator available: award the midpoint rather than inventing a
        # measurement, and say so.
        d.subs.append(SubScore(
            "label rule consistency", 4.0, 8.0,
            "generator script unavailable -- not measured, midpoint awarded",
        ))
        d.subs.append(SubScore(
            "label determinacy", 2.0, 4.0,
            "generator script unavailable -- not measured, midpoint awarded",
        ))

    # preferences per profile: real profiles state a handful, not a list of 20
    pref_counts = []
    for r in records:
        for b in (r.body_1, r.body_2):
            pref_counts.append(1 + b.lower().count(" and "))
    mean_prefs = sum(pref_counts) / len(pref_counts) if pref_counts else 0.0
    extra["mean_preferences_per_profile"] = mean_prefs
    d.subs.append(SubScore(
        "preferences per profile", _band(mean_prefs, 1.0, 3.5, 0.5, 8.0, 4.0),
        4.0,
        f"mean {mean_prefs:.2f} stated preferences per profile "
        f"(plausible range 1-3.5)",
    ))

    # breadth of the preference vocabulary (card claims 300+ items)
    content = Counter()
    for r in records:
        for b in (r.body_1, r.body_2):
            for tok in tokenize(b):
                if len(tok) > 3:
                    content[tok] += 1
    extra["content_token_types"] = len(content)
    d.subs.append(SubScore(
        "preference vocabulary breadth", _ramp(len(content), 300, 50, 4.0), 4.0,
        f"{len(content):,} distinct content tokens (card claims 300+ "
        f"preference items)",
    ))
    return d, extra


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------

def evaluate_quality(
    records: Sequence[PairRecord],
    *,
    n_invalid: int,
    n_lines: int,
    exact_dupe_rate: float,
    n_conflicts: int,
    n_self_pairs: int,
    generator_path: Path | None = None,
) -> tuple[QualityReport, dict]:
    gen = load_generator(generator_path) if generator_path else None

    report = QualityReport()
    details: dict = {}

    report.dimensions.append(score_data_quality(
        records, n_invalid, n_lines, exact_dupe_rate, n_conflicts, n_self_pairs
    ))
    report.dimensions.append(score_diversity(records))

    bias, bias_extra = score_bias(records)
    report.dimensions.append(bias)
    details["bias"] = bias_extra

    ling, ling_extra = score_linguistic(records)
    report.dimensions.append(ling)
    details["linguistic"] = ling_extra

    real, real_extra = score_real_life(records, gen)
    report.dimensions.append(real)
    details["real_life"] = real_extra

    if gen is None:
        report.notes.append(
            "generate_dating_pairs.py not loaded; Real-life Matching "
            "sub-scores for label consistency were not measured."
        )
    return report, details
