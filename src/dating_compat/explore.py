"""Distribution analysis over the pair corpus.

Pure description -- no scoring. The quality evaluator (quality.py) consumes
these statistics; keeping them separate means the raw numbers stay inspectable
independently of any rubric built on top of them.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .schema import PairRecord

TOKEN_RE = re.compile(r"[a-z']+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Distribution:
    """Counts plus the label breakdown within each key."""

    name: str
    counts: Counter = field(default_factory=Counter)
    label1: Counter = field(default_factory=Counter)

    def rate(self, key: str) -> float:
        n = self.counts[key]
        return self.label1[key] / n if n else 0.0

    def rows(self) -> list[tuple[str, int, float, float]]:
        total = sum(self.counts.values()) or 1
        return [
            (k, n, n / total, self.rate(k))
            for k, n in self.counts.most_common()
        ]


def distribution_by(records: Sequence[PairRecord], attr: str) -> Distribution:
    d = Distribution(name=attr)
    for r in records:
        key = getattr(r, attr)
        d.counts[key] += 1
        if r.label == 1:
            d.label1[key] += 1
    return d


@dataclass
class TextStats:
    n_texts: int
    unique_texts: int
    total_tokens: int
    unique_tokens: int
    mean_words: float
    median_words: float
    min_words: int
    max_words: int
    type_token_ratio: float
    mean_chars: float

    @property
    def unique_text_rate(self) -> float:
        return self.unique_texts / self.n_texts if self.n_texts else 0.0


def text_stats(records: Sequence[PairRecord], strip_prefix: bool = True) -> TextStats:
    """Corpus statistics over individual profile texts (both sides pooled).

    strip_prefix removes the `boy:`/`girl:` marker. Those two tokens appear in
    every single text, so leaving them in inflates token counts and deflates
    the type-token ratio by a constant that has nothing to do with content.
    """
    texts: list[str] = []
    for r in records:
        if strip_prefix:
            texts.extend([r.body_1, r.body_2])
        else:
            texts.extend([r.text_1, r.text_2])

    word_counts = [len(t.split()) for t in texts]
    tokens = [tok for t in texts for tok in tokenize(t)]
    vocab = set(tokens)
    sw = sorted(word_counts)

    return TextStats(
        n_texts=len(texts),
        unique_texts=len(set(texts)),
        total_tokens=len(tokens),
        unique_tokens=len(vocab),
        mean_words=sum(word_counts) / len(word_counts) if word_counts else 0.0,
        median_words=float(sw[len(sw) // 2]) if sw else 0.0,
        min_words=min(word_counts) if word_counts else 0,
        max_words=max(word_counts) if word_counts else 0,
        type_token_ratio=len(vocab) / len(tokens) if tokens else 0.0,
        mean_chars=sum(len(t) for t in texts) / len(texts) if texts else 0.0,
    )


def sentiment_markers(records: Sequence[PairRecord]) -> Counter:
    """How often the generator's positive/negative phrasing appears.

    The generator builds statements from fixed positive/negative expression
    lists, so these counts show how much of the corpus is template phrasing.
    """
    positive = [
        "love", "enjoy", "passionate", "adore", "into", "value", "treasure",
        "thrive", "live for", "drawn to", "appreciate", "find joy",
        "look forward", "happiest", "excited", "crazy about", "committed",
        "prioritize", "cherish", "practice",
    ]
    negative = [
        "hate", "dislike", "avoid", "not into", "can't stand", "would never",
        "no patience", "turned off", "annoys", "steer clear", "against",
        "refuse", "dealbreaker", "draw the line", "non-negotiable",
        "can't deal", "stay away", "zero interest",
    ]
    c = Counter()
    for r in records:
        for body in (r.body_1, r.body_2):
            low = body.lower()
            c["positive"] += any(w in low for w in positive)
            c["negative"] += any(w in low for w in negative)
            c["neither"] += not (
                any(w in low for w in positive) or any(w in low for w in negative)
            )
    return c


def top_templates(records: Sequence[PairRecord], n: int = 10) -> list[tuple[str, int]]:
    """Most common 3-word openings, as a proxy for template reuse."""
    c = Counter()
    for r in records:
        for body in (r.body_1, r.body_2):
            words = body.split()[:3]
            if len(words) == 3:
                c[" ".join(words).lower()] += 1
    return c.most_common(n)


def length_by_label(records: Sequence[PairRecord]) -> dict[int, float]:
    """Mean combined word count per label.

    If incompatible pairs are systematically longer, a model can separate the
    classes on length alone without learning anything about compatibility.
    """
    sums: dict[int, list[int]] = {0: [], 1: []}
    for r in records:
        sums[r.label].append(len(r.body_1.split()) + len(r.body_2.split()))
    return {
        lab: (sum(v) / len(v) if v else 0.0) for lab, v in sums.items()
    }
