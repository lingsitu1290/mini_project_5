"""Pydantic schema for dating pair records.

Validation is strict on the fields the pipeline depends on (label, texts) and
permissive on the taxonomy fields (category/subcategory/pair_type), which are
free-form strings in the source data -- enumerating them here would make the
loader brittle to a dataset update rather than catching real errors.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Every text is prefixed with a gender marker, e.g. "boy: I love running".
GENDER_PREFIX_RE = re.compile(r"^(boy|girl):\s*(.*)$", re.IGNORECASE | re.DOTALL)

BASE_CATEGORIES = {
    "lifestyle", "interests", "values", "dealbreakers", "realistic_example",
}

KNOWN_PAIR_TYPES = {
    "compatible", "incompatible", "dealbreaker",
    "complex_compatible", "complex_incompatible",
    "llm_judged_compatible", "llm_judged_incompatible",
    "curated_realistic", "subtle_mismatch",
}


class PairRecord(BaseModel):
    """One dating pair. `label` is ground truth; `pair_type` is NOT.

    The dataset docs are explicit that pair_type describes the *scenario*, not
    the outcome -- a subtle_mismatch pair can be label=1. Never infer one from
    the other.
    """

    text_1: str = Field(min_length=1)
    text_2: str = Field(min_length=1)
    label: Literal[0, 1]
    category: str = Field(min_length=1)
    subcategory: str = Field(min_length=1)
    pair_type: str = Field(min_length=1)

    @field_validator("text_1", "text_2")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v

    # -- derived -------------------------------------------------------

    @property
    def gender_1(self) -> str | None:
        m = GENDER_PREFIX_RE.match(self.text_1)
        return m.group(1).lower() if m else None

    @property
    def gender_2(self) -> str | None:
        m = GENDER_PREFIX_RE.match(self.text_2)
        return m.group(1).lower() if m else None

    @property
    def body_1(self) -> str:
        """text_1 with the gender prefix stripped.

        Used for the prefix-ablation experiment: the shared `boy:`/`girl:`
        tokens inflate every cosine similarity uniformly, so part of the
        baseline margin may be prefix artifact rather than content signal.
        """
        m = GENDER_PREFIX_RE.match(self.text_1)
        return m.group(2).strip() if m else self.text_1.strip()

    @property
    def body_2(self) -> str:
        m = GENDER_PREFIX_RE.match(self.text_2)
        return m.group(2).strip() if m else self.text_2.strip()

    @property
    def is_compound_category(self) -> bool:
        return "_and_" in self.category

    def exact_key(self) -> tuple[str, str]:
        """Order-sensitive identity, for exact duplicate detection."""
        return (self.text_1.strip(), self.text_2.strip())

    def unordered_key(self) -> frozenset[str]:
        """Order-insensitive identity.

        Catches a pair that reappears with text_1/text_2 swapped. Cosine
        similarity is symmetric, so a swapped pair is the same training signal
        and the same leak if it straddles the train/eval boundary.
        """
        return frozenset({self.text_1.strip(), self.text_2.strip()})

    def stratum(self) -> tuple[int, str]:
        """Stratification key for the train/validation split."""
        return (self.label, self.pair_type)
