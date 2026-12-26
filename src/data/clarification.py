"""Deterministic <UNK> comparison-phrase detection and ad-hoc clarification resolution.

Scans ONLY question tokens strictly after ``<SEP>`` for unknown tokens adjacent
to ``<NUM_i>`` slots (directly or via one connector in ``{"of", "than", "to", "from"}``),
generates user-friendly operator options derived from ``OPERATOR_TEXT_MAP``, and
applies confirmed ad-hoc resolutions with the same protected-token safety rules as
:class:`src.data.phrasebook.ComparisonPhrasebook`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from src.data.phrasebook import (
    AppliedRewrite,
    _FORBIDDEN_PHRASE_CHARS,
    _PROTECTED_TOKEN_PATTERN,
    get_canonical_operator_phrases,
    get_valid_canonical_tokens,
    normalize_phrase_key,
)

CONNECTOR_TOKENS: frozenset[str] = frozenset({"of", "than", "to", "from"})
VALID_COMPARISON_OPERATORS: tuple[str, ...] = (">=", ">", "<=", "<", "=", "!=")

_NUM_SLOT_RE = re.compile(r"^<NUM_\d+>$")
_SPECIAL_TAG_RE = re.compile(r"^<[a-zA-Z0-9_]+>$|^\[[a-zA-Z0-9_]+\]$")
_PURE_PUNCT_RE = re.compile(r"^[^\w]+$")


def is_valid_phrase(phrase: str) -> bool:
    """Returns True when ``phrase`` is a non-empty string with no protected tag chars."""
    if not isinstance(phrase, str):
        return False
    normalized = normalize_phrase_key(phrase)
    if not normalized:
        return False
    if any(ch in _FORBIDDEN_PHRASE_CHARS for ch in normalized):
        return False
    return True


def _validate_phrase_and_operator(phrase: str, operator: str) -> tuple[str, str]:
    if not is_valid_phrase(phrase):
        raise ValueError(
            f"Invalid clarification phrase {phrase!r}: must be non-empty and must not "
            f"contain {sorted(_FORBIDDEN_PHRASE_CHARS)}."
        )
    op_map = get_canonical_operator_phrases()
    if operator not in VALID_COMPARISON_OPERATORS or operator not in op_map:
        raise ValueError(
            f"Invalid comparison operator {operator!r}. "
            f"Expected one of {list(VALID_COMPARISON_OPERATORS)}."
        )
    return normalize_phrase_key(phrase), op_map[operator]


@dataclass(frozen=True)
class ClarificationOption:
    """One clickable operator choice shown for an unknown comparison phrase."""

    operator: str
    canonical: str
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "canonical": self.canonical,
            "label": self.label,
        }


@dataclass(frozen=True)
class ClarificationCandidate:
    """Detected unknown comparison phrase immediately preceding a numeric slot."""

    phrase: str
    slot_token: str
    display_value: str
    token_positions: list[int] = field(default_factory=list)
    options: list[ClarificationOption] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase": self.phrase,
            "slot_token": self.slot_token,
            "display_value": self.display_value,
            "token_positions": list(self.token_positions),
            "options": [opt.to_dict() for opt in self.options],
        }


@dataclass(frozen=True)
class ClarificationResolution:
    """Caller-supplied resolution (or skip instruction) for a candidate phrase."""

    phrase: str
    operator: Optional[str] = None
    skip: bool = False

    def __post_init__(self) -> None:
        if not is_valid_phrase(self.phrase):
            raise ValueError(
                f"Invalid clarification phrase {self.phrase!r}: must be non-empty and "
                f"must not contain {sorted(_FORBIDDEN_PHRASE_CHARS)}."
            )
        normalized = normalize_phrase_key(self.phrase)
        object.__setattr__(self, "phrase", normalized)
        if not self.skip:
            if self.operator is None:
                raise ValueError(
                    f"Clarification resolution for {normalized!r} must specify 'operator' "
                    "when skip=False."
                )
            _validate_phrase_and_operator(normalized, self.operator)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase": self.phrase,
            "operator": self.operator,
            "skip": self.skip,
        }


@dataclass(frozen=True)
class ClarificationRequest:
    """Structured clarification payload returned when inference pauses for user input."""

    candidates: list[ClarificationCandidate] = field(default_factory=list)
    message: str = (
        "Please clarify the unknown comparison phrase(s) before generating SQL."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def build_clarification_options(display_value: str) -> list[ClarificationOption]:
    """Builds the 6 canonical operator options derived from ``OPERATOR_TEXT_MAP``."""
    op_map = get_canonical_operator_phrases()
    label_templates: dict[str, str] = {
        ">=": f"{display_value} or more (>=)",
        ">": f"More than {display_value} (>)",
        "<=": f"{display_value} or less (<=)",
        "<": f"Less than {display_value} (<)",
        "=": f"Exactly {display_value} (=)",
        "!=": f"Not equal to {display_value} (!=)",
    }
    return [
        ClarificationOption(
            operator=op,
            canonical=op_map[op],
            label=label_templates[op],
        )
        for op in VALID_COMPARISON_OPERATORS
    ]


def detect_unk_comparison_candidates(
    source_tokens: Sequence[str],
    source_token_ids: Sequence[int],
    unk_idx: int,
    slot_map: Optional[Mapping[str, str]] = None,
    skipped_phrases: Optional[Iterable[str]] = None,
    sep_token: str = "<SEP>",
) -> list[ClarificationCandidate]:
    """Detects ``<UNK>`` comparison phrases strictly after ``<SEP>`` before ``<NUM_i>``.

    Matches either:
    - Direct pattern: ``<UNK> <NUM_i>`` (e.g., ``surpassing <NUM_0>``)
    - Single-connector pattern: ``<UNK> (of|than|to|from) <NUM_i>`` (e.g., ``upwards of <NUM_0>``)

    Never scans tokens at or before ``<SEP>`` (schema prefix). Deduplicates by
    normalized phrase and excludes any phrase in ``skipped_phrases``.
    """
    if sep_token not in source_tokens:
        return []

    sep_idx = source_tokens.index(sep_token)
    resolved_slots = slot_map or {}
    skipped_norm: set[str] = {
        normalize_phrase_key(p) for p in (skipped_phrases or ()) if isinstance(p, str)
    }

    candidates: list[ClarificationCandidate] = []
    seen_phrases: set[str] = set()
    canonical_tokens = get_valid_canonical_tokens()
    n = min(len(source_tokens), len(source_token_ids))
    i = sep_idx + 1

    while i < n:
        if source_token_ids[i] != unk_idx:
            i += 1
            continue

        tok = source_tokens[i]
        if (
            _SPECIAL_TAG_RE.match(tok)
            or _PURE_PUNCT_RE.match(tok)
            or tok.lower() in canonical_tokens
        ):
            i += 1
            continue

        phrase_raw: Optional[str] = None
        num_slot: Optional[str] = None
        positions: list[int] = []
        step = 1

        # Pattern 1: <UNK> <NUM_i>
        if i + 1 < n and _NUM_SLOT_RE.match(source_tokens[i + 1]):
            phrase_raw = tok
            num_slot = source_tokens[i + 1]
            positions = [i]
            step = 1
        # Pattern 2: <UNK> (of|than|to|from) <NUM_i>
        elif (
            i + 2 < n
            and source_tokens[i + 1].lower() in CONNECTOR_TOKENS
            and _NUM_SLOT_RE.match(source_tokens[i + 2])
        ):
            phrase_raw = f"{tok} {source_tokens[i + 1]}"
            num_slot = source_tokens[i + 2]
            positions = [i, i + 1]
            step = 2

        if phrase_raw is None or num_slot is None:
            i += 1
            continue

        phrase_norm = normalize_phrase_key(phrase_raw)
        if not phrase_norm or phrase_norm in skipped_norm or phrase_norm in seen_phrases:
            i += step
            continue

        seen_phrases.add(phrase_norm)
        display_value = str(resolved_slots.get(num_slot, num_slot))
        candidates.append(
            ClarificationCandidate(
                phrase=phrase_norm,
                slot_token=num_slot,
                display_value=display_value,
                token_positions=positions,
                options=build_clarification_options(display_value),
            )
        )
        i += step

    return candidates


def apply_ad_hoc_resolutions(
    question: str,
    resolutions: Optional[Sequence[ClarificationResolution]],
) -> tuple[str, list[AppliedRewrite]]:
    r"""Applies user-supplied clarification resolutions safely to a masked question.

    Uses the same protected-token regex (``<...>``, ``[...]``, ``'...'``, ``"..."``),
    longest-first matching, word boundaries, and ``(?=\s+<NUM_\d+>)`` adjacency rule
    as :class:`ComparisonPhrasebook`. Entries with ``skip=True`` are ignored.
    """
    if not question or not resolutions:
        return question, []

    active: dict[str, tuple[str, str]] = {}
    for res in resolutions:
        if not isinstance(res, ClarificationResolution):
            raise TypeError(
                f"Expected ClarificationResolution, got {type(res).__name__}."
            )
        if res.skip:
            continue
        if res.operator is None:
            raise ValueError(
                f"Clarification resolution for {res.phrase!r} requires an operator."
            )
        norm_phrase, canonical = _validate_phrase_and_operator(res.phrase, res.operator)
        existing = active.get(norm_phrase)
        if existing is not None and existing != (res.operator, canonical):
            raise ValueError(
                f"Conflicting clarification resolutions for phrase {norm_phrase!r}: "
                f"{existing[0]!r} vs {res.operator!r}."
            )
        active[norm_phrase] = (res.operator, canonical)

    if not active:
        return question, []

    ordered = sorted(
        active.items(),
        key=lambda kv: (-len(kv[0].split()), -len(kv[0]), kv[0]),
    )
    by_group: dict[str, tuple[str, str, str]] = {}
    parts: list[str] = [f"(?P<protected>{_PROTECTED_TOKEN_PATTERN})"]
    for idx, (phrase, (operator, canonical)) in enumerate(ordered):
        gname = f"u_{idx}"
        by_group[gname] = (phrase, operator, canonical)
        escaped_words = r"\s+".join(re.escape(w) for w in phrase.split())
        parts.append(rf"(?P<{gname}>\b{escaped_words}\b(?=\s+<NUM_\d+>))")

    pattern = re.compile("|".join(parts), flags=re.IGNORECASE)

    rewrites: list[AppliedRewrite] = []
    out_parts: list[str] = []
    last_end = 0
    for match in pattern.finditer(question):
        start, end = match.span()
        out_parts.append(question[last_end:start])
        last_end = end

        gname = match.lastgroup
        matched_text = match.group(0)
        if gname == "protected" or gname is None:
            out_parts.append(matched_text)
            continue

        phrase, operator, canonical = by_group[gname]
        out_parts.append(canonical)
        rewrites.append(
            AppliedRewrite(
                phrase=phrase,
                matched_text=matched_text,
                canonical=canonical,
                operator=operator,
                start=start,
                end=end,
                source="user_clarification",
            )
        )

    out_parts.append(question[last_end:])
    return "".join(out_parts), rewrites


__all__ = [
    "CONNECTOR_TOKENS",
    "VALID_COMPARISON_OPERATORS",
    "ClarificationOption",
    "ClarificationCandidate",
    "ClarificationResolution",
    "ClarificationRequest",
    "is_valid_phrase",
    "build_clarification_options",
    "detect_unk_comparison_candidates",
    "apply_ad_hoc_resolutions",
]
