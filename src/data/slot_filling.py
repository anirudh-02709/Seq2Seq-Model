"""Deterministic typed literal slot-filling and re-hydration for NL2SQL.

This module implements:
1. Canonical extraction of string literals (quoted strings and known schema
   entity names/aliases) into ``<STR_0> .. <STR_4>`` placeholders.
2. Canonical extraction of numeric literals (integers and decimals) into
   ``<NUM_0> .. <NUM_4>`` placeholders.
3. Paired alignment between natural-language questions and target SQL queries
   so identical literals receive matching slot tokens in both sequences.
4. Reversible re-hydration of predicted SQL queries and token sequences back to
   their concrete SQL literal values prior to validation and execution.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Optional, Tuple


MAX_NUM_SLOTS: int = 5
MAX_STR_SLOTS: int = 5

NUM_SLOT_TOKENS: list[str] = [f"<NUM_{i}>" for i in range(MAX_NUM_SLOTS)]
STR_SLOT_TOKENS: list[str] = [f"<STR_{i}>" for i in range(MAX_STR_SLOTS)]
SLOT_TOKENS: list[str] = NUM_SLOT_TOKENS + STR_SLOT_TOKENS

# Existing placeholder tags encountered inside already-masked text/SQL.
_EXISTING_SLOT_RE = re.compile(r"<(?:NUM|STR)_\d+>")

# Ordinal semester words mapped to canonical integer strings.
_ORDINAL_SEMESTER_MAP: dict[str, str] = {
    "first": "1",
    "1st": "1",
    "second": "2",
    "2nd": "2",
    "third": "3",
    "3rd": "3",
    "fourth": "4",
    "4th": "4",
    "fifth": "5",
    "5th": "5",
    "sixth": "6",
    "6th": "6",
    "seventh": "7",
    "7th": "7",
    "eighth": "8",
    "8th": "8",
}

# Case-sensitive unquoted entity aliases (checked before case-insensitive aliases).
# Keeping "ME" strictly uppercase avoids false positives on the English pronoun "me".
DEFAULT_CASE_SENSITIVE_ENTITIES: dict[str, str] = {
    "ME": "'ME'",
}

# Case-insensitive unquoted entity phrases mapped to canonical SQL string literals.
DEFAULT_ENTITY_ALIASES: dict[str, str] = {
    # Courses
    "object oriented programming with java": "'Object Oriented Programming with Java'",
    "object-oriented programming with java": "'Object Oriented Programming with Java'",
    "oop with java": "'Object Oriented Programming with Java'",
    "design and analysis of algorithms": "'Design and Analysis of Algorithms'",
    "design & analysis of algorithms": "'Design and Analysis of Algorithms'",
    "database management systems": "'Database Management Systems'",
    "software engineering": "'Software Engineering'",
    "operating systems": "'Operating Systems'",
    "computer networks": "'Computer Networks'",
    "machine learning": "'Machine Learning'",
    "cloud computing": "'Cloud Computing'",
    "dbms": "'Database Management Systems'",
    # Departments
    "artificial intelligence and data science": "'AI&DS'",
    "artificial intelligence & data science": "'AI&DS'",
    "artificial intelligence": "'AI&DS'",
    "ai&ds": "'AI&DS'",
    "ai & ds": "'AI&DS'",
    "computer science and engineering": "'CSE'",
    "computer science & engineering": "'CSE'",
    "computer science engineering": "'CSE'",
    "computer science": "'CSE'",
    "cse": "'CSE'",
    "electronics and communication engineering": "'ECE'",
    "electronics & communication engineering": "'ECE'",
    "electronics and communication": "'ECE'",
    "electronics & communication": "'ECE'",
    "electrical engineering": "'ECE'",
    "electronics engineering": "'ECE'",
    "electronics": "'ECE'",
    "ece": "'ECE'",
    "information science and engineering": "'ISE'",
    "information science & engineering": "'ISE'",
    "information science": "'ISE'",
    "ise": "'ISE'",
    "mechanical engineering": "'ME'",
}


def _to_sql_single_quoted(raw_quoted: str) -> str:
    """Normalizes a single- or double-quoted literal to SQL single-quoted form."""
    if len(raw_quoted) >= 2 and raw_quoted[0] == "'" and raw_quoted[-1] == "'":
        return raw_quoted
    if len(raw_quoted) >= 2 and raw_quoted[0] == '"' and raw_quoted[-1] == '"':
        inner = raw_quoted[1:-1].replace("'", "''")
        return f"'{inner}'"
    escaped = raw_quoted.replace("'", "''")
    return f"'{escaped}'"


def _try_parse_float(value: str) -> Optional[float]:
    """Parses a numeric literal string into float, returning None on failure."""
    try:
        return float(value)
    except ValueError:
        return None


def _is_canonical_sql_string(value: str) -> bool:
    """Returns True if ``value`` looks like a SQL single-quoted string literal."""
    return len(value) >= 2 and value.startswith("'") and value.endswith("'")


class LiteralSlotExtractor:
    """Extracts typed literal placeholders from NL questions and aligns SQL targets.

    String literals (quoted literals and known schema entity strings) map to
    ``<STR_0> .. <STR_{max_str_slots-1}>`` and numeric literals (integers and
    decimals) map to ``<NUM_0> .. <NUM_{max_num_slots-1}>``.
    """

    def __init__(
        self,
        max_num_slots: int = MAX_NUM_SLOTS,
        max_str_slots: int = MAX_STR_SLOTS,
        entity_aliases: Optional[Mapping[str, str]] = None,
        case_sensitive_entities: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.max_num_slots = max_num_slots
        self.max_str_slots = max_str_slots

        aliases_src = DEFAULT_ENTITY_ALIASES if entity_aliases is None else entity_aliases
        self.entity_aliases: dict[str, str] = {
            k.strip().lower(): v for k, v in aliases_src.items() if k.strip()
        }

        cs_src = (
            DEFAULT_CASE_SENSITIVE_ENTITIES
            if case_sensitive_entities is None
            else case_sensitive_entities
        )
        self.case_sensitive_entities: dict[str, str] = {
            k.strip(): v for k, v in cs_src.items() if k.strip()
        }

        self._question_pattern = self._compile_question_pattern()
        self._sql_pattern = self._compile_sql_pattern()

    def _compile_question_pattern(self) -> re.Pattern[str]:
        """Builds a single-pass regex prioritizing tags > quotes > entities > numbers."""
        parts: list[str] = [
            r"(?P<slot_tag><(?:NUM|STR)_\d+>)",
            r"(?P<quoted>'[^']*'|\"[^\"]*\")",
        ]

        if self.case_sensitive_entities:
            cs_alts = "|".join(
                re.escape(k)
                for k in sorted(self.case_sensitive_entities, key=len, reverse=True)
            )
            parts.append(rf"(?P<cs_entity>(?<![A-Za-z0-9_])(?:{cs_alts})(?![A-Za-z0-9_]))")

        ci_subpatterns: list[str] = [
            r"semester\s+\d+",
            r"(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th)\s+semester",
        ]
        if self.entity_aliases:
            ci_subpatterns.extend(
                re.escape(k)
                for k in sorted(self.entity_aliases, key=len, reverse=True)
            )
        ci_joined = "|".join(ci_subpatterns)
        parts.append(rf"(?i:(?P<ci_entity>(?<![A-Za-z0-9_])(?:{ci_joined})(?![A-Za-z0-9_])))")

        parts.append(
            r"(?P<number>(?<![A-Za-z0-9_])(?<!\d\.)\d+(?:\.\d+)?(?!\.\d)(?![A-Za-z0-9_]))"
        )
        return re.compile("|".join(parts))

    @staticmethod
    def _compile_sql_pattern() -> re.Pattern[str]:
        """Builds a single-pass SQL regex matching tags, quoted strings, and numbers."""
        return re.compile(
            "|".join(
                [
                    r"(?P<slot_tag><(?:NUM|STR)_\d+>)",
                    r"(?P<quoted>'[^']*'|\"[^\"]*\")",
                    r"(?P<number>(?<![A-Za-z0-9_])(?<!\d\.)\d+(?:\.\d+)?(?!\.\d)(?![A-Za-z0-9_]))",
                ]
            )
        )

    def _resolve_ci_entity(self, surface: str) -> str:
        """Maps a case-insensitive schema phrase or semester phrase to canonical SQL."""
        lowered = surface.strip().lower()
        collapsed = re.sub(r"\s+", " ", lowered)

        sem_num_match = re.fullmatch(r"semester\s+(\d+)", collapsed)
        if sem_num_match:
            return f"'Semester {sem_num_match.group(1)}'"

        ord_sem_match = re.fullmatch(
            r"(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th)\s+semester",
            collapsed,
        )
        if ord_sem_match:
            sem_num = _ORDINAL_SEMESTER_MAP[ord_sem_match.group(1)]
            return f"'Semester {sem_num}'"

        if collapsed in self.entity_aliases:
            return self.entity_aliases[collapsed]
        if lowered in self.entity_aliases:
            return self.entity_aliases[lowered]
        return _to_sql_single_quoted(surface)

    def extract_slots(self, text: str) -> tuple[str, dict[str, str]]:
        """Extracts string and numeric literals from natural language text.

        Args:
            text: Raw natural language question.

        Returns:
            A tuple ``(masked_text, slot_map)`` where ``slot_map`` maps slot
            placeholders (e.g., ``"<STR_0>"``, ``"<NUM_0>"``) to their SQL literal
            strings (e.g., ``"'CSE'"``, ``"8.8"``).
        """
        if not text:
            return text, {}

        slot_map: dict[str, str] = {}
        str_to_slot: dict[str, str] = {}
        num_to_slot: dict[str, str] = {}
        next_str_idx = 0
        next_num_idx = 0

        out_parts: list[str] = []
        last_end = 0

        for match in self._question_pattern.finditer(text):
            start, end = match.span()
            out_parts.append(text[last_end:start])
            last_end = end

            kind = match.lastgroup
            raw = match.group(0)

            if kind == "slot_tag":
                out_parts.append(raw)
                continue

            if kind == "number":
                slot = num_to_slot.get(raw)
                if slot is None:
                    if next_num_idx < self.max_num_slots:
                        slot = f"<NUM_{next_num_idx}>"
                        next_num_idx += 1
                        num_to_slot[raw] = slot
                        slot_map[slot] = raw
                    else:
                        slot = raw
                out_parts.append(slot)
                continue

            # Quoted literal or schema entity phrase -> string slot
            if kind == "quoted":
                canonical_val = _to_sql_single_quoted(raw)
            elif kind == "cs_entity":
                canonical_val = self.case_sensitive_entities.get(
                    raw, _to_sql_single_quoted(raw)
                )
            else:  # ci_entity
                canonical_val = self._resolve_ci_entity(raw)

            slot = str_to_slot.get(canonical_val)
            if slot is None:
                if next_str_idx < self.max_str_slots:
                    slot = f"<STR_{next_str_idx}>"
                    next_str_idx += 1
                    str_to_slot[canonical_val] = slot
                    slot_map[slot] = canonical_val
                else:
                    slot = raw
            out_parts.append(slot)

        out_parts.append(text[last_end:])
        return "".join(out_parts), slot_map

    def mask_sql_with_slots(
        self,
        sql: str,
        slot_map: Mapping[str, str],
        match_numeric_value: bool = False,
    ) -> str:
        """Replaces literals in ``sql`` that match entries already in ``slot_map``.

        Literals in ``sql`` that do not appear in ``slot_map`` (for example, an
        implicit ``LIMIT 1`` derived from words like ``"top"`` or ``"highest"``)
        are kept intact so ``rehydrate_slots(masked_sql, slot_map)`` remains exact.

        Args:
            sql: Gold or raw SQL query string.
            slot_map: Slot mapping extracted from the paired natural-language question.
            match_numeric_value: When True, allow numeric float equivalence (e.g.,
                ``8`` matching ``8.0``). Defaults to False for exact lexical round-trip.
        """
        if not sql or not slot_map:
            return sql

        str_reverse: dict[str, str] = {}
        num_reverse: dict[str, str] = {}
        num_float_reverse: dict[float, str] = {}

        for slot, val in slot_map.items():
            if slot.startswith("<STR_") or _is_canonical_sql_string(val):
                str_reverse.setdefault(_to_sql_single_quoted(val), slot)
            elif slot.startswith("<NUM_"):
                num_reverse.setdefault(val, slot)
                if match_numeric_value:
                    parsed = _try_parse_float(val)
                    if parsed is not None:
                        num_float_reverse.setdefault(parsed, slot)

        out_parts: list[str] = []
        last_end = 0

        for match in self._sql_pattern.finditer(sql):
            start, end = match.span()
            out_parts.append(sql[last_end:start])
            last_end = end

            kind = match.lastgroup
            raw = match.group(0)

            if kind == "slot_tag":
                out_parts.append(raw)
            elif kind == "quoted":
                canonical = _to_sql_single_quoted(raw)
                out_parts.append(str_reverse.get(canonical, raw))
            else:  # number
                replacement = num_reverse.get(raw)
                if replacement is None and match_numeric_value:
                    parsed = _try_parse_float(raw)
                    if parsed is not None:
                        replacement = num_float_reverse.get(parsed)
                out_parts.append(replacement if replacement is not None else raw)

        out_parts.append(sql[last_end:])
        return "".join(out_parts)

    def extract_paired(
        self,
        question: str,
        sql: str,
        match_numeric_value: bool = False,
    ) -> tuple[str, str, dict[str, str]]:
        """Extracts aligned slot placeholders across a question and gold SQL pair.

        Args:
            question: Natural language question.
            sql: Paired target SQL query.
            match_numeric_value: Forwarded to :meth:`mask_sql_with_slots`.

        Returns:
            Tuple ``(masked_question, masked_sql, slot_map)``.
        """
        masked_question, slot_map = self.extract_slots(question)
        masked_sql = self.mask_sql_with_slots(
            sql, slot_map, match_numeric_value=match_numeric_value
        )
        return masked_question, masked_sql, slot_map

    @staticmethod
    def rehydrate_slots(sql: str, slot_map: Optional[Mapping[str, str]]) -> str:
        """Substitutes ``<NUM_i>`` and ``<STR_i>`` placeholders back into SQL."""
        if not sql or not slot_map:
            return sql
        return _EXISTING_SLOT_RE.sub(
            lambda m: slot_map.get(m.group(0), m.group(0)),
            sql,
        )

    @staticmethod
    def rehydrate_tokens(
        tokens: Iterable[str],
        slot_map: Optional[Mapping[str, str]],
    ) -> list[str]:
        """Substitutes slot placeholder tokens in a sequence back to concrete literals."""
        if not slot_map:
            return list(tokens)
        return [slot_map.get(tok, tok) for tok in tokens]


_DEFAULT_EXTRACTOR = LiteralSlotExtractor()


def extract_slots(text: str) -> tuple[str, dict[str, str]]:
    """Extracts typed literal slots using the default :class:`LiteralSlotExtractor`."""
    return _DEFAULT_EXTRACTOR.extract_slots(text)


def extract_paired_slots(
    question: str,
    sql: str,
    match_numeric_value: bool = False,
) -> tuple[str, str, dict[str, str]]:
    """Extracts question/SQL-aligned slots using the default extractor."""
    return _DEFAULT_EXTRACTOR.extract_paired(
        question, sql, match_numeric_value=match_numeric_value
    )


def rehydrate_slots(sql: str, slot_map: Optional[Mapping[str, str]]) -> str:
    """Re-hydrates placeholder tokens in ``sql`` from ``slot_map``."""
    return LiteralSlotExtractor.rehydrate_slots(sql, slot_map)


def rehydrate_tokens(
    tokens: Iterable[str],
    slot_map: Optional[Mapping[str, str]],
) -> list[str]:
    """Re-hydrates placeholder tokens in a token sequence from ``slot_map``."""
    return LiteralSlotExtractor.rehydrate_tokens(tokens, slot_map)


__all__ = [
    "MAX_NUM_SLOTS",
    "MAX_STR_SLOTS",
    "NUM_SLOT_TOKENS",
    "STR_SLOT_TOKENS",
    "SLOT_TOKENS",
    "DEFAULT_CASE_SENSITIVE_ENTITIES",
    "DEFAULT_ENTITY_ALIASES",
    "LiteralSlotExtractor",
    "extract_slots",
    "extract_paired_slots",
    "rehydrate_slots",
    "rehydrate_tokens",
]
