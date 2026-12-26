"""Deterministic, capped active phrasebook for NL2SQL comparison normalization.

Normalizes varied English comparison phrases (e.g., ``"at least <NUM_0>"`` ->
``"greater than or equal to <NUM_0>"``) into canonical phrases derived directly
from ``OPERATOR_TEXT_MAP``. Designed to run ONLY on slot-filled natural-language
questions (never on schema prefixes or target SQL).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PHRASEBOOK_PATH: Path = Path("data/phrasebook/active_phrasebook.json")
MAX_ACTIVE_PHRASEBOOK_ENTRIES: int = 200

VALID_REQUIRE_ADJACENT: frozenset[str] = frozenset({"num", "num_or_str"})
_FORBIDDEN_PHRASE_CHARS: frozenset[str] = frozenset({"<", ">", "[", "]"})
_PROTECTED_TOKEN_PATTERN: str = (
    r"<[a-zA-Z0-9_]+>|\[[a-zA-Z0-9_]+\]|'[^']*'|\"[^\"]*\""
)


def _load_operator_text_map() -> dict[str, str]:
    """Imports ``OPERATOR_TEXT_MAP`` lazily to avoid circular imports with tokenizer."""
    from src.data.tokenizer import OPERATOR_TEXT_MAP

    return dict(OPERATOR_TEXT_MAP)


def get_canonical_operator_phrases() -> dict[str, str]:
    """Returns canonical operator -> text mapping derived from ``OPERATOR_TEXT_MAP``."""
    return _load_operator_text_map()


def get_valid_canonical_phrases() -> frozenset[str]:
    """Returns the valid canonical English phrases from ``OPERATOR_TEXT_MAP.values()``."""
    return frozenset(_load_operator_text_map().values())


def get_valid_canonical_tokens() -> frozenset[str]:
    """Returns individual word tokens appearing in ``OPERATOR_TEXT_MAP.values()``."""
    tokens: set[str] = set()
    for phrase in _load_operator_text_map().values():
        tokens.update(phrase.lower().split())
    return frozenset(tokens)


def normalize_phrase_key(phrase: str) -> str:
    """Lowercases and collapses internal whitespace for deterministic phrase keys."""
    if not isinstance(phrase, str):
        raise TypeError(f"Phrase must be a string, got {type(phrase).__name__}.")
    return re.sub(r"\s+", " ", phrase.strip().lower())


def _resolve_phrasebook_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    repo_candidate = PROJECT_ROOT / p
    if repo_candidate.exists():
        return repo_candidate
    return p


@dataclass(frozen=True)
class PhrasebookEntry:
    """Single deterministic comparison-phrase rewrite rule."""

    phrase: str
    canonical: str
    operator: str
    require_adjacent: str = "num"
    enabled: bool = True
    notes: str = ""
    not_preceded_by: Optional[str] = None

    def __post_init__(self) -> None:
        normalized_phrase = normalize_phrase_key(self.phrase)
        if not normalized_phrase:
            raise ValueError("Phrasebook entry 'phrase' cannot be empty.")
        if any(ch in _FORBIDDEN_PHRASE_CHARS for ch in normalized_phrase):
            raise ValueError(
                f"Phrasebook entry {normalized_phrase!r} must not contain protected "
                f"tag characters ({sorted(_FORBIDDEN_PHRASE_CHARS)})."
            )

        op_map = _load_operator_text_map()
        valid_canonicals = frozenset(op_map.values())
        valid_canonical_tokens = get_valid_canonical_tokens()

        if self.operator not in op_map:
            raise ValueError(
                f"Invalid operator {self.operator!r} for phrase {normalized_phrase!r}. "
                f"Expected one of {sorted(op_map.keys())}."
            )
        expected_canonical = op_map[self.operator]
        if self.canonical not in valid_canonicals:
            raise ValueError(
                f"Invalid canonical phrase {self.canonical!r} for phrase {normalized_phrase!r}. "
                f"Expected one of {sorted(valid_canonicals)}."
            )
        if self.canonical != expected_canonical:
            raise ValueError(
                f"Canonical phrase {self.canonical!r} does not match operator "
                f"{self.operator!r} (expected {expected_canonical!r})."
            )
        bad_tokens = [tok for tok in self.canonical.lower().split() if tok not in valid_canonical_tokens]
        if bad_tokens:
            raise ValueError(
                f"Canonical phrase {self.canonical!r} contains unexpected tokens: {bad_tokens}."
            )

        if self.require_adjacent not in VALID_REQUIRE_ADJACENT:
            raise ValueError(
                f"Invalid require_adjacent value {self.require_adjacent!r} for phrase "
                f"{normalized_phrase!r}. Expected one of {sorted(VALID_REQUIRE_ADJACENT)}."
            )
        if not isinstance(self.enabled, bool):
            raise TypeError(
                f"Field 'enabled' must be a bool for phrase {normalized_phrase!r}."
            )
        if self.not_preceded_by is not None:
            if not isinstance(self.not_preceded_by, str) or not self.not_preceded_by:
                raise ValueError(
                    f"Field 'not_preceded_by' must be a non-empty regex string or None "
                    f"for phrase {normalized_phrase!r}."
                )
            re.compile(self.not_preceded_by, flags=re.IGNORECASE)

        object.__setattr__(self, "phrase", normalized_phrase)
        object.__setattr__(self, "notes", str(self.notes) if self.notes is not None else "")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "phrase": self.phrase,
            "canonical": self.canonical,
            "operator": self.operator,
            "require_adjacent": self.require_adjacent,
            "enabled": self.enabled,
        }
        if self.not_preceded_by is not None:
            payload["not_preceded_by"] = self.not_preceded_by
        payload["notes"] = self.notes
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PhrasebookEntry:
        required = ("phrase", "canonical", "operator", "require_adjacent", "enabled")
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"Phrasebook entry missing required fields: {missing}.")
        return cls(
            phrase=raw["phrase"],
            canonical=raw["canonical"],
            operator=raw["operator"],
            require_adjacent=raw["require_adjacent"],
            enabled=raw["enabled"],
            notes=raw.get("notes", ""),
            not_preceded_by=raw.get("not_preceded_by"),
        )


@dataclass(frozen=True)
class AppliedRewrite:
    """Trace record describing one rewrite applied by :class:`ComparisonPhrasebook`."""

    phrase: str
    matched_text: str
    canonical: str
    operator: str
    start: int
    end: int
    source: str = "phrasebook"

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase": self.phrase,
            "matched_text": self.matched_text,
            "canonical": self.canonical,
            "operator": self.operator,
            "start": self.start,
            "end": self.end,
            "source": self.source,
        }


class ComparisonPhrasebook:
    """Validated, capped, longest-first comparison phrasebook."""

    def __init__(
        self,
        entries: Optional[Iterable[PhrasebookEntry]] = None,
        version: int = 1,
        max_entries: int = MAX_ACTIVE_PHRASEBOOK_ENTRIES,
    ) -> None:
        if (
            not isinstance(max_entries, int)
            or isinstance(max_entries, bool)
            or max_entries <= 0
            or max_entries > MAX_ACTIVE_PHRASEBOOK_ENTRIES
        ):
            raise ValueError(
                f"max_entries must be between 1 and {MAX_ACTIVE_PHRASEBOOK_ENTRIES}, "
                f"got {max_entries!r}."
            )
        if not isinstance(version, int) or isinstance(version, bool) or version <= 0:
            raise ValueError(f"version must be a positive integer, got {version!r}.")

        self.version: int = version
        self.max_entries: int = max_entries
        self._entries: list[PhrasebookEntry] = []
        self._entry_by_phrase: dict[str, PhrasebookEntry] = {}
        self._guard_regexes: dict[str, re.Pattern[str]] = {}
        self._compiled_regex: Optional[re.Pattern[str]] = None

        if entries is not None:
            for entry in entries:
                self._register_entry(entry)
        self._rebuild_matcher()

    @property
    def entries(self) -> tuple[PhrasebookEntry, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def _register_entry(self, entry: PhrasebookEntry) -> None:
        if not isinstance(entry, PhrasebookEntry):
            raise TypeError(
                f"Expected PhrasebookEntry instance, got {type(entry).__name__}."
            )
        existing = self._entry_by_phrase.get(entry.phrase)
        if existing is not None:
            if existing.canonical != entry.canonical or existing.operator != entry.operator:
                raise ValueError(
                    f"Conflicting mapping for phrase {entry.phrase!r}: "
                    f"({existing.operator}, {existing.canonical!r}) vs "
                    f"({entry.operator}, {entry.canonical!r})."
                )
            raise ValueError(f"Duplicate phrasebook entry: {entry.phrase!r}.")

        if len(self._entries) >= self.max_entries:
            raise ValueError(
                f"Phrasebook cap exceeded: cannot add more than {self.max_entries} entries."
            )

        self._entries.append(entry)
        self._entry_by_phrase[entry.phrase] = entry

    def _rebuild_matcher(self) -> None:
        enabled = [e for e in self._entries if e.enabled]
        enabled.sort(key=lambda e: (-len(e.phrase.split()), -len(e.phrase), e.phrase))

        self._guard_regexes = {
            e.phrase: re.compile(e.not_preceded_by, flags=re.IGNORECASE)
            for e in enabled
            if e.not_preceded_by is not None
        }

        if not enabled:
            self._compiled_regex = None
            return

        # Build a single-pass regex with protected tokens FIRST so quotes,
        # slot tags, and <SEP> are never rewritten.
        # Group names encode the entry index so lookup is O(1).
        self._active_by_group: dict[str, PhrasebookEntry] = {}
        parts: list[str] = [f"(?P<protected>{_PROTECTED_TOKEN_PATTERN})"]
        for idx, entry in enumerate(enabled):
            group_name = f"p_{idx}"
            self._active_by_group[group_name] = entry
            escaped_words = r"\s+".join(re.escape(w) for w in entry.phrase.split())
            if entry.require_adjacent == "num":
                lookahead = r"(?=\s+<NUM_\d+>)"
            else:  # "num_or_str"
                lookahead = r"(?=\s+(?:<NUM_\d+>|<STR_\d+>))"
            parts.append(rf"(?P<{group_name}>\b{escaped_words}\b{lookahead})")

        self._compiled_regex = re.compile("|".join(parts), flags=re.IGNORECASE)

    def add_entry(
        self,
        phrase: str,
        canonical: Optional[str] = None,
        operator: Optional[str] = None,
        require_adjacent: Optional[str] = None,
        enabled: bool = True,
        notes: str = "",
        not_preceded_by: Optional[str] = None,
    ) -> PhrasebookEntry:
        """Validates and adds a new entry, rebuilding the compiled matcher."""
        op_map = _load_operator_text_map()
        if operator is None and canonical is None:
            raise ValueError("Either 'operator' or 'canonical' must be provided.")
        if operator is None and canonical is not None:
            matches = [op for op, text in op_map.items() if text == canonical]
            if not matches:
                raise ValueError(f"Unknown canonical phrase: {canonical!r}.")
            operator = matches[0]
        if canonical is None and operator is not None:
            if operator not in op_map:
                raise ValueError(f"Unknown operator: {operator!r}.")
            canonical = op_map[operator]

        if require_adjacent is None:
            require_adjacent = "num_or_str" if operator in ("=", "==", "!=", "<>") else "num"

        entry = PhrasebookEntry(
            phrase=phrase,
            canonical=canonical,  # type: ignore[arg-type]
            operator=operator,  # type: ignore[arg-type]
            require_adjacent=require_adjacent,
            enabled=enabled,
            notes=notes,
            not_preceded_by=not_preceded_by,
        )
        self._register_entry(entry)
        self._rebuild_matcher()
        return entry

    def apply(self, text: str) -> tuple[str, list[AppliedRewrite]]:
        """Applies enabled phrasebook rules to ``text`` in a single pass.

        Returns ``(rewritten_text, rewrites)`` where ``rewrites`` records only
        actual transformations (no-op matches like ``"equal to" -> "equal to"``
        are kept intact without emitting a rewrite trace).
        """
        if not text or self._compiled_regex is None:
            return text, []

        rewrites: list[AppliedRewrite] = []
        out_parts: list[str] = []
        last_end = 0

        for match in self._compiled_regex.finditer(text):
            start, end = match.span()
            out_parts.append(text[last_end:start])
            last_end = end

            group_name = match.lastgroup
            matched_text = match.group(0)
            if group_name == "protected" or group_name is None:
                out_parts.append(matched_text)
                continue

            entry = self._active_by_group[group_name]
            guard_re = self._guard_regexes.get(entry.phrase)
            if guard_re is not None and guard_re.search(text[:start]):
                out_parts.append(matched_text)
                continue

            if normalize_phrase_key(matched_text) == entry.canonical:
                out_parts.append(matched_text)
                continue

            out_parts.append(entry.canonical)
            rewrites.append(
                AppliedRewrite(
                    phrase=entry.phrase,
                    matched_text=matched_text,
                    canonical=entry.canonical,
                    operator=entry.operator,
                    start=start,
                    end=end,
                )
            )

        out_parts.append(text[last_end:])
        return "".join(out_parts), rewrites

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "max_entries": self.max_entries,
            "entries": [entry.to_dict() for entry in self._entries],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComparisonPhrasebook:
        if not isinstance(data, Mapping):
            raise TypeError(f"Phrasebook JSON root must be an object, got {type(data).__name__}.")
        version = data.get("version", 1)
        max_entries = data.get("max_entries", MAX_ACTIVE_PHRASEBOOK_ENTRIES)
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("Phrasebook JSON field 'entries' must be a list.")
        entries = [PhrasebookEntry.from_dict(item) for item in raw_entries]
        if len(entries) > max_entries:
            raise ValueError(
                f"Phrasebook has {len(entries)} entries, exceeding max_entries={max_entries}."
            )
        return cls(entries=entries, version=version, max_entries=max_entries)

    @classmethod
    def load(cls, path: Union[str, Path] = DEFAULT_PHRASEBOOK_PATH) -> ComparisonPhrasebook:
        resolved = _resolve_phrasebook_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Phrasebook file not found: {resolved}")
        with resolved.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def save(self, path: Union[str, Path] = DEFAULT_PHRASEBOOK_PATH) -> Path:
        """Atomically validates and writes the phrasebook JSON via temp file + replace."""
        if len(self._entries) > self.max_entries:
            raise ValueError(
                f"Phrasebook has {len(self._entries)} entries, exceeding max_entries={self.max_entries}."
            )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.stem}_",
            suffix=".tmp",
            dir=str(target.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tmp_file:
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target


CANONICAL_OPERATOR_PHRASES: dict[str, str] = get_canonical_operator_phrases()

__all__ = [
    "DEFAULT_PHRASEBOOK_PATH",
    "MAX_ACTIVE_PHRASEBOOK_ENTRIES",
    "VALID_REQUIRE_ADJACENT",
    "CANONICAL_OPERATOR_PHRASES",
    "PhrasebookEntry",
    "AppliedRewrite",
    "ComparisonPhrasebook",
    "get_canonical_operator_phrases",
    "get_valid_canonical_phrases",
    "get_valid_canonical_tokens",
    "normalize_phrase_key",
]
