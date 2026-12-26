"""Thread-safe, uncapped pending review queue for clarified unknown phrases.

Records confirmed user clarifications keyed by ``(normalized_phrase, operator)``
so conflicting votes remain visible to reviewers. Never auto-modifies
``data/phrasebook/active_phrasebook.json``.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from src.data.clarification import _validate_phrase_and_operator
from src.data.phrasebook import normalize_phrase_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PENDING_REVIEW_PATH: Path = Path("data/phrasebook/pending_review.json")
MAX_SAMPLE_QUESTIONS: int = 5
VALID_REVIEW_STATUSES: frozenset[str] = frozenset({"pending", "approved", "rejected"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    return PROJECT_ROOT / p


class PendingReviewQueue:
    """Thread-safe JSON-backed queue for pending phrasebook review entries."""

    def __init__(
        self,
        path: Union[str, Path] = DEFAULT_PENDING_REVIEW_PATH,
        version: int = 1,
    ) -> None:
        self.path: Path = Path(path)
        self.version: int = version
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], dict[str, Any]] = {}
        self._load_unlocked()

    def _load_unlocked(self) -> None:
        resolved = self.path if self.path.is_absolute() else _resolve_path(self.path)
        if not resolved.is_file():
            self._entries = {}
            return
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Pending review JSON root must be an object.")
        self.version = int(raw.get("version", 1))
        items = raw.get("entries", [])
        if not isinstance(items, list):
            raise ValueError("Pending review JSON field 'entries' must be a list.")
        loaded: dict[tuple[str, str], dict[str, Any]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            norm_phrase, canonical = _validate_phrase_and_operator(
                item["phrase"], item["operator"]
            )
            key = (norm_phrase, item["operator"])
            samples = [str(s) for s in (item.get("sample_questions") or []) if str(s).strip()]
            # Deduplicate preserving order and cap at MAX_SAMPLE_QUESTIONS
            deduped: list[str] = []
            for s in samples:
                if s not in deduped:
                    deduped.append(s)
            deduped = deduped[-MAX_SAMPLE_QUESTIONS:]
            status = item.get("status", "pending")
            if status not in VALID_REVIEW_STATUSES:
                raise ValueError(f"Invalid pending review status: {status!r}.")
            loaded[key] = {
                "phrase": norm_phrase,
                "canonical": canonical,
                "operator": item["operator"],
                "require_adjacent": item.get("require_adjacent", "num"),
                "hit_count": int(item.get("hit_count", 1)),
                "status": status,
                "first_seen_at": str(item.get("first_seen_at") or _utc_now_iso()),
                "last_seen_at": str(item.get("last_seen_at") or _utc_now_iso()),
                "sample_questions": deduped,
            }
        self._entries = loaded

    def reload(self) -> None:
        with self._lock:
            self._load_unlocked()

    def record(
        self,
        phrase: str,
        operator: str,
        sample_question: Optional[str] = None,
    ) -> dict[str, Any]:
        """Records or increments a ``(phrase, operator)`` vote and saves atomically."""
        norm_phrase, canonical = _validate_phrase_and_operator(phrase, operator)
        cleaned_sample = (
            sample_question.strip()
            if isinstance(sample_question, str) and sample_question.strip()
            else None
        )
        now = _utc_now_iso()

        with self._lock:
            key = (norm_phrase, operator)
            existing = self._entries.get(key)
            if existing is None:
                entry: dict[str, Any] = {
                    "phrase": norm_phrase,
                    "canonical": canonical,
                    "operator": operator,
                    "require_adjacent": "num",
                    "hit_count": 1,
                    "status": "pending",
                    "first_seen_at": now,
                    "last_seen_at": now,
                    "sample_questions": [cleaned_sample] if cleaned_sample else [],
                }
                self._entries[key] = entry
            else:
                existing["hit_count"] = int(existing["hit_count"]) + 1
                existing["last_seen_at"] = now
                if cleaned_sample:
                    samples = list(existing["sample_questions"])
                    if cleaned_sample in samples:
                        samples.remove(cleaned_sample)
                    samples.append(cleaned_sample)
                    existing["sample_questions"] = samples[-MAX_SAMPLE_QUESTIONS:]
                entry = existing

            self._save_unlocked()
            return dict(entry, sample_questions=list(entry["sample_questions"]))

    def list_entries(self, status: Optional[str] = None) -> list[dict[str, Any]]:
        """Lists entries sorted by ``hit_count`` desc, optionally filtered by status."""
        if status is not None and status not in VALID_REVIEW_STATUSES:
            raise ValueError(
                f"Invalid status filter {status!r}. Expected one of {sorted(VALID_REVIEW_STATUSES)}."
            )
        with self._lock:
            items = [
                dict(v, sample_questions=list(v["sample_questions"]))
                for v in self._entries.values()
                if status is None or v["status"] == status
            ]
        items.sort(key=lambda e: (-e["hit_count"], e["phrase"], e["operator"]))
        return items

    def find_conflicts(self, status: Optional[str] = "pending") -> dict[str, list[dict[str, Any]]]:
        """Returns phrases having >1 distinct operator entry in the given status."""
        by_phrase: dict[str, list[dict[str, Any]]] = {}
        for entry in self.list_entries(status=status):
            by_phrase.setdefault(entry["phrase"], []).append(entry)
        return {p: rows for p, rows in by_phrase.items() if len(rows) > 1}

    def mark_status(self, phrase: str, operator: str, status: str) -> dict[str, Any]:
        """Updates status for ``(normalized_phrase, operator)`` and saves atomically."""
        if status not in VALID_REVIEW_STATUSES:
            raise ValueError(
                f"Invalid status {status!r}. Expected one of {sorted(VALID_REVIEW_STATUSES)}."
            )
        norm_phrase = normalize_phrase_key(phrase)
        key = (norm_phrase, operator)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(
                    f"No pending review entry found for phrase={norm_phrase!r}, operator={operator!r}."
                )
            entry["status"] = status
            entry["last_seen_at"] = _utc_now_iso()
            self._save_unlocked()
            return dict(entry, sample_questions=list(entry["sample_questions"]))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            ordered = sorted(
                self._entries.values(),
                key=lambda e: (-e["hit_count"], e["phrase"], e["operator"]),
            )
            return {
                "version": self.version,
                "entries": [
                    dict(v, sample_questions=list(v["sample_questions"]))
                    for v in ordered
                ],
            }

    def _save_unlocked(self) -> Path:
        target = self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            self._entries.values(),
            key=lambda e: (-e["hit_count"], e["phrase"], e["operator"]),
        )
        payload = (
            json.dumps(
                {
                    "version": self.version,
                    "entries": [
                        dict(v, sample_questions=list(v["sample_questions"]))
                        for v in ordered
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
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

    def save(self) -> Path:
        with self._lock:
            return self._save_unlocked()


__all__ = [
    "DEFAULT_PENDING_REVIEW_PATH",
    "MAX_SAMPLE_QUESTIONS",
    "VALID_REVIEW_STATUSES",
    "PendingReviewQueue",
]
