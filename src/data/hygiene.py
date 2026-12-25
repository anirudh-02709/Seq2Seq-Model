"""
Strict Dataset Hygiene Gate for Phase 3 NL2SQL datasets.

Enforces fail-closed data quality rules across every record in train/val/test:
- Rule A: No artificial identifiers, codes, or synthetic tags.
- Rule B: No unresolved template artifacts or unintended placeholder tokens.
- Rule C: Natural English surface quality checks (no trailing parenthetical metadata,
          no digit/code parentheticals, proper sentence boundaries, no generator glitches).
- Rule D: Strict uniqueness for both raw_question and masked question (exact + normalized)
          within each split and across train/val/test.
- Rule E: Strict anti-leakage (zero cross-split and legacy AST template overlap),
          slot-rehydration roundtrip integrity, SQLValidator compliance, and optional
          live MySQL execution check.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from src.data.anti_leakage import mask_sql_literals, normalize_question
from src.data.tokenizer import DEFAULT_STUDENT_SCHEMA, rehydrate_slots
from src.database.executor import SQLExecutor
from src.validation.validator import SQLValidator

# ---------------------------------------------------------------------------
# Rule A — Artificial Identifiers & Tags
# ---------------------------------------------------------------------------
_BRACKET_ANY_RE = re.compile(r"\[[^\]]*\]")
_PAREN_WITH_DIGIT_RE = re.compile(r"\([^)]*\d[^)]*\)")
_PAREN_METADATA_RE = re.compile(
    r"\(\s*(?:var|ver|version|copy|dup|duplicate|tag|tmpl|template|ref|id|note|ex|example|sample|test|val|train|alt|temp|tmp)\b[^)]*\)",
    re.IGNORECASE,
)
_HASH_ID_RE = re.compile(r"(?<!\w)#\d+\b")
_UNDERSCORE_CODE_RE = re.compile(
    r"\b(?:ID|Q|EX|T|V|J|G|O|VAR|VER|TMPL|TAG|SAMPLE|ROW|REC)_\d+\b",
    re.IGNORECASE,
)
_COMPACT_CODE_RE = re.compile(r"\b(?:EX|Q|ID)\d+\b|\b[TV]\d{2,}\b")
_TRAILING_ALNUM_CODE_RE = re.compile(
    r"(?:^|\s)(?:[TVQJGR]\d+|[vV]\d+|(?:var|ver|ex|id)\d+|[A-Z]{1,4}\d{2,})\s*[.?!]*$"
)

# ---------------------------------------------------------------------------
# Rule B — Unresolved Template Artifacts
# ---------------------------------------------------------------------------
_CURLY_BRACE_RE = re.compile(r"\{\{|\}\}|[{}]")
_BAD_LITERAL_ARTIFACTS_RE = re.compile(
    r"template_|\bTODO\b|\bFIXME\b|\bNone\b|\bNaN\b|\bundefined\b",
    re.IGNORECASE,
)
_DOUBLE_SPACE_RE = re.compile(r"  +|\t|\r|\n")
_EMPTY_PAREN_RE = re.compile(r"\(\s*\)|\[\s*\]|\{\s*\}")
_LEADING_STRAY_PUNCT_RE = re.compile(r"^[\s,;:\)\]\}\.\?!]+")
_TRAILING_STRAY_PUNCT_RE = re.compile(r"(?:\(\s*$|,\s*$|;\s*$|\.\.|,,|\?\.|\.\?|\s+[.,?;:](?=\s|$)|\s+!(?!=))")
_ANGLE_TOKEN_RE = re.compile(r"<[A-Za-z_][A-Za-z0-9_]*>")
_ALLOWED_SLOT_TOKEN_RE = re.compile(r"^<(?:NUM|STR)_\d+>$")

# ---------------------------------------------------------------------------
# Rule C — Natural English Surface Check
# ---------------------------------------------------------------------------
_TRAILING_PAREN_RE = re.compile(r"\([^)]*\)\s*[.?!]*$")
_PAREN_GENERIC_RE = re.compile(r"\([^)]*\)")
_AGG_FUNC_PREFIX_RE = re.compile(r"(?:COUNT|AVG|SUM|MIN|MAX)$", re.IGNORECASE)
_AWKWARD_GEN_ARTIFACTS_RE = re.compile(
    r"\btrans\b|\bhaving\s+outside\b|\bwhere\s+outside\b|\bwith\s+outside\b|\bmatching\s+outside\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HygieneViolation:
    """Single deterministic hygiene failure tied to a rule and record."""

    rule: str
    split: str
    record_id: Any
    field_name: str
    detail: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "split": self.split,
            "record_id": self.record_id,
            "field": self.field_name,
            "detail": self.detail,
            "text": self.text,
        }


@dataclass
class HygieneReport:
    """Aggregate report returned by DatasetHygieneGate."""

    passed: bool
    split_counts: dict[str, int]
    total_records: int
    hygiene_violation_count: int
    raw_duplicate_count: int
    masked_duplicate_count: int
    raw_normalized_duplicate_count: int
    masked_normalized_duplicate_count: int
    cross_split_ast_overlap_count: int
    legacy_ast_overlap_count: int
    validator_failure_count: int
    mysql_failure_count: int
    slot_roundtrip_failure_count: int
    violations: list[HygieneViolation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "split_counts": self.split_counts,
            "total_records": self.total_records,
            "hygiene_violation_count": self.hygiene_violation_count,
            "raw_duplicate_count": self.raw_duplicate_count,
            "masked_duplicate_count": self.masked_duplicate_count,
            "raw_normalized_duplicate_count": self.raw_normalized_duplicate_count,
            "masked_normalized_duplicate_count": self.masked_normalized_duplicate_count,
            "cross_split_ast_overlap_count": self.cross_split_ast_overlap_count,
            "legacy_ast_overlap_count": self.legacy_ast_overlap_count,
            "validator_failure_count": self.validator_failure_count,
            "mysql_failure_count": self.mysql_failure_count,
            "slot_roundtrip_failure_count": self.slot_roundtrip_failure_count,
            "violations": [v.to_dict() for v in self.violations],
        }


def _check_surface_text(
    text: str,
    *,
    field_name: str,
    is_raw: bool,
    split: str,
    record_id: Any,
) -> list[HygieneViolation]:
    """Runs Rules A, B, and C against a single question string."""
    violations: list[HygieneViolation] = []

    def add(rule: str, detail: str) -> None:
        violations.append(
            HygieneViolation(
                rule=rule,
                split=split,
                record_id=record_id,
                field_name=field_name,
                detail=detail,
                text=text,
            )
        )

    if not isinstance(text, str) or not text.strip():
        add("Rule B", "Empty or non-string question text")
        return violations

    if text != text.strip():
        add("Rule B", "Leading or trailing whitespace detected")

    # Rule A — Artificial Identifiers & Tags
    m = _BRACKET_ANY_RE.search(text)
    if m:
        add("Rule A", f"Bracketed tag/identifier detected: {m.group(0)!r}")

    m = _PAREN_WITH_DIGIT_RE.search(text)
    if m:
        add("Rule A", f"Parenthesized identifier/code containing digits detected: {m.group(0)!r}")

    m = _PAREN_METADATA_RE.search(text)
    if m:
        add("Rule A", f"Parenthesized metadata/version tag detected: {m.group(0)!r}")

    m = _HASH_ID_RE.search(text)
    if m:
        add("Rule A", f"Hash identifier detected: {m.group(0)!r}")

    m = _UNDERSCORE_CODE_RE.search(text)
    if m:
        add("Rule A", f"Synthetic underscore code detected: {m.group(0)!r}")

    m = _COMPACT_CODE_RE.search(text)
    if m:
        add("Rule A", f"Compact synthetic code detected: {m.group(0)!r}")

    m = _TRAILING_ALNUM_CODE_RE.search(text)
    if m:
        add("Rule A", f"Trailing alphanumeric code detected: {m.group(0).strip()!r}")

    # Rule B — Unresolved Template Artifacts
    m = _CURLY_BRACE_RE.search(text)
    if m:
        add("Rule B", f"Unresolved template brace detected: {m.group(0)!r}")

    m = _BAD_LITERAL_ARTIFACTS_RE.search(text)
    if m:
        add("Rule B", f"Template/debug artifact detected: {m.group(0)!r}")

    if _DOUBLE_SPACE_RE.search(text):
        add("Rule B", "Double space or control whitespace detected")

    m = _EMPTY_PAREN_RE.search(text)
    if m:
        add("Rule B", f"Empty delimiter detected: {m.group(0)!r}")

    if _LEADING_STRAY_PUNCT_RE.search(text):
        add("Rule B", "Leading stray punctuation detected")

    m = _TRAILING_STRAY_PUNCT_RE.search(text)
    if m:
        add("Rule B", f"Stray/duplicate punctuation detected: {m.group(0)!r}")

    angle_tokens = _ANGLE_TOKEN_RE.findall(text)
    if is_raw:
        if angle_tokens:
            add("Rule B", f"Placeholder token not allowed in raw_question: {angle_tokens}")
    else:
        bad_angles = [tok for tok in angle_tokens if not _ALLOWED_SLOT_TOKEN_RE.match(tok)]
        if bad_angles:
            add("Rule B", f"Unintended angle-bracket token in masked question: {bad_angles}")

    # Rule C — Natural English Surface Check
    if is_raw:
        words = text.split()
        if len(words) < 3:
            add("Rule C", f"Question too short ({len(words)} words) to be a natural query")
        if not text[0].isupper():
            add("Rule C", f"raw_question should start with an uppercase letter, got {text[0]!r}")
        if text[-1] not in (".", "?"):
            add("Rule C", f"raw_question should end with '.' or '?', got {text[-1]!r}")
        m_tp = _TRAILING_PAREN_RE.search(text)
        if m_tp:
            add("Rule C", f"Trailing parenthetical not allowed: {m_tp.group(0)!r}")
        for m_p in _PAREN_GENERIC_RE.finditer(text):
            prefix = text[max(0, m_p.start() - 6) : m_p.start()]
            if not _AGG_FUNC_PREFIX_RE.search(prefix):
                add("Rule C", f"Non-natural parenthetical phrase detected: {m_p.group(0)!r}")
        m_awk = _AWKWARD_GEN_ARTIFACTS_RE.search(text)
        if m_awk:
            add("Rule C", f"Awkward synthetic artifact detected: {m_awk.group(0)!r}")

    return violations


def _load_legacy_templates(paths: Sequence[Path]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for p in paths:
        if not p.exists():
            continue
        tmpls: set[str] = set()
        with p.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_sql = str(row.get("raw_sql") or row.get("sql") or "").strip()
                if raw_sql:
                    tmpls.add(mask_sql_literals(raw_sql))
        out[p.name] = tmpls
    return out


class DatasetHygieneGate:
    """
    Fail-closed hygiene validator for Phase 3 NL2SQL candidate splits.

    Checks Rules A–E across 100% of records in train, val, and test.
    """

    def __init__(
        self,
        schema: str = DEFAULT_STUDENT_SCHEMA,
        legacy_files: Optional[Sequence[Path]] = None,
        enforce_normalized_uniqueness: bool = True,
        enforce_sql_validation: bool = True,
        enforce_slot_roundtrip: bool = True,
        executor: Optional[SQLExecutor] = None,
    ) -> None:
        self.schema = schema
        self.legacy_files = tuple(legacy_files) if legacy_files is not None else ()
        self.enforce_normalized_uniqueness = enforce_normalized_uniqueness
        self.enforce_sql_validation = enforce_sql_validation
        self.enforce_slot_roundtrip = enforce_slot_roundtrip
        self.executor = executor
        self.validator = SQLValidator(schema=schema, enforce_model_scope=True)

    def validate_splits(
        self,
        splits: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> HygieneReport:
        """Validates all records across provided splits and returns a HygieneReport."""
        violations: list[HygieneViolation] = []

        seen_raw_exact: dict[str, tuple[str, Any]] = {}
        seen_masked_exact: dict[str, tuple[str, Any]] = {}
        seen_raw_norm: dict[str, tuple[str, Any]] = {}
        seen_masked_norm: dict[str, tuple[str, Any]] = {}

        raw_dupes = 0
        masked_dupes = 0
        raw_norm_dupes = 0
        masked_norm_dupes = 0
        validator_failures = 0
        mysql_failures = 0
        slot_failures = 0

        ast_by_split: dict[str, set[str]] = {}
        split_counts: dict[str, int] = {}

        for split_name, rows in splits.items():
            split_counts[split_name] = len(rows)
            ast_set: set[str] = set()
            ast_by_split[split_name] = ast_set

            for row in rows:
                rid = row.get("id", "<missing>")
                has_raw = "raw_question" in row
                raw_q = str(row.get("raw_question") if has_raw else row.get("question", ""))
                masked_q = str(row.get("question", ""))
                raw_sql = str(row.get("raw_sql") if "raw_sql" in row else row.get("sql", ""))
                masked_sql = str(row.get("sql", ""))

                # Rules A, B, C on raw_question
                violations.extend(
                    _check_surface_text(
                        raw_q,
                        field_name="raw_question",
                        is_raw=True,
                        split=split_name,
                        record_id=rid,
                    )
                )
                # Rules A, B on masked question (if distinct field exists)
                if has_raw:
                    violations.extend(
                        _check_surface_text(
                            masked_q,
                            field_name="question",
                            is_raw=False,
                            split=split_name,
                            record_id=rid,
                        )
                    )
                    # Check masked sql has no stray braces or invalid angle tokens
                    if _CURLY_BRACE_RE.search(masked_sql):
                        violations.append(
                            HygieneViolation(
                                "Rule B", split_name, rid, "sql",
                                "Unresolved template brace in masked SQL", masked_sql,
                            )
                        )
                    bad_sql_angles = [
                        tok for tok in _ANGLE_TOKEN_RE.findall(masked_sql)
                        if not _ALLOWED_SLOT_TOKEN_RE.match(tok)
                    ]
                    if bad_sql_angles:
                        violations.append(
                            HygieneViolation(
                                "Rule B", split_name, rid, "sql",
                                f"Unintended angle-bracket token in masked SQL: {bad_sql_angles}",
                                masked_sql,
                            )
                        )

                # Rule D — Uniqueness (raw & masked, exact + case-folded + normalized)
                raw_key = " ".join(raw_q.lower().split())
                if raw_key in seen_raw_exact:
                    raw_dupes += 1
                    prev_sp, prev_id = seen_raw_exact[raw_key]
                    violations.append(
                        HygieneViolation(
                            "Rule D", split_name, rid, "raw_question",
                            f"Duplicate raw_question (matches {prev_sp}:{prev_id})", raw_q,
                        )
                    )
                else:
                    seen_raw_exact[raw_key] = (split_name, rid)

                if has_raw:
                    masked_key = " ".join(masked_q.lower().split())
                    if masked_key in seen_masked_exact:
                        masked_dupes += 1
                        prev_sp, prev_id = seen_masked_exact[masked_key]
                        violations.append(
                            HygieneViolation(
                                "Rule D", split_name, rid, "question",
                                f"Duplicate masked question (matches {prev_sp}:{prev_id})", masked_q,
                            )
                        )
                    else:
                        seen_masked_exact[masked_key] = (split_name, rid)

                if self.enforce_normalized_uniqueness:
                    raw_nkey = normalize_question(raw_q)
                    if raw_nkey in seen_raw_norm:
                        raw_norm_dupes += 1
                        prev_sp, prev_id = seen_raw_norm[raw_nkey]
                        violations.append(
                            HygieneViolation(
                                "Rule D", split_name, rid, "raw_question",
                                f"Duplicate normalized raw_question (matches {prev_sp}:{prev_id})", raw_q,
                            )
                        )
                    else:
                        seen_raw_norm[raw_nkey] = (split_name, rid)

                    if has_raw:
                        masked_nkey = normalize_question(masked_q)
                        if masked_nkey in seen_masked_norm:
                            masked_norm_dupes += 1
                            prev_sp, prev_id = seen_masked_norm[masked_nkey]
                            violations.append(
                                HygieneViolation(
                                    "Rule D", split_name, rid, "question",
                                    f"Duplicate normalized masked question (matches {prev_sp}:{prev_id})", masked_q,
                                )
                            )
                        else:
                            seen_masked_norm[masked_nkey] = (split_name, rid)

                # Rule E — Slot roundtrip, AST template tracking, SQLValidator & live MySQL
                if self.enforce_slot_roundtrip and has_raw and "slot_map" in row:
                    rehydrated = rehydrate_slots(masked_sql, row["slot_map"])
                    if rehydrated != raw_sql:
                        slot_failures += 1
                        violations.append(
                            HygieneViolation(
                                "Rule E", split_name, rid, "sql",
                                f"Slot rehydration mismatch: {rehydrated!r} != {raw_sql!r}", masked_sql,
                            )
                        )

                if raw_sql:
                    try:
                        ast_set.add(mask_sql_literals(raw_sql))
                    except Exception as exc:
                        validator_failures += 1
                        violations.append(
                            HygieneViolation(
                                "Rule E", split_name, rid, "raw_sql",
                                f"SQL parse failed during AST masking: {exc}", raw_sql,
                            )
                        )
                        continue

                if self.enforce_sql_validation:
                    vres = self.validator.validate(raw_sql)
                    if not vres.is_valid:
                        validator_failures += 1
                        violations.append(
                            HygieneViolation(
                                "Rule E", split_name, rid, "raw_sql",
                                f"SQLValidator rejected query: {vres.errors}", raw_sql,
                            )
                        )
                    elif self.executor is not None:
                        eres = self.executor.execute(vres, approved=True, max_rows=500)
                        if not eres.success:
                            mysql_failures += 1
                            violations.append(
                                HygieneViolation(
                                    "Rule E", split_name, rid, "raw_sql",
                                    f"MySQL execution failed: {eres.error}", raw_sql,
                                )
                            )

        # Rule E — Cross-split AST overlap
        cross_split_overlap = 0
        split_names = list(ast_by_split.keys())
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                overlap = sorted(ast_by_split[s1] & ast_by_split[s2])
                if overlap:
                    cross_split_overlap += len(overlap)
                    for tmpl in overlap:
                        violations.append(
                            HygieneViolation(
                                "Rule E", f"{s1}<->{s2}", "*", "ast_template",
                                "Cross-split AST template overlap", tmpl,
                            )
                        )

        # Rule E — Legacy held-out AST overlap
        legacy_overlap = 0
        if self.legacy_files:
            legacy_map = _load_legacy_templates(self.legacy_files)
            for split_name, ast_set in ast_by_split.items():
                for leg_name, leg_set in legacy_map.items():
                    overlap = sorted(ast_set & leg_set)
                    if overlap:
                        legacy_overlap += len(overlap)
                        for tmpl in overlap:
                            violations.append(
                                HygieneViolation(
                                    "Rule E", f"{split_name}<->{leg_name}", "*", "ast_template",
                                    f"AST template overlap with legacy file {leg_name}", tmpl,
                                )
                            )

        hygiene_violation_count = sum(
            1 for v in violations if v.rule in ("Rule A", "Rule B", "Rule C")
        )

        passed = (
            len(violations) == 0
            and hygiene_violation_count == 0
            and raw_dupes == 0
            and masked_dupes == 0
            and raw_norm_dupes == 0
            and masked_norm_dupes == 0
            and cross_split_overlap == 0
            and legacy_overlap == 0
            and validator_failures == 0
            and mysql_failures == 0
            and slot_failures == 0
        )

        return HygieneReport(
            passed=passed,
            split_counts=split_counts,
            total_records=sum(split_counts.values()),
            hygiene_violation_count=hygiene_violation_count,
            raw_duplicate_count=raw_dupes,
            masked_duplicate_count=masked_dupes,
            raw_normalized_duplicate_count=raw_norm_dupes,
            masked_normalized_duplicate_count=masked_norm_dupes,
            cross_split_ast_overlap_count=cross_split_overlap,
            legacy_ast_overlap_count=legacy_overlap,
            validator_failure_count=validator_failures,
            mysql_failure_count=mysql_failures,
            slot_roundtrip_failure_count=slot_failures,
            violations=violations,
        )

    def assert_clean(
        self,
        splits: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> HygieneReport:
        """Runs validate_splits and raises ValueError if any violation is detected."""
        report = self.validate_splits(splits)
        if not report.passed:
            preview = "\n".join(
                f"  - [{v.rule}] {v.split}:{v.record_id} ({v.field_name}): {v.detail} | {v.text!r}"
                for v in report.violations[:20]
            )
            raise ValueError(
                f"DatasetHygieneGate FAILED with {len(report.violations)} violation(s) "
                f"(hygiene={report.hygiene_violation_count}, "
                f"raw_dupes={report.raw_duplicate_count}, "
                f"masked_dupes={report.masked_duplicate_count}, "
                f"raw_norm_dupes={report.raw_normalized_duplicate_count}, "
                f"masked_norm_dupes={report.masked_normalized_duplicate_count}, "
                f"cross_ast={report.cross_split_ast_overlap_count}, "
                f"legacy_ast={report.legacy_ast_overlap_count}, "
                f"validator_err={report.validator_failure_count}, "
                f"mysql_err={report.mysql_failure_count}, "
                f"slot_err={report.slot_roundtrip_failure_count}):\n{preview}"
            )
        return report

    def validate_files(
        self,
        split_paths: Mapping[str, Path],
    ) -> HygieneReport:
        """Loads JSONL files for each split and runs validate_splits."""
        splits: dict[str, list[dict[str, Any]]] = {}
        for split_name, path in split_paths.items():
            rows: list[dict[str, Any]] = []
            with Path(path).open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
            splits[split_name] = rows
        return self.validate_splits(splits)
