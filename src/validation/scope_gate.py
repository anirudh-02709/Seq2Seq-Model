"""Deterministic Out-of-Schema & Construct Scope Gate for NL2SQL Inference.

Inspects natural-language questions against the active database schema before
autoregressive decoding runs so the system fails fast with an explicit,
explainable rejection rather than fabricating a plausible-looking wrong query.

Two checks are performed in order:
1. Check A (``OUT_OF_SCHEMA``): Detects explicit references to domain entities or
   attributes absent from the active schema (e.g., ``instructors``, ``faculty``,
   ``salary``, ``attendance``, ``fees``, ``library``, ``hostel``, ``exam``).
2. Check B (``UNSUPPORTED_CONSTRUCT``): When
   ``allow_joins_and_aggregations=False``, detects questions requiring
   aggregations/grouping (``AVG``, ``COUNT``, ``SUM``, ``GROUP BY``, per-group
   breakdowns) or multi-table ``JOIN``s (referencing columns/entities whose
   owning tables have an empty intersection under the active schema).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from src.data.slot_filling import DEFAULT_ENTITY_ALIASES, LiteralSlotExtractor
from src.data.tokenizer import DEFAULT_STUDENT_SCHEMA
from src.validation.validator import normalize_schema


CODE_OUT_OF_SCHEMA: str = "OUT_OF_SCHEMA"
CODE_UNSUPPORTED_CONSTRUCT: str = "UNSUPPORTED_CONSTRUCT"

# Standard NL filler verbs, SQL connectors, prepositions, and question words
# included in the active domain lexicon.
STANDARD_NL_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "all", "and", "any", "are", "as", "asc", "ascending", "at",
    "based", "be", "below", "between", "both", "by", "can", "could", "desc",
    "descending", "details", "display", "do", "does", "each", "either",
    "entries", "entry", "equal", "every", "everyone", "exactly", "exceed",
    "exceeding", "exceeds", "except", "excluding", "explicitly", "fall",
    "fewer", "find", "first", "for", "from", "full", "get", "give",
    "greater", "have", "having", "higher", "highest", "hold", "how", "in",
    "inclusive", "is", "it", "its", "last", "least", "less", "limit", "list",
    "lower", "lowest", "many", "me", "more", "most", "much", "non", "not",
    "number", "obtained", "of", "on", "only", "or", "order", "ordered",
    "outside", "over", "performers", "performing", "please", "possessing",
    "profiles", "provide", "ranked", "record", "records", "recorded",
    "respective", "retrieve", "return", "reverse", "rows", "row", "show",
    "showing", "single", "sort", "sorted", "strictly", "studying", "tell",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "those", "to", "top", "under", "up", "value", "values", "what", "when",
    "where", "which", "who", "whose", "with", "without", "worth", "above",
    "along", "alongside",
})

# Unambiguous domain entities/attributes from adjacent academic/enterprise schemas
# that must be rejected with OUT_OF_SCHEMA unless present in the active schema.
NON_SCHEMA_DOMAIN_ENTITIES: frozenset[str] = frozenset({
    "instructor", "instructors", "professor", "professors", "prof", "profs",
    "faculty", "faculties", "teacher", "teachers", "lecturer", "lecturers",
    "tutor", "tutors", "advisor", "advisors", "mentor", "mentors", "dean",
    "deans", "hod", "teach", "teaches", "teaching", "taught", "staff",
    "employee", "employees", "worker", "workers",
    "salary", "salaries", "wage", "wages", "payroll", "pay", "compensation",
    "bonus", "bonuses",
    "attendance", "absent", "absences", "present",
    "fee", "fees", "tuition", "payment", "payments", "invoice", "invoices",
    "billing", "dues", "scholarship", "scholarships", "stipend", "fine", "fines",
    "library", "libraries", "book", "books", "borrow", "borrowed", "isbn",
    "author", "authors",
    "hostel", "hostels", "dorm", "dorms", "dormitory", "room", "rooms",
    "mess", "warden",
    "exam", "exams", "examination", "examinations", "midterm", "midterms",
    "quiz", "quizzes", "assignment", "assignments", "homework", "syllabus",
    "timetable", "schedule", "schedules", "classroom", "classrooms",
    "building", "buildings", "campus", "club", "clubs", "event", "events",
    "alumni", "internship", "internships", "placement", "placements",
    "recruiter", "recruiters", "company", "companies",
    "address", "addresses", "city", "cities", "zipcode", "phone", "phones",
    "email", "emails", "gender", "dob", "birthdate", "birthday", "parent",
    "parents", "guardian", "guardians",
    "prerequisite", "prerequisites", "section", "sections", "batch", "batches",
    "degree", "degrees", "project", "projects", "thesis", "research",
    "publication", "publications", "lab", "labs", "laboratory", "laboratories",
    "customer", "customers", "product", "products", "patient", "patients",
    "doctor", "doctors", "order_items",
})

# Known domain synonyms per table/column for nl2sql_student_db schemas.
_STUDENT_DB_SYNONYMS: dict[str, set[str]] = {
    "students": {
        "student", "students", "learner", "learners", "pupil", "pupils",
        "major", "majoring", "dept", "depts", "branch", "branches",
        "cgpa", "cgpas", "gpa", "gpas", "grade", "grades",
        "age", "ages", "aged", "year", "years", "old", "older", "oldest",
        "young", "younger", "youngest",
    },
    "courses": {
        "course", "courses", "subject", "subjects", "class", "classes",
        "title", "titles", "credit", "credits", "unit", "units", "hour", "hours",
    },
    "enrollments": {
        "enrollment", "enrollments", "enrolment", "enrolments", "enroll",
        "enrolled", "register", "registered", "registration",
        "mark", "marks", "score", "scores", "scoring",
        "semester", "semesters", "sem",
    },
}

_CANONICAL_DEPTS: frozenset[str] = frozenset({"'CSE'", "'ECE'", "'ISE'", "'ME'", "'AI&DS'"})
_CANONICAL_COURSES: frozenset[str] = frozenset(
    val
    for val in DEFAULT_ENTITY_ALIASES.values()
    if val not in _CANONICAL_DEPTS
)

_TOKEN_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_SEMESTER_VALUE_RE = re.compile(r"^'Semester\s+\d+'$", re.IGNORECASE)

# Pre-compiled construct patterns (checked on normalized text where
# "grade point average" -> "cgpa" and "credit count" -> "credits").
_AGGREGATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AVG aggregation", re.compile(r"\b(?:average|avg|mean)\b|\bavg\s*\(")),
    (
        "COUNT aggregation",
        re.compile(
            r"\b(?:how\s+many|total\s+number|number\s+of\s+(?:students?|courses?|enrollments?|records?|entries|rows?|learners?|subjects?|departments?|semesters?)|count)\b|\bcount\s*\("
        ),
    ),
    (
        "SUM aggregation",
        re.compile(
            r"\b(?:sum|combined\s+(?:credits?|marks?|scores?)|total\s+(?:credits?|marks?|scores?))\b|\bsum\s*\("
        ),
    ),
    ("SQL MIN/MAX function", re.compile(r"\b(?:min|max)\s*\(")),
    (
        "GROUP BY / per-group aggregation",
        re.compile(
            r"\bgroup(?:ed)?(?:\s+\w+){0,2}\s+by\b"
            r"|\b(?:for\s+)?(?:each|every)\s+(?:department|dept|departments|branch|branches|semester|semesters|sem|major)\b"
            r"|\bper\s+(?:department|dept|branch|semester|sem|course|student|subject)\b"
        ),
    ),
    (
        "SQL HAVING / UNION / SUBQUERY construct",
        re.compile(r"\bunion\b|\bsubquery\b"),
    ),
)

_EXPLICIT_JOIN_RE = re.compile(r"\b(?:inner|left|right|cross|full)?\s*join\b")


def _stem_variants(word: str) -> set[str]:
    """Generates lightweight singular/plural variants for schema identifiers."""
    w = word.lower().strip()
    if not w:
        return set()
    variants = {w}
    if w.endswith("ies") and len(w) > 3:
        variants.add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 2:
        variants.add(w[:-2])
    if w.endswith("s") and len(w) > 1:
        variants.add(w[:-1])
    else:
        variants.add(w + "s")
    return variants


@dataclass
class ScopeCheckResult:
    """Structured result emitted by :class:`QueryScopeGate`."""

    allowed: bool
    rejection_code: Optional[str] = None
    rejection_reason: Optional[str] = None
    available_tables: tuple[str, ...] = ()
    flagged_entities: list[str] = field(default_factory=list)
    detected_constructs: list[str] = field(default_factory=list)
    referenced_tables: dict[str, list[str]] = field(default_factory=dict)


class QueryScopeGate:
    """Deterministic schema-grounding and SQL-construct scope gate.

    Inspects natural-language questions against an active database schema to
    reject out-of-schema entity requests (`OUT_OF_SCHEMA`) and, when
    ``allow_joins_and_aggregations=False``, unsupported aggregations/grouping
    and multi-table joins (`UNSUPPORTED_CONSTRUCT`).
    """

    def __init__(
        self,
        schema: Any = DEFAULT_STUDENT_SCHEMA,
        allow_joins_and_aggregations: bool = True,
        slot_extractor: Optional[LiteralSlotExtractor] = None,
    ) -> None:
        self.default_schema = schema
        self.allow_joins_and_aggregations = allow_joins_and_aggregations
        self.slot_extractor = (
            slot_extractor if slot_extractor is not None else LiteralSlotExtractor()
        )

    @staticmethod
    def build_schema_lexicon(norm_schema: dict[str, list[str]]) -> set[str]:
        """Builds the permitted domain lexicon for a normalized database schema."""
        lexicon: set[str] = set(STANDARD_NL_STOPWORDS)
        for tbl, cols in norm_schema.items():
            lexicon.update(_stem_variants(tbl))
            for sub in tbl.split("_"):
                lexicon.update(_stem_variants(sub))
            if tbl in _STUDENT_DB_SYNONYMS:
                lexicon.update(_STUDENT_DB_SYNONYMS[tbl])
            for col in cols:
                lexicon.update(_stem_variants(col))
                for sub in col.split("_"):
                    lexicon.update(_stem_variants(sub))
        return lexicon

    def _check_out_of_schema(
        self,
        masked_question: str,
        norm_schema: dict[str, list[str]],
    ) -> list[str]:
        """Returns distinct out-of-schema entity tokens mentioned in the question."""
        schema_lexicon = self.build_schema_lexicon(norm_schema)
        cleaned = re.sub(r"<(?:NUM|STR)_\d+>", " ", masked_question)
        cleaned = re.sub(r"'[^']*'|\"[^\"]*\"", " ", cleaned).lower()

        # When 'marks' exists in the active schema, "exam marks"/"exam scores"
        # are standard paraphrases for the enrollments.marks column rather than
        # an out-of-schema 'exam' entity.
        if "marks" in schema_lexicon:
            cleaned = re.sub(r"\bexam\s+(?:marks?|scores?)\b", " marks ", cleaned)

        flagged: list[str] = []
        seen: set[str] = set()
        for tok in _TOKEN_WORD_RE.findall(cleaned):
            if tok in schema_lexicon:
                continue
            if tok in NON_SCHEMA_DOMAIN_ENTITIES and tok not in seen:
                seen.add(tok)
                flagged.append(tok)
        return flagged

    @staticmethod
    def _collect_table_groundings(
        q_norm: str,
        slot_map: dict[str, str],
        norm_schema: dict[str, list[str]],
    ) -> dict[str, set[str]]:
        """Maps referenced SQL concepts in ``q_norm`` to their candidate owning tables."""
        col_owners: dict[str, set[str]] = {}
        for tbl, cols in norm_schema.items():
            for col in cols:
                col_owners.setdefault(col, set()).add(tbl)

        refs: dict[str, set[str]] = {}
        available = set(norm_schema.keys())

        def _add_ref(label: str, owners: Optional[set[str]]) -> None:
            if owners:
                valid = owners & available
                if valid:
                    refs[label] = valid

        # 1. Ground slot values derived from canonical schema literals
        for slot_tok, val in slot_map.items():
            if not slot_tok.startswith("<STR_"):
                continue
            if val in _CANONICAL_DEPTS and "department" in col_owners:
                _add_ref(f"department literal {val}", col_owners["department"])
            elif val in _CANONICAL_COURSES and "course_name" in col_owners:
                _add_ref(f"course literal {val}", col_owners["course_name"])
            elif _SEMESTER_VALUE_RE.match(val) and "semester" in col_owners:
                _add_ref(f"semester literal {val}", col_owners["semester"])

        # Remove slot tags before word/column matching
        q_clean = re.sub(r"<(?:NUM|STR)_\d+>", " ", q_norm)

        # 2. Exact column identifiers and spaced names from any schema
        for col, owners in col_owners.items():
            if col in ("name", "id"):
                continue  # Handled below with disambiguation
            col_phrase = col.replace("_", " ")
            if re.search(rf"\b{re.escape(col)}\b|\b{re.escape(col_phrase)}s?\b", q_clean):
                _add_ref(f"column '{col}'", owners)

        # 3. Disambiguated student vs course name phrases
        has_student_name = bool(
            re.search(
                r"\bstudents?(?:'s|s')?\s+names?\b|\bnames?\s+of\s+(?:the\s+)?students?\b",
                q_clean,
            )
        )
        has_course_name = bool(
            re.search(
                r"\b(?:course|courses|subject|subjects)\s+(?:name|names|title|titles)\b|\btitles?\b",
                q_clean,
            )
        )
        if has_student_name and "name" in col_owners:
            _add_ref("student name", col_owners["name"])
        if has_course_name and "course_name" in col_owners:
            _add_ref("course name", col_owners["course_name"])
        elif re.search(r"\bnames?\b", q_clean) and not has_student_name:
            name_owners = set(col_owners.get("name", set())) | set(
                col_owners.get("course_name", set())
            )
            _add_ref("name", name_owners)

        # 4. Rich nl2sql_student_db column & entity synonyms
        if {"students", "courses", "enrollments"} & available:
            if re.search(r"\b(?:cgpa|cgpas|gpa|gpas)\b", q_clean) and "cgpa" in col_owners:
                _add_ref("cgpa", col_owners["cgpa"])
            if (
                re.search(r"\b(?:department|departments|dept|depts|branch|branches|major|majoring)\b", q_clean)
                and "department" in col_owners
            ):
                _add_ref("department", col_owners["department"])
            if (
                re.search(r"\b(?:age|ages|aged|old|older|oldest|young|younger|youngest)\b", q_clean)
                and "age" in col_owners
            ):
                _add_ref("age", col_owners["age"])
            if re.search(r"\bcredits?\b", q_clean) and "credits" in col_owners:
                _add_ref("credits", col_owners["credits"])
            if re.search(r"\b(?:marks?|scores?|scoring)\b", q_clean) and "marks" in col_owners:
                _add_ref("marks", col_owners["marks"])
            if re.search(r"\b(?:semesters?|sem)\b", q_clean) and "semester" in col_owners:
                _add_ref("semester", col_owners["semester"])

            # Table / FK references
            has_student_id = bool(re.search(r"\bstudent\s+ids?\b|\bstudent_\d+\b", q_clean))
            has_course_id = bool(
                re.search(r"\bcourse\s+ids?\b", q_clean)
                or re.search(r"\bcourse\s+\d+\b", q_norm.lower())
                or re.search(r"\bcourse\s+<num_\d+>", q_norm.lower())
            )
            if has_student_id and "student_id" in col_owners:
                _add_ref("student_id", col_owners["student_id"])
            elif re.search(r"\b(?:students?|learners?|pupils?)\b", q_clean):
                # Generic 'students' can denote rows in students or student_id in enrollments
                generic_student_owners = ({"students", "enrollments"} & available)
                _add_ref("students", generic_student_owners)

            if has_course_id and "course_id" in col_owners:
                _add_ref("course_id", col_owners["course_id"])
            elif re.search(r"\b(?:courses|subjects?|classes)\b", q_clean):
                if "courses" in available:
                    _add_ref("courses", {"courses"})

            if re.search(r"\b(?:enrollments?|enrolments?|enrollment_id)\b", q_clean):
                if "enrollments" in available:
                    _add_ref("enrollments", {"enrollments"})
        else:
            # Generic custom-schema table name grounding
            for tbl in available:
                variants = "|".join(re.escape(v) for v in _stem_variants(tbl))
                if re.search(rf"\b(?:{variants})\b", q_clean):
                    _add_ref(f"table '{tbl}'", {tbl})

        return refs

    def analyze(
        self,
        question: str,
        schema: Optional[Any] = None,
        allow_joins_and_aggregations: Optional[bool] = None,
    ) -> ScopeCheckResult:
        """Evaluates whether a question is in schema and supported SQL scope.

        Args:
            question: Raw natural language question.
            schema: Active schema representation (defaults to ``self.default_schema``).
            allow_joins_and_aggregations: Optional override for permitting
                aggregations, grouping, and multi-table joins.
        """
        active_schema = self.default_schema if schema is None else schema
        norm_schema = normalize_schema(active_schema)
        if not norm_schema:
            return ScopeCheckResult(
                allowed=False,
                rejection_code=CODE_OUT_OF_SCHEMA,
                rejection_reason="Active database schema is empty or could not be parsed.",
                available_tables=(),
            )

        available_tables = tuple(sorted(norm_schema.keys()))
        allow_complex = (
            self.allow_joins_and_aggregations
            if allow_joins_and_aggregations is None
            else bool(allow_joins_and_aggregations)
        )

        # Mask literal values first so schema entity values (e.g., 'Computer Science',
        # 'Semester 5') and quoted strings are grounded rather than treated as unknown nouns.
        masked_q, slot_map = self.slot_extractor.extract_slots(question)

        # Check A: Out-of-Schema Entity Detection
        flagged_entities = self._check_out_of_schema(masked_q, norm_schema)
        if flagged_entities:
            return ScopeCheckResult(
                allowed=False,
                rejection_code=CODE_OUT_OF_SCHEMA,
                rejection_reason=(
                    f"Question references out-of-schema entity/attribute(s): "
                    f"{', '.join(flagged_entities)}. "
                    f"Available schema tables are: {', '.join(available_tables)}."
                ),
                available_tables=available_tables,
                flagged_entities=flagged_entities,
            )

        if allow_complex:
            return ScopeCheckResult(
                allowed=True,
                available_tables=available_tables,
            )

        # Check B: Unsupported SQL Construct Detection (Aggregations, GROUP BY, JOINs)
        q_lower = masked_q.lower()
        q_for_constructs = re.sub(r"\bgrade\s+point\s+average\b", "cgpa", q_lower)
        q_for_constructs = re.sub(r"\bcredit\s+count\b", "credits", q_for_constructs)

        detected_constructs: list[str] = []
        for label, pattern in _AGGREGATION_PATTERNS:
            if pattern.search(q_for_constructs):
                detected_constructs.append(label)

        if _EXPLICIT_JOIN_RE.search(q_lower):
            detected_constructs.append("multi-table JOIN")

        refs = self._collect_table_groundings(q_for_constructs, slot_map, norm_schema)
        serialized_refs = {k: sorted(v) for k, v in refs.items()}
        if len(refs) >= 2:
            common_tables: Optional[set[str]] = None
            for owners in refs.values():
                common_tables = set(owners) if common_tables is None else (common_tables & owners)
            if common_tables is not None and len(common_tables) == 0:
                ref_summary = ", ".join(
                    f"{k} -> {{{'/'.join(sorted(v))}}}" for k, v in refs.items()
                )
                detected_constructs.append(f"multi-table JOIN ({ref_summary})")

        if detected_constructs:
            return ScopeCheckResult(
                allowed=False,
                rejection_code=CODE_UNSUPPORTED_CONSTRUCT,
                rejection_reason=(
                    f"Question requires unsupported SQL construct(s) in single-table mode "
                    f"(allow_joins_and_aggregations=False): {', '.join(detected_constructs)}. "
                    f"Available single-table queries on ({', '.join(available_tables)}) support "
                    f"SELECT, WHERE, AND/OR comparisons, ORDER BY, and LIMIT."
                ),
                available_tables=available_tables,
                detected_constructs=detected_constructs,
                referenced_tables=serialized_refs,
            )

        return ScopeCheckResult(
            allowed=True,
            available_tables=available_tables,
            referenced_tables=serialized_refs,
        )

    def check(
        self,
        question: str,
        schema: Optional[Any] = None,
        allow_joins_and_aggregations: Optional[bool] = None,
    ) -> ScopeCheckResult:
        """Alias for :meth:`analyze`."""
        return self.analyze(
            question=question,
            schema=schema,
            allow_joins_and_aggregations=allow_joins_and_aggregations,
        )


__all__ = [
    "CODE_OUT_OF_SCHEMA",
    "CODE_UNSUPPORTED_CONSTRUCT",
    "STANDARD_NL_STOPWORDS",
    "NON_SCHEMA_DOMAIN_ENTITIES",
    "ScopeCheckResult",
    "QueryScopeGate",
]
