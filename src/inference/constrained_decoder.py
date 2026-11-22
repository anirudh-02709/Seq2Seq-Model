"""
Schema-Aware Constrained Decoding for NL2SQL Seq2Seq Inference (Phase 2 & 3).

Provides inference-time schema-constrained beam search over the existing
unmodified GRU + Bahdanau Attention Seq2Seq model without modifying model
weights, architecture, training pipeline, or SQLValidator safety rules.

Key guarantees for single-table and Phase 3 multi-table / aggregate DQL generation:
1. Handles SQL syntax where SELECT projection columns/aggregates precede FROM <table>:
   - Projection columns before FROM are not rejected prematurely before FROM is seen.
   - Multi-column and multi-table projections are constrained to FK-connected
     tables, and FROM/JOIN require reaching all projected tables before leaving
     the FROM/JOIN clause.
2. Enforces schema ownership and foreign-key JOIN ... ON integrity:
   - JOIN targets must follow valid schema FK edges, and ON predicates must pair
     valid FK columns.
   - WHERE, GROUP BY, HAVING, and ORDER BY column references (unqualified when
     unambiguous, or table-qualified) are strictly constrained to active tables.
   - Supports COUNT(*)/COUNT(col)/AVG/SUM/MIN/MAX, GROUP BY, and HAVING.
3. Validates every completed candidate through SQLValidator (enforce_model_scope=True),
   rejects invalid candidates, and ranks surviving candidates by model score.
4. Fails closed on total rejection: if no valid candidate exists, never marks
   any invalid fallback query as schema-valid and preserves explicit error details.
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

from src.data.tokenizer import (
    EOS_IDX,
    PAD_IDX,
    SOS_IDX,
    UNK_IDX,
    NL2SQLTokenizer,
    rehydrate_slots,
)
from src.data.vocabulary import Vocabulary
from src.models.seq2seq import Seq2Seq
from src.validation.validator import SQLValidator, normalize_schema

AGGREGATE_FUNCTIONS: frozenset[str] = frozenset({
    "COUNT",
    "AVG",
    "SUM",
    "MIN",
    "MAX",
})
SQL_KEYWORDS: frozenset[str] = frozenset({
    "SELECT",
    "FROM",
    "JOIN",
    "ON",
    "WHERE",
    "AND",
    "OR",
    "GROUP",
    "HAVING",
    "ORDER",
    "BY",
    "ASC",
    "DESC",
    "LIMIT",
})
COMPARISON_OPERATORS: frozenset[str] = frozenset({"=", "!=", "<>", "<", "<=", ">", ">="})
STRING_COMPARISON_OPERATORS: frozenset[str] = frozenset({"=", "!=", "<>"})
SQL_PUNCTUATION: frozenset[str] = frozenset({",", "*", "(", ")"})
_NUMERIC_LITERAL_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_NUM_SLOT_RE = re.compile(r"^<NUM_\d+>$")
_STR_SLOT_RE = re.compile(r"^<STR_\d+>$")


def _is_quoted_literal(token: str) -> bool:
    return len(token) >= 2 and token.startswith("'") and token.endswith("'")


def _is_positive_integer_token(token: str) -> bool:
    return token.isdigit() and int(token) > 0


@dataclass
class CandidateEvaluation:
    """Validation and scoring record for a single decoded SQL candidate."""

    sql: str
    tokens: list[str]
    token_ids: list[int]
    raw_score: float
    score: float
    is_valid: bool
    is_syntax_valid: bool
    is_schema_compatible: bool
    validation_errors: list[str] = field(default_factory=list)
    ast_details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConstrainedDecodingResult:
    """Structured outcome of schema-aware constrained decoding."""

    selected_sql: str
    selected_tokens: list[str]
    selected_token_ids: list[int]
    decoding_mode: str
    beam_width: int
    is_valid_sql: bool
    is_schema_valid: bool
    no_valid_candidate: bool
    fallback_used: bool
    validation_error: Optional[str]
    candidates_examined: int
    candidates_rejected: int
    latency_ms: float
    valid_candidates: list[CandidateEvaluation] = field(default_factory=list)
    rejected_candidates: list[CandidateEvaluation] = field(default_factory=list)


@dataclass
class SchemaVocabProfile:
    """Pre-classified target vocabulary token roles relative to a normalized schema."""

    norm_schema: dict[str, list[str]]
    schema_tables: set[str]
    col_owners: dict[str, set[str]]
    table_token_ids: dict[str, int]
    col_ids_by_table: dict[str, set[int]]
    star_ids_by_table: dict[str, int]
    kw_ids: dict[str, int]
    op_ids: dict[str, int]
    comp_op_ids: set[int]
    literal_ids: set[int]
    pos_int_literal_ids: set[int]
    eos_id: Optional[int]
    token_strings: dict[int, str]
    concrete_literal_ids: set[int] = field(default_factory=set)
    concrete_pos_int_literal_ids: set[int] = field(default_factory=set)
    num_slot_ids: dict[str, int] = field(default_factory=dict)
    str_slot_ids: dict[str, int] = field(default_factory=dict)
    agg_ids: dict[str, int] = field(default_factory=dict)
    qualified_col_ids_by_table: dict[str, dict[str, int]] = field(default_factory=dict)
    unqualified_col_ids_by_table: dict[str, dict[str, int]] = field(default_factory=dict)
    fk_edges: dict[tuple[str, str], list[tuple[str, str]]] = field(default_factory=dict)


def _add_fk_edge(
    fk_edges: dict[tuple[str, str], list[tuple[str, str]]],
    tbl_a: str,
    col_a: str,
    tbl_b: str,
    col_b: str,
) -> None:
    """Registers a bidirectional foreign-key join edge."""
    if tbl_a == tbl_b:
        return
    pair_ab = fk_edges.setdefault((tbl_a, tbl_b), [])
    if (col_a, col_b) not in pair_ab:
        pair_ab.append((col_a, col_b))
    pair_ba = fk_edges.setdefault((tbl_b, tbl_a), [])
    if (col_b, col_a) not in pair_ba:
        pair_ba.append((col_b, col_a))


def _extract_fk_edges(
    schema: Any,
    norm_schema: dict[str, list[str]],
    foreign_keys: Optional[list[tuple[tuple[str, str], tuple[str, str]]]] = None,
) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Extracts bidirectional FK join edges from metadata or naming conventions."""
    fk_edges: dict[tuple[str, str], list[tuple[str, str]]] = {}

    if foreign_keys:
        for (ta, ca), (tb, cb) in foreign_keys:
            ta_l, ca_l, tb_l, cb_l = ta.lower(), ca.lower(), tb.lower(), cb.lower()
            if (
                ta_l in norm_schema
                and tb_l in norm_schema
                and ca_l in norm_schema[ta_l]
                and cb_l in norm_schema[tb_l]
            ):
                _add_fk_edge(fk_edges, ta_l, ca_l, tb_l, cb_l)
        return fk_edges

    # Explicit ForeignKeyMetadata on DatabaseSchemaMetadata / compatible objects
    raw_tables = getattr(schema, "tables", None)
    if isinstance(raw_tables, list):
        found_explicit = False
        for tbl_meta in raw_tables:
            t_name = str(getattr(tbl_meta, "table_name", "")).lower().strip()
            for fk in getattr(tbl_meta, "foreign_keys", []) or []:
                found_explicit = True
                col_a = str(getattr(fk, "column_name", "")).lower().strip()
                ref_tbl = str(getattr(fk, "referenced_table", "")).lower().strip()
                ref_col = str(getattr(fk, "referenced_column", "")).lower().strip()
                if (
                    t_name in norm_schema
                    and ref_tbl in norm_schema
                    and col_a in norm_schema[t_name]
                    and ref_col in norm_schema[ref_tbl]
                ):
                    _add_fk_edge(fk_edges, t_name, col_a, ref_tbl, ref_col)
        if found_explicit:
            return fk_edges

    # Fallback inference for canonical string/dict schemas using *_id PK conventions
    for pk_tbl, cols in norm_schema.items():
        if not cols:
            continue
        pk_col = cols[0]
        if pk_col.endswith("_id"):
            for other_tbl, other_cols in norm_schema.items():
                if other_tbl != pk_tbl and pk_col in other_cols:
                    _add_fk_edge(fk_edges, pk_tbl, pk_col, other_tbl, pk_col)
        elif pk_col == "id":
            singular = pk_tbl[:-1] if pk_tbl.endswith("s") and len(pk_tbl) > 1 else pk_tbl
            candidate_fk = f"{singular}_id"
            for other_tbl, other_cols in norm_schema.items():
                if other_tbl != pk_tbl and candidate_fk in other_cols:
                    _add_fk_edge(fk_edges, pk_tbl, "id", other_tbl, candidate_fk)

    return fk_edges


def build_schema_vocab_profile(
    tgt_vocab: Vocabulary,
    schema: Any,
    foreign_keys: Optional[list[tuple[tuple[str, str], tuple[str, str]]]] = None,
) -> Optional[SchemaVocabProfile]:
    """
    Maps every target vocabulary token to its SQL syntactic and schema role.

    Returns None when the supplied schema cannot be normalized into at least one
    valid table definition.
    """
    norm_schema = normalize_schema(schema)
    if not norm_schema:
        return None

    schema_tables = set(norm_schema.keys())
    schema_cols_by_table: dict[str, set[str]] = {
        tbl: set(cols) for tbl, cols in norm_schema.items()
    }
    col_owners: dict[str, set[str]] = {}
    for tbl, cols in norm_schema.items():
        for col in cols:
            col_owners.setdefault(col, set()).add(tbl)

    table_token_ids: dict[str, int] = {}
    col_ids_by_table: dict[str, set[int]] = {tbl: set() for tbl in schema_tables}
    qualified_col_ids_by_table: dict[str, dict[str, int]] = {tbl: {} for tbl in schema_tables}
    unqualified_col_ids_by_table: dict[str, dict[str, int]] = {tbl: {} for tbl in schema_tables}
    star_ids_by_table: dict[str, int] = {}
    kw_ids: dict[str, int] = {}
    agg_ids: dict[str, int] = {}
    op_ids: dict[str, int] = {}
    comp_op_ids: set[int] = set()
    concrete_literal_ids: set[int] = set()
    concrete_pos_int_literal_ids: set[int] = set()
    num_slot_ids: dict[str, int] = {}
    str_slot_ids: dict[str, int] = {}
    eos_id: Optional[int] = EOS_IDX if EOS_IDX in tgt_vocab.idx2token else None
    token_strings: dict[int, str] = {}

    for idx, tok in tgt_vocab.idx2token.items():
        token_strings[idx] = tok
        if idx in (PAD_IDX, SOS_IDX, UNK_IDX) or tok in ("<PAD>", "<SOS>", "<UNK>", "<SEP>"):
            continue
        if idx == EOS_IDX or tok == "<EOS>":
            eos_id = idx
            continue

        up = tok.upper()
        low = tok.lower()

        if _NUM_SLOT_RE.match(tok):
            num_slot_ids[tok] = idx
            continue

        if _STR_SLOT_RE.match(tok):
            str_slot_ids[tok] = idx
            continue

        if up in AGGREGATE_FUNCTIONS:
            agg_ids[up] = idx
            continue

        if up in SQL_KEYWORDS:
            kw_ids[up] = idx
            continue

        if tok in COMPARISON_OPERATORS:
            op_ids[tok] = idx
            comp_op_ids.add(idx)
            continue

        if tok in SQL_PUNCTUATION:
            op_ids[tok] = idx
            continue

        if _is_quoted_literal(tok) or _NUMERIC_LITERAL_RE.match(tok):
            concrete_literal_ids.add(idx)
            if _is_positive_integer_token(tok):
                concrete_pos_int_literal_ids.add(idx)
            continue

        # Qualified column or qualified wildcard, e.g. students.name or students.*
        if "." in low:
            parts = low.split(".", 1)
            t_part, c_part = parts[0], parts[1]
            if t_part in schema_tables:
                if c_part == "*":
                    star_ids_by_table[t_part] = idx
                elif c_part in schema_cols_by_table[t_part]:
                    col_ids_by_table[t_part].add(idx)
                    qualified_col_ids_by_table[t_part][c_part] = idx
            continue

        # Bare table and/or column identifiers
        if low in schema_tables:
            table_token_ids[low] = idx
        if low in col_owners:
            for owner_tbl in col_owners[low]:
                col_ids_by_table[owner_tbl].add(idx)
                unqualified_col_ids_by_table[owner_tbl][low] = idx

    literal_ids = (
        set(concrete_literal_ids)
        | set(num_slot_ids.values())
        | set(str_slot_ids.values())
    )
    pos_int_literal_ids = set(concrete_pos_int_literal_ids) | set(num_slot_ids.values())
    fk_edges = _extract_fk_edges(schema, norm_schema, foreign_keys=foreign_keys)

    return SchemaVocabProfile(
        norm_schema=norm_schema,
        schema_tables=schema_tables,
        col_owners=col_owners,
        table_token_ids=table_token_ids,
        col_ids_by_table=col_ids_by_table,
        star_ids_by_table=star_ids_by_table,
        kw_ids=kw_ids,
        op_ids=op_ids,
        comp_op_ids=comp_op_ids,
        literal_ids=literal_ids,
        pos_int_literal_ids=pos_int_literal_ids,
        eos_id=eos_id,
        token_strings=token_strings,
        concrete_literal_ids=concrete_literal_ids,
        concrete_pos_int_literal_ids=concrete_pos_int_literal_ids,
        num_slot_ids=num_slot_ids,
        str_slot_ids=str_slot_ids,
        agg_ids=agg_ids,
        qualified_col_ids_by_table=qualified_col_ids_by_table,
        unqualified_col_ids_by_table=unqualified_col_ids_by_table,
        fk_edges=fk_edges,
    )


def _compatible_tables_for_select(
    select_col_tokens: list[str],
    profile: SchemaVocabProfile,
) -> set[str]:
    """
    Computes schema tables owning every projection column emitted in SELECT so far.
    """
    compat = set(profile.schema_tables)
    for tok in select_col_tokens:
        tl = tok.lower()
        if tl == "*":
            continue
        if tl.endswith(".*"):
            t_part = tl[:-2]
            compat &= ({t_part} if t_part in profile.schema_tables else set())
        elif "." in tl:
            t_part, c_part = tl.split(".", 1)
            if t_part in profile.schema_tables and c_part in profile.norm_schema[t_part]:
                compat &= {t_part}
            else:
                compat.clear()
        else:
            compat &= profile.col_owners.get(tl, set())
    return compat


def _is_table_column_token(token: str, table_name: str, profile: SchemaVocabProfile) -> bool:
    """Checks whether `token` is a qualified or unqualified column owned by `table_name`."""
    tl = token.lower()
    valid_cols = set(profile.norm_schema.get(table_name, ()))
    if "." in tl:
        t_part, c_part = tl.split(".", 1)
        return t_part == table_name and c_part in valid_cols
    return tl in valid_cols


def _is_schema_column_token(token: str, profile: SchemaVocabProfile) -> bool:
    """Checks whether `token` is any valid qualified or unqualified column in the schema."""
    tl = token.lower()
    if tl == "*" or tl.endswith(".*"):
        return False
    if "." in tl:
        t_part, c_part = tl.split(".", 1)
        return t_part in profile.schema_tables and c_part in profile.norm_schema[t_part]
    return tl in profile.col_owners


def _token_owners(token: str, profile: SchemaVocabProfile) -> Optional[set[str]]:
    """Returns owning table set for a SELECT token, or None when table-agnostic (`*`)."""
    tl = token.lower()
    if tl == "*":
        return None
    if tl.endswith(".*"):
        t_part = tl[:-2]
        return {t_part} if t_part in profile.schema_tables else set()
    if "." in tl:
        t_part, c_part = tl.split(".", 1)
        if t_part in profile.schema_tables and c_part in profile.norm_schema[t_part]:
            return {t_part}
        return set()
    return set(profile.col_owners.get(tl, ()))


def _active_table_column_ids(
    active_tables: set[str],
    profile: SchemaVocabProfile,
) -> set[int]:
    """
    Returns column token IDs valid across ``active_tables`` without ambiguity.
    Unqualified columns are excluded when owned by multiple active tables.
    """
    allowed: set[int] = set()
    for tbl in active_tables:
        allowed.update(profile.qualified_col_ids_by_table.get(tbl, {}).values())
        for col, cid in profile.unqualified_col_ids_by_table.get(tbl, {}).items():
            owners_in_active = sum(1 for t in active_tables if col in profile.norm_schema[t])
            if owners_in_active == 1:
                allowed.add(cid)
    return allowed


def _fk_reachable_tables(
    start_tables: set[str],
    fk_edges: dict[tuple[str, str], list[tuple[str, str]]],
    allowed_pool: Optional[set[str]] = None,
) -> set[str]:
    """Finds all tables reachable from ``start_tables`` along valid FK edges."""
    visited: set[str] = set()
    queue: deque[str] = deque()
    for tbl in start_tables:
        if allowed_pool is None or tbl in allowed_pool:
            visited.add(tbl)
            queue.append(tbl)
    while queue:
        cur = queue.popleft()
        for t_a, t_b in fk_edges:
            if t_a != cur:
                continue
            if allowed_pool is not None and t_b not in allowed_pool:
                continue
            if t_b not in visited:
                visited.add(t_b)
                queue.append(t_b)
    return visited


def _select_item_requirements(
    select_toks: list[str],
    profile: SchemaVocabProfile,
) -> Tuple[list[set[str]], set[Tuple[Optional[str], str]]]:
    """Extracts table ownership requirements and deduplication keys from SELECT items."""
    reqs: list[set[str]] = []
    projected_items: set[Tuple[Optional[str], str]] = set()
    cur_agg: Optional[str] = None
    in_agg_paren = False

    for tok in select_toks:
        up = tok.upper()
        if up in AGGREGATE_FUNCTIONS:
            cur_agg = up
            continue
        if tok == "(":
            in_agg_paren = cur_agg is not None
            continue
        if tok == ")":
            cur_agg = None
            in_agg_paren = False
            continue
        if tok == ",":
            cur_agg = None
            in_agg_paren = False
            continue

        owners = _token_owners(tok, profile)
        if owners is not None:
            reqs.append(owners)
        key_col = tok.lower() if "." in tok else tok.lower()
        projected_items.add((cur_agg if in_agg_paren else None, key_col))

    return reqs, projected_items


def _valid_select_tables(
    reqs: list[set[str]],
    profile: SchemaVocabProfile,
    can_join: bool,
) -> set[str]:
    """Determines tables eligible to supply additional SELECT projection columns."""
    if not reqs:
        return set(profile.schema_tables)
    if not can_join:
        compat = set(profile.schema_tables)
        for req in reqs:
            compat &= req
        return compat

    valid: set[str] = set()
    for tbl in profile.schema_tables:
        comp = _fk_reachable_tables({tbl}, profile.fk_edges)
        if all(bool(req & comp) for req in reqs):
            valid.add(tbl)
    return valid


def _allowed_select_tokens(
    select_toks: list[str],
    profile: SchemaVocabProfile,
    can_join: bool,
    can_agg: bool,
) -> set[int]:
    """Returns permitted tokens while constructing the SELECT projection list."""
    reqs, projected_items = _select_item_requirements(select_toks, profile)
    valid_tbls = _valid_select_tables(reqs, profile, can_join=can_join)
    open_parens = sum(1 for t in select_toks if t == "(") - sum(1 for t in select_toks if t == ")")

    def _selectable_col_ids(for_agg: bool) -> set[int]:
        ids: set[int] = set()
        for tbl in valid_tbls:
            for cid in profile.col_ids_by_table[tbl]:
                tok_str = profile.token_strings[cid].lower()
                if not for_agg:
                    short = tok_str.split(".", 1)[-1]
                    if (None, tok_str) in projected_items or (None, short) in projected_items:
                        continue
                ids.add(cid)
        return ids

    if not select_toks or select_toks[-1] == ",":
        allowed = _selectable_col_ids(for_agg=False)
        if not select_toks:
            if "*" in profile.op_ids:
                allowed.add(profile.op_ids["*"])
            allowed.update(profile.star_ids_by_table.values())
        if can_agg:
            allowed.update(profile.agg_ids.values())
        return allowed

    last_tok = select_toks[-1]
    last_up = last_tok.upper()

    if last_up in AGGREGATE_FUNCTIONS:
        open_id = profile.op_ids.get("(")
        return {open_id} if open_id is not None else set()

    if last_tok == "(":
        agg_name = select_toks[-2].upper() if len(select_toks) >= 2 else ""
        allowed = _selectable_col_ids(for_agg=True)
        if agg_name == "COUNT" and "*" in profile.op_ids:
            allowed.add(profile.op_ids["*"])
        return allowed

    if open_parens > 0:
        close_id = profile.op_ids.get(")")
        return {close_id} if close_id is not None else set()

    if last_tok == "*" or last_tok.lower().endswith(".*"):
        from_id = profile.kw_ids.get("FROM")
        return {from_id} if from_id is not None else set()

    allowed = set()
    if "," in profile.op_ids:
        allowed.add(profile.op_ids[","])
    if "FROM" in profile.kw_ids:
        allowed.add(profile.kw_ids["FROM"])
    return allowed


def _fk_column_token_ids_for_ref(
    tbl: str,
    col: str,
    scope_tables: set[str],
    profile: SchemaVocabProfile,
) -> set[int]:
    """Returns token IDs representing `tbl.col` in a JOIN ON predicate."""
    ids: set[int] = set()
    qid = profile.qualified_col_ids_by_table.get(tbl, {}).get(col)
    if qid is not None:
        ids.add(qid)
    owners_in_scope = sum(1 for t in scope_tables if col in profile.norm_schema[t])
    if owners_in_scope == 1:
        uid = profile.unqualified_col_ids_by_table.get(tbl, {}).get(col)
        if uid is not None:
            ids.add(uid)
    return ids


def _valid_join_neighbor_tables(
    active_tables: set[str],
    reqs: list[set[str]],
    profile: SchemaVocabProfile,
) -> set[str]:
    """Returns unvisited FK-adjacent tables compatible with remaining SELECT targets."""
    uncovered = [req for req in reqs if not (req & active_tables)]
    unvisited = profile.schema_tables - active_tables
    candidates: set[str] = set()

    for act in active_tables:
        for t_a, t_b in profile.fk_edges:
            if t_a == act and t_b in unvisited and t_b in profile.table_token_ids:
                candidates.add(t_b)

    if not uncovered:
        return candidates

    useful: set[str] = set()
    for cand in candidates:
        reach = _fk_reachable_tables({cand}, profile.fk_edges, allowed_pool=unvisited)
        if any(bool(req & reach) for req in uncovered):
            useful.add(cand)
    return useful


def _allowed_in_join_step(
    join_toks: list[str],
    active_tables: set[str],
    reqs: list[set[str]],
    profile: SchemaVocabProfile,
    can_join: bool,
    can_agg: bool,
) -> set[int]:
    """Returns next token IDs after FROM <table> or inside/after a JOIN ... ON chain."""
    rem = len(join_toks) % 6
    if rem != 0 and not can_join:
        return set()

    if rem == 0:
        all_covered = all(bool(req & active_tables) for req in reqs)
        allowed: set[int] = set()
        if can_join and "JOIN" in profile.kw_ids:
            if _valid_join_neighbor_tables(active_tables, reqs, profile):
                allowed.add(profile.kw_ids["JOIN"])
        if not all_covered:
            return allowed

        for kw in ("WHERE", "ORDER", "LIMIT"):
            if kw in profile.kw_ids:
                allowed.add(profile.kw_ids[kw])
        if can_agg and "GROUP" in profile.kw_ids and "BY" in profile.kw_ids:
            allowed.add(profile.kw_ids["GROUP"])
        if profile.eos_id is not None:
            allowed.add(profile.eos_id)
        return allowed

    if rem == 1:
        next_tbls = _valid_join_neighbor_tables(active_tables, reqs, profile)
        return {profile.table_token_ids[t] for t in next_tbls}

    if rem == 2:
        on_id = profile.kw_ids.get("ON")
        return {on_id} if on_id is not None else set()

    join_tbl = join_toks[len(join_toks) - rem + 1].lower()
    scope_tables = active_tables | {join_tbl}
    fk_pairs = [
        (act_tbl, col_act, join_tbl, col_join)
        for act_tbl in active_tables
        for col_act, col_join in profile.fk_edges.get((act_tbl, join_tbl), ())
    ]

    if rem == 3:
        allowed = set()
        for act_tbl, col_act, j_tbl, col_join in fk_pairs:
            allowed.update(_fk_column_token_ids_for_ref(act_tbl, col_act, scope_tables, profile))
            allowed.update(_fk_column_token_ids_for_ref(j_tbl, col_join, scope_tables, profile))
        return allowed

    if rem == 4:
        eq_id = profile.op_ids.get("=")
        return {eq_id} if eq_id is not None else set()

    # rem == 5: right-hand side of JOIN ... ON <left_col> =
    left_low = join_toks[-2].lower()
    allowed = set()
    for act_tbl, col_act, j_tbl, col_join in fk_pairs:
        if left_low == f"{act_tbl}.{col_act}" or (left_low == col_act and "." not in left_low):
            allowed.update(_fk_column_token_ids_for_ref(j_tbl, col_join, scope_tables, profile))
        elif left_low == f"{j_tbl}.{col_join}" or (left_low == col_join and "." not in left_low):
            allowed.update(_fk_column_token_ids_for_ref(act_tbl, col_act, scope_tables, profile))
    return allowed


def _allowed_in_order_by(
    order_toks: list[str],
    active_col_ids: set[int],
    profile: SchemaVocabProfile,
    can_agg: bool,
) -> set[int]:
    """Returns permitted tokens inside an ORDER [BY ...] clause."""
    if not order_toks:
        by_id = profile.kw_ids.get("BY")
        return {by_id} if by_id is not None else set()

    if order_toks[0].upper() != "BY":
        return set()

    state = "ITEM"
    cur_agg: Optional[str] = None
    used_plain_cols: set[str] = set()

    for tok in order_toks[1:]:
        up = tok.upper()
        if state == "ITEM":
            if up in AGGREGATE_FUNCTIONS:
                state = "AGG_OPEN"
                cur_agg = up
            else:
                used_plain_cols.add(tok.lower().split(".", 1)[-1])
                state = "AFTER_ITEM"
        elif state == "AGG_OPEN" and tok == "(":
            state = "AGG_ARG"
        elif state == "AGG_ARG":
            state = "AGG_CLOSE"
        elif state == "AGG_CLOSE" and tok == ")":
            cur_agg = None
            state = "AFTER_ITEM"
        elif state == "AFTER_ITEM":
            if up in ("ASC", "DESC"):
                state = "AFTER_DIR"
            elif tok == ",":
                state = "ITEM"
        elif state == "AFTER_DIR" and tok == ",":
            state = "ITEM"

    if state == "ITEM":
        allowed = {
            cid
            for cid in active_col_ids
            if profile.token_strings[cid].lower().split(".", 1)[-1] not in used_plain_cols
        }
        if can_agg:
            allowed.update(profile.agg_ids.values())
        return allowed

    if state == "AGG_OPEN":
        open_id = profile.op_ids.get("(")
        return {open_id} if open_id is not None else set()

    if state == "AGG_ARG":
        allowed = set(active_col_ids)
        if cur_agg == "COUNT" and "*" in profile.op_ids:
            allowed.add(profile.op_ids["*"])
        return allowed

    if state == "AGG_CLOSE":
        close_id = profile.op_ids.get(")")
        return {close_id} if close_id is not None else set()

    allowed = set()
    if state == "AFTER_ITEM":
        for kw in ("ASC", "DESC"):
            if kw in profile.kw_ids:
                allowed.add(profile.kw_ids[kw])
    if "," in profile.op_ids:
        allowed.add(profile.op_ids[","])
    if "LIMIT" in profile.kw_ids:
        allowed.add(profile.kw_ids["LIMIT"])
    if profile.eos_id is not None:
        allowed.add(profile.eos_id)
    return allowed


def _allowed_in_having(
    having_toks: list[str],
    active_col_ids: set[int],
    profile: SchemaVocabProfile,
    slot_map: Optional[Mapping[str, str]],
) -> set[int]:
    """Returns permitted tokens inside a HAVING clause after aggregate/group predicates."""
    state = "EXPR"
    cur_agg: Optional[str] = None
    last_op: Optional[str] = None
    group_paren_depth = 0

    for tok in having_toks:
        up = tok.upper()
        if state == "EXPR":
            if tok == "(":
                group_paren_depth += 1
            elif up in AGGREGATE_FUNCTIONS:
                cur_agg = up
                state = "AGG_OPEN"
            else:
                state = "NEED_COMP"
        elif state == "AGG_OPEN" and tok == "(":
            state = "AGG_ARG"
        elif state == "AGG_ARG":
            state = "AGG_CLOSE"
        elif state == "AGG_CLOSE" and tok == ")":
            cur_agg = None
            state = "NEED_COMP"
        elif state == "NEED_COMP" and tok in COMPARISON_OPERATORS:
            last_op = tok
            state = "NEED_LIT"
        elif state == "NEED_LIT":
            state = "AFTER_EXPR"
        elif state == "AFTER_EXPR":
            if tok == ")":
                group_paren_depth -= 1
            elif up in ("AND", "OR"):
                state = "EXPR"

    if state == "EXPR":
        allowed = set(profile.agg_ids.values())
        if "(" in profile.op_ids:
            allowed.add(profile.op_ids["("])
        return allowed

    if state == "AGG_OPEN":
        open_id = profile.op_ids.get("(")
        return {open_id} if open_id is not None else set()

    if state == "AGG_ARG":
        allowed = set(active_col_ids)
        if cur_agg == "COUNT" and "*" in profile.op_ids:
            allowed.add(profile.op_ids["*"])
        return allowed

    if state == "AGG_CLOSE":
        close_id = profile.op_ids.get(")")
        return {close_id} if close_id is not None else set()

    if state == "NEED_COMP":
        return set(profile.comp_op_ids)

    if state == "NEED_LIT":
        return _allowed_literal_ids(profile, slot_map=slot_map, operator=last_op)

    allowed = set()
    for kw in ("AND", "OR"):
        if kw in profile.kw_ids:
            allowed.add(profile.kw_ids[kw])
    if group_paren_depth > 0:
        if ")" in profile.op_ids:
            allowed.add(profile.op_ids[")"])
        return allowed

    for kw in ("ORDER", "LIMIT"):
        if kw in profile.kw_ids:
            allowed.add(profile.kw_ids[kw])
    if profile.eos_id is not None:
        allowed.add(profile.eos_id)
    return allowed


def _allowed_in_group_by(
    group_toks: list[str],
    active_col_ids: set[int],
    profile: SchemaVocabProfile,
) -> set[int]:
    """Returns permitted tokens inside a GROUP [BY col, ...] clause."""
    if not group_toks:
        by_id = profile.kw_ids.get("BY")
        return {by_id} if by_id is not None else set()

    if group_toks[0].upper() != "BY":
        return set()

    by_args = group_toks[1:]
    if not by_args or by_args[-1] == ",":
        used = {
            t.lower()
            for t in by_args
            if t != ","
        }
        return {
            cid
            for cid in active_col_ids
            if profile.token_strings[cid].lower() not in used
        }

    allowed = set()
    if "," in profile.op_ids:
        allowed.add(profile.op_ids[","])
    for kw in ("HAVING", "ORDER", "LIMIT"):
        if kw in profile.kw_ids:
            allowed.add(profile.kw_ids[kw])
    if profile.eos_id is not None:
        allowed.add(profile.eos_id)
    return allowed


def _allowed_in_where(
    where_toks: list[str],
    active_col_ids: set[int],
    active_tables: set[str],
    profile: SchemaVocabProfile,
    slot_map: Optional[Mapping[str, str]],
    can_agg: bool,
) -> set[int]:
    """Returns permitted tokens inside a WHERE filter clause."""
    open_parens = sum(1 for t in where_toks if t == "(") - sum(1 for t in where_toks if t == ")")
    last_tok = where_toks[-1] if where_toks else ""
    last_up = last_tok.upper()

    if not where_toks or last_up in ("WHERE", "AND", "OR", "("):
        allowed = set(active_col_ids)
        if "(" in profile.op_ids:
            allowed.add(profile.op_ids["("])
        return allowed

    if last_tok in COMPARISON_OPERATORS:
        return _allowed_literal_ids(profile, slot_map=slot_map, operator=last_tok)

    if any(_is_table_column_token(last_tok, tbl, profile) for tbl in active_tables):
        return set(profile.comp_op_ids)

    allowed = set()
    for kw in ("AND", "OR"):
        if kw in profile.kw_ids:
            allowed.add(profile.kw_ids[kw])
    if open_parens > 0:
        if ")" in profile.op_ids:
            allowed.add(profile.op_ids[")"])
        return allowed

    if can_agg and "GROUP" in profile.kw_ids and "BY" in profile.kw_ids:
        allowed.add(profile.kw_ids["GROUP"])
    for kw in ("ORDER", "LIMIT"):
        if kw in profile.kw_ids:
            allowed.add(profile.kw_ids[kw])
    if profile.eos_id is not None:
        allowed.add(profile.eos_id)
    return allowed


def _allowed_literal_ids(
    profile: SchemaVocabProfile,
    slot_map: Optional[Mapping[str, str]] = None,
    operator: Optional[str] = None,
    limit_clause: bool = False,
) -> set[int]:
    """Returns permitted concrete literal IDs plus active slots from ``slot_map``."""
    if limit_clause:
        allowed = set(profile.concrete_pos_int_literal_ids)
        if slot_map:
            for slot_tok, slot_id in profile.num_slot_ids.items():
                raw_val = slot_map.get(slot_tok)
                if raw_val is not None and _is_positive_integer_token(raw_val):
                    allowed.add(slot_id)
        return allowed

    allowed = set(profile.concrete_literal_ids)
    if not slot_map:
        return allowed

    for slot_tok, slot_id in profile.num_slot_ids.items():
        if slot_tok in slot_map:
            allowed.add(slot_id)

    if operator is None or operator in STRING_COMPARISON_OPERATORS:
        for slot_tok, slot_id in profile.str_slot_ids.items():
            if slot_tok in slot_map:
                allowed.add(slot_id)

    return allowed


def get_allowed_token_ids(
    generated_tokens: list[str],
    profile: SchemaVocabProfile,
    slot_map: Optional[Mapping[str, str]] = None,
    allow_joins_and_aggregations: bool = True,
) -> set[int]:
    """
    Returns permitted next target vocabulary token IDs given partial SQL tokens
    under schema ownership, FK JOIN ... ON constraints, aggregate/GROUP BY/HAVING
    rules, and active extracted literal slots in ``slot_map``.
    """
    if not generated_tokens:
        select_id = profile.kw_ids.get("SELECT")
        return {select_id} if select_id is not None else set()

    can_join = (
        allow_joins_and_aggregations
        and "JOIN" in profile.kw_ids
        and "ON" in profile.kw_ids
        and bool(profile.fk_edges)
    )
    can_agg = allow_joins_and_aggregations and bool(profile.agg_ids)

    upper_toks = [t.upper() for t in generated_tokens]
    has_from = "FROM" in upper_toks

    # 1. SELECT clause (before FROM)
    if not has_from:
        return _allowed_select_tokens(
            generated_tokens[1:],
            profile=profile,
            can_join=can_join,
            can_agg=can_agg,
        )

    from_idx = upper_toks.index("FROM")
    select_reqs, _ = _select_item_requirements(generated_tokens[1:from_idx], profile)
    valid_start_tables = _valid_select_tables(select_reqs, profile, can_join=can_join)

    # 2. Immediately after FROM -> emit compatible base table
    if from_idx == len(generated_tokens) - 1:
        return {
            profile.table_token_ids[tbl]
            for tbl in valid_start_tables
            if tbl in profile.table_token_ids
        }

    selected_table = generated_tokens[from_idx + 1].lower()
    if selected_table not in valid_start_tables or selected_table not in profile.schema_tables:
        return set()

    # 3. Parse JOIN ... ON chain and active tables
    post_tbl = generated_tokens[from_idx + 2:]
    clause_markers = {"WHERE", "GROUP", "HAVING", "ORDER", "LIMIT"}
    first_clause_idx = next(
        (i for i, t in enumerate(post_tbl) if t.upper() in clause_markers),
        len(post_tbl),
    )
    join_toks = post_tbl[:first_clause_idx]
    post_join_toks = post_tbl[first_clause_idx:]

    active_tables: set[str] = {selected_table}
    for i in range(0, (len(join_toks) // 6) * 6, 6):
        joined = join_toks[i + 1].lower()
        if joined in profile.schema_tables:
            active_tables.add(joined)

    if not post_join_toks:
        return _allowed_in_join_step(
            join_toks=join_toks,
            active_tables=active_tables,
            reqs=select_reqs,
            profile=profile,
            can_join=can_join,
            can_agg=can_agg,
        )

    if len(join_toks) % 6 != 0:
        return set()

    active_col_ids = _active_table_column_ids(active_tables, profile)
    post_join_upper = [t.upper() for t in post_join_toks]

    # 4. LIMIT clause
    if "LIMIT" in post_join_upper:
        limit_pos = len(post_join_upper) - 1 - list(reversed(post_join_upper)).index("LIMIT")
        if limit_pos == len(post_join_toks) - 1:
            return _allowed_literal_ids(profile, slot_map=slot_map, limit_clause=True)
        return {profile.eos_id} if profile.eos_id is not None else set()

    # 5. ORDER BY clause
    if "ORDER" in post_join_upper:
        order_pos = len(post_join_upper) - 1 - list(reversed(post_join_upper)).index("ORDER")
        return _allowed_in_order_by(
            post_join_toks[order_pos + 1:],
            active_col_ids=active_col_ids,
            profile=profile,
            can_agg=can_agg,
        )

    # 6. HAVING clause
    if "HAVING" in post_join_upper:
        if not can_agg:
            return set()
        having_pos = len(post_join_upper) - 1 - list(reversed(post_join_upper)).index("HAVING")
        return _allowed_in_having(
            post_join_toks[having_pos + 1:],
            active_col_ids=active_col_ids,
            profile=profile,
            slot_map=slot_map,
        )

    # 7. GROUP BY clause
    if "GROUP" in post_join_upper:
        if not can_agg:
            return set()
        group_pos = len(post_join_upper) - 1 - list(reversed(post_join_upper)).index("GROUP")
        return _allowed_in_group_by(
            post_join_toks[group_pos + 1:],
            active_col_ids=active_col_ids,
            profile=profile,
        )

    # 8. WHERE clause
    where_pos = len(post_join_upper) - 1 - list(reversed(post_join_upper)).index("WHERE")
    return _allowed_in_where(
        post_join_toks[where_pos + 1:],
        active_col_ids=active_col_ids,
        active_tables=active_tables,
        profile=profile,
        slot_map=slot_map,
        can_agg=can_agg,
    )


class ConstrainedSchemaDecoder:
    """
    Inference-time schema-aware constrained beam decoder with SQLValidator verification.
    """

    def __init__(
        self,
        model: Seq2Seq,
        tgt_vocab: Vocabulary,
        tokenizer: NL2SQLTokenizer,
        device: torch.device,
        allow_joins_and_aggregations: bool = True,
    ) -> None:
        self.model = model
        self.tgt_vocab = tgt_vocab
        self.tokenizer = tokenizer
        self.device = device
        self.allow_joins_and_aggregations = allow_joins_and_aggregations
        self._profile_cache: dict[tuple[Any, ...], Optional[SchemaVocabProfile]] = {}
        self._validator_cache: dict[tuple[str, bool], SQLValidator] = {}

    def _get_profile(self, schema: Any) -> Optional[SchemaVocabProfile]:
        norm = normalize_schema(schema)
        if not norm:
            return None
        fk_edges = _extract_fk_edges(schema, norm)
        cache_key = (
            tuple(sorted((tbl, tuple(cols)) for tbl, cols in norm.items())),
            tuple(sorted((k, tuple(v)) for k, v in fk_edges.items())),
        )
        if cache_key not in self._profile_cache:
            self._profile_cache[cache_key] = build_schema_vocab_profile(self.tgt_vocab, schema)
        return self._profile_cache[cache_key]

    def _get_validator(
        self,
        schema: Any,
        allow_joins_and_aggregations: bool = True,
    ) -> SQLValidator:
        key_schema = schema if isinstance(schema, str) else str(normalize_schema(schema))
        cache_key = (key_schema, allow_joins_and_aggregations)
        if cache_key not in self._validator_cache:
            self._validator_cache[cache_key] = SQLValidator(
                schema=schema,
                enforce_model_scope=True,
                allow_joins_and_aggregations=allow_joins_and_aggregations,
            )
        return self._validator_cache[cache_key]

    def _tokens_from_ids(self, raw_ids: list[int]) -> Tuple[list[int], list[str]]:
        filtered_ids: list[int] = []
        for tid in raw_ids:
            if tid == EOS_IDX:
                break
            if tid != PAD_IDX:
                filtered_ids.append(tid)
        tokens = self.tgt_vocab.to_tokens(filtered_ids)
        return filtered_ids, tokens

    def _greedy_decode_raw(
        self,
        src_tensor: torch.Tensor,
        src_lengths: torch.Tensor,
        max_length: int,
    ) -> Tuple[list[int], list[str], str, float]:
        self.model.eval()
        with torch.no_grad():
            gen_ids = self.model.generate(
                src=src_tensor,
                src_lengths=src_lengths,
                max_length=max_length,
            )[0].tolist()
        filtered_ids, tokens = self._tokens_from_ids(gen_ids)
        sql = self.tokenizer.detokenize_sql(tokens).strip()
        return filtered_ids, tokens, sql, 0.0

    def _evaluate_candidate(
        self,
        token_ids: list[int],
        tokens: list[str],
        raw_score: float,
        validator: SQLValidator,
        slot_map: Optional[Mapping[str, str]] = None,
    ) -> CandidateEvaluation:
        raw_sql = self.tokenizer.detokenize_sql(tokens).strip()
        sql = rehydrate_slots(raw_sql, slot_map)
        val_res = validator.validate(sql)
        return CandidateEvaluation(
            sql=sql,
            tokens=tokens,
            token_ids=token_ids,
            raw_score=raw_score,
            score=raw_score,
            is_valid=val_res.is_valid,
            is_syntax_valid=val_res.is_syntax_valid,
            is_schema_compatible=val_res.is_schema_compatible,
            validation_errors=list(val_res.errors),
            ast_details=dict(val_res.ast_details),
        )

    def decode(
        self,
        src_tensor: torch.Tensor,
        src_lengths: torch.Tensor,
        schema: str,
        beam_width: int = 5,
        max_length: int = 60,
        allow_greedy_fallback: bool = True,
        length_penalty_alpha: float = 0.0,
        slot_map: Optional[Mapping[str, str]] = None,
        allow_joins_and_aggregations: Optional[bool] = None,
    ) -> ConstrainedDecodingResult:
        """
        Executes schema-aware constrained beam search, validates all completed
        hypotheses using SQLValidator, and returns the top-ranked valid query.
        """
        if not isinstance(beam_width, int) or isinstance(beam_width, bool) or beam_width <= 0:
            raise ValueError(f"beam_width must be a positive integer, got {beam_width}.")
        if isinstance(length_penalty_alpha, bool) or not isinstance(length_penalty_alpha, (int, float)) or length_penalty_alpha < 0.0:
            raise ValueError(f"length_penalty_alpha must be a non-negative float, got {length_penalty_alpha}.")
        alpha = float(length_penalty_alpha)
        use_phase3 = (
            self.allow_joins_and_aggregations
            if allow_joins_and_aggregations is None
            else allow_joins_and_aggregations
        )

        def _score_seq(raw_score: float, n_tokens: int) -> float:
            if alpha == 0.0:
                return raw_score
            return raw_score / ((n_tokens + 1) ** alpha)

        start_time = time.perf_counter()
        profile = self._get_profile(schema)
        validator = self._get_validator(schema, allow_joins_and_aggregations=use_phase3)

        completed: list[Tuple[float, list[int], list[str]]] = []
        if profile is not None:
            self.model.eval()
            with torch.no_grad():
                encoder_outputs, init_hidden = self.model.encoder(src_tensor, src_lengths)
                beams: list[Tuple[float, list[int], list[str], torch.Tensor]] = [
                    (0.0, [], [], init_hidden)
                ]
                max_completed = max(beam_width * 2, 4)

                for _ in range(max_length):
                    if not beams:
                        break
                    next_beams: list[Tuple[float, list[int], list[str], torch.Tensor]] = []
                    for score, tids, tstrs, hid in beams:
                        prev_id = tids[-1] if tids else self.tgt_vocab.sos_idx
                        in_tok = torch.tensor([prev_id], dtype=torch.long, device=self.device)
                        logits, new_hid, _ = self.model.decoder(
                            input_token=in_tok,
                            hidden=hid,
                            encoder_outputs=encoder_outputs,
                            src_lengths=src_lengths,
                        )
                        log_probs = F.log_softmax(logits[0], dim=-1)
                        allowed_ids = get_allowed_token_ids(
                            tstrs,
                            profile,
                            slot_map=slot_map,
                            allow_joins_and_aggregations=use_phase3,
                        )
                        if not allowed_ids:
                            continue

                        masked = torch.full_like(log_probs, float("-inf"))
                        allowed_list = list(allowed_ids)
                        allowed_tensor = torch.tensor(allowed_list, dtype=torch.long, device=log_probs.device)
                        masked[allowed_tensor] = log_probs[allowed_tensor]

                        k = min(beam_width, len(allowed_list))
                        top_vals, top_ids = torch.topk(masked, k=k)
                        for val, tid_t in zip(top_vals.tolist(), top_ids.tolist()):
                            if val == float("-inf"):
                                continue
                            new_score = score + val
                            if profile.eos_id is not None and tid_t == profile.eos_id:
                                completed.append((_score_seq(new_score, len(tids)), list(tids), list(tstrs)))
                            else:
                                tok_str = profile.token_strings[tid_t]
                                next_beams.append((new_score, tids + [tid_t], tstrs + [tok_str], new_hid))

                    next_beams.sort(key=lambda item: (item[0], tuple(item[2])), reverse=True)
                    beams = next_beams[:beam_width]

                    # Only prune early on raw unnormalized cumulative sums (alpha == 0.0),
                    # where extending sequences strictly decreases score; when alpha > 0.0,
                    # longer extensions divide negative log-prob by a larger denominator.
                    if alpha == 0.0 and len(completed) >= max_completed and beams:
                        completed_sorted = sorted(completed, key=lambda item: item[0], reverse=True)
                        if beams[0][0] <= completed_sorted[beam_width - 1][0]:
                            break

                # Retain active prefixes only if nothing completed cleanly (e.g., tight max_length)
                if not completed and beams:
                    for score, tids, tstrs, _ in beams:
                        completed.append((_score_seq(score, len(tids)), tids, tstrs))

        # Deduplicate completed candidates while keeping highest model score
        best_by_token_tuple: dict[tuple[int, ...], Tuple[float, list[int], list[str]]] = {}
        for score, tids, tstrs in completed:
            key = tuple(tids)
            if key not in best_by_token_tuple or score > best_by_token_tuple[key][0]:
                best_by_token_tuple[key] = (score, tids, tstrs)

        valid_candidates: list[CandidateEvaluation] = []
        rejected_candidates: list[CandidateEvaluation] = []
        seen_sqls: set[str] = set()

        for score, tids, tstrs in sorted(best_by_token_tuple.values(), key=lambda x: x[0], reverse=True):
            cand = self._evaluate_candidate(
                tids, tstrs, score, validator, slot_map=slot_map
            )
            seen_sqls.add(cand.sql)
            if cand.is_valid:
                valid_candidates.append(cand)
            else:
                rejected_candidates.append(cand)

        if valid_candidates:
            valid_candidates.sort(key=lambda c: (c.score, tuple(c.tokens)), reverse=True)
            best = valid_candidates[0]
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return ConstrainedDecodingResult(
                selected_sql=best.sql,
                selected_tokens=best.tokens,
                selected_token_ids=best.token_ids,
                decoding_mode="schema_aware",
                beam_width=beam_width,
                is_valid_sql=best.is_syntax_valid,
                is_schema_valid=True,
                no_valid_candidate=False,
                fallback_used=False,
                validation_error=None,
                candidates_examined=len(valid_candidates) + len(rejected_candidates),
                candidates_rejected=len(rejected_candidates),
                latency_ms=round(latency_ms, 3),
                valid_candidates=valid_candidates,
                rejected_candidates=rejected_candidates,
            )

        # No schema-valid candidate survived constrained search
        if allow_greedy_fallback:
            g_ids, g_toks, _, g_score = self._greedy_decode_raw(
                src_tensor=src_tensor,
                src_lengths=src_lengths,
                max_length=max_length,
            )
            g_eval = self._evaluate_candidate(
                g_ids, g_toks, g_score, validator, slot_map=slot_map
            )
            if g_eval.sql not in seen_sqls:
                if g_eval.is_valid:
                    valid_candidates.append(g_eval)
                else:
                    rejected_candidates.append(g_eval)

            total_examined = len(valid_candidates) + len(rejected_candidates)
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            if g_eval.is_valid:
                return ConstrainedDecodingResult(
                    selected_sql=g_eval.sql,
                    selected_tokens=g_eval.tokens,
                    selected_token_ids=g_eval.token_ids,
                    decoding_mode="schema_aware",
                    beam_width=beam_width,
                    is_valid_sql=g_eval.is_syntax_valid,
                    is_schema_valid=True,
                    no_valid_candidate=False,
                    fallback_used=True,
                    validation_error=None,
                    candidates_examined=total_examined,
                    candidates_rejected=len(rejected_candidates),
                    latency_ms=round(latency_ms, 3),
                    valid_candidates=valid_candidates,
                    rejected_candidates=rejected_candidates,
                )

            primary_err = (
                g_eval.validation_errors[0]
                if g_eval.validation_errors
                else "No schema-compatible candidate satisfied SQLValidator."
            )
            return ConstrainedDecodingResult(
                selected_sql=g_eval.sql,
                selected_tokens=g_eval.tokens,
                selected_token_ids=g_eval.token_ids,
                decoding_mode="schema_aware",
                beam_width=beam_width,
                is_valid_sql=g_eval.is_syntax_valid,
                is_schema_valid=False,
                no_valid_candidate=True,
                fallback_used=True,
                validation_error=f"All {total_examined} candidate(s) rejected; fallback invalid: {primary_err}",
                candidates_examined=total_examined,
                candidates_rejected=len(rejected_candidates),
                latency_ms=round(latency_ms, 3),
                valid_candidates=[],
                rejected_candidates=rejected_candidates,
            )

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        primary_err = (
            rejected_candidates[0].validation_errors[0]
            if rejected_candidates and rejected_candidates[0].validation_errors
            else "No schema-compatible candidate satisfied SQLValidator."
        )
        return ConstrainedDecodingResult(
            selected_sql="",
            selected_tokens=[],
            selected_token_ids=[],
            decoding_mode="schema_aware",
            beam_width=beam_width,
            is_valid_sql=False,
            is_schema_valid=False,
            no_valid_candidate=True,
            fallback_used=False,
            validation_error=f"All {len(rejected_candidates)} candidate(s) rejected: {primary_err}",
            candidates_examined=len(rejected_candidates),
            candidates_rejected=len(rejected_candidates),
            latency_ms=round(latency_ms, 3),
            valid_candidates=[],
            rejected_candidates=rejected_candidates,
        )
