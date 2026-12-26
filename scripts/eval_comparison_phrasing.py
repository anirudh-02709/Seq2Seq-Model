"""Read-only baseline evaluator for the frozen comparison-phrasing benchmark.

Loads ``checkpoints/candidates/phase3_best.pt`` via ``NL2SQLInferencePipeline``,
runs all items in ``data/benchmarks/comparison_phrasing_eval.jsonl`` without
modifying any model weights, code, or database state, checks ``<UNK>`` token
mapping, evaluates canonical AST exact match (including JOIN/GROUP BY/HAVING),
runs live MySQL 8 read-only execution comparison when available, classifies
failure modes, prints a category summary table, and writes full per-item JSON
results to ``data/benchmarks/comparison_phrasing_baseline.json``.
"""

from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import sqlglot
from sqlglot import exp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.tokenizer import DEFAULT_STUDENT_SCHEMA, NL2SQLTokenizer, SEP_TOKEN, UNK_IDX
from src.database.config import DatabaseConfig
from src.database.connection import DatabaseConnection
from src.database.executor import SQLExecutor
from src.evaluation.comparator import ExecutionComparator
from src.inference.pipeline import NL2SQLInferencePipeline
from src.validation.validator import SQLValidator

COMPARISON_NODE_TYPES = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
)

OP_SYMBOL_MAP: dict[type[exp.Expression], str] = {
    exp.EQ: "=",
    exp.NEQ: "!=",
    exp.GT: ">",
    exp.GTE: ">=",
    exp.LT: "<",
    exp.LTE: "<=",
}

CATEGORY_ORDER: list[str] = [
    "control_symbolic_and_known",
    "varied_english_synonyms",
    "unk_candidate_phrases",
    "negative_trap_cases",
]

FAILURE_MODES: list[str] = [
    "PASS",
    "WRONG_OP",
    "WRONG_CLAUSE_OR_COL",
    "TRAP_BROKEN",
    "REJECTED",
    "ERROR",
]


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_number_str(raw: str) -> str:
    try:
        d = decimal.Decimal(raw).normalize()
        # Avoid scientific notation like 1E+2 for integers such as 100
        return format(d, "f")
    except decimal.InvalidOperation:
        return raw


def _canonicalize_expr(node: Optional[exp.Expression], mask_ops: bool = False) -> str:
    if node is None:
        return ""
    if isinstance(node, exp.Paren):
        return _canonicalize_expr(node.this, mask_ops=mask_ops)
    if isinstance(node, exp.And):
        parts = sorted(
            [
                _canonicalize_expr(node.left, mask_ops=mask_ops),
                _canonicalize_expr(node.right, mask_ops=mask_ops),
            ]
        )
        return f"AND({', '.join(parts)})"
    if isinstance(node, exp.Or):
        parts = sorted(
            [
                _canonicalize_expr(node.left, mask_ops=mask_ops),
                _canonicalize_expr(node.right, mask_ops=mask_ops),
            ]
        )
        return f"OR({', '.join(parts)})"
    if isinstance(node, COMPARISON_NODE_TYPES):
        lhs = _canonicalize_expr(node.left, mask_ops=mask_ops)
        rhs = _canonicalize_expr(node.right, mask_ops=mask_ops)
        op_name = "<OP>" if mask_ops else OP_SYMBOL_MAP[type(node)]
        # Symmetric operators (=, !=) normalize operand order for canonical comparison
        if type(node) in (exp.EQ, exp.NEQ):
            pair = sorted([lhs, rhs])
            return f"({pair[0]} {op_name} {pair[1]})"
        return f"({lhs} {op_name} {rhs})"
    if isinstance(node, exp.Literal):
        if node.is_number:
            return f"NUM({_normalize_number_str(node.this)})"
        return f"STR({node.this!r})"
    if isinstance(node, exp.Star):
        return "*"
    if isinstance(node, exp.Column):
        return " ".join(node.sql(dialect="mysql").lower().split())
    if isinstance(node, exp.Count):
        return f"count({_canonicalize_expr(node.this, mask_ops=mask_ops)})"
    if isinstance(node, (exp.Min, exp.Max, exp.Avg, exp.Sum)):
        return f"{type(node).__name__.lower()}({_canonicalize_expr(node.this, mask_ops=mask_ops)})"
    return " ".join(node.sql(dialect="mysql").lower().split())


def extract_full_canonical_ast(sql: str, mask_ops: bool = False) -> Optional[dict[str, Any]]:
    """Extracts canonicalized AST signature covering all Phase 3 clauses."""
    if not sql or not sql.strip():
        return None
    try:
        parsed = sqlglot.parse_one(sql.strip(), read="mysql")
    except Exception:
        return None
    if not isinstance(parsed, exp.Select):
        return None

    from_clause = parsed.args.get("from_")
    from_table = (
        " ".join(from_clause.this.sql(dialect="mysql").lower().split())
        if from_clause and from_clause.this
        else ""
    )

    joins: list[str] = []
    for j in parsed.args.get("joins") or []:
        j_kind = (j.args.get("kind") or "").lower()
        j_side = (j.args.get("side") or "").lower()
        j_table = " ".join(j.this.sql(dialect="mysql").lower().split()) if j.this else ""
        j_on = _canonicalize_expr(j.args.get("on"), mask_ops=mask_ops)
        joins.append(f"{j_side} {j_kind} join {j_table} on {j_on}".strip())
    joins.sort()

    select_exprs = sorted(_canonicalize_expr(e, mask_ops=mask_ops) for e in parsed.expressions)

    where_node = parsed.args.get("where")
    where_sig = _canonicalize_expr(where_node.this, mask_ops=mask_ops) if where_node and where_node.this else ""

    group_node = parsed.args.get("group")
    group_exprs = (
        sorted(_canonicalize_expr(e, mask_ops=mask_ops) for e in group_node.expressions)
        if group_node
        else []
    )

    having_node = parsed.args.get("having")
    having_sig = _canonicalize_expr(having_node.this, mask_ops=mask_ops) if having_node and having_node.this else ""

    order_node = parsed.args.get("order")
    order_exprs: list[tuple[str, str]] = []
    if order_node:
        for ordered in order_node.expressions:
            col = _canonicalize_expr(ordered.this, mask_ops=mask_ops)
            direction = "DESC" if ordered.args.get("desc") else "ASC"
            order_exprs.append((col, direction))

    limit_node = parsed.args.get("limit")
    limit_val = None
    if limit_node and limit_node.expression is not None:
        raw_lim = limit_node.expression.name or limit_node.expression.sql(dialect="mysql")
        try:
            limit_val = int(raw_lim)
        except ValueError:
            limit_val = str(raw_lim).strip()

    return {
        "from": from_table,
        "joins": joins,
        "select": select_exprs,
        "where": where_sig,
        "group": group_exprs,
        "having": having_sig,
        "order": order_exprs,
        "limit": limit_val,
    }


def extract_comparison_ops(sql: str) -> list[str]:
    try:
        parsed = sqlglot.parse_one(sql.strip(), read="mysql")
    except Exception:
        return []
    ops: list[str] = []
    for clause_key in ("where", "having"):
        clause = parsed.args.get(clause_key)
        if clause and clause.this:
            for node in clause.this.find_all(*COMPARISON_NODE_TYPES):
                ops.append(f"{clause_key.upper()}:{OP_SYMBOL_MAP[type(node)]}")
    return ops


def classify_failure_mode(
    category: str,
    stage_reached: str,
    gold_sql: str,
    pred_sql: str,
    exact_match: bool,
    is_valid_ast: bool,
    is_valid_schema: bool,
) -> str:
    if stage_reached == "rejected":
        return "REJECTED"
    if exact_match:
        return "PASS"
    if not pred_sql or not is_valid_ast or not is_valid_schema:
        return "ERROR"
    if category == "negative_trap_cases":
        return "TRAP_BROKEN"

    gold_masked = extract_full_canonical_ast(gold_sql, mask_ops=True)
    pred_masked = extract_full_canonical_ast(pred_sql, mask_ops=True)
    if gold_masked is not None and pred_masked is not None and gold_masked == pred_masked:
        return "WRONG_OP"
    return "WRONG_CLAUSE_OR_COL"


def find_unk_tokens(tokens: list[str], src_vocab: Any) -> list[dict[str, Any]]:
    unk_entries: list[dict[str, Any]] = []
    token_ids = src_vocab.to_indices(tokens, add_sos=False, add_eos=False)
    for pos, (tok, tid) in enumerate(zip(tokens, token_ids)):
        if tid == UNK_IDX:
            unk_entries.append({"position": pos, "token": tok})
    return unk_entries


def init_execution_comparator() -> tuple[Optional[ExecutionComparator], dict[str, Any]]:
    try:
        cfg = DatabaseConfig.from_exec_env()
        conn = DatabaseConnection(config=cfg)
        info = conn.verify_connection()
        if not info.get("connected"):
            return None, {"connected": False, "error": info.get("error")}
        executor = SQLExecutor(connection=conn, config=cfg)
        validator = SQLValidator(schema=DEFAULT_STUDENT_SCHEMA, enforce_model_scope=True)
        comparator = ExecutionComparator(executor=executor, validator=validator)
        return comparator, {
            "connected": True,
            "database": info.get("database"),
            "mysql_version": info.get("mysql_version"),
            "user": info.get("user"),
        }
    except Exception as exc:
        return None, {"connected": False, "error": str(exc)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate NL2SQL baseline on frozen comparison-phrasing benchmark."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/candidates/phase3_best.pt",
        help="Path to checkpoint file.",
    )
    parser.add_argument(
        "--benchmark-file",
        type=str,
        default="data/benchmarks/comparison_phrasing_eval.jsonl",
        help="Path to frozen benchmark JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/benchmarks/comparison_phrasing_baseline.json",
        help="Path to write JSON results.",
    )
    parser.add_argument(
        "--decoding-mode",
        type=str,
        choices=["schema_aware", "greedy"],
        default="schema_aware",
        help="Decoding mode passed to NL2SQLInferencePipeline.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=5,
        help="Beam width for schema_aware decoding.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=60,
        help="Maximum generation length.",
    )
    parser.add_argument(
        "--no-phrasebook",
        action="store_true",
        help="Disable active comparison phrasebook during evaluation.",
    )
    return parser.parse_args()


def print_summary_table(
    category_stats: dict[str, dict[str, Any]],
    overall: dict[str, Any],
    unk_counter: Counter[str],
    db_status: dict[str, Any],
    phrasebook_enabled: bool,
) -> None:
    pb_label = "ENABLED" if phrasebook_enabled else "DISABLED"
    print(f"\n=== COMPARISON-PHRASING BASELINE SUMMARY (phrasebook={pb_label}) ===")
    print(
        f"Live MySQL 8: {'CONNECTED (' + str(db_status.get('database')) + ', v' + str(db_status.get('mysql_version')) + ', user=' + str(db_status.get('user')) + ')' if db_status.get('connected') else 'UNAVAILABLE (' + str(db_status.get('error')) + ')'}"
    )
    header = (
        f"{'Category':<28} {'N':>3} {'EM':>8} {'Exec':>8} {'OpMatch':>8} {'UNK>0':>6} "
        f"{'PASS':>5} {'W_OP':>5} {'W_CL':>5} {'TRAP':>5} {'REJ':>4} {'ERR':>4}"
    )
    print(header)
    print("-" * len(header))
    for cat in CATEGORY_ORDER:
        s = category_stats[cat]
        em_str = f"{s['exact_match_count']}/{s['total']}"
        op_str = f"{s['operator_match_count']}/{s['total']}"
        exec_str = (
            f"{s['execution_match_count']}/{s['total']}"
            if db_status.get("connected")
            else "N/A"
        )
        fm = s["failure_modes"]
        print(
            f"{cat:<28} {s['total']:>3} {em_str:>8} {exec_str:>8} {op_str:>8} {s['items_with_unk']:>6} "
            f"{fm.get('PASS', 0):>5} {fm.get('WRONG_OP', 0):>5} {fm.get('WRONG_CLAUSE_OR_COL', 0):>5} "
            f"{fm.get('TRAP_BROKEN', 0):>5} {fm.get('REJECTED', 0):>4} {fm.get('ERROR', 0):>4}"
        )
    print("-" * len(header))
    em_all = f"{overall['exact_match_count']}/{overall['total']}"
    op_all = f"{overall['operator_match_count']}/{overall['total']}"
    exec_all = (
        f"{overall['execution_match_count']}/{overall['total']}"
        if db_status.get("connected")
        else "N/A"
    )
    fm_all = overall["failure_modes"]
    print(
        f"{'OVERALL':<28} {overall['total']:>3} {em_all:>8} {exec_all:>8} {op_all:>8} {overall['items_with_unk']:>6} "
        f"{fm_all.get('PASS', 0):>5} {fm_all.get('WRONG_OP', 0):>5} {fm_all.get('WRONG_CLAUSE_OR_COL', 0):>5} "
        f"{fm_all.get('TRAP_BROKEN', 0):>5} {fm_all.get('REJECTED', 0):>4} {fm_all.get('ERROR', 0):>4}"
    )
    print(f"\nExact Match Rate: {overall['exact_match_rate']:.1%}")
    print(f"Operator Match Rate: {overall['operator_match_rate']:.1%}")
    if db_status.get("connected"):
        print(f"Execution Match Rate: {overall['execution_match_rate']:.1%}")
    else:
        print("Execution Match Rate: N/A (MySQL unavailable)")

    print(f"\nObserved <UNK> tokens across all {overall['total']} items ({len(unk_counter)} unique):")
    if unk_counter:
        for tok, count in sorted(unk_counter.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {tok!r}: {count}")
    else:
        print("  (none)")


def main() -> int:
    args = parse_args()
    benchmark_path = (PROJECT_ROOT / args.benchmark_file).resolve() if not Path(args.benchmark_file).is_absolute() else Path(args.benchmark_file)
    checkpoint_path = (PROJECT_ROOT / args.checkpoint).resolve() if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    output_path = (PROJECT_ROOT / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)

    if not benchmark_path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {benchmark_path}")

    items = [
        json.loads(line)
        for line in benchmark_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    phrasebook_enabled = not args.no_phrasebook
    pipeline = NL2SQLInferencePipeline.from_checkpoint(
        checkpoint_path=checkpoint_path,
        decoding_mode=args.decoding_mode,
        beam_width=args.beam_width,
        enable_scope_gate=True,
        allow_joins_and_aggregations=True,
        enable_clarification=False,
    )
    pipeline.tokenizer = NL2SQLTokenizer(use_phrasebook=phrasebook_enabled)
    pipeline.model.tokenizer = pipeline.tokenizer
    pipeline.constrained_decoder.tokenizer = pipeline.tokenizer
    validator = SQLValidator(schema=DEFAULT_STUDENT_SCHEMA, enforce_model_scope=True)
    exec_comp, db_status = init_execution_comparator()

    results: list[dict[str, Any]] = []
    unk_counter: Counter[str] = Counter()
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item in items:
        qid = item["id"]
        category = item["category"]
        question = item["question"]
        gold_sql = item["gold_sql"]

        try:
            inf_res = pipeline.predict(
                question=question,
                schema=DEFAULT_STUDENT_SCHEMA,
                max_length=args.max_length,
            )
            masked_question = inf_res.masked_question
            slot_map = dict(inf_res.slot_map)
            encoded_tokens = list(inf_res.source_tokens)
            pred_sql = inf_res.sql or ""
            rejection_code = inf_res.rejection_code
            rejection_reason = inf_res.rejection_reason

            # Compute UNK tokens even if scope gate rejected early (by inspecting raw tokenized masked question)
            if encoded_tokens:
                if SEP_TOKEN in encoded_tokens:
                    sep_idx = encoded_tokens.index(SEP_TOKEN)
                    encoded_question_tokens = encoded_tokens[sep_idx + 1 :]
                else:
                    encoded_question_tokens = encoded_tokens
                unk_details = find_unk_tokens(encoded_tokens, pipeline.src_vocab)
                unk_words = [entry["token"] for entry in unk_details]
            else:
                mq, _ = pipeline.slot_extractor.extract_slots(question)
                masked_question = mq
                enc_for_diag = pipeline.tokenizer.tokenize_encoder_record(
                    DEFAULT_STUDENT_SCHEMA, mq
                )
                sep_idx = enc_for_diag.index(SEP_TOKEN) if SEP_TOKEN in enc_for_diag else -1
                encoded_question_tokens = enc_for_diag[sep_idx + 1 :]
                unk_details = find_unk_tokens(enc_for_diag, pipeline.src_vocab)
                unk_words = [entry["token"] for entry in unk_details]

            for w in unk_words:
                unk_counter[w] += 1

            if inf_res.is_rejected:
                stage_reached = "rejected"
                val_is_valid = False
                val_errors = [rejection_reason] if rejection_reason else []
                is_valid_ast = False
                exact_match = False
                execution_match: Optional[bool] = False if exec_comp is not None else None
                gold_rows = None
                pred_rows = None
                exec_error = None
            else:
                val_res = validator.validate(pred_sql)
                val_is_valid = val_res.is_valid
                val_errors = list(val_res.errors)
                stage_reached = "execution_pending" if val_is_valid else "validation"

                gold_ast = extract_full_canonical_ast(gold_sql)
                pred_ast = extract_full_canonical_ast(pred_sql)
                is_valid_ast = pred_ast is not None
                exact_match = bool(gold_ast is not None and pred_ast is not None and gold_ast == pred_ast)

                gold_rows = None
                pred_rows = None
                exec_error = None
                if exec_comp is not None:
                    has_order_by = bool(gold_ast and gold_ast.get("order"))
                    exec_res = exec_comp.execute_and_compare(
                        ref_sql=gold_sql,
                        pred_sql=pred_sql,
                        is_pred_valid=val_is_valid,
                        has_order_by=has_order_by,
                    )
                    execution_match = bool(exec_res.results_match)
                    gold_rows = exec_res.ref_row_count
                    pred_rows = exec_res.pred_row_count
                    exec_error = exec_res.failure_reason or exec_res.pred_error or exec_res.ref_error
                else:
                    execution_match = None

            failure_mode = classify_failure_mode(
                category=category,
                stage_reached=stage_reached,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                exact_match=exact_match,
                is_valid_ast=is_valid_ast,
                is_valid_schema=val_is_valid,
            )

            record: dict[str, Any] = {
                "id": qid,
                "category": category,
                "question": question,
                "gold_sql": gold_sql,
                "expected_operator_or_construct": item.get("expected_operator_or_construct"),
                "notes": item.get("notes"),
                "masked_question": masked_question,
                "slot_map": slot_map,
                "encoded_tokens": encoded_tokens,
                "encoded_question_tokens": encoded_question_tokens,
                "unk_tokens": unk_words,
                "unk_positions": unk_details,
                "source_unk_count": len(unk_words),
                "predicted_sql": pred_sql,
                "stage_reached": stage_reached,
                "rejection_code": rejection_code,
                "rejection_reason": rejection_reason,
                "validation_valid": val_is_valid,
                "validation_errors": val_errors,
                "gold_ops": extract_comparison_ops(gold_sql),
                "pred_ops": extract_comparison_ops(pred_sql) if pred_sql else [],
                "operator_match": extract_comparison_ops(gold_sql)
                == (extract_comparison_ops(pred_sql) if pred_sql else []),
                "exact_match": exact_match,
                "execution_match": execution_match,
                "gold_row_count": gold_rows,
                "pred_row_count": pred_rows,
                "execution_error": exec_error,
                "failure_mode": failure_mode,
            }
        except Exception as exc:
            record = {
                "id": qid,
                "category": category,
                "question": question,
                "gold_sql": gold_sql,
                "expected_operator_or_construct": item.get("expected_operator_or_construct"),
                "notes": item.get("notes"),
                "masked_question": None,
                "slot_map": {},
                "encoded_tokens": [],
                "encoded_question_tokens": [],
                "unk_tokens": [],
                "unk_positions": [],
                "source_unk_count": 0,
                "predicted_sql": "",
                "stage_reached": "error",
                "rejection_code": None,
                "rejection_reason": None,
                "validation_valid": False,
                "validation_errors": [f"{type(exc).__name__}: {exc}"],
                "gold_ops": extract_comparison_ops(gold_sql),
                "pred_ops": [],
                "operator_match": False,
                "exact_match": False,
                "execution_match": False if exec_comp is not None else None,
                "gold_row_count": None,
                "pred_row_count": None,
                "execution_error": str(exc),
                "failure_mode": "ERROR",
            }

        results.append(record)
        by_cat[category].append(record)

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(rows)
        em_count = sum(1 for r in rows if r["exact_match"])
        op_count = sum(1 for r in rows if r["operator_match"])
        exec_count = sum(1 for r in rows if r["execution_match"] is True)
        unk_items = sum(1 for r in rows if r["source_unk_count"] > 0)
        fm_counts = Counter(r["failure_mode"] for r in rows)
        return {
            "total": total,
            "exact_match_count": em_count,
            "exact_match_rate": round(em_count / total, 4) if total else 0.0,
            "operator_match_count": op_count,
            "operator_match_rate": round(op_count / total, 4) if total else 0.0,
            "execution_match_count": exec_count if db_status.get("connected") else None,
            "execution_match_rate": (
                round(exec_count / total, 4)
                if (total and db_status.get("connected"))
                else None
            ),
            "items_with_unk": unk_items,
            "failure_modes": {k: fm_counts.get(k, 0) for k in FAILURE_MODES},
        }

    category_stats = {cat: _summarize(by_cat.get(cat, [])) for cat in CATEGORY_ORDER}
    overall_stats = _summarize(results)

    payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark_file": args.benchmark_file,
            "benchmark_sha256": sha256_file(benchmark_path),
            "checkpoint": args.checkpoint,
            "src_vocab_size": len(pipeline.src_vocab),
            "tgt_vocab_size": len(pipeline.tgt_vocab),
            "decoding_mode": args.decoding_mode,
            "beam_width": args.beam_width,
            "max_length": args.max_length,
            "phrasebook_enabled": phrasebook_enabled,
            "mysql": db_status,
        },
        "overall": overall_stats,
        "by_category": category_stats,
        "observed_unk_tokens": dict(sorted(unk_counter.items(), key=lambda kv: (-kv[1], kv[0]))),
        "items": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print_summary_table(category_stats, overall_stats, unk_counter, db_status, phrasebook_enabled)
    print(f"\nSaved full baseline JSON to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
