"""
FastAPI Route Handlers for NL2SQL Backend.

Exposes:
- GET  /api/health   -> Check model status and MySQL connectivity
- GET  /api/schema   -> Retrieve inspected database schema metadata
- POST /api/generate -> Generate SQL and perform AST validation (does not execute)
- POST /api/execute  -> Re-validate submitted SQL and execute on MySQL with approval
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status

from src.api.schemas import (
    AppliedRewriteSchema,
    ClarificationCandidateSchema,
    ClarificationOptionSchema,
    ClarificationPayload,
    ColumnInfo,
    DatabaseHealthInfo,
    ExecuteRequest,
    ExecuteResponse,
    ForeignKeyInfo,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    InferenceDiagnostics,
    ModelHealthInfo,
    SchemaResponse,
    TableInfo,
    ValidationSummary,
)
from src.data.clarification import ClarificationResolution
from src.data.pending_review import DEFAULT_PENDING_REVIEW_PATH, PendingReviewQueue
from src.database.config import DatabaseConfig, DatabaseConfigurationError
from src.database.connection import DatabaseConnection, sanitize_db_error
from src.database.schema import DatabaseSchemaInspector
from src.pipeline.orchestrator import NL2SQLPipeline
from src.validation.result import ValidationResult

logger = logging.getLogger("src.api.routes")

router = APIRouter(prefix="/api", tags=["NL2SQL"])


def _to_validation_summary(val_res: ValidationResult) -> ValidationSummary:
    """Helper to convert a ValidationResult dataclass into a Pydantic ValidationSummary."""
    return ValidationSummary(
        is_valid=val_res.is_valid,
        is_syntax_valid=val_res.is_syntax_valid,
        is_permitted_read_only=val_res.is_permitted_read_only,
        is_schema_compatible=val_res.is_schema_compatible,
        is_in_supported_scope=val_res.is_in_supported_scope,
        is_in_model_scope=val_res.is_in_model_scope,
        normalized_sql=val_res.normalized_sql,
        raw_sql=val_res.raw_sql,
        errors=list(val_res.errors),
        warnings=list(val_res.warnings),
        ast_details=dict(val_res.ast_details),
    )


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CHECKPOINT_LABEL = "checkpoints/candidates/phase3_best.pt"


def _resolve_checkpoint_label(pipeline: NL2SQLPipeline) -> str:
    """Returns a sanitized repository-relative checkpoint path when available."""
    inf_pipe = getattr(pipeline, "inference_pipeline", None)
    info = getattr(inf_pipe, "checkpoint_info", None)
    raw_path = info.get("checkpoint_path") if isinstance(info, dict) else None
    if not isinstance(raw_path, str) or not raw_path:
        return _DEFAULT_CHECKPOINT_LABEL
    try:
        return Path(raw_path).resolve().relative_to(_PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(raw_path).name


def _get_pipeline(request: Request) -> NL2SQLPipeline:
    """Retrieves the pre-initialized NL2SQLPipeline from application state."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="NL2SQL pipeline is not initialized or failed to load on startup.",
        )
    return pipeline


def _get_pending_review_queue(request: Request) -> PendingReviewQueue:
    """Retrieves or lazily initializes the injectable PendingReviewQueue on app.state."""
    queue = getattr(request.app.state, "pending_review_queue", None)
    if queue is None:
        queue = PendingReviewQueue(path=DEFAULT_PENDING_REVIEW_PATH)
        request.app.state.pending_review_queue = queue
    return queue


def _to_applied_rewrite_schemas(inf_res) -> list[AppliedRewriteSchema]:
    raw_rewrites = getattr(inf_res, "applied_rewrites", None) or []
    return [
        AppliedRewriteSchema(
            phrase=r.phrase,
            matched_text=r.matched_text,
            canonical=r.canonical,
            operator=r.operator,
            start=r.start,
            end=r.end,
            source=getattr(r, "source", "phrasebook"),
        )
        for r in raw_rewrites
    ]


def _to_clarification_payload(inf_res) -> ClarificationPayload | None:
    clar = getattr(inf_res, "clarification_request", None)
    if clar is None or not getattr(clar, "candidates", None):
        return None
    return ClarificationPayload(
        message=clar.message,
        candidates=[
            ClarificationCandidateSchema(
                phrase=c.phrase,
                slot_token=c.slot_token,
                display_value=c.display_value,
                token_positions=list(c.token_positions),
                options=[
                    ClarificationOptionSchema(
                        operator=o.operator,
                        canonical=o.canonical,
                        label=o.label,
                    )
                    for o in c.options
                ],
            )
            for c in clar.candidates
        ],
    )


# ==============================================================================
# 1. Health & Diagnostics Endpoint
# ==============================================================================

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service Health Check",
    description="Returns operational status of the Seq2Seq model and MySQL database connectivity.",
)
def get_health(request: Request) -> HealthResponse:
    pipeline = getattr(request.app.state, "pipeline", None)
    model_loaded = pipeline is not None

    model_info = ModelHealthInfo(
        loaded=model_loaded,
        checkpoint=_resolve_checkpoint_label(pipeline) if model_loaded else None,
        source_vocab_size=len(pipeline.inference_pipeline.src_vocab) if model_loaded else None,
        target_vocab_size=len(pipeline.inference_pipeline.tgt_vocab) if model_loaded else None,
        device=str(pipeline.inference_pipeline.device) if model_loaded else None,
    )

    # Safely verify database connectivity without leaking credentials
    db_connected = False
    db_name = None
    db_host = None
    db_port = None
    exec_user = None
    mysql_ver = None
    db_err = None

    try:
        # Check execution account configuration
        db_cfg = DatabaseConfig.from_exec_env()
        db_name = db_cfg.database
        db_host = db_cfg.host
        db_port = db_cfg.port
        exec_user = db_cfg.user

        conn = DatabaseConnection(config=db_cfg)
        status_info = conn.verify_connection()
        if status_info.get("connected"):
            db_connected = True
            mysql_ver = status_info.get("mysql_version")
        else:
            db_err = status_info.get("error")
    except DatabaseConfigurationError as err:
        db_err = f"Execution configuration error: {err}"
    except Exception as err:
        db_err = sanitize_db_error(err)

    db_info = DatabaseHealthInfo(
        connected=db_connected,
        database=db_name,
        host=db_host,
        port=db_port,
        exec_user=exec_user,
        mysql_version=mysql_ver,
        error=db_err,
    )

    if model_loaded and db_connected:
        overall_status = "healthy"
    elif model_loaded and not db_connected:
        overall_status = "degraded"
    else:
        overall_status = "unhealthy"

    return HealthResponse(
        status=overall_status,
        model=model_info,
        database=db_info,
    )


# ==============================================================================
# 2. Schema Inspection Endpoint
# ==============================================================================

@router.get(
    "/schema",
    response_model=SchemaResponse,
    summary="Get Database Schema Metadata",
    description="Inspects and returns the live database schema via INFORMATION_SCHEMA.",
)
def get_schema(request: Request) -> SchemaResponse:
    try:
        inspector = DatabaseSchemaInspector()
        schema_meta = inspector.inspect_database()
    except Exception as err:
        clean_err = sanitize_db_error(err)
        logger.error(f"Failed to inspect database schema: {clean_err}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database schema inspection failed: {clean_err}",
        )

    tables_dict: dict[str, TableInfo] = {}
    for t_name, t_meta in schema_meta.tables.items():
        cols = [
            ColumnInfo(
                name=col.name,
                data_type=col.data_type,
                column_type=col.column_type,
                is_nullable=col.is_nullable,
                is_primary_key=col.is_primary_key,
                column_default=col.column_default,
                extra=col.extra,
            )
            for col in t_meta.columns
        ]
        fks = [
            ForeignKeyInfo(
                constraint_name=fk.constraint_name,
                column_name=fk.column_name,
                referenced_table=fk.referenced_table,
                referenced_column=fk.referenced_column,
                update_rule=fk.update_rule,
                delete_rule=fk.delete_rule,
            )
            for fk in t_meta.foreign_keys
        ]
        tables_dict[t_name] = TableInfo(
            table_name=t_name,
            columns=cols,
            primary_keys=list(t_meta.primary_keys),
            foreign_keys=fks,
        )

    return SchemaResponse(
        database_name=schema_meta.database_name,
        canonical_schema=schema_meta.format_schema_summary(),
        table_count=schema_meta.total_tables,
        foreign_key_count=schema_meta.total_foreign_keys,
        tables=tables_dict,
    )


# ==============================================================================
# 3. SQL Generation & AST Validation Endpoint
# ==============================================================================

@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Generate and Validate SQL",
    description="Converts natural language question into SQL and performs AST validation. Does NOT execute.",
)
def generate_sql(request: Request, body: GenerateRequest) -> GenerateResponse:
    pipeline = _get_pipeline(request)
    target_schema = body.schema_override or pipeline.default_schema

    gen_kwargs = {}
    if not body.enable_scope_gate:
        gen_kwargs["enable_scope_gate"] = body.enable_scope_gate
    if body.allow_joins_and_aggregations is not None:
        gen_kwargs["allow_joins_and_aggregations"] = body.allow_joins_and_aggregations
    if not body.enable_clarification:
        gen_kwargs["enable_clarification"] = body.enable_clarification

    parsed_resolutions: list[ClarificationResolution] = []
    if body.clarification_resolutions:
        try:
            for item in body.clarification_resolutions:
                parsed_resolutions.append(
                    ClarificationResolution(
                        phrase=item.phrase,
                        operator=item.operator,
                        skip=item.skip,
                    )
                )
        except (ValueError, TypeError) as err:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid clarification resolution: {err}",
            )
        gen_kwargs["clarification_resolutions"] = parsed_resolutions

    try:
        inf_res = pipeline.generate_sql(
            question=body.question,
            schema=target_schema,
            max_length=body.max_length,
            **gen_kwargs,
        )
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        )
    except Exception as err:
        logger.error(f"Inference error for question '{body.question}': {err}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed: {err}",
        )

    raw_code = getattr(inf_res, "rejection_code", None)
    raw_reason = getattr(inf_res, "rejection_reason", None)
    rejection_code = raw_code if isinstance(raw_code, str) and raw_code else None
    rejection_reason = raw_reason if isinstance(raw_reason, str) and raw_reason else None

    inf_diag = InferenceDiagnostics(
        tokens=list(inf_res.tokens),
        source_tokens=list(inf_res.source_tokens),
        source_unk_count=inf_res.source_unk_count,
        target_unk_count=inf_res.target_unk_count,
    )
    applied_rewrites = _to_applied_rewrite_schemas(inf_res)
    slot_map_out = dict(getattr(inf_res, "slot_map", None) or {})
    masked_q_out = getattr(inf_res, "masked_question", None)

    if rejection_code or rejection_reason:
        reason_msg = rejection_reason or f"Query rejected by scope gate ({rejection_code})."
        val_res = ValidationResult(
            is_valid=False,
            is_syntax_valid=False,
            is_permitted_read_only=False,
            is_schema_compatible=(rejection_code != "OUT_OF_SCHEMA"),
            is_in_supported_scope=(rejection_code != "UNSUPPORTED_CONSTRUCT"),
            is_in_model_scope=(rejection_code != "UNSUPPORTED_CONSTRUCT"),
            normalized_sql=None,
            raw_sql="",
            errors=[reason_msg],
            ast_details={"rejection_code": rejection_code} if rejection_code else {},
        )
        return GenerateResponse(
            question=inf_res.question,
            schema_signature=inf_res.schema,
            generated_sql=None,
            validation=_to_validation_summary(val_res),
            inference_diagnostics=inf_diag,
            stage_reached="rejected",
            can_execute=False,
            rejection_code=rejection_code,
            rejection_reason=reason_msg,
            applied_rewrites=applied_rewrites,
            slot_map=slot_map_out,
            masked_question=masked_q_out,
            error=reason_msg,
        )

    clar_payload = _to_clarification_payload(inf_res)
    if getattr(inf_res, "needs_clarification", False) or clar_payload is not None:
        clar_val = ValidationResult(
            is_valid=False,
            is_syntax_valid=False,
            is_permitted_read_only=False,
            is_schema_compatible=True,
            is_in_supported_scope=True,
            is_in_model_scope=True,
            normalized_sql=None,
            raw_sql="",
            errors=[],
            ast_details={"clarification_required": True},
        )
        return GenerateResponse(
            question=inf_res.question,
            schema_signature=inf_res.schema,
            generated_sql=None,
            validation=_to_validation_summary(clar_val),
            inference_diagnostics=inf_diag,
            stage_reached="needs_clarification",
            can_execute=False,
            clarification=clar_payload,
            applied_rewrites=applied_rewrites,
            slot_map=slot_map_out,
            masked_question=masked_q_out,
            error=None,
        )

    val_res = pipeline.validate_sql(
        sql=inf_res.sql,
        schema=target_schema,
        enforce_model_scope=True,
    )

    validation_summary = _to_validation_summary(val_res)
    stage_reached = "execution_pending" if val_res.is_valid else "validation"
    error_msg = None if val_res.is_valid else val_res.error_message

    # Record ONLY confirmed non-skipped user clarification resolutions that actually applied.
    if parsed_resolutions and stage_reached in {"execution_pending", "validation"}:
        applied_user_phrases = {
            (r.phrase, r.operator)
            for r in applied_rewrites
            if r.source == "user_clarification"
        }
        if applied_user_phrases:
            queue = _get_pending_review_queue(request)
            seen_recorded: set[tuple[str, str]] = set()
            for res in parsed_resolutions:
                if res.skip or res.operator is None:
                    continue
                pair = (res.phrase, res.operator)
                if pair in applied_user_phrases and pair not in seen_recorded:
                    seen_recorded.add(pair)
                    try:
                        queue.record(
                            phrase=res.phrase,
                            operator=res.operator,
                            sample_question=body.question,
                        )
                    except Exception as exc:
                        logger.warning(f"Failed to record pending review entry {pair}: {exc}")

    return GenerateResponse(
        question=inf_res.question,
        schema_signature=inf_res.schema,
        generated_sql=inf_res.sql,
        validation=validation_summary,
        inference_diagnostics=inf_diag,
        stage_reached=stage_reached,
        can_execute=val_res.is_valid,
        applied_rewrites=applied_rewrites,
        slot_map=slot_map_out,
        masked_question=masked_q_out,
        error=error_msg,
    )


# ==============================================================================
# 4. Approved SQL Execution Endpoint
# ==============================================================================

@router.post(
    "/execute",
    response_model=ExecuteResponse,
    summary="Execute Approved SQL Query",
    description="Re-validates submitted SQL on the server and executes it against MySQL with explicit approval.",
)
def execute_sql(request: Request, body: ExecuteRequest) -> ExecuteResponse:
    # 1. Enforce explicit caller approval gate
    if not body.approved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Execution approval required. Set 'approved: true' to execute query against database.",
        )

    pipeline = _get_pipeline(request)
    target_schema = body.schema_override or pipeline.default_schema

    # 2. Mandatory Server-Side Re-Validation (Never trust client-side validation)
    val_res = pipeline.validate_sql(
        sql=body.sql,
        schema=target_schema,
        enforce_model_scope=True,
    )

    validation_summary = _to_validation_summary(val_res)

    if not val_res.is_valid:
        error_detail = val_res.error_message or "Submitted SQL failed server-side validation."
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Execution rejected: {error_detail}",
        )

    # 3. Safe database execution using pre-validated AST
    exec_res = pipeline.execute_sql(
        validation_result=val_res,
        approved=True,
        max_rows=body.max_rows,
    )

    return ExecuteResponse(
        success=exec_res.success,
        executed_sql=exec_res.executed_sql,
        columns=list(exec_res.columns),
        rows=list(exec_res.rows),
        row_count=exec_res.row_count,
        execution_time_ms=exec_res.execution_time_ms,
        is_truncated=exec_res.is_truncated,
        warning=exec_res.warning,
        error=exec_res.error,
        validation=validation_summary,
    )
