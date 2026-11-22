"""
SQL Validation and Read-Only Safety Layer.

Provides AST-based SQL validation, schema compatibility checks,
read-only permission verification, and model capability boundary enforcement.
"""

from src.validation.result import ValidationResult
from src.validation.scope_gate import (
    CODE_OUT_OF_SCHEMA,
    CODE_UNSUPPORTED_CONSTRUCT,
    QueryScopeGate,
    ScopeCheckResult,
)
from src.validation.validator import SQLValidator, normalize_schema, validate_sql

__all__ = [
    "ValidationResult",
    "SQLValidator",
    "validate_sql",
    "normalize_schema",
    "QueryScopeGate",
    "ScopeCheckResult",
    "CODE_OUT_OF_SCHEMA",
    "CODE_UNSUPPORTED_CONSTRUCT",
]
