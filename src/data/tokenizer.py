"""
Tokenizer module for NL2SQL Seq2Seq Preprocessing.

Provides tokenization for:
1. Encoder input: Combined database schema and natural-language question.
2. Decoder target: SQL query sequences with specialized SQL tokenization.
3. Special tokens and constants for sequence-to-sequence modeling.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Iterable, List, Mapping, Optional

if TYPE_CHECKING:
    from src.data.phrasebook import AppliedRewrite, ComparisonPhrasebook

# Special Token Constants
PAD_TOKEN: str = "<PAD>"
UNK_TOKEN: str = "<UNK>"
SOS_TOKEN: str = "<SOS>"
EOS_TOKEN: str = "<EOS>"
SEP_TOKEN: str = "<SEP>"

# Standard Special Token IDs
PAD_IDX: int = 0
UNK_IDX: int = 1
SOS_IDX: int = 2
EOS_IDX: int = 3

DEFAULT_SPECIAL_TOKENS: list[str] = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]

from src.data.slot_filling import (
    MAX_NUM_SLOTS,
    MAX_STR_SLOTS,
    NUM_SLOT_TOKENS,
    SLOT_TOKENS,
    STR_SLOT_TOKENS,
    LiteralSlotExtractor,
    extract_paired_slots,
    extract_slots,
    rehydrate_slots,
    rehydrate_tokens,
)

# Symbolic comparison operators mapped to canonical words present in src_vocab.
OPERATOR_TEXT_MAP: dict[str, str] = {
    ">=": "greater than or equal to",
    "<=": "less than or equal to",
    "!=": "not equal to",
    "<>": "not equal to",
    ">": "greater than",
    "<": "less than",
    "==": "equal to",
    "=": "equal to",
}

_OPERATOR_NORM_REGEX = re.compile(
    r"(?P<protected><[a-zA-Z0-9_]+>|\[[a-zA-Z0-9_]+\]|'[^']*'|\"[^\"]*\")"
    r"|(?P<op>>=|<=|!=|<>|==|[><=])"
)


def normalize_comparison_operators(text: str) -> str:
    """Normalizes symbolic comparison operators in NL questions to canonical words.

    Preserves bracketed special/slot tags (e.g., ``<SEP>``, ``<NUM_0>``,
    ``<STR_0>``, ``[SEP]``) and quoted string literals verbatim.
    """
    if not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        protected = match.group("protected")
        if protected is not None:
            return protected
        op = match.group("op")
        phrase = OPERATOR_TEXT_MAP.get(op, op)
        return f" {phrase} "

    normalized = _OPERATOR_NORM_REGEX.sub(_replace, text)
    return re.sub(r"[ \t]{2,}", " ", normalized).strip()

# Canonical student database schema string matching training and validation splits
DEFAULT_STUDENT_SCHEMA: str = (
    "students(student_id, name, age, department, cgpa) | "
    "courses(course_id, course_name, credits) | "
    "enrollments(enrollment_id, student_id, course_id, semester, marks)"
)

# Regex patterns for tokenization
# SQL Tokenizer Pattern:
# - Single-quoted string literals: '[^']*'
# - Multi-character operators: >=, <=, !=
# - Single-character symbols/operators: =, >, <, *, ,, (, )
# - Identifiers, keywords, numbers: [\w.]+
SQL_TOKEN_PATTERN: str = r"<[a-zA-Z0-9_]+>|'[^']*'|>=|<=|!=|<>|[=><*(),]|[\w.]+"
_SQL_REGEX = re.compile(SQL_TOKEN_PATTERN)

# Encoder Tokenizer Pattern:
# - Special tags: <...>, [...]
# - Quoted literals: '[^']*'
# - Floating point and integer numbers: \d+(?:\.\d+)?
# - Words / identifiers with optional '&' (e.g. AI&DS, student_id): [a-zA-Z0-9_]+(?:&[a-zA-Z0-9_]+)*
# - Multi-char operators: >=, <=, !=
# - Punctuation and symbols: [=><*(),|?.\-']
ENCODER_TOKEN_PATTERN: str = (
    r"<[a-zA-Z0-9_]+>|"
    r"\[[a-zA-Z0-9_]+\]|"
    r"'[^']*'|"
    r"\d+(?:\.\d+)?|"
    r"[a-zA-Z0-9_]+(?:&[a-zA-Z0-9_]+)*|"
    r">=|<=|!=|"
    r"[=><*(),|?.\-']"
)
_ENCODER_REGEX = re.compile(ENCODER_TOKEN_PATTERN)


def combine_schema_and_question(schema: str, question: str, sep: str = SEP_TOKEN) -> str:
    """
    Combines the database schema and natural language question into a single encoder input.
    
    Args:
        schema: Database schema representation.
        question: Natural language question.
        sep: Separator token between schema and question.
        
    Returns:
        Combined string.
    """
    schema_clean = schema.strip()
    question_clean = question.strip()
    return f"{schema_clean} {sep} {question_clean}"


def tokenize_encoder(
    text: str,
    lowercase: bool = True,
    normalize_operators: bool = True,
) -> list[str]:
    """
    Tokenizes natural language text combined with schema for the encoder.
    
    Args:
        text: Input string (e.g. schema + separator + question).
        lowercase: Whether to lowercase regular tokens (special tokens like <...> or [...] preserved).
        normalize_operators: Whether to normalize symbolic comparison operators
            (e.g., ``>=``, ``<=``, ``!=``, ``<>``, ``>``, ``<``, ``=``) into
            canonical natural-language phrases prior to tokenization.
        
    Returns:
        List of string tokens.
    """
    if normalize_operators:
        text = normalize_comparison_operators(text)
    raw_tokens = _ENCODER_REGEX.findall(text)
    if not lowercase:
        return raw_tokens

    tokens: list[str] = []
    for token in raw_tokens:
        if (token.startswith("<") and token.endswith(">")) or (token.startswith("[") and token.endswith("]")):
            tokens.append(token)
        else:
            tokens.append(token.lower())
    return tokens


def tokenize_sql(sql_str: str) -> list[str]:
    """
    Tokenizes a SQL query for the decoder target.
    
    Preserves SQL keywords, identifiers, comparison operators, and quoted string literals.
    
    Args:
        sql_str: The raw SQL query string.
        
    Returns:
        List of SQL token strings.
    """
    return _SQL_REGEX.findall(sql_str.strip())


SQL_FUNCTION_NAMES: frozenset[str] = frozenset({
    "COUNT",
    "AVG",
    "SUM",
    "MIN",
    "MAX",
    "ABS",
    "ROUND",
    "CEIL",
    "FLOOR",
    "LOWER",
    "UPPER",
    "TRIM",
    "LENGTH",
    "CONCAT",
    "COALESCE",
})


def detokenize_sql(tokens: Iterable[str]) -> str:
    """
    Reconstructs a clean SQL string from a sequence of SQL tokens.

    Args:
        tokens: Sequence of SQL token strings.

    Returns:
        Formatted SQL string.
    """
    special_no_pre_space = {",", ")"}
    special_no_post_space = {"("}

    result: list[str] = []
    for token in tokens:
        # Filter out special non-SQL tokens if present
        if token in {PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN}:
            continue
        if not result:
            result.append(token)
            continue

        last = result[-1].strip()
        is_func_open = token == "(" and last.upper() in SQL_FUNCTION_NAMES
        if token in special_no_pre_space or last in special_no_post_space or is_func_open:
            result.append(token)
        else:
            result.append(" " + token)

    return "".join(result)


class NL2SQLTokenizer:
    """
    Unified tokenizer object for NL2SQL Seq2Seq model.
    Maintains distinct pipelines for encoder inputs and decoder targets.
    """

    def __init__(
        self,
        lowercase_encoder: bool = True,
        sep_token: str = SEP_TOKEN,
        normalize_operators: bool = True,
        use_phrasebook: bool = True,
        phrasebook: Optional[ComparisonPhrasebook] = None,
    ) -> None:
        self.lowercase_encoder = lowercase_encoder
        self.sep_token = sep_token
        self.normalize_operators = normalize_operators
        self.use_phrasebook = bool(use_phrasebook)
        self._phrasebook: Optional[ComparisonPhrasebook] = phrasebook
        if self.use_phrasebook and self._phrasebook is None:
            from src.data.phrasebook import ComparisonPhrasebook, DEFAULT_PHRASEBOOK_PATH

            self._phrasebook = ComparisonPhrasebook.load(DEFAULT_PHRASEBOOK_PATH)

    @property
    def phrasebook(self) -> Optional[ComparisonPhrasebook]:
        return self._phrasebook

    def normalize_question_with_trace(
        self, question: str
    ) -> tuple[str, list[AppliedRewrite]]:
        """Normalize symbolic operators and phrasebook synonyms on question text only.

        Runs ``normalize_comparison_operators()`` first, then applies the active
        phrasebook when ``use_phrasebook=True``. Never runs on schema prefixes
        or target SQL.
        """
        text = (
            normalize_comparison_operators(question)
            if self.normalize_operators
            else question
        )
        if not self.use_phrasebook or self._phrasebook is None:
            return text, []
        return self._phrasebook.apply(text)

    def normalize_question_operators(self, question: str) -> str:
        """Normalize symbolic comparison operators and phrasebook phrases in a question."""
        normalized, _ = self.normalize_question_with_trace(question)
        return normalized

    def combine(self, schema: str, question: str) -> str:
        """Combine schema and question using the configured separator."""
        return combine_schema_and_question(schema, question, sep=self.sep_token)

    def tokenize_encoder(self, text: str) -> list[str]:
        """Tokenize encoder input text."""
        return tokenize_encoder(
            text,
            lowercase=self.lowercase_encoder,
            normalize_operators=self.normalize_operators,
        )

    def tokenize_encoder_record(self, schema: str, question: str) -> list[str]:
        """Combine and tokenize schema + question for an encoder input."""
        normalized_q = self.normalize_question_operators(question)
        combined = self.combine(schema, normalized_q)
        return self.tokenize_encoder(combined)

    def tokenize_sql(self, sql_str: str) -> list[str]:
        """Tokenize SQL query string for decoder targets."""
        return tokenize_sql(sql_str)

    def detokenize_sql(self, tokens: Iterable[str]) -> str:
        """Reconstruct SQL string from tokens."""
        return detokenize_sql(tokens)

    @staticmethod
    def extract_slots(
        text: str,
        extractor: Optional[LiteralSlotExtractor] = None,
    ) -> tuple[str, dict[str, str]]:
        """Extract typed literal placeholders from natural-language text."""
        if extractor is not None:
            return extractor.extract_slots(text)
        return extract_slots(text)

    @staticmethod
    def rehydrate_slots(
        sql: str,
        slot_map: Optional[Mapping[str, str]],
    ) -> str:
        """Re-hydrate typed literal placeholders inside a SQL query string."""
        return rehydrate_slots(sql, slot_map)
