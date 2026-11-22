"""Consolidated tests for SQLValidator, read-only safety, scope enforcement, and schema checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.schema import ColumnMetadata, DatabaseSchemaMetadata, TableMetadata
from src.validation.result import ValidationResult
from src.validation.scope_gate import (
    CODE_OUT_OF_SCHEMA,
    CODE_UNSUPPORTED_CONSTRUCT,
    QueryScopeGate,
)
from src.validation.validator import SQLValidator, validate_sql

TEST_SCHEMA_DICT = {
    "students": ["student_id", "name", "age", "department", "cgpa"],
    "courses": ["course_id", "course_name", "credits", "department"],
    "enrollments": ["enrollment_id", "student_id", "course_id", "semester", "marks"],
}

CANONICAL_SCHEMA_STRING = (
    "students(student_id, name, age, department, cgpa) | "
    "courses(course_id, course_name, credits, department) | "
    "enrollments(enrollment_id, student_id, course_id, semester, marks)"
)


def create_mock_schema_metadata() -> DatabaseSchemaMetadata:
    return DatabaseSchemaMetadata(
        database_name="nl2sql_student_db",
        tables={
            "students": TableMetadata(
                name="students",
                columns=[
                    ColumnMetadata(name="student_id", data_type="int", column_type="int(11)", is_nullable=False, is_primary_key=True),
                    ColumnMetadata(name="name", data_type="varchar", column_type="varchar(100)", is_nullable=False),
                    ColumnMetadata(name="age", data_type="int", column_type="int(11)", is_nullable=False),
                    ColumnMetadata(name="department", data_type="varchar", column_type="varchar(50)", is_nullable=False),
                    ColumnMetadata(name="cgpa", data_type="decimal", column_type="decimal(3,2)", is_nullable=True),
                ],
                primary_keys=["student_id"],
            ),
            "courses": TableMetadata(
                name="courses",
                columns=[
                    ColumnMetadata(name="course_id", data_type="int", column_type="int(11)", is_nullable=False, is_primary_key=True),
                    ColumnMetadata(name="course_name", data_type="varchar", column_type="varchar(100)", is_nullable=False),
                    ColumnMetadata(name="credits", data_type="int", column_type="int(11)", is_nullable=False),
                    ColumnMetadata(name="department", data_type="varchar", column_type="varchar(50)", is_nullable=False),
                ],
                primary_keys=["course_id"],
            ),
            "enrollments": TableMetadata(
                name="enrollments",
                columns=[
                    ColumnMetadata(name="enrollment_id", data_type="int", column_type="int(11)", is_nullable=False, is_primary_key=True),
                    ColumnMetadata(name="student_id", data_type="int", column_type="int(11)", is_nullable=False),
                    ColumnMetadata(name="course_id", data_type="int", column_type="int(11)", is_nullable=False),
                    ColumnMetadata(name="semester", data_type="varchar", column_type="varchar(20)", is_nullable=False),
                    ColumnMetadata(name="marks", data_type="decimal", column_type="decimal(5,2)", is_nullable=True),
                ],
                primary_keys=["enrollment_id"],
            ),
        },
    )


class TestSQLValidation(unittest.TestCase):
    """Covers read-only safety, AST syntax, model-scope boundaries, and schema checks."""

    def setUp(self) -> None:
        self.validator = SQLValidator(schema=TEST_SCHEMA_DICT, enforce_scope=True)

    def test_valid_in_scope_queries_and_normalization(self) -> None:
        valid_queries = [
            "SELECT * FROM students",
            "SELECT student_id, name, cgpa FROM students",
            "SELECT name FROM students WHERE age > 20",
            "SELECT name FROM students WHERE cgpa >= 8.5",
            "SELECT name FROM students WHERE age < 25 AND cgpa <= 9.0",
            "SELECT name FROM students WHERE department != 'ME' AND department <> 'ECE'",
            "SELECT name, department FROM students WHERE (department = 'CSE' OR department = 'AI&DS') AND cgpa > 8.0",
            "SELECT name, cgpa FROM students ORDER BY cgpa ASC",
            "SELECT name, age FROM students ORDER BY age DESC LIMIT 5",
            "SELECT students.name, students.age FROM students WHERE students.cgpa > 7.5",
            "sElEcT NaMe FROM sTuDeNtS;",
            "SELECT name FROM students -- fetch names",
            "SELECT /* col */ name FROM /* tbl */ students",
        ]
        for q in valid_queries:
            with self.subTest(query=q):
                res = validate_sql(q, schema=TEST_SCHEMA_DICT)
                self.assertTrue(res.is_valid, f"Unexpected error for '{q}': {res.errors}")
                self.assertTrue(res.is_syntax_valid)
                self.assertTrue(res.is_permitted_read_only)
                self.assertTrue(res.is_schema_compatible)
                self.assertTrue(res.is_in_supported_scope)
                self.assertTrue(res.is_in_model_scope)
                self.assertNotIn(";", res.normalized_sql or "")

    def test_forbidden_mutations_ddl_locks_into_and_multi_statements(self) -> None:
        forbidden = [
            ("INSERT INTO students (student_id, name) VALUES (101, 'Alice')", "Only single read-only SELECT"),
            ("UPDATE students SET cgpa = 9.5 WHERE student_id = 1", "Only single read-only SELECT"),
            ("DELETE FROM students WHERE student_id = 1", "Only single read-only SELECT"),
            ("DROP TABLE students", "Only single read-only SELECT"),
            ("ALTER TABLE students ADD COLUMN email VARCHAR(100)", "Only single read-only SELECT"),
            ("CREATE TABLE test (id INT)", "Only single read-only SELECT"),
            ("TRUNCATE TABLE students", "Only single read-only SELECT"),
            ("GRANT ALL PRIVILEGES ON *.* TO 'user'@'%'", "Only single read-only SELECT"),
            ("REVOKE SELECT ON students FROM 'user'@'%'", "Only single read-only SELECT"),
            ("SELECT * FROM students; DROP TABLE students;", "Multiple SQL statements detected"),
            ("SELECT 1; SELECT 2;", "Multiple SQL statements detected"),
            ("SELECT * FROM students INTO OUTFILE '/tmp/out.txt'", "INTO"),
            ("SELECT * INTO DUMPFILE '/tmp/dump.txt' FROM students", "INTO"),
            ("SELECT * INTO new_table FROM students", "INTO"),
            ("SELECT * FROM students FOR UPDATE", "Locking clauses"),
            ("SELECT name FROM students WHERE student_id = 1 LOCK IN SHARE MODE", "Locking clauses"),
            ("SELECT * FROM students FOR SHARE", "Locking clauses"),
        ]
        for query, expected_frag in forbidden:
            with self.subTest(query=query):
                res = self.validator.validate(query)
                self.assertFalse(res.is_valid)
                self.assertFalse(res.is_permitted_read_only)
                self.assertIn(expected_frag, res.error_message)

    def test_security_functions_udfs_and_variables_rejected(self) -> None:
        dangerous = [
            ("SELECT SLEEP(5) FROM students", "prohibited or security-sensitive function"),
            ("SELECT BENCHMARK(1000, MD5('x')) FROM students", "prohibited or security-sensitive function"),
            ("SELECT LOAD_FILE('/etc/passwd') FROM students", "prohibited or security-sensitive function"),
            ("SELECT VERSION() FROM students", "prohibited or security-sensitive function"),
            ("SELECT connection_id() FROM students", "unapproved, stored, or user-defined function"),
            ("SELECT is_free_lock('audit_lock') FROM students", "unapproved, stored, or user-defined function"),
            ("SELECT custom_stored_proc() FROM students", "unapproved, stored, or user-defined function"),
            ("SELECT my_udf(student_id) FROM students", "unapproved, stored, or user-defined function"),
            ("SELECT @@version FROM students", "System variables (@@) and session parameters (@)"),
            ("SELECT @my_var FROM students", "System variables (@@) and session parameters (@)"),
        ]
        for query, expected_frag in dangerous:
            with self.subTest(query=query):
                res = self.validator.validate(query)
                self.assertFalse(res.is_valid)
                self.assertFalse(res.is_permitted_read_only)
                self.assertIn(expected_frag, res.error_message)

        res_abs = self.validator.validate("SELECT ABS(age) FROM students", enforce_scope=False, enforce_model_scope=False)
        self.assertTrue(res_abs.is_valid)
        self.assertTrue(res_abs.is_permitted_read_only)

    def test_model_scope_enforcement_and_opt_out(self) -> None:
        # Strict default (enforce_model_scope=True) rejects constructs outside closed vocabulary
        out_of_scope_parser_supported = [
            ("SELECT name FROM students WHERE name LIKE 'A%'", "LIKE operator"),
            ("SELECT name FROM students WHERE department IN ('CSE', 'ECE')", "IN operator"),
            ("SELECT name FROM students WHERE age BETWEEN 18 AND 22", "BETWEEN operator"),
            ("SELECT name FROM students WHERE cgpa IS NULL", "IS NULL / IS NOT NULL"),
            ("SELECT name FROM students WHERE cgpa IS NOT NULL", "IS NULL / IS NOT NULL"),
            ("SELECT name FROM students WHERE NOT age > 20", "NOT operator"),
            ("SELECT s.name FROM students s", "Table Aliases"),
            ("SELECT name AS student_name FROM students", "Column AS Aliases"),
            ("SELECT ABS(age) FROM students", "Function Calls"),
        ]
        for query, expected_feature in out_of_scope_parser_supported:
            with self.subTest(query=query):
                res_default = validate_sql(query, schema=TEST_SCHEMA_DICT)
                self.assertFalse(res_default.is_valid)
                self.assertFalse(res_default.is_in_model_scope)
                self.assertIn(expected_feature, res_default.error_message)

                res_opt_out = validate_sql(query, schema=TEST_SCHEMA_DICT, enforce_model_scope=False)
                self.assertTrue(res_opt_out.is_valid, f"Opt-out failed for '{query}': {res_opt_out.errors}")
                self.assertFalse(res_opt_out.is_in_model_scope)
                self.assertTrue(len(res_opt_out.warnings) > 0)

        # Aliased joins and column aliases remain outside model scope
        aliased_join = validate_sql(
            "SELECT s.name, e.marks FROM students s JOIN enrollments e ON s.student_id = e.student_id",
            schema=TEST_SCHEMA_DICT,
        )
        self.assertFalse(aliased_join.is_valid)
        self.assertTrue(aliased_join.is_in_supported_scope)
        self.assertFalse(aliased_join.is_in_model_scope)
        self.assertIn("Table Aliases", aliased_join.error_message)

        agg_alias = validate_sql(
            "SELECT COUNT(*) AS total FROM students",
            schema=TEST_SCHEMA_DICT,
        )
        self.assertFalse(agg_alias.is_valid)
        self.assertFalse(agg_alias.is_in_model_scope)
        self.assertIn("Column AS Aliases", agg_alias.error_message)

        # Structural unsupported constructs blocked by general supported scope too
        structural_oos = [
            "SELECT students.name, courses.course_name FROM students, courses",
            "SELECT students.name, courses.course_name FROM students CROSS JOIN courses",
            "SELECT STD(cgpa) FROM students",
            "SELECT name FROM (SELECT name, age FROM students) sub",
            "SELECT name FROM students UNION SELECT course_name FROM courses",
            "SELECT DISTINCT department FROM students",
            "SELECT name, ROW_NUMBER() OVER (ORDER BY cgpa DESC) FROM students",
        ]
        for query in structural_oos:
            with self.subTest(query=query):
                res = validate_sql(query, schema=TEST_SCHEMA_DICT)
                self.assertFalse(res.is_valid)
                self.assertFalse(res.is_in_supported_scope)

    def test_phase3_joins_aggregations_and_grouping(self) -> None:
        valid_phase3_queries = [
            "SELECT COUNT(*) FROM students",
            "SELECT AVG(cgpa), MIN(cgpa), MAX(cgpa), SUM(age) FROM students",
            "SELECT department, COUNT(*) FROM students GROUP BY department",
            "SELECT department, AVG(cgpa) FROM students GROUP BY department HAVING COUNT(*) > 1 AND AVG(cgpa) >= 8.0",
            "SELECT students.name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE enrollments.marks >= 80",
            (
                "SELECT students.student_id, students.name, AVG(enrollments.marks) "
                "FROM students JOIN enrollments ON enrollments.student_id = students.student_id "
                "GROUP BY students.student_id, students.name HAVING AVG(enrollments.marks) >= 85 ORDER BY AVG(enrollments.marks) DESC LIMIT 3"
            ),
            (
                "SELECT students.name, courses.course_name, enrollments.marks "
                "FROM students "
                "JOIN enrollments ON enrollments.student_id = students.student_id "
                "JOIN courses ON enrollments.course_id = courses.course_id "
                "WHERE courses.credits = 4"
            ),
        ]
        for query in valid_phase3_queries:
            with self.subTest(query=query):
                res = validate_sql(query, schema=TEST_SCHEMA_DICT)
                self.assertTrue(res.is_valid, f"Expected valid Phase 3 SQL for '{query}', got {res.errors}")
                self.assertTrue(res.is_in_supported_scope)
                self.assertTrue(res.is_in_model_scope)
                self.assertTrue(res.is_schema_compatible)

                # Legacy single-table mode still rejects aggregates/JOINs when requested
                res_legacy = validate_sql(
                    query,
                    schema=TEST_SCHEMA_DICT,
                    allow_joins_and_aggregations=False,
                )
                self.assertFalse(res_legacy.is_valid)
                self.assertFalse(res_legacy.is_in_supported_scope)

        # Unqualified ambiguous FK column across joined tables still fails schema validation
        ambig_join = validate_sql(
            "SELECT student_id, name FROM students JOIN enrollments ON enrollments.student_id = students.student_id",
            schema=TEST_SCHEMA_DICT,
        )
        self.assertFalse(ambig_join.is_valid)
        self.assertFalse(ambig_join.is_schema_compatible)
        self.assertIn("Ambiguous column reference", ambig_join.error_message)

    def test_schema_compatibility_and_metadata_inputs(self) -> None:
        bad_schema_queries = [
            ("SELECT name FROM professors", "Table 'professors' does not exist", {}),
            ("SELECT salary FROM students", "Column 'salary' does not exist", {}),
            ("SELECT students.credits FROM students", "Column 'credits' does not exist in table 'students'", {}),
            ("SELECT x.name FROM students s", "Table or alias 'x'", {"enforce_model_scope": False}),
            ("SELECT x.* FROM students s", "Table or alias 'x'", {"enforce_model_scope": False}),
            ("SELECT department FROM students, courses", "Ambiguous column reference", {"enforce_scope": False, "enforce_model_scope": False}),
        ]
        for query, expected_frag, kwargs in bad_schema_queries:
            with self.subTest(query=query):
                res = self.validator.validate(query, **kwargs)
                self.assertFalse(res.is_valid)
                self.assertFalse(res.is_schema_compatible)
                self.assertIn(expected_frag, res.error_message)

        # Qualified column resolves multi-table ambiguity when scope checks disabled
        res_qual = self.validator.validate("SELECT students.department FROM students, courses", enforce_scope=False, enforce_model_scope=False)
        self.assertTrue(res_qual.is_valid)

        # Missing or empty schema fails closed
        self.assertFalse(SQLValidator(schema=None).validate("SELECT name FROM students").is_schema_compatible)
        self.assertFalse(self.validator.validate("SELECT name FROM students", schema={}).is_schema_compatible)

        # Canonical string and DatabaseSchemaMetadata object inputs work identically
        self.assertTrue(validate_sql("SELECT name, age FROM students", schema=CANONICAL_SCHEMA_STRING).is_valid)
        self.assertTrue(validate_sql("SELECT name, cgpa FROM students WHERE cgpa > 8.0", schema=create_mock_schema_metadata()).is_valid)

    def test_malformed_inputs_credential_scrubbing_and_result_contract(self) -> None:
        for bad_empty in ("", "   \t\r\n "):
            res = self.validator.validate(bad_empty)
            self.assertFalse(res.is_valid)
            self.assertFalse(res.is_syntax_valid)

        for bad_type in (None, 12345, ["SELECT 1"], {"sql": "SELECT 1"}):
            res = self.validator.validate(bad_type)  # type: ignore[arg-type]
            self.assertFalse(res.is_valid)
            self.assertIn("non-null string", res.error_message)

        for incomplete in ("SELECT", "SELECT FROM students", "WHERE age > 20", "SELECT name FROM"):
            res = self.validator.validate(incomplete)
            self.assertFalse(res.is_valid)
            self.assertFalse(res.is_syntax_valid)

        res_secret = self.validator.validate("SELECT * FROM students WHERE password = 'xyz' AND secret_token = 'abc'")
        self.assertTrue(all("password =" not in e and "secret_token =" not in e for e in res_secret.errors))

        vr = ValidationResult(
            is_valid=False,
            is_syntax_valid=False,
            is_permitted_read_only=False,
            is_schema_compatible=False,
            is_in_supported_scope=False,
            is_in_model_scope=False,
            errors=["First error", "Second error"],
        )
        self.assertEqual(vr.error_message, "First error")
        self.assertEqual(vr.to_dict()["error_message"], "First error")

    def test_live_mysql_schema_inspection_validation(self) -> None:
        from src.database.connection import DatabaseConnection
        from src.database.schema import DatabaseSchemaInspector

        with DatabaseConnection.from_env() as conn:
            live_metadata = DatabaseSchemaInspector(connection=conn).inspect_database()

        live_val = SQLValidator(schema=live_metadata, enforce_scope=True)
        self.assertTrue(live_val.validate("SELECT student_id, name, cgpa FROM students WHERE cgpa > 8.0").is_valid)
        self.assertFalse(live_val.validate("SELECT name FROM faculty WHERE age > 30").is_schema_compatible)
        self.assertFalse(live_val.validate("SELECT salary FROM students").is_schema_compatible)


class TestQueryScopeGate(unittest.TestCase):
    """Covers pre-inference out-of-schema entity detection and construct gating."""

    def setUp(self) -> None:
        self.gate = QueryScopeGate(
            schema=CANONICAL_SCHEMA_STRING,
            allow_joins_and_aggregations=False,
        )

    def test_out_of_schema_entities_rejected_with_available_tables(self) -> None:
        out_of_schema_queries = [
            ("Show instructors teaching student with ID 101", "instructors"),
            ("List faculty members in CSE department", "faculty"),
            ("Show professor names and offices", "professor"),
            ("Get teacher details for CS101", "teacher"),
            ("Show attendance percentage for student 101", "attendance"),
            ("Find unpaid hostel fees for students", "fees"),
            ("List library books borrowed in semester 5", "library"),
            ("Show average salary of staff", "salary"),
            ("Show upcoming exam schedule dates", "exam"),
        ]
        for query, expected_entity in out_of_schema_queries:
            with self.subTest(query=query):
                res = self.gate.analyze(query)
                self.assertFalse(res.allowed)
                self.assertEqual(res.rejection_code, CODE_OUT_OF_SCHEMA)
                self.assertIsNotNone(res.rejection_reason)
                for tbl in ("students", "courses", "enrollments"):
                    self.assertIn(tbl, res.rejection_reason)
                self.assertTrue(
                    any(expected_entity in ent for ent in res.flagged_entities)
                    or expected_entity in res.rejection_reason.lower()
                )

    def test_unsupported_aggregations_and_joins_rejected_when_disabled(self) -> None:
        unsupported_queries = [
            "What is the average GPA?",
            "What is the avg cgpa of students in CSE?",
            "How many students are in CSE?",
            "Count courses in Computer Science",
            "What is the total number of enrollments?",
            "Find the sum of credits in ECE",
            "Show average marks per department",
            "Count students in each semester",
            "Group students by department",
            "List student names along with their enrolled course names",
            "Show student CGPA and course credits",
        ]
        for query in unsupported_queries:
            with self.subTest(query=query):
                res = self.gate.analyze(query)
                self.assertFalse(res.allowed)
                self.assertEqual(res.rejection_code, CODE_UNSUPPORTED_CONSTRUCT)
                self.assertIsNotNone(res.rejection_reason)

    def test_allow_joins_and_aggregations_flag_permits_complex_queries(self) -> None:
        enabled_gate = QueryScopeGate(
            schema=CANONICAL_SCHEMA_STRING,
            allow_joins_and_aggregations=True,
        )
        complex_queries = [
            "What is the average GPA?",
            "How many students are in CSE?",
            "List student names along with their enrolled course names",
            "Show average marks per department",
        ]
        for query in complex_queries:
            with self.subTest(query=query):
                res_enabled = enabled_gate.analyze(query)
                self.assertTrue(res_enabled.allowed, msg=f"Unexpected rejection: {res_enabled}")
                self.assertIsNone(res_enabled.rejection_code)

                # Also verify per-call override on disabled gate works cleanly
                res_override = self.gate.analyze(query, allow_joins_and_aggregations=True)
                self.assertTrue(res_override.allowed, msg=f"Unexpected override rejection: {res_override}")

        # Out-of-schema entities remain rejected even when allow_joins_and_aggregations=True
        res_oos = enabled_gate.analyze("Show average salary of instructors")
        self.assertFalse(res_oos.allowed)
        self.assertEqual(res_oos.rejection_code, CODE_OUT_OF_SCHEMA)

    def test_valid_single_table_tier1_and_tier4_queries_pass_through(self) -> None:
        valid_queries = [
            "Find all students in Computer Science",
            "Who has the highest GPA?",
            "Show subjects with 4 credits",
            "Retrieve the name, age, and grade point average for all students",
            "List the top 2 courses ordered alphabetically by name.",
            "Show all marks obtained by student ID 2",
            "Which students enrolled in course ID 2? Show student ID and semester",
            "List exam marks above 85 in Semester 5",
            "Find students with cgpa > 8.8",
        ]
        for query in valid_queries:
            with self.subTest(query=query):
                res = self.gate.analyze(query)
                self.assertTrue(res.allowed, msg=f"False positive on '{query}': {res}")
                self.assertIsNone(res.rejection_code)

    def test_custom_schema_adapts_lexicon(self) -> None:
        custom_schema = "professors(prof_id, name, salary, department)"
        res = self.gate.analyze("List professors with salary > 100000", schema=custom_schema)
        self.assertTrue(res.allowed, msg=f"Custom schema should allow professors/salary: {res}")


if __name__ == "__main__":
    unittest.main()
