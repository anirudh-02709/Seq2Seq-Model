"""
Phase 3 Multi-Population Dataset Catalog & Anti-Leakage Builder.

Generates a balanced, richly paraphrased candidate dataset across 4 populations:
1. single_table_filter_projection (~35%): varied multi-column projections, SELECT *,
   all 6 comparison operators (=, !=, <, <=, >, >=), and compound AND/OR predicates.
2. ordering_topk_superlatives (~15%): ORDER BY ASC/DESC, LIMIT <NUM_i>, filtered
   rankings, and implicit superlatives (e.g., highest GPA, lowest marks).
3. aggregations_grouping (~25%): COUNT(*)/COUNT(col)/AVG/SUM/MIN/MAX, GROUP BY,
   HAVING filters, and ordered aggregate summaries.
4. multitable_fk_joins (~25%): 2-table and 3-table FK JOIN ... ON queries across
   students, enrollments, and courses with qualified columns and ONLY_FULL_GROUP_BY
   compliant grouping.

Every literal-masked SQL AST template (`mask_sql_literals`) and natural-language
question is strictly partitioned across phase3_train, phase3_val, and phase3_test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from src.data.anti_leakage import mask_sql_literals
from src.data.tokenizer import DEFAULT_STUDENT_SCHEMA, LiteralSlotExtractor

PHASE3_SCHEMA = DEFAULT_STUDENT_SCHEMA


@dataclass(frozen=True)
class TemplateSpec:
    """Parameterized NL2SQL template bound strictly to one split."""

    split: str
    population: str
    table: str
    sql_template: str
    nl_paraphrases: tuple[str, ...]
    bindings: tuple[dict[str, str], ...]


def _s(
    split: str,
    population: str,
    table: str,
    sql_template: str,
    nl_paraphrases: list[str],
    bindings: Optional[list[dict[str, str]]] = None,
) -> TemplateSpec:
    rows = bindings if bindings is not None else [{} for _ in nl_paraphrases]
    if len(nl_paraphrases) != len(rows):
        raise ValueError(
            f"Paraphrase count ({len(nl_paraphrases)}) must match bindings count ({len(rows)}) "
            f"for {sql_template}"
        )
    return TemplateSpec(
        split=split,
        population=population,
        table=table,
        sql_template=sql_template,
        nl_paraphrases=tuple(nl_paraphrases),
        bindings=tuple(rows),
    )


# Shared realistic domain value bindings compatible with nl2sql_student_db.sql
_DEPTS = [
    {"dept_sql": "'CSE'", "dept_nl": "Computer Science"},
    {"dept_sql": "'ECE'", "dept_nl": "Electrical Engineering"},
    {"dept_sql": "'ISE'", "dept_nl": "Information Science"},
    {"dept_sql": "'AI&DS'", "dept_nl": "Artificial Intelligence"},
    {"dept_sql": "'ME'", "dept_nl": "Mechanical Engineering"},
]

_COURSES = [
    {"course_sql": "'Database Management Systems'", "course_nl": "Database Management Systems"},
    {"course_sql": "'Machine Learning'", "course_nl": "Machine Learning"},
    {"course_sql": "'Operating Systems'", "course_nl": "Operating Systems"},
    {"course_sql": "'Computer Networks'", "course_nl": "Computer Networks"},
    {"course_sql": "'Cloud Computing'", "course_nl": "Cloud Computing"},
    {"course_sql": "'Software Engineering'", "course_nl": "Software Engineering"},
]


def _dept_cgpa_bindings(cgpas: list[str], dept_start: int = 0) -> list[dict[str, str]]:
    out = []
    for i, c in enumerate(cgpas):
        d = _DEPTS[(dept_start + i) % len(_DEPTS)]
        out.append({**d, "cgpa": c})
    return out


def _dept_age_bindings(ages: list[str], dept_start: int = 0) -> list[dict[str, str]]:
    out = []
    for i, a in enumerate(ages):
        d = _DEPTS[(dept_start + i) % len(_DEPTS)]
        out.append({**d, "age": a})
    return out


def _dept_sem_marks_bindings(
    marks_list: list[str],
    sems: Optional[list[str]] = None,
    dept_start: int = 0,
) -> list[dict[str, str]]:
    sems = sems or ["Semester 5", "Semester 6", "Semester 5", "Semester 6"]
    out = []
    for i, m in enumerate(marks_list):
        d = _DEPTS[(dept_start + i) % len(_DEPTS)]
        s = sems[i % len(sems)]
        out.append({**d, "sem_sql": f"'{s}'", "sem_nl": s, "marks": m})
    return out


def _course_marks_bindings(marks_list: list[str], course_start: int = 0) -> list[dict[str, str]]:
    out = []
    for i, m in enumerate(marks_list):
        c = _COURSES[(course_start + i) % len(_COURSES)]
        out.append({**c, "marks": m})
    return out


# =============================================================================
# POPULATION 1: Single-Table Filter & Varied Projections (~35%)
# Target counts: Train = 49*4 = 196, Val = 14*3 = 42, Test = 14*3 = 42
# =============================================================================

_POP1_TRAIN: list[TemplateSpec] = [
    # 1-10: Diverse multi-column projections & filters on students
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, name, department, cgpa FROM students",
        [
            "Show the student ID, name, department, and CGPA of every student.",
            "List all students with their ID, full name, branch, and GPA.",
            "Retrieve student_id, name, department, and cgpa across all student records.",
            "Display each student's ID, name, department, and cumulative GPA.",
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, cgpa FROM students WHERE cgpa >= {cgpa}",
        [
            "Find student IDs and CGPAs where cgpa >= {cgpa}.",
            "List the student_id and CGPA for learners having GPA at least {cgpa}.",
            "Show student ID and GPA of students with CGPA greater than or equal to {cgpa}.",
            "Retrieve student IDs alongside their CGPAs when cgpa is >= {cgpa}.",
        ],
        [{"cgpa": "8.5"}, {"cgpa": "8.0"}, {"cgpa": "7.5"}, {"cgpa": "9.0"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, name, age FROM students WHERE cgpa < {cgpa}",
        [
            "Display student ID, name, and age for students whose CGPA < {cgpa}.",
            "List IDs, names, and ages of learners with GPA below {cgpa}.",
            "Show student_id, name, and age for anyone with cgpa less than {cgpa}.",
            "Find students with CGPA under {cgpa} and return their ID, name, and age.",
        ],
        [{"cgpa": "7.5"}, {"cgpa": "8.0"}, {"cgpa": "8.5"}, {"cgpa": "7.2"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, age, cgpa FROM students WHERE age >= {age}",
        [
            "Show name, age, and CGPA for students with age >= {age}.",
            "List names, ages, and GPAs of students who are at least {age} years old.",
            "Find students aged greater than or equal to {age}, returning name, age, and cgpa.",
            "Retrieve name, age, and CGPA for learners aged {age} or older.",
        ],
        [{"age": "21"}, {"age": "22"}, {"age": "20"}, {"age": "19"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, department, cgpa FROM students WHERE age != {age}",
        [
            "Show name, department, and CGPA for students where age != {age}.",
            "List the name, branch, and GPA of students whose age is not equal to {age}.",
            "Find students not aged {age} and display their name, department, and cgpa.",
            "Retrieve student name, department, and CGPA excluding age {age}.",
        ],
        [{"age": "20"}, {"age": "21"}, {"age": "22"}, {"age": "19"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, name, cgpa FROM students WHERE department = {dept_sql} AND cgpa > {cgpa}",
        [
            "Find student ID, name, and CGPA in {dept_nl} with CGPA > {cgpa}.",
            "List student_id, name, and GPA of {dept_nl} majors whose GPA exceeds {cgpa}.",
            "Show students from {dept_nl} having cgpa greater than {cgpa}, returning ID, name, cgpa.",
            "Retrieve student IDs, names, and CGPAs for {dept_nl} where cgpa > {cgpa}.",
        ],
        _dept_cgpa_bindings(["8.0", "7.5", "8.2", "8.5"], dept_start=0),
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, age, department FROM students WHERE department != {dept_sql} AND age <= {age}",
        [
            "Show name, age, and department for students where department != {dept_nl} and age <= {age}.",
            "List students outside {dept_nl} who are at most {age} years old, returning name, age, and department.",
            "Find student name, age, and branch not in {dept_nl} with age less than or equal to {age}.",
            "Retrieve name, age, and department of students not equal to {dept_nl} having age <= {age}.",
        ],
        _dept_age_bindings(["21", "22", "20", "21"], dept_start=1),
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, cgpa FROM students WHERE (department = {d1_sql} OR department = {d2_sql}) AND cgpa < {cgpa}",
        [
            "List name and CGPA for {d1_nl} or {d2_nl} students having cgpa < {cgpa}.",
            "Show students in either {d1_nl} or {d2_nl} with GPA below {cgpa}, returning name and cgpa.",
            "Find {d1_nl} and {d2_nl} learners whose CGPA is less than {cgpa}, showing name and GPA.",
            "Retrieve student name and cgpa for department = {d1_nl} or {d2_nl} where cgpa < {cgpa}.",
        ],
        [
            {"d1_sql": "'CSE'", "d1_nl": "Computer Science", "d2_sql": "'ECE'", "d2_nl": "Electrical Engineering", "cgpa": "8.8"},
            {"d1_sql": "'ISE'", "d1_nl": "Information Science", "d2_sql": "'ME'", "d2_nl": "Mechanical Engineering", "cgpa": "8.5"},
            {"d1_sql": "'CSE'", "d1_nl": "Computer Science", "d2_sql": "'AI&DS'", "d2_nl": "Artificial Intelligence", "cgpa": "9.0"},
            {"d1_sql": "'ECE'", "d1_nl": "Electrical Engineering", "d2_sql": "'ISE'", "d2_nl": "Information Science", "cgpa": "8.2"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT * FROM students WHERE age > {age} AND cgpa < {cgpa}",
        [
            "Retrieve all student details where age > {age} and cgpa < {cgpa}.",
            "Show complete student records for learners older than {age} with CGPA below {cgpa}.",
            "Find all columns from students where age greater than {age} and GPA less than {cgpa}.",
            "List every field for students whose age > {age} and cgpa < {cgpa}.",
        ],
        [{"age": "20", "cgpa": "8.5"}, {"age": "21", "cgpa": "9.0"}, {"age": "19", "cgpa": "8.0"}, {"age": "20", "cgpa": "9.2"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, age, cgpa FROM students WHERE department = {dept_sql} OR age > {age}",
        [
            "Show student ID, age, and CGPA for students in {dept_nl} or with age > {age}.",
            "List student_id, age, and GPA of learners in {dept_nl} or older than {age}.",
            "Find student IDs, ages, and CGPAs where department = {dept_nl} or age greater than {age}.",
            "Retrieve student_id, age, and cgpa if branch is {dept_nl} or age > {age}.",
        ],
        _dept_age_bindings(["21", "20", "22", "21"], dept_start=2),
    ),

    # 11-22: More diverse projections & symbolic/prose filters on students
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, department, cgpa FROM students WHERE age = {age}",
        [
            "Display student ID, department, and CGPA for students with age = {age}.",
            "Find student_id, department, and GPA of learners equal to age {age}.",
            "List IDs, departments, and CGPAs of {age}-year-old students.",
            "Retrieve student_id, department, and cgpa where age = {age}.",
        ],
        [{"age": "20"}, {"age": "21"}, {"age": "22"}, {"age": "19"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, age, cgpa FROM students WHERE department = {dept_sql} AND age = {age}",
        [
            "List name, age, and CGPA of {dept_nl} students where age = {age}.",
            "Show student name, age, and GPA in {dept_nl} for {age}-year-olds.",
            "Find learners from {dept_nl} equal to age {age}, returning name, age, and cgpa.",
            "Retrieve name, age, and cgpa for department = {dept_nl} and age = {age}.",
        ],
        _dept_age_bindings(["20", "21", "22", "20"], dept_start=0),
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT * FROM students WHERE department = {dept_sql} AND cgpa <= {cgpa}",
        [
            "Show all columns of {dept_nl} students where cgpa <= {cgpa}.",
            "Retrieve full details of learners in {dept_nl} with CGPA at most {cgpa}.",
            "Find all student records for {dept_nl} having GPA less than or equal to {cgpa}.",
            "Display every student field in {dept_nl} with cgpa <= {cgpa}.",
        ],
        _dept_cgpa_bindings(["8.5", "8.2", "8.0", "9.0"], dept_start=1),
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, name FROM students WHERE age >= {age} AND age <= {max_age}",
        [
            "Find student ID and name where age >= {age} and age <= {max_age}.",
            "Show student_id and name for learners aged at least {age} and at most {max_age}.",
            "List IDs and names of students whose age is greater than or equal to {age} and less than or equal to {max_age}.",
            "Retrieve student IDs and names having age >= {age} and age <= {max_age}.",
        ],
        [
            {"age": "20", "max_age": "21"},
            {"age": "21", "max_age": "22"},
            {"age": "19", "max_age": "21"},
            {"age": "20", "max_age": "22"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, age, department, cgpa FROM students WHERE cgpa != {cgpa}",
        [
            "Display name, age, department, and CGPA for students with cgpa != {cgpa}.",
            "List student name, age, branch, and GPA not equal to {cgpa}.",
            "Find learners whose CGPA differs from {cgpa}, returning name, age, department, and cgpa.",
            "Show all student attributes except ID where cgpa != {cgpa}.",
        ],
        [{"cgpa": "8.5"}, {"cgpa": "9.0"}, {"cgpa": "7.5"}, {"cgpa": "8.0"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, name, department FROM students WHERE department != {dept_sql} AND cgpa >= {cgpa}",
        [
            "Find student ID, name, and department where department != {dept_nl} and cgpa >= {cgpa}.",
            "Show students outside {dept_nl} having GPA at least {cgpa}, listing student_id, name, department.",
            "Retrieve ID, name, and branch of learners not in {dept_nl} with CGPA greater than or equal to {cgpa}.",
            "List student_id, name, and department for non-{dept_nl} students with cgpa >= {cgpa}.",
        ],
        _dept_cgpa_bindings(["8.0", "8.5", "7.8", "8.2"], dept_start=2),
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, name FROM students WHERE student_id != {sid}",
        [
            "Show student ID and name where student_id != {sid}.",
            "List IDs and names of all students whose student ID is not equal to {sid}.",
            "Find student_id and name excluding student ID {sid}.",
            "Retrieve all student IDs and names for student_id != {sid}.",
        ],
        [{"sid": "1"}, {"sid": "5"}, {"sid": "10"}, {"sid": "12"}],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, department FROM students WHERE cgpa >= {min_cgpa} AND cgpa <= {max_cgpa}",
        [
            "List name and department of students with cgpa >= {min_cgpa} and cgpa <= {max_cgpa}.",
            "Show names and branches for learners having GPA at least {min_cgpa} and at most {max_cgpa}.",
            "Find students whose CGPA is greater than or equal to {min_cgpa} and less than or equal to {max_cgpa}, showing name and department.",
            "Retrieve student name and department when cgpa >= {min_cgpa} and cgpa <= {max_cgpa}.",
        ],
        [
            {"min_cgpa": "8.0", "max_cgpa": "9.0"},
            {"min_cgpa": "7.5", "max_cgpa": "8.5"},
            {"min_cgpa": "8.2", "max_cgpa": "9.2"},
            {"min_cgpa": "7.0", "max_cgpa": "8.0"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, name, age, cgpa FROM students WHERE department = {dept_sql}",
        [
            "Retrieve student_id, name, age, and CGPA for {dept_nl} students.",
            "Show student ID, name, age, and GPA where department = {dept_nl}.",
            "Find all {dept_nl} learners and list their ID, name, age, and cgpa.",
            "List IDs, names, ages, and GPAs of students belonging to {dept_nl}.",
        ],
        [_DEPTS[0], _DEPTS[1], _DEPTS[2], _DEPTS[3]],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT name, cgpa FROM students WHERE age <= {age} AND department = {dept_sql}",
        [
            "Find name and CGPA for students with age <= {age} in {dept_nl}.",
            "List names and GPAs of {dept_nl} students aged {age} or younger.",
            "Show name and cgpa where age less than or equal to {age} and department = {dept_nl}.",
            "Retrieve student name and GPA for {dept_nl} learners having age <= {age}.",
        ],
        _dept_age_bindings(["21", "20", "22", "21"], dept_start=4),
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT * FROM students WHERE name = {name_sql}",
        [
            "Show all details for the student named {name_sql}.",
            "Retrieve full record from students where name = {name_sql}.",
            "Find complete student information for {name_sql}.",
            "Display all columns for student {name_sql}.",
        ],
        [
            {"name_sql": "'Aarav Sharma'"},
            {"name_sql": "'Diya Nair'"},
            {"name_sql": "'Rohan Verma'"},
            {"name_sql": "'Sneha Kulkarni'"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "students",
        "SELECT student_id, age FROM students WHERE cgpa > {cgpa} OR age = {age}",
        [
            "List student ID and age where cgpa > {cgpa} or age = {age}.",
            "Show student_id and age for students whose GPA exceeds {cgpa} or age equals {age}.",
            "Find IDs and ages of learners with CGPA greater than {cgpa} or equal to age {age}.",
            "Retrieve student IDs and ages having cgpa > {cgpa} or age = {age}.",
        ],
        [
            {"cgpa": "9.0", "age": "20"},
            {"cgpa": "8.8", "age": "21"},
            {"cgpa": "8.5", "age": "22"},
            {"cgpa": "8.6", "age": "19"},
        ],
    ),

    # 23-33: Courses varied projections & filters
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name, credits FROM courses WHERE credits = {credits}",
        [
            "Show course ID, course name, and credits where credits = {credits}.",
            "List course_id, course_name, and credit hours of {credits}-credit courses.",
            "Find all details of courses equal to {credits} credits.",
            "Retrieve course ID, name, and credits for credits = {credits}.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}, {"credits": "3"}],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_name, credits FROM courses WHERE credits >= {credits}",
        [
            "List course names and credits where credits >= {credits}.",
            "Show subjects having at least {credits} credits with their credit counts.",
            "Find course_name and credits for courses with credits greater than or equal to {credits}.",
            "Retrieve course names and credits >= {credits}.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}, {"credits": "3"}],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_name FROM courses WHERE credits < {credits}",
        [
            "Show names of courses where credits < {credits}.",
            "List course_name for subjects having fewer than {credits} credits.",
            "Find all courses with credits less than {credits}.",
            "Retrieve course names whose credit value is below {credits}.",
        ],
        [{"credits": "4"}, {"credits": "5"}, {"credits": "4"}, {"credits": "5"}],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name FROM courses WHERE course_id != {cid}",
        [
            "Find course ID and name where course_id != {cid}.",
            "List course_id and course_name excluding course {cid}.",
            "Show all courses whose course ID is not equal to {cid}.",
            "Retrieve course IDs and names for course_id != {cid}.",
        ],
        [{"cid": "101"}, {"cid": "102"}, {"cid": "105"}, {"cid": "108"}],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_id, credits FROM courses WHERE course_id > {cid} AND credits = {credits}",
        [
            "List course ID and credits where course_id > {cid} and credits = {credits}.",
            "Show course_id and credits for {credits}-credit courses with ID greater than {cid}.",
            "Find IDs and credits of courses having ID > {cid} and equal to {credits} credits.",
            "Retrieve course_id and credits for course_id > {cid} and credits = {credits}.",
        ],
        [
            {"cid": "102", "credits": "4"},
            {"cid": "103", "credits": "3"},
            {"cid": "101", "credits": "4"},
            {"cid": "104", "credits": "3"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT * FROM courses WHERE credits != {credits}",
        [
            "Show all fields for courses where credits != {credits}.",
            "Retrieve full details of courses whose credits are not equal to {credits}.",
            "List every course column when credits differ from {credits}.",
            "Find all columns from courses having credits != {credits}.",
        ],
        [{"credits": "3"}, {"credits": "4"}, {"credits": "5"}, {"credits": "2"}],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name FROM courses WHERE course_name = {course_sql}",
        [
            "Show course ID and name for {course_nl}.",
            "Find course_id and course_name where course_name = {course_nl}.",
            "Retrieve the ID and full name of the {course_nl} course.",
            "List course_id and course_name matching {course_nl}.",
        ],
        _COURSES[:4],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_name FROM courses WHERE course_id >= {min_cid} AND course_id <= {max_cid}",
        [
            "List course names where course_id >= {min_cid} and course_id <= {max_cid}.",
            "Show names of courses with ID at least {min_cid} and at most {max_cid}.",
            "Find course_name for courses having ID greater than or equal to {min_cid} and less than or equal to {max_cid}.",
            "Retrieve course names with course_id >= {min_cid} and <= {max_cid}.",
        ],
        [
            {"min_cid": "101", "max_cid": "104"},
            {"min_cid": "103", "max_cid": "106"},
            {"min_cid": "102", "max_cid": "107"},
            {"min_cid": "104", "max_cid": "108"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT * FROM courses WHERE credits <= {credits} AND course_id < {cid}",
        [
            "Show all course info where credits <= {credits} and course_id < {cid}.",
            "Retrieve courses having at most {credits} credits and ID below {cid}.",
            "Find complete course records with credits less than or equal to {credits} and course_id less than {cid}.",
            "List all fields from courses where credits <= {credits} and course_id < {cid}.",
        ],
        [
            {"credits": "3", "cid": "106"},
            {"credits": "4", "cid": "105"},
            {"credits": "3", "cid": "108"},
            {"credits": "4", "cid": "107"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name, credits FROM courses WHERE course_id < {cid} OR credits = {credits}",
        [
            "Display course_id, course_name, and credits where course_id < {cid} or credits = {credits}.",
            "Show courses with ID below {cid} or equal to {credits} credits.",
            "List ID, name, and credits for courses having course_id less than {cid} or credits = {credits}.",
            "Retrieve course details if course_id < {cid} or credits = {credits}.",
        ],
        [
            {"cid": "103", "credits": "4"},
            {"cid": "104", "credits": "3"},
            {"cid": "102", "credits": "3"},
            {"cid": "105", "credits": "4"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "courses",
        "SELECT * FROM courses",
        [
            "List all courses with all details.",
            "Retrieve every record from the courses table.",
            "Show all information about available subjects.",
            "Display the full catalog of courses.",
        ],
    ),

    # 34-49: Enrollments varied projections & filters
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, student_id, course_id, marks FROM enrollments WHERE marks >= {marks}",
        [
            "Show enrollment_id, student_id, course_id, and marks where marks >= {marks}.",
            "List enrollments with scores at least {marks}, displaying enrollment ID, student ID, course ID, and marks.",
            "Find all enrollments having marks greater than or equal to {marks}.",
            "Retrieve enrollment ID, student ID, course ID, and marks for marks >= {marks}.",
        ],
        [{"marks": "85"}, {"marks": "90"}, {"marks": "80"}, {"marks": "88"}],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT student_id, course_id, semester, marks FROM enrollments WHERE semester = {sem_sql}",
        [
            "Display student_id, course_id, semester, and marks for {sem_nl}.",
            "List enrollments from {sem_nl} showing student ID, course ID, semester, and marks.",
            "Show all enrollment details except enrollment_id where semester = {sem_nl}.",
            "Retrieve student ID, course ID, semester, and scores in {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT student_id, marks FROM enrollments WHERE marks >= {min_m} AND marks <= {max_m}",
        [
            "Find student_id and marks where marks >= {min_m} and marks <= {max_m}.",
            "Show student IDs and scores for marks at least {min_m} and at most {max_m}.",
            "List student_id and marks greater than or equal to {min_m} and less than or equal to {max_m}.",
            "Retrieve student ID and marks between bounds marks >= {min_m} and marks <= {max_m}.",
        ],
        [
            {"min_m": "80", "max_m": "90"},
            {"min_m": "75", "max_m": "85"},
            {"min_m": "85", "max_m": "95"},
            {"min_m": "70", "max_m": "80"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT course_id, marks FROM enrollments WHERE student_id = {sid}",
        [
            "Show course_id and marks for student ID {sid}.",
            "List course IDs and scores where student_id = {sid}.",
            "Find the courses and marks obtained by student {sid}.",
            "Retrieve course_id and marks for student_id equal to {sid}.",
        ],
        [{"sid": "1"}, {"sid": "2"}, {"sid": "5"}, {"sid": "10"}],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, student_id, marks FROM enrollments WHERE semester = {sem_sql} AND marks >= {marks}",
        [
            "List enrollment_id, student_id, and marks in {sem_nl} where marks >= {marks}.",
            "Show enrollment ID, student ID, and scores for {sem_nl} with marks at least {marks}.",
            "Find enrollments in {sem_nl} having marks greater than or equal to {marks}.",
            "Retrieve enrollment_id, student_id, and marks for semester = {sem_nl} and marks >= {marks}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "85"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "90"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "80"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "82"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT student_id, course_id, marks FROM enrollments WHERE course_id = {cid} AND marks > {marks}",
        [
            "Show student_id, course_id, and marks for course {cid} where marks > {marks}.",
            "Find enrollments in course_id {cid} with marks greater than {marks}.",
            "List student ID, course ID, and scores in course {cid} above {marks}.",
            "Retrieve student_id, course_id, and marks when course_id = {cid} and marks > {marks}.",
        ],
        [
            {"cid": "101", "marks": "85"},
            {"cid": "102", "marks": "80"},
            {"cid": "104", "marks": "88"},
            {"cid": "107", "marks": "82"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, course_id, semester, marks FROM enrollments WHERE student_id = {sid} AND semester = {sem_sql}",
        [
            "Display enrollment_id, course_id, semester, and marks for student {sid} in {sem_nl}.",
            "Show enrollment records for student_id {sid} during {sem_nl}.",
            "Find enrollment ID, course ID, semester, and scores where student_id = {sid} and semester = {sem_nl}.",
            "Retrieve courses and marks enrolled by student {sid} in {sem_nl}.",
        ],
        [
            {"sid": "1", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sid": "2", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sid": "3", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sid": "6", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT student_id, semester, marks FROM enrollments WHERE marks < {marks} AND semester = {sem_sql}",
        [
            "List student_id, semester, and marks where marks < {marks} in {sem_nl}.",
            "Find students scoring below {marks} during {sem_nl}, returning student ID, semester, and marks.",
            "Show student_id, semester, and scores for {sem_nl} with marks less than {marks}.",
            "Retrieve student ID, semester, and marks when marks < {marks} and semester = {sem_nl}.",
        ],
        [
            {"marks": "75", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"marks": "80", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"marks": "78", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"marks": "82", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT * FROM enrollments WHERE marks != {marks}",
        [
            "Show all enrollments where marks != {marks}.",
            "Retrieve enrollment records whose marks are not equal to {marks}.",
            "Find complete enrollment entries excluding score {marks}.",
            "Display all columns from enrollments with marks != {marks}.",
        ],
        [{"marks": "80"}, {"marks": "85"}, {"marks": "90"}, {"marks": "75"}],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, student_id, course_id FROM enrollments WHERE semester != {sem_sql}",
        [
            "Show enrollment_id, student_id, and course_id where semester != {sem_nl}.",
            "List enrollment, student, and course IDs not in {sem_nl}.",
            "Find enrollments whose semester is not equal to {sem_nl}.",
            "Retrieve enrollment ID, student ID, and course ID excluding {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT student_id, course_id FROM enrollments WHERE course_id = {c1} OR course_id = {c2}",
        [
            "Show student_id and course_id where course_id = {c1} or course_id = {c2}.",
            "List student and course IDs enrolled in course {c1} or course {c2}.",
            "Find enrollments matching course {c1} or {c2}, displaying student_id and course_id.",
            "Retrieve student IDs and course IDs for course_id = {c1} or course_id = {c2}.",
        ],
        [
            {"c1": "101", "c2": "102"},
            {"c1": "103", "c2": "104"},
            {"c1": "105", "c2": "106"},
            {"c1": "107", "c2": "108"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT student_id, marks FROM enrollments WHERE marks > {m1} OR marks < {m2}",
        [
            "Find student_id and marks where marks > {m1} or marks < {m2}.",
            "List student IDs and marks exceeding {m1} or below {m2}.",
            "Show enrollments with score greater than {m1} or less than {m2}, returning student_id and marks.",
            "Retrieve student ID and scores where marks > {m1} or marks < {m2}.",
        ],
        [
            {"m1": "90", "m2": "72"},
            {"m1": "92", "m2": "75"},
            {"m1": "88", "m2": "70"},
            {"m1": "94", "m2": "74"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT * FROM enrollments WHERE student_id != {sid} AND marks >= {marks}",
        [
            "Show all enrollment details where student_id != {sid} and marks >= {marks}.",
            "Retrieve enrollments excluding student {sid} having marks at least {marks}.",
            "Find full enrollment records with student_id not equal to {sid} and marks greater than or equal to {marks}.",
            "List all fields from enrollments for student_id != {sid} and marks >= {marks}.",
        ],
        [
            {"sid": "1", "marks": "90"},
            {"sid": "2", "marks": "88"},
            {"sid": "5", "marks": "85"},
            {"sid": "10", "marks": "82"},
        ],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, student_id, course_id, semester FROM enrollments WHERE course_id = {cid}",
        [
            "List enrollment_id, student_id, course_id, and semester where course_id = {cid}.",
            "Show enrollment, student, course ID, and semester for course {cid}.",
            "Find all enrollments for course_id equal to {cid} excluding marks.",
            "Retrieve enrollment ID, student ID, course ID, and semester of course {cid}.",
        ],
        [{"cid": "101"}, {"cid": "103"}, {"cid": "106"}, {"cid": "108"}],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, marks FROM enrollments WHERE enrollment_id <= {eid}",
        [
            "Show enrollment_id and marks where enrollment_id <= {eid}.",
            "List enrollment IDs and scores with ID at most {eid}.",
            "Find enrollments having enrollment_id less than or equal to {eid}, showing ID and marks.",
            "Retrieve enrollment_id and marks for enrollment_id <= {eid}.",
        ],
        [{"eid": "10"}, {"eid": "15"}, {"eid": "20"}, {"eid": "25"}],
    ),
    _s(
        "train", "single_table_filter_projection", "enrollments",
        "SELECT student_id, course_id, marks FROM enrollments WHERE (semester = {sem_sql} AND marks >= {marks})",
        [
            "Display student_id, course_id, and marks in {sem_nl} with marks >= {marks}.",
            "Show student ID, course ID, and scores for {sem_nl} where marks at least {marks}.",
            "Find learners scoring greater than or equal to {marks} in {sem_nl}, listing student_id, course_id, marks.",
            "Retrieve student ID, course ID, and marks for semester = {sem_nl} and marks >= {marks}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "85"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "88"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "90"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "80"},
        ],
    ),
]

_POP1_VAL: list[TemplateSpec] = [
    _s(
        "val", "single_table_filter_projection", "students",
        "SELECT name, age, cgpa FROM students WHERE cgpa >= {cgpa}",
        [
            "Show name, age, and CGPA for students with cgpa >= {cgpa}.",
            "List names, ages, and GPAs of learners whose CGPA is at least {cgpa}.",
            "Find students having CGPA greater than or equal to {cgpa}, displaying name, age, cgpa.",
        ],
        [{"cgpa": "8.5"}, {"cgpa": "9.0"}, {"cgpa": "8.0"}],
    ),
    _s(
        "val", "single_table_filter_projection", "students",
        "SELECT student_id, name, cgpa FROM students WHERE age != {age}",
        [
            "List student_id, name, and CGPA where age != {age}.",
            "Show student ID, name, and GPA for learners whose age is not equal to {age}.",
            "Find ID, name, and cgpa of students not aged {age}.",
        ],
        [{"age": "20"}, {"age": "21"}, {"age": "22"}],
    ),
    _s(
        "val", "single_table_filter_projection", "students",
        "SELECT name, department FROM students WHERE department = {dept_sql} AND age < {age}",
        [
            "Show name and department for {dept_nl} students where age < {age}.",
            "Find learners in {dept_nl} younger than {age}, displaying name and department.",
            "List student name and branch in {dept_nl} with age less than {age}.",
        ],
        _dept_age_bindings(["21", "22", "21"], dept_start=0),
    ),
    _s(
        "val", "single_table_filter_projection", "students",
        "SELECT student_id, department, cgpa FROM students WHERE cgpa < {cgpa} OR department = {dept_sql}",
        [
            "Retrieve student_id, department, and CGPA where cgpa < {cgpa} or department = {dept_nl}.",
            "Show IDs, branches, and GPAs for students scoring below {cgpa} or enrolled in {dept_nl}.",
            "List student ID, department, and cgpa with GPA less than {cgpa} or branch {dept_nl}.",
        ],
        _dept_cgpa_bindings(["7.5", "8.0", "7.8"], dept_start=1),
    ),
    _s(
        "val", "single_table_filter_projection", "students",
        "SELECT student_id, name, age, department FROM students WHERE department != {dept_sql}",
        [
            "Show student_id, name, age, and department where department != {dept_nl}.",
            "List ID, name, age, and branch for students not in {dept_nl}.",
            "Find students whose department is not equal to {dept_nl}, omitting cgpa.",
        ],
        _DEPTS[:3],
    ),
    _s(
        "val", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name FROM courses WHERE credits >= {credits}",
        [
            "Find course_id and course_name where credits >= {credits}.",
            "List IDs and names of courses with at least {credits} credits.",
            "Show course ID and name for courses having credits greater than or equal to {credits}.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}],
    ),
    _s(
        "val", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name, credits FROM courses WHERE course_name = {course_sql}",
        [
            "List course_id, course_name, and credits for {course_nl}.",
            "Show the course ID, title, and credit count where course_name = {course_nl}.",
            "Find course_id, course_name, and credits matching {course_nl}.",
        ],
        _COURSES[:3],
    ),
    _s(
        "val", "single_table_filter_projection", "courses",
        "SELECT course_name, credits FROM courses WHERE course_id > {cid} AND credits != {credits}",
        [
            "Show course_name and credits where course_id > {cid} and credits != {credits}.",
            "List names and credit hours for courses with ID above {cid} and credits not equal to {credits}.",
            "Find courses having course_id greater than {cid} and credits differing from {credits}.",
        ],
        [
            {"cid": "101", "credits": "3"},
            {"cid": "102", "credits": "4"},
            {"cid": "103", "credits": "3"},
        ],
    ),
    _s(
        "val", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, student_id, marks FROM enrollments WHERE marks > {marks}",
        [
            "List enrollment_id, student_id, and marks where marks > {marks}.",
            "Show enrollment ID, student ID, and scores above {marks}.",
            "Find enrollments having marks greater than {marks}.",
        ],
        [{"marks": "85"}, {"marks": "90"}, {"marks": "80"}],
    ),
    _s(
        "val", "single_table_filter_projection", "enrollments",
        "SELECT student_id, course_id, marks FROM enrollments WHERE semester = {sem_sql} AND marks <= {marks}",
        [
            "Find student_id, course_id, and marks in {sem_nl} where marks <= {marks}.",
            "Show enrollments in {sem_nl} having scores at most {marks}.",
            "List student ID, course ID, and marks for {sem_nl} less than or equal to {marks}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "80"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "85"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "75"},
        ],
    ),
    _s(
        "val", "single_table_filter_projection", "enrollments",
        "SELECT course_id, semester, marks FROM enrollments WHERE student_id != {sid} AND course_id = {cid}",
        [
            "Show course_id, semester, and marks where student_id != {sid} and course_id = {cid}.",
            "List course, semester, and scores for course {cid} excluding student {sid}.",
            "Find enrollments in course {cid} where student_id is not equal to {sid}.",
        ],
        [
            {"sid": "1", "cid": "101"},
            {"sid": "2", "cid": "102"},
            {"sid": "3", "cid": "104"},
        ],
    ),
    _s(
        "val", "single_table_filter_projection", "enrollments",
        "SELECT * FROM enrollments WHERE course_id != {cid} AND semester = {sem_sql}",
        [
            "Retrieve all enrollment fields where course_id != {cid} and semester = {sem_nl}.",
            "Show complete enrollment rows in {sem_nl} excluding course {cid}.",
            "List all columns from enrollments in {sem_nl} with course_id not equal to {cid}.",
        ],
        [
            {"cid": "101", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"cid": "102", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"cid": "105", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
        ],
    ),
    _s(
        "val", "single_table_filter_projection", "students",
        "SELECT student_id, cgpa FROM students WHERE age > {age} AND cgpa >= {cgpa}",
        [
            "Find student_id and CGPA where age > {age} and cgpa >= {cgpa}.",
            "Show IDs and GPAs for students older than {age} with CGPA at least {cgpa}.",
            "Retrieve student ID and cgpa having age greater than {age} and GPA greater than or equal to {cgpa}.",
        ],
        [{"age": "20", "cgpa": "8.5"}, {"age": "21", "cgpa": "8.0"}, {"age": "19", "cgpa": "8.8"}],
    ),
    _s(
        "val", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, student_id, course_id FROM enrollments WHERE marks >= {marks}",
        [
            "Show enrollment_id, student_id, and course_id where marks >= {marks}.",
            "List enrollment, student, and course IDs having scores at least {marks}.",
            "Find IDs from enrollments with marks greater than or equal to {marks}.",
        ],
        [{"marks": "85"}, {"marks": "90"}, {"marks": "88"}],
    ),
]

_POP1_TEST: list[TemplateSpec] = [
    _s(
        "test", "single_table_filter_projection", "students",
        "SELECT name, age, cgpa FROM students WHERE department != {dept_sql}",
        [
            "Show name, age, and CGPA for students where department != {dept_nl}.",
            "List learners not in {dept_nl}, returning name, age, and GPA.",
            "Find student name, age, and cgpa for departments not equal to {dept_nl}.",
        ],
        _DEPTS[:3],
    ),
    _s(
        "test", "single_table_filter_projection", "students",
        "SELECT student_id, name, department FROM students WHERE cgpa <= {cgpa}",
        [
            "List student_id, name, and department where cgpa <= {cgpa}.",
            "Show student IDs, names, and branches having GPA at most {cgpa}.",
            "Find students with CGPA less than or equal to {cgpa}, returning ID, name, department.",
        ],
        [{"cgpa": "8.0"}, {"cgpa": "8.5"}, {"cgpa": "7.5"}],
    ),
    _s(
        "test", "single_table_filter_projection", "students",
        "SELECT student_id, name, cgpa FROM students WHERE age >= {age} AND department = {dept_sql}",
        [
            "Show student_id, name, and CGPA for {dept_nl} students where age >= {age}.",
            "List ID, name, and GPA of {dept_nl} learners aged at least {age}.",
            "Find students from {dept_nl} with age greater than or equal to {age}.",
        ],
        _dept_age_bindings(["21", "20", "22"], dept_start=0),
    ),
    _s(
        "test", "single_table_filter_projection", "students",
        "SELECT name, age, cgpa FROM students WHERE age < {age} OR cgpa >= {cgpa}",
        [
            "Find name, age, and CGPA where age < {age} or cgpa >= {cgpa}.",
            "Show students younger than {age} or with CGPA at least {cgpa}, listing name, age, cgpa.",
            "Retrieve name, age, and GPA for age less than {age} or cgpa greater than or equal to {cgpa}.",
        ],
        [{"age": "21", "cgpa": "9.0"}, {"age": "20", "cgpa": "8.8"}, {"age": "22", "cgpa": "9.1"}],
    ),
    _s(
        "test", "single_table_filter_projection", "students",
        "SELECT * FROM students WHERE age != {age} AND department = {dept_sql}",
        [
            "Show all student columns where age != {age} and department = {dept_nl}.",
            "Retrieve complete student records in {dept_nl} whose age is not equal to {age}.",
            "List every field for {dept_nl} learners excluding age {age}.",
        ],
        _dept_age_bindings(["20", "21", "22"], dept_start=2),
    ),
    _s(
        "test", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name FROM courses WHERE credits != {credits}",
        [
            "Show course_id and course_name where credits != {credits}.",
            "List IDs and titles of courses not equal to {credits} credits.",
            "Find course ID and name for subjects whose credits differ from {credits}.",
        ],
        [{"credits": "3"}, {"credits": "4"}, {"credits": "5"}],
    ),
    _s(
        "test", "single_table_filter_projection", "courses",
        "SELECT course_id, course_name, credits FROM courses WHERE course_id <= {cid}",
        [
            "Display course_id, course_name, and credits where course_id <= {cid}.",
            "List full course details for IDs at most {cid}.",
            "Find courses with course_id less than or equal to {cid}.",
        ],
        [{"cid": "104"}, {"cid": "105"}, {"cid": "106"}],
    ),
    _s(
        "test", "single_table_filter_projection", "courses",
        "SELECT course_name FROM courses WHERE credits = {credits} AND course_id != {cid}",
        [
            "List course names where credits = {credits} and course_id != {cid}.",
            "Show names of {credits}-credit courses excluding course ID {cid}.",
            "Find subjects equal to {credits} credits whose course_id is not equal to {cid}.",
        ],
        [
            {"credits": "4", "cid": "101"},
            {"credits": "3", "cid": "103"},
            {"credits": "4", "cid": "105"},
        ],
    ),
    _s(
        "test", "single_table_filter_projection", "enrollments",
        "SELECT student_id, course_id, marks FROM enrollments WHERE marks != {marks}",
        [
            "Find student_id, course_id, and marks where marks != {marks}.",
            "List enrollments whose marks are not equal to {marks}, displaying student ID, course ID, marks.",
            "Show student, course, and score for enrollments with marks differing from {marks}.",
        ],
        [{"marks": "80"}, {"marks": "85"}, {"marks": "90"}],
    ),
    _s(
        "test", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, marks FROM enrollments WHERE marks > {marks} AND semester = {sem_sql}",
        [
            "Show enrollment_id and marks where marks > {marks} in {sem_nl}.",
            "List enrollment IDs and scores above {marks} during {sem_nl}.",
            "Find enrollment_id and marks for {sem_nl} with marks greater than {marks}.",
        ],
        [
            {"marks": "85", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"marks": "88", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"marks": "80", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
        ],
    ),
    _s(
        "test", "single_table_filter_projection", "enrollments",
        "SELECT student_id, semester, marks FROM enrollments WHERE student_id >= {sid} AND marks < {marks}",
        [
            "List student_id, semester, and marks where student_id >= {sid} and marks < {marks}.",
            "Show student ID, semester, and scores below {marks} for student_id at least {sid}.",
            "Find enrollments with student_id greater than or equal to {sid} and marks less than {marks}.",
        ],
        [
            {"sid": "5", "marks": "80"},
            {"sid": "10", "marks": "85"},
            {"sid": "3", "marks": "75"},
        ],
    ),
    _s(
        "test", "single_table_filter_projection", "enrollments",
        "SELECT * FROM enrollments WHERE semester = {sem_sql} AND student_id = {sid}",
        [
            "Retrieve all enrollment columns for student {sid} in {sem_nl}.",
            "Show complete enrollment rows where semester = {sem_nl} and student_id = {sid}.",
            "Find all fields from enrollments matching {sem_nl} and student ID {sid}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "sid": "1"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "sid": "2"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "sid": "4"},
        ],
    ),
    _s(
        "test", "single_table_filter_projection", "students",
        "SELECT name, department, cgpa FROM students WHERE cgpa > {cgpa} AND age < {age}",
        [
            "Show name, department, and CGPA where cgpa > {cgpa} and age < {age}.",
            "List learners younger than {age} with GPA above {cgpa}, showing name, branch, cgpa.",
            "Find students having cgpa greater than {cgpa} and age less than {age}.",
        ],
        [{"cgpa": "8.5", "age": "22"}, {"cgpa": "8.0", "age": "21"}, {"cgpa": "8.8", "age": "22"}],
    ),
    _s(
        "test", "single_table_filter_projection", "enrollments",
        "SELECT enrollment_id, student_id, course_id, marks FROM enrollments WHERE marks <= {marks}",
        [
            "Display enrollment_id, student_id, course_id, and marks where marks <= {marks}.",
            "Show enrollments having marks at most {marks}, excluding semester.",
            "Find enrollment ID, student ID, course ID, and scores less than or equal to {marks}.",
        ],
        [{"marks": "75"}, {"marks": "80"}, {"marks": "72"}],
    ),
]


# =============================================================================
# POPULATION 2: Ordering, Top-K Limits & Implicit Superlatives (~15%)
# Target counts: Train = 21*4 = 84, Val = 6*3 = 18, Test = 6*3 = 18
# =============================================================================

_POP2_TRAIN: list[TemplateSpec] = [
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT name, cgpa FROM students ORDER BY cgpa DESC LIMIT 1",
        [
            "Who has the highest GPA among all students?",
            "Find the student with the top CGPA, showing their name and CGPA.",
            "Which student achieved the maximum GPA overall?",
            "Show the name and CGPA of the highest scoring student.",
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT name, cgpa FROM students ORDER BY cgpa ASC LIMIT 1",
        [
            "Who has the lowest CGPA among all students?",
            "Find the student with the minimum GPA, listing name and cgpa.",
            "Which learner holds the smallest CGPA overall?",
            "Show the name and CGPA of the student with the worst GPA.",
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT student_id, name, age FROM students ORDER BY age ASC LIMIT 1",
        [
            "Who is the youngest student, returning student ID, name, and age?",
            "Find the student_id, name, and age of the student with the lowest age.",
            "Which student has the minimum age, showing ID, name, and age?",
            "Show the youngest learner along with their student ID and age.",
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "courses",
        "SELECT course_name, credits FROM courses ORDER BY credits ASC LIMIT 1",
        [
            "Which course has the fewest credits?",
            "Find the course with the minimum number of credits.",
            "Show the course name and credits for the lowest credit course.",
            "What subject carries the smallest credit load?",
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "enrollments",
        "SELECT enrollment_id, student_id, marks FROM enrollments ORDER BY marks ASC LIMIT 1",
        [
            "Which enrollment has the lowest marks?",
            "Find the enrollment ID, student ID, and marks of the minimum mark entry.",
            "Show the enrollment record with the smallest score.",
            "Who received the lowest marks in enrollments, returning enrollment_id, student_id, marks?",
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "enrollments",
        "SELECT enrollment_id, marks FROM enrollments ORDER BY marks DESC LIMIT 1",
        [
            "Which enrollment ID has the highest marks?",
            "Find the enrollment_id and marks for the top enrollment score.",
            "Show the highest marks scored across enrollments with its enrollment ID.",
            "Retrieve enrollment ID and marks of the best enrollment entry.",
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT student_id, name, age, cgpa FROM students ORDER BY cgpa DESC LIMIT {k}",
        [
            "Show the top {k} students ranked by highest CGPA with ID, name, age, and cgpa.",
            "List the {k} highest GPA students including student_id, name, age, and cgpa.",
            "Find the top {k} learners ordered by descending CGPA.",
            "Retrieve student ID, name, age, and CGPA for the first {k} students sorted descending by cgpa.",
        ],
        [{"k": "3"}, {"k": "5"}, {"k": "4"}, {"k": "2"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT student_id, name, age FROM students ORDER BY age DESC LIMIT {k}",
        [
            "Show the {k} oldest students with their student ID, name, and age.",
            "List the top {k} students sorted by age descending, returning student_id, name, and age.",
            "Find the {k} eldest learners showing ID, name, and age.",
            "Retrieve student_id, name, and age for the top {k} students by descending age.",
        ],
        [{"k": "3"}, {"k": "5"}, {"k": "4"}, {"k": "6"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT name, department, cgpa FROM students WHERE department = {dept_sql} ORDER BY cgpa DESC LIMIT {k}",
        [
            "Find the top {k} students in {dept_nl} sorted by highest CGPA, showing name, department, and cgpa.",
            "List the {k} highest GPA students from {dept_nl} with name, branch, and GPA.",
            "Show name, department, and CGPA for the top {k} {dept_nl} learners ordered descending by cgpa.",
            "Retrieve the top {k} performers in {dept_nl} ranked by CGPA descending.",
        ],
        [
            {"dept_sql": "'CSE'", "dept_nl": "Computer Science", "k": "3"},
            {"dept_sql": "'ECE'", "dept_nl": "Electrical Engineering", "k": "2"},
            {"dept_sql": "'ISE'", "dept_nl": "Information Science", "k": "2"},
            {"dept_sql": "'AI&DS'", "dept_nl": "Artificial Intelligence", "k": "3"},
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT name, department, cgpa FROM students ORDER BY department ASC, cgpa DESC",
        [
            "Sort all students alphabetically by department and then by highest CGPA, returning name, department, and cgpa.",
            "List student name, department, and GPA ordered ascending by department and descending by cgpa.",
            "Show students grouped visually by branch in ascending order and sorted descending by CGPA.",
            "Retrieve name, department, and cgpa ordered by department ASC, cgpa DESC.",
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT student_id, name, age, department FROM students WHERE cgpa >= {cgpa} ORDER BY age ASC LIMIT {k}",
        [
            "Find the {k} youngest students with cgpa >= {cgpa}, showing student_id, name, age, and department.",
            "Show ID, name, age, and department for top {k} learners having GPA at least {cgpa} sorted by age ascending.",
            "List the first {k} students ordered by ascending age where cgpa >= {cgpa}.",
            "Retrieve the {k} youngest learners whose CGPA is greater than or equal to {cgpa}.",
        ],
        [
            {"cgpa": "8.0", "k": "3"},
            {"cgpa": "8.5", "k": "4"},
            {"cgpa": "7.5", "k": "5"},
            {"cgpa": "8.2", "k": "2"},
        ],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT * FROM students WHERE age >= {age} ORDER BY cgpa ASC LIMIT {k}",
        [
            "Show all details of the {k} lowest CGPA students where age >= {age}.",
            "List the bottom {k} GPA student records among learners aged at least {age}.",
            "Find full student rows ordered ascending by CGPA with limit {k} when age >= {age}.",
            "Retrieve top {k} students sorted by lowest CGPA having age greater than or equal to {age}.",
        ],
        [{"age": "20", "k": "3"}, {"age": "21", "k": "2"}, {"age": "20", "k": "4"}, {"age": "19", "k": "5"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "courses",
        "SELECT course_id, course_name, credits FROM courses ORDER BY credits DESC LIMIT {k}",
        [
            "Show the top {k} courses sorted descending by credits with ID, name, and credits.",
            "List {k} courses having the highest credit count, displaying course_id, course_name, and credits.",
            "Find the first {k} courses ordered by credits DESC.",
            "Retrieve course ID, title, and credits for the top {k} credit-heavy courses.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "5"}, {"k": "2"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "courses",
        "SELECT course_name, credits FROM courses ORDER BY course_name DESC LIMIT {k}",
        [
            "List {k} courses sorted reverse-alphabetically by course name with their credits.",
            "Show course_name and credits ordered descending by course_name with limit {k}.",
            "Find the first {k} course names and credits in Z-to-A order.",
            "Retrieve top {k} courses sorted by course_name DESC.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "5"}, {"k": "2"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "enrollments",
        "SELECT enrollment_id, student_id, course_id, marks FROM enrollments ORDER BY marks DESC LIMIT {k}",
        [
            "Show the top {k} enrollment scores with enrollment_id, student_id, course_id, and marks.",
            "List the {k} highest marks across enrollments including all IDs and marks.",
            "Find top {k} enrollments sorted descending by marks.",
            "Retrieve the {k} highest-scoring enrollment entries with enrollment ID, student ID, course ID, and marks.",
        ],
        [{"k": "5"}, {"k": "3"}, {"k": "4"}, {"k": "6"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "enrollments",
        "SELECT student_id, marks FROM enrollments WHERE marks >= {marks} ORDER BY marks ASC LIMIT {k}",
        [
            "Show the first {k} student IDs and marks sorted ascending where marks >= {marks}.",
            "List the lowest {k} scores at or above {marks} with student_id and marks.",
            "Find {k} enrollments ordered ascending by marks where marks greater than or equal to {marks}.",
            "Retrieve top {k} ascending marks >= {marks} with student IDs.",
        ],
        [{"marks": "80", "k": "3"}, {"marks": "85", "k": "4"}, {"marks": "75", "k": "5"}, {"marks": "82", "k": "2"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "enrollments",
        "SELECT enrollment_id, student_id, marks FROM enrollments WHERE course_id = {cid} ORDER BY marks ASC LIMIT {k}",
        [
            "Find the {k} lowest marks in course {cid}, displaying enrollment_id, student_id, and marks.",
            "Show the bottom {k} enrollment scores for course_id {cid}.",
            "List enrollment ID, student ID, and marks for course {cid} ordered ascending by marks with limit {k}.",
            "Retrieve the {k} smallest marks in course {cid}.",
        ],
        [{"cid": "101", "k": "3"}, {"cid": "102", "k": "2"}, {"cid": "104", "k": "3"}, {"cid": "106", "k": "2"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "enrollments",
        "SELECT student_id, semester, marks FROM enrollments ORDER BY semester DESC, marks ASC LIMIT {k}",
        [
            "Show top {k} enrollments ordered by descending semester and ascending marks, returning student_id, semester, marks.",
            "List {k} student scores sorted by semester DESC and marks ASC.",
            "Find first {k} student_id, semester, and marks sorted reverse by semester then lowest marks.",
            "Retrieve {k} enrollment entries ordered by semester DESC, marks ASC.",
        ],
        [{"k": "5"}, {"k": "3"}, {"k": "6"}, {"k": "4"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "students",
        "SELECT student_id, name FROM students ORDER BY student_id DESC LIMIT {k}",
        [
            "Show the last {k} student IDs and names ordered descending by student_id.",
            "List {k} students with the highest student IDs, returning student_id and name.",
            "Find the top {k} student records sorted descending by student ID.",
            "Retrieve student_id and name ordered by student_id DESC limit {k}.",
        ],
        [{"k": "5"}, {"k": "3"}, {"k": "4"}, {"k": "6"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "courses",
        "SELECT course_id, course_name, credits FROM courses ORDER BY course_id ASC LIMIT {k}",
        [
            "List the first {k} courses ordered ascending by course_id with ID, name, and credits.",
            "Show course_id, course_name, and credits sorted by course ID ascending with limit {k}.",
            "Find top {k} courses in ascending order of course_id.",
            "Retrieve the first {k} course records sorted by course ID.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "5"}, {"k": "2"}],
    ),
    _s(
        "train", "ordering_topk_superlatives", "enrollments",
        "SELECT * FROM enrollments WHERE semester = {sem_sql} ORDER BY enrollment_id DESC LIMIT {k}",
        [
            "Retrieve the latest {k} enrollment records from {sem_nl} sorted descending by enrollment_id.",
            "Show all columns for top {k} {sem_nl} enrollments ordered by enrollment_id DESC.",
            "Find the {k} highest enrollment ID entries during {sem_nl}.",
            "List full enrollment rows in {sem_nl} sorted descending by enrollment ID with limit {k}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "k": "4"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "k": "5"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "k": "3"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "k": "4"},
        ],
    ),
]

_POP2_VAL: list[TemplateSpec] = [
    _s(
        "val", "ordering_topk_superlatives", "students",
        "SELECT name, age FROM students ORDER BY age DESC LIMIT 1",
        [
            "Who is the oldest student?",
            "Find the name and age of the eldest student.",
            "Which student has the maximum age?",
        ],
    ),
    _s(
        "val", "ordering_topk_superlatives", "courses",
        "SELECT course_name, credits FROM courses ORDER BY credits DESC LIMIT 1",
        [
            "Which course has the most credits?",
            "Find the course with the highest credit load.",
            "Show the course_name and credits of the largest credit course.",
        ],
    ),
    _s(
        "val", "ordering_topk_superlatives", "students",
        "SELECT student_id, name, cgpa FROM students WHERE department = {dept_sql} ORDER BY cgpa DESC LIMIT {k}",
        [
            "Show the top {k} students in {dept_nl} by highest CGPA with ID, name, and cgpa.",
            "List student_id, name, and GPA of the {k} best performers in {dept_nl}.",
            "Find the {k} highest CGPA {dept_nl} students ordered by cgpa DESC.",
        ],
        [
            {"dept_sql": "'CSE'", "dept_nl": "Computer Science", "k": "3"},
            {"dept_sql": "'ECE'", "dept_nl": "Electrical Engineering", "k": "2"},
            {"dept_sql": "'AI&DS'", "dept_nl": "Artificial Intelligence", "k": "2"},
        ],
    ),
    _s(
        "val", "ordering_topk_superlatives", "students",
        "SELECT name, age, cgpa FROM students ORDER BY cgpa ASC LIMIT {k}",
        [
            "Show the {k} lowest CGPA students with their name, age, and CGPA.",
            "List the bottom {k} learners ordered ascending by GPA.",
            "Find name, age, and cgpa for top {k} students sorted by ascending cgpa.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "5"}],
    ),
    _s(
        "val", "ordering_topk_superlatives", "enrollments",
        "SELECT enrollment_id, student_id, marks FROM enrollments WHERE semester = {sem_sql} ORDER BY marks DESC LIMIT {k}",
        [
            "Show the top {k} marks in {sem_nl} with enrollment_id, student_id, and marks.",
            "List the {k} highest scoring enrollments during {sem_nl} with enrollment ID, student ID, and marks.",
            "Find enrollment ID, student ID, and marks for top {k} performers in {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "k": "3"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "k": "4"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "k": "5"},
        ],
    ),
    _s(
        "val", "ordering_topk_superlatives", "courses",
        "SELECT course_id, course_name, credits FROM courses ORDER BY course_name ASC LIMIT {k}",
        [
            "List the first {k} courses alphabetically by course name with their IDs and credits.",
            "Show course_id, course_name, and credits ordered ascending by course_name with limit {k}.",
            "Find {k} courses sorted A-to-Z by name returning ID, title, and credit hours.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "5"}],
    ),
]

_POP2_TEST: list[TemplateSpec] = [
    _s(
        "test", "ordering_topk_superlatives", "students",
        "SELECT student_id, name, department, cgpa FROM students ORDER BY cgpa DESC LIMIT 1",
        [
            "Which student has the top CGPA, showing student ID, name, department, and CGPA?",
            "Find the highest GPA learner and list their ID, name, branch, and CGPA.",
            "Who ranks first in CGPA across students with ID, name, department, and cgpa?",
        ],
    ),
    _s(
        "test", "ordering_topk_superlatives", "students",
        "SELECT name, age FROM students WHERE department = {dept_sql} ORDER BY age ASC LIMIT 1",
        [
            "Who is the youngest student in {dept_nl}?",
            "Find the lowest age student in {dept_nl}, returning name and age.",
            "Which {dept_nl} learner is the youngest?",
        ],
        _DEPTS[:3],
    ),
    _s(
        "test", "ordering_topk_superlatives", "students",
        "SELECT student_id, name, cgpa FROM students ORDER BY age ASC, cgpa DESC LIMIT {k}",
        [
            "Show the top {k} students ordered by youngest age and highest CGPA with ID, name, and cgpa.",
            "List {k} student IDs, names, and GPAs sorted by age ASC and cgpa DESC.",
            "Find the first {k} students prioritized by minimum age then maximum GPA.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "5"}],
    ),
    _s(
        "test", "ordering_topk_superlatives", "enrollments",
        "SELECT enrollment_id, student_id, marks FROM enrollments WHERE marks < {marks} ORDER BY marks DESC LIMIT {k}",
        [
            "Find the top {k} highest marks below {marks}, displaying enrollment_id, student_id, and marks.",
            "List {k} enrollments sorted descending by marks where marks < {marks}.",
            "Show enrollment ID, student ID, and scores for the highest {k} scores under {marks}.",
        ],
        [{"marks": "85", "k": "3"}, {"marks": "90", "k": "4"}, {"marks": "80", "k": "3"}],
    ),
    _s(
        "test", "ordering_topk_superlatives", "courses",
        "SELECT * FROM courses ORDER BY credits DESC, course_id ASC LIMIT {k}",
        [
            "Show top {k} courses sorted by highest credits then lowest course_id.",
            "Retrieve all fields for the first {k} courses ordered by credits DESC, course_id ASC.",
            "List {k} full course rows prioritized by descending credits and ascending course ID.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "2"}],
    ),
    _s(
        "test", "ordering_topk_superlatives", "students",
        "SELECT name, department, age FROM students WHERE cgpa > {cgpa} ORDER BY age DESC LIMIT {k}",
        [
            "List the {k} oldest students with cgpa > {cgpa}, showing name, department, and age.",
            "Find the top {k} eldest learners having GPA greater than {cgpa}.",
            "Show name, branch, and age for the first {k} students ordered by age DESC where cgpa > {cgpa}.",
        ],
        [{"cgpa": "8.0", "k": "3"}, {"cgpa": "8.5", "k": "2"}, {"cgpa": "7.5", "k": "4"}],
    ),
]


# =============================================================================
# POPULATION 3: Aggregations & Grouping (~25%)
# Target counts: Train = 35*4 = 140, Val = 10*3 = 30, Test = 10*3 = 30
# =============================================================================

_POP3_TRAIN: list[TemplateSpec] = [
    # Unfiltered global aggregates (students, courses, enrollments)
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT COUNT(*) FROM students",
        [
            "How many total students are in the database?",
            "Count the total number of students.",
            "Find the overall count of student rows.",
            "Return the total number of records in students.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "courses",
        "SELECT COUNT(*) FROM courses",
        [
            "How many courses are offered in total?",
            "Count all available courses.",
            "Find the total number of rows in courses.",
            "Show how many subjects exist in the courses table.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT AVG(cgpa) FROM students",
        [
            "What is the average CGPA across all students?",
            "Compute the mean GPA of all learners.",
            "Find the overall average student CGPA.",
            "Calculate AVG of cgpa in the students table.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT MIN(cgpa), MAX(cgpa) FROM students",
        [
            "What are the minimum and maximum CGPAs among students?",
            "Find the lowest and highest GPA values across students.",
            "Show MIN and MAX cgpa from the students table.",
            "Retrieve both the smallest and largest CGPA recorded.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "courses",
        "SELECT SUM(credits) FROM courses",
        [
            "What is the total sum of credits across all courses?",
            "Calculate the combined credits of every course.",
            "Find the total number of credit hours in courses.",
            "Compute SUM of credits for all subjects.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT AVG(marks) FROM enrollments",
        [
            "What is the average marks across all enrollments?",
            "Compute the mean score of all student enrollments.",
            "Find overall average marks in enrollments.",
            "Calculate the average marks value.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT MAX(marks), MIN(marks) FROM enrollments",
        [
            "What are the highest and lowest marks across all enrollments?",
            "Find maximum and minimum enrollment scores.",
            "Show the top and bottom marks in the enrollments table.",
            "Retrieve MAX and MIN marks from enrollments.",
        ],
    ),

    # Filtered scalar aggregates
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT COUNT(*) FROM students WHERE department = {dept_sql}",
        [
            "How many students are in {dept_nl}?",
            "Count the number of {dept_nl} learners.",
            "Find the headcount of students where department = {dept_nl}.",
            "Show total students enrolled in {dept_nl}.",
        ],
        _DEPTS[:4],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT AVG(cgpa) FROM students WHERE department = {dept_sql}",
        [
            "What is the average CGPA of {dept_nl} students?",
            "Calculate mean GPA for department = {dept_nl}.",
            "Find average cgpa in {dept_nl}.",
            "Compute the average student GPA within {dept_nl}.",
        ],
        _DEPTS[1:5],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT MAX(cgpa) FROM students WHERE department = {dept_sql}",
        [
            "What is the highest CGPA in {dept_nl}?",
            "Find the maximum GPA among {dept_nl} students.",
            "Show MAX cgpa where department = {dept_nl}.",
            "Retrieve the top student CGPA in {dept_nl}.",
        ],
        _DEPTS[:4],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT COUNT(*) FROM students WHERE cgpa >= {cgpa}",
        [
            "How many students have CGPA >= {cgpa}?",
            "Count students whose GPA is at least {cgpa}.",
            "Find total number of learners with cgpa greater than or equal to {cgpa}.",
            "Return the count of students achieving CGPA >= {cgpa}.",
        ],
        [{"cgpa": "8.5"}, {"cgpa": "9.0"}, {"cgpa": "8.0"}, {"cgpa": "7.5"}],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT COUNT(*) FROM students WHERE age != {age}",
        [
            "How many students have age != {age}?",
            "Count students whose age is not equal to {age}.",
            "Find total learners not aged {age}.",
            "Return count of student rows where age != {age}.",
        ],
        [{"age": "20"}, {"age": "21"}, {"age": "22"}, {"age": "19"}],
    ),
    _s(
        "train", "aggregations_grouping", "courses",
        "SELECT COUNT(*) FROM courses WHERE credits = {credits}",
        [
            "How many courses carry {credits} credits?",
            "Count courses equal to {credits} credits.",
            "Find total subjects where credits = {credits}.",
            "Return the number of {credits}-credit courses.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}, {"credits": "3"}],
    ),
    _s(
        "train", "aggregations_grouping", "courses",
        "SELECT SUM(credits) FROM courses WHERE credits >= {credits}",
        [
            "What is the total credits of courses with credits >= {credits}?",
            "Compute SUM of credits for courses having at least {credits} credits.",
            "Find combined credit hours where credits greater than or equal to {credits}.",
            "Calculate sum of credits for courses >= {credits} credits.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}, {"credits": "3"}],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT COUNT(*) FROM enrollments WHERE semester = {sem_sql}",
        [
            "How many enrollments occurred in {sem_nl}?",
            "Count total enrollment rows during {sem_nl}.",
            "Find number of enrollments where semester = {sem_nl}.",
            "Show enrollment count for {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT AVG(marks) FROM enrollments WHERE semester = {sem_sql}",
        [
            "What is the average marks in {sem_nl}?",
            "Calculate mean marks for semester = {sem_nl}.",
            "Find AVG of marks during {sem_nl}.",
            "Compute average student score in {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT COUNT(*) FROM enrollments WHERE marks > {marks}",
        [
            "How many enrollments scored marks > {marks}?",
            "Count enrollments with score greater than {marks}.",
            "Find number of enrollment rows above {marks} marks.",
            "Return total enrollments having marks > {marks}.",
        ],
        [{"marks": "85"}, {"marks": "90"}, {"marks": "80"}, {"marks": "75"}],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT MAX(marks) FROM enrollments WHERE course_id = {cid}",
        [
            "What is the highest mark in course {cid}?",
            "Find MAX marks where course_id = {cid}.",
            "Show the top score recorded for course ID {cid}.",
            "Return maximum marks achieved in course {cid}.",
        ],
        [{"cid": "101"}, {"cid": "102"}, {"cid": "105"}, {"cid": "107"}],
    ),

    # GROUP BY queries
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT department, COUNT(*) FROM students GROUP BY department",
        [
            "How many students are in each department?",
            "Count total students per department.",
            "Show each branch alongside its student count.",
            "Group students by department and return the headcount for each.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT department, AVG(cgpa) FROM students GROUP BY department",
        [
            "What is the average CGPA for each department?",
            "Find mean GPA per department.",
            "Show every department and its average student CGPA.",
            "Calculate average CGPA grouped by department.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT department, MIN(cgpa), MAX(cgpa) FROM students GROUP BY department",
        [
            "Show the minimum and maximum CGPA in each department.",
            "Find lowest and highest GPA per branch.",
            "For each department, list MIN and MAX cgpa.",
            "Compute minimum and maximum student CGPA grouped by department.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT age, COUNT(*) FROM students GROUP BY age",
        [
            "Count how many students belong to each age.",
            "Show student count per age group.",
            "Group students by age and return the count of each.",
            "How many learners are there for each age?",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "courses",
        "SELECT credits, COUNT(*) FROM courses GROUP BY credits",
        [
            "How many courses are there for each credit value?",
            "Count total courses per credits group.",
            "Show each credit amount alongside how many courses carry it.",
            "Group courses by credits and count them.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT semester, COUNT(*) FROM enrollments GROUP BY semester",
        [
            "How many enrollments are in each semester?",
            "Count enrollment records per semester.",
            "Show each semester and its total number of enrollments.",
            "Group enrollments by semester and count them.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT semester, AVG(marks) FROM enrollments GROUP BY semester",
        [
            "What is the average marks in each semester?",
            "Find mean score per semester.",
            "Show each semester alongside its average marks.",
            "Compute AVG of marks grouped by semester.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT course_id, AVG(marks) FROM enrollments GROUP BY course_id",
        [
            "What is the average marks for each course ID?",
            "Find mean score per course_id.",
            "Show each course_id and its average marks.",
            "Compute AVG marks grouped by course ID.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT student_id, AVG(marks) FROM enrollments GROUP BY student_id",
        [
            "Calculate the average marks for each student ID.",
            "Show each student_id and their mean enrollment score.",
            "Find AVG marks per student ID.",
            "Group enrollments by student_id and show average marks.",
        ],
    ),

    # GROUP BY + HAVING + ORDER BY
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT department, COUNT(*) FROM students GROUP BY department HAVING COUNT(*) > {cnt}",
        [
            "Which departments have more than {cnt} students?",
            "Find departments with student count > {cnt}.",
            "Show department and count where group size is greater than {cnt}.",
            "List each department having over {cnt} learners.",
        ],
        [{"cnt": "3"}, {"cnt": "4"}, {"cnt": "2"}, {"cnt": "5"}],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT department, AVG(cgpa) FROM students GROUP BY department HAVING AVG(cgpa) >= {cgpa}",
        [
            "Which departments have an average CGPA >= {cgpa}?",
            "Find departments whose mean GPA is at least {cgpa}.",
            "Show department and average CGPA for departments having AVG cgpa greater than or equal to {cgpa}.",
            "List branches achieving average student GPA >= {cgpa}.",
        ],
        [{"cgpa": "8.5"}, {"cgpa": "8.2"}, {"cgpa": "8.0"}, {"cgpa": "8.4"}],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT course_id, COUNT(*) FROM enrollments GROUP BY course_id HAVING COUNT(*) >= {cnt}",
        [
            "Find course IDs with enrollment count >= {cnt}.",
            "Which course IDs have at least {cnt} enrollments?",
            "Show course_id and count for courses having COUNT(*) greater than or equal to {cnt}.",
            "List courses by ID enrolled by {cnt} or more students.",
        ],
        [{"cnt": "5"}, {"cnt": "6"}, {"cnt": "7"}, {"cnt": "4"}],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT student_id, AVG(marks) FROM enrollments GROUP BY student_id HAVING AVG(marks) > {marks}",
        [
            "Which student IDs have average marks > {marks}?",
            "Find student_id and mean marks where average score exceeds {marks}.",
            "Show students by ID whose AVG marks are greater than {marks}.",
            "List student_id and AVG(marks) having average marks > {marks}.",
        ],
        [{"marks": "85"}, {"marks": "88"}, {"marks": "80"}, {"marks": "82"}],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT department, COUNT(*) FROM students GROUP BY department ORDER BY COUNT(*) DESC LIMIT 1",
        [
            "Which department has the most students?",
            "Find the department with the highest student headcount.",
            "Show the branch name and count for the largest department.",
            "Identify the department containing the maximum number of students.",
        ],
    ),
    _s(
        "train", "aggregations_grouping", "students",
        "SELECT department, AVG(cgpa) FROM students GROUP BY department ORDER BY AVG(cgpa) DESC LIMIT {k}",
        [
            "Show the top {k} departments ranked by highest average CGPA.",
            "List the {k} branches with best mean student GPA.",
            "Find top {k} departments sorted descending by average CGPA.",
            "Retrieve {k} departments having the highest average CGPAs.",
        ],
        [{"k": "2"}, {"k": "3"}, {"k": "4"}, {"k": "1"}],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT course_id, AVG(marks) FROM enrollments GROUP BY course_id ORDER BY AVG(marks) DESC LIMIT {k}",
        [
            "Show the top {k} course IDs by highest average marks.",
            "List {k} courses by ID ordered descending by mean enrollment marks.",
            "Find the top {k} course_id rows ranked by AVG(marks) DESC.",
            "Retrieve the {k} highest scoring courses by ID on average.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "2"}, {"k": "5"}],
    ),
    _s(
        "train", "aggregations_grouping", "enrollments",
        "SELECT course_id, MAX(marks) FROM enrollments GROUP BY course_id HAVING MAX(marks) >= {marks}",
        [
            "Find course IDs whose maximum marks >= {marks}.",
            "Which courses by ID have top score at least {marks}?",
            "Show course_id and MAX(marks) having maximum marks greater than or equal to {marks}.",
            "List courses by ID where max marks >= {marks}.",
        ],
        [{"marks": "90"}, {"marks": "92"}, {"marks": "88"}, {"marks": "94"}],
    ),
]

_POP3_VAL: list[TemplateSpec] = [
    _s(
        "val", "aggregations_grouping", "enrollments",
        "SELECT COUNT(*) FROM enrollments",
        [
            "How many total enrollments exist in the table?",
            "Count all enrollment entries.",
            "Find the total row count of enrollments.",
        ],
    ),
    _s(
        "val", "aggregations_grouping", "students",
        "SELECT AVG(age) FROM students",
        [
            "What is the average age of all students?",
            "Calculate mean student age.",
            "Find AVG of age in students.",
        ],
    ),
    _s(
        "val", "aggregations_grouping", "students",
        "SELECT COUNT(*) FROM students WHERE department != {dept_sql}",
        [
            "How many students are in departments where department != {dept_nl}?",
            "Count students outside {dept_nl}.",
            "Find total number of students not equal to {dept_nl}.",
        ],
        _DEPTS[:3],
    ),
    _s(
        "val", "aggregations_grouping", "enrollments",
        "SELECT MIN(marks) FROM enrollments WHERE semester = {sem_sql}",
        [
            "What is the lowest mark scored in {sem_nl}?",
            "Find MIN marks where semester = {sem_nl}.",
            "Show the minimum enrollment score during {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
        ],
    ),
    _s(
        "val", "aggregations_grouping", "students",
        "SELECT department, AVG(age) FROM students GROUP BY department",
        [
            "What is the average age per department?",
            "Show each department alongside its mean student age.",
            "Group students by department and compute average age.",
        ],
    ),
    _s(
        "val", "aggregations_grouping", "enrollments",
        "SELECT student_id, COUNT(*) FROM enrollments GROUP BY student_id",
        [
            "How many enrollments does each student ID have?",
            "Count enrollments per student_id.",
            "Show student_id and total course count from enrollments.",
        ],
    ),
    _s(
        "val", "aggregations_grouping", "enrollments",
        "SELECT course_id, MIN(marks), MAX(marks) FROM enrollments GROUP BY course_id",
        [
            "Find the minimum and maximum marks per course ID.",
            "Show each course_id with its lowest and highest scores.",
            "Group enrollments by course_id and return MIN and MAX marks.",
        ],
    ),
    _s(
        "val", "aggregations_grouping", "students",
        "SELECT department, MAX(cgpa) FROM students GROUP BY department HAVING MAX(cgpa) > {cgpa}",
        [
            "Which departments have a maximum CGPA > {cgpa}?",
            "Find departments whose top GPA exceeds {cgpa}.",
            "Show department and MAX(cgpa) having max CGPA greater than {cgpa}.",
        ],
        [{"cgpa": "8.8"}, {"cgpa": "9.0"}, {"cgpa": "8.5"}],
    ),
    _s(
        "val", "aggregations_grouping", "enrollments",
        "SELECT student_id, COUNT(*) FROM enrollments GROUP BY student_id HAVING COUNT(*) >= {cnt}",
        [
            "Find student IDs enrolled in >= {cnt} courses.",
            "Which student_id rows appear at least {cnt} times in enrollments?",
            "Show student_id and count having COUNT(*) greater than or equal to {cnt}.",
        ],
        [{"cnt": "3"}, {"cnt": "2"}, {"cnt": "4"}],
    ),
    _s(
        "val", "aggregations_grouping", "students",
        "SELECT age, AVG(cgpa) FROM students GROUP BY age ORDER BY age ASC",
        [
            "What is the average CGPA for each age sorted ascending by age?",
            "Show age and mean GPA ordered by age ASC.",
            "Group students by age, compute AVG(cgpa), and sort ascending by age.",
        ],
    ),
]

_POP3_TEST: list[TemplateSpec] = [
    _s(
        "test", "aggregations_grouping", "courses",
        "SELECT AVG(credits) FROM courses",
        [
            "What is the average credit count across all courses?",
            "Find mean credits in the courses table.",
            "Calculate AVG of credits overall.",
        ],
    ),
    _s(
        "test", "aggregations_grouping", "students",
        "SELECT MAX(age), MIN(age) FROM students",
        [
            "What are the oldest and youngest student ages?",
            "Show maximum and minimum age in students.",
            "Find MAX(age) and MIN(age) overall.",
        ],
    ),
    _s(
        "test", "aggregations_grouping", "enrollments",
        "SELECT SUM(marks) FROM enrollments WHERE student_id = {sid}",
        [
            "What is the total sum of marks for student {sid}?",
            "Compute SUM(marks) where student_id = {sid}.",
            "Find combined enrollment scores for student ID {sid}.",
        ],
        [{"sid": "1"}, {"sid": "2"}, {"sid": "5"}],
    ),
    _s(
        "test", "aggregations_grouping", "enrollments",
        "SELECT COUNT(*) FROM enrollments WHERE marks <= {marks}",
        [
            "How many enrollments have marks <= {marks}?",
            "Count enrollment rows scoring at most {marks}.",
            "Find total number of enrollments with marks less than or equal to {marks}.",
        ],
        [{"marks": "75"}, {"marks": "80"}, {"marks": "85"}],
    ),
    _s(
        "test", "aggregations_grouping", "students",
        "SELECT department, SUM(cgpa) FROM students GROUP BY department",
        [
            "Calculate the sum of CGPAs per department.",
            "Show each department and total combined CGPA.",
            "Group students by department and compute total CGPA.",
        ],
    ),
    _s(
        "test", "aggregations_grouping", "enrollments",
        "SELECT course_id, COUNT(*) FROM enrollments GROUP BY course_id",
        [
            "How many students are enrolled per course ID?",
            "Show each course_id and its total enrollment count.",
            "Group enrollments by course_id and count rows.",
        ],
    ),
    _s(
        "test", "aggregations_grouping", "enrollments",
        "SELECT semester, MAX(marks) FROM enrollments GROUP BY semester",
        [
            "What is the top mark achieved in each semester?",
            "Show each semester alongside its highest score.",
            "Group enrollments by semester and find the maximum marks.",
        ],
    ),
    _s(
        "test", "aggregations_grouping", "students",
        "SELECT department, COUNT(*) FROM students GROUP BY department HAVING COUNT(*) <= {cnt}",
        [
            "Which departments have <= {cnt} students?",
            "Find departments with headcount at most {cnt}.",
            "Show department and student count having COUNT(*) less than or equal to {cnt}.",
        ],
        [{"cnt": "3"}, {"cnt": "4"}, {"cnt": "5"}],
    ),
    _s(
        "test", "aggregations_grouping", "enrollments",
        "SELECT course_id, AVG(marks) FROM enrollments GROUP BY course_id HAVING AVG(marks) < {marks}",
        [
            "Which course IDs have average marks < {marks}?",
            "Find course_id and AVG(marks) where mean marks are below {marks}.",
            "List courses by ID having average score less than {marks}.",
        ],
        [{"marks": "85"}, {"marks": "82"}, {"marks": "88"}],
    ),
    _s(
        "test", "aggregations_grouping", "students",
        "SELECT department, AVG(cgpa) FROM students GROUP BY department ORDER BY AVG(cgpa) ASC LIMIT {k}",
        [
            "Show the {k} departments with lowest average CGPA.",
            "List {k} branches sorted ascending by mean CGPA.",
            "Find top {k} departments ordered by AVG(cgpa) ASC.",
        ],
        [{"k": "2"}, {"k": "3"}, {"k": "1"}],
    ),
]


# =============================================================================
# POPULATION 4: Multi-Table FK Joins (~25%)
# Target counts: Train = 35*4 = 140, Val = 10*3 = 30, Test = 10*3 = 30
# =============================================================================

_POP4_TRAIN: list[TemplateSpec] = [
    # --- 2-table: students JOIN enrollments ---
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, enrollments.semester, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id",
        [
            "List each student's name along with their enrollment semester and marks.",
            "Show students.name, semester, and marks across students and enrollments.",
            "Retrieve every student name paired with semester and marks from enrollments.",
            "Join students with enrollments to display name, semester, and marks.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE enrollments.marks >= {marks}",
        [
            "Find student names and marks where marks >= {marks}.",
            "List names of students alongside enrollment marks at least {marks}.",
            "Show students scoring greater than or equal to {marks} with their name and marks.",
            "Retrieve student name and enrollment marks >= {marks}.",
        ],
        [{"marks": "85"}, {"marks": "90"}, {"marks": "80"}, {"marks": "88"}],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, students.department, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE students.department = {dept_sql}",
        [
            "Show student names, department, and enrollment marks for {dept_nl} students.",
            "List name, branch, and marks from students and enrollments where department = {dept_nl}.",
            "Retrieve enrollment scores alongside student names for {dept_nl}.",
            "Find all {dept_nl} students' names, department, and their marks.",
        ],
        _DEPTS[:4],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, enrollments.course_id, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE enrollments.semester = {sem_sql}",
        [
            "Show student ID, name, course ID, and marks for enrollments in {sem_nl}.",
            "List student_id, name, course_id, and scores during {sem_nl}.",
            "Retrieve student details and enrollment course/marks where semester = {sem_nl}.",
            "Find all students enrolled in {sem_nl} with student ID, name, course ID, and marks.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE students.department = {dept_sql} AND enrollments.marks > {marks}",
        [
            "List names and marks of {dept_nl} students having marks > {marks}.",
            "Show {dept_nl} students whose enrollment score exceeds {marks}.",
            "Find student name and marks where department = {dept_nl} and marks greater than {marks}.",
            "Retrieve names and marks above {marks} for {dept_nl} students.",
        ],
        _dept_sem_marks_bindings(["85", "80", "88", "82"], dept_start=0),
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, enrollments.semester, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE enrollments.semester = {sem_sql} AND enrollments.marks < {marks}",
        [
            "Find student names, semester, and marks below {marks} in {sem_nl}.",
            "Show students scoring marks < {marks} during {sem_nl}, displaying name, semester, and marks.",
            "List name, semester, and scores under {marks} for {sem_nl} enrollments.",
            "Retrieve student name, semester, and marks where semester = {sem_nl} and marks less than {marks}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "80"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "85"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "75"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "78"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id ORDER BY enrollments.marks DESC LIMIT {k}",
        [
            "Show the top {k} student names and marks ordered by highest enrollment marks.",
            "List {k} student names with top marks across enrollments.",
            "Find the {k} highest scoring student-mark pairs.",
            "Retrieve name and marks for the top {k} enrollments sorted descending by marks.",
        ],
        [{"k": "5"}, {"k": "3"}, {"k": "4"}, {"k": "6"}],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, COUNT(*) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.student_id, students.name",
        [
            "How many courses is each student enrolled in, showing student ID, name, and count?",
            "Count enrollments per student returning student_id, name, and course count.",
            "List every student's ID, name, and total enrollment count.",
            "Group joined students and enrollments by student ID and name and show counts.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.student_id, students.name",
        [
            "What is each student's average enrollment marks, showing student ID, name, and average?",
            "Calculate average marks per student with student_id and name.",
            "List every student's ID, name, and mean marks across enrollments.",
            "Show student ID, full name, and AVG(marks) grouped by student.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.student_id, students.name HAVING AVG(enrollments.marks) >= {marks}",
        [
            "Which students have average enrollment marks >= {marks}, returning ID, name, and average?",
            "Find student_id, name, and mean marks for students averaging at least {marks}.",
            "List students achieving average marks greater than or equal to {marks}.",
            "Show student IDs, names, and average scores having AVG(marks) >= {marks}.",
        ],
        [{"marks": "85"}, {"marks": "88"}, {"marks": "80"}, {"marks": "82"}],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.department, AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.department",
        [
            "What is the average enrollment marks for each student department?",
            "Compute mean marks per department by joining students and enrollments.",
            "Show every department alongside its average enrollment score.",
            "List department and AVG(marks) across all students.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, MAX(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.student_id, students.name",
        [
            "Find the highest marks scored by each student along with their student ID and name.",
            "Show student_id, name, and MAX(marks) for every student.",
            "List each learner's ID, name, and top enrollment mark.",
            "Retrieve maximum marks per student grouped by student ID and name.",
        ],
    ),

    # --- 2-table: enrollments JOIN courses ---
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_name, enrollments.semester, enrollments.marks FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id",
        [
            "Show course name, semester, and marks for every enrollment.",
            "List all enrollments with course title, semester, and score.",
            "Retrieve course_name, semester, and marks by joining enrollments and courses.",
            "Display each enrollment's course name, semester, and marks.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_name, enrollments.student_id, enrollments.marks FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.credits = {credits}",
        [
            "List course name, student ID, and marks for {credits}-credit courses.",
            "Show enrollments in courses with credits = {credits}, displaying course_name, student_id, and marks.",
            "Find student IDs and marks for courses equal to {credits} credits along with course name.",
            "Retrieve course_name, student_id, and scores where courses.credits = {credits}.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}, {"credits": "3"}],
    ),
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT enrollments.student_id, courses.course_name, enrollments.marks FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.course_name = {course_sql} AND enrollments.marks >= {marks}",
        [
            "Show student IDs, course name, and marks >= {marks} for {course_nl}.",
            "List enrollments in {course_nl} having marks at least {marks}.",
            "Find student_id, course_name, and marks in {course_nl} where marks greater than or equal to {marks}.",
            "Retrieve students scoring >= {marks} in {course_nl} with student ID, course name, and marks.",
        ],
        _course_marks_bindings(["85", "80", "88", "82"], course_start=0),
    ),
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, COUNT(*) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_id, courses.course_name",
        [
            "How many enrollments does each course have, displaying course ID, course name, and count?",
            "Count students enrolled per course showing course_id, course_name, and total.",
            "List every course's ID, name, and number of enrollments.",
            "Group joined enrollments and courses by course ID and name to show counts.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, AVG(enrollments.marks) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_id, courses.course_name",
        [
            "What is the average marks for each course, listing course ID, name, and average?",
            "Calculate mean enrollment marks per course with course_id and course_name.",
            "Show every course ID, course name, and average marks.",
            "Group enrollments with courses by course_id and course_name to compute average marks.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, AVG(enrollments.marks) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_id, courses.course_name HAVING AVG(enrollments.marks) > {marks}",
        [
            "Which courses have average marks > {marks}, showing course ID, name, and average?",
            "Find courses whose mean score exceeds {marks}, returning course_id, course_name, and average marks.",
            "List courses by ID and name having average marks greater than {marks}.",
            "Show course ID, title, and average score where AVG(marks) > {marks}.",
        ],
        [{"marks": "85"}, {"marks": "82"}, {"marks": "88"}, {"marks": "80"}],
    ),
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, COUNT(*) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_id, courses.course_name HAVING COUNT(*) >= {cnt}",
        [
            "Which courses have at least {cnt} enrollments, showing course ID, name, and count?",
            "Find courses with enrollment count >= {cnt}, returning course_id, course_name, and total count.",
            "List courses enrolled by greater than or equal to {cnt} students with ID and name.",
            "Show course IDs, names, and counts having COUNT(*) >= {cnt}.",
        ],
        [{"cnt": "5"}, {"cnt": "6"}, {"cnt": "7"}, {"cnt": "4"}],
    ),
    _s(
        "train", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, AVG(enrollments.marks) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_id, courses.course_name ORDER BY AVG(enrollments.marks) DESC LIMIT {k}",
        [
            "Show the top {k} courses by average marks with course ID, name, and average.",
            "List {k} courses having the highest mean enrollment scores.",
            "Find top {k} courses sorted descending by AVG(marks) with ID and name.",
            "Retrieve the {k} best-scoring courses on average showing course_id, course_name, and average marks.",
        ],
        [{"k": "3"}, {"k": "4"}, {"k": "2"}, {"k": "5"}],
    ),

    # --- 3-table: students JOIN enrollments JOIN courses ---
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id",
        [
            "Show each student's name, enrolled course name, and marks.",
            "List student name, course name, and score across all enrollments.",
            "Join students, enrollments, and courses to display name, course_name, and marks.",
            "Retrieve student names together with their course names and marks.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.semester, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.department = {dept_sql}",
        [
            "Show student name, course name, semester, and marks for {dept_nl} students.",
            "List courses taken and marks earned by {dept_nl} learners.",
            "Find name, course_name, semester, and marks where students.department = {dept_nl}.",
            "Retrieve student and course details with semester and marks in {dept_nl}.",
        ],
        _DEPTS[:4],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.course_name = {course_sql}",
        [
            "List students enrolled in {course_nl} along with course name and marks.",
            "Show student names, course name, and scores for {course_nl}.",
            "Find who took {course_nl} and their marks, displaying name, course_name, and marks.",
            "Retrieve student name, course_name, and marks where course_name = {course_nl}.",
        ],
        _COURSES[:4],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE enrollments.semester = {sem_sql} AND enrollments.marks >= {marks}",
        [
            "Find student names, course names, and marks >= {marks} during {sem_nl}.",
            "Show students scoring at least {marks} in {sem_nl} alongside the course name.",
            "List student name, course_name, and marks for {sem_nl} where marks greater than or equal to {marks}.",
            "Retrieve student-course-mark tuples in {sem_nl} with marks >= {marks}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "85"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "90"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5", "marks": "80"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6", "marks": "88"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, courses.credits, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.credits = {credits}",
        [
            "Show student name, course name, credits, and marks for {credits}-credit courses.",
            "List learners enrolled in courses equal to {credits} credits with course details and marks.",
            "Find students.name, courses.course_name, courses.credits, and enrollments.marks where credits = {credits}.",
            "Retrieve student and course details with marks for {credits} credit subjects.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}, {"credits": "3"}],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.name = {name_sql}",
        [
            "Show student name, course names, and marks for {name_sql}.",
            "List all courses taken and scores achieved by {name_sql}.",
            "Find courses.course_name and enrollments.marks for student {name_sql} including student name.",
            "Retrieve transcript rows with name, course_name, and marks where students.name = {name_sql}.",
        ],
        [
            {"name_sql": "'Aarav Sharma'"},
            {"name_sql": "'Diya Nair'"},
            {"name_sql": "'Rohan Verma'"},
            {"name_sql": "'Sneha Kulkarni'"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id ORDER BY enrollments.marks DESC LIMIT {k}",
        [
            "Show the top {k} student-course scores with student name, course name, and marks.",
            "List the {k} highest marks across all courses showing student name, course_name, and marks.",
            "Find the top {k} enrollments ordered descending by marks with student and course names.",
            "Retrieve name, course_name, and marks for the top {k} student course records.",
        ],
        [{"k": "5"}, {"k": "3"}, {"k": "4"}, {"k": "6"}],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.student_id, students.name, SUM(courses.credits) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id GROUP BY students.student_id, students.name",
        [
            "What is the total enrolled credits for each student, showing student ID, name, and credit sum?",
            "Compute SUM(courses.credits) per student with student_id and name.",
            "List every student's ID, name, and total course credits enrolled.",
            "Calculate combined credits taken by each student across all courses.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.student_id, students.name, SUM(courses.credits) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id GROUP BY students.student_id, students.name HAVING SUM(courses.credits) >= {credits}",
        [
            "Which students have total enrolled credits >= {credits}, returning ID, name, and credit sum?",
            "Find students taking at least {credits} total credits across courses.",
            "Show student_id, name, and SUM(credits) having combined credits greater than or equal to {credits}.",
            "List learners whose sum of enrolled credits is >= {credits}.",
        ],
        [{"credits": "8"}, {"credits": "10"}, {"credits": "11"}, {"credits": "7"}],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT courses.course_name, students.department, AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_name, students.department",
        [
            "What is the average marks per course and student department?",
            "Show course name, department, and mean marks across students and courses.",
            "Compute AVG(marks) grouped by course_name and department.",
            "List average enrollment scores for each course and department combination.",
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.department = {dept_sql} AND courses.credits >= {credits}",
        [
            "Show student name, course name, and marks for {dept_nl} students in courses with credits >= {credits}.",
            "List {dept_nl} learners taking at least {credits}-credit courses alongside course_name and marks.",
            "Find name, course_name, and marks where department = {dept_nl} and credits greater than or equal to {credits}.",
            "Retrieve student-course marks for {dept_nl} majors with course credits >= {credits}.",
        ],
        [
            {"dept_sql": "'CSE'", "dept_nl": "Computer Science", "credits": "4"},
            {"dept_sql": "'ECE'", "dept_nl": "Electrical Engineering", "credits": "3"},
            {"dept_sql": "'ISE'", "dept_nl": "Information Science", "credits": "4"},
            {"dept_sql": "'AI&DS'", "dept_nl": "Artificial Intelligence", "credits": "4"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.cgpa >= {cgpa} AND enrollments.semester = {sem_sql}",
        [
            "Find student name, course name, and marks in {sem_nl} for students with CGPA >= {cgpa}.",
            "List enrollments during {sem_nl} for learners having GPA at least {cgpa} with student and course names.",
            "Show name, course_name, and marks where cgpa greater than or equal to {cgpa} and semester = {sem_nl}.",
            "Retrieve student courses and marks in {sem_nl} for students having CGPA >= {cgpa}.",
        ],
        [
            {"cgpa": "8.5", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"cgpa": "8.0", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"cgpa": "8.8", "sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"cgpa": "8.2", "sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT COUNT(*) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.department = {dept_sql} AND courses.course_name = {course_sql}",
        [
            "How many {dept_nl} students are enrolled in {course_nl}?",
            "Count enrollments from {dept_nl} in {course_nl}.",
            "Find the number of {dept_nl} learners taking {course_nl}.",
            "Return total {dept_nl} enrollments for course {course_nl}.",
        ],
        [
            {"dept_sql": "'CSE'", "dept_nl": "Computer Science", "course_sql": "'Database Management Systems'", "course_nl": "Database Management Systems"},
            {"dept_sql": "'ECE'", "dept_nl": "Electrical Engineering", "course_sql": "'Operating Systems'", "course_nl": "Operating Systems"},
            {"dept_sql": "'ISE'", "dept_nl": "Information Science", "course_sql": "'Machine Learning'", "course_nl": "Machine Learning"},
            {"dept_sql": "'AI&DS'", "dept_nl": "Artificial Intelligence", "course_sql": "'Computer Networks'", "course_nl": "Computer Networks"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.department = {dept_sql} AND courses.credits = {credits}",
        [
            "What is the average marks of {dept_nl} students in {credits}-credit courses?",
            "Compute AVG(marks) for department = {dept_nl} and credits = {credits}.",
            "Find mean enrollment score among {dept_nl} students taking {credits} credit subjects.",
            "Calculate average marks in {credits}-credit courses for {dept_nl} majors.",
        ],
        [
            {"dept_sql": "'CSE'", "dept_nl": "Computer Science", "credits": "4"},
            {"dept_sql": "'ECE'", "dept_nl": "Electrical Engineering", "credits": "3"},
            {"dept_sql": "'ISE'", "dept_nl": "Information Science", "credits": "4"},
            {"dept_sql": "'AI&DS'", "dept_nl": "Artificial Intelligence", "credits": "4"},
        ],
    ),
    _s(
        "train", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.student_id, students.name, AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.credits >= {credits} GROUP BY students.student_id, students.name ORDER BY AVG(enrollments.marks) DESC LIMIT {k}",
        [
            "Show the top {k} students by average marks in courses with credits >= {credits}.",
            "Find student ID, name, and AVG(marks) for the highest {k} performers in at least {credits}-credit courses.",
            "List the top {k} learners ranked by mean marks where courses.credits greater than or equal to {credits}.",
            "Retrieve student_id, name, and average marks for top {k} students on courses >= {credits} credits.",
        ],
        [
            {"credits": "4", "k": "3"},
            {"credits": "3", "k": "5"},
            {"credits": "4", "k": "4"},
            {"credits": "3", "k": "2"},
        ],
    ),
]

_POP4_VAL: list[TemplateSpec] = [
    _s(
        "val", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, students.cgpa, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE enrollments.marks < {marks}",
        [
            "Show student name, CGPA, and enrollment marks where marks < {marks}.",
            "List learners whose enrollment scores are below {marks}, displaying name, cgpa, and marks.",
            "Find students.name, students.cgpa, and enrollments.marks with marks less than {marks}.",
        ],
        [{"marks": "75"}, {"marks": "80"}, {"marks": "72"}],
    ),
    _s(
        "val", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, enrollments.semester, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE students.age >= {age}",
        [
            "List student name, semester, and marks for students with age >= {age}.",
            "Show enrollments of learners aged at least {age} including name, semester, and marks.",
            "Find students aged greater than or equal to {age} alongside semester and marks.",
        ],
        [{"age": "21"}, {"age": "22"}, {"age": "20"}],
    ),
    _s(
        "val", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, COUNT(*) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.student_id, students.name HAVING COUNT(*) > {cnt}",
        [
            "Which students are enrolled in more than {cnt} courses, returning student ID, name, and count?",
            "Find students with over {cnt} enrollments showing student_id, name, and enrollment count.",
            "List learners having enrollment count > {cnt}.",
        ],
        [{"cnt": "2"}, {"cnt": "3"}, {"cnt": "1"}],
    ),
    _s(
        "val", "multitable_fk_joins", "students,enrollments",
        "SELECT students.department, COUNT(*) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.department ORDER BY COUNT(*) DESC LIMIT {k}",
        [
            "Show the top {k} departments by total number of enrollments.",
            "List {k} branches having the highest enrollment counts.",
            "Find top {k} student departments sorted descending by enrollment count.",
        ],
        [{"k": "3"}, {"k": "2"}, {"k": "4"}],
    ),
    _s(
        "val", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_name, enrollments.marks FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id WHERE enrollments.semester = {sem_sql}",
        [
            "Show course name and marks for all enrollments in {sem_nl}.",
            "List courses and marks recorded during {sem_nl}.",
            "Find courses.course_name and enrollments.marks where semester = {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
        ],
    ),
    _s(
        "val", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, MAX(enrollments.marks) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_id, courses.course_name",
        [
            "What is the maximum marks scored in each course, showing course ID, name, and max marks?",
            "Find highest enrollment mark per course with course_id and course_name.",
            "List every course's ID, title, and maximum marks.",
        ],
    ),
    _s(
        "val", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.credits, AVG(enrollments.marks) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.credits",
        [
            "What is the average enrollment marks grouped by course credits?",
            "Show mean marks for each credit value across courses.",
            "Compute AVG(marks) per credits level.",
        ],
    ),
    _s(
        "val", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, students.department, courses.course_name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.course_name = {course_sql} AND enrollments.marks >= {marks}",
        [
            "Show student name, department, course name, and marks >= {marks} for {course_nl}.",
            "List students scoring at least {marks} in {course_nl} with branch and course title.",
            "Find name, department, course_name, and marks in {course_nl} where marks greater than or equal to {marks}.",
        ],
        _course_marks_bindings(["85", "88", "80"], course_start=1),
    ),
    _s(
        "val", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT courses.course_name, COUNT(*) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.department = {dept_sql} GROUP BY courses.course_name",
        [
            "How many {dept_nl} students are enrolled in each course?",
            "Count {dept_nl} learners per course name.",
            "Show course_name and enrollment count for {dept_nl} students.",
        ],
        _DEPTS[:3],
    ),
    _s(
        "val", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.student_id, students.name, COUNT(*) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.credits = {credits} GROUP BY students.student_id, students.name",
        [
            "Count how many {credits}-credit courses each student is enrolled in, with student ID and name.",
            "Show student_id, name, and count of {credits}-credit courses taken.",
            "List each learner's ID, name, and number of {credits}-credit enrollments.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}],
    ),
]

_POP4_TEST: list[TemplateSpec] = [
    _s(
        "test", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE students.cgpa >= {cgpa}",
        [
            "Show student ID, name, and enrollment marks for students with CGPA >= {cgpa}.",
            "List student_id, name, and marks for learners having GPA at least {cgpa}.",
            "Find joined student IDs, names, and marks where students.cgpa greater than or equal to {cgpa}.",
        ],
        [{"cgpa": "8.5"}, {"cgpa": "8.8"}, {"cgpa": "9.0"}],
    ),
    _s(
        "test", "multitable_fk_joins", "students,enrollments",
        "SELECT students.name, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id WHERE students.department != {dept_sql} AND enrollments.marks >= {marks}",
        [
            "List student names and marks >= {marks} where department != {dept_nl}.",
            "Show learners outside {dept_nl} scoring at least {marks} in enrollments.",
            "Find name and marks for non-{dept_nl} students with marks greater than or equal to {marks}.",
        ],
        _dept_sem_marks_bindings(["88", "85", "90"], dept_start=0)[:3],
    ),
    _s(
        "test", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.student_id, students.name HAVING AVG(enrollments.marks) < {marks}",
        [
            "Which students have average marks < {marks}, returning student ID, name, and average?",
            "Find student_id, name, and AVG(marks) for students averaging below {marks}.",
            "List learners whose mean enrollment mark is less than {marks}.",
        ],
        [{"marks": "82"}, {"marks": "85"}, {"marks": "80"}],
    ),
    _s(
        "test", "multitable_fk_joins", "students,enrollments",
        "SELECT students.student_id, students.name, SUM(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id GROUP BY students.student_id, students.name ORDER BY SUM(enrollments.marks) DESC LIMIT {k}",
        [
            "Show the top {k} students by total combined marks with student ID, name, and sum of marks.",
            "List {k} learners having the highest SUM(marks) across enrollments.",
            "Find top {k} students ranked by total marks descending returning ID, name, and sum of marks.",
        ],
        [{"k": "3"}, {"k": "5"}, {"k": "4"}],
    ),
    _s(
        "test", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_name, enrollments.semester, enrollments.marks FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id WHERE enrollments.marks >= {marks}",
        [
            "Show course name, semester, and marks where marks >= {marks}.",
            "List enrollments scoring at least {marks} along with course_name and semester.",
            "Find course_name, semester, and marks having marks greater than or equal to {marks}.",
        ],
        [{"marks": "88"}, {"marks": "90"}, {"marks": "85"}],
    ),
    _s(
        "test", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, MIN(enrollments.marks) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id GROUP BY courses.course_id, courses.course_name",
        [
            "Find the lowest marks recorded in each course showing course ID, name, and min marks.",
            "Show course_id, course_name, and MIN(marks) per course.",
            "List every course's ID, title, and minimum score.",
        ],
    ),
    _s(
        "test", "multitable_fk_joins", "enrollments,courses",
        "SELECT courses.course_id, courses.course_name, AVG(enrollments.marks) FROM enrollments JOIN courses ON enrollments.course_id = courses.course_id WHERE enrollments.semester = {sem_sql} GROUP BY courses.course_id, courses.course_name",
        [
            "What is the average marks per course during {sem_nl}, showing course ID, name, and average?",
            "Find course_id, course_name, and AVG(marks) in {sem_nl}.",
            "List each course's ID, title, and mean marks for {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
        ],
    ),
    _s(
        "test", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.name, courses.course_name, courses.credits, enrollments.marks FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE enrollments.semester = {sem_sql}",
        [
            "Show student name, course name, credits, and marks for enrollments in {sem_nl}.",
            "List student-course transcripts with credits and scores for {sem_nl}.",
            "Find name, course_name, credits, and marks where semester = {sem_nl}.",
        ],
        [
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
            {"sem_sql": "'Semester 6'", "sem_nl": "Semester 6"},
            {"sem_sql": "'Semester 5'", "sem_nl": "Semester 5"},
        ],
    ),
    _s(
        "test", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT students.department, courses.course_name, AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE courses.credits = {credits} GROUP BY students.department, courses.course_name",
        [
            "Show average marks per department and course name for {credits}-credit courses.",
            "Calculate AVG(marks) grouped by department and course_name where credits = {credits}.",
            "List student department, course title, and mean score for {credits} credit courses.",
        ],
        [{"credits": "4"}, {"credits": "3"}, {"credits": "4"}],
    ),
    _s(
        "test", "multitable_fk_joins", "students,enrollments,courses",
        "SELECT AVG(enrollments.marks) FROM students JOIN enrollments ON enrollments.student_id = students.student_id JOIN courses ON enrollments.course_id = courses.course_id WHERE students.department = {dept_sql} AND courses.course_name = {course_sql}",
        [
            "What is the average marks of {dept_nl} students in {course_nl}?",
            "Find AVG(marks) for department = {dept_nl} and course_name = {course_nl}.",
            "Compute mean score earned by {dept_nl} learners in {course_nl}.",
        ],
        [
            {"dept_sql": "'CSE'", "dept_nl": "Computer Science", "course_sql": "'Database Management Systems'", "course_nl": "Database Management Systems"},
            {"dept_sql": "'ECE'", "dept_nl": "Electrical Engineering", "course_sql": "'Operating Systems'", "course_nl": "Operating Systems"},
            {"dept_sql": "'ISE'", "dept_nl": "Information Science", "course_sql": "'Machine Learning'", "course_nl": "Machine Learning"},
        ],
    ),
]


from scripts.phase3_expansion import (
    _POP1_TRAIN_EXT,
    _POP1_VAL_EXT,
    _POP1_TEST_EXT,
    _POP2_TRAIN_EXT,
    _POP2_VAL_EXT,
    _POP2_TEST_EXT,
    _POP3_TRAIN_EXT,
    _POP3_VAL_EXT,
    _POP3_TEST_EXT,
    _POP4_TRAIN_EXT,
    _POP4_VAL_EXT,
    _POP4_TEST_EXT,
)


ALL_PHASE3_SPECS: list[TemplateSpec] = (
    _POP1_TRAIN + _POP1_TRAIN_EXT
    + _POP1_VAL + _POP1_VAL_EXT
    + _POP1_TEST + _POP1_TEST_EXT
    + _POP2_TRAIN + _POP2_TRAIN_EXT
    + _POP2_VAL + _POP2_VAL_EXT
    + _POP2_TEST + _POP2_TEST_EXT
    + _POP3_TRAIN + _POP3_TRAIN_EXT
    + _POP3_VAL + _POP3_VAL_EXT
    + _POP3_TEST + _POP3_TEST_EXT
    + _POP4_TRAIN + _POP4_TRAIN_EXT
    + _POP4_VAL + _POP4_VAL_EXT
    + _POP4_TEST + _POP4_TEST_EXT
)


def _normalize_q(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _load_legacy_heldout_signatures(base_dir: Path) -> tuple[set[str], set[str]]:
    """Loads literal-masked ASTs and normalized questions from existing held-out files."""
    import json

    templates: set[str] = set()
    questions: set[str] = set()
    for name in ("validation.jsonl", "test.jsonl", "benchmark_eval.jsonl"):
        path = base_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_sql = str(row.get("raw_sql") or row.get("sql") or "").strip()
                raw_q = str(row.get("raw_question") or row.get("question") or "").strip()
                if raw_sql:
                    templates.add(mask_sql_literals(raw_sql))
                if raw_q:
                    questions.add(_normalize_q(raw_q))
    return templates, questions


def build_phase3_records(
    use_slot_filling: bool = True,
    legacy_heldout_dir: Optional[Path] = None,
    check_legacy_leakage: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """
    Expands all Phase 3 template specs into split-disjoint records with optional
    Step 1 paired slot filling (`<NUM_i>`, `<STR_i>`) and verifies anti-leakage.
    """
    extractor = LiteralSlotExtractor() if use_slot_filling else None
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_templates: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_questions: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    id_counter = 1
    for spec in ALL_PHASE3_SPECS:
        if spec.split not in splits:
            raise ValueError(f"Unknown split '{spec.split}'")
        for paraphrase, bind in zip(spec.nl_paraphrases, spec.bindings):
            raw_sql = spec.sql_template.format(**bind).strip()
            raw_q = paraphrase.format(**bind).strip()
            ast_tmpl = mask_sql_literals(raw_sql)

            norm_q = _normalize_q(raw_q)
            if norm_q in split_questions["train"] | split_questions["val"] | split_questions["test"]:
                raise ValueError(f"Duplicate question detected across Phase 3 dataset: {raw_q!r}")

            split_templates[spec.split].add(ast_tmpl)
            split_questions[spec.split].add(norm_q)

            record: dict[str, Any] = {
                "id": id_counter,
                "schema": PHASE3_SCHEMA,
                "split": spec.split,
                "population": spec.population,
                "category": spec.population,
                "table": spec.table,
                "ast_template": ast_tmpl,
            }

            if extractor is not None:
                masked_q, masked_sql, slot_map = extractor.extract_paired(raw_q, raw_sql)
                record.update({
                    "question": masked_q,
                    "sql": masked_sql,
                    "raw_question": raw_q,
                    "raw_sql": raw_sql,
                    "slot_map": slot_map,
                })
            else:
                record.update({
                    "question": raw_q,
                    "sql": raw_sql,
                })

            splits[spec.split].append(record)
            id_counter += 1

    # Strict cross-split template disjointness enforcement
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_templates[s1] & split_templates[s2]
        if overlap:
            raise AssertionError(
                f"Template leakage detected between Phase 3 {s1} and {s2}: {sorted(overlap)[:5]}"
            )

    if check_legacy_leakage and legacy_heldout_dir is not None and legacy_heldout_dir.exists():
        legacy_tmpls, legacy_qs = _load_legacy_heldout_signatures(legacy_heldout_dir)
        for sp_name in ("train", "val", "test"):
            sp_overlap = split_templates[sp_name] & legacy_tmpls
            if sp_overlap:
                raise AssertionError(
                    f"Template leakage detected between phase3_{sp_name} and legacy held-out files: {sorted(sp_overlap)[:5]}"
                )
        q_overlap = split_questions["train"] & legacy_qs
        if q_overlap:
            raise AssertionError(
                f"Question leakage detected between phase3_train and legacy held-out files: {sorted(q_overlap)[:5]}"
            )

    return splits
