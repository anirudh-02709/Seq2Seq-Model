"""Unit tests for the Phase 2 capped active comparison phrasebook."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.data.phrasebook import (
    CANONICAL_OPERATOR_PHRASES,
    DEFAULT_PHRASEBOOK_PATH,
    MAX_ACTIVE_PHRASEBOOK_ENTRIES,
    ComparisonPhrasebook,
    PhrasebookEntry,
)
from src.data.slot_filling import extract_slots
from src.data.tokenizer import DEFAULT_STUDENT_SCHEMA, NL2SQLTokenizer, OPERATOR_TEXT_MAP, SEP_TOKEN


PHASE1_UNK_PHRASES = [
    "upwards of",
    "north of",
    "south of",
    "shy of",
    "surpassing",
    "underneath",
    "topping",
    "beneath",
    "short of",
]


class TestComparisonPhrasebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.phrasebook = ComparisonPhrasebook.load(DEFAULT_PHRASEBOOK_PATH)
        cls.tokenizer = NL2SQLTokenizer(use_phrasebook=True)
        cls.tokenizer_no_pb = NL2SQLTokenizer(use_phrasebook=False)

    def test_canonical_phrases_derived_from_operator_text_map(self) -> None:
        self.assertEqual(CANONICAL_OPERATOR_PHRASES, OPERATOR_TEXT_MAP)
        valid_canonicals = set(OPERATOR_TEXT_MAP.values())
        for entry in self.phrasebook.entries:
            self.assertIn(entry.canonical, valid_canonicals)
            self.assertEqual(entry.canonical, OPERATOR_TEXT_MAP[entry.operator])

    def test_longer_phrase_first_precedence(self) -> None:
        cases = [
            ("Show students with cgpa no more than <NUM_0>", "Show students with cgpa less than or equal to <NUM_0>"),
            ("List enrollments with marks no less than <NUM_0>", "List enrollments with marks greater than or equal to <NUM_0>"),
            ("Show courses with a minimum of <NUM_0> credits", "Show courses with greater than or equal to <NUM_0> credits"),
            ("Show students with cgpa not below <NUM_0>", "Show students with cgpa greater than or equal to <NUM_0>"),
            ("List enrollments with marks no higher than <NUM_0>", "List enrollments with marks less than or equal to <NUM_0>"),
            ("Show students with cgpa strictly above <NUM_0>", "Show students with cgpa greater than <NUM_0>"),
            ("List enrollments with marks strictly below <NUM_0>", "List enrollments with marks less than <NUM_0>"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                out, rewrites = self.phrasebook.apply(raw)
                self.assertEqual(out, expected)
                self.assertEqual(len(rewrites), 1)

    def test_adjacency_traps_untouched(self) -> None:
        traps = [
            "What is the minimum marks in enrollments",
            "What is the maximum cgpa of students",
            "Show the student with the highest gpa",
            "Find the enrollment with the lowest marks",
            "Show the course with the most credits",
            "Show the course with the least credits",
            "List all enrollments in Semester 5",
            "List all enrollments in <STR_0>",
            "Show students with department above <STR_0>",
            "Show students with department below <STR_0>",
            "Show students with department at least <STR_0>",
        ]
        for raw in traps:
            with self.subTest(raw=raw):
                masked, _ = extract_slots(raw)
                out, rewrites = self.phrasebook.apply(masked)
                self.assertEqual(out, masked)
                self.assertEqual(rewrites, [])

    def test_up_to_limit_guard(self) -> None:
        cp_50 = "Show up to 1 student with the highest cgpa"
        masked_50, _ = extract_slots(cp_50)
        out_50, rewrites_50 = self.phrasebook.apply(masked_50)
        self.assertEqual(out_50, masked_50)
        self.assertEqual(rewrites_50, [])

        for prefix in ("List", "Display", "Find", "Get", "Return", "Select", "Fetch", "Give", "Top", "First", "Pick", "Limit"):
            q = f"{prefix} up to <NUM_0> students"
            with self.subTest(q=q):
                out, rewrites = self.phrasebook.apply(q)
                self.assertEqual(out, q)
                self.assertEqual(rewrites, [])

        # Non-LIMIT comparison phrasing MUST be rewritten
        out_cmp, rewrites_cmp = self.phrasebook.apply("List courses with credits up to <NUM_0>")
        self.assertEqual(out_cmp, "List courses with credits less than or equal to <NUM_0>")
        self.assertEqual(len(rewrites_cmp), 1)
        self.assertEqual(rewrites_cmp[0].operator, "<=")

    def test_equality_inequality_num_or_str_adjacency(self) -> None:
        out_str, r1 = self.phrasebook.apply("Show students with department other than <STR_0>")
        self.assertEqual(out_str, "Show students with department not equal to <STR_0>")
        self.assertEqual(len(r1), 1)

        out_num, r2 = self.phrasebook.apply("Find students with student_id different from <NUM_0>")
        self.assertEqual(out_num, "Find students with student_id not equal to <NUM_0>")
        self.assertEqual(len(r2), 1)

        out_eq, r3 = self.phrasebook.apply("Show students with department equals <STR_0>")
        self.assertEqual(out_eq, "Show students with department equal to <STR_0>")
        self.assertEqual(len(r3), 1)

        # Standalone without adjacent slot stays untouched
        out_plain, r4 = self.phrasebook.apply("Show details other than name")
        self.assertEqual(out_plain, "Show details other than name")
        self.assertEqual(r4, [])

    def test_protected_tokens_and_quotes_preserved(self) -> None:
        samples = [
            "Show students named 'at least 5'",
            'Show students named "not below 8"',
            "Show <NUM_0> and <STR_0> and <SEP> verbatim",
            "Find courses with title 'no more than <NUM_0>' and credits at most <NUM_0>",
        ]
        out0, r0 = self.phrasebook.apply(samples[0])
        self.assertEqual(out0, samples[0])
        self.assertEqual(r0, [])

        out1, r1 = self.phrasebook.apply(samples[1])
        self.assertEqual(out1, samples[1])
        self.assertEqual(r1, [])

        out2, r2 = self.phrasebook.apply(samples[2])
        self.assertEqual(out2, samples[2])
        self.assertEqual(r2, [])

        out3, r3 = self.phrasebook.apply(samples[3])
        self.assertEqual(
            out3,
            "Find courses with title 'no more than <NUM_0>' and credits less than or equal to <NUM_0>",
        )
        self.assertEqual(len(r3), 1)

    def test_idempotency(self) -> None:
        inputs = [
            "Show students with cgpa at least <NUM_0>",
            "List enrollments with marks no less than <NUM_0>",
            "List courses with credits up to <NUM_0>",
            "Show students with cgpa not below <NUM_0> and department other than <STR_0>",
            "Show students with cgpa greater than or equal to <NUM_0>",
            "Show students with department not equal to <STR_0>",
            "Show up to <NUM_0> student with the highest cgpa",
            "List enrollments with marks >= <NUM_0>",
        ]
        for raw in inputs:
            with self.subTest(raw=raw):
                norm_raw = self.tokenizer.normalize_question_operators(raw)
                once, _ = self.phrasebook.apply(norm_raw)
                twice, rewrites_twice = self.phrasebook.apply(once)
                self.assertEqual(once, twice)
                self.assertEqual(rewrites_twice, [])

    def test_schema_prefix_isolation_and_tokenizer_trace(self) -> None:
        # Custom schema artificially containing an enabled phrasebook phrase followed by <NUM_0>
        fake_schema = "tbl(no less than <NUM_0>, name)"
        question = "Show rows with x no less than <NUM_0>"

        tokens_on = self.tokenizer.tokenize_encoder_record(fake_schema, question)
        sep_idx = tokens_on.index(SEP_TOKEN)
        schema_part = tokens_on[:sep_idx]
        question_part = tokens_on[sep_idx + 1 :]

        # Schema prefix is untouched by phrasebook
        self.assertEqual(schema_part, ["tbl", "(", "no", "less", "than", "<NUM_0>", ",", "name", ")"])
        # Question part IS rewritten
        self.assertEqual(
            question_part,
            ["show", "rows", "with", "x", "greater", "than", "or", "equal", "to", "<NUM_0>"],
        )

        # Trace helper returns applied rewrites cleanly
        norm_q, rewrites = self.tokenizer.normalize_question_with_trace(question)
        self.assertEqual(norm_q, "Show rows with x greater than or equal to <NUM_0>")
        self.assertEqual(len(rewrites), 1)
        self.assertEqual(rewrites[0].phrase, "no less than")

        # Disabling phrasebook leaves phrase untouched
        tokens_off = self.tokenizer_no_pb.tokenize_encoder_record(DEFAULT_STUDENT_SCHEMA, question)
        q_off = tokens_off[tokens_off.index(SEP_TOKEN) + 1 :]
        self.assertEqual(q_off, ["show", "rows", "with", "x", "no", "less", "than", "<NUM_0>"])

        # tokenize_encoder() alone does NOT apply phrasebook on combined strings
        combined = f"{DEFAULT_STUDENT_SCHEMA} {SEP_TOKEN} {question}"
        enc_direct = self.tokenizer.tokenize_encoder(combined)
        self.assertIn("no", enc_direct)
        self.assertIn("less", enc_direct)

    def test_cap_duplicate_conflict_validation_and_atomic_save(self) -> None:
        # Cap enforcement (>200 entries)
        pb = ComparisonPhrasebook(max_entries=MAX_ACTIVE_PHRASEBOOK_ENTRIES)
        for i in range(MAX_ACTIVE_PHRASEBOOK_ENTRIES):
            pb.add_entry(phrase=f"synonym_{i}", operator=">=")
        self.assertEqual(len(pb), MAX_ACTIVE_PHRASEBOOK_ENTRIES)
        with self.assertRaises(ValueError):
            pb.add_entry(phrase="overflow_entry", operator=">=")

        with self.assertRaises(ValueError):
            ComparisonPhrasebook(max_entries=MAX_ACTIVE_PHRASEBOOK_ENTRIES + 1)

        # Duplicate & conflicting mappings
        small = ComparisonPhrasebook()
        small.add_entry(phrase="at least", operator=">=")
        with self.assertRaises(ValueError):
            small.add_entry(phrase="  AT   LEAST ", operator=">=")
        with self.assertRaises(ValueError):
            small.add_entry(phrase="at least", operator=">")

        # Invalid canonical / operator / protected tag chars / adjacency
        with self.assertRaises(ValueError):
            PhrasebookEntry(phrase="bad <NUM_0>", canonical="greater than", operator=">")
        with self.assertRaises(ValueError):
            PhrasebookEntry(phrase="bad rule", canonical="not a canonical phrase", operator=">")
        with self.assertRaises(ValueError):
            PhrasebookEntry(phrase="mismatch rule", canonical="less than", operator=">")
        with self.assertRaises(ValueError):
            PhrasebookEntry(phrase="bad adj", canonical="greater than", operator=">", require_adjacent="any")

        # Atomic save + reload roundtrip
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "phrasebook.json"
            small.save(out_path)
            reloaded = ComparisonPhrasebook.load(out_path)
            self.assertEqual(reloaded.to_dict(), small.to_dict())

    def test_phase1_unk_phrases_not_in_active_phrasebook(self) -> None:
        raw_data = json.loads(Path(DEFAULT_PHRASEBOOK_PATH).read_text(encoding="utf-8"))
        phrases = {e["phrase"].strip().lower() for e in raw_data["entries"]}
        for unk_phrase in PHASE1_UNK_PHRASES:
            self.assertNotIn(
                unk_phrase,
                phrases,
                f"Phase 1 UNK test phrase {unk_phrase!r} must stay unmapped for Phase 3/4.",
            )


if __name__ == "__main__":
    unittest.main()
