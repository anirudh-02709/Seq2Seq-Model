"""Unit and integration tests for Phase 3 clarification, review queue, CLI, and API."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import manage_phrasebook
from src.api.app import create_app
from src.data.clarification import (
    ClarificationResolution,
    apply_ad_hoc_resolutions,
    detect_unk_comparison_candidates,
    is_valid_phrase,
)
from src.data.pending_review import MAX_SAMPLE_QUESTIONS, PendingReviewQueue
from src.data.phrasebook import (
    DEFAULT_PHRASEBOOK_PATH,
    MAX_ACTIVE_PHRASEBOOK_ENTRIES,
    ComparisonPhrasebook,
)
from src.data.tokenizer import DEFAULT_STUDENT_SCHEMA, UNK_IDX
from src.inference.pipeline import NL2SQLInferencePipeline
from src.pipeline.orchestrator import NL2SQLPipeline

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "candidates" / "phase3_best.pt"
BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmarks" / "comparison_phrasing_eval.jsonl"
REAL_PENDING_PATH = PROJECT_ROOT / "data" / "phrasebook" / "pending_review.json"


class TestClarificationDetectorAndResolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inf_pipe = NL2SQLInferencePipeline.from_checkpoint(
            checkpoint_path=CHECKPOINT_PATH,
            device="cpu",
            enable_scope_gate=True,
            enable_clarification=True,
        )

    def test_detects_all_nine_phase1_unk_phrases_and_not_exceeds(self) -> None:
        expected = {
            "cp_31": ("upwards of", "8.5"),
            "cp_32": ("north of", "85"),
            "cp_33": ("south of", "7.5"),
            "cp_34": ("shy of", "80"),
            "cp_35": ("surpassing", "9.0"),
            "cp_36": ("underneath", "72"),
            "cp_37": ("topping", "90"),
            "cp_39": ("beneath", "7.2"),
            "cp_40": ("short of", "75"),
        }
        items: dict[str, dict] = {}
        target_ids = {**expected, "cp_38": None}
        for line in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if row["id"] in target_ids:
                items[row["id"]] = row
        for qid, (exp_phrase, exp_val) in expected.items():
            with self.subTest(id=qid, phrase=exp_phrase):
                res = self.inf_pipe.predict(items[qid]["question"])
                self.assertTrue(res.needs_clarification)
                self.assertEqual(res.sql, "")
                self.assertIsNotNone(res.clarification_request)
                candidates = res.clarification_request.candidates
                self.assertEqual(len(candidates), 1)
                self.assertEqual(candidates[0].phrase, exp_phrase)
                self.assertEqual(candidates[0].display_value, exp_val)
                self.assertEqual(len(candidates[0].options), 6)
                self.assertEqual(
                    [o.operator for o in candidates[0].options],
                    [">=", ">", "<=", "<", "=", "!="],
                )

        # cp_38 ('exceeds') is already in src_vocab -> MUST NOT prompt clarification
        res_38 = self.inf_pipe.predict(items["cp_38"]["question"])
        self.assertFalse(res_38.needs_clarification)
        self.assertTrue(bool(res_38.sql))

    def test_detector_ignores_schema_prefix_and_distant_unk(self) -> None:
        tokens = ["unknown_tbl", "<NUM_0>", "<SEP>", "show", "weirdword", "students", "cgpa", "above", "<NUM_0>"]
        ids = [UNK_IDX, 5, 4, 10, UNK_IDX, 11, 12, 13, 5]
        cands = detect_unk_comparison_candidates(
            source_tokens=tokens,
            source_token_ids=ids,
            unk_idx=UNK_IDX,
            slot_map={"<NUM_0>": "8.0"},
        )
        self.assertEqual(cands, [])

        # Pure punctuation with UNK id before <NUM_0> is also ignored
        cands_punct = detect_unk_comparison_candidates(
            source_tokens=["tbl", "<SEP>", "cgpa", "?", "<NUM_0>"],
            source_token_ids=[10, 4, 11, UNK_IDX, 5],
            unk_idx=UNK_IDX,
            slot_map={"<NUM_0>": "8.0"},
        )
        self.assertEqual(cands_punct, [])

    def test_ad_hoc_resolutions_safety_skip_and_validation(self) -> None:
        self.assertFalse(is_valid_phrase(""))
        self.assertFalse(is_valid_phrase("bad <NUM_0>"))
        self.assertFalse(is_valid_phrase("bad [SEP]"))
        self.assertTrue(is_valid_phrase("upwards of"))

        q = "Show students named 'upwards of <NUM_0>' with cgpa upwards of <NUM_0> and department = <STR_0> <SEP>"
        out, rewrites = apply_ad_hoc_resolutions(
            q,
            [ClarificationResolution(phrase="upwards of", operator=">=")],
        )
        self.assertEqual(
            out,
            "Show students named 'upwards of <NUM_0>' with cgpa greater than or equal to <NUM_0> and department = <STR_0> <SEP>",
        )
        self.assertEqual(len(rewrites), 1)
        self.assertEqual(rewrites[0].source, "user_clarification")
        self.assertEqual(rewrites[0].operator, ">=")

        # skip=True produces no rewrite
        out_skip, rewrites_skip = apply_ad_hoc_resolutions(
            "Show students with cgpa upwards of <NUM_0>",
            [ClarificationResolution(phrase="upwards of", skip=True)],
        )
        self.assertEqual(out_skip, "Show students with cgpa upwards of <NUM_0>")
        self.assertEqual(rewrites_skip, [])

        # Conflicting non-skipped resolutions raise ValueError
        with self.assertRaises(ValueError):
            apply_ad_hoc_resolutions(
                "Show students with cgpa upwards of <NUM_0>",
                [
                    ClarificationResolution(phrase="upwards of", operator=">="),
                    ClarificationResolution(phrase="upwards of", operator=">"),
                ],
            )

    def test_scope_gate_runs_before_clarification(self) -> None:
        orch = NL2SQLPipeline(inference_pipeline=self.inf_pipe)
        out = orch.process("Show employees with salary upwards of 500")
        self.assertEqual(out.stage_reached, "rejected")
        self.assertEqual(out.generated_sql, "")
        self.assertIsNotNone(out.inference_result)
        self.assertEqual(out.inference_result.rejection_code, "OUT_OF_SCHEMA")
        self.assertFalse(out.inference_result.needs_clarification)


class TestPendingReviewQueueAndCLI(unittest.TestCase):
    def test_queue_dedup_conflicts_sample_cap_and_atomic_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            q_path = Path(tmp) / "pending_review.json"
            active_path = Path(tmp) / "active_phrasebook.json"
            ComparisonPhrasebook.load(DEFAULT_PHRASEBOOK_PATH).save(active_path)
            active_before = active_path.read_text(encoding="utf-8")

            queue = PendingReviewQueue(path=q_path)
            for i in range(MAX_SAMPLE_QUESTIONS + 3):
                queue.record("upwards of", ">=", sample_question=f"Question {i}")
            # Duplicate sample should not grow list
            queue.record("UPWARDS  OF", ">=", sample_question=f"Question {MAX_SAMPLE_QUESTIONS + 2}")
            # Conflicting operator vote retained separately
            queue.record("upwards of", ">", sample_question="Conflict question")

            reloaded = PendingReviewQueue(path=q_path)
            entries = reloaded.list_entries(status="pending")
            self.assertEqual(len(entries), 2)

            gte_entry = next(e for e in entries if e["operator"] == ">=")
            gt_entry = next(e for e in entries if e["operator"] == ">")
            self.assertEqual(gte_entry["hit_count"], MAX_SAMPLE_QUESTIONS + 4)
            self.assertEqual(len(gte_entry["sample_questions"]), MAX_SAMPLE_QUESTIONS)
            self.assertEqual(gt_entry["hit_count"], 1)

            conflicts = reloaded.find_conflicts(status="pending")
            self.assertIn("upwards of", conflicts)
            self.assertEqual(len(conflicts["upwards of"]), 2)

            # Never auto-modifies active phrasebook
            self.assertEqual(active_path.read_text(encoding="utf-8"), active_before)

    def test_manage_phrasebook_cli_workflow_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            active_path = Path(tmp) / "active.json"
            pending_path = Path(tmp) / "pending.json"
            ComparisonPhrasebook.load(DEFAULT_PHRASEBOOK_PATH).save(active_path)

            q = PendingReviewQueue(path=pending_path)
            q.record("upwards of", ">=", sample_question="Show students with cgpa upwards of 8.5")
            q.record("upwards of", ">", sample_question="Show students with cgpa upwards of 8.5")
            q.record("shy of", "<", sample_question="List enrollments with marks shy of 80")

            # list & stats run cleanly
            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(active_path), "--pending-path", str(pending_path), "list"]),
                0,
            )
            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(active_path), "--pending-path", str(pending_path), "stats"]),
                0,
            )

            # Ambiguous conflict without --operator fails
            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(active_path), "--pending-path", str(pending_path), "approve", "--phrase", "upwards of"]),
                1,
            )

            # Approve with explicit --operator succeeds and promotes
            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(active_path), "--pending-path", str(pending_path), "approve", "--phrase", "upwards of", "--operator", ">="]),
                0,
            )
            pb_after = ComparisonPhrasebook.load(active_path)
            self.assertTrue(any(e.phrase == "upwards of" and e.operator == ">=" and e.enabled for e in pb_after.entries))

            # Reject remaining conflicting vote
            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(active_path), "--pending-path", str(pending_path), "reject", "--phrase", "upwards of", "--operator", ">"]),
                0,
            )
            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(active_path), "--pending-path", str(pending_path), "disable", "--phrase", "upwards of"]),
                0,
            )
            pb_dis = ComparisonPhrasebook.load(active_path)
            self.assertTrue(any(e.phrase == "upwards of" and not e.enabled for e in pb_dis.entries))

            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(active_path), "--pending-path", str(pending_path), "enable", "--phrase", "upwards of"]),
                0,
            )
            pb_en = ComparisonPhrasebook.load(active_path)
            self.assertTrue(any(e.phrase == "upwards of" and e.enabled for e in pb_en.entries))

            # Cap enforcement on approve
            full_pb = ComparisonPhrasebook(max_entries=MAX_ACTIVE_PHRASEBOOK_ENTRIES)
            for i in range(MAX_ACTIVE_PHRASEBOOK_ENTRIES):
                full_pb.add_entry(phrase=f"rule_{i}", operator=">=")
            full_path = Path(tmp) / "full_active.json"
            full_pb.save(full_path)
            self.assertEqual(
                manage_phrasebook.main(["--active-path", str(full_path), "--pending-path", str(pending_path), "approve", "--phrase", "shy of"]),
                1,
            )


class TestClarificationAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inf_pipe = NL2SQLInferencePipeline.from_checkpoint(
            checkpoint_path=CHECKPOINT_PATH,
            device="cpu",
            enable_scope_gate=True,
            enable_clarification=True,
        )
        cls.pipeline = NL2SQLPipeline(inference_pipeline=cls.inf_pipe)

    def test_generate_endpoint_clarification_resolve_skip_and_invalid(self) -> None:
        active_before = DEFAULT_PHRASEBOOK_PATH.read_text(encoding="utf-8")
        real_pending_existed = REAL_PENDING_PATH.exists()

        with tempfile.TemporaryDirectory() as tmp:
            temp_pending = Path(tmp) / "pending_review.json"
            queue = PendingReviewQueue(path=temp_pending)
            app = create_app(pipeline=self.pipeline)
            app.state.pending_review_queue = queue
            client = TestClient(app)

            # 1. Initial call pauses with needs_clarification
            r1 = client.post(
                "/api/generate",
                json={"question": "Show students with cgpa upwards of 8.5"},
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertEqual(d1["stage_reached"], "needs_clarification")
            self.assertFalse(d1["can_execute"])
            self.assertIsNone(d1["generated_sql"])
            self.assertIsNone(d1["error"])
            self.assertEqual(len(d1["clarification"]["candidates"]), 1)
            cand = d1["clarification"]["candidates"][0]
            self.assertEqual(cand["phrase"], "upwards of")
            self.assertEqual(cand["display_value"], "8.5")
            self.assertEqual(len(cand["options"]), 6)

            # 2. Resolve with >= runs immediately, generates >= 8.5 SQL, and logs 1 pending entry
            r2 = client.post(
                "/api/generate",
                json={
                    "question": "Show students with cgpa upwards of 8.5",
                    "clarification_resolutions": [{"phrase": "upwards of", "operator": ">="}],
                },
            )
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertIn(d2["stage_reached"], {"execution_pending", "validation"})
            self.assertIsNotNone(d2["generated_sql"])
            self.assertIn(">= 8.5", d2["generated_sql"])
            self.assertEqual(d2["inference_diagnostics"]["source_unk_count"], 0)
            self.assertTrue(
                any(
                    rw["phrase"] == "upwards of"
                    and rw["operator"] == ">="
                    and rw["source"] == "user_clarification"
                    for rw in d2["applied_rewrites"]
                )
            )
            self.assertEqual(len(queue.list_entries(status="pending")), 1)
            self.assertEqual(DEFAULT_PHRASEBOOK_PATH.read_text(encoding="utf-8"), active_before)

            # 3. Skip runs without pausing and logs 0 new entries
            r3 = client.post(
                "/api/generate",
                json={
                    "question": "Show students with cgpa upwards of 8.5",
                    "clarification_resolutions": [{"phrase": "upwards of", "skip": True}],
                },
            )
            self.assertEqual(r3.status_code, 200)
            d3 = r3.json()
            self.assertNotEqual(d3["stage_reached"], "needs_clarification")
            self.assertEqual(len(queue.list_entries(status="pending")), 1)

            # 4. Invalid operator / protected tag chars return HTTP 400
            r_bad_op = client.post(
                "/api/generate",
                json={
                    "question": "Show students with cgpa upwards of 8.5",
                    "clarification_resolutions": [{"phrase": "upwards of", "operator": "==="}],
                },
            )
            self.assertIn(r_bad_op.status_code, (400, 422))

            r_bad_phrase = client.post(
                "/api/generate",
                json={
                    "question": "Show students with cgpa upwards of 8.5",
                    "clarification_resolutions": [{"phrase": "bad <NUM_0>", "operator": ">="}],
                },
            )
            self.assertIn(r_bad_phrase.status_code, (400, 422))

        self.assertEqual(REAL_PENDING_PATH.exists(), real_pending_existed)


if __name__ == "__main__":
    unittest.main()
