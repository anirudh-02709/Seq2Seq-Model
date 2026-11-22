"""Consolidated tests for NL2SQL inference pipeline and schema-aware constrained decoding."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.data.tokenizer import (
    EOS_TOKEN,
    NUM_SLOT_TOKENS,
    PAD_TOKEN,
    SEP_TOKEN,
    SLOT_TOKENS,
    SOS_TOKEN,
    STR_SLOT_TOKENS,
    UNK_TOKEN,
    NL2SQLTokenizer,
)
from src.data.vocabulary import Vocabulary
from src.inference.constrained_decoder import (
    ConstrainedSchemaDecoder,
    build_schema_vocab_profile,
    get_allowed_token_ids,
)
from src.inference.pipeline import DEFAULT_STUDENT_SCHEMA, InferenceResult, NL2SQLInferencePipeline
from src.models.decoder import Decoder
from src.models.encoder import Encoder
from src.models.seq2seq import Seq2Seq
from src.pipeline.orchestrator import NL2SQLPipeline, PipelineOrchestrator
from src.validation.scope_gate import CODE_OUT_OF_SCHEMA, CODE_UNSUPPORTED_CONSTRUCT
from src.validation.validator import SQLValidator


def build_scripted_vocab() -> Vocabulary:
    tokens = [
        PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN, SEP_TOKEN,
        "SELECT", "FROM", "WHERE", "AND", "OR", "ORDER", "BY", "ASC", "DESC", "LIMIT",
        ",", "*", "=", "!=", "<", "<=", ">", ">=", "(", ")",
        "students", "courses", "enrollments",
        "student_id", "name", "age", "department", "cgpa",
        "course_id", "course_name", "credits",
        "enrollment_id", "semester", "marks",
        "students.name", "students.cgpa", "courses.course_name", "enrollments.marks",
        "teachers", "salary",
        "1", "2", "3", "4", "80.0", "8.0", "'CSE'", "'Semester 5'",
    ]
    vocab = Vocabulary()
    vocab.add_tokens(tokens)
    return vocab


def build_scripted_pipeline(
    policy_fn: Callable[[list[str]], dict[str, float]],
    vocab: Vocabulary | None = None,
    **kwargs,
) -> NL2SQLInferencePipeline:
    """Builds a deterministic Seq2Seq pipeline whose decoder logits are controlled by prefix tokens."""
    vocab = vocab or build_scripted_vocab()
    enc = Encoder(vocab=vocab, embedding_dim=8, hidden_dim=32, dropout=0.0)
    orig_enc_forward = enc.forward

    def clean_enc_forward(src, src_lengths):
        outputs, hid = orig_enc_forward(src, src_lengths)
        hid = torch.zeros_like(hid)
        hid._prefix_history = ()
        return outputs, hid

    enc.forward = clean_enc_forward

    class _ScriptedDecoder(Decoder):
        def __init__(self) -> None:
            super().__init__(vocab=vocab, embedding_dim=8, hidden_dim=32, attention_dim=8, dropout=0.0)

        def forward(self, input_token, hidden, encoder_outputs, src_lengths=None, mask=None):
            batch_size = input_token.size(0)
            seq_len = encoder_outputs.size(1)
            prefix_ids = list(getattr(hidden, "_prefix_history", ()))
            in_id = int(input_token[0].item())
            if in_id != vocab.sos_idx:
                prefix_ids.append(in_id)

            logits = torch.full((batch_size, len(vocab)), -50.0, dtype=torch.float32)
            for tok, val in policy_fn([vocab.idx2token[i] for i in prefix_ids]).items():
                if tok in vocab.token2idx:
                    logits[0, vocab.token2idx[tok]] = float(val)

            new_hidden = hidden.clone()
            new_hidden._prefix_history = tuple(prefix_ids)
            return logits, new_hidden, torch.full((batch_size, seq_len), 1.0 / seq_len, dtype=torch.float32)

    model = Seq2Seq(
        encoder=enc,
        decoder=_ScriptedDecoder(),
        pad_idx=vocab.pad_idx,
        sos_idx=vocab.sos_idx,
        eos_idx=vocab.eos_idx,
        unk_idx=vocab.unk_idx,
    )
    return NL2SQLInferencePipeline(
        model=model,
        src_vocab=vocab,
        tgt_vocab=vocab,
        device="cpu",
        default_schema=DEFAULT_STUDENT_SCHEMA,
        **kwargs,
    )


class TestInferenceAndConstrainedDecoding(unittest.TestCase):
    """Covers official checkpoint loading, deterministic decoding, and schema constraints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.checkpoint_path = PROJECT_ROOT / "checkpoints" / "candidates" / "phase3_best.pt"
        cls.legacy_checkpoint_path = PROJECT_ROOT / "checkpoints" / "candidates" / "phase2_clean_best.pt"
        cls.pipeline = (
            NL2SQLInferencePipeline.from_checkpoint(device="cpu")
            if cls.checkpoint_path.is_file()
            else NL2SQLInferencePipeline.from_checkpoint(cls.legacy_checkpoint_path, device="cpu")
        )
        cls.legacy_pipeline = NL2SQLInferencePipeline.from_checkpoint(
            cls.legacy_checkpoint_path,
            device="cpu",
            allow_joins_and_aggregations=False,
        )

    def test_official_default_checkpoint_loads_and_restores_vocabs(self) -> None:
        expected_ckpt = self.checkpoint_path if self.checkpoint_path.is_file() else self.legacy_checkpoint_path
        self.assertTrue(expected_ckpt.is_file())
        self.assertEqual(Path(self.pipeline.checkpoint_info["checkpoint_path"]).resolve(), expected_ckpt.resolve())
        self.assertFalse(self.pipeline.model.training)
        self.assertTrue(self.pipeline.allow_joins_and_aggregations)
        self.assertEqual(self.pipeline.device, torch.device("cpu"))
        for p in self.pipeline.model.parameters():
            self.assertEqual(p.device.type, "cpu")

        # Also verify legacy Phase 2 1-layer unidirectional checkpoint restores identically
        self.assertTrue(self.legacy_checkpoint_path.is_file())
        self.assertEqual(len(self.legacy_pipeline.src_vocab), 290)
        self.assertEqual(len(self.legacy_pipeline.tgt_vocab), 96)
        self.assertEqual(self.legacy_pipeline.checkpoint_info["epoch"], 42)
        self.assertEqual(self.legacy_pipeline.model.encoder.num_layers, 1)
        self.assertFalse(self.legacy_pipeline.model.encoder.bidirectional)

    def test_valid_sql_generation_determinism_and_unk_handling(self) -> None:
        res1 = self.pipeline.predict(
            "Show student ID, full name, and CGPA for all students.",
            decoding_mode="schema_aware",
            beam_width=5,
        )
        res2 = self.pipeline.predict(
            "Show student ID, full name, and CGPA for all students.",
            decoding_mode="schema_aware",
            beam_width=5,
        )
        self.assertIsInstance(res1, InferenceResult)
        self.assertTrue(res1.sql.startswith("SELECT "))
        self.assertIn("students", res1.sql)
        self.assertEqual(res1.sql, res2.sql)
        self.assertTrue(res1.is_valid_sql)
        self.assertTrue(res1.is_schema_valid)

        # Out-of-vocab question words map to UNK without crashing
        unk_res = self.pipeline.predict(
            "Find galactic astronauts studying quantum mechanics",
            schema="students(student_id, name, department)",
        )
        self.assertGreater(unk_res.source_unk_count, 0)
        self.assertTrue(unk_res.sql.startswith("SELECT"))

    def test_checkpoint_and_input_validation_errors(self) -> None:
        with self.assertRaises(FileNotFoundError):
            NL2SQLInferencePipeline.from_checkpoint("checkpoints/non_existent_checkpoint.pt")

        with tempfile.TemporaryDirectory() as td:
            bad_chk = Path(td) / "missing_vocab.pt"
            torch.save({"epoch": 1, "model_state_dict": self.pipeline.model.state_dict(), "config": self.pipeline.config}, bad_chk)
            with self.assertRaises(ValueError):
                NL2SQLInferencePipeline.from_checkpoint(bad_chk)

        for bad_call, exc in [
            (lambda: self.pipeline.generate_sql(""), ValueError),
            (lambda: self.pipeline.generate_sql("   \t\n "), ValueError),
            (lambda: self.pipeline.generate_sql(123), TypeError),  # type: ignore[arg-type]
            (lambda: self.pipeline.generate_sql("List students", schema="   "), ValueError),
            (lambda: self.pipeline.generate_sql("List students", schema=123), TypeError),  # type: ignore[arg-type]
            (lambda: self.pipeline.generate_sql("List students", max_length=0), ValueError),
            (lambda: self.pipeline.predict("List students", length_penalty_alpha=-0.2), ValueError),
        ]:
            with self.assertRaises(exc):
                bad_call()

        short_sql = self.pipeline.generate_sql("List all students", max_length=3, decoding_mode="greedy")
        self.assertLessEqual(len(self.pipeline.tokenizer.tokenize_sql(short_sql)), 3)

    def test_official_checkpoint_greedy_vs_schema_aware_rescue(self) -> None:
        query = "List the top 2 courses ordered alphabetically by name."
        greedy_res = self.legacy_pipeline.predict(query, decoding_mode="greedy")
        self.assertEqual(greedy_res.decoding_mode, "greedy")
        self.assertEqual(greedy_res.sql, "SELECT * FROM courses ORDER BY name ASC")
        self.assertFalse(greedy_res.is_schema_valid)

        aware_res = self.legacy_pipeline.predict(query, decoding_mode="schema_aware", beam_width=5)
        self.assertEqual(aware_res.decoding_mode, "schema_aware")
        self.assertEqual(aware_res.sql, "SELECT * FROM courses ORDER BY course_name ASC")
        self.assertTrue(aware_res.is_schema_valid)
        self.assertFalse(aware_res.no_valid_candidate)

    def test_schema_vocab_profile_ownership_rules(self) -> None:
        vocab = build_scripted_vocab()
        profile = build_schema_vocab_profile(vocab, DEFAULT_STUDENT_SCHEMA)
        self.assertIsNotNone(profile)
        assert profile is not None

        allowed_courses_where = {vocab.idx2token[i] for i in get_allowed_token_ids(["SELECT", "*", "FROM", "courses", "WHERE"], profile)}
        self.assertEqual(allowed_courses_where, {"course_id", "course_name", "credits", "courses.course_name", "("})

        allowed_enroll_where = {vocab.idx2token[i] for i in get_allowed_token_ids(["SELECT", "*", "FROM", "enrollments", "WHERE"], profile)}
        self.assertIn("student_id", allowed_enroll_where)
        self.assertNotIn("department", allowed_enroll_where)

        allowed_students_order = {vocab.idx2token[i] for i in get_allowed_token_ids(["SELECT", "*", "FROM", "students", "ORDER", "BY"], profile)}
        self.assertIn("cgpa", allowed_students_order)
        self.assertNotIn("marks", allowed_students_order)
        self.assertNotIn("teachers", allowed_students_order)

        allowed_second_col = {vocab.idx2token[i] for i in get_allowed_token_ids(["SELECT", "name", ","], profile)}
        self.assertIn("cgpa", allowed_second_col)
        self.assertNotIn("name", allowed_second_col)
        self.assertNotIn("credits", allowed_second_col)

        allowed_from = {vocab.idx2token[i] for i in get_allowed_token_ids(["SELECT", "student_id", "FROM"], profile)}
        self.assertEqual(allowed_from, {"students", "enrollments"})

    def test_cross_table_columns_blocked_in_where_and_order_by(self) -> None:
        def order_policy(toks: list[str]) -> dict[str, float]:
            if toks == []:
                return {"SELECT": 10.0}
            if toks == ["SELECT"]:
                return {"*": 10.0}
            if toks == ["SELECT", "*"]:
                return {"FROM": 10.0}
            if toks[-1] == "FROM":
                return {"courses": 10.0}
            if toks[-1] == "courses":
                return {"ORDER": 10.0}
            if toks[-1] == "ORDER":
                return {"BY": 10.0}
            if toks[-1] == "BY":
                return {"name": 5.0, "course_name": 4.0}
            if toks[-1] in ("name", "course_name"):
                return {"ASC": 10.0}
            if toks[-1] == "ASC":
                return {EOS_TOKEN: 10.0}
            return {EOS_TOKEN: 0.0}

        pipe = build_scripted_pipeline(order_policy, decoding_mode="schema_aware", beam_width=5)
        self.assertEqual(pipe.generate_sql("Order courses by name", decoding_mode="greedy"), "SELECT * FROM courses ORDER BY name ASC")
        res = pipe.predict("Order courses by name", decoding_mode="schema_aware")
        self.assertEqual(res.sql, "SELECT * FROM courses ORDER BY course_name ASC")
        self.assertTrue(res.is_schema_valid)

        def where_policy(toks: list[str]) -> dict[str, float]:
            if toks == []:
                return {"SELECT": 10.0}
            if toks == ["SELECT"]:
                return {"*": 10.0}
            if toks == ["SELECT", "*"]:
                return {"FROM": 10.0}
            if toks[-1] == "FROM":
                return {"enrollments": 10.0}
            if toks[-1] == "enrollments":
                return {"WHERE": 10.0}
            if toks[-1] == "WHERE":
                return {"marks": 10.0}
            if toks[-1] == "marks":
                return {"=": 10.0}
            if toks[-2:] == ["marks", "="]:
                return {"80.0": 10.0}
            if toks[-1] == "80.0":
                return {"OR": 10.0}
            if toks[-1] == "OR":
                return {"department": 5.0, "semester": 4.0}
            if toks[-1] in ("department", "semester"):
                return {"=": 10.0}
            if toks[-2:] in (["department", "="], ["semester", "="]):
                return {"'Semester 5'": 5.0, "'CSE'": 4.0}
            if toks[-1] in ("'Semester 5'", "'CSE'"):
                return {EOS_TOKEN: 10.0}
            return {EOS_TOKEN: 0.0}

        wpipe = build_scripted_pipeline(where_policy, decoding_mode="schema_aware", beam_width=5)
        self.assertIn("department", wpipe.generate_sql("Enrollments filter", decoding_mode="greedy"))
        wres = wpipe.predict("Enrollments filter", decoding_mode="schema_aware")
        self.assertEqual(wres.sql, "SELECT * FROM enrollments WHERE marks = 80.0 OR semester = 'Semester 5'")
        self.assertTrue(wres.is_schema_valid)

    def test_select_before_from_pruning_and_qualified_columns(self) -> None:
        def select_from_policy(toks: list[str]) -> dict[str, float]:
            if toks == []:
                return {"SELECT": 10.0}
            if toks == ["SELECT"]:
                return {"course_name": 2.0, "*": 1.8}
            if toks[-1] in ("course_name", "*"):
                return {"FROM": 10.0}
            if toks[-1] == "FROM":
                return {"enrollments": 5.0, "courses": 0.1}
            if toks[-1] in ("enrollments", "courses"):
                return {"WHERE": 10.0}
            if toks[-1] == "WHERE":
                return {"marks": 5.0, "credits": 1.0}
            if toks[-1] in ("marks", "credits"):
                return {">": 10.0}
            if toks[-1] == ">":
                return {"80.0": 5.0, "3": 2.0}
            if toks[-1] in ("80.0", "3"):
                return {EOS_TOKEN: 10.0}
            return {EOS_TOKEN: 0.0}

        pipe = build_scripted_pipeline(select_from_policy, decoding_mode="schema_aware", beam_width=5)
        self.assertFalse(SQLValidator(schema=DEFAULT_STUDENT_SCHEMA).validate(pipe.generate_sql("q", decoding_mode="greedy")).is_valid)
        res = pipe.predict("q", decoding_mode="schema_aware", beam_width=5)
        self.assertEqual(res.sql, "SELECT * FROM enrollments WHERE marks > 80.0")
        self.assertTrue(res.is_schema_valid)

        def qualified_policy(toks: list[str]) -> dict[str, float]:
            if toks == []:
                return {"SELECT": 10.0}
            if toks == ["SELECT"]:
                return {"students.name": 10.0}
            if toks[-1] == "students.name":
                return {"FROM": 10.0}
            if toks[-1] == "FROM":
                return {"courses": 8.0, "students": 4.0}
            if toks[-1] in ("students", "courses"):
                return {"WHERE": 10.0}
            if toks[-1] == "WHERE":
                return {"enrollments.marks": 8.0, "students.cgpa": 4.0}
            if toks[-1] in ("enrollments.marks", "students.cgpa"):
                return {">": 10.0}
            if toks[-1] == ">":
                return {"8.0": 10.0}
            if toks[-1] == "8.0":
                return {EOS_TOKEN: 10.0}
            return {EOS_TOKEN: 0.0}

        qpipe = build_scripted_pipeline(qualified_policy, decoding_mode="schema_aware", beam_width=5)
        qres = qpipe.predict("Qualified columns", decoding_mode="schema_aware")
        self.assertEqual(qres.sql, "SELECT students.name FROM students WHERE students.cgpa > 8.0")
        self.assertTrue(qres.is_schema_valid)

    def test_beam_ranking_length_penalty_and_no_valid_candidate_rejection(self) -> None:
        def rank_policy(toks: list[str]) -> dict[str, float]:
            if toks == []:
                return {"SELECT": 10.0}
            if toks == ["SELECT"]:
                return {"*": 5.0, "name": 4.9}
            if toks[-1] in ("*", "name"):
                return {"FROM": 10.0}
            if toks[-1] == "FROM":
                return {"students": 10.0}
            if toks == ["SELECT", "name", "FROM", "students"]:
                return {EOS_TOKEN: 10.0}
            if toks == ["SELECT", "*", "FROM", "students"]:
                return {EOS_TOKEN: 1.0, "WHERE": 0.9}
            if toks[-1] == "WHERE":
                return {"cgpa": 10.0}
            if toks[-1] == "cgpa":
                return {">": 10.0}
            if toks[-1] == ">":
                return {"8.0": 10.0}
            if toks[-1] == "8.0":
                return {EOS_TOKEN: 10.0}
            return {EOS_TOKEN: 0.0}

        pipe = build_scripted_pipeline(rank_policy, decoding_mode="schema_aware", beam_width=5)
        # Higher sequence log-prob candidate wins over greedy initial token '*'
        ranked = pipe.predict("Rank valid candidates", length_penalty_alpha=0.0)
        self.assertTrue(ranked.is_schema_valid)
        self.assertGreaterEqual(ranked.candidates_examined, 2)

        # Length normalization flips preference toward longer WHERE candidate when EOS vs WHERE are close
        def len_policy(toks: list[str]) -> dict[str, float]:
            if toks == []:
                return {"SELECT": 10.0}
            if toks == ["SELECT"]:
                return {"*": 10.0}
            if toks == ["SELECT", "*"]:
                return {"FROM": 10.0}
            if toks == ["SELECT", "*", "FROM"]:
                return {"students": 10.0}
            if toks == ["SELECT", "*", "FROM", "students"]:
                return {EOS_TOKEN: 1.0, "WHERE": 0.9}
            return rank_policy(toks)

        lpipe = build_scripted_pipeline(len_policy, decoding_mode="schema_aware", beam_width=4)
        self.assertEqual(lpipe.predict("cgpa > 8.0", length_penalty_alpha=0.0).sql, "SELECT * FROM students")
        self.assertEqual(lpipe.predict("cgpa > 8.0", length_penalty_alpha=0.6).sql, "SELECT * FROM students WHERE cgpa > 8.0")

        # All candidates invalid under unmatched schema or insufficient max_length -> clean rejection
        res_unmatched = lpipe.predict("List professors", schema="professors(prof_id, building)")
        self.assertFalse(res_unmatched.is_schema_valid)
        self.assertTrue(res_unmatched.no_valid_candidate)
        self.assertIsNotNone(res_unmatched.validation_error)

        res_short = lpipe.predict("List students", max_length=2)
        self.assertFalse(res_short.is_schema_valid)
        self.assertTrue(res_short.no_valid_candidate)

    def test_constrained_decoder_slot_masking_by_active_slot_map(self) -> None:
        slot_only_tokens = [
            PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN, SEP_TOKEN,
            "SELECT", "FROM", "WHERE", "AND", "OR", "ORDER", "BY", "ASC", "DESC", "LIMIT",
            ",", "*", "=", "!=", "<", "<=", ">", ">=", "(", ")",
            "students", "courses", "enrollments",
            "student_id", "name", "age", "department", "cgpa",
            "course_id", "course_name", "credits",
            "enrollment_id", "semester", "marks",
        ]
        slot_vocab = Vocabulary()
        slot_vocab.add_tokens(slot_only_tokens)
        profile = build_schema_vocab_profile(slot_vocab, DEFAULT_STUDENT_SCHEMA)
        self.assertIsNotNone(profile)
        assert profile is not None

        for tok in NUM_SLOT_TOKENS:
            self.assertIn(tok, profile.num_slot_ids)
        for tok in STR_SLOT_TOKENS:
            self.assertIn(tok, profile.str_slot_ids)
        self.assertEqual(profile.concrete_literal_ids, set())

        # Case 1: Only <NUM_0> (float 8.8) exists in question
        slot_map_num0 = {"<NUM_0>": "8.8"}
        allowed_gt = get_allowed_token_ids(
            ["SELECT", "*", "FROM", "students", "WHERE", "cgpa", ">"],
            profile,
            slot_map=slot_map_num0,
        )
        self.assertEqual(allowed_gt, {slot_vocab["<NUM_0>"]})
        for unused in NUM_SLOT_TOKENS[1:] + STR_SLOT_TOKENS:
            self.assertNotIn(slot_vocab[unused], allowed_gt)

        # Float <NUM_0> must NOT be permitted after LIMIT
        allowed_limit_float = get_allowed_token_ids(
            ["SELECT", "*", "FROM", "students", "LIMIT"],
            profile,
            slot_map=slot_map_num0,
        )
        self.assertEqual(allowed_limit_float, set())

        # Case 2: Float <NUM_0>, positive int <NUM_1>, and string <STR_0> active
        slot_map_mixed = {"<NUM_0>": "8.8", "<NUM_1>": "15", "<STR_0>": "'CSE'"}
        allowed_eq = get_allowed_token_ids(
            ["SELECT", "*", "FROM", "students", "WHERE", "department", "="],
            profile,
            slot_map=slot_map_mixed,
        )
        self.assertEqual(
            allowed_eq,
            {slot_vocab["<NUM_0>"], slot_vocab["<NUM_1>"], slot_vocab["<STR_0>"]},
        )
        for unused in NUM_SLOT_TOKENS[2:] + STR_SLOT_TOKENS[1:]:
            self.assertNotIn(slot_vocab[unused], allowed_eq)

        # Range operator '>' masks out string slots, leaving numeric active slots only
        allowed_range = get_allowed_token_ids(
            ["SELECT", "*", "FROM", "students", "WHERE", "cgpa", ">"],
            profile,
            slot_map=slot_map_mixed,
        )
        self.assertEqual(allowed_range, {slot_vocab["<NUM_0>"], slot_vocab["<NUM_1>"]})
        self.assertNotIn(slot_vocab["<STR_0>"], allowed_range)

        # LIMIT permits positive-integer <NUM_1> ("15") and rejects float <NUM_0> ("8.8")
        allowed_limit_mixed = get_allowed_token_ids(
            ["SELECT", "*", "FROM", "students", "LIMIT"],
            profile,
            slot_map=slot_map_mixed,
        )
        self.assertEqual(allowed_limit_mixed, {slot_vocab["<NUM_1>"]})
        self.assertNotIn(slot_vocab["<NUM_0>"], allowed_limit_mixed)

        # Empty / None slot_map masks all <NUM_i> and <STR_i>
        self.assertEqual(
            get_allowed_token_ids(
                ["SELECT", "*", "FROM", "students", "WHERE", "cgpa", ">"],
                profile,
                slot_map={},
            ),
            set(),
        )

    def test_end_to_end_slot_extraction_constrained_decode_and_rehydration(self) -> None:
        # Build a vocab containing slot placeholders (<NUM_0..4>, <STR_0..4>)
        # and NO concrete 'CSE', 8.8, or 15 tokens to prove true end-to-end rehydration.
        vocab = Vocabulary()
        vocab.add_tokens(NL2SQLTokenizer().tokenize_encoder(DEFAULT_STUDENT_SCHEMA))
        vocab.add_tokens(
            [
                SEP_TOKEN,
                "SELECT", "FROM", "WHERE", "AND", "OR", "ORDER", "BY", "ASC", "DESC", "LIMIT",
                ",", "*", "=", "!=", "<", "<=", ">", ">=", "(", ")",
                "students", "courses", "enrollments",
                "student_id", "name", "age", "department", "cgpa",
                "in", "with", "list", "top", "greater", "than",
            ]
        )

        def build_pipe(policy_fn: Callable[[list[str]], dict[str, float]], **kwargs) -> NL2SQLInferencePipeline:
            enc = Encoder(vocab=vocab, embedding_dim=8, hidden_dim=32, dropout=0.0)
            orig_enc_forward = enc.forward

            def clean_enc_forward(src, src_lengths):
                outputs, hid = orig_enc_forward(src, src_lengths)
                hid = torch.zeros_like(hid)
                hid._prefix_history = ()
                return outputs, hid

            enc.forward = clean_enc_forward

            class _SlotScriptedDecoder(Decoder):
                def __init__(self) -> None:
                    super().__init__(vocab=vocab, embedding_dim=8, hidden_dim=32, attention_dim=8, dropout=0.0)

                def forward(self, input_token, hidden, encoder_outputs, src_lengths=None, mask=None):
                    batch_size = input_token.size(0)
                    seq_len = encoder_outputs.size(1)
                    prefix_ids = list(getattr(hidden, "_prefix_history", ()))
                    in_id = int(input_token[0].item())
                    if in_id != vocab.sos_idx:
                        prefix_ids.append(in_id)
                    logits = torch.full((batch_size, len(vocab)), -50.0, dtype=torch.float32)
                    for tok, val in policy_fn([vocab.idx2token[i] for i in prefix_ids]).items():
                        if tok in vocab.token2idx:
                            logits[0, vocab.token2idx[tok]] = float(val)
                    new_hidden = hidden.clone()
                    new_hidden._prefix_history = tuple(prefix_ids)
                    return logits, new_hidden, torch.full((batch_size, seq_len), 1.0 / seq_len, dtype=torch.float32)

            model = Seq2Seq(
                encoder=enc,
                decoder=_SlotScriptedDecoder(),
                pad_idx=vocab.pad_idx,
                sos_idx=vocab.sos_idx,
                eos_idx=vocab.eos_idx,
                unk_idx=vocab.unk_idx,
            )
            return NL2SQLInferencePipeline(model=model, src_vocab=vocab, tgt_vocab=vocab, **kwargs)

        def where_slot_policy(toks: list[str]) -> dict[str, float]:
            if toks == []:
                return {"SELECT": 10.0}
            if toks == ["SELECT"]:
                return {"*": 10.0}
            if toks == ["SELECT", "*"]:
                return {"FROM": 10.0}
            if toks == ["SELECT", "*", "FROM"]:
                return {"students": 10.0}
            if toks == ["SELECT", "*", "FROM", "students"]:
                return {"WHERE": 10.0}
            if toks == ["SELECT", "*", "FROM", "students", "WHERE"]:
                return {"department": 10.0}
            if toks[-1] == "department":
                return {"=": 10.0}
            if toks[-1] == "=":
                # Score unused <STR_1> HIGHER than <STR_0> to verify decoder masking blocks <STR_1>!
                return {"<STR_1>": 20.0, "<STR_0>": 5.0}
            if toks[-1] == "<STR_0>":
                return {"AND": 10.0}
            if toks[-1] == "AND":
                return {"cgpa": 10.0}
            if toks[-1] == "cgpa":
                return {">": 10.0}
            if toks[-1] == ">":
                # Score unused <NUM_1> HIGHER than <NUM_0> to verify decoder masking blocks <NUM_1>!
                return {"<NUM_1>": 20.0, "<NUM_0>": 5.0}
            if toks[-1] == "<NUM_0>":
                return {EOS_TOKEN: 10.0}
            return {EOS_TOKEN: 0.0}

        pipe = build_pipe(where_slot_policy, decoding_mode="schema_aware", beam_width=3)
        res = pipe.predict("Students in 'CSE' with cgpa > 8.8")
        self.assertTrue(all(tok in vocab for tok in SLOT_TOKENS))
        self.assertEqual(res.masked_question, "Students in <STR_0> with cgpa > <NUM_0>")
        self.assertEqual(res.slot_map, {"<STR_0>": "'CSE'", "<NUM_0>": "8.8"})
        self.assertEqual(res.source_unk_count, 0)
        self.assertEqual(
            res.source_tokens[-8:],
            ["students", "in", "<STR_0>", "with", "cgpa", "greater", "than", "<NUM_0>"],
        )
        self.assertIn("greater", res.source_tokens)
        self.assertIn("than", res.source_tokens)
        self.assertEqual(res.sql, "SELECT * FROM students WHERE department = 'CSE' AND cgpa > 8.8")
        self.assertTrue(res.is_valid_sql)
        self.assertTrue(res.is_schema_valid)

        # Also test LIMIT slot rehydration in both schema_aware and greedy modes
        def limit_slot_policy(toks: list[str]) -> dict[str, float]:
            seq = ["SELECT", "*", "FROM", "students", "LIMIT", "<NUM_0>", EOS_TOKEN]
            if len(toks) < len(seq):
                return {seq[len(toks)]: 10.0}
            return {EOS_TOKEN: 0.0}

        limit_pipe = build_pipe(limit_slot_policy, decoding_mode="schema_aware", beam_width=2)
        res_sa = limit_pipe.predict("List top 15 students", decoding_mode="schema_aware")
        self.assertEqual(res_sa.sql, "SELECT * FROM students LIMIT 15")
        self.assertTrue(res_sa.is_valid_sql)
        self.assertTrue(res_sa.is_schema_valid)

        res_gr = limit_pipe.predict("List top 15 students", decoding_mode="greedy")
        self.assertEqual(res_gr.sql, "SELECT * FROM students LIMIT 15")
        self.assertTrue(res_gr.is_valid_sql)
        self.assertTrue(res_gr.is_schema_valid)

    def test_legacy_checkpoint_symbolic_operator_and_slot_fallback(self) -> None:
        checkpoint_path = PROJECT_ROOT / "checkpoints" / "candidates" / "phase2_clean_best.pt"
        if not checkpoint_path.is_file():
            self.skipTest(f"Legacy checkpoint not found at {checkpoint_path}")

        legacy_pipe = NL2SQLInferencePipeline.from_checkpoint(checkpoint_path)
        self.assertEqual(len(legacy_pipe.src_vocab), 290)
        self.assertEqual(len(legacy_pipe.tgt_vocab), 96)
        self.assertFalse(legacy_pipe._supports_slot_filling())

        res = legacy_pipe.predict("List students with GPA > 8.0")
        self.assertEqual(res.slot_map, {})
        self.assertIsNone(res.masked_question)
        self.assertEqual(res.source_unk_count, 0)
        self.assertIn("greater", res.source_tokens)
        self.assertIn("than", res.source_tokens)
        self.assertTrue(res.is_valid_sql)

    def test_scope_gate_pipeline_and_orchestrator_integration(self) -> None:
        self.assertIs(PipelineOrchestrator, NL2SQLPipeline)

        vocab = Vocabulary()
        vocab.add_tokens(NL2SQLTokenizer().tokenize_encoder(DEFAULT_STUDENT_SCHEMA))
        vocab.add_tokens(
            [
                SEP_TOKEN,
                "SELECT", "FROM", "WHERE", "ORDER", "BY", "DESC", "LIMIT",
                "*", "=", ">", "students", "courses", "enrollments",
                "name", "department", "cgpa", "credits",
                "find", "all", "in", "computer", "science", "who", "has",
                "the", "highest", "gpa", "show", "subjects", "with", "4",
                "what", "is", "average", "list", "student", "names", "along",
                "their", "enrolled", "course",
            ]
        )

        enc = Encoder(vocab=vocab, embedding_dim=8, hidden_dim=32, dropout=0.0)
        orig_enc_forward = enc.forward

        def clean_enc_forward(src, src_lengths):
            outputs, hid = orig_enc_forward(src, src_lengths)
            hid = torch.zeros_like(hid)
            hid._prefix_history = ()
            return outputs, hid

        enc.forward = clean_enc_forward

        class _GateScriptedDecoder(Decoder):
            def __init__(self) -> None:
                super().__init__(vocab=vocab, embedding_dim=8, hidden_dim=32, attention_dim=8, dropout=0.0)

            def forward(self, input_token, hidden, encoder_outputs, src_lengths=None, mask=None):
                batch_size = input_token.size(0)
                seq_len = encoder_outputs.size(1)
                prefix_ids = list(getattr(hidden, "_prefix_history", ()))
                in_id = int(input_token[0].item())
                if in_id != vocab.sos_idx:
                    prefix_ids.append(in_id)
                toks = [vocab.idx2token[i] for i in prefix_ids]
                seq = ["SELECT", "*", "FROM", "students", EOS_TOKEN]
                logits = torch.full((batch_size, len(vocab)), -50.0, dtype=torch.float32)
                next_tok = seq[len(toks)] if len(toks) < len(seq) else EOS_TOKEN
                logits[0, vocab.token2idx[next_tok]] = 10.0
                new_hidden = hidden.clone()
                new_hidden._prefix_history = tuple(prefix_ids)
                return logits, new_hidden, torch.full((batch_size, seq_len), 1.0 / seq_len, dtype=torch.float32)

        model = Seq2Seq(
            encoder=enc,
            decoder=_GateScriptedDecoder(),
            pad_idx=vocab.pad_idx,
            sos_idx=vocab.sos_idx,
            eos_idx=vocab.eos_idx,
            unk_idx=vocab.unk_idx,
        )
        pipe = NL2SQLInferencePipeline(
            model=model,
            src_vocab=vocab,
            tgt_vocab=vocab,
            decoding_mode="greedy",
            enable_scope_gate=True,
            allow_joins_and_aggregations=False,
        )

        # 1. Out-of-schema query rejected cleanly before decoding
        res_oos = pipe.predict("Show instructors teaching student with ID 101")
        self.assertEqual(res_oos.sql, "")
        self.assertEqual(res_oos.predicted_sql, "")
        self.assertFalse(res_oos.is_valid_sql)
        self.assertFalse(res_oos.is_schema_valid)
        self.assertTrue(res_oos.is_rejected)
        self.assertEqual(res_oos.rejection_code, CODE_OUT_OF_SCHEMA)
        self.assertIn("instructors", res_oos.rejection_reason or "")
        for tbl in ("students", "courses", "enrollments"):
            self.assertIn(tbl, res_oos.rejection_reason or "")

        # 2. Unsupported aggregations and joins rejected when allow_joins_and_aggregations=False
        for unsup_q in (
            "What is the average GPA?",
            "List student names along with their enrolled course names",
        ):
            res_unsup = pipe.predict(unsup_q)
            self.assertEqual(res_unsup.sql, "")
            self.assertEqual(res_unsup.predicted_sql, "")
            self.assertFalse(res_unsup.is_valid_sql)
            self.assertFalse(res_unsup.is_schema_valid)
            self.assertTrue(res_unsup.is_rejected)
            self.assertEqual(res_unsup.rejection_code, CODE_UNSUPPORTED_CONSTRUCT)
            self.assertIsNotNone(res_unsup.rejection_reason)

            # Pass-through when allow_joins_and_aggregations=True
            res_allowed = pipe.predict(unsup_q, allow_joins_and_aggregations=True)
            self.assertFalse(res_allowed.is_rejected)
            self.assertIsNone(res_allowed.rejection_code)
            self.assertIsNone(res_allowed.rejection_reason)
            self.assertEqual(res_allowed.sql, "SELECT * FROM students")

        # Bypass via enable_scope_gate=False
        res_bypass = pipe.predict("What is the average GPA?", enable_scope_gate=False)
        self.assertFalse(res_bypass.is_rejected)
        self.assertEqual(res_bypass.sql, "SELECT * FROM students")

        # 3. Valid Tier 1 & Tier 4 single-table queries pass cleanly
        for valid_q in (
            "Find all students in Computer Science",
            "Who has the highest GPA?",
            "Show subjects with 4 credits",
        ):
            res_ok = pipe.predict(valid_q)
            self.assertFalse(res_ok.is_rejected, msg=f"False rejection for '{valid_q}': {res_ok.rejection_reason}")
            self.assertIsNone(res_ok.rejection_code)
            self.assertEqual(res_ok.sql, "SELECT * FROM students")
            self.assertTrue(res_ok.is_valid_sql)

        # 4. PipelineOrchestrator handles rejections without executing empty SQL
        orchestrator = PipelineOrchestrator(
            inference_pipeline=pipe,
            executor=None,
            default_schema=DEFAULT_STUDENT_SCHEMA,
        )
        orch_oos = orchestrator.process("Show instructors teaching student with ID 101", approved=True)
        self.assertEqual(orch_oos.stage_reached, "rejected")
        self.assertEqual(orch_oos.generated_sql, "")
        self.assertIsNone(orch_oos.execution_result)
        self.assertIsNotNone(orch_oos.inference_result)
        self.assertEqual(orch_oos.inference_result.rejection_code, CODE_OUT_OF_SCHEMA)
        self.assertIsNotNone(orch_oos.validation_result)
        self.assertFalse(orch_oos.validation_result.is_valid)
        self.assertFalse(orch_oos.validation_result.is_schema_compatible)
        self.assertIn("instructors", orch_oos.error or "")
        self.assertEqual(orch_oos.to_dict()["inference_result"]["rejection_code"], CODE_OUT_OF_SCHEMA)

        orch_unsup = orchestrator.process("What is the average GPA?", approved=True)
        self.assertEqual(orch_unsup.stage_reached, "rejected")
        self.assertEqual(orch_unsup.generated_sql, "")
        self.assertIsNone(orch_unsup.execution_result)
        self.assertIsNotNone(orch_unsup.inference_result)
        self.assertEqual(orch_unsup.inference_result.rejection_code, CODE_UNSUPPORTED_CONSTRUCT)
        self.assertIsNotNone(orch_unsup.validation_result)
        self.assertFalse(orch_unsup.validation_result.is_valid)
        self.assertFalse(orch_unsup.validation_result.is_in_supported_scope)

        # 5. Real legacy checkpoint verification (if available)
        checkpoint_path = PROJECT_ROOT / "checkpoints" / "candidates" / "phase2_clean_best.pt"
        if checkpoint_path.is_file():
            ckpt_pipe = NL2SQLInferencePipeline.from_checkpoint(
                checkpoint_path,
                allow_joins_and_aggregations=False,
            )
            self.assertEqual(
                ckpt_pipe.predict("Show instructors teaching student with ID 101").rejection_code,
                CODE_OUT_OF_SCHEMA,
            )
            self.assertEqual(
                ckpt_pipe.predict("What is the average GPA?").rejection_code,
                CODE_UNSUPPORTED_CONSTRUCT,
            )
            self.assertEqual(
                ckpt_pipe.predict("List student names along with their enrolled course names").rejection_code,
                CODE_UNSUPPORTED_CONSTRUCT,
            )
            # Default allow_joins_and_aggregations=True enables Phase 3 constructs automatically
            default_pipe = NL2SQLInferencePipeline.from_checkpoint(checkpoint_path)
            self.assertTrue(default_pipe.allow_joins_and_aggregations)
            self.assertEqual(
                default_pipe.predict("Show instructors teaching student with ID 101").rejection_code,
                CODE_OUT_OF_SCHEMA,
            )
            self.assertIsNone(default_pipe.predict("What is the average GPA?").rejection_code)
            for valid_q in (
                "Find all students in Computer Science",
                "Who has the highest GPA?",
                "Show subjects with 4 credits",
            ):
                ckpt_ok = ckpt_pipe.predict(valid_q)
                self.assertFalse(ckpt_ok.is_rejected)
                self.assertIsNone(ckpt_ok.rejection_code)

    def test_phase3_constrained_decoder_aggregates_grouping_having_and_fk_joins(self) -> None:
        phase3_tokens = [
            PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN, SEP_TOKEN,
            "SELECT", "FROM", "JOIN", "ON", "WHERE", "AND", "OR",
            "GROUP", "HAVING", "ORDER", "BY", "ASC", "DESC", "LIMIT",
            "COUNT", "AVG", "SUM", "MIN", "MAX",
            ",", "*", "=", "!=", "<", "<=", ">", ">=", "(", ")",
            "students", "courses", "enrollments",
            "student_id", "name", "age", "department", "cgpa",
            "course_id", "course_name", "credits",
            "enrollment_id", "semester", "marks",
            "students.student_id", "students.name", "students.department", "students.cgpa",
            "courses.course_id", "courses.course_name", "courses.credits",
            "enrollments.enrollment_id", "enrollments.student_id", "enrollments.course_id",
            "enrollments.semester", "enrollments.marks",
            "1", "2", "3", "80.0", "'Semester 5'",
        ]
        vocab = Vocabulary(include_slot_tokens=True)
        vocab.add_tokens(phase3_tokens)
        profile = build_schema_vocab_profile(vocab, DEFAULT_STUDENT_SCHEMA)
        self.assertIsNotNone(profile)
        assert profile is not None

        # 1. SELECT aggregate constraints: AVG cannot take '*', COUNT can take '*'
        sel_start = get_allowed_token_ids(["SELECT"], profile)
        self.assertIn(vocab["COUNT"], sel_start)
        self.assertIn(vocab["AVG"], sel_start)
        self.assertEqual(get_allowed_token_ids(["SELECT", "AVG"], profile), {vocab["("]})
        avg_args = get_allowed_token_ids(["SELECT", "AVG", "("], profile)
        self.assertNotIn(vocab["*"], avg_args)
        self.assertIn(vocab["cgpa"], avg_args)
        count_args = get_allowed_token_ids(["SELECT", "COUNT", "("], profile)
        self.assertIn(vocab["*"], count_args)
        self.assertEqual(get_allowed_token_ids(["SELECT", "COUNT", "(", "*"], profile), {vocab[")"]})

        # 2. Multi-table SELECT enforces FK join path completion before WHERE/ORDER/EOS
        multi_sel_prefix = ["SELECT", "students.name", ",", "courses.course_name", "FROM", "students"]
        after_from = get_allowed_token_ids(multi_sel_prefix, profile)
        self.assertEqual(after_from, {vocab["JOIN"]})

        # Direct FK-less jump from students -> courses is forbidden; only enrollments allowed
        join_tbls = get_allowed_token_ids(multi_sel_prefix + ["JOIN"], profile)
        self.assertEqual(join_tbls, {vocab["enrollments"]})

        # ON LHS/RHS enforces matching FK column pairs only
        on_lhs = get_allowed_token_ids(multi_sel_prefix + ["JOIN", "enrollments", "ON"], profile)
        self.assertEqual(on_lhs, {vocab["enrollments.student_id"], vocab["students.student_id"]})
        on_rhs = get_allowed_token_ids(
            multi_sel_prefix + ["JOIN", "enrollments", "ON", "enrollments.student_id", "="],
            profile,
        )
        self.assertEqual(on_rhs, {vocab["students.student_id"]})

        # After first join, courses still uncovered -> must emit JOIN courses before WHERE/EOS
        after_join1 = multi_sel_prefix + [
            "JOIN", "enrollments", "ON", "enrollments.student_id", "=", "students.student_id",
        ]
        self.assertEqual(get_allowed_token_ids(after_join1, profile), {vocab["JOIN"]})
        self.assertEqual(get_allowed_token_ids(after_join1 + ["JOIN"], profile), {vocab["courses"]})

        after_join2 = after_join1 + [
            "JOIN", "courses", "ON", "enrollments.course_id", "=", "courses.course_id",
        ]
        after_all_joins = get_allowed_token_ids(after_join2, profile)
        self.assertIn(vocab["WHERE"], after_all_joins)
        self.assertIn(vocab["GROUP"], after_all_joins)
        self.assertIn(profile.eos_id, after_all_joins)

        # 3. Post-join column scoping blocks ambiguous bare student_id / course_id while permitting qualified ones
        where_cols = get_allowed_token_ids(after_join2 + ["WHERE"], profile)
        self.assertNotIn(vocab["student_id"], where_cols)
        self.assertNotIn(vocab["course_id"], where_cols)
        self.assertIn(vocab["students.student_id"], where_cols)
        self.assertIn(vocab["enrollments.marks"], where_cols)
        self.assertIn(vocab["marks"], where_cols)

        # 4. GROUP BY + HAVING supports aggregates and slot_map masking
        group_prefix = [
            "SELECT", "students.student_id", ",", "students.name", ",", "AVG", "(", "enrollments.marks", ")",
            "FROM", "students", "JOIN", "enrollments", "ON", "enrollments.student_id", "=", "students.student_id",
            "GROUP", "BY", "students.student_id", ",", "students.name",
        ]
        self.assertIn(vocab["HAVING"], get_allowed_token_ids(group_prefix, profile))
        having_start = get_allowed_token_ids(group_prefix + ["HAVING"], profile)
        self.assertIn(vocab["AVG"], having_start)
        self.assertIn(vocab["COUNT"], having_start)
        having_rhs = get_allowed_token_ids(
            group_prefix + ["HAVING", "AVG", "(", "enrollments.marks", ")", ">="],
            profile,
            slot_map={"<NUM_0>": "85.0"},
        )
        self.assertIn(vocab["<NUM_0>"], having_rhs)
        self.assertNotIn(vocab["<NUM_1>"], having_rhs)
        self.assertNotIn(vocab["<STR_0>"], having_rhs)

        # 5. Legacy single-table gate flag disables Phase 3 constructs even when tokens exist in vocab
        legacy_sel = get_allowed_token_ids(["SELECT"], profile, allow_joins_and_aggregations=False)
        self.assertNotIn(vocab["COUNT"], legacy_sel)
        self.assertNotIn(vocab["AVG"], legacy_sel)
        legacy_post = get_allowed_token_ids(
            ["SELECT", "name", "FROM", "students"],
            profile,
            allow_joins_and_aggregations=False,
        )
        self.assertNotIn(vocab["JOIN"], legacy_post)
        self.assertNotIn(vocab["GROUP"], legacy_post)

        # 6. Scripted ConstrainedSchemaDecoder decodes a valid Phase 3 HAVING/JOIN query with slot rehydration
        tok = NL2SQLTokenizer()
        vocab.add_tokens(tok.tokenize_encoder(DEFAULT_STUDENT_SCHEMA))
        target_seq = group_prefix + [
            "HAVING", "AVG", "(", "enrollments.marks", ")", ">=", "<NUM_0>",
            "ORDER", "BY", "AVG", "(", "enrollments.marks", ")", "DESC",
        ]

        def _phase3_policy(prefix: list[str]) -> dict[str, float]:
            step = len(prefix)
            if step < len(target_seq):
                return {target_seq[step]: 10.0}
            return {EOS_TOKEN: 10.0}

        pipe = build_scripted_pipeline(_phase3_policy, vocab=vocab, allow_joins_and_aggregations=True)
        src_ids = torch.tensor([[vocab[t] for t in tok.tokenize_encoder(DEFAULT_STUDENT_SCHEMA)[:6]]], dtype=torch.long)
        src_lens = torch.tensor([6], dtype=torch.long)
        constrained = ConstrainedSchemaDecoder(
            model=pipe.model,
            tgt_vocab=vocab,
            tokenizer=tok,
            device=torch.device("cpu"),
        )
        dec_res = constrained.decode(
            src_tensor=src_ids,
            src_lengths=src_lens,
            schema=DEFAULT_STUDENT_SCHEMA,
            beam_width=3,
            max_length=45,
            slot_map={"<NUM_0>": "85.0"},
        )
        self.assertTrue(dec_res.is_valid_sql)
        self.assertTrue(dec_res.is_schema_valid)
        self.assertIn("AVG(enrollments.marks) >= 85.0", dec_res.selected_sql)
        self.assertIn("JOIN enrollments ON enrollments.student_id = students.student_id", dec_res.selected_sql)
        self.assertTrue(
            SQLValidator(schema=DEFAULT_STUDENT_SCHEMA, enforce_model_scope=True)
            .validate(dec_res.selected_sql)
            .is_valid
        )


if __name__ == "__main__":
    unittest.main()
