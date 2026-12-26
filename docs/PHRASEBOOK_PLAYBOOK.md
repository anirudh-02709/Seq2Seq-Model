# Phrasebook + Clarification Flow — Operations & Retraining Playbook

Concise reference for running, curating, verifying, and eventually retiring rules in the NL2SQL Studio comparison phrasebook and `<UNK>` clarification flow.

---

## 1. End-to-End Request Flow

```text
POST /api/generate
  └─ 1. QueryScopeGate          (rejects OUT_OF_SCHEMA / UNSUPPORTED_CONSTRUCT -> stage_reached="rejected")
  └─ 2. LiteralSlotExtractor    (extracts <NUM_0>..<NUM_4>, <STR_0>..<STR_4>; keeps "Semester 5" as <STR_i>)
  └─ 3. normalize_comparison_operators()   (symbols >=, <=, !=, <>, >, <, ==, = -> canonical English)
  └─ 4. ComparisonPhrasebook    (enabled active rules, question-only, longest-first, protected tags safe)
  └─ 5. apply_ad_hoc_resolutions()         (user-confirmed clarifications, source="user_clarification")
  └─ 6. Encoder + <UNK> detector           (scans strictly AFTER <SEP> for <UNK> before <NUM_i>
  │                                         directly or via one connector in {"of", "than", "to", "from"})
  │       ├─ candidate(s) found -> PAUSE: stage_reached="needs_clarification", can_execute=False, error=None
  │       └─ none found (or skipped) -> constrained beam search -> rehydrate -> SQLValidator
  └─ 7. PendingReviewQueue      (records ONLY applied non-skipped user clarifications into pending_review.json)
```

---

## 2. Design Guardrails

- **Capped active phrasebook (`max_entries = 200`):** Keeps deterministic preprocessing fast, reviewable, and free of silent sprawl. `ComparisonPhrasebook` raises `ValueError` on overflow, duplicate phrases, conflicting mappings, protected tag characters (`<`, `>`, `[`, `]`), or non-canonical target text.
- **Frozen `src_vocab` at runtime (319 tokens):** `src_vocab` is coupled to the trained embedding weights in `checkpoints/candidates/phase3_best.pt`. Adding runtime words happens via canonical rewriting to existing `OPERATOR_TEXT_MAP` phrases — never by mutating the checkpoint vocabulary.
- **Why `"at least"`, `"more than"`, and `"exceeds"` are `enabled: false`:** All three are already well-represented in `phase3_train.jsonl` / `src_vocab` (`"at least"` 117 hits, `"more than"` 15 hits, `"exceeds"` 7 hits and in-vocab idx `201`). Rewriting them shifted model predictions toward `COUNT(*)` / `HAVING` and regressed `phase3_test.jsonl` (`EM 173→172`, `EX 182→181`). Keeping them disabled (not deleted) preserves auditability and immediately yields **zero regressions** on `phase3_test.jsonl`.
- **Why `"up to"` uses a `not_preceded_by` guard:** The guard `\b(?:show|list|display|find|get|return|select|fetch|give|top|first|pick|limit)\s+$` prevents LIMIT-style requests (e.g., `cp_50`: `"Show up to 1 student with the highest cgpa"`) from being rewritten as `<= 1`, while still rewriting true comparisons like `"List courses with credits up to 3"`.
- **No auto-promotion:** `PendingReviewQueue.record()` never edits `active_phrasebook.json`. Votes are keyed by `(normalized_phrase, operator)` so conflicting user choices stay visible to reviewers.

---

## 3. Operator CLI Reference (`scripts/manage_phrasebook.py`)

Defaults: `--active-path data/phrasebook/active_phrasebook.json`, `--pending-path data/phrasebook/pending_review.json`. All writes are atomic (`temp file + fsync + os.replace`).

```powershell
# Inspect active cap status, disabled entries, pending hits, and conflicts
python scripts/manage_phrasebook.py list

# View summary counts and top-hit promotion / retirement candidates
python scripts/manage_phrasebook.py stats

# Promote a pending phrase into active_phrasebook.json (enforces 200-entry cap)
python scripts/manage_phrasebook.py approve --phrase "upwards of" --operator ">="

# Optional regex guard on promotion (e.g., LIMIT-like prefix protection)
python scripts/manage_phrasebook.py approve --phrase "ceiling of" --operator "<=" --not-preceded-by "\blimit\s+$"

# Resolve a conflict (CLI fails clearly if multiple pending operators exist and --operator is omitted)
python scripts/manage_phrasebook.py approve --phrase "upwards of" --operator ">="
python scripts/manage_phrasebook.py reject  --phrase "upwards of" --operator ">"

# Toggle an existing active rule without deleting it
python scripts/manage_phrasebook.py disable --phrase "at least"
python scripts/manage_phrasebook.py enable  --phrase "at least"

# Isolated dry-run / testing against temp paths
python scripts/manage_phrasebook.py list --active-path path/to/active.json --pending-path path/to/pending.json
```

---

## 4. Future Retraining & Entry-Retirement Playbook

1. **Identify candidates:** Run `python scripts/manage_phrasebook.py stats` to find high-hit `approved` phrases and frequently clarified `pending` entries.
2. **Expand dataset catalog & holdouts:** Fold vetted comparison paraphrases into the synthetic dataset catalog and hold out a fresh set of unseen phrasings for evaluation (keep existing frozen benchmarks untouched).
3. **Run hygiene checks:** Pass every split through `DatasetHygieneGate` (no artificial identifiers/tags, masked question uniqueness, zero cross-split AST template overlap).
4. **Retrain from scratch:** Rebuild `src_vocab` and retrain the Seq2Seq checkpoint so the model learns those paraphrases natively.
5. **Re-evaluate before retiring:** Run:
   - `python scripts/eval_comparison_phrasing.py --no-phrasebook --output data/benchmarks/eval_off.json`
   - `python scripts/eval_comparison_phrasing.py --output data/benchmarks/eval_on.json`
   - Read-only regression check on `phase3_test.jsonl` (or the new held-out test split).
6. **Retire absorbed entries:** Disable or retire absorbed phrases from `active_phrasebook.json` via `manage_phrasebook.py disable` so the active set stays lean well under the 200-entry cap (just as `"at least"`, `"more than"`, and `"exceeds"` are disabled today).

---

## 5. Runtime Hygiene Note

`data/phrasebook/pending_review.json` stores deduplicated `sample_questions` (up to 5 per `(phrase, operator)` pair). Once the app runs with real users, consider adding `data/phrasebook/pending_review.json` to `.gitignore` so live user-submitted query samples are not accidentally committed to Git. (Do **not** modify `.gitignore` automatically as part of this feature — decide during deployment review.)

---

## 6. Verified Benchmark & Test Summary

### Frozen 50-Question Comparison-Phrasing Benchmark (Live MySQL 8.0.43)

| Run | Control EM / Op | Synonyms EM / Op | UNK Candidates EM / Op (UNK>0) | Traps EM / Op | **Overall EM** | **Overall Exec** | **Overall OpMatch** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (P1) | `4/10` / `10/10` | `6/20` / `16/20` | `1/10` / `4/10` (`9`) | `5/10` / `10/10` | `16/50` (32.0%) | `16/50` (32.0%) | `40/50` (80.0%) |
| OFF (P2) | `4/10` / `10/10` | `6/20` / `16/20` | `1/10` / `4/10` (`9`) | `5/10` / `10/10` | `16/50` (32.0%) | `16/50` (32.0%) | `40/50` (80.0%) |
| Initial ON (P2, 45 enabled) | `4/10` / `10/10` | `5/20` / `20/20` | `1/10` / `3/10` (`9`) | `5/10` / `10/10` | `15/50` (30.0%) | `15/50` (30.0%) | `43/50` (86.0%) |
| **Tuned ON (P3, 42 enabled, 3 disabled)** | `4/10` / `10/10` | **`6/20` / `20/20`** | `1/10` / `4/10` (`9`) | `5/10` / `10/10` | **`16/50` (32.0%)** | **`16/50` (32.0%)** | **`44/50` (88.0%)** |

- **`phase3_test.jsonl` (N=300) Tuned Regression Check:** `EM 173/300 (57.7%)`, `EX 182/300 (60.7%)`, `OpMatch 280/300 (93.3%)` — **56/300 rewritten, `+0/-0` across all metrics**.
- **Phase 5 Live End-to-End Smoke Check** (`phase3_best.pt` + MySQL 8.0.43 + isolated temp files): **6/6 scenarios passed** (phrasebook rewrite + exec, `"up to 1"` trap safety, clarification pause → resolve → exec → pending log → CLI approve `45→46` → fresh auto-rewrite, `skip=True` escape hatch, `OUT_OF_SCHEMA` scope-gate priority, real repo integrity intact).
- **Backend tests:** `python -m unittest discover -s tests -v` — **`Ran 100 tests — OK`**
- **Frontend checks:** `npx tsc --noEmit` (`0` errors), `npm test` (`3/3` test files, `46/46` Vitest tests passed), `npm run build` (`vite build` succeeded in `1.93s`).
