# NL2SQL Studio — Schema-Aware Seq2Seq System

An end-to-end Natural Language to SQL (NL2SQL) translation, safety validation, and sandboxed database execution system. It pairs a 2-layer Bidirectional GRU with Bahdanau Attention, symbolic operator normalization, a capped comparison phrasebook with `<UNK>` user clarification, literal slot-filling, deterministic scope gating, schema-constrained beam search decoding, SQLGlot AST safety validation, least-privilege MySQL execution, a FastAPI backend, and a React Studio interface.

---

## 1. Key Capabilities & Architecture

- **2-Layer BiGRU + Bahdanau Attention (`src/models/`):**
  - **Encoder:** 2-layer Bidirectional GRU (`embedding_dim=128`, `hidden_dim=256`, `dropout=0.35`) with dynamic sequence packing (`pack_padded_sequence` / `pad_packed_sequence`).
  - **Attention:** Bahdanau additive attention projecting concatenated bidirectional encoder representations into a context alignment vector.
  - **Decoder:** 2-layer GRU with attention-context concatenation and linear projection over the target vocabulary (`src_vocab=319`, `tgt_vocab=71` in `phase3_best.pt`).

- **Literal Slot-Filling & Re-hydration (`src/data/slot_filling.py`):**
  - Extracts numeric and string literals into typed slot tokens (`<NUM_0>`..`<NUM_4>`, `<STR_0>`..`<STR_4>`), keeping entity/semester expressions such as `"Semester 5"` as `<STR_i>` rather than numeric literals.
  - Reversibly re-hydrates generated SQL with concrete literals prior to AST validation and database execution.

- **Symbolic Operator Normalization & Capped Phrasebook (`src/data/tokenizer.py`, `src/data/phrasebook.py`):**
  - `normalize_comparison_operators()` maps symbolic operators (`>=`, `<=`, `!=`, `<>`, `>`, `<`, `==`, `=`) to canonical English phrases (`"greater than or equal to"`, `"less than or equal to"`, `"not equal to"`, `"greater than"`, `"less than"`, `"equal to"`) present in `src_vocab`, preserving quoted literals and bracketed tags (`<SEP>`, `<NUM_0>`, `<STR_0>`) verbatim.
  - `ComparisonPhrasebook` applies curated English comparison synonyms from [`data/phrasebook/active_phrasebook.json`](data/phrasebook/active_phrasebook.json) (capped at `max_entries=200`; currently **45** total entries: **42** enabled, **3** disabled — `"at least"`, `"more than"`, and `"exceeds"` — because they are already well-represented in `phase3_train.jsonl` / `src_vocab` and rewriting them shifted predictions).
  - Matching runs **strictly on the encoder's slot-filled question text** (never on the schema prefix or target SQL), longest-first, with adjacency constraints (`"num"` for ordering operators, `"num_or_str"` for `=`/`!=`) and a `not_preceded_by` `LIMIT`-verb guard on `"up to"` so top-N phrases like `"Show up to 1 student..."` stay untouched.

- **Two-Tier `<UNK>` Clarification & Governance (`src/data/clarification.py`, `src/data/pending_review.py`):**
  - Runtime `src_vocab` stays frozen to match `phase3_best.pt` embeddings.
  - After `<SEP>`, any remaining `<UNK>` token preceding `<NUM_i>` directly or via one connector in `{"of", "than", "to", "from"}` pauses decoding and returns `stage_reached="needs_clarification"` with 6 `OPERATOR_TEXT_MAP`-derived operator choices.
  - Confirmed, non-skipped user clarifications that actually apply are recorded in an uncapped, conflict-preserving `PendingReviewQueue` (`data/phrasebook/pending_review.json`, gitignored, up to 5 sample questions per `(phrase, operator)` pair). Entries are **never auto-promoted** into `active_phrasebook.json`; operators review and promote via [`scripts/manage_phrasebook.py`](scripts/manage_phrasebook.py).

- **Deterministic Query Scope Gate (`src/validation/scope_gate.py`):**
  - Runs **before** slot-filling and clarification. Fails fast with `OUT_OF_SCHEMA` for unmodeled entities (e.g., instructors, salaries, attendance, fees, hostels) and `UNSUPPORTED_CONSTRUCT` for unsupported structures.

- **Schema-Aware Constrained Decoding (`src/inference/constrained_decoder.py`):**
  - Beam search decoding (`beam_width=5`) enforcing table-column validity, preventing grammar violations and unreferenced column hallucinations.

- **Fail-Closed SQL Validation & Sandboxed MySQL Execution (`src/validation/`, `src/database/`):**
  - SQLGlot MySQL AST inspection enforces read-only single-statement `SELECT` operations (blocking mutations, multi-statements, `INTO OUTFILE`, locking clauses, and session variables).
  - `SQLExecutor` requires `ValidationResult.is_valid == True` and `approved=True`, connects strictly as non-root `MYSQL_EXEC_USER`, enforces `SET SESSION TRANSACTION READ ONLY`, applies query timeouts, and truncates safely via `fetchmany(max_rows + 1)`.

- **Non-Technical Studio UI (`frontend/`):**
  - Single-step conversational query composer ("Ask Database"), schema explorer, collapsible "View Generated SQL" accordion, calm amber `ClarificationCard` for `<UNK>` phrases, and an unobtrusive `applied_rewrites` strip.

---

## 2. System Architecture

```text
Natural Language Question + Database Schema
  │
  ▼  1. QueryScopeGate (src/validation/scope_gate.py)
     • Rejects OUT_OF_SCHEMA / UNSUPPORTED_CONSTRUCT -> stage_reached="rejected"
  │
  ▼  2. LiteralSlotExtractor (src/data/slot_filling.py)
     • Masks quoted strings, entities, and "Semester 5" -> <STR_i>; numbers -> <NUM_i>
  │
  ▼  3. normalize_comparison_operators() (src/data/tokenizer.py)
     • Maps symbols (e.g., ">=") -> canonical English ("greater than or equal to")
  │
  ▼  4. ComparisonPhrasebook (src/data/phrasebook.py) — question-only
     • Applies enabled active rules (42 enabled / 45 stored, max 200; "up to" LIMIT-guarded)
  │
  ▼  5. Ad-Hoc Clarification Resolutions (src/data/clarification.py)
     • Applies user-confirmed choices (source="user_clarification")
  │
  ▼  6. Schema Concatenation, Tokenization & Post-<SEP> <UNK> Detection
     • Frozen src_vocab (319 tokens)
     • <UNK> before <NUM_i> (direct or via "of"/"than"/"to"/"from")
       -> PAUSE: stage_reached="needs_clarification" (no decoding)
  │
  ▼  7. ConstrainedSchemaDecoder (beam_width=5) + Re-hydration + SQLValidator
     • Generates SQL, restores <NUM_i>/<STR_i>, validates read-only AST & schema
  │
  ▼  8. PendingReviewQueue (FastAPI POST /api/generate -> pending_review.json, gitignored)
     • Writes only in the route layer when stage_reached is "execution_pending" or "validation"
     • Records applied non-skipped user clarifications (not run by scripts/run_inference.py)
  │
  ▼  9. Gated MySQL Execution (separate POST /api/execute call -> src/database/executor.py)
     • Executes as read-only user (nl2sql_exec) and returns structured records
```

---

## 3. API & Frontend Clarification Summary

- **`POST /api/generate` (`src/api/schemas.py`, `src/api/routes.py`):**
  - Optional request fields: `enable_clarification` (default `true`), `clarification_resolutions` (`[{ phrase, operator, skip }]`). Invalid phrases or operators return HTTP `400` / `422`.
  - Response `stage_reached` values: `"execution_pending"`, `"validation"`, `"rejected"`, `"needs_clarification"`, `"error"`.
  - Additional response fields: `clarification` (`message` + `candidates` with `phrase`, `slot_token`, `display_value`, `token_positions`, `options`), `applied_rewrites` (`source`: `"phrasebook"` or `"user_clarification"`), `slot_map`, and `masked_question`.
  - When `stage_reached="needs_clarification"`, `generated_sql` is `null`, `can_execute` is `false`, and `error` is `null`.
- **Frontend (`frontend/src/components/ClarificationCard.tsx`, `frontend/src/App.tsx`):**
  - Single-candidate prompts submit immediately on operator click or `"Not a comparison — run anyway"` (`skip: true`). Multi-candidate prompts track selections per phrase and enable `"Apply & Run Query"` once every candidate is chosen.
  - Includes `"Cancel / Edit question"` (refocusing the input), disables buttons during retries, clears stale clarification state on new questions, auto-executes valid resolved SQL into `ResultsTable`, and displays a compact `applied_rewrites` strip when rewrites occurred.

---

## 4. Technology Stack

- **Backend / Machine Learning:** Python 3.11+, PyTorch `>=2.0`, SQLGlot `>=23.0`, FastAPI `>=0.110`, Uvicorn `>=0.28`, Pydantic `>=2.0`, PyMySQL `>=1.1`, Cryptography `>=41.0`.
- **Frontend:** React 18, TypeScript 5.7, Vite 6, Vitest 3 (`@testing-library/react`, `jsdom`).
- **Database:** MySQL 8.0+ (`nl2sql_student_db`).

---

## 5. Repository Structure

```text
├── README.md                                  # Project overview and system documentation
├── requirements.txt                           # Python dependencies
├── run_server.py                              # FastAPI backend entrypoint script
├── nl2sql_student_db.sql                      # MySQL schema and seed data
├── .env.example                               # Backend & MySQL configuration template
├── .gitignore                                 # Git exclusion rules (ignores pending_review.json)
├── docs/
│   └── PHRASEBOOK_PLAYBOOK.md                 # Operations, CLI, and retraining/retirement playbook
├── src/                                       # Core application & ML packages
│   ├── api/                                   # FastAPI app, route handlers, Pydantic schemas
│   ├── data/                                  # Tokenizer, vocabulary, slot filling, hygiene gate,
│   │   ├── phrasebook.py                      #   capped ComparisonPhrasebook & AppliedRewrite
│   │   ├── clarification.py                   #   <UNK> comparison detector & ad-hoc resolver
│   │   └── pending_review.py                  #   thread-safe PendingReviewQueue
│   ├── database/                              # MySQL connection, schema inspector, read-only executor
│   ├── evaluation/                            # ASTComparator & ExecutionComparator
│   ├── inference/                             # NL2SQLInferencePipeline & ConstrainedSchemaDecoder
│   ├── models/                                # Encoder, BahdanauAttention, Decoder, Seq2Seq
│   ├── pipeline/                              # NL2SQLPipeline orchestrator
│   ├── training/                              # Trainer with EM checkpoint selection and early stopping
│   └── validation/                            # SQLValidator, QueryScopeGate, ValidationResult
├── scripts/                                   # Core CLI tools
│   ├── eval_comparison_phrasing.py            # Frozen 50-question comparison-phrasing evaluator
│   ├── manage_phrasebook.py                   # Phrasebook review/promote/toggle CLI
│   ├── generate_dataset.py                    # Dataset generator & catalog builder
│   ├── phase3_catalog.py                      # Multi-population template catalog
│   ├── run_benchmark.py                       # Benchmark evaluation harness
│   ├── run_inference.py                       # Standalone inference CLI
│   ├── train.py                               # Model training CLI
│   ├── validate_candidate_dataset.py          # Candidate dataset & live DB verification
│   ├── validate_dataset.py                    # Dataset split & AST integrity verification
│   ├── verify_execution.py                    # End-to-end pipeline verification CLI
│   └── verify_mysql.py                        # MySQL connectivity & schema inspector CLI
├── tests/                                     # Backend unit & integration tests (incl. phrasebook/clarification)
│   ├── test_clarification.py                  # Detector, resolver, queue, CLI, and API clarification tests
│   └── test_phrasebook.py                     # Active phrasebook safety, guard, and cap tests
├── frontend/                                  # React + TypeScript + Vite frontend
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── components/ClarificationCard.tsx   # Accessible clarification prompt component
│       └── __tests__/ClarificationCard.test.tsx
├── data/                                      # Dataset splits, phrasebook, and frozen benchmarks
│   ├── benchmark_eval.jsonl                   # Independent frozen benchmark (80 queries)
│   ├── test.jsonl                             # Held-out test split (45 queries)
│   ├── train.jsonl                            # Baseline training split (210 queries)
│   ├── validation.jsonl                       # Held-out validation split (45 queries)
│   ├── benchmarks/                            # Frozen comparison-phrasing eval & saved snapshots
│   ├── candidates/                            # Phase 3 train/val/test splits, manifest & Phase 2 clean artifacts
│   └── phrasebook/
│       └── active_phrasebook.json             # Curated active rules (45 entries: 42 enabled, 3 disabled)
└── checkpoints/                               # Model checkpoints & metrics
    └── candidates/
        ├── phase3_best.pt                     # Phase 3 model (2-layer BiGRU, slot filling)
        ├── phase3_eval_metrics.json           # Phase 3 evaluation metrics artifact
        └── phase2_clean_best.pt               # Phase 2 baseline model
```

---

## 6. Prerequisites & Setup

### 1. Python Environment
```bash
pip install -r requirements.txt
```

### 2. MySQL Database Setup
1. Load [`nl2sql_student_db.sql`](nl2sql_student_db.sql) into MySQL 8.0+:
   - `students(student_id, name, age, department, cgpa)` (20 rows)
   - `courses(course_id, course_name, credits)` (8 rows)
   - `enrollments(enrollment_id, student_id, course_id, semester, marks)` (49 rows)

2. Create a dedicated read-only execution account (`SQLExecutor` strictly forbids `root`):
   ```sql
   CREATE USER 'nl2sql_exec'@'localhost' IDENTIFIED BY '<strong_password>';
   GRANT SELECT ON nl2sql_student_db.* TO 'nl2sql_exec'@'localhost';
   FLUSH PRIVILEGES;
   ```

3. Create `.env` from `.env.example` and set database credentials:
   ```env
   MYSQL_HOST=localhost
   MYSQL_PORT=3306
   MYSQL_USER=root
   MYSQL_PASSWORD=your_root_password
   MYSQL_DATABASE=nl2sql_student_db

   MYSQL_EXEC_USER=nl2sql_exec
   MYSQL_EXEC_PASSWORD=your_exec_password
   ```

4. Verify database connectivity:
   ```bash
   python scripts/verify_mysql.py --inspect-schema
   python scripts/verify_execution.py --approve
   ```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run build
```

---

## 7. Running the Application

### Start Backend API Server
```bash
python run_server.py --host 127.0.0.1 --port 8000
```
- API Docs (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

### Start Frontend Studio
```bash
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173`.

---

## 8. Model Checkpoints & Evaluation Results

All checkpoints are self-contained with embedded vocabulary, model hyperparameters, and architecture configuration.

### Performance Summary (Clean Retrained `phase3_best.pt`)

Evaluated on live MySQL 8.0 (`nl2sql_student_db`) with `decoding_mode="schema_aware"`, `beam_width=5`, and `length_penalty_alpha=0.6`.

| Split / Benchmark | Total Queries | Execution Accuracy | Exact Match (EM) | SQL Syntax Validity | Schema Compatibility |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean Phase 3 Test (`phase3_test.jsonl`)** | 300 | **60.67%** (182/300) | **57.67%** (173/300) | **100.0%** | **100.0%** |
| **20-Sample Diagnostic Probe (`T1-1..T4-5`)** | 20 | **80.00%** (16/20) | **65.00%** (13/20) | **100.0%** | **100.0%** |
| **Legacy Test (`data/test.jsonl`)** | 45 | **33.33%** (15/45) | **31.11%** (14/45) | **100.0%** | **100.0%** |
| **Legacy Benchmark (`data/benchmark_eval.jsonl`)** | 80 | **15.00%** (12/80) | **15.00%** (12/80) | **100.0%** | **100.0%** |

- **Clean `phase3_test.jsonl` Per-Population Execution Accuracy:**
  - Aggregations & Grouping: **76.67%** EX (46/60)
  - Single-Table Filters & Projections: **71.67%** EX (43/60)
  - Multi-Table FK Joins: **54.17%** EX (65/120)
  - Ordering / Top-K / Superlatives: **46.67%** EX (28/60)
- **Safety & Validity (all 445 evaluated queries):** **0** syntax errors, **0** schema hallucinations, **0** literal mismatches.
- **Vocabulary & Dataset Hygiene:** `src_vocab = 319`, `tgt_vocab = 71`; `DatasetHygieneGate` enforced with **0** violations across all **2,400** Phase 3 records (`1,800` train / `300` val / `300` test).

### Comparison Phrasing & Phrasebook Benchmark (`N=50`, Live MySQL 8.0.43)

Evaluated with `scripts/eval_comparison_phrasing.py` (`beam_width=5`, `max_length=60`, `enable_clarification=False` for raw scoring). See [`docs/PHRASEBOOK_PLAYBOOK.md`](docs/PHRASEBOOK_PLAYBOOK.md) for full operational details.

| Run | Control EM / Op | Synonyms EM / Op | UNK Cand EM / Op (`UNK>0`) | Traps EM / Op | Overall EM | Overall Exec | Overall OpMatch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`comparison_phrasing_baseline.json`) | `4/10` / `10/10` | `6/20` / `16/20` | `1/10` / `4/10` (`9`) | `5/10` / `10/10` | `16/50` (32.0%) | `16/50` (32.0%) | `40/50` (80.0%) |
| **Tuned ON (`comparison_phrasing_phase2_tuned.json`)** | `4/10` / `10/10` | **`6/20` / `20/20`** | `1/10` / `4/10` (`9`) | `5/10` / `10/10` | **`16/50` (32.0%)** | **`16/50` (32.0%)** | **`44/50` (88.0%)** |

- **`phase3_test.jsonl` (N=300) tuned regression check** (recorded in `docs/PHRASEBOOK_PLAYBOOK.md`): `EM 173/300 (57.7%)`, `EX 182/300 (60.7%)`, `OpMatch 280/300 (93.3%)` — 56/300 rewritten, **`+0/-0`** across all metrics.
- Note: `OpMatch` measures comparison-operator accuracy only; overall `EM`/`Exec` on the 50-question benchmark remains `16/50` due to `SELECT` projection mismatches (e.g., `COUNT(*)` or explicit columns vs `SELECT *`).

---

## 9. CLI Commands & Workflows

### Standalone Inference
```bash
python scripts/run_inference.py \
  --checkpoint checkpoints/candidates/phase3_best.pt \
  --question "Show all students with CGPA above 8.5 ordered by CGPA descending"
```

### Benchmark Evaluation
```bash
python scripts/run_benchmark.py \
  --checkpoint checkpoints/candidates/phase3_best.pt \
  --benchmark-file data/benchmark_eval.jsonl

# Frozen comparison-phrasing benchmark (OFF vs ON)
python scripts/eval_comparison_phrasing.py --no-phrasebook --output data/benchmarks/eval_off.json
python scripts/eval_comparison_phrasing.py --output data/benchmarks/eval_on.json
```

### Phrasebook Operations (`scripts/manage_phrasebook.py`)
`data/phrasebook/pending_review.json` is gitignored so user-submitted sample queries stay out of Git. Full workflow and retraining/retirement steps are documented in [`docs/PHRASEBOOK_PLAYBOOK.md`](docs/PHRASEBOOK_PLAYBOOK.md).

```bash
python scripts/manage_phrasebook.py list
python scripts/manage_phrasebook.py stats
python scripts/manage_phrasebook.py approve --phrase "upwards of" --operator ">="
python scripts/manage_phrasebook.py reject  --phrase "upwards of" --operator ">"
python scripts/manage_phrasebook.py disable --phrase "at least"
python scripts/manage_phrasebook.py enable  --phrase "at least"
```

### Model Training
```bash
python scripts/train.py \
  --train_file data/candidates/phase3_train.jsonl \
  --val_file data/candidates/phase3_val.jsonl \
  --num_layers 2 \
  --bidirectional \
  --dropout 0.35 \
  --use_slot_filling \
  --teacher_forcing_ratio 1.0 \
  --teacher_forcing_end 0.5 \
  --epochs 60 \
  --early_stopping_patience 18 \
  --batch_size 16
```

### Full Automated Test Verification
Verified counts recorded in [`docs/PHRASEBOOK_PLAYBOOK.md`](docs/PHRASEBOOK_PLAYBOOK.md):

```bash
# Backend test suite (100 tests passing)
python -m unittest discover -s tests -v

# Frontend TypeScript check, test suite (46 tests passing), and production build
cd frontend
npx tsc --noEmit
npm test
npm run build
```
