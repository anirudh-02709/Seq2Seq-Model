# NL2SQL Studio — Schema-Aware Seq2Seq System

An end-to-end Natural Language to SQL (NL2SQL) translation, safety validation, and sandboxed database execution system. It pairs a 2-layer Bidirectional GRU with Bahdanau Attention, symbolic comparison operator normalization, literal slot-filling, deterministic scope gating, schema-constrained beam search decoding, SQLGlot AST safety validation, least-privilege MySQL execution, a FastAPI backend, and an intuitive, modern React web interface.

---

## 1. Key Capabilities & Architecture

- **2-Layer BiGRU + Bahdanau Attention (`src/models/`):**
  - **Encoder:** 2-layer Bidirectional GRU (`embedding_dim=128`, `hidden_dim=256`, `dropout=0.35`) with dynamic sequence packing (`pack_padded_sequence` / `pad_packed_sequence`).
  - **Attention:** Bahdanau additive attention projecting concatenated bidirectional encoder representations into a context alignment vector.
  - **Decoder:** 2-layer GRU with attention-context concatenation and linear projection over target vocabulary.

- **Symbolic Comparison Operator Normalization (`src/data/tokenizer.py`):**
  - Normalizes symbolic comparison operators in user questions (`>=`, `<=`, `!=`, `<>`, `>`, `<`, `==`, `=`) into canonical English phrases (`"greater than or equal to"`, `"less than or equal to"`, `"not equal to"`, `"greater than"`, `"less than"`, `"equal to"`) present in `src_vocab`, while preserving quoted literals and bracketed special/slot tokens (`<SEP>`, `<NUM_0>`, `<STR_0>`) verbatim.

- **Literal Slot-Filling & Re-hydration (`src/data/slot_filling.py`):**
  - Deterministically extracts numeric and string literals into typed slot tokens (`<NUM_0>`..`<NUM_4>`, `<STR_0>`..`<STR_4>`), abstracting away out-of-vocabulary entities during translation.
  - Reversibly re-hydrates generated SQL with mapped literals prior to AST validation and database execution.

- **Deterministic Query Scope Gate (`src/validation/scope_gate.py`):**
  - Fails fast on out-of-domain questions before neural decoding begins.
  - Returns `OUT_OF_SCHEMA` for queries referencing unmodeled entities (e.g., instructors, salaries, attendance, fees, hostels) and `UNSUPPORTED_CONSTRUCT` for unsupported structures, providing clear user guidance.

- **Schema-Aware Constrained Decoding (`src/inference/constrained_decoder.py`):**
  - Beam search decoding (`beam_width=5`) enforcing table-column validity, preventing grammar violations and unreferenced column hallucinations.

- **Fail-Closed SQL Validation & Safety Gate (`src/validation/`):**
  - SQLGlot MySQL AST inspection enforcing read-only single-statement `SELECT` operations.
  - Forbids multi-statement queries, DML/DDL mutations (`INSERT`, `UPDATE`, `DELETE`, `DROP`), `INTO OUTFILE`, locking clauses, and session variables.

- **Audited, Least-Privilege MySQL Execution (`src/database/`):**
  - Requires both `ValidationResult.is_valid == True` and caller confirmation (`approved=True`).
  - Connects strictly through a non-root read-only user (`MYSQL_EXEC_USER`), enforces `SET SESSION TRANSACTION READ ONLY`, applies `MAX_EXECUTION_TIME` timeouts, and truncates row counts safely via `fetchmany(max_rows + 1)`.

- **Non-Technical Studio UI (`frontend/`):**
  - Single-step conversational query composer ("Ask Database"), schema explorer with auto-expanded table cards, and collapsible "View Generated SQL" accordion.

---

## 2. System Architecture

```text
Natural Language Question + Database Schema
  │
  ▼  1. Scope Gate (src/validation/scope_gate.py)
     • Rejects out-of-schema entities (instructors, salaries) with friendly explanation
  │
  ▼  2. Slot Extraction & Operator Normalization (src/data/slot_filling.py)
     • Normalizes symbolic operators (">=" -> "greater than or equal to")
     • Masks literals into typed tokens (<NUM_0>, <STR_0>)
  │
  ▼  3. Neural Seq2Seq Translation (src/models/ + src/inference/)
     • 2-layer BiGRU Encoder + Bahdanau Attention + 2-layer GRU Decoder
     • Constrained schema beam search decoding (beam_width=5)
  │
  ▼  4. Slot Re-hydration & AST Validation (src/validation/validator.py)
     • Replaces slot tokens with concrete literal values
     • SQLGlot MySQL AST parse + read-only safety + table/column verification
  │
  ▼  5. Gated Execution (src/database/executor.py)
     • Connects as dedicated read-only user (nl2sql_exec)
     • Executes read-only query and returns structured records
```

---

## 3. Technology Stack

- **Backend / Machine Learning:** Python 3.11+, PyTorch `>=2.0`, SQLGlot `>=23.0`, FastAPI `>=0.110`, Uvicorn `>=0.28`, Pydantic `>=2.0`, PyMySQL `>=1.1`, Cryptography `>=41.0`.
- **Frontend:** React 18, TypeScript 5.7, Vite 6, Vitest 3 (`@testing-library/react`, `jsdom`).
- **Database:** MySQL 8.0+ (`nl2sql_student_db`).

---

## 4. Repository Structure

```text
├── README.md                                  # Project overview and system documentation
├── requirements.txt                           # Python dependencies
├── run_server.py                              # FastAPI backend entrypoint script
├── nl2sql_student_db.sql                      # MySQL schema and seed data
├── .env.example                               # Backend & MySQL configuration template
├── .gitignore                                 # Git exclusion rules
├── src/                                       # Core application & ML packages
│   ├── api/                                   # FastAPI app, route handlers, Pydantic schemas
│   ├── data/                                  # Tokenizer, vocabulary, dataset collator, slot filling, hygiene gate
│   ├── database/                              # MySQL connection, schema inspector, read-only executor
│   ├── evaluation/                            # ASTComparator & ExecutionComparator
│   ├── inference/                             # NL2SQLInferencePipeline & ConstrainedSchemaDecoder
│   ├── models/                                # Encoder, BahdanauAttention, Decoder, Seq2Seq
│   ├── pipeline/                              # NL2SQLPipeline orchestrator
│   ├── training/                              # Trainer with EM checkpoint selection and early stopping
│   └── validation/                            # SQLValidator, QueryScopeGate, ValidationResult
├── scripts/                                   # Core CLI tools
│   ├── generate_dataset.py                    # Dataset generator & catalog builder
│   ├── phase3_catalog.py                      # Multi-population template catalog
│   ├── run_benchmark.py                       # Benchmark evaluation harness
│   ├── run_inference.py                       # Standalone inference CLI
│   ├── train.py                               # Model training CLI
│   ├── validate_candidate_dataset.py          # Candidate dataset & live DB verification
│   ├── validate_dataset.py                    # Dataset split & AST integrity verification
│   ├── verify_execution.py                    # End-to-end pipeline verification CLI
│   └── verify_mysql.py                        # MySQL connectivity & schema inspector CLI
├── tests/                                     # Comprehensive backend unit & integration tests
├── frontend/                                  # React + TypeScript + Vite frontend
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── src/                                   # Studio components, API client, styles, Vitest tests
├── data/                                      # Official dataset splits & candidate files
│   ├── benchmark_eval.jsonl                   # Independent frozen benchmark (80 queries)
│   ├── test.jsonl                             # Held-out test split (45 queries)
│   ├── train.jsonl                            # Baseline training split (210 queries)
│   ├── validation.jsonl                       # Held-out validation split (45 queries)
│   └── candidates/                            # Phase 3 training & validation datasets
└── checkpoints/                               # Model checkpoints & metrics
    └── candidates/
        ├── phase3_best.pt                     # Phase 3 model (2-layer BiGRU, slot filling)
        ├── phase3_eval_metrics.json           # Phase 3 evaluation metrics
        └── phase2_clean_best.pt               # Phase 2 baseline model
```

---

## 5. Prerequisites & Setup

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

## 6. Running the Application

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

## 7. Model Checkpoints & Evaluation Results

All checkpoints are self-contained with embedded vocabulary, model hyperparameters, and architecture configuration.

### Performance Summary (Clean Retrained `phase3_best.pt`)

Evaluated on live MySQL 8.0 (`nl2sql_student_db`) with `decoding_mode="schema_aware"`, `beam_width=5`, and `length_penalty_alpha=0.6` (see `DIAGNOSTIC_ACCURACY_REPORT_PHASE3.md` for the full paired comparison against the legacy tagged checkpoint).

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

---

## 8. CLI Commands & Workflows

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
```bash
# Run backend test suite (83 tests passing)
python -m unittest discover -s tests -v

# Run frontend test suite
npm --prefix frontend test

# Run frontend production build
npm --prefix frontend run build
```
