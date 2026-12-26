import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import App from '../App';
import * as api from '../services/api';
import {
  ClarificationCandidate,
  ExecuteResponse,
  GenerateResponse,
  HealthResponse,
  SchemaResponse,
} from '../types/api';

vi.mock('../services/api');

const mockHealth: HealthResponse = {
  status: 'healthy',
  model: {
    loaded: true,
    checkpoint: 'checkpoints/candidates/phase3_best.pt',
    source_vocab_size: 319,
    target_vocab_size: 71,
    device: 'cpu',
  },
  database: {
    connected: true,
    database: 'nl2sql_student_db',
    host: 'localhost',
    port: 3306,
    exec_user: 'nl2sql_exec',
    mysql_version: '8.0.43',
    error: null,
  },
};

const mockSchema: SchemaResponse = {
  database_name: 'nl2sql_student_db',
  canonical_schema:
    'students(student_id, name, age, department, cgpa) | courses(course_id, course_name, credits) | enrollments(enrollment_id, student_id, course_id, semester, marks)',
  table_count: 3,
  foreign_key_count: 2,
  tables: {
    students: {
      table_name: 'students',
      columns: [
        {
          name: 'student_id',
          data_type: 'int',
          column_type: 'int',
          is_nullable: false,
          is_primary_key: true,
          column_default: null,
          extra: 'auto_increment',
        },
        {
          name: 'cgpa',
          data_type: 'decimal',
          column_type: 'decimal(4,2)',
          is_nullable: true,
          is_primary_key: false,
          column_default: null,
          extra: null,
        },
      ],
      primary_keys: ['student_id'],
      foreign_keys: [],
    },
  },
};

const singleCandidate: ClarificationCandidate = {
  phrase: 'upwards of',
  slot_token: '<NUM_0>',
  display_value: '8.5',
  token_positions: [38, 39],
  options: [
    { operator: '>=', canonical: 'greater than or equal to', label: '8.5 or more (>=)' },
    { operator: '>', canonical: 'greater than', label: 'More than 8.5 (>)' },
    { operator: '<=', canonical: 'less than or equal to', label: '8.5 or less (<=)' },
    { operator: '<', canonical: 'less than', label: 'Less than 8.5 (<)' },
    { operator: '=', canonical: 'equal to', label: 'Exactly 8.5 (=)' },
    { operator: '!=', canonical: 'not equal to', label: 'Not equal to 8.5 (!=)' },
  ],
};

const secondCandidate: ClarificationCandidate = {
  phrase: 'shy of',
  slot_token: '<NUM_1>',
  display_value: '22',
  token_positions: [42, 43],
  options: [
    { operator: '>=', canonical: 'greater than or equal to', label: '22 or more (>=)' },
    { operator: '>', canonical: 'greater than', label: 'More than 22 (>)' },
    { operator: '<=', canonical: 'less than or equal to', label: '22 or less (<=)' },
    { operator: '<', canonical: 'less than', label: 'Less than 22 (<)' },
    { operator: '=', canonical: 'equal to', label: 'Exactly 22 (=)' },
    { operator: '!=', canonical: 'not equal to', label: 'Not equal to 22 (!=)' },
  ],
};

const baseInvalidValidation = {
  is_valid: false,
  is_syntax_valid: false,
  is_permitted_read_only: false,
  is_schema_compatible: true,
  is_in_supported_scope: true,
  is_in_model_scope: true,
  normalized_sql: null,
  raw_sql: '',
  errors: [],
  warnings: [],
  ast_details: { clarification_required: true },
};

const baseValidValidation = {
  is_valid: true,
  is_syntax_valid: true,
  is_permitted_read_only: true,
  is_schema_compatible: true,
  is_in_supported_scope: true,
  is_in_model_scope: true,
  normalized_sql: 'SELECT * FROM students WHERE cgpa >= 8.5',
  raw_sql: 'SELECT * FROM students WHERE cgpa >= 8.5',
  errors: [],
  warnings: [],
  ast_details: { statement_type: 'SELECT', tables: ['students'] },
};

const mockNeedsClarificationSingle: GenerateResponse = {
  question: 'Show students with cgpa upwards of 8.5',
  schema: mockSchema.canonical_schema,
  generated_sql: null,
  validation: baseInvalidValidation,
  stage_reached: 'needs_clarification',
  can_execute: false,
  clarification: {
    message: 'Please clarify the unknown comparison phrase(s) before generating SQL.',
    candidates: [singleCandidate],
  },
  applied_rewrites: [],
  slot_map: { '<NUM_0>': '8.5' },
  masked_question: 'Show students with cgpa upwards of <NUM_0>',
  error: null,
};

const mockNeedsClarificationMulti: GenerateResponse = {
  question: 'Show students with cgpa upwards of 8.5 and age shy of 22',
  schema: mockSchema.canonical_schema,
  generated_sql: null,
  validation: baseInvalidValidation,
  stage_reached: 'needs_clarification',
  can_execute: false,
  clarification: {
    message: 'Please clarify the unknown comparison phrase(s) before generating SQL.',
    candidates: [singleCandidate, secondCandidate],
  },
  applied_rewrites: [],
  slot_map: { '<NUM_0>': '8.5', '<NUM_1>': '22' },
  masked_question: 'Show students with cgpa upwards of <NUM_0> and age shy of <NUM_1>',
  error: null,
};

const mockResolvedSuccess: GenerateResponse = {
  question: 'Show students with cgpa upwards of 8.5',
  schema: mockSchema.canonical_schema,
  generated_sql: 'SELECT * FROM students WHERE cgpa >= 8.5',
  validation: baseValidValidation,
  stage_reached: 'execution_pending',
  can_execute: true,
  applied_rewrites: [
    {
      phrase: 'upwards of',
      matched_text: 'upwards of',
      canonical: 'greater than or equal to',
      operator: '>=',
      start: 24,
      end: 34,
      source: 'user_clarification',
    },
  ],
  slot_map: { '<NUM_0>': '8.5' },
  masked_question: 'Show students with cgpa upwards of <NUM_0>',
  error: null,
};

const mockExecuteSuccess: ExecuteResponse = {
  success: true,
  executed_sql: 'SELECT * FROM students WHERE cgpa >= 8.5',
  columns: ['name', 'cgpa'],
  rows: [{ name: 'Ananya Rao', cgpa: 9.1 }],
  row_count: 1,
  execution_time_ms: 1.8,
  is_truncated: false,
  warning: null,
  error: null,
};

const mockRejectedResponse: GenerateResponse = {
  question: 'Show employees with salary upwards of 500',
  schema: mockSchema.canonical_schema,
  generated_sql: null,
  validation: {
    ...baseInvalidValidation,
    is_schema_compatible: false,
    errors: ['Entity not found in schema.'],
    ast_details: { rejection_code: 'OUT_OF_SCHEMA' },
  },
  stage_reached: 'rejected',
  rejection_code: 'OUT_OF_SCHEMA',
  rejection_reason: 'Entity not found in schema.',
  can_execute: false,
  error: 'Entity not found in schema.',
};

async function submitQuestion(text: string) {
  const input = screen.getByTestId('question-input');
  fireEvent.change(input, { target: { value: text } });
  fireEvent.click(screen.getByTestId('generate-button'));
}

describe('Phase 4 ClarificationCard & App Integration', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.getHealth).mockResolvedValue(mockHealth);
    vi.mocked(api.getSchema).mockResolvedValue(mockSchema);
  });

  it('1. Single-candidate needs_clarification renders ClarificationCard (not error/rejection) with 6 options and escape hatch', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockNeedsClarificationSingle);
    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    await submitQuestion('Show students with cgpa upwards of 8.5');

    await waitFor(() => {
      expect(screen.getByTestId('clarification-card')).toBeInTheDocument();
    });
    expect(screen.queryByTestId('error-output-card')).not.toBeInTheDocument();
    expect(screen.queryByTestId('out-of-scope-card')).not.toBeInTheDocument();
    expect(
      screen.getByText("I'm not sure what you mean by 'upwards of' 8.5. Which did you mean?")
    ).toBeInTheDocument();

    for (const opt of singleCandidate.options) {
      expect(screen.getByRole('button', { name: opt.label })).toBeInTheDocument();
    }
    expect(screen.getByRole('button', { name: 'Not a comparison — run anyway' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Cancel / Edit question' })).toBeInTheDocument();
  });

  it('2. Clicking an option immediately re-runs with resolution, disables buttons while in flight, auto-executes, and displays queued-for-review strip', async () => {
    let resolveRetry!: (val: GenerateResponse) => void;
    const retryPromise = new Promise<GenerateResponse>((resolve) => {
      resolveRetry = resolve;
    });

    vi.mocked(api.generateSQL)
      .mockResolvedValueOnce(mockNeedsClarificationSingle)
      .mockReturnValueOnce(retryPromise);
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);

    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    await submitQuestion('Show students with cgpa upwards of 8.5');

    const gteBtn = await screen.findByRole('button', { name: '8.5 or more (>=)' });
    fireEvent.click(gteBtn);
    // Immediate double-click must be ignored
    fireEvent.click(gteBtn);

    expect(api.generateSQL).toHaveBeenCalledTimes(2);
    expect(api.generateSQL).toHaveBeenLastCalledWith({
      question: 'Show students with cgpa upwards of 8.5',
      schema: mockSchema.canonical_schema,
      clarification_resolutions: [{ phrase: 'upwards of', operator: '>=' }],
    });
    expect(gteBtn).toBeDisabled();
    expect(screen.getByTestId('clarification-loading')).toBeInTheDocument();

    resolveRetry(mockResolvedSuccess);

    await waitFor(() => {
      expect(screen.queryByTestId('clarification-card')).not.toBeInTheDocument();
      expect(screen.getByTestId('results-section')).toBeInTheDocument();
      expect(screen.getByText('Ananya Rao')).toBeInTheDocument();
    });
    expect(api.executeSQL).toHaveBeenCalledOnce();
    const strip = screen.getByTestId('applied-rewrites-strip');
    expect(strip).toHaveTextContent('Your clarification:');
    expect(strip).toHaveTextContent('upwards of');
    expect(strip).toHaveTextContent('greater than or equal to');
    expect(strip).toHaveTextContent('Applied for this query and queued for review');
  });

  it('3. Clicking "Not a comparison — run anyway" sends skip:true and completes cleanly', async () => {
    vi.mocked(api.generateSQL)
      .mockResolvedValueOnce(mockNeedsClarificationSingle)
      .mockResolvedValueOnce({
        ...mockResolvedSuccess,
        applied_rewrites: [],
      });
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);

    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    await submitQuestion('Show students with cgpa upwards of 8.5');

    const skipBtn = await screen.findByRole('button', { name: 'Not a comparison — run anyway' });
    fireEvent.click(skipBtn);

    await waitFor(() => {
      expect(screen.getByTestId('results-section')).toBeInTheDocument();
    });
    expect(api.generateSQL).toHaveBeenLastCalledWith({
      question: 'Show students with cgpa upwards of 8.5',
      schema: mockSchema.canonical_schema,
      clarification_resolutions: [{ phrase: 'upwards of', skip: true }],
    });
    expect(screen.queryByTestId('applied-rewrites-strip')).not.toBeInTheDocument();
  });

  it('4. Multi-candidate mode tracks per-candidate selections and submits both on Apply & Run Query', async () => {
    vi.mocked(api.generateSQL)
      .mockResolvedValueOnce(mockNeedsClarificationMulti)
      .mockResolvedValueOnce({
        ...mockResolvedSuccess,
        question: mockNeedsClarificationMulti.question,
      });
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);

    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    await submitQuestion(mockNeedsClarificationMulti.question);

    const applyBtn = await screen.findByTestId('clarification-apply-btn');
    expect(applyBtn).toBeDisabled();

    const firstBlock = screen.getByTestId('clarification-candidate-upwards of');
    const secondBlock = screen.getByTestId('clarification-candidate-shy of');

    const gteBtn = within(firstBlock).getByRole('button', { name: '8.5 or more (>=)' });
    fireEvent.click(gteBtn);
    expect(gteBtn).toHaveAttribute('aria-pressed', 'true');
    expect(applyBtn).toBeDisabled();

    const ltBtn = within(secondBlock).getByRole('button', { name: 'Less than 22 (<)' });
    fireEvent.click(ltBtn);
    expect(ltBtn).toHaveAttribute('aria-pressed', 'true');
    expect(applyBtn).toBeEnabled();

    fireEvent.click(applyBtn);

    await waitFor(() => {
      expect(screen.getByTestId('results-section')).toBeInTheDocument();
    });
    expect(api.generateSQL).toHaveBeenLastCalledWith({
      question: mockNeedsClarificationMulti.question,
      schema: mockSchema.canonical_schema,
      clarification_resolutions: [
        { phrase: 'upwards of', operator: '>=' },
        { phrase: 'shy of', operator: '<' },
      ],
    });
  });

  it('5. Submitting a new question clears stale clarification state and omits old resolutions', async () => {
    vi.mocked(api.generateSQL)
      .mockResolvedValueOnce(mockNeedsClarificationSingle)
      .mockResolvedValueOnce({
        ...mockResolvedSuccess,
        question: 'List all students',
        applied_rewrites: [],
      });
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);

    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    await submitQuestion('Show students with cgpa upwards of 8.5');
    await screen.findByTestId('clarification-card');

    await submitQuestion('List all students');

    await waitFor(() => {
      expect(screen.queryByTestId('clarification-card')).not.toBeInTheDocument();
      expect(screen.getByTestId('results-section')).toBeInTheDocument();
    });
    const lastCallArg = vi.mocked(api.generateSQL).mock.calls[1][0];
    expect(lastCallArg.question).toBe('List all students');
    expect(lastCallArg.clarification_resolutions).toBeUndefined();
  });

  it('6. stage_reached === rejected (OUT_OF_SCHEMA) shows out-of-scope card and NOT ClarificationCard', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockRejectedResponse);
    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    await submitQuestion('Show employees with salary upwards of 500');

    await waitFor(() => {
      expect(screen.getByTestId('out-of-scope-card')).toBeInTheDocument();
    });
    expect(screen.queryByTestId('clarification-card')).not.toBeInTheDocument();
  });

  it('7. Phrasebook applied_rewrites displays matched phrase strip; empty array displays nothing', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce({
      ...mockResolvedSuccess,
      applied_rewrites: [
        {
          phrase: 'no less than',
          matched_text: 'no less than',
          canonical: 'greater than or equal to',
          operator: '>=',
          start: 24,
          end: 36,
          source: 'phrasebook',
        },
      ],
    });
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);

    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    await submitQuestion('Show students with cgpa no less than 8.5');

    await waitFor(() => {
      const strip = screen.getByTestId('applied-rewrites-strip');
      expect(strip).toHaveTextContent('Matched phrase:');
      expect(strip).toHaveTextContent('no less than');
      expect(strip).toHaveTextContent('greater than or equal to');
      expect(strip).not.toHaveTextContent('queued for review');
    });
  });

  it('8. Retry returning error or rejected closes ClarificationCard and shows standard state', async () => {
    vi.mocked(api.generateSQL)
      .mockResolvedValueOnce(mockNeedsClarificationSingle)
      .mockRejectedValueOnce(new Error('Network failure'));

    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    await submitQuestion('Show students with cgpa upwards of 8.5');
    fireEvent.click(await screen.findByRole('button', { name: '8.5 or more (>=)' }));

    await waitFor(() => {
      expect(screen.queryByTestId('clarification-card')).not.toBeInTheDocument();
      expect(screen.getByTestId('error-output-card')).toBeInTheDocument();
      expect(screen.getByText('Network failure')).toBeInTheDocument();
    });
  });

  it('9. Cancel / Edit question dismisses ClarificationCard and focuses the textarea', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockNeedsClarificationSingle);
    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    await submitQuestion('Show students with cgpa upwards of 8.5');

    const cancelBtn = await screen.findByRole('button', { name: 'Cancel / Edit question' });
    fireEvent.click(cancelBtn);

    expect(screen.queryByTestId('clarification-card')).not.toBeInTheDocument();
    expect(screen.getByTestId('empty-output-card')).toBeInTheDocument();
    expect(screen.getByTestId('question-input')).toHaveFocus();
  });
});
