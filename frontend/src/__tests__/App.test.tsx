import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import App from '../App';
import * as api from '../services/api';
import {
  ExecuteResponse,
  GenerateResponse,
  HealthResponse,
  SchemaResponse,
} from '../types/api';

vi.mock('../services/api');

const mockHealthData: HealthResponse = {
  status: 'healthy',
  model: {
    loaded: true,
    checkpoint: 'checkpoints/candidates/phase2_clean_best.pt',
    source_vocab_size: 290,
    target_vocab_size: 96,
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

const mockSchemaData: SchemaResponse = {
  database_name: 'nl2sql_student_db',
  canonical_schema: 'students(student_id, name, age, department, cgpa) | courses(course_id, course_name, credits) | enrollments(enrollment_id, student_id, course_id, marks)',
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
          name: 'name',
          data_type: 'varchar',
          column_type: 'varchar(100)',
          is_nullable: false,
          is_primary_key: false,
          column_default: null,
          extra: null,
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
    courses: {
      table_name: 'courses',
      columns: [
        {
          name: 'course_id',
          data_type: 'int',
          column_type: 'int',
          is_nullable: false,
          is_primary_key: true,
          column_default: null,
          extra: null,
        },
        {
          name: 'course_name',
          data_type: 'varchar',
          column_type: 'varchar(100)',
          is_nullable: false,
          is_primary_key: false,
          column_default: null,
          extra: null,
        },
      ],
      primary_keys: ['course_id'],
      foreign_keys: [],
    },
    enrollments: {
      table_name: 'enrollments',
      columns: [
        {
          name: 'enrollment_id',
          data_type: 'int',
          column_type: 'int',
          is_nullable: false,
          is_primary_key: true,
          column_default: null,
          extra: null,
        },
      ],
      primary_keys: ['enrollment_id'],
      foreign_keys: [],
    },
  },
};

const mockGenerateSuccess: GenerateResponse = {
  question: 'Show all students with CGPA above 8.5',
  schema: 'students(student_id, name, age, department, cgpa)',
  generated_sql: 'SELECT name, cgpa FROM students WHERE cgpa > 8.5',
  validation: {
    is_valid: true,
    is_syntax_valid: true,
    is_permitted_read_only: true,
    is_schema_compatible: true,
    is_in_supported_scope: true,
    is_in_model_scope: true,
    normalized_sql: 'SELECT name, cgpa FROM students WHERE cgpa > 8.5',
    raw_sql: 'SELECT name, cgpa FROM students WHERE cgpa > 8.5',
    errors: [],
    warnings: [],
    ast_details: { statement_type: 'SELECT', tables: ['students'], columns: ['name', 'cgpa'] },
  },
  stage_reached: 'execution_pending',
  can_execute: true,
  error: null,
};

const mockGenerateOutOfScope: GenerateResponse = {
  question: 'Show all professors salary and bonuses',
  schema: 'students(student_id, name, age, department, cgpa)',
  generated_sql: '',
  validation: {
    is_valid: false,
    is_syntax_valid: false,
    is_permitted_read_only: false,
    is_schema_compatible: false,
    is_in_supported_scope: false,
    is_in_model_scope: false,
    normalized_sql: null,
    raw_sql: null,
    errors: ['Table professors does not exist in schema.'],
    warnings: [],
    ast_details: {},
  },
  stage_reached: 'scope_guard',
  rejection_code: 'OUT_OF_SCHEMA',
  rejection_reason: 'I can only answer questions about students, courses, and enrollments in this database.',
  can_execute: false,
  error: 'Question references entities outside the supported database schema.',
};

const mockGenerateInvalid: GenerateResponse = {
  question: 'Delete all student records',
  schema: 'students(student_id, name, age, department, cgpa)',
  generated_sql: 'DELETE FROM students',
  validation: {
    is_valid: false,
    is_syntax_valid: true,
    is_permitted_read_only: false,
    is_schema_compatible: true,
    is_in_supported_scope: false,
    is_in_model_scope: false,
    normalized_sql: 'DELETE FROM students',
    raw_sql: 'DELETE FROM students',
    errors: ['Forbidden statement type: expected SELECT, but got DELETE.'],
    warnings: [],
    ast_details: {},
  },
  stage_reached: 'validation',
  can_execute: false,
  error: 'Forbidden statement type: expected SELECT, but got DELETE.',
};

const mockExecuteSuccess: ExecuteResponse = {
  success: true,
  executed_sql: 'SELECT name, cgpa FROM students WHERE cgpa > 8.5',
  columns: ['name', 'cgpa'],
  rows: [
    { name: 'Aarav Sharma', cgpa: 8.92 },
    { name: 'Priya Patel', cgpa: 9.15 },
  ],
  row_count: 2,
  execution_time_ms: 2.15,
  is_truncated: false,
  warning: null,
  error: null,
};

const mockExecuteEmpty: ExecuteResponse = {
  success: true,
  executed_sql: 'SELECT name FROM students WHERE cgpa > 9.99',
  columns: ['name'],
  rows: [],
  row_count: 0,
  execution_time_ms: 1.05,
  is_truncated: false,
  warning: null,
  error: null,
};

describe('NL2SQL Frontend Full Integration Flow (Single-Step Experience)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.getHealth).mockResolvedValue(mockHealthData);
    vi.mocked(api.getSchema).mockResolvedValue(mockSchemaData);
  });

  it('1. Renders application header and initial status indicators', async () => {
    render(<App />);

    expect(screen.getByText('NL2SQL Studio')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('Model Ready (cpu)')).toBeInTheDocument();
      expect(screen.getByText('MySQL Connected (nl2sql_student_db)')).toBeInTheDocument();
    });
  });

  it('2. Fetches and renders database schema dynamically with all tables expanded', async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('students')).toBeInTheDocument();
      expect(screen.getByText('student_id')).toBeInTheDocument();
      expect(screen.getByText('courses')).toBeInTheDocument();
      expect(screen.getByText('enrollments')).toBeInTheDocument();
      expect(screen.getAllByText('PK').length).toBeGreaterThan(0);
    });
  });

  it('3. Displays error banner when schema inspection fails', async () => {
    vi.mocked(api.getSchema).mockRejectedValueOnce(new Error('Database offline'));
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('Schema Inspection Failed')).toBeInTheDocument();
      expect(screen.getByText('Database offline')).toBeInTheDocument();
    });
  });

  it('4. Rejects empty or whitespace question on form submit', async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input');
    fireEvent.change(input, { target: { value: '   ' } });

    const form = input.closest('form')!;
    fireEvent.submit(form);

    await waitFor(() => {
      expect(screen.getByTestId('input-validation-error')).toBeInTheDocument();
      expect(screen.getByText('Please enter a natural language question.')).toBeInTheDocument();
    });
  });

  it('5. Single-step question submission: calls generateSQL and executeSQL automatically in one step and renders results', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockGenerateSuccess);
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input');
    fireEvent.change(input, { target: { value: 'Show all students with CGPA above 8.5' } });

    const askBtn = screen.getByTestId('generate-button');
    expect(askBtn).toHaveTextContent('Ask Database');
    fireEvent.click(askBtn);

    await waitFor(() => {
      expect(api.generateSQL).toHaveBeenCalledOnce();
      expect(api.executeSQL).toHaveBeenCalledOnce();
      expect(screen.getByTestId('results-section')).toBeInTheDocument();
      expect(screen.getByText('Aarav Sharma')).toBeInTheDocument();
      expect(screen.getByText('Priya Patel')).toBeInTheDocument();
      expect(screen.getByText('2 rows')).toBeInTheDocument();
    });
  });

  it('6. View Generated SQL accordion is collapsed by default and expands on click', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockGenerateSuccess);
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input');
    fireEvent.change(input, { target: { value: 'Show all students with CGPA above 8.5' } });
    fireEvent.click(screen.getByTestId('generate-button'));

    await waitFor(() => {
      expect(screen.getByTestId('results-section')).toBeInTheDocument();
    });

    const accordionToggle = screen.getByRole('button', { name: /view generated sql/i });
    expect(accordionToggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByTestId('generated-sql-code')).not.toBeInTheDocument();

    // Click to expand
    fireEvent.click(accordionToggle);
    expect(accordionToggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByTestId('generated-sql-code')).toHaveTextContent(
      'SELECT name, cgpa FROM students WHERE cgpa > 8.5'
    );
  });

  it('7. Out-of-scope question shows friendly message listing 3 tables and does NOT call executeSQL', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockGenerateOutOfScope);
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input');
    fireEvent.change(input, { target: { value: 'Show all professors salary and bonuses' } });
    fireEvent.click(screen.getByTestId('generate-button'));

    await waitFor(() => {
      expect(api.generateSQL).toHaveBeenCalledOnce();
      expect(api.executeSQL).not.toHaveBeenCalled();
      expect(screen.getByTestId('out-of-scope-card')).toBeInTheDocument();
      expect(screen.getByText(/can't answer that from this database/i)).toBeInTheDocument();
      expect(screen.getByText(/students, courses, enrollments/i)).toBeInTheDocument();
    });
  });

  it('8. Invalid/unsafe query (e.g. DELETE) shows error banner and does NOT call executeSQL', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockGenerateInvalid);
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input');
    fireEvent.change(input, { target: { value: 'Delete all student records' } });
    fireEvent.click(screen.getByTestId('generate-button'));

    await waitFor(() => {
      expect(api.generateSQL).toHaveBeenCalledOnce();
      expect(api.executeSQL).not.toHaveBeenCalled();
      expect(screen.getByTestId('error-output-card')).toBeInTheDocument();
      expect(screen.getByText('Forbidden statement type: expected SELECT, but got DELETE.')).toBeInTheDocument();
    });
  });

  it('9. Clicking anything in the sidebar leaves the question input unchanged', async () => {
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input') as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: 'Initial text' } });
    expect(input.value).toBe('Initial text');

    // Click on a column name while table is expanded
    fireEvent.click(screen.getAllByText('student_id')[0]);
    expect(input.value).toBe('Initial text');

    // Click on a table header
    fireEvent.click(screen.getByText('students'));
    expect(input.value).toBe('Initial text');
  });

  it('10. The Foreign Key section is absent in the sidebar', async () => {
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());
    expect(screen.queryByText(/foreign key/i)).not.toBeInTheDocument();
  });

  it('11. Technical pipeline stepper, slot badges, and green pills are not in document', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockGenerateSuccess);
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteSuccess);
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input');
    fireEvent.change(input, { target: { value: 'Show all students with CGPA above 8.5' } });
    fireEvent.click(screen.getByTestId('generate-button'));

    await waitFor(() => {
      expect(screen.getByTestId('results-section')).toBeInTheDocument();
    });

    // Verify technical artifacts do not exist
    expect(screen.queryByText('Pipeline Progress')).not.toBeInTheDocument();
    expect(screen.queryByText('Slot Values')).not.toBeInTheDocument();
    expect(screen.queryByText('✓ Validated')).not.toBeInTheDocument();
  });

  it('12. Handles empty result set with clear informative message', async () => {
    vi.mocked(api.generateSQL).mockResolvedValueOnce(mockGenerateSuccess);
    vi.mocked(api.executeSQL).mockResolvedValueOnce(mockExecuteEmpty);
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const input = screen.getByTestId('question-input');
    fireEvent.change(input, { target: { value: 'Show all students with CGPA above 8.5' } });
    fireEvent.click(screen.getByTestId('generate-button'));

    await waitFor(() => {
      expect(screen.getByTestId('empty-results-state')).toBeInTheDocument();
      expect(screen.getByText('No matching records found. Try rephrasing your question.')).toBeInTheDocument();
    });
  });

  it('13. Sidebar can be toggled open and closed', async () => {
    render(<App />);

    await waitFor(() => expect(screen.getByText('students')).toBeInTheDocument());

    const toggleBtn = screen.getByLabelText('Toggle Schema Explorer');
    expect(screen.getByTestId('schema-explorer')).toBeInTheDocument();

    fireEvent.click(toggleBtn);
    expect(screen.queryByTestId('schema-explorer')).not.toBeInTheDocument();

    fireEvent.click(toggleBtn);
    expect(screen.getByTestId('schema-explorer')).toBeInTheDocument();
  });
});
