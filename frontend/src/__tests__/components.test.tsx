import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { Header } from '../components/Header/Header';
import { SchemaExplorer } from '../components/SchemaExplorer/SchemaExplorer';
import { QueryInput } from '../components/QueryInput/QueryInput';
import { SQLPreview } from '../components/SQLPreview/SQLPreview';
import { ResultsTable } from '../components/ResultsTable/ResultsTable';
import { ExecuteResponse, GenerateResponse, HealthResponse, SchemaResponse } from '../types/api';

describe('Individual Component Unit Tests', () => {
  // ==========================================================================
  // Header Tests
  // ==========================================================================
  describe('Header Component', () => {
    const mockHealth: HealthResponse = {
      status: 'healthy',
      model: { loaded: true, checkpoint: 'checkpoints/candidates/phase2_clean_best.pt', source_vocab_size: 290, target_vocab_size: 96, device: 'cuda' },
      database: { connected: true, database: 'test_db', host: 'localhost', port: 3306, exec_user: 'nl2sql_exec', mysql_version: '8.0', error: null },
    };

    it('renders title, model device, and database name', () => {
      render(<Header health={mockHealth} isLoading={false} onRefresh={vi.fn()} />);
      expect(screen.getByText('NL2SQL Studio')).toBeInTheDocument();
      expect(screen.getByText('Model Ready (cuda)')).toBeInTheDocument();
      expect(screen.getByText('MySQL Connected (test_db)')).toBeInTheDocument();
      expect(screen.queryByText(/milestone 5/i)).not.toBeInTheDocument();
    });

    it('triggers refresh callback on button click', () => {
      const onRefresh = vi.fn();
      render(<Header health={mockHealth} isLoading={false} onRefresh={onRefresh} />);
      fireEvent.click(screen.getByText('Refresh'));
      expect(onRefresh).toHaveBeenCalledOnce();
    });

    it('triggers sidebar toggle callback when button clicked', () => {
      const onToggle = vi.fn();
      render(<Header health={mockHealth} isLoading={false} onRefresh={vi.fn()} onToggleSidebar={onToggle} isSidebarOpen={true} />);
      fireEvent.click(screen.getByLabelText('Toggle Schema Explorer'));
      expect(onToggle).toHaveBeenCalledOnce();
    });
  });

  // ==========================================================================
  // SchemaExplorer Tests
  // ==========================================================================
  describe('SchemaExplorer Component', () => {
    const mockSchema: SchemaResponse = {
      database_name: 'test_db',
      canonical_schema: 'users(id, email) | enrollments(student_id, course_id)',
      table_count: 2,
      foreign_key_count: 1,
      tables: {
        users: {
          table_name: 'users',
          columns: [
            { name: 'id', data_type: 'int', column_type: 'int', is_nullable: false, is_primary_key: true, column_default: null, extra: null },
            { name: 'email', data_type: 'varchar', column_type: 'varchar(255)', is_nullable: false, is_primary_key: false, column_default: null, extra: null },
          ],
          primary_keys: ['id'],
          foreign_keys: [],
        },
        enrollments: {
          table_name: 'enrollments',
          columns: [
            { name: 'student_id', data_type: 'int', column_type: 'int', is_nullable: false, is_primary_key: true, column_default: null, extra: null },
            { name: 'course_id', data_type: 'int', column_type: 'int', is_nullable: false, is_primary_key: false, column_default: null, extra: null },
          ],
          primary_keys: ['student_id'],
          foreign_keys: [
            {
              constraint_name: 'fk_student',
              column_name: 'student_id',
              referenced_table: 'students',
              referenced_column: 'student_id',
              update_rule: null,
              delete_rule: null,
            },
          ],
        },
      },
    };

    it('renders loading spinner when isLoading=true', () => {
      render(<SchemaExplorer schema={null} isLoading={true} error={null} onRetry={vi.fn()} />);
      expect(screen.getByText('Inspecting database schema...')).toBeInTheDocument();
    });

    it('renders error state with retry button', () => {
      const onRetry = vi.fn();
      render(<SchemaExplorer schema={null} isLoading={false} error="Connection timeout" onRetry={onRetry} />);
      expect(screen.getByText('Schema Inspection Failed')).toBeInTheDocument();
      expect(screen.getByText('Connection timeout')).toBeInTheDocument();
      fireEvent.click(screen.getByText('🔄 Retry Inspection'));
      expect(onRetry).toHaveBeenCalledOnce();
    });

    it('renders tables expanded by default with column names and PK badges', () => {
      render(<SchemaExplorer schema={mockSchema} isLoading={false} error={null} onRetry={vi.fn()} />);
      expect(screen.getByText('users')).toBeInTheDocument();
      expect(screen.getByText('email')).toBeInTheDocument();
      expect(screen.getByText('enrollments')).toBeInTheDocument();
      expect(screen.getAllByText('PK').length).toBeGreaterThan(0);
    });

    it('collapses and expands table columns on header click', () => {
      render(<SchemaExplorer schema={mockSchema} isLoading={false} error={null} onRetry={vi.fn()} />);
      expect(screen.getByText('email')).toBeInTheDocument();

      // Click to collapse
      fireEvent.click(screen.getByText('users'));
      expect(screen.queryByText('email')).not.toBeInTheDocument();

      // Click to expand
      fireEvent.click(screen.getByText('users'));
      expect(screen.getByText('email')).toBeInTheDocument();
    });

    it('filters tables and columns using the search input', () => {
      render(<SchemaExplorer schema={mockSchema} isLoading={false} error={null} onRetry={vi.fn()} />);
      const searchInput = screen.getByPlaceholderText('Search tables or columns');
      fireEvent.change(searchInput, { target: { value: 'email' } });

      expect(screen.getByText('users')).toBeInTheDocument();
      expect(screen.queryByText('enrollments')).not.toBeInTheDocument();
    });

    it('shows empty filter message when search does not match any table or column', () => {
      render(<SchemaExplorer schema={mockSchema} isLoading={false} error={null} onRetry={vi.fn()} />);
      const searchInput = screen.getByPlaceholderText('Search tables or columns');
      fireEvent.change(searchInput, { target: { value: 'nonexistent_xyz' } });

      expect(screen.getByText('No matching tables or columns')).toBeInTheDocument();
    });

    it('does NOT render any foreign key section', () => {
      render(<SchemaExplorer schema={mockSchema} isLoading={false} error={null} onRetry={vi.fn()} />);
      expect(screen.queryByText(/foreign key/i)).not.toBeInTheDocument();
    });
  });

  // ==========================================================================
  // QueryInput Tests
  // ==========================================================================
  describe('QueryInput Component', () => {
    it('renders header, subtext, and single Ask Database button', () => {
      render(<QueryInput onGenerate={vi.fn()} isLoading={false} />);
      expect(screen.getByText('Ask your database')).toBeInTheDocument();
      expect(screen.getByText('Type a question in plain English. No SQL needed.')).toBeInTheDocument();
      expect(screen.getByTestId('generate-button')).toHaveTextContent('Ask Database');
      expect(screen.queryByText('Generate SQL')).not.toBeInTheDocument();
      expect(screen.queryByText('Run Query on MySQL')).not.toBeInTheDocument();
    });

    it('submits valid input when form is submitted', () => {
      const onGenerate = vi.fn();
      render(<QueryInput onGenerate={onGenerate} isLoading={false} />);
      const input = screen.getByTestId('question-input');
      fireEvent.change(input, { target: { value: 'Show students' } });
      fireEvent.click(screen.getByTestId('generate-button'));
      expect(onGenerate).toHaveBeenCalledWith('Show students');
    });

    it('renders exactly 4 sample question chips', () => {
      render(<QueryInput onGenerate={vi.fn()} isLoading={false} />);
      const chips = screen.getAllByRole('button').filter(btn => btn.classList.contains('sample-chip'));
      expect(chips).toHaveLength(4);
      expect(screen.getByText('Show all students in Computer Science')).toBeInTheDocument();
      expect(screen.getByText('What is the average marks across all enrollments?')).toBeInTheDocument();
      expect(screen.getByText('List the courses student 101 is enrolled in')).toBeInTheDocument();
      expect(screen.getByText('Show instructors teaching student 101')).toBeInTheDocument();
    });

    it('clicking an example chip populates input and triggers submission', () => {
      const onGenerate = vi.fn();
      render(<QueryInput onGenerate={onGenerate} isLoading={false} />);
      fireEvent.click(screen.getByText('Show all students in Computer Science'));
      expect(onGenerate).toHaveBeenCalledWith('Show all students in Computer Science');
    });

    it('disables input and button when isLoading=true', () => {
      render(<QueryInput onGenerate={vi.fn()} isLoading={true} />);
      expect(screen.getByTestId('question-input')).toBeDisabled();
      expect(screen.getByTestId('generate-button')).toBeDisabled();
      expect(screen.getByText('Finding your answer...')).toBeInTheDocument();
    });
  });

  // ==========================================================================
  // SQLPreview Tests
  // ==========================================================================
  describe('SQLPreview Component', () => {
    const mockValidGen: GenerateResponse = {
      question: 'List courses with credits > 4',
      schema: 'courses(id, name, credits)',
      generated_sql: 'SELECT * FROM courses WHERE credits > 4',
      validation: {
        is_valid: true,
        is_syntax_valid: true,
        is_permitted_read_only: true,
        is_schema_compatible: true,
        is_in_supported_scope: true,
        is_in_model_scope: true,
        normalized_sql: 'SELECT * FROM courses WHERE credits > 4',
        raw_sql: 'SELECT * FROM courses WHERE credits > 4',
        errors: [],
        warnings: [],
        ast_details: { statement_type: 'SELECT', tables: ['courses'] },
      },
      stage_reached: 'execution_pending',
      can_execute: true,
      error: null,
    };

    it('renders accordion collapsed by default with View Generated SQL title', () => {
      render(<SQLPreview generation={mockValidGen} onExecute={vi.fn()} isExecuting={false} />);
      const toggle = screen.getByRole('button', { name: /view generated sql/i });
      expect(toggle).toBeInTheDocument();
      expect(toggle).toHaveAttribute('aria-expanded', 'false');
      // SQL code container should not be visible when collapsed
      expect(screen.queryByTestId('generated-sql-code')).not.toBeInTheDocument();
    });

    it('expands on click and displays highlighted SQL code', () => {
      render(<SQLPreview generation={mockValidGen} onExecute={vi.fn()} isExecuting={false} />);
      const toggle = screen.getByRole('button', { name: /view generated sql/i });
      fireEvent.click(toggle);

      expect(toggle).toHaveAttribute('aria-expanded', 'true');
      expect(screen.getByTestId('generated-sql-code')).toBeInTheDocument();
      expect(screen.getByTestId('generated-sql-code')).toHaveTextContent('SELECT * FROM courses WHERE credits > 4');
    });

    it('does not render stepper or green AST pills', () => {
      render(<SQLPreview generation={mockValidGen} onExecute={vi.fn()} isExecuting={false} />);
      fireEvent.click(screen.getByRole('button', { name: /view generated sql/i }));

      expect(screen.queryByText(/syntax valid/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/read only/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/schema compatible/i)).not.toBeInTheDocument();
    });

    it('allows toggling SQL edit mode and running custom SQL', () => {
      const onExecute = vi.fn();
      render(<SQLPreview generation={mockValidGen} onExecute={onExecute} isExecuting={false} />);
      fireEvent.click(screen.getByRole('button', { name: /view generated sql/i }));

      const editBtn = screen.getByText('✏️ Edit SQL');
      fireEvent.click(editBtn);

      const textarea = screen.getByLabelText('Editable SQL Query');
      fireEvent.change(textarea, { target: { value: 'SELECT * FROM courses LIMIT 5' } });

      const runBtn = screen.getByTestId('execute-sql-button');
      fireEvent.click(runBtn);
      expect(onExecute).toHaveBeenCalledWith('SELECT * FROM courses LIMIT 5', 50);
    });
  });

  // ==========================================================================
  // ResultsTable Tests
  // ==========================================================================
  describe('ResultsTable Component', () => {
    it('renders Results heading, row count badge, dynamic headers, and rows', () => {
      const mockResult: ExecuteResponse = {
        success: true,
        executed_sql: 'SELECT name, age FROM students',
        columns: ['name', 'age'],
        rows: [
          { name: 'Aarav', age: 20 },
          { name: 'Unknown', age: null },
        ],
        row_count: 2,
        execution_time_ms: 1.84,
        is_truncated: false,
        warning: null,
        error: null,
      };

      render(<ResultsTable result={mockResult} />);
      expect(screen.getByText('Results')).toBeInTheDocument();
      expect(screen.getByText('2 rows')).toBeInTheDocument();
      expect(screen.getByText('Aarav')).toBeInTheDocument();
      expect(screen.getByText('20')).toBeInTheDocument();
      expect(screen.getByText('NULL')).toBeInTheDocument();
    });

    it('renders Download CSV button when rows are present', () => {
      const mockResult: ExecuteResponse = {
        success: true,
        executed_sql: 'SELECT name FROM students',
        columns: ['name'],
        rows: [{ name: 'Aarav' }],
        row_count: 1,
        execution_time_ms: 1.5,
        is_truncated: false,
        warning: null,
        error: null,
      };
      render(<ResultsTable result={mockResult} />);
      expect(screen.getByText('Download CSV')).toBeInTheDocument();
    });

    it('renders empty result state when rows is empty', () => {
      const mockEmpty: ExecuteResponse = {
        success: true,
        executed_sql: 'SELECT name FROM students WHERE age > 100',
        columns: ['name'],
        rows: [],
        row_count: 0,
        execution_time_ms: 0.8,
        is_truncated: false,
        warning: null,
        error: null,
      };
      render(<ResultsTable result={mockEmpty} />);
      expect(screen.getByText('No matching records found. Try rephrasing your question.')).toBeInTheDocument();
    });

    it('renders truncation alert when is_truncated=true', () => {
      const mockTruncated: ExecuteResponse = {
        success: true,
        executed_sql: 'SELECT * FROM students',
        columns: ['name'],
        rows: [{ name: 'Aarav' }],
        row_count: 1,
        execution_time_ms: 2.0,
        is_truncated: true,
        warning: 'Query returned more than 1 rows. Truncated to 1.',
        error: null,
      };

      render(<ResultsTable result={mockTruncated} />);
      expect(screen.getByTestId('truncation-warning-banner')).toHaveTextContent('Truncated to 1.');
    });

    it('renders execution error banner on database failure', () => {
      const mockFailed: ExecuteResponse = {
        success: false,
        executed_sql: 'SELECT * FROM students',
        columns: [],
        rows: [],
        row_count: 0,
        execution_time_ms: 0.5,
        is_truncated: false,
        warning: null,
        error: 'Table nl2sql_student_db.students does not exist',
      };

      render(<ResultsTable result={mockFailed} />);
      expect(screen.getByTestId('execution-error-banner')).toHaveTextContent('Table nl2sql_student_db.students does not exist');
    });
  });
});
