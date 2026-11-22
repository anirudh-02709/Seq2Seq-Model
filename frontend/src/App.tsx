import React, { useEffect, useState, useCallback, useRef } from 'react';
import { Header } from './components/Header/Header';
import { SchemaExplorer } from './components/SchemaExplorer/SchemaExplorer';
import { QueryInput } from './components/QueryInput/QueryInput';
import { SQLPreview } from './components/SQLPreview/SQLPreview';
import { ResultsTable } from './components/ResultsTable/ResultsTable';
import {
  ExecuteResponse,
  GenerateResponse,
  HealthResponse,
  SchemaResponse,
} from './types/api';
import { executeSQL, generateSQL, getHealth, getSchema } from './services/api';

type OutputStatus = 'EMPTY' | 'LOADING' | 'SUCCESS' | 'OUT_OF_SCOPE' | 'ERROR';

export const App: React.FC = () => {
  // Service health & schema state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isHealthLoading, setIsHealthLoading] = useState<boolean>(true);

  const [schema, setSchema] = useState<SchemaResponse | null>(null);
  const [isSchemaLoading, setIsSchemaLoading] = useState<boolean>(true);
  const [schemaError, setSchemaError] = useState<string | null>(null);

  const [isSidebarOpen, setIsSidebarOpen] = useState<boolean>(true);

  // Query & Execution state
  const [outputStatus, setOutputStatus] = useState<OutputStatus>('EMPTY');
  const [isAsking, setIsAsking] = useState<boolean>(false);
  const [lastQuestion, setLastQuestion] = useState<string>('');
  const [generation, setGeneration] = useState<GenerateResponse | null>(null);
  const [execution, setExecution] = useState<ExecuteResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Ref to prevent double-submits
  const isSubmittingRef = useRef(false);

  // Load initial backend health and schema metadata on mount
  const loadInitialData = async () => {
    setIsHealthLoading(true);
    try {
      const healthData = await getHealth();
      setHealth(healthData);
    } catch (err: any) {
      setHealth({
        status: 'unhealthy',
        model: {
          loaded: false,
          checkpoint: null,
          source_vocab_size: null,
          target_vocab_size: null,
          device: null,
        },
        database: {
          connected: false,
          database: null,
          host: null,
          port: null,
          exec_user: null,
          mysql_version: null,
          error: err.message || 'Cannot reach FastAPI backend.',
        },
      });
    } finally {
      setIsHealthLoading(false);
    }

    setIsSchemaLoading(true);
    setSchemaError(null);
    try {
      const schemaData = await getSchema();
      setSchema(schemaData);
    } catch (err: any) {
      setSchemaError(err.message || 'Failed to inspect database schema.');
    } finally {
      setIsSchemaLoading(false);
    }
  };

  useEffect(() => {
    loadInitialData();
  }, []);

  // Single-Step Question Handler: Generates SQL, and if valid & read-only, executes automatically
  const handleAsk = async (question: string) => {
    if (isSubmittingRef.current) return;
    isSubmittingRef.current = true;
    setIsAsking(true);
    setLastQuestion(question);
    setOutputStatus('LOADING');
    setErrorMessage(null);
    setGeneration(null);
    setExecution(null);

    try {
      // Step 1: Generate SQL from natural language
      const genResponse = await generateSQL({
        question,
        schema: schema?.canonical_schema || null,
      });
      setGeneration(genResponse);

      // Check for Out-of-Scope rejection (e.g. instructors, fees, entities not in schema)
      if (
        genResponse.rejection_code === 'OUT_OF_SCHEMA' ||
        genResponse.error?.includes('OUT_OF_SCHEMA')
      ) {
        setOutputStatus('OUT_OF_SCOPE');
        return;
      }

      // Check if SQL can be executed safely
      if (
        genResponse.can_execute &&
        genResponse.generated_sql &&
        genResponse.validation?.is_permitted_read_only !== false
      ) {
        // Step 2: Automatically execute approved read-only SQL in the same step
        const execResponse = await executeSQL({
          sql: genResponse.generated_sql,
          schema: schema?.canonical_schema || null,
          approved: true,
          max_rows: 50,
        });

        setExecution(execResponse);

        if (execResponse.success) {
          setOutputStatus('SUCCESS');
        } else {
          setErrorMessage(execResponse.error || 'The database could not process this query.');
          setOutputStatus('ERROR');
        }
      } else {
        // Generation completed but failed validation or scope
        setErrorMessage(
          genResponse.error ||
          genResponse.validation?.errors?.[0] ||
          'Could not generate a valid read-only query. Please rephrase your question.'
        );
        setOutputStatus('ERROR');
      }
    } catch (err: any) {
      setErrorMessage(err.message || 'Unable to connect to the analysis engine. Please try again.');
      setOutputStatus('ERROR');
    } finally {
      setIsAsking(false);
      isSubmittingRef.current = false;
    }
  };

  // Re-run modified SQL from accordion editor
  const handleExecuteCustomSQL = useCallback(
    async (sql: string, maxRows: number) => {
      setIsAsking(true);
      setOutputStatus('LOADING');
      setErrorMessage(null);

      try {
        const execResponse = await executeSQL({
          sql,
          schema: schema?.canonical_schema || null,
          approved: true,
          max_rows: maxRows,
        });
        setExecution(execResponse);

        if (execResponse.success) {
          setOutputStatus('SUCCESS');
        } else {
          setErrorMessage(execResponse.error || 'Database execution rejected.');
          setOutputStatus('ERROR');
        }
      } catch (err: any) {
        setErrorMessage(err.message || 'Database execution rejected.');
        setOutputStatus('ERROR');
      } finally {
        setIsAsking(false);
      }
    },
    [schema]
  );

  return (
    <div className="app-layout" data-testid="app-root">
      {/* Top Application Header */}
      <Header
        health={health}
        isLoading={isHealthLoading}
        onRefresh={loadInitialData}
        onToggleSidebar={() => setIsSidebarOpen((prev) => !prev)}
        isSidebarOpen={isSidebarOpen}
      />

      <div className="main-container">
        {/* Mobile / Tablet Drawer Backdrop */}
        <div
          className={`sidebar-backdrop ${isSidebarOpen ? 'active' : ''}`}
          onClick={() => setIsSidebarOpen(false)}
          aria-hidden="true"
        />

        {/* Database Schema Explorer (Table cards auto-height) */}
        {isSidebarOpen && (
          <SchemaExplorer
            schema={schema}
            isLoading={isSchemaLoading}
            error={schemaError}
            onRetry={loadInitialData}
          />
        )}

        {/* Central Content Area */}
        <main className="content-area scrollbar-thin">
          <div className="content-wrapper">
            {/* Natural Language Prompt Input with Single "Ask Database" Button */}
            <QueryInput
              onSubmit={handleAsk}
              isLoading={isAsking}
              disabled={health?.status === 'unhealthy'}
            />

            {/* Exactly One Output State Displayed at a Time */}
            <div className="output-container">
              {/* 1. EMPTY State (before first question) */}
              {outputStatus === 'EMPTY' && (
                <div className="output-card empty-card" data-testid="empty-output-card">
                  <div className="empty-card-heading">Your answer will appear here</div>
                  <div className="empty-card-subtext">
                    I have information about: students, courses, enrollments.
                  </div>
                </div>
              )}

              {/* 2. LOADING State */}
              {outputStatus === 'LOADING' && (
                <div className="output-card loading-card" data-testid="loading-output-card">
                  <div className="spinner large-spinner" />
                  <div className="loading-card-text">Finding your answer...</div>
                </div>
              )}

              {/* 3. SUCCESS State (Results Table) */}
              {outputStatus === 'SUCCESS' && execution && (
                <ResultsTable
                  result={execution}
                  onClear={() => {
                    setOutputStatus('EMPTY');
                    setExecution(null);
                    setGeneration(null);
                  }}
                />
              )}

              {/* 4. OUT-OF-SCOPE State (Friendly info card, no red styling) */}
              {outputStatus === 'OUT_OF_SCOPE' && (
                <div className="output-card out-of-scope-card" data-testid="out-of-scope-card">
                  <div className="out-of-scope-heading">
                    I can't answer that from this database.
                  </div>
                  <div className="out-of-scope-body">
                    I have information about: Students, Courses, Enrollments. Try asking about those, for example:
                  </div>
                  <div className="out-of-scope-chips">
                    <button
                      type="button"
                      className="sample-chip"
                      onClick={() => handleAsk('Show all students in Computer Science')}
                    >
                      Show all students in Computer Science
                    </button>
                    <button
                      type="button"
                      className="sample-chip"
                      onClick={() => handleAsk('What is the average marks across all enrollments?')}
                    >
                      What is the average marks across all enrollments?
                    </button>
                  </div>
                </div>
              )}

              {/* 5. ERROR State (Plain language + Try Again) */}
              {outputStatus === 'ERROR' && (
                <div className="output-card error-card" data-testid="error-output-card">
                  <div className="error-card-title">Something went wrong</div>
                  <div className="error-card-message">
                    {errorMessage || 'Unable to process your question. Please try rephrasing.'}
                  </div>
                  {lastQuestion && (
                    <button
                      type="button"
                      className="primary-button try-again-btn"
                      onClick={() => handleAsk(lastQuestion)}
                    >
                      Try again
                    </button>
                  )}
                </div>
              )}

              {/* Generated SQL Accordion (Collapsed by default, below results) */}
              {generation?.generated_sql && outputStatus !== 'LOADING' && (
                <SQLPreview
                  generation={generation}
                  onExecute={handleExecuteCustomSQL}
                  isExecuting={isAsking}
                />
              )}
            </div>
          </div>
        </main>
      </div>
    </div>
  );
};

export default App;
