import React, { useState, useEffect } from 'react';
import { GenerateResponse } from '../../types/api';
import { highlightSQL } from '../../utils/sqlHighlighter';
import {
  SparklesIcon,
  CopyIcon,
  CheckIcon,
  PlayIcon,
  ChevronDownIcon,
  ChevronRightIcon,
} from '../Icons/Icons';

interface SQLPreviewProps {
  generation: GenerateResponse;
  onExecute: (sql: string, maxRows: number) => void;
  isExecuting: boolean;
}

export const SQLPreview: React.FC<SQLPreviewProps> = ({
  generation,
  onExecute,
  isExecuting,
}) => {
  const [isExpanded, setIsExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const [maxRows, setMaxRows] = useState<number>(50);
  const [isEditing, setIsEditing] = useState<boolean>(false);
  const [customSQL, setCustomSQL] = useState<string>('');

  const { generated_sql } = generation;

  // Sync custom SQL with generated SQL
  useEffect(() => {
    setCustomSQL(generated_sql || '');
    setIsEditing(false);
  }, [generated_sql]);

  if (!generated_sql) {
    return null;
  }

  const activeSQL = isEditing ? customSQL : generated_sql;

  const handleCopy = () => {
    if (activeSQL) {
      navigator.clipboard.writeText(activeSQL);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleRun = () => {
    if (activeSQL && !isExecuting) {
      onExecute(activeSQL, maxRows);
    }
  };

  return (
    <section className="sql-accordion-section" data-testid="sql-preview-section">
      <button
        type="button"
        className="sql-accordion-toggle"
        onClick={() => setIsExpanded((prev) => !prev)}
        aria-expanded={isExpanded}
      >
        <span className="accordion-toggle-left">
          {isExpanded ? <ChevronDownIcon size={14} /> : <ChevronRightIcon size={14} />}
          <SparklesIcon size={15} />
          <span>View Generated SQL</span>
        </span>
        <span className="accordion-toggle-hint">
          {isExpanded ? 'Hide' : 'Show SQL query'}
        </span>
      </button>

      {isExpanded && (
        <div className="sql-accordion-body">
          <div className="sql-actions-bar">
            <div className="sql-actions-left">
              <button
                type="button"
                className="icon-button"
                onClick={() => setIsEditing((prev) => !prev)}
                title={isEditing ? 'Cancel editing' : 'Edit SQL query'}
              >
                <span>{isEditing ? '↩ Cancel Edit' : '✏️ Edit SQL'}</span>
              </button>
            </div>

            <div className="sql-actions-right">
              <button
                type="button"
                className="icon-button"
                onClick={handleCopy}
                title="Copy SQL to Clipboard"
                data-testid="copy-sql-button"
              >
                {copied ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
                <span>{copied ? 'Copied' : 'Copy SQL'}</span>
              </button>
            </div>
          </div>

          <div className="code-container scrollbar-thin">
            {isEditing ? (
              <div className="inline-editor-wrapper">
                <textarea
                  className="inline-sql-editor scrollbar-thin"
                  value={customSQL}
                  onChange={(e) => setCustomSQL(e.target.value)}
                  rows={3}
                  placeholder="Enter custom SQL query..."
                  aria-label="Editable SQL Query"
                />
                <div className="editor-controls-row">
                  <div className="editor-limit-group">
                    <label htmlFor="max-rows-select" className="row-limit-label">
                      Limit:
                    </label>
                    <select
                      id="max-rows-select"
                      className="select-limit"
                      value={maxRows}
                      onChange={(e) => setMaxRows(Number(e.target.value))}
                      disabled={isExecuting}
                    >
                      <option value={10}>10 rows</option>
                      <option value={25}>25 rows</option>
                      <option value={50}>50 rows</option>
                      <option value={100}>100 rows</option>
                    </select>
                  </div>

                  <button
                    type="button"
                    className="primary-button"
                    onClick={handleRun}
                    disabled={isExecuting || !customSQL.trim()}
                    data-testid="execute-sql-button"
                  >
                    {isExecuting ? <span className="spinner" /> : <PlayIcon size={12} />}
                    <span>{isExecuting ? 'Running...' : 'Run edited SQL'}</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="sql-code-editor-area">
                <div className="sql-line-numbers">
                  {generated_sql.split('\n').map((_, i) => (
                    <span key={i}>{i + 1}</span>
                  ))}
                </div>
                <pre className="sql-code-block" data-testid="generated-sql-code">
                  <code>{highlightSQL(generated_sql)}</code>
                </pre>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
};
