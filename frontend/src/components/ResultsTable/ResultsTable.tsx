import React from 'react';
import { ExecuteResponse } from '../../types/api';
import { exportToCSV } from '../../utils/csvExport';
import {
  TableIcon,
  DownloadIcon,
  SearchIcon,
  AlertTriangleIcon,
} from '../Icons/Icons';

interface ResultsTableProps {
  result: ExecuteResponse;
  onClear?: () => void;
}

export const ResultsTable: React.FC<ResultsTableProps> = ({ result, onClear }) => {
  const {
    columns,
    rows,
    row_count,
    executed_sql,
  } = result;

  const handleDownloadCSV = () => {
    if (row_count > 0 && columns.length > 0) {
      exportToCSV(columns, rows, 'results.csv');
    }
  };

  const isNumeric = (val: any) => {
    if (val === null || val === undefined || val === '') return false;
    return !isNaN(Number(val));
  };

  const rowCountText = row_count === 1 ? '1 row' : `${row_count} rows`;

  return (
    <section className="results-card" data-testid="results-section">
      <div className="results-header">
        <div className="results-header-left">
          <TableIcon size={18} />
          <h2 className="results-heading">Results</h2>
          <span className="results-count-badge">{rowCountText}</span>
        </div>

        <div className="results-actions">
          {row_count > 0 && (
            <button
              type="button"
              className="icon-button"
              onClick={handleDownloadCSV}
              title="Download results as CSV"
            >
              <DownloadIcon size={14} />
              <span>Download CSV</span>
            </button>
          )}

          {onClear && (
            <button
              type="button"
              className="icon-button"
              onClick={onClear}
              title="Clear Results"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Truncation Warning */}
      {result.is_truncated && result.warning && (
        <div className="status-banner banner-warning" data-testid="truncation-warning-banner">
          <AlertTriangleIcon size={14} />
          <span>{result.warning}</span>
        </div>
      )}

      {/* Execution Error */}
      {!result.success && result.error && (
        <div className="status-banner banner-error" data-testid="execution-error-banner">
          <AlertTriangleIcon size={14} />
          <span>{result.error}</span>
        </div>
      )}

      {/* Empty Result Set State (0 rows) */}
      {row_count === 0 && (
        <div className="empty-state" data-testid="empty-results-state">
          <SearchIcon size={32} />
          <div className="empty-state-title">
            No matching records found. Try rephrasing your question.
          </div>
          {executed_sql && (
            <code className="empty-state-code">
              {executed_sql}
            </code>
          )}
        </div>
      )}

      {/* Structured Results Data Table */}
      {row_count > 0 && columns.length > 0 && (
        <div className="table-scroll-wrapper scrollbar-thin" data-testid="results-table-wrapper">
          <table className="data-table" data-testid="results-data-table">
            <thead>
              <tr>
                <th className="cell-row-number">#</th>
                {columns.map((col) => (
                  <th key={col}>{col}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex} data-testid={`result-row-${rowIndex}`}>
                  <td className="cell-row-number cell-dim">
                    {rowIndex + 1}
                  </td>
                  {columns.map((col) => {
                    const value = row[col];
                    const isNull = value === null || value === undefined;
                    const numCheck = isNumeric(value);

                    return (
                      <td
                        key={col}
                        className={`${isNull ? 'null-cell' : ''} ${numCheck ? 'cell-numeric' : ''}`}
                      >
                        {isNull
                          ? 'NULL'
                          : typeof value === 'object'
                          ? JSON.stringify(value)
                          : String(value)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
