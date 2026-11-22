import React, { useState, useMemo } from 'react';
import { SchemaResponse } from '../../types/api';
import {
  DatabaseIcon,
  SearchIcon,
  TableIcon,
  ChevronDownIcon,
  ChevronRightIcon,
} from '../Icons/Icons';

interface SchemaExplorerProps {
  schema: SchemaResponse | null;
  isLoading: boolean;
  error: string | null;
  onRetry: () => void;
  onSelectTable?: (tableName: string) => void;
}

export const SchemaExplorer: React.FC<SchemaExplorerProps> = ({
  schema,
  isLoading,
  error,
  onRetry,
  onSelectTable,
}) => {
  // Track expanded tables (default all to true/expanded)
  const [expandedTables, setExpandedTables] = useState<Record<string, boolean>>({});
  // Search filter
  const [searchFilter, setSearchFilter] = useState('');

  const toggleTable = (tableName: string) => {
    setExpandedTables((prev) => ({
      ...prev,
      [tableName]: prev[tableName] === false ? true : false,
    }));
    onSelectTable?.(tableName);
  };

  const isTableExpanded = (tableName: string) => {
    // Default to true (expanded) unless explicitly set to false
    return expandedTables[tableName] !== false;
  };

  // Filtered tables based on search
  const filteredTables = useMemo(() => {
    if (!schema?.tables) return [];
    const query = searchFilter.trim().toLowerCase();
    if (!query) return Object.entries(schema.tables);

    return Object.entries(schema.tables).filter(([tableName, table]) => {
      if (tableName.toLowerCase().includes(query)) return true;
      return table.columns.some((col) => col.name.toLowerCase().includes(query));
    });
  }, [schema, searchFilter]);

  return (
    <aside className="sidebar-panel" data-testid="schema-explorer">
      {/* Top Section: DB Badge & Search */}
      <div className="sidebar-top-section">
        <div className="sidebar-header">
          <div className="sidebar-title">
            <DatabaseIcon size={16} />
            <span>Database</span>
          </div>
          {schema && (
            <span className="schema-badge" title="Active Database">
              {schema.database_name}
            </span>
          )}
        </div>

        {/* Schema Search Filter */}
        {schema && Object.keys(schema.tables).length > 0 && (
          <div className="sidebar-search-box">
            <span className="sidebar-search-icon">
              <SearchIcon size={14} />
            </span>
            <input
              type="text"
              className="sidebar-search-input"
              placeholder="Search tables or columns"
              value={searchFilter}
              onChange={(e) => setSearchFilter(e.target.value)}
              aria-label="Search tables or columns"
            />
            {searchFilter && (
              <button
                type="button"
                className="sidebar-search-clear"
                onClick={() => setSearchFilter('')}
                title="Clear filter"
                aria-label="Clear filter"
              >
                ✕
              </button>
            )}
          </div>
        )}
      </div>

      {/* Independently Scrollable Table List */}
      <div className="sidebar-content scrollbar-thin">
        {isLoading && (
          <div className="empty-state">
            <div className="spinner sidebar-spinner" />
            <span>Inspecting database schema...</span>
          </div>
        )}

        {error && (
          <div className="banner banner-error sidebar-error-banner">
            <div className="error-title">Schema Inspection Failed</div>
            <div className="error-detail">{error}</div>
            <button
              type="button"
              className="icon-button"
              onClick={onRetry}
            >
              🔄 Retry Inspection
            </button>
          </div>
        )}

        {!isLoading && !error && (!schema || Object.keys(schema.tables).length === 0) && (
          <div className="empty-state">
            <TableIcon size={28} />
            <span>No tables found in database.</span>
            <button type="button" className="icon-button" onClick={onRetry}>
              Refresh
            </button>
          </div>
        )}

        {!isLoading && schema && filteredTables.length === 0 && searchFilter && (
          <div className="empty-state">
            <SearchIcon size={24} />
            <span>No matching tables or columns</span>
          </div>
        )}

        {!isLoading && schema && filteredTables.length > 0 && (
          <>
            <div className="sidebar-stats-row">
              <span>{schema.table_count} Tables</span>
            </div>

            <div className="sidebar-divider" />

            <div className="sidebar-tables-stack">
              {filteredTables.map(([tableName, table]) => {
                const expanded = isTableExpanded(tableName);

                return (
                  <div key={tableName} className="table-card" data-testid={`table-card-${tableName}`}>
                    <button
                      type="button"
                      className="table-header-btn"
                      onClick={() => toggleTable(tableName)}
                      aria-expanded={expanded}
                    >
                      <div className="table-name-wrapper">
                        {expanded ? <ChevronDownIcon size={12} /> : <ChevronRightIcon size={12} />}
                        <span className="table-name-text">{tableName}</span>
                      </div>
                      <span className="table-meta-badge">
                        {table.columns.length} columns
                      </span>
                    </button>

                    {expanded && (
                      <div className="table-columns-list">
                        {table.columns.map((col) => (
                          <div
                            key={col.name}
                            className="column-row"
                            title={`${col.column_type} ${col.is_nullable ? 'NULL' : 'NOT NULL'}`}
                          >
                            <div className="column-name">
                              <span>{col.name}</span>
                              {col.is_primary_key && (
                                <span className="pk-indicator" title="Primary Key">
                                  PK
                                </span>
                              )}
                            </div>
                            <span className="column-type">{col.column_type}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>
    </aside>
  );
};
