import React from 'react';

const SQL_KEYWORDS = new Set([
  'SELECT',
  'FROM',
  'WHERE',
  'JOIN',
  'INNER',
  'LEFT',
  'RIGHT',
  'OUTER',
  'ON',
  'GROUP',
  'BY',
  'ORDER',
  'HAVING',
  'LIMIT',
  'OFFSET',
  'AS',
  'AND',
  'OR',
  'NOT',
  'IN',
  'IS',
  'NULL',
  'LIKE',
  'BETWEEN',
  'DESC',
  'ASC',
  'DISTINCT',
  'UNION',
  'ALL',
]);

const SQL_FUNCTIONS = new Set(['COUNT', 'AVG', 'SUM', 'MIN', 'MAX', 'ROUND', 'COALESCE']);

export function highlightSQL(sql: string): React.ReactNode[] {
  if (!sql) return [];

  // Regex tokenizer to split SQL into tokens: strings, words, numbers, symbols, spaces/newlines
  const tokenRegex = /('(?:''|[^'])*'|\b\d+(?:\.\d+)?\b|\b[a-zA-Z_][a-zA-Z0-9_]*\b|[<>=!]+|[(),;*]|[\s]+)/g;

  const elements: React.ReactNode[] = [];
  let match: RegExpExecArray | null;
  let keyIndex = 0;

  while ((match = tokenRegex.exec(sql)) !== null) {
    const token = match[0];

    if (/^'/.test(token)) {
      // String literal
      elements.push(
        <span key={keyIndex++} className="sql-token-str">
          {token}
        </span>
      );
    } else if (/^\d+(?:\.\d+)?$/.test(token)) {
      // Number literal
      elements.push(
        <span key={keyIndex++} className="sql-token-num">
          {token}
        </span>
      );
    } else if (SQL_FUNCTIONS.has(token.toUpperCase())) {
      // SQL Aggregate / Function
      elements.push(
        <span key={keyIndex++} className="sql-token-fn">
          {token.toUpperCase()}
        </span>
      );
    } else if (SQL_KEYWORDS.has(token.toUpperCase())) {
      // SQL Keyword
      elements.push(
        <span key={keyIndex++} className="sql-token-kw">
          {token.toUpperCase()}
        </span>
      );
    } else if (/^[<>=!]+$/.test(token)) {
      // Operators
      elements.push(
        <span key={keyIndex++} className="sql-token-op">
          {token}
        </span>
      );
    } else {
      // Identifiers / whitespace / punctuation
      elements.push(token);
    }
  }

  return elements;
}
