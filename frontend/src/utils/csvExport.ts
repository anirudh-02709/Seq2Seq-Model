/**
 * Utility to export tabular query results to a CSV file.
 */

export function buildCSVContent(columns: string[], rows: Record<string, any>[]): string {
  if (!columns.length) return '';

  const escapeCSV = (val: any): string => {
    if (val === null || val === undefined) return '';
    const str = typeof val === 'object' ? JSON.stringify(val) : String(val);
    if (str.includes(',') || str.includes('"') || str.includes('\n')) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const headerLine = columns.map(escapeCSV).join(',');
  const rowLines = rows.map((row) => columns.map((col) => escapeCSV(row[col])).join(','));
  return [headerLine, ...rowLines].join('\r\n');
}

export function exportToCSV(
  columns: string[],
  rows: Record<string, any>[],
  filename = 'results.csv'
): void {
  const csvContent = buildCSVContent(columns, rows);
  if (!csvContent) return;

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');

  link.setAttribute('href', url);
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
