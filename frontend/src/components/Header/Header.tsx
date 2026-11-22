import React from 'react';
import { HealthResponse } from '../../types/api';
import { StatusIndicator } from '../StatusIndicator/StatusIndicator';
import { RefreshIcon, SparklesIcon, LayersIcon } from '../Icons/Icons';

interface HeaderProps {
  health: HealthResponse | null;
  isLoading: boolean;
  onRefresh: () => void;
  onToggleSidebar?: () => void;
  isSidebarOpen?: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  health,
  isLoading,
  onRefresh,
  onToggleSidebar,
  isSidebarOpen = true,
}) => {
  const modelStatusText = health?.model.loaded
    ? `Model Ready (${health.model.device || 'CPU'})`
    : 'Model Offline';

  const dbStatusText = health?.database.connected
    ? `MySQL Connected (${health.database.database || 'nl2sql_student_db'})`
    : 'Database Offline';

  return (
    <header className="app-header" data-testid="app-header">
      <div className="header-brand">
        {onToggleSidebar && (
          <button
            type="button"
            className="icon-button"
            onClick={onToggleSidebar}
            title={isSidebarOpen ? 'Collapse Schema Explorer' : 'Expand Schema Explorer'}
            aria-label="Toggle Schema Explorer"
          >
            <LayersIcon size={15} />
          </button>
        )}
        <div className="brand-icon-wrapper">
          <SparklesIcon size={18} />
        </div>
        <div className="brand-title-group">
          <div className="brand-title">
            <span>NL2SQL Studio</span>
            <span className="studio-subtitle-badge">BiGRU + Constrained Schema Engine</span>
          </div>
        </div>
      </div>

      <div className="header-status-group">
        {/* Model Telemetry */}
        <StatusIndicator
          status={health?.model.loaded ? 'healthy' : 'unhealthy'}
          label={modelStatusText}
          pulsing={health?.model.loaded}
          title={`Checkpoint: ${health?.model.checkpoint || 'N/A'}`}
        />

        {/* Database Telemetry */}
        <StatusIndicator
          status={health?.database.connected ? 'healthy' : 'unhealthy'}
          label={dbStatusText}
          pulsing={health?.database.connected}
          title={`Host: ${health?.database.host || 'localhost'}:${health?.database.port || 3306} | User: ${health?.database.exec_user || 'nl2sql_exec'}`}
        />

        {/* Refresh Button */}
        <button
          type="button"
          className="icon-button"
          onClick={onRefresh}
          disabled={isLoading}
          title="Refresh Backend Health Status"
        >
          <span className={isLoading ? 'spinner' : ''}>
            {!isLoading && <RefreshIcon size={13} />}
          </span>
          <span>Refresh</span>
        </button>
      </div>
    </header>
  );
};
