import React, { useState, useMemo } from 'react';
import {
  ListOrdered,
  Filter,
  Search,
  RefreshCw,
  GitBranch,
  Copy,
  Check,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Plus,
  Terminal,
  RotateCcw,
} from 'lucide-react';
import { useRunsList } from '../hooks/useRunsList';
import { LoadingState } from '../components/common/LoadingState';
import { ErrorAlert } from '../components/common/ErrorAlert';
import { StatusPill } from '../components/common/StatusPill';
import { RunEventsTimeline } from '../components/runs/RunEventsTimeline';
import { runsApi } from '../api/runs';
import { TelemetryEvent, RunRecord } from '../types/telemetry';

export interface RunsPageProps {
  onSelectRun: (runId: string) => void;
  onNavigateNewRun?: () => void;
}

export const RunsPage: React.FC<RunsPageProps> = ({ onSelectRun, onNavigateNewRun }) => {
  const {
    runs,
    total,
    loading,
    error,
    statusFilter,
    setStatusFilter,
    projectFilter,
    setProjectFilter,
    limit,
    setLimit,
    offset,
    setOffset,
    refetch,
  } = useRunsList({ limit: 50 });

  const [searchTerm, setSearchTerm] = useState<string>('');
  const [copiedRunId, setCopiedRunId] = useState<string | null>(null);
  const [timelineRunId, setTimelineRunId] = useState<string | null>(null);
  const [timelineEvents, setTimelineEvents] = useState<TelemetryEvent[]>([]);

  const openTimeline = async (runId: string) => {
    setTimelineRunId(runId);
    try {
      const data = await runsApi.getRunEvents(runId);
      setTimelineEvents(data.events || []);
    } catch {
      setTimelineEvents([]);
    }
  };

  const copyToClipboard = (text: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (navigator?.clipboard?.writeText) {
      navigator.clipboard.writeText(text);
      setCopiedRunId(text);
      setTimeout(() => setCopiedRunId(null), 2000);
    }
  };

  const handleResetFilters = () => {
    setStatusFilter(undefined);
    setProjectFilter(undefined);
    setSearchTerm('');
    setOffset(0);
  };

  const isFiltered = Boolean(statusFilter || projectFilter || searchTerm.trim());

  // Filter client-side by search query if user typed something in the search box
  const displayedRuns = useMemo(() => {
    if (!searchTerm.trim()) return runs;
    const query = searchTerm.toLowerCase().trim();
    return runs.filter((r) => {
      const idMatch = r.run_id.toLowerCase().includes(query);
      const msgMatch = (r.user_message || '').toLowerCase().includes(query);
      const repoMatch = (r.repository || r.project_id || '').toLowerCase().includes(query);
      const branchMatch = (r.branch || '').toLowerCase().includes(query);
      return idMatch || msgMatch || repoMatch || branchMatch;
    });
  }, [runs, searchTerm]);

  const canGoPrevious = offset > 0;
  const canGoNext = runs.length === limit;

  return (
    <div className="runs-explorer-layout" data-testid="runs-explorer-page">
      {error && <ErrorAlert message={error} onDismiss={() => refetch()} />}

      {/* Engineering Masthead */}
      <div className="runs-masthead">
        <div className="runs-masthead-info">
          <div className="runs-masthead-title">
            <ListOrdered size={16} color="var(--brand-primary)" />
            <span>AUTONOMOUS ENGINEERING RUNS // EXECUTION LEDGER</span>
          </div>
          <p className="runs-masthead-subtitle">
            Verifiable LangGraph execution ledger: sandbox QA proofs, patch revisions, and state transitions.
          </p>
        </div>

        <div className="runs-masthead-actions">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              padding: '4px 10px',
              borderRadius: 'var(--radius-xs)',
              background: 'var(--bg-surface-elevated)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <span>RECORDS:</span>
            <span style={{ color: 'var(--text-primary)', fontWeight: 700 }}>
              {displayedRuns.length} of {total}
            </span>
          </div>

          <button
            onClick={refetch}
            className="btn btn-secondary btn-sm"
            style={{ padding: '5px 10px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '6px' }}
            title="Refresh execution records from telemetry store"
          >
            <RefreshCw size={12} className={loading ? 'spin' : ''} />
            <span>Refresh</span>
          </button>

          {onNavigateNewRun && (
            <button
              onClick={onNavigateNewRun}
              className="btn btn-primary btn-sm"
              style={{ padding: '5px 12px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 600 }}
            >
              <Plus size={13} />
              <span>Dispatch New Task</span>
            </button>
          )}
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="runs-filter-toolbar">
        {/* Quick Filter Status Segments */}
        <div className="quick-filter-group" role="tablist" aria-label="Status quick filters">
          <button
            type="button"
            className={`quick-filter-pill ${!statusFilter ? 'active' : ''}`}
            onClick={() => setStatusFilter(undefined)}
          >
            ALL RUNS
          </button>
          <button
            type="button"
            className={`quick-filter-pill ${statusFilter === 'WAITING_APPROVAL' ? 'active-warning' : ''}`}
            onClick={() => setStatusFilter('WAITING_APPROVAL')}
          >
            WAITING APPROVAL
          </button>
          <button
            type="button"
            className={`quick-filter-pill ${statusFilter === 'RUNNING' ? 'active' : ''}`}
            onClick={() => setStatusFilter('RUNNING')}
          >
            RUNNING
          </button>
          <button
            type="button"
            className={`quick-filter-pill ${statusFilter === 'COMPLETED' ? 'active-success' : ''}`}
            onClick={() => setStatusFilter('COMPLETED')}
          >
            COMPLETED
          </button>
          <button
            type="button"
            className={`quick-filter-pill ${statusFilter === 'FAILED' ? 'active-danger' : ''}`}
            onClick={() => setStatusFilter('FAILED')}
          >
            FAILED
          </button>
          <button
            type="button"
            className={`quick-filter-pill ${statusFilter === 'REJECTED' ? 'active-danger' : ''}`}
            onClick={() => setStatusFilter('REJECTED')}
          >
            REJECTED
          </button>
        </div>

        {/* Detailed Search & Filter Selectors */}
        <div className="runs-search-row">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: '240px', flex: 1 }}>
            <Search size={14} color="var(--text-muted)" />
            <input
              type="text"
              className="form-input"
              placeholder="Search by run ID, task prompt, repository, or branch..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              style={{ padding: '6px 10px', fontSize: '12px', width: '100%' }}
              aria-label="Filter runs by keyword"
            />
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Filter size={14} color="var(--text-muted)" />
            <select
              className="form-select"
              value={statusFilter || ''}
              onChange={(e) => setStatusFilter(e.target.value || undefined)}
              style={{ padding: '6px 12px', fontSize: '12px', minWidth: '170px' }}
              aria-label="Filter by lifecycle status"
            >
              <option value="">All Statuses</option>
              <option value="RUNNING">RUNNING</option>
              <option value="WAITING_APPROVAL">WAITING_APPROVAL</option>
              <option value="COMPLETED">COMPLETED</option>
              <option value="FAILED">FAILED</option>
              <option value="REJECTED">REJECTED</option>
              <option value="CANCELLED">CANCELLED</option>
              <option value="BLOCKED">BLOCKED</option>
              <option value="REVISING">REVISING</option>
              <option value="COMMITTING">COMMITTING</option>
            </select>
          </div>

          {isFiltered && (
            <button
              onClick={handleResetFilters}
              className="btn btn-secondary btn-sm"
              style={{ padding: '6px 10px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '4px' }}
              title="Reset all filters"
            >
              <RotateCcw size={12} />
              <span>Reset</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Ledger Table Panel */}
      <div className="panel" style={{ padding: 0, overflow: 'hidden' }}>
        <div className="table-container" style={{ border: 'none', borderRadius: 0 }}>
          {loading ? (
            <div style={{ padding: '60px 24px' }}>
              <LoadingState message="Querying telemetry store // synchronizing execution snapshots..." />
            </div>
          ) : displayedRuns.length === 0 ? (
            <div className="runs-empty-container">
              {isFiltered ? (
                <>
                  <Filter size={32} color="var(--text-muted)" />
                  <h3 className="runs-empty-title">No matching engineering runs found</h3>
                  <p className="runs-empty-subtitle">
                    No recorded runs match the active filter criteria. Try resetting status or clearing keyword search.
                  </p>
                  <button
                    onClick={handleResetFilters}
                    className="btn btn-secondary btn-sm"
                    style={{ marginTop: '8px' }}
                  >
                    Reset Filters
                  </button>
                </>
              ) : (
                <>
                  <Terminal size={32} color="var(--brand-primary)" />
                  <h3 className="runs-empty-title">Execution ledger is empty</h3>
                  <p className="runs-empty-subtitle">
                    No autonomous engineering runs have been dispatched yet in this workspace. Launch a task to begin the LangGraph pipeline.
                  </p>
                  {onNavigateNewRun && (
                    <button
                      onClick={onNavigateNewRun}
                      className="btn btn-primary btn-sm"
                      style={{ marginTop: '8px', fontWeight: 600 }}
                    >
                      Dispatch First Task
                    </button>
                  )}
                </>
              )}
            </div>
          ) : (
            <table className="data-table" data-testid="runs-table">
              <thead>
                <tr>
                  <th>Run ID & Hash</th>
                  <th>Task Specification</th>
                  <th>Target & Branch</th>
                  <th>Lifecycle Status</th>
                  <th>QA & Risk</th>
                  <th>Revisions</th>
                  <th>Duration</th>
                  <th>Timestamp</th>
                  <th style={{ textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {displayedRuns.map((r: RunRecord) => {
                  const qaVerdict =
                    r.qa_passed === true ? (
                      <span style={{ color: 'var(--success-text)', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                        PASS
                      </span>
                    ) : r.qa_passed === false ? (
                      <span style={{ color: 'var(--danger-text)', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                        FAIL
                      </span>
                    ) : (
                      <span style={{ color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>--</span>
                    );

                  const dur = r.duration_seconds != null ? `${r.duration_seconds.toFixed(1)}s` : '--';
                  const createdStr = r.created_at
                    ? new Date(r.created_at).toLocaleString(undefined, {
                        month: 'short',
                        day: 'numeric',
                        hour: '2-digit',
                        minute: '2-digit',
                        second: '2-digit',
                      })
                    : '--';

                  const revBadge =
                    r.revision_count > 0 ? (
                      <span
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: '10px',
                          padding: '1px 5px',
                          borderRadius: 'var(--radius-xs)',
                          backgroundColor: 'rgba(245, 158, 11, 0.12)',
                          color: 'var(--warning-text)',
                          border: '1px solid var(--warning-border)',
                        }}
                      >
                        Rev {r.revision_count}/3
                      </span>
                    ) : (
                      <span style={{ color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                        0
                      </span>
                    );

                  return (
                    <tr key={r.run_id} data-testid={`run-row-${r.run_id}`}>
                      {/* Run ID & Hash */}
                      <td>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                            <span
                              onClick={() => onSelectRun(r.run_id)}
                              style={{
                                cursor: 'pointer',
                                fontFamily: 'var(--font-mono)',
                                color: 'var(--brand-primary)',
                                fontWeight: 700,
                                fontSize: '11.5px',
                                textDecoration: 'none',
                              }}
                              className="run-id-link"
                              title={`Inspect run ${r.run_id}`}
                            >
                              {r.run_id}
                            </span>
                            <button
                              type="button"
                              onClick={(e) => copyToClipboard(r.run_id, e)}
                              className="btn btn-secondary btn-xs"
                              style={{ padding: '2px 4px', fontSize: '10px', height: '18px', minWidth: '18px' }}
                              title="Copy full Run ID"
                              aria-label={`Copy run ID ${r.run_id}`}
                            >
                              {copiedRunId === r.run_id ? (
                                <Check size={10} color="var(--success-text)" />
                              ) : (
                                <Copy size={10} />
                              )}
                            </button>
                          </div>
                          {r.patch_hash && (
                            <span
                              style={{
                                fontFamily: 'var(--font-mono)',
                                fontSize: '9.5px',
                                color: 'var(--text-muted)',
                              }}
                              title={`Patch SHA-256: ${r.patch_hash}`}
                            >
                              sha:{r.patch_hash.slice(0, 7)}
                            </span>
                          )}
                        </div>
                      </td>

                      {/* Task Specification */}
                      <td style={{ maxWidth: '240px' }}>
                        <div
                          style={{
                            fontSize: '12px',
                            color: 'var(--text-primary)',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                          title={r.user_message || 'No task description recorded'}
                        >
                          {r.user_message || <span style={{ color: 'var(--text-muted)' }}>--</span>}
                        </div>
                      </td>

                      {/* Target & Branch */}
                      <td style={{ maxWidth: '180px' }}>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
                          <div
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              gap: '4px',
                              fontFamily: 'var(--font-mono)',
                              fontSize: '11px',
                              color: 'var(--text-secondary)',
                            }}
                          >
                            <GitBranch size={11} color="var(--brand-primary)" />
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {r.branch || 'main'}
                            </span>
                          </div>
                          <span
                            style={{
                              fontSize: '10.5px',
                              color: 'var(--text-muted)',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {r.repository || r.project_id || '--'}
                          </span>
                        </div>
                      </td>

                      {/* Lifecycle Status */}
                      <td>
                        <StatusPill status={r.status} />
                      </td>

                      {/* QA & Risk */}
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          {qaVerdict}
                          {r.risk_score != null && (
                            <span
                              style={{
                                fontSize: '10px',
                                fontFamily: 'var(--font-mono)',
                                padding: '1px 5px',
                                borderRadius: 'var(--radius-xs)',
                                backgroundColor:
                                  r.risk_score > 50 ? 'var(--danger-bg)' : 'var(--bg-surface-elevated)',
                                color: r.risk_score > 50 ? 'var(--danger-text)' : 'var(--text-secondary)',
                                border: '1px solid var(--border-subtle)',
                              }}
                            >
                              RISK:{r.risk_score}
                            </span>
                          )}
                        </div>
                      </td>

                      {/* Revisions */}
                      <td>{revBadge}</td>

                      {/* Duration */}
                      <td style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}>{dur}</td>

                      {/* Timestamp */}
                      <td style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-muted)' }}>
                        {createdStr}
                      </td>

                      {/* Actions */}
                      <td style={{ textAlign: 'right' }}>
                        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                          {r.pr_url && (
                            <a
                              href={r.pr_url}
                              target="_blank"
                              rel="noreferrer"
                              className="btn btn-secondary btn-sm"
                              style={{ padding: '3px 8px', fontSize: '11px', textDecoration: 'none' }}
                              title="Open GitHub PR"
                            >
                              <ExternalLink size={11} />
                              <span>PR</span>
                            </a>
                          )}
                          <button
                            type="button"
                            onClick={() => openTimeline(r.run_id)}
                            className="btn btn-secondary btn-sm"
                            style={{ padding: '3px 8px', fontSize: '11px' }}
                            title="Inspect chronological telemetry events"
                          >
                            Events
                          </button>
                          <button
                            type="button"
                            onClick={() => onSelectRun(r.run_id)}
                            className="btn btn-primary btn-sm"
                            style={{ padding: '3px 10px', fontSize: '11px', fontWeight: 600 }}
                            title="Open Run Detail Cockpit"
                          >
                            Inspect ↗
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        {/* Pagination Footer */}
        {displayedRuns.length > 0 && (
          <div className="runs-pagination-footer">
            <div>
              <span>SHOWING </span>
              <strong style={{ color: 'var(--text-primary)' }}>
                {offset + 1}–{offset + displayedRuns.length}
              </strong>
              <span> OF </span>
              <strong style={{ color: 'var(--text-primary)' }}>{total}</strong>
              <span> RECORDED RUNS</span>
            </div>

            <div className="runs-pagination-controls">
              <label style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px' }}>
                <span>PAGE SIZE:</span>
                <select
                  value={limit}
                  onChange={(e) => setLimit(Number(e.target.value))}
                  className="form-select"
                  style={{ padding: '3px 8px', fontSize: '11px', minWidth: '60px' }}
                  aria-label="Records per page"
                >
                  <option value={25}>25</option>
                  <option value={50}>50</option>
                  <option value={100}>100</option>
                </select>
              </label>

              <button
                type="button"
                onClick={() => setOffset(Math.max(0, offset - limit))}
                disabled={!canGoPrevious}
                className="btn btn-secondary btn-sm"
                style={{ padding: '4px 8px' }}
                aria-label="Previous page"
              >
                <ChevronLeft size={14} />
              </button>

              <button
                type="button"
                onClick={() => setOffset(offset + limit)}
                disabled={!canGoNext}
                className="btn btn-secondary btn-sm"
                style={{ padding: '4px 8px' }}
                aria-label="Next page"
              >
                <ChevronRight size={14} />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Slide-out Event Ledger Modal */}
      {timelineRunId && (
        <RunEventsTimeline
          isOpen={Boolean(timelineRunId)}
          onClose={() => setTimelineRunId(null)}
          runId={timelineRunId}
          events={timelineEvents}
        />
      )}
    </div>
  );
};
