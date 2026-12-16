import React, { useState, useEffect } from 'react';
import {
  ShieldCheck,
  RefreshCw,
  GitBranch,
  Copy,
  Check,
  ExternalLink,
  CheckCircle2,
  Layers,
} from 'lucide-react';
import { useRunsList } from '../hooks/useRunsList';
import { runsApi } from '../api/runs';
import { RunStatusResponse } from '../types/api';
import { RunRecord } from '../types/telemetry';
import { ApprovalPanel } from '../components/hitl/ApprovalPanel';
import { LoadingState } from '../components/common/LoadingState';
import { ErrorAlert } from '../components/common/ErrorAlert';

export interface ApprovalPageProps {
  canApprove?: boolean;
  onSelectRun?: (runId: string) => void;
  onNavigateRuns?: () => void;
}

export const ApprovalPage: React.FC<ApprovalPageProps> = ({
  canApprove = true,
  onSelectRun,
  onNavigateRuns,
}) => {
  const {
    runs,
    loading: listLoading,
    error: listError,
    refetch,
  } = useRunsList({
    status: 'WAITING_APPROVAL',
  });

  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [activeStatus, setActiveStatus] = useState<RunStatusResponse | null>(null);
  const [loadingStatus, setLoadingStatus] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Keep selected run synced with the waiting list
  useEffect(() => {
    if (runs.length > 0) {
      // If current selection is not in the pending list, default to first pending
      if (!selectedRunId || !runs.some((r) => r.run_id === selectedRunId)) {
        setSelectedRunId(runs[0].run_id);
      }
    } else {
      setSelectedRunId(null);
      setActiveStatus(null);
    }
  }, [runs, selectedRunId]);

  // Fetch full status (diff, QA, policy) whenever selected run changes
  useEffect(() => {
    if (!selectedRunId) return;
    let isCurrent = true;
    setLoadingStatus(true);
    setActionError(null);

    runsApi
      .getRunStatus(selectedRunId)
      .then((res: RunStatusResponse) => {
        if (isCurrent) {
          setActiveStatus(res);
        }
      })
      .catch((err: any) => {
        if (isCurrent) {
          setActionError(err.message || `Failed to fetch artifacts for run ${selectedRunId}`);
        }
      })
      .finally(() => {
        if (isCurrent) {
          setLoadingStatus(false);
        }
      });

    return () => {
      isCurrent = false;
    };
  }, [selectedRunId]);

  const handleCopy = (text: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (navigator?.clipboard?.writeText) {
      navigator.clipboard.writeText(text);
      setCopiedId(text);
      setTimeout(() => setCopiedId(null), 2000);
    }
  };

  const handleApprove = async (patchHash?: string) => {
    if (!selectedRunId) return;
    setActionError(null);
    try {
      await runsApi.resumeRun(selectedRunId, {
        approved: true,
        reviewer: 'HITL Reviewer',
        patch_hash: patchHash,
      });
      // Refresh pending queue after successful approval
      await refetch();
    } catch (err: any) {
      setActionError(err.message || 'Failed to approve changes.');
    }
  };

  const handleReject = async (reason: string, patchHash?: string) => {
    if (!selectedRunId) return;
    setActionError(null);
    try {
      await runsApi.resumeRun(selectedRunId, {
        approved: false,
        reviewer: 'HITL Reviewer',
        rejection_reason: reason,
        patch_hash: patchHash,
      });
      // Refresh pending queue after successful rejection
      await refetch();
    } catch (err: any) {
      setActionError(err.message || 'Failed to submit rejection.');
    }
  };

  const selectedRunRecord = runs.find((r) => r.run_id === selectedRunId);

  return (
    <div className="approval-hub-layout" data-testid="approval-hub-page">
      {listError && <ErrorAlert message={listError} onDismiss={() => refetch()} />}
      {actionError && <ErrorAlert message={actionError} onDismiss={() => setActionError(null)} />}

      {/* Engineering Masthead */}
      <div className="approval-hub-masthead">
        <div>
          <div className="approval-hub-title">
            <ShieldCheck size={18} color="var(--brand-primary)" />
            <span>HUMAN-IN-THE-LOOP APPROVAL DESK // SIGN-OFF GATE</span>
          </div>
          <p className="approval-hub-subtitle">
            Cryptographic review gate: authorize staged patches, verify policy AST invariants, and commit to target branch.
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              padding: '4px 10px',
              borderRadius: 'var(--radius-xs)',
              background: runs.length > 0 ? 'var(--warning-bg)' : 'var(--bg-surface-elevated)',
              border: `1px solid ${runs.length > 0 ? 'var(--warning-border)' : 'var(--border-subtle)'}`,
              color: runs.length > 0 ? 'var(--warning-text)' : 'var(--text-secondary)',
              fontWeight: 700,
            }}
          >
            <span>PENDING SIGN-OFF:</span>
            <span>{runs.length}</span>
          </div>

          <button
            onClick={() => refetch()}
            className="btn btn-secondary btn-sm"
            style={{ padding: '5px 10px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '6px' }}
            title="Refresh pending approval queue"
          >
            <RefreshCw size={12} className={listLoading ? 'spin' : ''} />
            <span>Refresh Queue</span>
          </button>
        </div>
      </div>

      {listLoading && !runs.length ? (
        <div style={{ padding: '60px 24px', textAlign: 'center' }}>
          <LoadingState message="Polling interrupt gate // checking pending approval states..." />
        </div>
      ) : runs.length === 0 ? (
        <div
          className="panel"
          style={{
            padding: '48px 24px',
            textAlign: 'center',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: '12px',
          }}
        >
          <div
            style={{
              width: '48px',
              height: '48px',
              borderRadius: '50%',
              backgroundColor: 'var(--success-bg)',
              border: '1px solid var(--success-border)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--success-text)',
            }}
          >
            <CheckCircle2 size={24} />
          </div>
          <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--text-primary)', margin: 0 }}>
            Approval Gate Cleared — No Runs Pending Sign-Off
          </h3>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', maxWidth: '440px', margin: 0 }}>
            All staged code modifications have been reviewed. The LangGraph interrupt queue is currently empty.
          </p>
          {onNavigateRuns && (
            <button
              onClick={onNavigateRuns}
              className="btn btn-secondary btn-sm"
              style={{ marginTop: '8px' }}
            >
              Browse Execution Ledger
            </button>
          )}
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {/* Pending Reviews Queue Strip */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <div
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '11px',
                color: 'var(--text-muted)',
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
              }}
            >
              <Layers size={13} />
              <span>SELECT ACTIVE STAGED RUN FOR REVIEW ({runs.length} QUEUED)</span>
            </div>

            <div className="approval-queue-strip" role="tablist" aria-label="Pending review runs">
              {runs.map((r: RunRecord) => {
                const isSelected = r.run_id === selectedRunId;
                return (
                  <button
                    key={r.run_id}
                    type="button"
                    role="tab"
                    aria-selected={isSelected}
                    onClick={() => setSelectedRunId(r.run_id)}
                    className={`approval-queue-card ${isSelected ? 'active' : ''}`}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                      <span
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: '11px',
                          fontWeight: 700,
                          color: isSelected ? 'var(--brand-primary)' : 'var(--text-primary)',
                        }}
                      >
                        {r.run_id.length > 20 ? `${r.run_id.slice(0, 18)}...` : r.run_id}
                      </span>
                      {r.risk_score != null && (
                        <span
                          style={{
                            fontSize: '9.5px',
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

                    <div
                      style={{
                        fontSize: '11.5px',
                        color: 'var(--text-secondary)',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                      title={r.user_message || 'No task message'}
                    >
                      {r.user_message || <span style={{ color: 'var(--text-muted)' }}>--</span>}
                    </div>

                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '6px',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '10.5px',
                        color: 'var(--text-muted)',
                      }}
                    >
                      <GitBranch size={11} color="var(--brand-primary)" />
                      <span>{r.branch || 'main'}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Active Run Context Banner */}
          {selectedRunRecord && (
            <div className="approval-evidence-banner">
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ color: 'var(--text-muted)' }}>RUN ID:</span>
                  <span style={{ color: 'var(--brand-primary)', fontWeight: 700 }}>
                    {selectedRunRecord.run_id}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => handleCopy(selectedRunRecord.run_id, e)}
                    className="btn btn-secondary btn-xs"
                    style={{ padding: '2px 4px', height: '18px', minWidth: '18px' }}
                    title="Copy full Run ID"
                    aria-label={`Copy run ID ${selectedRunRecord.run_id}`}
                  >
                    {copiedId === selectedRunRecord.run_id ? (
                      <Check size={10} color="var(--success-text)" />
                    ) : (
                      <Copy size={10} />
                    )}
                  </button>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                  <GitBranch size={12} color="var(--brand-primary)" />
                  <span style={{ color: 'var(--text-secondary)' }}>
                    {selectedRunRecord.branch || 'main'}
                  </span>
                </div>

                {selectedRunRecord.patch_hash && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <span style={{ color: 'var(--text-muted)' }}>SHA:</span>
                    <span style={{ color: 'var(--text-secondary)' }}>
                      {selectedRunRecord.patch_hash.slice(0, 12)}...
                    </span>
                    <button
                      type="button"
                      onClick={(e) => handleCopy(selectedRunRecord.patch_hash!, e)}
                      className="btn btn-secondary btn-xs"
                      style={{ padding: '2px 4px', height: '18px', minWidth: '18px' }}
                      title="Copy full patch hash"
                      aria-label="Copy patch hash"
                    >
                      {copiedId === selectedRunRecord.patch_hash ? (
                        <Check size={10} color="var(--success-text)" />
                      ) : (
                        <Copy size={10} />
                      )}
                    </button>
                  </div>
                )}
              </div>

              {onSelectRun && (
                <button
                  type="button"
                  onClick={() => onSelectRun(selectedRunRecord.run_id)}
                  className="btn btn-secondary btn-sm"
                  style={{ padding: '4px 10px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '5px' }}
                  title="Open full Run Detail Cockpit"
                >
                  <ExternalLink size={12} />
                  <span>Open in Cockpit ↗</span>
                </button>
              )}
            </div>
          )}

          {/* Staged Run Artifacts & Approval Decision Deck */}
          {loadingStatus ? (
            <div style={{ padding: '48px 24px', textAlign: 'center' }}>
              <LoadingState message="Fetching diff and sandbox QA artifacts from worker daemon..." />
            </div>
          ) : selectedRunId && activeStatus ? (
            <ApprovalPanel
              runId={selectedRunId}
              gitDiff={activeStatus.git_diff}
              qaResult={activeStatus.qa_result}
              policyResult={activeStatus.policy_result}
              onApprove={handleApprove}
              onReject={handleReject}
              canApprove={canApprove}
            />
          ) : null}
        </div>
      )}
    </div>
  );
};
