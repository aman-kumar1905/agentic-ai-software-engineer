import React, { useState, useMemo, useEffect } from 'react';
import {
  ArrowLeft,
  Square,
  GitPullRequest,
  ExternalLink,
  CheckCircle,
  AlertOctagon,
  RefreshCw,
  FileCode,
  GitBranch,
  Database,
  Cpu,
  ArrowRight,
  FastForward,
} from 'lucide-react';
import { useRunPolling } from '../hooks/useRunPolling';
import { runsApi } from '../api/runs';
import { DemoReplayPayload, RunStatusResponse } from '../types/api';
import { PipelineStepper } from '../components/runs/PipelineStepper';
import { LiveTerminal } from '../components/runs/LiveTerminal';
import { ApprovalPanel } from '../components/hitl/ApprovalPanel';
import { UnifiedDiffView } from '../components/hitl/UnifiedDiffView';
import { RevisionHistoryCard } from '../components/journal/RevisionHistoryCard';
import { StatusPill } from '../components/common/StatusPill';
import { ErrorAlert } from '../components/common/ErrorAlert';
import { Modal } from '../components/common/Modal';
import { evaluatePublishEligibility } from '../utils/publishEligibility';

interface RunDetailPageProps {
  runId: string;
  onBack: () => void;
  canApprove?: boolean;
  replay?: DemoReplayPayload | null;
}

export const RunDetailPage: React.FC<RunDetailPageProps> = ({
  runId,
  onBack,
  canApprove = true,
  replay = null,
}) => {
  const { runStatus: polledRunStatus, events: polledEvents, error, isPolling, refetch } = useRunPolling(
    replay ? null : runId
  );

  const [replayStepCount, setReplayStepCount] = useState<number>(() => (replay ? 1 : 0));
  const [replayOverrideStatus, setReplayOverrideStatus] = useState<string | null>(null);
  const [replayDecisionMsg, setReplayDecisionMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!replay) {
      setReplayStepCount(0);
      setReplayOverrideStatus(null);
      setReplayDecisionMsg(null);
      return;
    }
    const total = replay.events?.length || 0;
    setReplayStepCount(Math.min(1, total));
    setReplayOverrideStatus(null);
    setReplayDecisionMsg(null);
    if (total <= 1) return;

    const timer = setInterval(() => {
      setReplayStepCount((prev) => {
        if (prev >= total) {
          clearInterval(timer);
          return total;
        }
        return prev + 1;
      });
    }, 160);
    return () => clearInterval(timer);
  }, [replay]);

  const replayFinished = Boolean(replay && replayStepCount >= (replay.events?.length || 0));

  const runStatus: RunStatusResponse | null = useMemo(() => {
    if (!replay) return polledRunStatus;
    if (!replayFinished) {
      const visible = replay.events.slice(0, replayStepCount);
      const lastNode = [...visible].reverse().find((e) => e.node)?.node || replay.run_status.current_node;
      return {
        ...replay.run_status,
        status: 'RUNNING',
        current_node: lastNode,
        sandbox_mode: replay.run_status.sandbox_mode || 'demo_local',
      };
    }
    return {
      ...replay.run_status,
      status: replayOverrideStatus || replay.run_status.status,
      sandbox_mode: replay.run_status.sandbox_mode || 'demo_local',
    };
  }, [replay, replayFinished, replayStepCount, replayOverrideStatus, polledRunStatus]);

  const events = useMemo(() => {
    if (!replay) return polledEvents;
    return (replay.events || []).slice(0, replayStepCount);
  }, [replay, replayStepCount, polledEvents]);

  const [cancelModalOpen, setCancelModalOpen] = useState(false);
  const [cancelReason, setCancelReason] = useState('');
  const [cancelling, setCancelling] = useState(false);
  const [cancelError, setCancelError] = useState<string | null>(null);

  const [prModalOpen, setPrModalOpen] = useState(false);
  const [prRepo, setPrRepo] = useState('');
  const [prTitle, setPrTitle] = useState('');
  const [prBaseBranch, setPrBaseBranch] = useState('main');
  const [prIsDraft, setPrIsDraft] = useState(true);
  const [publishingPr, setPublishingPr] = useState(false);
  const [prSuccessUrl, setPrSuccessUrl] = useState<string | null>(null);
  const [prError, setPrError] = useState<string | null>(null);

  const handleCancelRun = async () => {
    setCancelling(true);
    setCancelError(null);
    try {
      await runsApi.cancelRun(runId, { reason: cancelReason || 'Cancelled via Control Plane' });
      setCancelModalOpen(false);
      refetch();
    } catch (err: any) {
      setCancelError(err.message || 'Failed to cancel run.');
    } finally {
      setCancelling(false);
    }
  };

  const handleApprove = async (patchHash?: string) => {
    if (replay) {
      const expectedHash = replay.run_status.git_diff?.patch_hash;
      if (expectedHash && patchHash && patchHash !== expectedHash) {
        throw new Error('SHA-256 patch hash mismatch in replay verification.');
      }
      setReplayOverrideStatus('COMPLETED');
      setReplayDecisionMsg(
        `Simulated HITL approval accepted cleanly (verified SHA-256 ${expectedHash?.slice(0, 12) || ''}...).`
      );
      return;
    }
    await runsApi.resumeRun(runId, {
      approved: true,
      reviewer: 'Control Plane Reviewer',
      patch_hash: patchHash,
    });
    refetch();
  };

  const handleReject = async (reason: string, patchHash?: string) => {
    if (replay) {
      setReplayOverrideStatus('CANCELLED');
      setReplayDecisionMsg(`Simulated HITL rejection recorded cleanly (${reason || 'rejected in demo replay'}).`);
      return;
    }
    await runsApi.resumeRun(runId, {
      approved: false,
      reviewer: 'Control Plane Reviewer',
      rejection_reason: reason,
      patch_hash: patchHash,
    });
    refetch();
  };

  const handlePublishPR = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prRepo.trim()) {
      setPrError('Target repository name (owner/repo) is required.');
      return;
    }
    setPublishingPr(true);
    setPrError(null);
    try {
      const res = await runsApi.publishPR(runId, {
        repo_full_name: prRepo.trim(),
        title: prTitle.trim() || undefined,
        base_branch: prBaseBranch.trim() || 'main',
        draft: prIsDraft,
      });
      setPrSuccessUrl(res.pr_url);
    } catch (err: any) {
      setPrError(err.message || 'Failed to publish Pull Request.');
    } finally {
      setPublishingPr(false);
    }
  };

  const status = runStatus?.status || 'RUNNING';
  const isTerminal = ['COMPLETED', 'FAILED', 'CANCELLED', 'BLOCKED'].includes(status.toUpperCase());
  const canCancel = !replay && !isTerminal && status !== 'CANCEL_REQUESTED' && status !== 'CANCELLING';
  const publishEligibility = replay
    ? { status: 'NOT_ELIGIBLE' as const, canPublish: false, publishedUrl: null, publishedNumber: null }
    : evaluatePublishEligibility(runStatus, events);
  const canPublish = publishEligibility.canPublish;

  // Extract factual revision count from recorded events
  const revisionCount = useMemo(() => {
    const revEvents = events.filter(
      (e) =>
        e.event_type === 'REVISION_COMPLETED' ||
        e.event_type === 'TELEMETRYEVENT.REVISION_COMPLETED'
    );
    if (revEvents.length === 0) return 0;
    const last = revEvents[revEvents.length - 1];
    const count = last.safe_metadata?.revision_count ?? last.details?.revision_count;
    return typeof count === 'number' && count > 0 ? count : revEvents.length;
  }, [events]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Top Navigation Bar */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <button onClick={onBack} className="btn btn-secondary btn-sm">
          <ArrowLeft size={14} />
          <span>Back to Runs</span>
        </button>

        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <button onClick={refetch} className="btn btn-secondary btn-sm" title="Refresh status">
            <RefreshCw size={13} />
            <span>Refresh</span>
          </button>

          {canCancel && (
            <button
              onClick={() => setCancelModalOpen(true)}
              className="btn btn-danger btn-sm"
            >
              <Square size={13} />
              <span>Cancel Run</span>
            </button>
          )}

          {publishEligibility.status === 'ALREADY_PUBLISHED' && publishEligibility.publishedUrl && (
            <a
              href={publishEligibility.publishedUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-secondary btn-sm"
              title="View published Pull Request on GitHub"
            >
              <GitPullRequest size={13} color="var(--success-text)" />
              <span>PR #{publishEligibility.publishedNumber || 'View'} ↗</span>
            </a>
          )}

          {canPublish && (
            <button
              onClick={() => {
                setPrRepo(runStatus?.git_diff?.branch_name ? '' : '');
                setPrModalOpen(true);
              }}
              className="btn btn-primary btn-sm"
            >
              <GitPullRequest size={13} />
              <span>Publish GitHub PR</span>
            </button>
          )}
        </div>
      </div>

      {error && <ErrorAlert message={error} />}

      {replay && (
        <div
          className="alert alert-info"
          data-testid="interactive-replay-banner"
          style={{
            marginBottom: 0,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '12px',
            flexWrap: 'wrap',
          }}
        >
          <span style={{ fontSize: '12px' }}>
            <strong>Instant Interactive Replay ({replay.preset_id}):</strong> Stepping through captured Phase 2 run
            ({replayStepCount}/{replay.events.length} events).
            {replayDecisionMsg ? ` ${replayDecisionMsg}` : ''}
          </span>
          {!replayFinished && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setReplayStepCount(replay.events.length)}
            >
              <FastForward size={13} />
              <span>Skip to HITL Approval</span>
            </button>
          )}
        </div>
      )}

      {/* Run Header Info Panel */}
      <div className="panel" style={{ marginBottom: 0 }}>
        <div className="panel-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap', minWidth: 0 }}>
            <span className="break-anywhere" style={{ fontSize: '15px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>
              {runId}
            </span>
            <StatusPill status={status} />
            {runStatus?.git_diff?.branch_name && (
              <span
                className="break-anywhere"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '4px',
                  fontSize: '11px',
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--text-secondary)',
                  backgroundColor: 'var(--bg-surface-elevated)',
                  padding: '2px 8px',
                  borderRadius: 'var(--radius-xs)',
                  border: '1px solid var(--border-subtle)',
                  maxWidth: '100%',
                }}
              >
                <GitBranch size={11} color="var(--brand-light)" style={{ flexShrink: 0 }} />
                <span className="break-anywhere">{runStatus.git_diff.branch_name}</span>
              </span>
            )}
          </div>

          <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
            {isPolling ? (
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', color: 'var(--brand-light)' }}>
                <span style={{ width: '6px', height: '6px', borderRadius: '50%', backgroundColor: 'var(--brand-light)', animation: 'pulseGlow 1.5s infinite' }} />
                Authoritative Polling Active
              </span>
            ) : (
              <span>Terminal State Reached</span>
            )}
          </div>
        </div>

        <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {runStatus?.error_summary && (
            <div className="alert alert-danger" style={{ marginBottom: 0 }}>
              <AlertOctagon size={16} />
              <div>
                <strong>Execution Failure:</strong> {runStatus.error_summary}
              </div>
            </div>
          )}

          {publishEligibility.status === 'REJECTED' && (
            <div className="alert alert-warning" style={{ marginBottom: 0 }}>
              <AlertOctagon size={16} />
              <div>
                <strong>Review Decision:</strong> Proposed changes were rejected during Human-In-The-Loop review. Workspace has been safely cleaned up.
              </div>
            </div>
          )}

          {/* Stepper Visualizer */}
          <PipelineStepper
            currentNode={runStatus?.current_node}
            status={status}
            prNumber={runStatus?.pr_number}
            prUrl={runStatus?.pr_url}
            prStatus={runStatus?.pr_status}
            revisionCount={revisionCount}
          />
        </div>
      </div>

      {/* Mission Control Responsive Cockpit: 60/40 Split Deck */}
      <div className="cockpit-grid">
        {/* Left Column (60%): Editorial Journal, Verification Gates & Diffs */}
        <div className="cockpit-journal-col">
          {/* Human-in-the-loop Gate when WAITING_APPROVAL */}
          {status.toUpperCase() === 'WAITING_APPROVAL' && (
            <ApprovalPanel
              runId={runId}
              gitDiff={runStatus?.git_diff}
              qaResult={runStatus?.qa_result}
              policyResult={runStatus?.policy_result}
              onApprove={handleApprove}
              onReject={handleReject}
              canApprove={canApprove}
            />
          )}

          {/* Committed Code Changes Inspection (when completed/terminal with valid diff) */}
          {status.toUpperCase() !== 'WAITING_APPROVAL' &&
            runStatus?.git_diff &&
            !runStatus.git_diff.is_no_op && (
              <div
                className="panel"
                style={{
                  border: '1px solid var(--border-default)',
                  borderRadius: 'var(--radius-lg)',
                  background: 'var(--bg-surface)',
                  overflow: 'hidden',
                  marginBottom: 0,
                  boxShadow: 'var(--shadow-sm)',
                }}
              >
                <div
                  className="panel-header"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '12px 18px',
                    background: 'var(--bg-surface-elevated)',
                    borderBottom: '1px solid var(--border-subtle)',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <FileCode size={16} color="var(--brand-light)" />
                    <span style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)' }}>
                      Committed Code Changes
                    </span>
                  </div>
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '11px',
                      color: 'var(--text-muted)',
                      padding: '2px 8px',
                      borderRadius: 'var(--radius-xs)',
                      backgroundColor: 'var(--bg-base)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    Branch: {runStatus.git_diff.branch_name}
                  </span>
                </div>
                <div style={{ padding: '16px 18px' }}>
                  <UnifiedDiffView
                    diffText={runStatus.git_diff.unified_diff || ''}
                    patchHash={runStatus.git_diff.patch_hash}
                    filesChanged={runStatus.git_diff.files_changed || []}
                    linesAdded={runStatus.git_diff.lines_added || 0}
                    linesDeleted={runStatus.git_diff.lines_deleted || 0}
                  />
                </div>
              </div>
            )}

          {/* Autonomous Revision History Journal */}
          <RevisionHistoryCard events={events} qaResult={runStatus?.qa_result} />

          {/* RAG Context & Retrieval Evaluator Panel */}
          <div className="panel" data-testid="rag-context-panel" style={{ marginBottom: 0 }}>
            <div className="panel-header">
              <div className="panel-title">
                <Database size={15} color="var(--brand-light)" />
                <span>RAG Context &amp; Retrieval Evaluator</span>
              </div>
              {runStatus?.rag_context?.rag_evaluation?.status && (
                <span
                  style={{
                    fontSize: '11px',
                    fontFamily: 'var(--font-mono)',
                    color:
                      runStatus.rag_context.rag_evaluation.status === 'RAG_RETRIEVAL_SUCCESS'
                        ? 'var(--success-text)'
                        : 'var(--warning-text, #fbbf24)',
                  }}
                >
                  {runStatus.rag_context.rag_evaluation.status}
                  {typeof runStatus.rag_context.rag_evaluation.confidence === 'number'
                    ? ` (${(runStatus.rag_context.rag_evaluation.confidence * 100).toFixed(0)}%)`
                    : ''}
                </span>
              )}
            </div>
            <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
              {runStatus?.rag_context?.query_rewrites && runStatus.rag_context.query_rewrites.length > 0 && (
                <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
                  <strong>Query Rewrites:</strong>{' '}
                  {runStatus.rag_context.query_rewrites.join(' • ')}
                </div>
              )}

              {runStatus?.rag_context?.chunks && runStatus.rag_context.chunks.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {runStatus.rag_context.chunks.map((chunk, idx) => (
                    <div
                      key={`${chunk.file_path}-${idx}`}
                      style={{
                        padding: '8px 10px',
                        borderRadius: 'var(--radius-sm)',
                        backgroundColor: 'var(--bg-surface-elevated)',
                        border: '1px solid var(--border-subtle)',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                        <span style={{ fontSize: '12px', fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--text-primary)' }}>
                          {chunk.file_path}
                          {chunk.symbol_name ? ` :: ${chunk.symbol_name}` : ''}
                        </span>
                        {typeof chunk.rrf_score === 'number' && (
                          <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: 'var(--brand-light)' }}>
                            RRF {chunk.rrf_score.toFixed(4)}
                          </span>
                        )}
                      </div>
                      {chunk.snippet && (
                        <pre
                          style={{
                            margin: '6px 0 0',
                            fontSize: '11px',
                            color: 'var(--text-secondary)',
                            whiteSpace: 'pre-wrap',
                            wordBreak: 'break-word',
                            maxHeight: '90px',
                            overflow: 'auto',
                          }}
                        >
                          {chunk.snippet}
                        </pre>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  No retrieved code chunks recorded for this run.
                </span>
              )}
            </div>
          </div>

          {/* Per-Node LLM & Failover Telemetry Panel */}
          <div className="panel" data-testid="node-telemetry-panel" style={{ marginBottom: 0 }}>
            <div className="panel-header">
              <div className="panel-title">
                <Cpu size={15} color="var(--brand-light)" />
                <span>Per-Node LLM &amp; Failover Telemetry</span>
              </div>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                {runStatus?.node_telemetry?.length || 0} node execution(s)
              </span>
            </div>
            <div className="panel-body">
              {runStatus?.node_telemetry && runStatus.node_telemetry.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {runStatus.node_telemetry.map((rec, idx) => (
                    <div
                      key={`${rec.node}-${idx}`}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        flexWrap: 'wrap',
                        gap: '8px',
                        padding: '8px 10px',
                        borderRadius: 'var(--radius-sm)',
                        backgroundColor: 'var(--bg-surface-elevated)',
                        border: rec.fallback_triggered
                          ? '1px solid var(--warning-text, #f59e0b)'
                          : '1px solid var(--border-subtle)',
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                        <span style={{ fontSize: '12px', fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--text-primary)' }}>
                          {rec.node}
                        </span>
                        <span style={{ fontSize: '11px', color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
                          {(rec.provider || 'deterministic')} / {(rec.model || 'n/a')}
                        </span>
                        {rec.fallback_triggered && rec.fallback_chain && rec.fallback_chain.length > 0 && (
                          <span
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '4px',
                              fontSize: '10px',
                              fontWeight: 700,
                              padding: '2px 6px',
                              borderRadius: 'var(--radius-xs)',
                              backgroundColor: 'rgba(245, 158, 11, 0.15)',
                              color: '#fbbf24',
                            }}
                          >
                            FAILOVER: {rec.fallback_chain.join(' -> ')}
                            <ArrowRight size={10} />
                          </span>
                        )}
                      </div>
                      <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                        {typeof rec.duration_ms === 'number' ? `${rec.duration_ms.toFixed(1)} ms` : '—'}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Per-node LLM telemetry populates as workflow nodes complete.
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Right Column (40%): Live Telemetry Terminal Deck */}
        <div className="cockpit-terminal-col">
          <LiveTerminal events={events} status={status} sandboxMode={runStatus?.sandbox_mode} />
        </div>
      </div>

      {/* Cancellation Confirmation Modal */}
      <Modal
        isOpen={cancelModalOpen}
        onClose={() => setCancelModalOpen(false)}
        title="Request Run Cancellation"
        subtitle={`Terminates background worker for run: ${runId}`}
        footer={
          <>
            <button
              onClick={() => setCancelModalOpen(false)}
              className="btn btn-secondary btn-sm"
              disabled={cancelling}
            >
              Dismiss
            </button>
            <button
              onClick={handleCancelRun}
              className="btn btn-danger btn-sm"
              disabled={cancelling}
            >
              {cancelling ? 'Cancelling...' : 'Confirm Cancellation'}
            </button>
          </>
        }
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          {cancelError && <ErrorAlert message={cancelError} />}
          <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
            Are you sure you want to stop this engineering run? The agent runner and active sandboxes will be safely cancelled, workspace locks released, and terminal cancellation status recorded in the audit trail.
          </p>
          <div className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label" htmlFor="cancel-reason">
              Reason for Cancellation (Audit Context)
            </label>
            <input
              id="cancel-reason"
              type="text"
              className="form-input"
              placeholder="e.g. Directive outdated, duplicate run, priority changed..."
              value={cancelReason}
              onChange={(e) => setCancelReason(e.target.value)}
            />
          </div>
        </div>
      </Modal>

      {/* Publish GitHub PR Modal */}
      <Modal
        isOpen={prModalOpen}
        onClose={() => {
          setPrModalOpen(false);
          setPrSuccessUrl(null);
          setPrError(null);
        }}
        title="Publish GitHub Pull Request"
        subtitle={`Creates or reconciles Pull Request on GitHub for run: ${runId}`}
      >
        {prSuccessUrl ? (
          <div style={{ textAlign: 'center', padding: '20px 0', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '12px' }}>
            <CheckCircle size={36} color="var(--success-text)" />
            <h4 style={{ fontSize: '16px', fontWeight: 600, color: 'var(--text-primary)' }}>
              Pull Request Successfully Published!
            </h4>
            <a
              href={prSuccessUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-primary"
              style={{ marginTop: '8px' }}
            >
              <span>Open PR on GitHub</span>
              <ExternalLink size={14} />
            </a>
          </div>
        ) : (
          <form onSubmit={handlePublishPR} style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            {prError && <ErrorAlert message={prError} />}

            <div className="form-group">
              <label className="form-label" htmlFor="pr-repo">
                Target Repository (owner/repo)
              </label>
              <input
                id="pr-repo"
                type="text"
                className="form-input"
                placeholder="e.g. owner/repo"
                value={prRepo}
                onChange={(e) => setPrRepo(e.target.value)}
                required
              />
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="pr-title">
                Custom PR Title (Optional)
              </label>
              <input
                id="pr-title"
                type="text"
                className="form-input"
                placeholder="e.g. fix: automated agent patch"
                value={prTitle}
                onChange={(e) => setPrTitle(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="pr-base-branch">
                Base Target Branch
              </label>
              <input
                id="pr-base-branch"
                type="text"
                className="form-input"
                placeholder="main"
                value={prBaseBranch}
                onChange={(e) => setPrBaseBranch(e.target.value)}
              />
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', padding: '6px 0' }}>
              <input
                id="pr-draft"
                type="checkbox"
                checked={prIsDraft}
                onChange={(e) => setPrIsDraft(e.target.checked)}
                style={{ accentColor: 'var(--brand-primary)', width: '16px', height: '16px' }}
              />
              <label htmlFor="pr-draft" style={{ fontSize: '12px', color: 'var(--text-secondary)', cursor: 'pointer' }}>
                Open Pull Request in Draft mode
              </label>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px', marginTop: '10px' }}>
              <button
                type="button"
                onClick={() => setPrModalOpen(false)}
                className="btn btn-secondary btn-sm"
                disabled={publishingPr}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="btn btn-primary btn-sm"
                disabled={publishingPr || !prRepo.trim()}
              >
                {publishingPr ? 'Publishing PR...' : 'Publish PR'}
              </button>
            </div>
          </form>
        )}
      </Modal>
    </div>
  );
};
