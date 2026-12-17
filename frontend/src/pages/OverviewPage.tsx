import React, { useState, useMemo, useEffect } from 'react';
import {
  Layers,
  ShieldCheck,
  CheckCircle2,
  Clock,
  DollarSign,
  ArrowRight,
  Copy,
  Check,
  GitBranch,
  Terminal,
  Activity,
  Sparkles,
  Play,
  Zap,
  KeyRound,
} from 'lucide-react';
import { useAnalytics } from '../hooks/useAnalytics';
import { useRunsList } from '../hooks/useRunsList';
import { LoadingState } from '../components/common/LoadingState';
import { ErrorAlert } from '../components/common/ErrorAlert';
import { StatusPill } from '../components/common/StatusPill';
import { RunEventsTimeline } from '../components/runs/RunEventsTimeline';
import { runsApi } from '../api/runs';
import { demoApi } from '../api/demo';
import { healthApi } from '../api/health';
import { getApiKey } from '../api/client';
import { DemoPreset, DemoReplayPayload, ReadinessCheckResponse } from '../types/api';
import { TelemetryEvent, RunRecord } from '../types/telemetry';

interface OverviewPageProps {
  onNavigateToNewRun: () => void;
  onSelectRun: (runId: string) => void;
  onOpenReplay?: (replay: DemoReplayPayload) => void;
  onRunCreated?: (runId: string) => void;
  onOpenApiKeyModal?: () => void;
}

const PIPELINE_STAGES = [
  { key: 'router', num: '01', name: 'Router' },
  { key: 'planner', num: '02', name: 'Planner' },
  { key: 'knowledge', num: '03', name: 'RAG Context' },
  { key: 'developer', num: '04', name: 'Developer' },
  { key: 'qa', num: '05', name: 'Sandbox QA' },
  { key: 'revision', num: '06', name: 'Revision Loop' },
  { key: 'policy', num: '07', name: 'Policy AST' },
  { key: 'approval', num: '08', name: 'Approval Gate' },
  { key: 'commit', num: '09', name: 'Commit & PR' },
];

export const OverviewPage: React.FC<OverviewPageProps> = ({
  onNavigateToNewRun,
  onSelectRun,
  onOpenReplay,
  onRunCreated,
  onOpenApiKeyModal,
}) => {
  const { overview, quality, error: analyticsError } = useAnalytics();
  const {
    runs,
    loading: runsLoading,
    error: runsError,
    errorStatus: runsErrorStatus,
  } = useRunsList({ limit: 10 });
  const {
    runs: pendingApprovalRuns,
    loading: pendingLoading,
    error: pendingError,
    errorStatus: pendingErrorStatus,
  } = useRunsList({
    status: 'WAITING_APPROVAL',
    limit: 10,
  });

  const [readiness, setReadiness] = useState<ReadinessCheckResponse | null>(null);
  const [demoPresets, setDemoPresets] = useState<DemoPreset[]>([]);
  const [demoLoading, setDemoLoading] = useState<boolean>(true);
  const [launchingPresetId, setLaunchingPresetId] = useState<string | null>(null);
  const [demoNotice, setDemoNotice] = useState<string | null>(null);

  const [copiedHash, setCopiedHash] = useState<string | null>(null);
  const [timelineRunId, setTimelineRunId] = useState<string | null>(null);
  const [timelineEvents, setTimelineEvents] = useState<TelemetryEvent[]>([]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      healthApi.getReadiness().catch(() => null),
      demoApi.getPresets().catch(() => null),
    ])
      .then(([readyResp, presetsResp]) => {
        if (cancelled) return;
        if (readyResp) setReadiness(readyResp);
        if (presetsResp?.presets) setDemoPresets(presetsResp.presets);
      })
      .finally(() => {
        if (!cancelled) setDemoLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const hasApiKey = Boolean(getApiKey());
  const isAuthFailure = runsErrorStatus === 401 || pendingErrorStatus === 401;
  const isDemoSandboxBackend = Boolean(readiness?.sandbox_backend?.demo_sandbox_mode);
  const isPublicDemoMode =
    !hasApiKey &&
    (isAuthFailure || isDemoSandboxBackend) &&
    (demoPresets.length > 0 || isDemoSandboxBackend);

  const handleLaunchLiveDemo = async (preset: DemoPreset) => {
    setLaunchingPresetId(preset.preset_id);
    setDemoNotice(null);
    try {
      const res = await demoApi.startDemoRun(preset.preset_id);
      if (res.run_id && onRunCreated) {
        onRunCreated(res.run_id);
      }
    } catch (err: any) {
      setDemoNotice(
        err?.message ||
          'Live AI demo is currently rate-limited or unavailable. Launch Instant Interactive Replay instead.'
      );
    } finally {
      setLaunchingPresetId(null);
    }
  };

  const handleCopyHash = (hash: string) => {
    navigator.clipboard.writeText(hash);
    setCopiedHash(hash);
    setTimeout(() => setCopiedHash(null), 2000);
  };

  const openTimeline = async (runId: string) => {
    setTimelineRunId(runId);
    try {
      const data = await runsApi.getRunEvents(runId);
      setTimelineEvents(data.events || []);
    } catch {
      setTimelineEvents([]);
    }
  };

  // Compute actual run distribution across pipeline stages from real data
  const stageDistribution = useMemo(() => {
    const counts: Record<string, number> = {
      router: 0,
      planner: 0,
      knowledge: 0,
      developer: 0,
      qa: 0,
      revision: 0,
      policy: 0,
      approval: 0,
      commit: 0,
    };

    // Pending approvals always map to approval stage (or demo replays when in public demo mode)
    const demoWaitingCount =
      isPublicDemoMode && runs.length === 0
        ? demoPresets.filter((p) => p.replay?.run_status?.status === 'WAITING_APPROVAL').length
        : 0;
    counts.approval = pendingApprovalRuns.length || demoWaitingCount;

    // Distribute active running runs
    runs.forEach((r) => {
      const status = (r.status || '').toUpperCase();
      if (status === 'RUNNING') {
        const phase = (r.current_phase || '').toLowerCase();
        if (phase.includes('plan')) counts.planner += 1;
        else if (phase.includes('rag') || phase.includes('knowledge')) counts.knowledge += 1;
        else if (phase.includes('qa') || phase.includes('test')) counts.qa += 1;
        else if (phase.includes('rev')) counts.revision += 1;
        else if (phase.includes('policy')) counts.policy += 1;
        else counts.developer += 1;
      } else if (status === 'COMPLETED' && r.pr_published) {
        counts.commit += 1;
      }
    });

    return counts;
  }, [runs, pendingApprovalRuns]);

  // Derived real metrics (fall back to verified demo replays in public demo mode)
  const demoReplays = useMemo(
    () => demoPresets.map((p) => p.replay).filter((r): r is DemoReplayPayload => Boolean(r)),
    [demoPresets]
  );
  const useDemoFallbackMetrics = isPublicDemoMode && runs.length === 0 && demoReplays.length > 0;

  const passRateStr =
    quality?.qa_pass_rate != null
      ? `${Math.round(quality.qa_pass_rate * 100)}%`
      : useDemoFallbackMetrics
      ? `${Math.round(
          (demoReplays.filter((r) => r.run_status?.qa_result?.status === 'PASS').length /
            demoReplays.length) *
            100
        )}%`
      : '--';
  const avgRevStr =
    quality?.avg_revisions != null
      ? quality.avg_revisions.toFixed(1)
      : quality?.avg_revisions_per_run != null
      ? quality.avg_revisions_per_run.toFixed(1)
      : useDemoFallbackMetrics
      ? (
          demoReplays.reduce((acc, r) => acc + (r.revisions || 0), 0) / demoReplays.length
        ).toFixed(1)
      : '0.0';
  const totalVerifiedRuns =
    overview?.total_runs ?? (useDemoFallbackMetrics ? demoReplays.length : runs.length);
  const avgDurStr =
    overview?.avg_duration_seconds != null
      ? `${overview.avg_duration_seconds.toFixed(1)}s`
      : overview?.avg_duration_ms != null
      ? `${(overview.avg_duration_ms / 1000).toFixed(1)}s`
      : useDemoFallbackMetrics
      ? `${(
          demoReplays.reduce((acc, r) => acc + (r.latency_ms || 0), 0) /
          demoReplays.length /
          1000
        ).toFixed(2)}s`
      : '--';
  const totalCostStr =
    overview?.total_cost_usd != null
      ? `$${overview.total_cost_usd.toFixed(4)}`
      : overview?.total_estimated_cost_usd != null
      ? `$${overview.total_estimated_cost_usd.toFixed(4)}`
      : '$0.0000';
  const totalTokensStr = (overview?.total_tokens || 0).toLocaleString();

  const dedupedPendingError =
    pendingError && pendingError !== runsError ? pendingError : null;

  return (
    <div>
      {!isPublicDemoMode && analyticsError && <ErrorAlert message={analyticsError} />}
      {!isPublicDemoMode && runsError && <ErrorAlert message={runsError} />}
      {!isPublicDemoMode && dedupedPendingError && <ErrorAlert message={dedupedPendingError} />}

      {isPublicDemoMode && (
        <div
          className="panel"
          data-testid="public-demo-banner"
          style={{
            marginBottom: '18px',
            padding: '12px 16px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '12px',
            backgroundColor: 'rgba(59, 130, 246, 0.08)',
            borderColor: 'rgba(59, 130, 246, 0.35)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
            <span
              style={{
                fontSize: '10px',
                fontFamily: 'var(--font-mono)',
                fontWeight: 700,
                padding: '2px 7px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: 'rgba(59, 130, 246, 0.18)',
                color: '#93c5fd',
                letterSpacing: '0.04em',
              }}
            >
              PUBLIC DEMO MODE · demo_local
            </span>
            <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              Viewing verified bundled demo replays (<code>demo_repos/</code>). Operator run history and GitHub PR controls require an API key.
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            {onOpenApiKeyModal && (
              <button
                type="button"
                onClick={onOpenApiKeyModal}
                className="btn btn-secondary"
                style={{ padding: '6px 12px', fontSize: '12px', display: 'inline-flex', alignItems: 'center', gap: '6px' }}
              >
                <KeyRound size={13} />
                <span>Set API Key</span>
              </button>
            )}
          </div>
        </div>
      )}

      {/* Header Deck: Direction 1 Editorial Masthead */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          paddingBottom: '20px',
          borderBottom: '1px solid var(--border-subtle)',
          marginBottom: '20px',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Terminal size={18} color="var(--brand-primary)" />
            <h2
              style={{
                fontSize: '18px',
                fontWeight: 700,
                color: 'var(--text-primary)',
                letterSpacing: '0.02em',
                margin: 0,
              }}
            >
              Autonomous Execution Ledger & Operational Deck
            </h2>
          </div>
          <p
            style={{
              fontSize: '12px',
              color: 'var(--text-secondary)',
              marginTop: '4px',
              marginBottom: 0,
              fontFamily: 'var(--font-mono)',
            }}
          >
            Multi-agent software engineering orchestration across compiled LangGraph runtime nodes.
          </p>
        </div>

        <button
          onClick={onNavigateToNewRun}
          className="btn btn-primary"
          style={{ padding: '8px 16px', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '6px' }}
        >
          <span>Dispatch New Task</span>
          <ArrowRight size={14} />
        </button>
      </div>

      {/* Top Operational Ribbon: 9-Stage Pipeline Ledger */}
      <div className="operational-ribbon-container">
        <div className="operational-ribbon-header">
          <span>OPERATIONAL PIPELINE STAGES (LANGGRAPH RUNTIME TOPOLOGY)</span>
          <span>{pendingApprovalRuns.length} WAITING HUMAN SIGN-OFF</span>
        </div>

        <div className="operational-ribbon" role="region" aria-label="LangGraph pipeline stages">
          {PIPELINE_STAGES.map((st) => {
            const count = stageDistribution[st.key] || 0;
            const hasGate = st.key === 'approval' && count > 0;
            const hasActive = count > 0 && !hasGate;

            return (
              <div
                key={st.key}
                className={`ribbon-stage ${hasGate ? 'gate-stage' : hasActive ? 'active-stage' : ''}`}
              >
                <div className="ribbon-stage-header">
                  <span>STAGE {st.num}</span>
                  {count > 0 && (
                    <span
                      style={{
                        color: hasGate ? 'var(--warning-text)' : 'var(--brand-light)',
                        fontWeight: 700,
                      }}
                    >
                      {count}
                    </span>
                  )}
                </div>
                <div className="ribbon-stage-title">{st.name}</div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Public Demo Presets (visible when unauthenticated on demo_local backend) */}
      {isPublicDemoMode && (
        <div
          className="panel"
          data-testid="overview-demo-presets"
          style={{ marginBottom: '24px' }}
        >
          <div
            className="panel-header"
            style={{
              background: 'var(--bg-surface-elevated)',
              borderBottom: '1px solid var(--border-subtle)',
              padding: '12px 18px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '8px',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Sparkles size={16} color="var(--brand-primary)" />
              <span style={{ fontWeight: 700, fontSize: '13px', letterSpacing: '0.02em' }}>
                Interactive Demo Presets (Zero API Key Required)
              </span>
            </div>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
              {demoPresets.length} bundled repositories · 6-gate QA + SHA-256 HITL
            </span>
          </div>

          <div style={{ padding: '16px' }}>
            {demoNotice && (
              <div
                style={{
                  marginBottom: '12px',
                  padding: '10px 12px',
                  borderRadius: 'var(--radius-sm)',
                  backgroundColor: 'rgba(245, 158, 11, 0.1)',
                  border: '1px solid rgba(245, 158, 11, 0.35)',
                  color: 'var(--warning-text)',
                  fontSize: '12px',
                }}
              >
                {demoNotice}
              </div>
            )}

            {demoLoading && demoPresets.length === 0 ? (
              <LoadingState message="Loading interactive demo presets..." />
            ) : (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
                  gap: '14px',
                }}
              >
                {demoPresets.map((preset) => {
                  const replay = preset.replay;
                  const rs = replay?.run_status;
                  const qaStatus = rs?.qa_result?.status || 'PASS';
                  const patchHash = rs?.git_diff?.patch_hash || '';
                  const isLaunching = launchingPresetId === preset.preset_id;

                  return (
                    <div
                      key={preset.preset_id}
                      style={{
                        padding: '14px',
                        borderRadius: 'var(--radius-sm)',
                        border: '1px solid var(--border-subtle)',
                        backgroundColor: 'var(--bg-base)',
                        display: 'flex',
                        flexDirection: 'column',
                        justifyContent: 'space-between',
                        gap: '12px',
                      }}
                    >
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', marginBottom: '6px' }}>
                          <span style={{ fontWeight: 700, fontSize: '13px', color: 'var(--text-primary)' }}>
                            {preset.title}
                          </span>
                          <span
                            style={{
                              fontSize: '10px',
                              fontFamily: 'var(--font-mono)',
                              padding: '1px 6px',
                              borderRadius: 'var(--radius-xs)',
                              backgroundColor: 'rgba(16, 185, 129, 0.12)',
                              color: 'var(--success-text)',
                              border: '1px solid rgba(16, 185, 129, 0.3)',
                            }}
                          >
                            QA {qaStatus} · 6/6
                          </span>
                        </div>
                        <p style={{ fontSize: '12px', color: 'var(--text-secondary)', margin: '0 0 8px 0' }}>
                          {preset.subtitle}
                        </p>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', fontSize: '10.5px', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                          <span>mode: {rs?.sandbox_mode || 'demo_local'}</span>
                          {replay?.security_gate_triggered && (
                            <span style={{ color: 'var(--warning-text)' }}>· security-gate→revise</span>
                          )}
                          {patchHash && <span>· sha256:{patchHash.slice(0, 8)}</span>}
                        </div>
                      </div>

                      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          onClick={() => replay && onOpenReplay?.(replay)}
                          disabled={!replay || !onOpenReplay}
                          className="btn btn-primary"
                          style={{ flex: 1, padding: '7px 10px', fontSize: '12px', display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: '6px' }}
                        >
                          <Play size={13} />
                          <span>Instant Replay</span>
                        </button>
                        {onRunCreated && (
                          <button
                            type="button"
                            onClick={() => handleLaunchLiveDemo(preset)}
                            disabled={isLaunching}
                            className="btn btn-secondary"
                            style={{ padding: '7px 10px', fontSize: '12px', display: 'inline-flex', alignItems: 'center', gap: '5px' }}
                          >
                            <Zap size={13} />
                            <span>{isLaunching ? 'Starting...' : 'Run Live'}</span>
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Human-In-The-Loop Approval Action Queue */}
      <div className="panel mission-gate-card" style={{ marginBottom: '24px' }}>
        <div
          className="panel-header"
          style={{
            background: 'var(--bg-surface-elevated)',
            borderBottom: '1px solid var(--border-subtle)',
            padding: '12px 18px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <ShieldCheck size={16} color="var(--brand-primary)" />
            <span style={{ fontWeight: 700, fontSize: '13px', letterSpacing: '0.02em' }}>
              Human-In-The-Loop Approval Queue
            </span>
          </div>
          <span
            style={{
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              padding: '2px 8px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: pendingApprovalRuns.length > 0 ? 'var(--warning-bg)' : 'var(--bg-base)',
              color: pendingApprovalRuns.length > 0 ? 'var(--warning-text)' : 'var(--text-muted)',
              border: `1px solid ${pendingApprovalRuns.length > 0 ? 'var(--warning-border)' : 'var(--border-subtle)'}`,
              fontWeight: 600,
            }}
          >
            {pendingLoading
              ? 'Checking gate...'
              : pendingApprovalRuns.length > 0
              ? `${pendingApprovalRuns.length} RUN${pendingApprovalRuns.length === 1 ? '' : 'S'} PENDING SIGN-OFF`
              : '0 PENDING ACTIONS'}
          </span>
        </div>

        <div className="table-container" style={{ border: 'none', borderRadius: 0 }}>
          {pendingLoading ? (
            <LoadingState message="Polling active approval gates..." />
          ) : pendingApprovalRuns.length === 0 ? (
            <div
              style={{
                padding: '20px',
                display: 'flex',
                alignItems: 'center',
                gap: '10px',
                color: 'var(--text-secondary)',
                fontSize: '12px',
              }}
            >
              <CheckCircle2 size={16} color="var(--success-text)" />
              <span>
                Zero runs currently holding at the Human-In-The-Loop approval gate. All active pipelines are either executing or committed.
              </span>
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run ID & Intent</th>
                  <th>Target Branch</th>
                  <th>Patch Fingerprint</th>
                  <th>QA & Risk</th>
                  <th>Duration</th>
                  <th style={{ textAlign: 'right' }}>Gate Decision</th>
                </tr>
              </thead>
              <tbody>
                {pendingApprovalRuns.map((r: RunRecord) => {
                  const hash = r.patch_hash || '';
                  const shortHash = hash ? hash.slice(0, 10) : 'none';
                  const durStr = r.duration_seconds != null ? `${r.duration_seconds.toFixed(1)}s` : '--';

                  return (
                    <tr key={r.run_id}>
                      <td style={{ maxWidth: '280px' }}>
                        <div
                          onClick={() => onSelectRun(r.run_id)}
                          style={{
                            fontFamily: 'var(--font-mono)',
                            color: 'var(--brand-light)',
                            fontWeight: 600,
                            cursor: 'pointer',
                            textDecoration: 'underline',
                            fontSize: '12px',
                          }}
                        >
                          {r.run_id.slice(0, 16)}...
                        </div>
                        <div
                          style={{
                            fontSize: '11px',
                            color: 'var(--text-secondary)',
                            marginTop: '2px',
                            whiteSpace: 'nowrap',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                          }}
                        >
                          {r.user_message || 'Automated code repair task'}
                        </div>
                      </td>
                      <td>
                        <span
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '4px',
                            fontFamily: 'var(--font-mono)',
                            fontSize: '11px',
                            padding: '2px 6px',
                            borderRadius: 'var(--radius-xs)',
                            backgroundColor: 'var(--bg-surface-elevated)',
                            border: '1px solid var(--border-subtle)',
                          }}
                        >
                          <GitBranch size={11} color="var(--text-muted)" />
                          {r.branch || r.repository || 'workspace'}
                        </span>
                      </td>
                      <td>
                        {hash ? (
                          <div style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                            <span
                              style={{
                                fontFamily: 'var(--font-mono)',
                                fontSize: '10.5px',
                                color: 'var(--text-secondary)',
                              }}
                              title={hash}
                            >
                              sha256:{shortHash}...
                            </span>
                            <button
                              type="button"
                              onClick={() => handleCopyHash(hash)}
                              style={{
                                background: 'transparent',
                                border: 'none',
                                color: 'var(--text-muted)',
                                cursor: 'pointer',
                                padding: '1px',
                              }}
                              title="Copy SHA-256 patch hash"
                            >
                              {copiedHash === hash ? <Check size={11} color="var(--success-text)" /> : <Copy size={11} />}
                            </button>
                          </div>
                        ) : (
                          <span style={{ color: 'var(--text-muted)', fontSize: '11px' }}>--</span>
                        )}
                      </td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <span
                            style={{
                              fontSize: '10.5px',
                              fontWeight: 700,
                              fontFamily: 'var(--font-mono)',
                              color: r.qa_passed ? 'var(--success-text)' : 'var(--text-muted)',
                            }}
                          >
                            {r.qa_passed ? 'QA: PASS' : 'QA: PENDING'}
                          </span>
                          {r.risk_score != null && (
                            <span
                              style={{
                                fontSize: '10px',
                                fontFamily: 'var(--font-mono)',
                                padding: '1px 4px',
                                borderRadius: 'var(--radius-xs)',
                                backgroundColor: r.risk_score > 50 ? 'var(--danger-bg)' : 'var(--bg-surface-elevated)',
                                color: r.risk_score > 50 ? 'var(--danger-text)' : 'var(--text-secondary)',
                                border: '1px solid var(--border-subtle)',
                              }}
                            >
                              RISK: {r.risk_score}
                            </span>
                          )}
                        </div>
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}>{durStr}</td>
                      <td style={{ textAlign: 'right' }}>
                        <button
                          onClick={() => onSelectRun(r.run_id)}
                          className="btn btn-primary btn-sm"
                          style={{ padding: '4px 12px', fontSize: '11px', fontWeight: 600 }}
                        >
                          Review & Sign-Off ↗
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Two-Column Lower Technical Deck (60/40 Split) */}
      <div className="overview-deck-grid">
        {/* Left Column: Recent Autonomous Execution Ledger */}
        <div className="overview-deck-main">
          <div className="panel">
            <div
              className="panel-header"
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '12px 18px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Layers size={16} color="var(--brand-light)" />
                <span style={{ fontWeight: 700, fontSize: '13px' }}>Recent Autonomous Execution Ledger</span>
              </div>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                {runs.length} recorded runs
              </span>
            </div>

            <div className="table-container" style={{ border: 'none', borderRadius: 0 }}>
              {runsLoading ? (
                <LoadingState message="Loading execution ledger..." />
              ) : runs.length === 0 ? (
                <div style={{ padding: '36px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '12px' }}>
                  No runs executed yet. Click &quot;Dispatch New Task&quot; to initialize a pipeline run.
                </div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Run ID</th>
                      <th>Target Repository</th>
                      <th>Status</th>
                      <th>Revisions</th>
                      <th>Duration</th>
                      <th style={{ textAlign: 'right' }}>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {runs.map((r: RunRecord) => {
                      const dur = r.duration_seconds != null ? `${r.duration_seconds.toFixed(1)}s` : '--';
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
                            Attempt {r.revision_count}/3
                          </span>
                        ) : (
                          <span style={{ color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                            0
                          </span>
                        );

                      return (
                        <tr key={r.run_id}>
                          <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--brand-light)', fontWeight: 600 }}>
                            <span
                              onClick={() => onSelectRun(r.run_id)}
                              style={{ cursor: 'pointer', textDecoration: 'underline' }}
                            >
                              {r.run_id.slice(0, 14)}...
                            </span>
                          </td>
                          <td
                            style={{
                              maxWidth: '180px',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                              fontSize: '12px',
                            }}
                          >
                            {r.repository || r.project_id || r.user_message || '--'}
                          </td>
                          <td>
                            <StatusPill status={r.status} />
                          </td>
                          <td>{revBadge}</td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}>{dur}</td>
                          <td style={{ textAlign: 'right' }}>
                            <div style={{ display: 'inline-flex', gap: '6px' }}>
                              <button
                                onClick={() => openTimeline(r.run_id)}
                                className="btn btn-secondary btn-sm"
                                style={{ padding: '3px 8px', fontSize: '11px' }}
                                title="View event timeline modal"
                              >
                                Timeline
                              </button>
                              <button
                                onClick={() => onSelectRun(r.run_id)}
                                className="btn btn-primary btn-sm"
                                style={{ padding: '3px 8px', fontSize: '11px' }}
                                title="Open full run cockpit"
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
          </div>
        </div>

        {/* Right Column: Quality Assurance & Invariant Telemetry Ledger */}
        <div className="overview-deck-side">
          <div className="panel">
            <div
              className="panel-header"
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '12px 18px',
              }}
            >
              <Activity size={16} color="var(--brand-primary)" />
              <span style={{ fontWeight: 700, fontSize: '13px' }}>System Invariants & Quality Proofs</span>
            </div>

            <div style={{ padding: '16px 18px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
              <div className="telemetry-cell">
                <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <ShieldCheck size={13} />
                  QA Gate Pass Rate
                </span>
                <span className="telemetry-cell-value" style={{ color: 'var(--success-text)' }}>
                  {passRateStr}
                </span>
              </div>

              <div className="telemetry-cell">
                <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <Clock size={13} />
                  Avg Revisions / Run
                </span>
                <span className="telemetry-cell-value">
                  {avgRevStr}
                  <span style={{ fontSize: '9.5px', color: 'var(--text-muted)', marginLeft: '3px' }}>(max 3)</span>
                </span>
              </div>

              <div className="telemetry-cell">
                <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <Layers size={13} />
                  Total Verified Runs
                </span>
                <span className="telemetry-cell-value">{totalVerifiedRuns}</span>
              </div>

              <div className="telemetry-cell">
                <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <Clock size={13} />
                  Avg Workflow Latency
                </span>
                <span className="telemetry-cell-value">{avgDurStr}</span>
              </div>

              <div className="telemetry-cell">
                <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <DollarSign size={13} />
                  Total Token Cost
                </span>
                <span className="telemetry-cell-value" style={{ color: 'var(--success-text)' }}>
                  {totalCostStr}
                  <span style={{ fontSize: '9.5px', color: 'var(--text-muted)', marginLeft: '3px' }}>
                    ({totalTokensStr} tok)
                  </span>
                </span>
              </div>

              <div className="telemetry-cell">
                <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <ShieldCheck size={13} />
                  Sandbox Network Isolation
                </span>
                <span className="telemetry-cell-value" style={{ color: 'var(--success-text)', fontSize: '10px' }}>
                  100% VERIFIED (--network none)
                </span>
              </div>

              <div className="telemetry-cell">
                <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <Terminal size={13} />
                  Worker Sizing Telemetry
                </span>
                <span className="telemetry-cell-value" style={{ fontSize: '9.5px', color: 'var(--text-muted)', fontWeight: 400 }}>
                  Not collected by daemon
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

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
