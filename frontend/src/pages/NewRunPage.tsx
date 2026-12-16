import React, { useEffect, useState } from 'react';
import { Play, Sparkles, Zap, Shield, Clock } from 'lucide-react';
import { runsApi } from '../api/runs';
import { repositoriesApi } from '../api/repositories';
import { demoApi } from '../api/demo';
import { DemoPreset, DemoReplayPayload } from '../types/api';
import { ErrorAlert } from '../components/common/ErrorAlert';

interface NewRunPageProps {
  onRunCreated: (runId: string) => void;
  onOpenReplay?: (replay: DemoReplayPayload) => void;
}

export const NewRunPage: React.FC<NewRunPageProps> = ({ onRunCreated, onOpenReplay }) => {
  const [presets, setPresets] = useState<DemoPreset[]>([]);
  const [loadingPresets, setLoadingPresets] = useState(true);
  const [remainingQuota, setRemainingQuota] = useState<number | null>(null);
  const [rateLimitMax, setRateLimitMax] = useState<number>(5);
  const [demoNotice, setDemoNotice] = useState<{ message: string; fallbackPreset?: DemoPreset } | null>(null);
  const [launchingPresetId, setLaunchingPresetId] = useState<string | null>(null);

  const [repo, setRepo] = useState('');
  const [taskMessage, setTaskMessage] = useState('');
  const [projectId, setProjectId] = useState('');
  const [useIdempotency, setUseIdempotency] = useState(false);
  const [idempotencyKey, setIdempotencyKey] = useState('');

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    demoApi
      .getPresets()
      .then((res) => {
        if (cancelled) return;
        setPresets(res.presets || []);
        setRemainingQuota(res.remaining_quota);
        setRateLimitMax(res.rate_limit_per_hour || 5);
      })
      .catch(() => {
        if (!cancelled) setPresets([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingPresets(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleInstantReplay = (preset: DemoPreset) => {
    if (!preset.replay) {
      setError(`Replay snapshot is unavailable for '${preset.preset_id}'.`);
      return;
    }
    setDemoNotice(null);
    if (onOpenReplay) {
      onOpenReplay(preset.replay);
    }
  };

  const handleLiveDemoRun = async (preset: DemoPreset) => {
    setLaunchingPresetId(preset.preset_id);
    setDemoNotice(null);
    setError(null);
    try {
      const res = await demoApi.startDemoRun(preset.preset_id);
      setRemainingQuota(res.remaining_quota);
      if (res.run_id) {
        onRunCreated(res.run_id);
      }
    } catch (err: any) {
      if (err?.status === 429) {
        setRemainingQuota(0);
        setDemoNotice({
          message:
            err.message ||
            'Live demo rate limit reached (5 runs/hour per IP). Switch to Instant Interactive Replay with zero wait.',
          fallbackPreset: preset,
        });
      } else {
        setDemoNotice({
          message:
            err?.message ||
            'Live AI demo is currently unavailable on this host. You can still launch Instant Interactive Replay.',
          fallbackPreset: preset,
        });
      }
    } finally {
      setLaunchingPresetId(null);
    }
  };

  const generateKey = () => {
    setIdempotencyKey(`idem_${Math.random().toString(36).substring(2, 12)}`);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!taskMessage.trim()) {
      setError('Please provide a task or issue description for the autonomous agent.');
      return;
    }

    const trimmedRepo = repo.trim();
    if (!trimmedRepo) {
      setError('Please provide a valid GitHub repository in "owner/repository" format accessible to your credentials.');
      return;
    }

    setSubmitting(true);
    setError(null);

    try {
      const derivedProjectId = projectId.trim() || trimmedRepo.split('/')[1] || trimmedRepo;

      // Register/authorize the target repository for this tenant before
      // dispatching the run - the backend only clones a repository into
      // the run's workspace (_ensure_workspace_provisioned) once it has
      // been registered for the caller's organization.
      await repositoriesApi.register({ repo_full_name: trimmedRepo });

      const res = await runsApi.createRun(
        {
          user_message: taskMessage.trim(),
          project_id: derivedProjectId,
          // The backend resolves/authorizes a registered repository by this
          // exact full "org/repo" identifier (see tenant_manager.
          // authorize_repository_access) - send it verbatim, never derived
          // or truncated, so workspace provisioning can find it. Omitted
          // entirely when there's no repository name to report, rather than
          // sending a fabricated/empty value.
          repository_id: trimmedRepo || undefined,
          metadata: {
            github_repo: trimmedRepo,
            triggered_by: 'control_plane_ui',
            timestamp: new Date().toISOString(),
          },
        },
        useIdempotency && idempotencyKey.trim() ? idempotencyKey.trim() : undefined
      );

      if (res.run_id) {
        onRunCreated(res.run_id);
      } else {
        throw new Error('Run created but no run_id returned by gateway.');
      }
    } catch (err: any) {
      setError(err.message || 'Failed to dispatch autonomous run.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div style={{ maxWidth: '920px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Interactive Recruiter Demo Section */}
      <div className="panel" data-testid="recruiter-demo-section">
        <div className="panel-header">
          <div className="panel-title">
            <Zap size={16} color="var(--brand-light)" />
            <span>Interactive Recruiter Demo (No API Key Required)</span>
          </div>
          <span
            style={{
              fontSize: '11px',
              color: 'var(--text-secondary)',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
            }}
          >
            <Clock size={12} color="var(--brand-light)" />
            {remainingQuota !== null
              ? `Live AI Quota: ${remainingQuota}/${rateLimitMax} runs remaining this hour`
              : 'Instant Replay + Restricted Sandbox Live AI'}
          </span>
        </div>

        <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          {demoNotice && (
            <div
              className="alert alert-warning"
              style={{
                marginBottom: 0,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '12px',
                flexWrap: 'wrap',
              }}
            >
              <span style={{ fontSize: '12px' }}>{demoNotice.message}</span>
              {demoNotice.fallbackPreset?.replay && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => handleInstantReplay(demoNotice.fallbackPreset!)}
                >
                  Open Instant Replay Instead
                </button>
              )}
            </div>
          )}

          {loadingPresets ? (
            <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Loading bundled sample repositories...</div>
          ) : presets.length === 0 ? (
            <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Bundled demo presets unavailable cleanly — start the FastAPI backend to load interactive replays.
            </div>
          ) : (
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))',
                gap: '14px',
              }}
            >
              {presets.map((preset) => (
                <div
                  key={preset.preset_id}
                  data-testid={`demo-preset-card-${preset.preset_id}`}
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between',
                    gap: '12px',
                    padding: '14px',
                    borderRadius: 'var(--radius-md)',
                    backgroundColor: 'var(--bg-surface-elevated)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                      <span
                        style={{
                          fontSize: '10px',
                          fontWeight: 700,
                          textTransform: 'uppercase',
                          letterSpacing: '0.04em',
                          color: 'var(--brand-light)',
                        }}
                      >
                        {preset.category}
                      </span>
                      <span style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                        {preset.preset_id}
                      </span>
                    </div>

                    <h4 style={{ margin: 0, fontSize: '14px', fontWeight: 700, color: 'var(--text-primary)' }}>
                      {preset.title}
                    </h4>
                    <p style={{ margin: 0, fontSize: '12px', color: 'var(--text-secondary)', lineHeight: 1.4 }}>
                      {preset.subtitle}
                    </p>
                    <ul style={{ margin: '4px 0 0', paddingLeft: '16px', fontSize: '11px', color: 'var(--text-muted)' }}>
                      {preset.highlights.map((h) => (
                        <li key={h}>{h}</li>
                      ))}
                    </ul>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={!preset.replay}
                      onClick={() => handleInstantReplay(preset)}
                    >
                      <Play size={13} />
                      <span>Instant Interactive Replay</span>
                    </button>

                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={launchingPresetId === preset.preset_id}
                      onClick={() => handleLiveDemoRun(preset)}
                    >
                      <Shield size={13} />
                      <span>
                        {launchingPresetId === preset.preset_id ? 'Launching Live Run...' : 'Run Live with AI'}
                      </span>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <Play size={16} color="var(--brand-light)" />
            <span>Configure Autonomous Engineering Run</span>
          </div>
          <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
            Dispatches asynchronous LangGraph execution
          </span>
        </div>

        <div className="panel-body">
          {error && <ErrorAlert message={error} onDismiss={() => setError(null)} />}

          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <label className="form-label" htmlFor="repo-input">
                Target GitHub Repository
              </label>
              <input
                id="repo-input"
                type="text"
                className="form-input"
                placeholder="e.g. organization/repository"
                value={repo}
                onChange={(e) => setRepo(e.target.value)}
                required
              />
              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                Target GitHub repository in "owner/repo" format. Must be an existing repository accessible to your configured GitHub credentials.
              </span>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="task-message">
                Task Directive / Issue Description
              </label>
              <textarea
                id="task-message"
                className="form-textarea"
                placeholder="Describe the software engineering task, bug to resolve, or feature to implement..."
                value={taskMessage}
                onChange={(e) => setTaskMessage(e.target.value)}
                rows={5}
                required
              />
              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                The Router agent will analyze this directive and determine if Planning, RAG context, or revision loops are required.
              </span>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="project-id-input">
                Workspace Project Identifier (Optional)
              </label>
              <input
                id="project-id-input"
                type="text"
                className="form-input"
                placeholder="e.g. core-service (defaults to repository name)"
                value={projectId}
                onChange={(e) => setProjectId(e.target.value)}
              />
            </div>

            {/* Idempotency Key Protection */}
            <div
              style={{
                padding: '12px 14px',
                borderRadius: 'var(--radius-md)',
                backgroundColor: 'var(--bg-surface-elevated)',
                border: '1px solid var(--border-subtle)',
                marginBottom: '20px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: useIdempotency ? '10px' : 0 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <input
                    id="enable-idempotency"
                    type="checkbox"
                    checked={useIdempotency}
                    onChange={(e) => {
                      setUseIdempotency(e.target.checked);
                      if (e.target.checked && !idempotencyKey) generateKey();
                    }}
                    style={{ accentColor: 'var(--brand-primary)', width: '16px', height: '16px' }}
                  />
                  <label htmlFor="enable-idempotency" style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)', cursor: 'pointer' }}>
                    Enable Idempotent Dispatch Protection
                  </label>
                </div>
                {useIdempotency && (
                  <button
                    type="button"
                    onClick={generateKey}
                    className="btn btn-secondary btn-sm"
                    style={{ padding: '2px 8px', fontSize: '10px' }}
                  >
                    Generate Key
                  </button>
                )}
              </div>

              {useIdempotency && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                  <input
                    type="text"
                    className="form-input"
                    placeholder="Idempotency-Key header value..."
                    value={idempotencyKey}
                    onChange={(e) => setIdempotencyKey(e.target.value)}
                    style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}
                  />
                  <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                    Guarantees against duplicate run dispatch if network retries occur.
                  </span>
                </div>
              )}
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: '12px' }}>
              <button
                type="submit"
                disabled={submitting || !taskMessage.trim()}
                className="btn btn-primary"
                style={{ padding: '10px 24px' }}
              >
                <Sparkles size={16} />
                <span>{submitting ? 'Dispatching Run...' : 'Launch Autonomous Run'}</span>
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
};
