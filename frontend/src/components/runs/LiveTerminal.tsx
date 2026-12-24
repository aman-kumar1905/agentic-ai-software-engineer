import React, { useRef, useEffect, useState, useMemo } from 'react';
import { Terminal, Trash2, ArrowDown, Radio, Activity, Cpu, ShieldCheck } from 'lucide-react';
import { TelemetryEvent } from '../../types/telemetry';

interface LiveTerminalProps {
  events: TelemetryEvent[];
  status: string;
  sandboxMode?: string | null;
  onClear?: () => void;
  className?: string;
}

const TAG_STYLES: Record<string, { bg: string; text: string; border: string }> = {
  SYSTEM: { bg: 'rgba(6, 182, 212, 0.15)', text: '#67e8f9', border: 'rgba(6, 182, 212, 0.4)' },
  ROUTER: { bg: 'rgba(56, 189, 248, 0.15)', text: '#38bdf8', border: 'rgba(56, 189, 248, 0.4)' },
  PLANNER: { bg: 'rgba(167, 139, 250, 0.15)', text: '#a78bfa', border: 'rgba(167, 139, 250, 0.4)' },
  KNOWLEDGE: { bg: 'rgba(192, 132, 252, 0.15)', text: '#c084fc', border: 'rgba(192, 132, 252, 0.4)' },
  DEVELOPER: { bg: 'rgba(251, 146, 60, 0.15)', text: '#fb923c', border: 'rgba(251, 146, 60, 0.4)' },
  DEV: { bg: 'rgba(251, 146, 60, 0.15)', text: '#fb923c', border: 'rgba(251, 146, 60, 0.4)' },
  SANDBOX: { bg: 'rgba(45, 212, 191, 0.15)', text: '#2dd4bf', border: 'rgba(45, 212, 191, 0.4)' },
  QA_GATE: { bg: 'rgba(16, 185, 129, 0.15)', text: '#34d399', border: 'rgba(16, 185, 129, 0.4)' },
  QA_PASS: { bg: 'rgba(16, 185, 129, 0.18)', text: '#4edea3', border: 'rgba(16, 185, 129, 0.5)' },
  QA_FAIL: { bg: 'rgba(239, 68, 68, 0.18)', text: '#fca5a5', border: 'rgba(239, 68, 68, 0.5)' },
  REVISION: { bg: 'rgba(234, 88, 12, 0.2)', text: '#fb923c', border: 'rgba(234, 88, 12, 0.5)' },
  GIT_VCS: { bg: 'rgba(139, 92, 246, 0.15)', text: '#c4b5fd', border: 'rgba(139, 92, 246, 0.4)' },
  GATE: { bg: 'rgba(245, 158, 11, 0.2)', text: '#fde68a', border: 'rgba(245, 158, 11, 0.5)' },
  POLICY: { bg: 'rgba(74, 222, 128, 0.15)', text: '#4ade80', border: 'rgba(74, 222, 128, 0.4)' },
  SUCCESS: { bg: 'rgba(16, 185, 129, 0.15)', text: '#34d399', border: 'rgba(16, 185, 129, 0.5)' },
  ERROR: { bg: 'rgba(239, 68, 68, 0.15)', text: '#fca5a5', border: 'rgba(239, 68, 68, 0.5)' },
  DECISION: { bg: 'rgba(217, 70, 239, 0.15)', text: '#f0abfc', border: 'rgba(217, 70, 239, 0.4)' },
};

export const LiveTerminal: React.FC<LiveTerminalProps> = ({
  events,
  status,
  sandboxMode,
  onClear,
  className = '',
}) => {
  const bodyRef = useRef<HTMLDivElement>(null);
  const [autoScroll, setAutoScroll] = useState(true);

  useEffect(() => {
    if (autoScroll && bodyRef.current) {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [events, autoScroll]);

  const normStatus = (status || '').toUpperCase();
  const isConnected =
    normStatus === 'RUNNING' || normStatus === 'WAITING_APPROVAL' || normStatus === 'REVISING';

  // Calculate actual elapsed wall-clock duration from real telemetry timestamps
  const wallClockDuration = useMemo(() => {
    if (!events || events.length === 0) return '--';
    const firstTs = events[0].timestamp ? new Date(events[0].timestamp).getTime() : null;
    const lastTs = events[events.length - 1].timestamp
      ? new Date(events[events.length - 1].timestamp).getTime()
      : null;
    if (!firstTs || !lastTs || isNaN(firstTs) || isNaN(lastTs) || lastTs < firstTs) {
      return '--';
    }
    const diffSec = Math.round((lastTs - firstTs) / 1000);
    const mins = Math.floor(diffSec / 60);
    const secs = diffSec % 60;
    return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
  }, [events]);

  return (
    <div
      className={`terminal-container terminal-deck-frame ${className}`}
      style={{
        background: 'var(--terminal-bg)',
        border: '1px solid var(--terminal-border)',
        borderRadius: 'var(--radius-lg)',
        overflow: 'hidden',
        boxShadow: 'var(--shadow-sm)',
      }}
      role="region"
      aria-label="Sandbox Execution Telemetry Log Stream"
    >
      {/* Terminal Deck Header */}
      <div
        className="terminal-header"
        style={{
          padding: '10px 16px',
          background: 'var(--terminal-surface)',
          borderBottom: '1px solid var(--terminal-border)',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '8px',
        }}
      >
        <div className="terminal-title" style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px', minWidth: 0 }}>
          <Terminal size={14} color="var(--brand-primary)" style={{ flexShrink: 0 }} />
          <span style={{ fontWeight: 700, fontSize: '11px', color: 'var(--terminal-text-primary)', letterSpacing: '0.04em' }}>
            EXECUTION TELEMETRY STREAM
          </span>
          <span
            style={{
              fontSize: '10px',
              color: 'var(--terminal-text-muted)',
              fontFamily: 'var(--font-mono)',
              whiteSpace: 'nowrap',
            }}
          >
            ({events.length} events recorded)
          </span>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px', flexShrink: 0 }}>
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              fontSize: '10.5px',
              padding: '2px 8px',
              borderRadius: 'var(--radius-full)',
              backgroundColor: isConnected ? 'rgba(16, 185, 129, 0.12)' : 'rgba(113, 113, 122, 0.15)',
              color: isConnected ? 'var(--success-text)' : 'var(--terminal-text-muted)',
              border: `1px solid ${isConnected ? 'var(--success-border)' : 'var(--terminal-border)'}`,
              fontFamily: 'var(--font-mono)',
              fontWeight: 600,
              whiteSpace: 'nowrap',
              flexShrink: 0,
            }}
          >
            <Radio size={11} className={isConnected ? 'animate-pulse' : ''} />
            <span>{isConnected ? 'LIVE FEED' : 'TERMINAL'}</span>
          </div>

          <button
            type="button"
            onClick={() => setAutoScroll(!autoScroll)}
            className="btn btn-secondary btn-sm"
            style={{
              padding: '3px 8px',
              fontSize: '11px',
              background: 'var(--terminal-bg)',
              borderColor: 'var(--terminal-border)',
              color: autoScroll ? 'var(--brand-light)' : 'var(--terminal-text-muted)',
            }}
            title={autoScroll ? 'Disable auto-scroll' : 'Enable auto-scroll'}
            aria-label="Toggle auto-scroll"
          >
            <ArrowDown size={12} />
            <span>Auto-scroll</span>
          </button>

          {onClear && (
            <button
              type="button"
              onClick={onClear}
              className="btn btn-secondary btn-sm"
              style={{
                padding: '3px 8px',
                fontSize: '11px',
                background: 'var(--terminal-bg)',
                borderColor: 'var(--terminal-border)',
                color: 'var(--terminal-text-muted)',
              }}
              title="Clear terminal output"
              aria-label="Clear terminal output"
            >
              <Trash2 size={12} />
              <span>Clear</span>
            </button>
          )}
        </div>
      </div>

      {/* Terminal Log Stream */}
      <div
        ref={bodyRef}
        className="terminal-body"
        style={{
          padding: '12px 16px',
          maxHeight: '380px',
          overflowY: 'auto',
          display: 'flex',
          flexDirection: 'column',
          gap: '5px',
          fontFamily: 'var(--font-mono)',
          fontSize: '11.5px',
          background: 'var(--terminal-bg)',
        }}
        tabIndex={0}
        role="log"
        aria-live="polite"
      >
        {events.length === 0 ? (
          <div style={{ color: 'var(--terminal-text-muted)', fontSize: '11px', padding: '16px 0' }}>
            $ Autonomous workflow engine listening for LangGraph execution telemetry...
          </div>
        ) : (
          events.map((ev, index) => {
            const rawTag = (ev.node || ev.event_type || 'SYSTEM').toUpperCase();
            const tag = rawTag.replace(/^TELEMETRYEVENT\./, '');
            const tagStyle = TAG_STYLES[tag] || {
              bg: 'rgba(63, 63, 70, 0.4)',
              text: '#e4e4e7',
              border: 'rgba(63, 63, 70, 0.6)',
            };
            const timeStr = ev.timestamp
              ? new Date(ev.timestamp).toLocaleTimeString([], { hour12: false })
              : '--:--:--';

            const summary =
              ev.safe_metadata?.message ||
              ev.safe_metadata?.reason ||
              ev.safe_metadata?.summary ||
              (ev.safe_metadata?.patches_count !== undefined
                ? `Produced ${ev.safe_metadata.patches_count} candidate patch(es)`
                : null) ||
              ev.event_type;

            return (
              <div
                key={ev.event_id || index}
                className="terminal-line"
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  alignItems: 'flex-start',
                  gap: '4px 8px',
                  lineHeight: '1.5',
                  minWidth: 0,
                }}
              >
                <span
                  className="terminal-ts"
                  style={{
                    color: 'var(--terminal-text-muted)',
                    flexShrink: 0,
                    userSelect: 'none',
                    fontSize: '11px',
                  }}
                >
                  [{timeStr}]
                </span>
                <span
                  className="terminal-tag"
                  style={{
                    backgroundColor: tagStyle.bg,
                    color: tagStyle.text,
                    borderColor: tagStyle.border,
                    borderWidth: '1px',
                    borderStyle: 'solid',
                    padding: '1px 6px',
                    borderRadius: 'var(--radius-xs)',
                    fontSize: '9.5px',
                    fontWeight: 700,
                    letterSpacing: '0.04em',
                    flexShrink: 0,
                  }}
                >
                  {tag}
                </span>
                <span
                  className="terminal-msg"
                  style={{
                    color: 'var(--terminal-text-primary)',
                    overflowWrap: 'anywhere',
                    minWidth: 0,
                  }}
                >
                  {summary}
                </span>
              </div>
            );
          })
        )}

        {/* Terminal Interactive Prompt Cursor */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            paddingTop: '6px',
            color: 'var(--terminal-text-muted)',
            fontSize: '11px',
          }}
        >
          <span style={{ color: 'var(--brand-primary)', fontWeight: 700 }}>agent@langgraph:~$</span>
          <span style={{ color: 'var(--terminal-text-secondary)' }}>
            {normStatus === 'WAITING_APPROVAL' ? 'wait-for-human-approval' : (isConnected ? 'executing-dag' : 'idle')}
          </span>
          {isConnected && (
            <span
              style={{
                display: 'inline-block',
                width: '6px',
                height: '13px',
                backgroundColor: 'var(--brand-primary)',
                animation: 'pulseGlow 1s infinite',
              }}
            />
          )}
        </div>
      </div>

      {/* Verified Execution Telemetry Footer */}
      <div className="telemetry-grid">
        <div className="telemetry-cell telemetry-cell-wide">
          <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Activity size={12} />
            Wall Clock Time
          </span>
          <span className="telemetry-cell-value">{wallClockDuration}</span>
        </div>

        <div className="telemetry-cell telemetry-cell-wide">
          <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <ShieldCheck size={12} />
            Isolation
          </span>
          {(() => {
            const mode = (sandboxMode || '').trim().toLowerCase();
            if (mode === 'docker_remote') {
              return (
                <span className="telemetry-cell-value" style={{ color: 'var(--success-text)', fontSize: '11px' }}>
                  Isolated Docker/EC2 Sandbox Worker (Network-Disabled, Read-Only FS)
                </span>
              );
            }
            if (mode === 'demo_local') {
              return (
                <span className="telemetry-cell-value" style={{ color: 'var(--brand-light)', fontSize: '11px' }}>
                  Demo Restricted Sandbox (Bundled Repos Only) — Production uses Isolated Docker/EC2 Worker
                </span>
              );
            }
            if (mode === 'local') {
              return (
                <span className="telemetry-cell-value" style={{ color: 'var(--warning-text, #fbbf24)', fontSize: '11px' }}>
                  Local Dev Sandbox
                </span>
              );
            }
            return (
              <span className="telemetry-cell-value" style={{ color: 'var(--terminal-text-muted)', fontSize: '11px' }}>
                Sandbox mode unreported
              </span>
            );
          })()}
        </div>

        <div className="telemetry-cell telemetry-cell-wide">
          <span className="telemetry-cell-label" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Cpu size={12} />
            Container Telemetry
          </span>
          <span className="telemetry-cell-value" style={{ fontSize: '10px', color: 'var(--terminal-text-muted)', fontWeight: 400 }}>
            Sizing metrics not reported by worker daemon
          </span>
        </div>
      </div>
    </div>
  );
};
