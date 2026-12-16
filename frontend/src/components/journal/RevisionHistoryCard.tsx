import React, { useMemo } from 'react';
import { History, CheckCircle2, Clock } from 'lucide-react';
import { TelemetryEvent } from '../../types/telemetry';
import { QAResult } from '../../types/qa';

export interface RevisionHistoryCardProps {
  events: TelemetryEvent[];
  qaResult?: QAResult | null;
  className?: string;
}

export interface ParsedRevisionAttempt {
  attemptNumber: number;
  failureCategory: string;
  failureSummary: string;
  timestamp: string;
  durationMs?: number | null;
  isRecovered: boolean;
  isTerminalFailure: boolean;
}

/**
 * Reconstructs the factual autonomous revision chronology strictly from recorded
 * telemetry events and authoritative QA results, without fabricating LLM reflection
 * or synthetic tracebacks.
 */
export function parseRevisionAttempts(
  events: TelemetryEvent[] = [],
  qaResult?: QAResult | null
): ParsedRevisionAttempt[] {
  if (!events || events.length === 0) return [];

  // Collect all REVISION_COMPLETED and REVISION_STARTED events in chronological order
  const revisionEvents = events.filter(
    (e) =>
      e.event_type === 'REVISION_COMPLETED' ||
      e.event_type === 'REVISION_STARTED' ||
      e.event_type === 'TELEMETRYEVENT.REVISION_COMPLETED' ||
      e.event_type === 'TELEMETRYEVENT.REVISION_STARTED'
  );

  if (revisionEvents.length === 0) return [];

  // Find all QA_COMPLETED events to correlate failure summaries
  const qaEvents = events.filter(
    (e) =>
      e.event_type === 'QA_COMPLETED' ||
      e.event_type === 'TELEMETRYEVENT.QA_COMPLETED'
  );

  const attempts: ParsedRevisionAttempt[] = [];
  const seenAttemptNumbers = new Set<number>();

  revisionEvents.forEach((revEvent, idx) => {
    // Determine attempt number with graceful fallback for missing/corrupted metadata
    const rawCount = revEvent.safe_metadata?.revision_count ?? revEvent.details?.revision_count;
    const attemptNumber =
      typeof rawCount === 'number' && rawCount > 0 ? rawCount : idx + 1;

    // Deduplicate duplicate event emissions for the same attempt
    if (seenAttemptNumbers.has(attemptNumber)) {
      return;
    }
    seenAttemptNumbers.add(attemptNumber);

    // Extract failure category
    const rawCategory =
      revEvent.safe_metadata?.failure_category ||
      revEvent.details?.failure_category ||
      'TEST_FAILURE';
    const failureCategory = String(rawCategory).replace(/_/g, ' ').toUpperCase();

    // Correlate with preceding QA failure summary if available
    const eventTime = revEvent.timestamp ? new Date(revEvent.timestamp).getTime() : 0;
    const precedingQa = qaEvents
      .filter((q) => {
        const qTime = q.timestamp ? new Date(q.timestamp).getTime() : 0;
        return qTime <= eventTime;
      })
      .pop();

    const failureSummary =
      precedingQa?.safe_metadata?.summary ||
      precedingQa?.details?.summary ||
      revEvent.safe_metadata?.summary ||
      revEvent.safe_metadata?.reason ||
      'Automated assertion or build failure detected in sandbox container.';

    // Check resolution status
    const isLast = idx === revisionEvents.length - 1;
    const isRecovered = isLast && qaResult?.status === 'PASS';
    const isTerminalFailure = isLast && qaResult?.status === 'FAIL';

    attempts.push({
      attemptNumber,
      failureCategory,
      failureSummary,
      timestamp: revEvent.timestamp,
      durationMs: revEvent.duration_ms ?? undefined,
      isRecovered,
      isTerminalFailure,
    });
  });

  return attempts;
}

export const RevisionHistoryCard: React.FC<RevisionHistoryCardProps> = ({
  events,
  qaResult,
  className = '',
}) => {
  const attempts = useMemo(() => parseRevisionAttempts(events, qaResult), [events, qaResult]);

  const hasPassingQa = qaResult?.status === 'PASS';
  const hasZeroRevisions = attempts.length === 0 && hasPassingQa;

  return (
    <div
      className={`panel ${className}`}
      style={{
        border: '1px solid var(--border-default)',
        borderRadius: 'var(--radius-lg)',
        background: 'var(--bg-surface)',
        overflow: 'hidden',
        boxShadow: 'var(--shadow-sm)',
      }}
      role="region"
      aria-label="Autonomous Revision Journal"
    >
      {/* Journal Header */}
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
          <History size={16} color="var(--brand-light)" />
          <h3
            style={{
              fontSize: '13px',
              fontWeight: 700,
              color: 'var(--text-primary)',
              margin: 0,
              letterSpacing: '0.02em',
            }}
          >
            Autonomous Revision Journal
          </h3>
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
          {hasZeroRevisions
            ? '0 iterations (Single Pass)'
            : `${attempts.length} iteration${attempts.length === 1 ? '' : 's'} recorded`}
        </span>
      </div>

      {/* Journal Body */}
      <div style={{ padding: '16px 18px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
        {hasZeroRevisions ? (
          /* Zero-Revision Clean Pass State */
          <div
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              gap: '12px',
              padding: '14px 16px',
              borderRadius: 'var(--radius-md)',
              borderLeft: '4px solid var(--success-text)',
              backgroundColor: 'rgba(16, 185, 129, 0.08)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <CheckCircle2 size={18} color="var(--success-text)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
              <div
                style={{
                  fontSize: '12.5px',
                  fontWeight: 600,
                  color: 'var(--text-primary)',
                }}
              >
                Zero Revisions Required
              </div>
              <p style={{ fontSize: '12px', color: 'var(--text-secondary)', margin: 0, lineHeight: '1.5' }}>
                Initial candidate patch passed all unit, lint, and objective sandbox QA checks on Attempt 1 without requiring automated error-recovery cycles.
              </p>
              {qaResult?.summary && (
                <div
                  style={{
                    fontSize: '11px',
                    fontFamily: 'var(--font-mono)',
                    color: 'var(--text-muted)',
                    marginTop: '4px',
                  }}
                >
                  QA Verification: {qaResult.summary}
                </div>
              )}
            </div>
          </div>
        ) : attempts.length === 0 ? (
          /* Empty / No Revisions Executed Yet */
          <div style={{ padding: '12px 0', color: 'var(--text-muted)', fontSize: '12px', textAlign: 'center' }}>
            No autonomous revision attempts recorded for this run.
          </div>
        ) : (
          /* Chronological Attempts Trail */
          attempts.map((attempt) => {
            const timeStr = attempt.timestamp
              ? new Date(attempt.timestamp).toLocaleTimeString([], { hour12: false })
              : '--:--';
            const durationStr =
              typeof attempt.durationMs === 'number'
                ? `${(attempt.durationMs / 1000).toFixed(1)}s`
                : null;

            return (
              <div
                key={attempt.attemptNumber}
                style={{
                  borderLeft: `3px solid ${
                    attempt.isRecovered ? 'var(--success-text)' : 'var(--danger-text)'
                  }`,
                  paddingLeft: '14px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '6px',
                }}
              >
                {/* Attempt Header */}
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '6px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '11px',
                        fontWeight: 700,
                        color: attempt.isRecovered ? 'var(--success-text)' : 'var(--danger-text)',
                        textTransform: 'uppercase',
                        letterSpacing: '0.04em',
                      }}
                    >
                      Attempt {attempt.attemptNumber} • {attempt.isRecovered ? 'RECOVERED & VERIFIED' : 'FAILED QA'}
                    </span>
                    <span
                      style={{
                        fontSize: '10px',
                        padding: '1px 6px',
                        borderRadius: 'var(--radius-xs)',
                        backgroundColor: 'var(--bg-surface-elevated)',
                        color: 'var(--text-muted)',
                        fontFamily: 'var(--font-mono)',
                      }}
                    >
                      {attempt.failureCategory}
                    </span>
                  </div>

                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '6px',
                      fontSize: '11px',
                      color: 'var(--text-muted)',
                      fontFamily: 'var(--font-mono)',
                    }}
                  >
                    <Clock size={11} />
                    <span>{timeStr}</span>
                    {durationStr && <span>({durationStr})</span>}
                  </div>
                </div>

                {/* Recorded QA Failure Summary */}
                <div
                  style={{
                    backgroundColor: 'var(--terminal-bg)',
                    border: '1px solid var(--terminal-border)',
                    borderRadius: 'var(--radius-xs)',
                    padding: '8px 12px',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '11px',
                    color: 'var(--terminal-text-primary)',
                    lineHeight: '1.5',
                  }}
                >
                  <span style={{ color: 'var(--danger-text)', fontWeight: 700, marginRight: '6px' }}>
                    TRIGGER:
                  </span>
                  <span>{attempt.failureSummary}</span>
                </div>

                {/* Recovery status note */}
                {attempt.isRecovered && (
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '5px',
                      fontSize: '11.5px',
                      color: 'var(--success-text)',
                      fontWeight: 500,
                    }}
                  >
                    <CheckCircle2 size={13} />
                    <span>Correction synthesized and validated: Sandbox test suite returned clean exit code 0.</span>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
