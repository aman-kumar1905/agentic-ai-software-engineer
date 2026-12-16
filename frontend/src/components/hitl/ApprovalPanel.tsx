import React, { useState } from 'react';
import { CheckCircle2, XCircle, ShieldCheck, Fingerprint, AlertCircle } from 'lucide-react';
import { GitDiffSummary } from '../../types/diff';
import { QAResult } from '../../types/qa';
import { PolicyEvaluationResult } from '../../types/policy';
import { UnifiedDiffView } from './UnifiedDiffView';
import { QAGateCard } from './QAGateCard';
import { PolicyGateCard } from './PolicyGateCard';

interface ApprovalPanelProps {
  runId: string;
  gitDiff?: GitDiffSummary | null;
  qaResult?: QAResult | null;
  policyResult?: PolicyEvaluationResult | null;
  onApprove: (patchHash?: string) => Promise<void>;
  onReject: (reason: string, patchHash?: string) => Promise<void>;
  canApprove?: boolean;
}

export const ApprovalPanel: React.FC<ApprovalPanelProps> = ({
  runId,
  gitDiff,
  qaResult,
  policyResult,
  onApprove,
  onReject,
  canApprove = true,
}) => {
  const [submitting, setSubmitting] = useState(false);
  const [rejectionReason, setRejectionReason] = useState('');
  const [showRejectInput, setShowRejectInput] = useState(false);

  const risk = (gitDiff?.risk_score || 'LOW').toUpperCase();
  const patchHash = gitDiff?.patch_hash;

  const handleApprove = async () => {
    setSubmitting(true);
    try {
      await onApprove(patchHash);
    } finally {
      setSubmitting(false);
    }
  };

  const handleReject = async () => {
    if (!showRejectInput) {
      setShowRejectInput(true);
      return;
    }
    setSubmitting(true);
    try {
      await onReject(rejectionReason || 'Rejected via HITL Control Plane', patchHash);
    } finally {
      setSubmitting(false);
    }
  };

  const getRiskStyles = (r: string) => {
    if (r === 'HIGH' || r === 'CRITICAL') {
      return {
        bg: 'var(--danger-bg)',
        text: 'var(--danger-text)',
        border: 'var(--danger-border)',
      };
    }
    if (r === 'MEDIUM') {
      return {
        bg: 'var(--warning-bg)',
        text: 'var(--warning-text)',
        border: 'var(--warning-border)',
      };
    }
    return {
      bg: 'var(--success-bg)',
      text: 'var(--success-text)',
      border: 'var(--success-border)',
    };
  };

  const riskStyle = getRiskStyles(risk);

  return (
    <div
      className="panel mission-gate-card"
      style={{
        border: '1px solid var(--border-default)',
        borderTop: '4px solid var(--brand-primary)',
        boxShadow: 'var(--shadow-md)',
        borderRadius: 'var(--radius-lg)',
        overflow: 'hidden',
      }}
      role="region"
      aria-label="Human-In-The-Loop Approval Gate"
    >
      <div
        className="panel-header"
        style={{
          background: 'rgba(234, 88, 12, 0.08)',
          borderBottom: '1px solid var(--border-subtle)',
          padding: '14px 20px',
        }}
      >
        <div className="panel-title" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <ShieldCheck size={18} color="var(--brand-primary)" />
          <span style={{ fontWeight: 700, fontSize: '14px' }}>Human-In-The-Loop Approval Gate</span>
          <span
            style={{
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              color: 'var(--text-muted)',
              paddingLeft: '4px',
            }}
          >
            Run #{runId.slice(0, 12)}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          {patchHash && (
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '4px',
                fontSize: '11px',
                fontFamily: 'var(--font-mono)',
                padding: '3px 8px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: 'var(--bg-surface-elevated)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
              title={`Fingerprint: ${patchHash}`}
            >
              <Fingerprint size={12} color="var(--brand-light)" />
              <span>{patchHash.slice(0, 12)}...</span>
            </span>
          )}

          <span
            style={{
              padding: '3px 10px',
              borderRadius: 'var(--radius-full)',
              fontSize: '11px',
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              textTransform: 'uppercase',
              letterSpacing: '0.04em',
              backgroundColor: riskStyle.bg,
              color: riskStyle.text,
              border: `1px solid ${riskStyle.border}`,
            }}
          >
            {risk} RISK
          </span>
        </div>
      </div>

      <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '20px', padding: '20px' }}>
        {/* Verification Sub-Cards (Objective QA & Policy Engine) */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
            gap: '16px',
          }}
        >
          <QAGateCard qaResult={qaResult} />
          <PolicyGateCard policyResult={policyResult} />
        </div>

        {/* Risk Assessment Reasons */}
        {gitDiff?.risk_reasons && gitDiff.risk_reasons.length > 0 && (
          <div
            style={{
              padding: '12px 14px',
              borderRadius: 'var(--radius-md)',
              background: 'var(--bg-surface-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div
              style={{
                fontSize: '11px',
                fontWeight: 700,
                color: 'var(--text-secondary)',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                marginBottom: '6px',
                display: 'flex',
                alignItems: 'center',
                gap: '5px',
              }}
            >
              <AlertCircle size={13} color="var(--warning-text)" />
              <span>Risk Assessment Factors</span>
            </div>
            <ul style={{ paddingLeft: '18px', fontSize: '12px', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
              {gitDiff.risk_reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Unified Diff View */}
        <div>
          <div
            style={{
              fontSize: '11px',
              fontWeight: 700,
              color: 'var(--text-secondary)',
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
              marginBottom: '8px',
            }}
          >
            Proposed Code Changes (Staged on Branch: <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>{gitDiff?.branch_name || 'agent/feature'}</span>)
          </div>
          <UnifiedDiffView
            diffText={gitDiff?.unified_diff || ''}
            patchHash={patchHash}
            filesChanged={gitDiff?.files_changed || []}
            linesAdded={gitDiff?.lines_added || 0}
            linesDeleted={gitDiff?.lines_deleted || 0}
          />
        </div>

        {/* Rejection input when expanded */}
        {showRejectInput && (
          <div className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label" htmlFor="rejection-reason">
              Reason for Rejection (Audit Trail Context)
            </label>
            <textarea
              id="rejection-reason"
              className="form-textarea"
              placeholder="Explain why the proposed changes are being rejected..."
              value={rejectionReason}
              onChange={(e) => setRejectionReason(e.target.value)}
              rows={2}
              autoFocus
            />
          </div>
        )}

        {/* Action Buttons & Authorization Footnote */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            paddingTop: '16px',
            borderTop: '1px solid var(--border-subtle)',
            gap: '12px',
          }}
        >
          <div style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
            {!canApprove ? (
              <span style={{ color: 'var(--warning-text)', fontWeight: 500, display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <AlertCircle size={13} />
                Your current role does not have permission to approve changes.
              </span>
            ) : (
              <span>
                Approval binds patch hash <code style={{ color: 'var(--brand-light)' }}>{patchHash ? patchHash.slice(0, 10) : 'none'}</code> to prevent drift.
              </span>
            )}
          </div>

          <div className="approval-actions" style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <button
              onClick={handleReject}
              disabled={submitting || !canApprove}
              className="btn btn-danger btn-sm approval-btn"
              style={{ padding: '8px 16px' }}
              aria-label="Reject proposed changes"
            >
              <XCircle size={14} />
              <span>{showRejectInput ? 'Confirm Rejection' : 'Reject Changes'}</span>
            </button>

            <button
              onClick={handleApprove}
              disabled={submitting || !canApprove}
              className="btn btn-primary btn-sm approval-btn"
              style={{ padding: '8px 20px', fontWeight: 700 }}
              aria-label="Approve proposed changes and commit to target branch"
            >
              <CheckCircle2 size={14} />
              <span>Approve & Commit</span>
              <span
                style={{
                  fontSize: '10px',
                  fontFamily: 'var(--font-mono)',
                  opacity: 0.8,
                  padding: '1px 4px',
                  borderRadius: '2px',
                  backgroundColor: 'rgba(0,0,0,0.2)',
                  marginLeft: '4px',
                }}
              >
                ⌘↵
              </span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
