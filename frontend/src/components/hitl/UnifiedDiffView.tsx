import React from 'react';
import { Copy, Check, Fingerprint, FileCode } from 'lucide-react';

interface UnifiedDiffViewProps {
  diffText: string;
  patchHash?: string;
  filesChanged?: string[];
  linesAdded?: number;
  linesDeleted?: number;
}

export const UnifiedDiffView: React.FC<UnifiedDiffViewProps> = ({
  diffText,
  patchHash,
  filesChanged = [],
  linesAdded = 0,
  linesDeleted = 0,
}) => {
  const [copiedDiff, setCopiedDiff] = React.useState(false);
  const [copiedHash, setCopiedHash] = React.useState(false);

  const handleCopyDiff = () => {
    if (!diffText) return;
    navigator.clipboard.writeText(diffText);
    setCopiedDiff(true);
    setTimeout(() => setCopiedDiff(false), 2000);
  };

  const handleCopyHash = () => {
    if (!patchHash) return;
    navigator.clipboard.writeText(patchHash);
    setCopiedHash(true);
    setTimeout(() => setCopiedHash(false), 2000);
  };

  const lines = (diffText || '').split('\n');

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        borderRadius: 'var(--radius-md)',
        border: '1px solid var(--terminal-border)',
        overflow: 'hidden',
        background: 'var(--terminal-bg)',
        boxShadow: 'var(--shadow-sm)',
      }}
      role="region"
      aria-label="Unified Git Diff View"
    >
      {/* Diff Toolbar */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '8px 12px',
          background: 'var(--terminal-surface)',
          borderBottom: '1px solid var(--terminal-border)',
          gap: '8px',
          fontSize: '12px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <span
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '5px',
              color: 'var(--terminal-text-secondary)',
              fontFamily: 'var(--font-sans)',
            }}
          >
            <FileCode size={13} color="var(--brand-light)" />
            Files Changed: <strong style={{ color: 'var(--terminal-text-primary)' }}>{filesChanged.length}</strong>
          </span>

          <span
            style={{
              color: 'var(--success-text)',
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              backgroundColor: 'var(--success-bg)',
              padding: '1px 6px',
              borderRadius: 'var(--radius-xs)',
              border: '1px solid var(--success-border)',
            }}
          >
            +{linesAdded}
          </span>
          <span
            style={{
              color: 'var(--danger-text)',
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              backgroundColor: 'var(--danger-bg)',
              padding: '1px 6px',
              borderRadius: 'var(--radius-xs)',
              border: '1px solid var(--danger-border)',
            }}
          >
            -{linesDeleted}
          </span>

          {patchHash && (
            <div
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '4px',
                fontFamily: 'var(--font-mono)',
                fontSize: '11px',
                padding: '2px 8px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: 'rgba(234, 88, 12, 0.1)',
                border: '1px solid var(--brand-border)',
                color: 'var(--brand-light)',
              }}
              title={`Cryptographic SHA-256 Patch Hash: ${patchHash}`}
            >
              <Fingerprint size={12} />
              <span>SHA-256: {patchHash.slice(0, 10)}...</span>
              <button
                type="button"
                onClick={handleCopyHash}
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: 'inherit',
                  cursor: 'pointer',
                  padding: '1px 2px',
                  display: 'flex',
                  alignItems: 'center',
                }}
                title="Copy Full Patch Hash"
                aria-label="Copy Full Patch Hash"
              >
                {copiedHash ? <Check size={11} color="var(--success-text)" /> : <Copy size={11} />}
              </button>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={handleCopyDiff}
          className="btn btn-secondary btn-sm"
          style={{
            padding: '3px 10px',
            fontSize: '11px',
            background: 'var(--terminal-bg)',
            borderColor: 'var(--terminal-border)',
            color: 'var(--terminal-text-primary)',
          }}
          aria-label="Copy unified diff content to clipboard"
        >
          {copiedDiff ? <Check size={12} color="var(--success-text)" /> : <Copy size={12} />}
          <span>{copiedDiff ? 'Copied' : 'Copy Diff'}</span>
        </button>
      </div>

      {/* Diff Code Container */}
      <div
        className="diff-container"
        style={{
          background: 'var(--terminal-bg)',
          maxHeight: '480px',
          overflowY: 'auto',
          overflowX: 'auto',
          fontFamily: 'var(--font-mono)',
          fontSize: '11.5px',
          lineHeight: '1.55',
        }}
      >
        {lines.length === 0 || !diffText.trim() ? (
          <div style={{ padding: '28px', textAlign: 'center', color: 'var(--terminal-text-muted)' }}>
            No unified diff content produced.
          </div>
        ) : (
          <div className="diff-lines-wrapper" style={{ minWidth: 'max-content', width: '100%' }}>
            {lines.map((line, index) => {
              let lineClass = 'diff-normal';
              if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('@@')) {
                lineClass = 'diff-hdr';
              } else if (line.startsWith('+')) {
                lineClass = 'diff-add';
              } else if (line.startsWith('-')) {
                lineClass = 'diff-del';
              }

              return (
                <div
                  key={index}
                  className={`diff-line ${lineClass}`}
                  style={{
                    display: 'flex',
                    alignItems: 'flex-start',
                    minWidth: 'max-content',
                    width: '100%',
                  }}
                >
                  <span
                    style={{
                      width: '38px',
                      flexShrink: 0,
                      userSelect: 'none',
                      textAlign: 'right',
                      paddingRight: '12px',
                      color: 'var(--terminal-text-muted)',
                      opacity: 0.6,
                      fontSize: '10.5px',
                    }}
                  >
                    {index + 1}
                  </span>
                  <span
                    style={{
                      whiteSpace: 'pre',
                      wordBreak: 'normal',
                      overflowWrap: 'normal',
                    }}
                  >
                    {line || ' '}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
