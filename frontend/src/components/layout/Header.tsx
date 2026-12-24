import React, { useEffect, useState } from 'react';
import { Key, User, Building, RefreshCw, AlertCircle, Menu } from 'lucide-react';
import { TenantContext } from '../../types/tenant';
import { healthApi } from '../../api/health';

interface HeaderProps {
  pageTitle: string;
  tenantContext?: TenantContext | null;
  hasApiKey: boolean;
  onOpenApiKeyModal: () => void;
  onOpenMobileNav?: () => void;
  onRefresh?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  pageTitle,
  tenantContext,
  hasApiKey,
  onOpenApiKeyModal,
  onOpenMobileNav,
  onRefresh,
}) => {
  const [healthStatus, setHealthStatus] = useState<'healthy' | 'unhealthy' | 'checking'>('checking');

  useEffect(() => {
    let mounted = true;
    const check = async () => {
      try {
        const res = await healthApi.getHealth();
        if (mounted && res.status === 'healthy') setHealthStatus('healthy');
      } catch {
        if (mounted) setHealthStatus('unhealthy');
      }
    };
    check();
    const interval = setInterval(check, 30000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  return (
    <header className="top-header">
      <div className="header-title-area">
        {onOpenMobileNav && (
          <button
            type="button"
            className="mobile-menu-btn"
            onClick={onOpenMobileNav}
            aria-label="Open navigation menu"
          >
            <Menu size={18} />
          </button>
        )}
        <h1 className="header-page-title">{pageTitle}</h1>
      </div>

      <div className="header-actions">
        {/* Gateway Health Indicator */}
        <div
          className="header-status-pill"
          title={healthStatus === 'healthy' ? 'FastAPI Gateway is healthy' : 'FastAPI Gateway unreachable'}
        >
          {healthStatus === 'healthy' ? (
            <>
              <span style={{ width: '6px', height: '6px', borderRadius: '50%', backgroundColor: 'var(--success-text)', flexShrink: 0 }} />
              <span style={{ color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>Gateway Online</span>
            </>
          ) : (
            <>
              <AlertCircle size={12} color="var(--danger-text)" style={{ flexShrink: 0 }} />
              <span style={{ color: 'var(--danger-text)', whiteSpace: 'nowrap' }}>Gateway Offline</span>
            </>
          )}
        </div>

        {/* Tenant Context Pill */}
        {tenantContext && (
          <div className="header-tenant-pill">
            <div style={{ display: 'flex', alignItems: 'center', gap: '4px', color: 'var(--text-secondary)', minWidth: 0 }}>
              <Building size={12} style={{ flexShrink: 0 }} />
              <span className="header-tenant-text">{tenantContext.organization_name || tenantContext.organization_id}</span>
            </div>
            <span style={{ color: 'var(--text-muted)' }}>•</span>
            <div style={{ display: 'flex', alignItems: 'center', gap: '4px', color: 'var(--text-primary)', minWidth: 0 }}>
              <User size={12} style={{ flexShrink: 0 }} />
              <span className="header-tenant-text">{tenantContext.user_name || tenantContext.user_id}</span>
            </div>
            <span
              style={{
                padding: '1px 5px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: 'rgba(234, 88, 12, 0.12)',
                color: 'var(--brand-primary)',
                fontWeight: 700,
                fontSize: '9px',
                textTransform: 'uppercase',
                flexShrink: 0,
              }}
            >
              {tenantContext.role}
            </span>
          </div>
        )}

        {/* API Key Modal Button */}
        <button
          type="button"
          onClick={onOpenApiKeyModal}
          className={`btn btn-sm ${hasApiKey ? 'btn-secondary' : 'btn-primary'}`}
          style={{ padding: '6px 12px', fontSize: '11px', whiteSpace: 'nowrap' }}
        >
          <Key size={13} style={{ flexShrink: 0 }} />
          <span>{hasApiKey ? 'API Key Set' : 'Set API Key'}</span>
        </button>

        {onRefresh && (
          <button
            type="button"
            onClick={onRefresh}
            className="btn btn-secondary btn-sm header-refresh-btn"
            style={{ padding: '6px 9px' }}
            title="Refresh active view"
            aria-label="Refresh view"
          >
            <RefreshCw size={13} />
          </button>
        )}
      </div>
    </header>
  );
};
