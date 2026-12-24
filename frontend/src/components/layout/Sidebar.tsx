import React from 'react';
import {
  LayoutDashboard,
  Play,
  ListOrdered,
  CheckSquare,
  BarChart3,
  FileText,
  Settings,
  Terminal,
  X,
} from 'lucide-react';

export type NavPage =
  | 'overview'
  | 'new-run'
  | 'runs'
  | 'approvals'
  | 'analytics'
  | 'audit'
  | 'settings';

interface SidebarProps {
  currentPage: NavPage;
  onNavigate: (page: NavPage) => void;
  waitingApprovalCount?: number;
  mobileOpen?: boolean;
  onCloseMobile?: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  currentPage,
  onNavigate,
  waitingApprovalCount = 0,
  mobileOpen = false,
  onCloseMobile,
}) => {
  const navItems: { id: NavPage; label: string; icon: React.ReactNode; badge?: number }[] = [
    { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={16} /> },
    { id: 'new-run', label: 'New Run', icon: <Play size={16} /> },
    { id: 'runs', label: 'Runs Explorer', icon: <ListOrdered size={16} /> },
    {
      id: 'approvals',
      label: 'HITL Approvals',
      icon: <CheckSquare size={16} />,
      badge: waitingApprovalCount > 0 ? waitingApprovalCount : undefined,
    },
    { id: 'analytics', label: 'Analytics & Observability', icon: <BarChart3 size={16} /> },
    { id: 'audit', label: 'Audit Log Chain', icon: <FileText size={16} /> },
    { id: 'settings', label: 'Settings & Identity', icon: <Settings size={16} /> },
  ];

  const handleItemClick = (page: NavPage) => {
    onNavigate(page);
    onCloseMobile?.();
  };

  return (
    <>
      {mobileOpen && (
        <div
          className="sidebar-backdrop"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}
      <aside
        className={`sidebar ${mobileOpen ? 'sidebar-open' : ''}`}
        aria-label="Primary navigation"
      >
        <div className="sidebar-header">
          <div className="sidebar-logo-icon" style={{ flexShrink: 0 }}>
            <Terminal size={15} />
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="sidebar-logo-text">AETHER // SWE</div>
            <div className="sidebar-subtitle">MISSION CONTROL v1.0</div>
          </div>
          {onCloseMobile && (
            <button
              type="button"
              className="drawer-close-btn"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
            >
              <X size={18} />
            </button>
          )}
        </div>

        <nav className="sidebar-nav">
          {navItems.map((item) => {
            const isActive = currentPage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleItemClick(item.id)}
                className={`nav-item ${isActive ? 'active' : ''}`}
              >
                <span style={{ flexShrink: 0, display: 'inline-flex' }}>{item.icon}</span>
                <span style={{ flex: 1, textAlign: 'left', minWidth: 0 }}>{item.label}</span>
                {item.badge != null && item.badge > 0 && (
                  <span
                    style={{
                      padding: '2px 6px',
                      borderRadius: 'var(--radius-full)',
                      backgroundColor: 'var(--warning-bg)',
                      color: 'var(--warning-text)',
                      fontSize: '10px',
                      fontWeight: 700,
                      border: '1px solid var(--warning-border)',
                      flexShrink: 0,
                    }}
                  >
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '11px', fontFamily: 'var(--font-mono)' }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--text-secondary)' }}>
              <span style={{ width: '6px', height: '6px', borderRadius: '50%', backgroundColor: 'var(--success-text)', flexShrink: 0 }} />
              CONTROL PLANE
            </span>
            <span style={{ color: 'var(--text-muted)', fontSize: '10px' }}>RUNNING</span>
          </div>
        </div>
      </aside>
    </>
  );
};
