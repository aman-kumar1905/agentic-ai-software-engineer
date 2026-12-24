import React, { useState, useEffect } from 'react';
import { Sidebar, NavPage } from './Sidebar';
import { Header } from './Header';
import { ApiKeyModal } from '../auth/ApiKeyModal';
import { useAuth } from '../../hooks/useAuth';

interface LayoutProps {
  currentPage: NavPage;
  onNavigate: (page: NavPage) => void;
  waitingApprovalCount?: number;
  onRefresh?: () => void;
  apiKeyModalOpen?: boolean;
  onApiKeyModalOpenChange?: (open: boolean) => void;
  children: React.ReactNode;
}

const PAGE_TITLES: Record<NavPage, string> = {
  overview: 'System Overview & Control Plane',
  'new-run': 'Dispatch Autonomous Run',
  runs: 'Engineering Runs Explorer',
  approvals: 'Human-in-the-Loop Approval Queue',
  analytics: 'Platform Observability & Cost Telemetry',
  audit: 'Tamper-Evident Audit Event Hash Chain',
  settings: 'Identity & Gateway Connection Settings',
};

export const Layout: React.FC<LayoutProps> = ({
  currentPage,
  onNavigate,
  waitingApprovalCount = 0,
  onRefresh,
  apiKeyModalOpen,
  onApiKeyModalOpenChange,
  children,
}) => {
  const { apiKey, hasApiKey, storageType, context, updateApiKey, clearApiKey } = useAuth();
  const [internalApiKeyModalOpen, setInternalApiKeyModalOpen] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const isApiKeyModalOpen = apiKeyModalOpen ?? internalApiKeyModalOpen;
  const setIsApiKeyModalOpen = onApiKeyModalOpenChange ?? setInternalApiKeyModalOpen;

  useEffect(() => {
    if (!mobileNavOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileNavOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileNavOpen]);

  return (
    <div className="app-shell">
      <Sidebar
        currentPage={currentPage}
        onNavigate={onNavigate}
        waitingApprovalCount={waitingApprovalCount}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <div className="main-content">
        <Header
          pageTitle={PAGE_TITLES[currentPage] || 'Control Plane'}
          tenantContext={context}
          hasApiKey={hasApiKey}
          onOpenApiKeyModal={() => setIsApiKeyModalOpen(true)}
          onOpenMobileNav={() => setMobileNavOpen(true)}
          onRefresh={onRefresh}
        />

        <main className="page-body">
          <div className="page-body-inner">{children}</div>
        </main>
      </div>

      <ApiKeyModal
        isOpen={isApiKeyModalOpen}
        onClose={() => setIsApiKeyModalOpen(false)}
        currentKey={apiKey}
        storageType={storageType}
        onSave={updateApiKey}
        onClear={clearApiKey}
      />
    </div>
  );
};
