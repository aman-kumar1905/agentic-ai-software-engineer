import React, { useState } from 'react';
import { Layout } from './components/layout/Layout';
import { NavPage } from './components/layout/Sidebar';
import { OverviewPage } from './pages/OverviewPage';
import { NewRunPage } from './pages/NewRunPage';
import { RunsPage } from './pages/RunsPage';
import { RunDetailPage } from './pages/RunDetailPage';
import { ApprovalPage } from './pages/ApprovalPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { AuditPage } from './pages/AuditPage';
import { SettingsPage } from './pages/SettingsPage';
import { useRunsList } from './hooks/useRunsList';
import { useAuth } from './hooks/useAuth';
import { DemoReplayPayload } from './types/api';
import './styles/globals.css';
import './styles/components.css';

export const App: React.FC = () => {
  const [currentPage, setCurrentPage] = useState<NavPage>(() => {
    if (typeof window !== 'undefined') {
      const p = new URLSearchParams(window.location.search).get('page') as NavPage;
      if (p && ['overview', 'new-run', 'runs', 'approvals', 'analytics', 'audit', 'settings'].includes(p)) {
        return p;
      }
    }
    return 'overview';
  });
  const [selectedRunId, setSelectedRunId] = useState<string | null>(() => {
    if (typeof window !== 'undefined') {
      return new URLSearchParams(window.location.search).get('runId');
    }
    return null;
  });
  const [activeReplay, setActiveReplay] = useState<DemoReplayPayload | null>(null);
  const [apiKeyModalOpen, setApiKeyModalOpen] = useState(false);

  const { runs: pendingApprovalRuns, refetch: refetchPending } = useRunsList({
    status: 'WAITING_APPROVAL',
  });
  const { context } = useAuth();

  const canApprove =
    context?.role === 'OWNER' ||
    context?.role === 'ADMIN' ||
    context?.role === 'REVIEWER' ||
    context?.role === 'SECURITY_REVIEWER' ||
    (context?.permissions?.includes('RUN_APPROVE') ?? true);

  const handleNavigate = (page: NavPage) => {
    setSelectedRunId(null);
    setActiveReplay(null);
    setCurrentPage(page);
    refetchPending();
  };

  const handleSelectRun = (runId: string) => {
    setActiveReplay(null);
    setSelectedRunId(runId);
  };

  const handleRunCreated = (runId: string) => {
    setActiveReplay(null);
    setSelectedRunId(runId);
    refetchPending();
  };

  const handleOpenReplay = (replay: DemoReplayPayload) => {
    setActiveReplay(replay);
    setSelectedRunId(`replay_${replay.preset_id}`);
  };

  return (
    <Layout
      currentPage={currentPage}
      onNavigate={handleNavigate}
      waitingApprovalCount={pendingApprovalRuns.length}
      onRefresh={refetchPending}
      apiKeyModalOpen={apiKeyModalOpen}
      onApiKeyModalOpenChange={setApiKeyModalOpen}
    >
      {selectedRunId ? (
        <RunDetailPage
          runId={selectedRunId}
          replay={activeReplay}
          onBack={() => {
            setSelectedRunId(null);
            setActiveReplay(null);
          }}
          canApprove={canApprove}
        />
      ) : currentPage === 'overview' ? (
        <OverviewPage
          onNavigateToNewRun={() => handleNavigate('new-run')}
          onSelectRun={handleSelectRun}
          onOpenReplay={handleOpenReplay}
          onRunCreated={handleRunCreated}
          onOpenApiKeyModal={() => setApiKeyModalOpen(true)}
        />
      ) : currentPage === 'new-run' ? (
        <NewRunPage onRunCreated={handleRunCreated} onOpenReplay={handleOpenReplay} />
      ) : currentPage === 'runs' ? (
        <RunsPage
          onSelectRun={handleSelectRun}
          onNavigateNewRun={() => handleNavigate('new-run')}
        />
      ) : currentPage === 'approvals' ? (
        <ApprovalPage
          canApprove={canApprove}
          onSelectRun={handleSelectRun}
          onNavigateRuns={() => handleNavigate('runs')}
        />
      ) : currentPage === 'analytics' ? (
        <AnalyticsPage />
      ) : currentPage === 'audit' ? (
        <AuditPage />
      ) : currentPage === 'settings' ? (
        <SettingsPage />
      ) : (
        <OverviewPage
          onNavigateToNewRun={() => handleNavigate('new-run')}
          onSelectRun={handleSelectRun}
          onOpenReplay={handleOpenReplay}
          onRunCreated={handleRunCreated}
          onOpenApiKeyModal={() => setApiKeyModalOpen(true)}
        />
      )}
    </Layout>
  );
};

export default App;
