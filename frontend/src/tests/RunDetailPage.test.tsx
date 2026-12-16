import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import { RunDetailPage } from '../pages/RunDetailPage';
import * as runPollingModule from '../hooks/useRunPolling';
import { RunStatusResponse, TelemetryEvent } from '../types/api';
import { GitDiffSummary } from '../types/diff';

vi.mock('../hooks/useRunPolling', () => ({
  useRunPolling: vi.fn(),
}));

describe('RunDetailPage - Safe State & PR Publication Gating', () => {
  const mockRefetch = vi.fn();
  const mockBack = vi.fn();

  const validDiff: GitDiffSummary = {
    branch_name: 'agent/fix-overflow',
    files_changed: ['src/math.py'],
    lines_added: 5,
    lines_deleted: 1,
    unified_diff: '@@ -1 +1 @@',
    risk_score: 'LOW',
    risk_reasons: [],
    patch_hash: 'sha256:1234567890abcdef',
    is_no_op: false,
  };

  const setupPollingMock = (runStatus: RunStatusResponse | null, events: TelemetryEvent[] = []) => {
    vi.mocked(runPollingModule.useRunPolling).mockReturnValue({
      runStatus,
      events,
      error: null,
      loading: false,
      isPolling: false,
      refetch: mockRefetch,
      stopPolling: vi.fn(),
    });
  };

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('CRITICAL: Never renders an enabled Publish GitHub PR button for rejected runs', () => {
    const rejectedStatus: RunStatusResponse = {
      run_id: 'run_rejected_test',
      status: 'COMPLETED',
      git_diff: validDiff,
    };

    const events: TelemetryEvent[] = [
      {
        event_id: 'ev_1',
        run_id: 'run_rejected_test',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:00:00Z',
        event_type: 'RUN_STARTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_denied',
        run_id: 'run_rejected_test',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:05:00Z',
        event_type: 'APPROVAL_DENIED',
        safe_metadata: { reason: 'Code violates style guidelines' },
      },
    ];

    setupPollingMock(rejectedStatus, events);

    render(<RunDetailPage runId="run_rejected_test" onBack={mockBack} />);

    // Assert the publish button is NOT present
    expect(screen.queryByText('Publish GitHub PR')).toBeNull();

    // Assert the rejection alert is visibly rendered to the operator
    expect(
      screen.getByText(/Proposed changes were rejected during Human-In-The-Loop review/i)
    ).toBeDefined();
  });

  it('Renders an active Publish GitHub PR button for eligible approved and committed runs', () => {
    const eligibleStatus: RunStatusResponse = {
      run_id: 'run_eligible_test',
      status: 'COMPLETED',
      git_diff: validDiff,
      qa_result: {
        status: 'PASS',
        confidence: 0.95,
        regression_risk: 'LOW',
        checks: [],
        issues: [],
        test_cases: ['test_math'],
        summary: 'All checks passed',
      },
    };

    const events: TelemetryEvent[] = [
      {
        event_id: 'ev_1',
        run_id: 'run_eligible_test',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:00:00Z',
        event_type: 'RUN_STARTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_granted',
        run_id: 'run_eligible_test',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:05:00Z',
        event_type: 'APPROVAL_GRANTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_commit',
        run_id: 'run_eligible_test',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:06:00Z',
        event_type: 'COMMIT_COMPLETED',
        safe_metadata: {},
      },
    ];

    setupPollingMock(eligibleStatus, events);

    render(<RunDetailPage runId="run_eligible_test" onBack={mockBack} />);

    // Assert the publish button IS rendered
    const publishBtn = screen.getByText('Publish GitHub PR');
    expect(publishBtn).toBeDefined();
    expect(publishBtn.closest('button')).not.toBeNull();
  });

  it('Renders direct link to published PR when run is ALREADY_PUBLISHED', () => {
    const alreadyPublishedStatus: RunStatusResponse = {
      run_id: 'run_already_pub',
      status: 'COMPLETED',
      git_diff: validDiff,
      pr_number: 42,
      pr_url: 'https://github.com/acme/repo/pull/42',
      pr_status: 'PUBLISHED',
    };

    setupPollingMock(alreadyPublishedStatus);

    render(<RunDetailPage runId="run_already_pub" onBack={mockBack} />);

    expect(screen.queryByText('Publish GitHub PR')).toBeNull();
    const prLink = screen.getByText('PR #42 ↗');
    expect(prLink).toBeDefined();
    expect(prLink.closest('a')?.getAttribute('href')).toBe('https://github.com/acme/repo/pull/42');
  });

  it('Does not expose Publish GitHub PR for FAILED runs', () => {
    const failedStatus: RunStatusResponse = {
      run_id: 'run_failed_test',
      status: 'FAILED',
      error_summary: 'Sandbox execution error',
    };

    setupPollingMock(failedStatus);

    render(<RunDetailPage runId="run_failed_test" onBack={mockBack} />);

    expect(screen.queryByText('Publish GitHub PR')).toBeNull();
    expect(screen.getByText(/Sandbox execution error/i)).toBeDefined();
  });

  it('Renders ApprovalPanel when run is WAITING_APPROVAL, without PR publish button', () => {
    const waitingStatus: RunStatusResponse = {
      run_id: 'run_waiting_test',
      status: 'WAITING_APPROVAL',
      git_diff: validDiff,
    };

    setupPollingMock(waitingStatus);

    render(<RunDetailPage runId="run_waiting_test" onBack={mockBack} />);

    expect(screen.queryByText('Publish GitHub PR')).toBeNull();
    expect(screen.getByText('Human-In-The-Loop Approval Gate')).toBeDefined();
    expect(screen.getByText('Approve & Commit')).toBeDefined();
  });

  it('Renders the integrated Mission Control cockpit with Terminal, Revision Journal, and Committed Changes', () => {
    const completedStatus: RunStatusResponse = {
      run_id: 'run_cockpit_full',
      status: 'COMPLETED',
      git_diff: validDiff,
      qa_result: {
        status: 'PASS',
        confidence: 0.98,
        regression_risk: 'LOW',
        checks: [],
        issues: [],
        test_cases: ['test_math'],
        summary: 'All 14 tests passed in isolated container',
      },
    };

    const events: TelemetryEvent[] = [
      {
        event_id: 'ev_1',
        run_id: 'run_cockpit_full',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:00:00Z',
        event_type: 'RUN_STARTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_rev',
        run_id: 'run_cockpit_full',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:01:00Z',
        event_type: 'REVISION_COMPLETED',
        duration_ms: 1200,
        safe_metadata: { revision_count: 1, failure_category: 'TEST_FAILURE' },
      },
      {
        event_id: 'ev_grant',
        run_id: 'run_cockpit_full',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:02:00Z',
        event_type: 'APPROVAL_GRANTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_commit',
        run_id: 'run_cockpit_full',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:02:30Z',
        event_type: 'COMMIT_COMPLETED',
        safe_metadata: {},
      },
    ];

    setupPollingMock(completedStatus, events);

    render(<RunDetailPage runId="run_cockpit_full" onBack={mockBack} />);

    // 1. Branch badge in header
    expect(screen.getByText('agent/fix-overflow')).toBeDefined();

    // 2. Stepper with Attempt 1/3 badge
    expect(screen.getByText('Attempt 1/3')).toBeDefined();

    // 3. Committed Code Changes panel with UnifiedDiffView
    expect(screen.getByText('Committed Code Changes')).toBeDefined();
    expect(screen.getByText(/Files Changed:/i)).toBeDefined();

    // 4. Autonomous Revision Journal
    expect(screen.getByText('Autonomous Revision Journal')).toBeDefined();
    expect(screen.getByText(/1 iteration recorded/i)).toBeDefined();

    // 5. Execution Telemetry Stream Terminal
    expect(screen.getByText('EXECUTION TELEMETRY STREAM')).toBeDefined();
    expect(screen.getByText('Wall Clock Time')).toBeDefined();
  });
});
