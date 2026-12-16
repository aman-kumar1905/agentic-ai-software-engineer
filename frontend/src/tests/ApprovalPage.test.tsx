import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import { ApprovalPage } from '../pages/ApprovalPage';
import { runsApi } from '../api/runs';
import { RunRecord } from '../types/telemetry';
import { RunStatusResponse } from '../types/api';

vi.mock('../api/runs', () => ({
  runsApi: {
    listRuns: vi.fn(),
    getRunStatus: vi.fn(),
    resumeRun: vi.fn(),
  },
}));

const mockedListRuns = runsApi.listRuns as unknown as ReturnType<typeof vi.fn>;
const mockedGetRunStatus = runsApi.getRunStatus as unknown as ReturnType<typeof vi.fn>;
const mockedResumeRun = runsApi.resumeRun as unknown as ReturnType<typeof vi.fn>;

const sampleWaitingRuns: RunRecord[] = [
  {
    run_id: 'run_waiting_alpha',
    organization_id: 'org_test',
    user_message: 'Add tenant isolation middleware to auth routes',
    repository: 'github.com/acme/backend',
    branch: 'feat/tenant-isolation',
    status: 'WAITING_APPROVAL',
    created_at: '2026-10-15T14:00:00Z',
    duration_seconds: 22.5,
    revision_count: 1,
    qa_passed: true,
    risk_score: 18,
    patch_hash: 'sha256_alpha_1234567890abcdef',
    pr_published: false,
    input_tokens: 120,
    output_tokens: 180,
    total_tokens: 300,
    currency: 'USD',
    approval_required: true,
  },
  {
    run_id: 'run_waiting_beta',
    organization_id: 'org_test',
    user_message: 'Drop legacy columns from users table migration',
    repository: 'github.com/acme/db',
    branch: 'migration/drop-legacy',
    status: 'WAITING_APPROVAL',
    created_at: '2026-10-15T15:00:00Z',
    duration_seconds: 14.1,
    revision_count: 0,
    qa_passed: true,
    risk_score: 65,
    patch_hash: 'sha256_beta_9876543210fedcba',
    pr_published: false,
    input_tokens: 90,
    output_tokens: 110,
    total_tokens: 200,
    currency: 'USD',
    approval_required: true,
  },
];

const mockStatusAlpha: RunStatusResponse = {
  run_id: 'run_waiting_alpha',
  status: 'WAITING_APPROVAL',
  git_diff: {
    branch_name: 'feat/tenant-isolation',
    files_changed: ['backend/middleware/tenant.py'],
    lines_added: 45,
    lines_deleted: 3,
    unified_diff: '--- a/backend/middleware/tenant.py\n+++ b/backend/middleware/tenant.py\n@@ -1,3 +1,4 @@\n+# Tenant isolation guard',
    patch_hash: 'sha256_alpha_1234567890abcdef',
    risk_score: 'LOW',
    risk_reasons: ['Modifies core authentication middleware'],
  },
  qa_result: {
    status: 'PASS',
    confidence: 1.0,
    regression_risk: 'LOW',
    checks: [
      {
        name: 'test_tenant_isolation',
        status: 'PASS',
        exit_code: 0,
        duration_ms: 120,
        stdout_summary: '24 passed',
        stderr_summary: '',
      },
    ],
    issues: [],
    test_cases: ['test_tenant_isolation'],
    summary: '24 unit tests passed in sandbox environment',
  },
  policy_result: {
    decision: 'REVIEW',
    violations: [],
    warnings: [],
    checks: {
      ast_path_containment: 'PASS',
    },
    requires_human_approval: true,
    policy_version: '1.0.0',
    evaluated_at: '2026-10-15T14:00:00Z',
  },
};

const mockStatusBeta: RunStatusResponse = {
  run_id: 'run_waiting_beta',
  status: 'WAITING_APPROVAL',
  git_diff: {
    branch_name: 'migration/drop-legacy',
    files_changed: ['migrations/0004_drop_legacy.sql'],
    lines_added: 12,
    lines_deleted: 85,
    unified_diff: '--- a/migrations/0004_drop_legacy.sql\n+++ b/migrations/0004_drop_legacy.sql\n@@ -1,5 +1,2 @@\n-ALTER TABLE users DROP COLUMN legacy_meta;',
    patch_hash: 'sha256_beta_9876543210fedcba',
    risk_score: 'HIGH',
    risk_reasons: ['Drops database table columns irreversibly'],
  },
  qa_result: {
    status: 'PASS',
    confidence: 0.95,
    regression_risk: 'HIGH',
    checks: [
      {
        name: 'migration_check',
        status: 'PASS',
        exit_code: 0,
        duration_ms: 80,
        stdout_summary: 'Schema valid',
        stderr_summary: '',
      },
    ],
    issues: [],
    test_cases: ['migration_check'],
    summary: 'Migration parsed successfully',
  },
  policy_result: {
    decision: 'BLOCK',
    violations: [
      {
        rule: 'no-drop-column',
        message: 'Dropping database columns requires explicit sign-off',
        severity: 'BLOCK',
      },
    ],
    warnings: [],
    checks: {
      schema_safety: 'FAIL',
    },
    requires_human_approval: true,
    policy_version: '1.0.0',
    evaluated_at: '2026-10-15T15:00:00Z',
  },
};

describe('ApprovalPage - Human-in-the-Loop Hub', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockedListRuns.mockResolvedValue({
      runs: sampleWaitingRuns,
      total: sampleWaitingRuns.length,
      limit: 50,
      offset: 0,
    });
    mockedGetRunStatus.mockImplementation(async (runId: string) => {
      if (runId === 'run_waiting_alpha') return mockStatusAlpha;
      if (runId === 'run_waiting_beta') return mockStatusBeta;
      throw new Error('Not found');
    });
    mockedResumeRun.mockResolvedValue({
      run_id: 'run_waiting_alpha',
      status: 'COMMITTING',
    });
  });

  it('renders masthead, pending count, and queue strip cards', async () => {
    await act(async () => {
      render(<ApprovalPage />);
    });

    expect(
      screen.getByText('HUMAN-IN-THE-LOOP APPROVAL DESK // SIGN-OFF GATE')
    ).toBeDefined();
    expect(screen.getByText('PENDING SIGN-OFF:')).toBeDefined();
    expect(screen.getByText('SELECT ACTIVE STAGED RUN FOR REVIEW (2 QUEUED)')).toBeDefined();

    // Check first run card
    expect(screen.getAllByText('run_waiting_alpha').length).toBeGreaterThan(0);
    expect(screen.getByText('Add tenant isolation middleware to auth routes')).toBeDefined();
    expect(screen.getAllByText('feat/tenant-isolation').length).toBeGreaterThan(0);

    // Check second run card
    expect(screen.getByText('run_waiting_beta')).toBeDefined();
    expect(screen.getByText('Drop legacy columns from users table migration')).toBeDefined();
    expect(screen.getByText('migration/drop-legacy')).toBeDefined();
  });

  it('renders review evidence for active run (QA gate, Policy gate, and diff)', async () => {
    await act(async () => {
      render(<ApprovalPage />);
    });

    // Wait for async artifacts to load
    await screen.findByText('Quality Assurance Gate');

    expect(mockedGetRunStatus).toHaveBeenCalledWith('run_waiting_alpha');

    // Context banner shows full run ID and branch
    expect(screen.getAllByText('run_waiting_alpha').length).toBeGreaterThan(0);

    // QA and Policy cards rendered
    expect(screen.getByText('Policy Engine Verdict')).toBeDefined();

    // Proposed changes and diff rendered
    expect(
      screen.getByText(/Proposed Code Changes \(Staged on Branch:/i)
    ).toBeDefined();
  });

  it('allows switching between pending runs in the queue strip', async () => {
    await act(async () => {
      render(<ApprovalPage />);
    });

    await screen.findByText('Quality Assurance Gate');

    const betaCard = screen.getByText('Drop legacy columns from users table migration').closest('button')!;
    await act(async () => {
      fireEvent.click(betaCard);
    });

    await screen.findByText('HIGH RISK');
    expect(mockedGetRunStatus).toHaveBeenCalledWith('run_waiting_beta');
    expect(screen.getAllByText('run_waiting_beta').length).toBeGreaterThan(0);
  });

  it('approves changes and refetches pending queue when Approve & Commit is clicked', async () => {
    await act(async () => {
      render(<ApprovalPage />);
    });

    const approveBtn = await screen.findByRole('button', {
      name: 'Approve proposed changes and commit to target branch',
    });

    await act(async () => {
      fireEvent.click(approveBtn);
    });

    expect(mockedResumeRun).toHaveBeenCalledWith('run_waiting_alpha', {
      approved: true,
      reviewer: 'HITL Reviewer',
      patch_hash: 'sha256_alpha_1234567890abcdef',
    });

    expect(mockedListRuns).toHaveBeenCalledTimes(2); // Initial fetch + refetch after decision
  });

  it('shows rejection reason prompt and submits rejection when confirmed', async () => {
    await act(async () => {
      render(<ApprovalPage />);
    });

    const rejectBtn = await screen.findByRole('button', { name: 'Reject proposed changes' });

    // First click reveals rejection reason input
    await act(async () => {
      fireEvent.click(rejectBtn);
    });

    const textarea = screen.getByPlaceholderText(
      'Explain why the proposed changes are being rejected...'
    );
    expect(textarea).toBeDefined();

    await act(async () => {
      fireEvent.change(textarea, {
        target: { value: 'Security review required for session token handling' },
      });
    });

    // Second click confirms rejection
    const confirmRejectBtn = screen.getByRole('button', { name: 'Reject proposed changes' });
    await act(async () => {
      fireEvent.click(confirmRejectBtn);
    });

    expect(mockedResumeRun).toHaveBeenCalledWith('run_waiting_alpha', {
      approved: false,
      reviewer: 'HITL Reviewer',
      rejection_reason: 'Security review required for session token handling',
      patch_hash: 'sha256_alpha_1234567890abcdef',
    });

    expect(mockedListRuns).toHaveBeenCalledTimes(2);
  });

  it('disables actions when canApprove is false and shows unauthorized warning', async () => {
    await act(async () => {
      render(<ApprovalPage canApprove={false} />);
    });

    expect(
      screen.getByText('Your current role does not have permission to approve changes.')
    ).toBeDefined();

    const approveBtn = await screen.findByRole('button', {
      name: 'Approve proposed changes and commit to target branch',
    });
    const rejectBtn = screen.getByRole('button', { name: 'Reject proposed changes' });

    expect(approveBtn.hasAttribute('disabled')).toBe(true);
    expect(rejectBtn.hasAttribute('disabled')).toBe(true);
  });

  it('renders ErrorAlert when resumeRun encounters a conflict or error', async () => {
    mockedResumeRun.mockRejectedValueOnce(
      new Error('Run has already completed or been cancelled.')
    );

    await act(async () => {
      render(<ApprovalPage />);
    });

    const approveBtn = await screen.findByRole('button', {
      name: 'Approve proposed changes and commit to target branch',
    });

    await act(async () => {
      fireEvent.click(approveBtn);
    });

    expect(
      await screen.findByText('Run has already completed or been cancelled.')
    ).toBeDefined();
  });

  it('renders clear empty state when no runs are waiting approval', async () => {
    mockedListRuns.mockResolvedValueOnce({
      runs: [],
      total: 0,
      limit: 50,
      offset: 0,
    });

    const onNavigateRuns = vi.fn();
    await act(async () => {
      render(<ApprovalPage onNavigateRuns={onNavigateRuns} />);
    });

    expect(
      screen.getByText('Approval Gate Cleared — No Runs Pending Sign-Off')
    ).toBeDefined();

    const browseBtn = screen.getByRole('button', { name: /Browse Execution Ledger/i });
    fireEvent.click(browseBtn);
    expect(onNavigateRuns).toHaveBeenCalledTimes(1);
  });

  it('calls onSelectRun when Open in Cockpit is clicked', async () => {
    const onSelectRun = vi.fn();
    await act(async () => {
      render(<ApprovalPage onSelectRun={onSelectRun} />);
    });

    const cockpitBtn = screen.getByRole('button', { name: /Open in Cockpit/i });
    fireEvent.click(cockpitBtn);
    expect(onSelectRun).toHaveBeenCalledWith('run_waiting_alpha');
  });
});
