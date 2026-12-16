import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import { RunsPage } from '../pages/RunsPage';
import { runsApi } from '../api/runs';
import { RunRecord } from '../types/telemetry';

vi.mock('../api/runs', () => ({
  runsApi: {
    listRuns: vi.fn(),
    getRunEvents: vi.fn(),
  },
}));

const mockedListRuns = runsApi.listRuns as unknown as ReturnType<typeof vi.fn>;
const mockedGetRunEvents = runsApi.getRunEvents as unknown as ReturnType<typeof vi.fn>;

const sampleRuns: RunRecord[] = [
  {
    run_id: 'run_alpha_1',
    organization_id: 'org_test',
    user_message: 'Add auth middleware guard',
    repository: 'github.com/acme/backend',
    branch: 'feat/auth-guard',
    status: 'WAITING_APPROVAL',
    created_at: '2026-10-15T10:00:00Z',
    duration_seconds: 18.4,
    revision_count: 1,
    qa_passed: true,
    risk_score: 12,
    patch_hash: 'abc1234567890abcdef',
    pr_published: false,
    input_tokens: 100,
    output_tokens: 200,
    total_tokens: 300,
    currency: 'USD',
    approval_required: true,
  },
  {
    run_id: 'run_beta_2',
    organization_id: 'org_test',
    user_message: 'Fix memory leak in websocket pool',
    repository: 'github.com/acme/ws-service',
    branch: 'fix/memleak',
    status: 'COMPLETED',
    created_at: '2026-10-15T11:00:00Z',
    duration_seconds: 42.1,
    revision_count: 0,
    qa_passed: true,
    risk_score: 5,
    patch_hash: 'def9876543210fedcba',
    pr_published: true,
    pr_url: 'https://github.com/acme/ws-service/pull/42',
    pr_number: 42,
    input_tokens: 150,
    output_tokens: 250,
    total_tokens: 400,
    currency: 'USD',
    approval_required: false,
  },
  {
    run_id: 'run_gamma_3',
    organization_id: 'org_test',
    user_message: 'Refactor database migration script',
    repository: 'github.com/acme/db',
    branch: 'refactor/db',
    status: 'FAILED',
    created_at: '2026-10-15T12:00:00Z',
    duration_seconds: 8.2,
    revision_count: 3,
    qa_passed: false,
    risk_score: 85,
    patch_hash: null,
    pr_published: false,
    input_tokens: 80,
    output_tokens: 120,
    total_tokens: 200,
    currency: 'USD',
    approval_required: false,
  },
];

describe('RunsPage - Execution Ledger & Explorer', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockedListRuns.mockResolvedValue({
      runs: sampleRuns,
      total: sampleRuns.length,
      limit: 50,
      offset: 0,
    });
    mockedGetRunEvents.mockResolvedValue({
      run_id: 'run_alpha_1',
      events: [
        {
          event_id: 'ev_1',
          run_id: 'run_alpha_1',
          organization_id: 'org_test',
          timestamp: '2026-10-15T10:00:01Z',
          event_type: 'ROUTER_DECISION',
          safe_metadata: {},
        },
      ],
    });
  });

  it('renders the execution ledger masthead with record counts and title', async () => {
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    expect(
      screen.getByText('AUTONOMOUS ENGINEERING RUNS // EXECUTION LEDGER')
    ).toBeDefined();
    expect(screen.getByText('3 of 3')).toBeDefined();
  });

  it('renders table rows with accurate metadata (run IDs, specification, branch, status, QA verdict, duration)', async () => {
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    // Check Run IDs
    expect(screen.getByText('run_alpha_1')).toBeDefined();
    expect(screen.getByText('run_beta_2')).toBeDefined();
    expect(screen.getByText('run_gamma_3')).toBeDefined();

    // Check Task Specifications
    expect(screen.getByText('Add auth middleware guard')).toBeDefined();
    expect(screen.getByText('Fix memory leak in websocket pool')).toBeDefined();
    expect(screen.getByText('Refactor database migration script')).toBeDefined();

    // Check Branches
    expect(screen.getByText('feat/auth-guard')).toBeDefined();
    expect(screen.getByText('fix/memleak')).toBeDefined();
    expect(screen.getByText('refactor/db')).toBeDefined();

    // Check QA verdicts
    expect(screen.getAllByText('PASS').length).toBe(2);
    expect(screen.getByText('FAIL')).toBeDefined();

    // Check Revisions
    expect(screen.getByText('Rev 1/3')).toBeDefined();
    expect(screen.getByText('Rev 3/3')).toBeDefined();

    // Check Durations
    expect(screen.getByText('18.4s')).toBeDefined();
    expect(screen.getByText('42.1s')).toBeDefined();
    expect(screen.getByText('8.2s')).toBeDefined();

    // Check PR link for published run
    const prLink = screen.getByRole('link', { name: /PR/i });
    expect(prLink.getAttribute('href')).toBe('https://github.com/acme/ws-service/pull/42');
  });

  it('calls onSelectRun when clicking a Run ID or Inspect button', async () => {
    const onSelectRun = vi.fn();
    await act(async () => {
      render(<RunsPage onSelectRun={onSelectRun} />);
    });

    const runLink = screen.getByText('run_alpha_1');
    fireEvent.click(runLink);
    expect(onSelectRun).toHaveBeenCalledWith('run_alpha_1');

    const inspectButtons = screen.getAllByRole('button', { name: /Inspect/i });
    fireEvent.click(inspectButtons[1]); // second row (run_beta_2)
    expect(onSelectRun).toHaveBeenCalledWith('run_beta_2');
  });

  it('calls onNavigateNewRun when clicking Dispatch New Task', async () => {
    const onNavigateNewRun = vi.fn();
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} onNavigateNewRun={onNavigateNewRun} />);
    });

    const dispatchBtn = screen.getByRole('button', { name: /Dispatch New Task/i });
    fireEvent.click(dispatchBtn);
    expect(onNavigateNewRun).toHaveBeenCalledTimes(1);
  });

  it('filters runs by quick filter pills and triggers listRuns with status', async () => {
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    const waitingPill = screen.getByRole('button', { name: /WAITING APPROVAL/i });
    await act(async () => {
      fireEvent.click(waitingPill);
    });

    expect(mockedListRuns).toHaveBeenCalledWith(
      expect.objectContaining({ status: 'WAITING_APPROVAL' })
    );

    const completedPill = screen.getByRole('button', { name: /^COMPLETED$/i });
    await act(async () => {
      fireEvent.click(completedPill);
    });

    expect(mockedListRuns).toHaveBeenCalledWith(
      expect.objectContaining({ status: 'COMPLETED' })
    );

    const allPill = screen.getByRole('button', { name: /ALL RUNS/i });
    await act(async () => {
      fireEvent.click(allPill);
    });

    expect(mockedListRuns).toHaveBeenCalledWith(
      expect.objectContaining({ status: undefined })
    );
  });

  it('filters runs using client-side keyword search', async () => {
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    const searchInput = screen.getByPlaceholderText(
      'Search by run ID, task prompt, repository, or branch...'
    );

    await act(async () => {
      fireEvent.change(searchInput, { target: { value: 'memleak' } });
    });

    expect(screen.getByText('run_beta_2')).toBeDefined();
    expect(screen.queryByText('run_alpha_1')).toBeNull();
    expect(screen.queryByText('run_gamma_3')).toBeNull();
  });

  it('resets filters and clears search input when Reset button is clicked', async () => {
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    const searchInput = screen.getByPlaceholderText(
      'Search by run ID, task prompt, repository, or branch...'
    );

    await act(async () => {
      fireEvent.change(searchInput, { target: { value: 'nonexistent-task' } });
    });

    // Should show empty state for filters
    expect(screen.getByText('No matching engineering runs found')).toBeDefined();

    const resetBtn = screen.getByRole('button', { name: /Reset Filters/i });
    await act(async () => {
      fireEvent.click(resetBtn);
    });

    expect(screen.getByText('run_alpha_1')).toBeDefined();
    expect((searchInput as HTMLInputElement).value).toBe('');
  });

  it('renders global empty state when total runs is 0', async () => {
    mockedListRuns.mockResolvedValueOnce({
      runs: [],
      total: 0,
      limit: 50,
      offset: 0,
    });

    const onNavigateNewRun = vi.fn();
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} onNavigateNewRun={onNavigateNewRun} />);
    });

    expect(screen.getByText('Execution ledger is empty')).toBeDefined();
    const dispatchBtn = screen.getByRole('button', { name: /Dispatch First Task/i });
    fireEvent.click(dispatchBtn);
    expect(onNavigateNewRun).toHaveBeenCalledTimes(1);
  });

  it('renders ErrorAlert when listRuns fails and retries on dismiss', async () => {
    mockedListRuns.mockRejectedValueOnce(new Error('Database gateway timeout'));

    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    expect(screen.getByText('Database gateway timeout')).toBeDefined();

    // Dismiss calls refetch
    const dismissBtn = screen.getByRole('button', { name: /Dismiss error/i });
    await act(async () => {
      fireEvent.click(dismissBtn);
    });

    expect(mockedListRuns).toHaveBeenCalledTimes(2);
  });

  it('opens timeline modal and fetches events when Events button is clicked', async () => {
    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    const eventsButtons = screen.getAllByRole('button', { name: /Events/i });
    await act(async () => {
      fireEvent.click(eventsButtons[0]);
    });

    expect(mockedGetRunEvents).toHaveBeenCalledWith('run_alpha_1');
    expect(screen.getByText(/Run Lifecycle Timeline: run_alpha_1/i)).toBeDefined();
  });

  it('copies Run ID to clipboard when copy button is clicked', async () => {
    const writeTextMock = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, {
      clipboard: {
        writeText: writeTextMock,
      },
    });

    await act(async () => {
      render(<RunsPage onSelectRun={vi.fn()} />);
    });

    const copyBtn = screen.getByRole('button', { name: 'Copy run ID run_alpha_1' });
    fireEvent.click(copyBtn);

    expect(writeTextMock).toHaveBeenCalledWith('run_alpha_1');
  });
});
