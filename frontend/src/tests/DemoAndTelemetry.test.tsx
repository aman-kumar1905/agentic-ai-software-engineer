import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { NewRunPage } from '../pages/NewRunPage';
import { RunDetailPage } from '../pages/RunDetailPage';
import { LiveTerminal } from '../components/runs/LiveTerminal';
import { demoApi } from '../api/demo';
import { ApiClientError } from '../api/client';
import { DemoPreset } from '../types/api';

vi.mock('../api/demo', () => ({
  demoApi: {
    getPresets: vi.fn(),
    startDemoRun: vi.fn(),
    getDemoRunStatus: vi.fn(),
    getDemoRunEvents: vi.fn(),
  },
}));

const mockedGetPresets = demoApi.getPresets as unknown as ReturnType<typeof vi.fn>;
const mockedStartDemoRun = demoApi.startDemoRun as unknown as ReturnType<typeof vi.fn>;

const samplePreset: DemoPreset = {
  preset_id: 'ledger-service',
  title: 'Multi-File Currency & Idempotency Bug',
  subtitle: 'Decimal precision fix',
  category: 'Multi-File Logic Bug',
  default_prompt: 'Fix rounding',
  target_files: ['ledger/currency.py'],
  highlights: ['Hybrid BM25+FAISS', '6-gate QA'],
  replay: {
    preset_id: 'ledger-service',
    task_id: 'ledger-currency-rounding',
    prompt: 'Fix rounding',
    revisions: 0,
    security_gate_triggered: false,
    latency_ms: 900,
    run_status: {
      run_id: 'bench_ledger',
      status: 'WAITING_APPROVAL',
      current_node: 'human_approval',
      sandbox_mode: 'demo_local',
      git_diff: {
        branch_name: 'agent/fix',
        patch_hash: 'abc123def456',
        files_changed: ['ledger/currency.py'],
        lines_added: 3,
        lines_deleted: 1,
        unified_diff: '--- a/ledger/currency.py\n+++ b/ledger/currency.py\n@@ -1 +1 @@\n-old\n+new\n',
        is_no_op: false,
        risk_score: 'LOW',
        risk_reasons: [],
      },
      rag_context: {
        chunks: [
          {
            file_path: 'ledger/currency.py',
            symbol_name: 'convert_amount',
            rrf_score: 0.0325,
            snippet: 'def convert_amount(): ...',
          },
        ],
        rag_evaluation: {
          status: 'RAG_RETRIEVAL_SUCCESS',
          confidence: 0.91,
        },
        query_rewrites: ['currency rounding convert_amount'],
      },
      node_telemetry: [
        {
          node: 'developer_node',
          provider: 'groq',
          model: 'llama-3.3-70b-versatile',
          duration_ms: 412.5,
          fallback_triggered: true,
          fallback_chain: ['nvidia', 'groq'],
        },
      ],
    },
    events: [
      {
        event_id: 'ev1',
        run_id: 'bench_ledger',
        organization_id: 'demo-public',
        event_type: 'ROUTER_COMPLETED',
        node: 'router',
        safe_metadata: {},
        timestamp: new Date().toISOString(),
      },
    ],
  },
};

describe('Phase 3.2 Demo & Observability UI', () => {
  beforeEach(() => {
    mockedGetPresets.mockReset();
    mockedStartDemoRun.mockReset();
  });

  it('renders 1-click Instant Interactive Replay CTA and invokes onOpenReplay', async () => {
    mockedGetPresets.mockResolvedValue({
      demo_sandbox_mode: true,
      sandbox_mode: 'demo_local',
      rate_limit_per_hour: 5,
      remaining_quota: 4,
      presets: [samplePreset],
    });

    const onOpenReplay = vi.fn();
    render(<NewRunPage onRunCreated={vi.fn()} onOpenReplay={onOpenReplay} />);

    await waitFor(() => {
      expect(screen.getByText('Multi-File Currency & Idempotency Bug')).toBeTruthy();
    });
    expect(screen.getByText(/Live AI Quota: 4\/5 runs remaining/i)).toBeTruthy();

    fireEvent.click(screen.getByText('Instant Interactive Replay'));
    expect(onOpenReplay).toHaveBeenCalledTimes(1);
    expect(onOpenReplay).toHaveBeenCalledWith(samplePreset.replay);
  });

  it('shows rate-limit notice with Instant Replay fallback on HTTP 429', async () => {
    mockedGetPresets.mockResolvedValue({
      demo_sandbox_mode: true,
      sandbox_mode: 'demo_local',
      rate_limit_per_hour: 5,
      remaining_quota: 1,
      presets: [samplePreset],
    });
    mockedStartDemoRun.mockRejectedValue(
      new ApiClientError({ status: 429, message: 'Rate limit exceeded: max 5 live demo runs/hr' })
    );

    const onOpenReplay = vi.fn();
    render(<NewRunPage onRunCreated={vi.fn()} onOpenReplay={onOpenReplay} />);

    await waitFor(() => {
      expect(screen.getByText('Run Live with AI')).toBeTruthy();
    });

    fireEvent.click(screen.getByText('Run Live with AI'));

    await waitFor(() => {
      expect(screen.getByText(/Rate limit exceeded/i)).toBeTruthy();
    });

    fireEvent.click(screen.getByText('Open Instant Replay Instead'));
    expect(onOpenReplay).toHaveBeenCalledTimes(1);
  });

  it('renders RAG Context, Per-Node LLM Failover telemetry, and dynamic Sandbox Isolation Badge', () => {
    render(
      <RunDetailPage
        runId="replay_ledger-service"
        replay={samplePreset.replay}
        onBack={vi.fn()}
      />
    );

    expect(screen.getByTestId('interactive-replay-banner')).toBeTruthy();
    expect(screen.getByTestId('rag-context-panel')).toBeTruthy();
    expect(screen.getByText(/RAG_RETRIEVAL_SUCCESS \(91%\)/)).toBeTruthy();
    expect(screen.getByText(/ledger\/currency\.py :: convert_amount/)).toBeTruthy();
    expect(screen.getByText(/FAILOVER: nvidia -> groq/)).toBeTruthy();
    expect(
      screen.getByText(
        /Demo Restricted Sandbox \(Bundled Repos Only\) — Production uses Isolated Docker\/EC2 Worker/
      )
    ).toBeTruthy();
    expect(screen.queryByText('VERIFIED ISOLATED')).toBeNull();
  });

  it('renders docker_remote and local sandbox isolation badges accurately in LiveTerminal', () => {
    const { rerender } = render(
      <LiveTerminal events={[]} status="RUNNING" sandboxMode="docker_remote" />
    );
    expect(
      screen.getByText('Isolated Docker/EC2 Sandbox Worker (Network-Disabled, Read-Only FS)')
    ).toBeTruthy();

    rerender(<LiveTerminal events={[]} status="RUNNING" sandboxMode="local" />);
    expect(screen.getByText('Local Dev Sandbox')).toBeTruthy();
  });
});
