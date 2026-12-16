import { describe, it, expect } from 'vitest';
import { evaluatePublishEligibility } from '../utils/publishEligibility';
import { RunStatusResponse, TelemetryEvent } from '../types/api';
import { GitDiffSummary } from '../types/diff';
import { QAResult } from '../types/qa';
import { PolicyEvaluationResult } from '../types/policy';

describe('evaluatePublishEligibility', () => {
  const validDiff: GitDiffSummary = {
    branch_name: 'agent/feature-branch',
    files_changed: ['src/payments/calculator.py'],
    lines_added: 4,
    lines_deleted: 1,
    unified_diff: '@@ -1 +1 @@\n- old\n+ new',
    risk_score: 'LOW',
    risk_reasons: [],
    patch_hash: 'sha256:7d4a98f84e1',
    is_no_op: false,
  };

  const passingQa: QAResult = {
    status: 'PASS',
    confidence: 0.98,
    regression_risk: 'LOW',
    checks: [],
    issues: [],
    test_cases: ['test_payments'],
    summary: 'All unit and regression tests passed in isolated container',
  };

  const allowedPolicy: PolicyEvaluationResult = {
    decision: 'ALLOW',
    violations: [],
    warnings: [],
    checks: { security: 'PASS' },
    requires_human_approval: false,
    policy_version: '1.0.0',
    evaluated_at: '2026-10-15T12:00:00Z',
  };

  it('returns IN_PROGRESS when runStatus is null', () => {
    const result = evaluatePublishEligibility(null);
    expect(result.canPublish).toBe(false);
    expect(result.status).toBe('IN_PROGRESS');
  });

  it('returns IN_PROGRESS for actively running or paused runs', () => {
    const runningStatus: RunStatusResponse = {
      run_id: 'run_1',
      status: 'RUNNING',
    };
    expect(evaluatePublishEligibility(runningStatus).canPublish).toBe(false);
    expect(evaluatePublishEligibility(runningStatus).status).toBe('IN_PROGRESS');

    const waitingStatus: RunStatusResponse = {
      run_id: 'run_2',
      status: 'WAITING_APPROVAL',
      git_diff: validDiff,
    };
    const waitingResult = evaluatePublishEligibility(waitingStatus);
    expect(waitingResult.canPublish).toBe(false);
    expect(waitingResult.status).toBe('IN_PROGRESS');
    expect(waitingResult.reasonMessage).toMatch(/awaiting human approval/i);
  });

  it('returns ALREADY_PUBLISHED when pr_url or pr_number is present', () => {
    const publishedStatus: RunStatusResponse = {
      run_id: 'run_pub',
      status: 'COMPLETED',
      git_diff: validDiff,
      pr_number: 104,
      pr_url: 'https://github.com/org/repo/pull/104',
      pr_status: 'PUBLISHED',
    };
    const result = evaluatePublishEligibility(publishedStatus);
    expect(result.canPublish).toBe(false);
    expect(result.status).toBe('ALREADY_PUBLISHED');
    expect(result.publishedUrl).toBe('https://github.com/org/repo/pull/104');
    expect(result.publishedNumber).toBe(104);
  });

  it('returns CANCELLED when status is CANCELLED or cancellation events are present', () => {
    const cancelledStatus: RunStatusResponse = {
      run_id: 'run_cancel',
      status: 'CANCELLED',
      git_diff: validDiff,
    };
    const res1 = evaluatePublishEligibility(cancelledStatus);
    expect(res1.canPublish).toBe(false);
    expect(res1.status).toBe('CANCELLED');

    const eventCancelledStatus: RunStatusResponse = {
      run_id: 'run_cancel_event',
      status: 'COMPLETED',
      git_diff: validDiff,
    };
    const events: TelemetryEvent[] = [
      {
        event_id: 'ev_1',
        run_id: 'run_cancel_event',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:00:00Z',
        event_type: 'RUN_CANCELLED',
        safe_metadata: {},
      },
    ];
    const res2 = evaluatePublishEligibility(eventCancelledStatus, events);
    expect(res2.canPublish).toBe(false);
    expect(res2.status).toBe('CANCELLED');
  });

  it('returns FAILED when status is FAILED or error events exist', () => {
    const failedStatus: RunStatusResponse = {
      run_id: 'run_failed',
      status: 'FAILED',
      error_summary: 'Docker sandbox exited with code 1',
    };
    const result = evaluatePublishEligibility(failedStatus);
    expect(result.canPublish).toBe(false);
    expect(result.status).toBe('FAILED');
    expect(result.reasonMessage).toContain('Docker sandbox exited with code 1');
  });

  it('returns BLOCKED when policy verdict is BLOCK', () => {
    const blockedStatus: RunStatusResponse = {
      run_id: 'run_blocked',
      status: 'COMPLETED',
      git_diff: validDiff,
      policy_result: {
        decision: 'BLOCK',
        violations: [
          { rule: 'protect_infra', message: 'Attempted to modify protected infra directory', severity: 'BLOCK' },
        ],
        warnings: [],
        checks: { security: 'FAIL' },
        requires_human_approval: true,
        policy_version: '1.0.0',
        evaluated_at: '2026-10-15T12:00:00Z',
      },
    };
    const result = evaluatePublishEligibility(blockedStatus);
    expect(result.canPublish).toBe(false);
    expect(result.status).toBe('BLOCKED');
  });

  it('CRITICAL: returns REJECTED when APPROVAL_DENIED event exists even if status is COMPLETED', () => {
    const rejectedStatus: RunStatusResponse = {
      run_id: 'run_rejected',
      status: 'COMPLETED',
      git_diff: validDiff,
      qa_result: passingQa,
      policy_result: allowedPolicy,
    };

    const events: TelemetryEvent[] = [
      {
        event_id: 'ev_start',
        run_id: 'run_rejected',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:00:00Z',
        event_type: 'RUN_STARTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_app_req',
        run_id: 'run_rejected',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:02:00Z',
        event_type: 'APPROVAL_REQUESTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_app_denied',
        run_id: 'run_rejected',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:03:00Z',
        event_type: 'APPROVAL_DENIED',
        safe_metadata: { reason: 'Architecture violation' },
      },
    ];

    const result = evaluatePublishEligibility(rejectedStatus, events);
    expect(result.canPublish).toBe(false);
    expect(result.status).toBe('REJECTED');
    expect(result.reasonMessage).toMatch(/rejected during Human-In-The-Loop review/i);
  });

  it('returns NOT_COMMITTED when approval was requested but commit event was not recorded', () => {
    const uncommittedStatus: RunStatusResponse = {
      run_id: 'run_uncommitted',
      status: 'COMPLETED',
      git_diff: validDiff,
      qa_result: passingQa,
      policy_result: allowedPolicy,
    };

    const events: TelemetryEvent[] = [
      {
        event_id: 'ev_app_req',
        run_id: 'run_uncommitted',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:02:00Z',
        event_type: 'APPROVAL_REQUESTED',
        safe_metadata: {},
      },
    ];

    const result = evaluatePublishEligibility(uncommittedStatus, events);
    expect(result.canPublish).toBe(false);
    expect(result.status).toBe('NOT_COMMITTED');
  });

  it('returns NO_CHANGES when git_diff is missing, is_no_op, or files_changed is empty', () => {
    const noDiffStatus: RunStatusResponse = {
      run_id: 'run_nodiff',
      status: 'COMPLETED',
      git_diff: null,
      qa_result: passingQa,
    };
    expect(evaluatePublishEligibility(noDiffStatus).canPublish).toBe(false);
    expect(evaluatePublishEligibility(noDiffStatus).status).toBe('NO_CHANGES');

    const noOpDiffStatus: RunStatusResponse = {
      run_id: 'run_noop',
      status: 'COMPLETED',
      git_diff: {
        ...validDiff,
        is_no_op: true,
      },
      qa_result: passingQa,
    };
    expect(evaluatePublishEligibility(noOpDiffStatus).canPublish).toBe(false);
    expect(evaluatePublishEligibility(noOpDiffStatus).status).toBe('NO_CHANGES');

    const emptyFilesDiffStatus: RunStatusResponse = {
      run_id: 'run_emptyfiles',
      status: 'COMPLETED',
      git_diff: {
        ...validDiff,
        files_changed: [],
      },
      qa_result: passingQa,
    };
    expect(evaluatePublishEligibility(emptyFilesDiffStatus).canPublish).toBe(false);
    expect(evaluatePublishEligibility(emptyFilesDiffStatus).status).toBe('NO_CHANGES');
  });

  it('returns FAILED when QA result status is not PASS', () => {
    const failedQaStatus: RunStatusResponse = {
      run_id: 'run_bad_qa',
      status: 'COMPLETED',
      git_diff: validDiff,
      qa_result: {
        status: 'FAIL',
        confidence: 0.5,
        regression_risk: 'HIGH',
        checks: [],
        issues: [],
        test_cases: [],
        summary: 'Unit test assertion failed',
      },
    };
    const result = evaluatePublishEligibility(failedQaStatus);
    expect(result.canPublish).toBe(false);
    expect(result.status).toBe('FAILED');
    expect(result.reasonMessage).toMatch(/QA verification did not pass/i);
  });

  it('returns ELIGIBLE for approved, verified, and committed runs with valid diff', () => {
    const eligibleStatus: RunStatusResponse = {
      run_id: 'run_eligible',
      status: 'COMPLETED',
      git_diff: validDiff,
      qa_result: passingQa,
      policy_result: allowedPolicy,
    };

    const events: TelemetryEvent[] = [
      {
        event_id: 'ev_1',
        run_id: 'run_eligible',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:00:00Z',
        event_type: 'RUN_STARTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_2',
        run_id: 'run_eligible',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:01:00Z',
        event_type: 'APPROVAL_REQUESTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_3',
        run_id: 'run_eligible',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:02:00Z',
        event_type: 'APPROVAL_GRANTED',
        safe_metadata: {},
      },
      {
        event_id: 'ev_4',
        run_id: 'run_eligible',
        organization_id: 'org_1',
        timestamp: '2026-10-15T12:02:30Z',
        event_type: 'COMMIT_COMPLETED',
        safe_metadata: {},
      },
    ];

    const result = evaluatePublishEligibility(eligibleStatus, events);
    expect(result.canPublish).toBe(true);
    expect(result.status).toBe('ELIGIBLE');
    expect(result.reasonMessage).toMatch(/Ready to publish/i);
  });
});
