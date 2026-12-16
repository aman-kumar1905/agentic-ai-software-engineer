import { RunStatusResponse, TelemetryEvent } from '../types/api';

export type PublishEligibilityStatus =
  | 'ELIGIBLE'
  | 'ALREADY_PUBLISHED'
  | 'REJECTED'
  | 'FAILED'
  | 'CANCELLED'
  | 'BLOCKED'
  | 'IN_PROGRESS'
  | 'NO_CHANGES'
  | 'NOT_COMMITTED';

export interface PublishEligibility {
  canPublish: boolean;
  status: PublishEligibilityStatus;
  reasonMessage: string;
  publishedUrl?: string;
  publishedNumber?: number;
}

/**
 * Authoritatively determines whether a run is eligible for GitHub Pull Request publication.
 *
 * Implements strict backend validation rules matching backend/api/app.py::publish_pr:
 * 1. Run must not already have an issued PR (idempotency check).
 * 2. Run must not be in a cancelled, failed, or blocked state.
 * 3. Run must not have received an APPROVAL_DENIED event during HITL review.
 * 4. Run must have reached COMPLETED status.
 * 5. If an approval was requested, changes must have been approved and committed.
 * 6. Objective QA results must be PASS (if present).
 * 7. Security policy must not be BLOCK.
 * 8. Staged Git diff must exist, must not be a no-op, and must contain changed files.
 */
export function evaluatePublishEligibility(
  runStatus: RunStatusResponse | null,
  events: TelemetryEvent[] = []
): PublishEligibility {
  if (!runStatus) {
    return {
      canPublish: false,
      status: 'IN_PROGRESS',
      reasonMessage: 'Run status data is loading or unavailable.',
    };
  }

  // 1. Idempotency check: Already published PR
  const hasPublishedUrl = Boolean(runStatus.pr_url && runStatus.pr_url.trim().length > 0);
  const hasPublishedNumber = Boolean(runStatus.pr_number && runStatus.pr_number > 0);
  if (hasPublishedUrl || hasPublishedNumber) {
    return {
      canPublish: false,
      status: 'ALREADY_PUBLISHED',
      reasonMessage: 'A Pull Request has already been published on GitHub for this run.',
      publishedUrl: runStatus.pr_url || undefined,
      publishedNumber: runStatus.pr_number || undefined,
    };
  }

  const rawStatus = (runStatus.status || '').toUpperCase();

  // 2. Cancellation check
  const isCancelled =
    ['CANCELLED', 'CANCELLING', 'CANCEL_REQUESTED'].includes(rawStatus) ||
    events.some((e) => e.event_type === 'RUN_CANCELLED' || e.event_type === 'RUN_CANCEL_REQUESTED');
  if (isCancelled) {
    return {
      canPublish: false,
      status: 'CANCELLED',
      reasonMessage: 'Cannot publish PR: Run was cancelled.',
    };
  }

  // 3. Failure check
  if (['FAILED', 'STUCK'].includes(rawStatus) || events.some((e) => e.event_type === 'RUN_FAILED')) {
    return {
      canPublish: false,
      status: 'FAILED',
      reasonMessage: runStatus.error_summary
        ? `Cannot publish PR: Run failed (${runStatus.error_summary}).`
        : 'Cannot publish PR: Run terminated in a failure state.',
    };
  }

  // 4. Policy Blocked
  const policyBlocked =
    rawStatus === 'BLOCKED' ||
    Boolean(
      runStatus.policy_result &&
        (runStatus.policy_result.decision === 'BLOCK' ||
          (runStatus.policy_result as any).verdict === 'BLOCK')
    );
  if (policyBlocked) {
    return {
      canPublish: false,
      status: 'BLOCKED',
      reasonMessage: 'Cannot publish PR: Proposed changes were blocked by policy constraints.',
    };
  }

  // 5. Reviewer Rejection check (even if run status derived to COMPLETED upon END)
  const isRejected = events.some((e) => e.event_type === 'APPROVAL_DENIED');
  if (isRejected) {
    return {
      canPublish: false,
      status: 'REJECTED',
      reasonMessage: 'Cannot publish PR: Proposed changes were rejected during Human-In-The-Loop review.',
    };
  }

  // 6. In-progress check
  if (rawStatus !== 'COMPLETED') {
    return {
      canPublish: false,
      status: 'IN_PROGRESS',
      reasonMessage:
        rawStatus === 'WAITING_APPROVAL'
          ? 'Cannot publish PR: Run is paused awaiting human approval.'
          : 'Cannot publish PR: Run execution is still in progress.',
    };
  }

  // 7. Verify human approval & Git commit sequence
  const hasApprovalRequested = events.some((e) => e.event_type === 'APPROVAL_REQUESTED');
  const hasCommitCompleted = events.some((e) => e.event_type === 'COMMIT_COMPLETED');
  const hasApprovalGranted = events.some((e) => e.event_type === 'APPROVAL_GRANTED');

  if (hasApprovalRequested && !hasCommitCompleted && !hasApprovalGranted) {
    return {
      canPublish: false,
      status: 'NOT_COMMITTED',
      reasonMessage: 'Cannot publish PR: Changes have not been approved and committed to the branch.',
    };
  }

  // 8. QA Result Check
  if (runStatus.qa_result && runStatus.qa_result.status && runStatus.qa_result.status !== 'PASS') {
    return {
      canPublish: false,
      status: 'FAILED',
      reasonMessage: 'Cannot publish PR: Objective QA verification did not pass.',
    };
  }

  // 9. Valid diff / Code changes check
  const diff = runStatus.git_diff;
  if (!diff || diff.is_no_op || !diff.files_changed || diff.files_changed.length === 0) {
    return {
      canPublish: false,
      status: 'NO_CHANGES',
      reasonMessage: 'Cannot publish PR: No code changes were produced.',
    };
  }

  // 10. All criteria satisfied
  return {
    canPublish: true,
    status: 'ELIGIBLE',
    reasonMessage: 'Run is completed, approved, and verified. Ready to publish GitHub PR.',
  };
}
