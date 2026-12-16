import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import {
  RevisionHistoryCard,
  parseRevisionAttempts,
} from '../components/journal/RevisionHistoryCard';
import { TelemetryEvent } from '../types/telemetry';
import { QAResult } from '../types/qa';

describe('RevisionHistoryCard - Event-Driven Parsing & Render', () => {
  const passingQa: QAResult = {
    status: 'PASS',
    confidence: 0.95,
    regression_risk: 'LOW',
    checks: [],
    issues: [],
    test_cases: ['test_math'],
    summary: '14/14 tests passed in isolated container',
  };

  const failingQa: QAResult = {
    status: 'FAIL',
    confidence: 0.4,
    regression_risk: 'HIGH',
    checks: [],
    issues: [],
    test_cases: ['test_math'],
    summary: 'AssertionError: assert calculate_total(2, 3) == 5',
  };

  describe('parseRevisionAttempts', () => {
    it('returns empty array when events array is empty or null', () => {
      expect(parseRevisionAttempts([], passingQa)).toEqual([]);
      expect(parseRevisionAttempts(undefined as any, passingQa)).toEqual([]);
    });

    it('returns empty array when no revision events exist', () => {
      const nonRevisionEvents: TelemetryEvent[] = [
        {
          event_id: 'ev_1',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:00:00Z',
          event_type: 'ROUTER_DECISION',
          safe_metadata: {},
        },
      ];
      expect(parseRevisionAttempts(nonRevisionEvents, passingQa)).toEqual([]);
    });

    it('correctly parses multiple revision attempts with duration and category', () => {
      const events: TelemetryEvent[] = [
        {
          event_id: 'ev_qa_1',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:01:00Z',
          event_type: 'QA_COMPLETED',
          safe_metadata: { summary: 'assert 2 - 3 == 5 failed' },
        },
        {
          event_id: 'ev_rev_1',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:02:00Z',
          event_type: 'REVISION_COMPLETED',
          duration_ms: 1840,
          safe_metadata: {
            revision_count: 1,
            failure_category: 'TEST_FAILURE',
          },
        },
        {
          event_id: 'ev_qa_2',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:03:00Z',
          event_type: 'QA_COMPLETED',
          safe_metadata: { summary: 'All 14 tests passed' },
        },
        {
          event_id: 'ev_rev_2',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:04:00Z',
          event_type: 'REVISION_COMPLETED',
          duration_ms: 2150,
          safe_metadata: {
            revision_count: 2,
            failure_category: 'SYNTAX_ERROR',
          },
        },
      ];

      const attempts = parseRevisionAttempts(events, passingQa);
      expect(attempts).toHaveLength(2);

      expect(attempts[0].attemptNumber).toBe(1);
      expect(attempts[0].failureCategory).toBe('TEST FAILURE');
      expect(attempts[0].failureSummary).toBe('assert 2 - 3 == 5 failed');
      expect(attempts[0].durationMs).toBe(1840);
      expect(attempts[0].isRecovered).toBe(false);

      expect(attempts[1].attemptNumber).toBe(2);
      expect(attempts[1].failureCategory).toBe('SYNTAX ERROR');
      expect(attempts[1].durationMs).toBe(2150);
      expect(attempts[1].isRecovered).toBe(true);
    });

    it('gracefully handles missing metadata and corrupted counts without throwing', () => {
      const corruptedEvents: TelemetryEvent[] = [
        {
          event_id: 'ev_corrupted',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:02:00Z',
          event_type: 'REVISION_COMPLETED',
          safe_metadata: {}, // Missing revision_count and failure_category
        },
      ];

      const attempts = parseRevisionAttempts(corruptedEvents, passingQa);
      expect(attempts).toHaveLength(1);
      expect(attempts[0].attemptNumber).toBe(1);
      expect(attempts[0].failureCategory).toBe('TEST FAILURE');
      expect(attempts[0].failureSummary).toMatch(/Automated assertion or build failure/i);
    });

    it('deduplicates duplicate event emissions for the same attempt number', () => {
      const dupEvents: TelemetryEvent[] = [
        {
          event_id: 'ev_rev_1a',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:01:00Z',
          event_type: 'REVISION_COMPLETED',
          safe_metadata: { revision_count: 1, failure_category: 'TEST_FAILURE' },
        },
        {
          event_id: 'ev_rev_1b',
          run_id: 'r1',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:01:05Z',
          event_type: 'REVISION_COMPLETED',
          safe_metadata: { revision_count: 1, failure_category: 'TEST_FAILURE' },
        },
      ];

      const attempts = parseRevisionAttempts(dupEvents, passingQa);
      expect(attempts).toHaveLength(1);
      expect(attempts[0].attemptNumber).toBe(1);
    });
  });

  describe('Component Rendering', () => {
    it('renders clean Zero Revisions Required card when no revisions occurred and QA passed', () => {
      render(<RevisionHistoryCard events={[]} qaResult={passingQa} />);

      expect(screen.getByText('Autonomous Revision Journal')).toBeDefined();
      expect(screen.getByText('Zero Revisions Required')).toBeDefined();
      expect(
        screen.getByText(/Initial candidate patch passed all unit, lint, and objective sandbox QA checks/i)
      ).toBeDefined();
      expect(screen.getByText(/QA Verification: 14\/14 tests passed/i)).toBeDefined();
      expect(screen.getByText(/0 iterations \(Single Pass\)/i)).toBeDefined();
    });

    it('renders empty state when no revisions occurred and QA has not passed yet', () => {
      render(<RevisionHistoryCard events={[]} qaResult={null} />);

      expect(screen.getByText('Autonomous Revision Journal')).toBeDefined();
      expect(
        screen.getByText('No autonomous revision attempts recorded for this run.')
      ).toBeDefined();
    });

    it('renders multi-attempt diagnostic trail with recorded facts', () => {
      const events: TelemetryEvent[] = [
        {
          event_id: 'ev_qa_1',
          run_id: 'r_multi',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:00:00Z',
          event_type: 'QA_COMPLETED',
          safe_metadata: { summary: 'AssertionError: assert calculate_total(2, 3) == 5' },
        },
        {
          event_id: 'ev_rev_1',
          run_id: 'r_multi',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:01:00Z',
          event_type: 'REVISION_COMPLETED',
          duration_ms: 1500,
          safe_metadata: {
            revision_count: 1,
            failure_category: 'TEST_FAILURE',
          },
        },
        {
          event_id: 'ev_qa_2',
          run_id: 'r_multi',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:02:00Z',
          event_type: 'QA_COMPLETED',
          safe_metadata: { summary: 'Ruff Linter: E501 line too long' },
        },
        {
          event_id: 'ev_rev_2',
          run_id: 'r_multi',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:02:30Z',
          event_type: 'REVISION_COMPLETED',
          duration_ms: 2000,
          safe_metadata: {
            revision_count: 2,
            failure_category: 'LINTER_ERROR',
          },
        },
      ];

      render(<RevisionHistoryCard events={events} qaResult={passingQa} />);

      expect(screen.getByText('Autonomous Revision Journal')).toBeDefined();
      expect(screen.getByText(/2 iterations recorded/i)).toBeDefined();

      // Attempt 1 assertions
      expect(screen.getByText(/Attempt 1 • FAILED QA/i)).toBeDefined();
      expect(screen.getByText('TEST FAILURE')).toBeDefined();
      expect(
        screen.getByText('AssertionError: assert calculate_total(2, 3) == 5')
      ).toBeDefined();

      // Attempt 2 assertions (recovered)
      expect(screen.getByText(/Attempt 2 • RECOVERED & VERIFIED/i)).toBeDefined();
      expect(screen.getByText('LINTER ERROR')).toBeDefined();
      expect(screen.getByText('Ruff Linter: E501 line too long')).toBeDefined();
      expect(
        screen.getByText(/Correction synthesized and validated: Sandbox test suite returned clean exit code 0/i)
      ).toBeDefined();
    });

    it('renders terminal failure indication when final QA failed after revisions', () => {
      const events: TelemetryEvent[] = [
        {
          event_id: 'ev_rev_1',
          run_id: 'r_fail',
          organization_id: 'org1',
          timestamp: '2026-10-15T12:01:00Z',
          event_type: 'REVISION_COMPLETED',
          safe_metadata: { revision_count: 1, failure_category: 'CONTAINER_CRASH' },
        },
      ];

      render(<RevisionHistoryCard events={events} qaResult={failingQa} />);

      expect(screen.getByText(/Attempt 1 • FAILED QA/i)).toBeDefined();
      expect(screen.getByText('CONTAINER CRASH')).toBeDefined();
      expect(screen.queryByText(/RECOVERED & VERIFIED/i)).toBeNull();
    });
  });
});
