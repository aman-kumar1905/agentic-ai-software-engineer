import { GitDiffSummary } from './diff';
import { QAResult } from './qa';
import { PolicyEvaluationResult } from './policy';
import { RunRecord, TelemetryEvent } from './telemetry';

export type { RunRecord, TelemetryEvent };

export interface RegisterRepositoryRequest {
  repo_full_name: string;
  default_branch?: string;
  is_private?: boolean;
  github_token?: string;
}

export interface RepositoryResponse {
  id: string;
  organization_id: string;
  name: string;
  full_name?: string | null;
  default_branch: string;
  allowed_branches: string[];
  is_private: boolean;
  is_authorized: boolean;
  has_token: boolean;
}

export interface CreateRunRequest {
  user_message: string;
  project_id?: string | null;
  organization_id?: string | null;
  repository_id?: string | null;
  metadata?: Record<string, any> | null;
}

export interface NodeTelemetryRecord {
  node: string;
  provider?: string | null;
  model?: string | null;
  duration_ms?: number | null;
  fallback_triggered?: boolean;
  fallback_chain?: string[];
  attempt_count?: number;
}

export interface RagChunkRecord {
  file_path: string;
  symbol_name?: string | null;
  rrf_score?: number | null;
  snippet?: string | null;
}

export interface RagEvaluationRecord {
  status?: string | null;
  confidence?: number | null;
  reason?: string | null;
}

export interface RagContextData {
  chunks: RagChunkRecord[];
  rag_evaluation?: RagEvaluationRecord | null;
  query_rewrites?: string[];
}

export interface DemoReplayPayload {
  preset_id: string;
  task_id: string;
  prompt: string;
  run_status: RunStatusResponse;
  events: TelemetryEvent[];
  revisions: number;
  security_gate_triggered: boolean;
  latency_ms: number;
}

export interface DemoPreset {
  preset_id: string;
  title: string;
  subtitle: string;
  category: string;
  default_prompt: string;
  target_files: string[];
  highlights: string[];
  replay?: DemoReplayPayload | null;
}

export interface DemoPresetsResponse {
  demo_sandbox_mode: boolean;
  sandbox_mode: string;
  rate_limit_per_hour: number;
  remaining_quota: number;
  presets: DemoPreset[];
}

export interface StartDemoRunResponse {
  run_id: string;
  preset_id: string;
  status: string;
  sandbox_mode: string;
  remaining_quota: number;
  rate_limit: number;
  reset_seconds: number;
  message: string;
}

export interface RunStatusResponse {
  run_id: string;
  status:
    | 'CREATED'
    | 'RUNNING'
    | 'WAITING_APPROVAL'
    | 'REVISING'
    | 'COMMITTING'
    | 'PUBLISHING'
    | 'COMPLETED'
    | 'FAILED'
    | 'BLOCKED'
    | 'CANCEL_REQUESTED'
    | 'CANCELLED'
    | 'CANCELLING'
    | 'STUCK'
    | string;
  current_node?: string | null;
  git_diff?: GitDiffSummary | null;
  qa_result?: QAResult | null;
  policy_result?: PolicyEvaluationResult | null;
  error_summary?: string | null;
  message?: string | null;
  pr_number?: number | null;
  pr_url?: string | null;
  pr_status?: string | null;
  node_telemetry?: NodeTelemetryRecord[];
  rag_context?: RagContextData | null;
  sandbox_mode?: string | null;
}

export interface CancelRunRequest {
  reason?: string | null;
}

export interface ResumeRunRequest {
  approved: boolean;
  reviewer?: string | null;
  reviewer_role?: string | null;
  rejection_reason?: string | null;
  patch_hash?: string | null;
  organization_id?: string | null;
}

export interface AuditEventView {
  event_id: string;
  organization_id: string;
  user_id: string;
  action: string;
  timestamp: string;
  resource_type: string;
  resource_id: string;
  details: Record<string, any>;
  event_hash: string;
  previous_hash: string;
}

export interface CreateApiKeyRequest {
  name?: string;
  expires_in_days?: number | null;
}

export interface ApiKeyResponse {
  key_id: string;
  key_prefix: string;
  raw_key?: string | null;
  user_id: string;
  organization_id: string;
  created_at: string;
  expires_at?: string | null;
  is_revoked: boolean;
  name: string;
}

export interface PublishPRRequest {
  repo_full_name: string;
  title?: string | null;
  base_branch?: string;
  draft?: boolean;
}

export interface PublishPRResponse {
  pr_number: number;
  pr_url: string;
  head_branch: string;
  base_branch: string;
  is_draft: boolean;
  status: string;
}

export interface RunListResponse {
  runs: RunRecord[];
  total: number;
  limit: number;
  offset: number;
}

export interface RunEventsResponse {
  run_id: string;
  events: TelemetryEvent[];
}

export interface HealthCheckResponse {
  status: string;
  service: string;
  version: string;
}

export interface ReadinessCheckResponse {
  status?: string;
  is_ready: boolean;
  timestamp?: string;
  components?: Record<string, any>;
  sandbox_backend?: {
    backend?: string;
    available?: boolean;
    demo_sandbox_mode?: boolean;
    ready?: boolean;
    reason?: string;
  };
}

export interface ApiError {
  status: number;
  code?: string;
  message: string;
  detail?: any;
}
