import { api } from './client';
import {
  DemoPresetsResponse,
  RunEventsResponse,
  RunStatusResponse,
  StartDemoRunResponse,
} from '../types/api';

export const demoApi = {
  getPresets: async (): Promise<DemoPresetsResponse> => {
    return api.get<DemoPresetsResponse>('/api/v1/demo/presets');
  },

  startDemoRun: async (
    presetId: string,
    userMessage?: string
  ): Promise<StartDemoRunResponse> => {
    return api.post<StartDemoRunResponse>('/api/v1/demo/run', {
      preset_id: presetId,
      user_message: userMessage,
    });
  },

  getDemoRunStatus: async (runId: string): Promise<RunStatusResponse> => {
    return api.get<RunStatusResponse>(`/api/v1/demo/runs/${encodeURIComponent(runId)}`);
  },

  getDemoRunEvents: async (runId: string): Promise<RunEventsResponse> => {
    return api.get<RunEventsResponse>(
      `/api/v1/demo/runs/${encodeURIComponent(runId)}/events`
    );
  },
};
