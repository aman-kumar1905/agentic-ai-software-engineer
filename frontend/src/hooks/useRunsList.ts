import { useState, useEffect, useCallback } from 'react';
import { RunRecord } from '../types/telemetry';
import { runsApi } from '../api/runs';

export function useRunsList(initialParams?: {
  status?: string;
  projectId?: string;
  limit?: number;
  offset?: number;
}) {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [errorStatus, setErrorStatus] = useState<number | null>(null);

  const [statusFilter, setStatusFilterState] = useState<string | undefined>(
    initialParams?.status
  );
  const [projectFilter, setProjectFilterState] = useState<string | undefined>(
    initialParams?.projectId
  );
  const [limit, setLimitState] = useState<number>(initialParams?.limit || 50);
  const [offset, setOffsetState] = useState<number>(initialParams?.offset || 0);

  const setStatusFilter = useCallback((status: string | undefined) => {
    setStatusFilterState(status);
    setOffsetState(0);
  }, []);

  const setProjectFilter = useCallback((projectId: string | undefined) => {
    setProjectFilterState(projectId);
    setOffsetState(0);
  }, []);

  const setLimit = useCallback((newLimit: number) => {
    setLimitState(newLimit);
    setOffsetState(0);
  }, []);

  const setOffset = useCallback((newOffset: number) => {
    setOffsetState(newOffset);
  }, []);

  const fetchRuns = useCallback(async () => {
    setLoading(true);
    setError(null);
    setErrorStatus(null);
    try {
      const data = await runsApi.listRuns({
        status: statusFilter || undefined,
        projectId: projectFilter || undefined,
        limit,
        offset,
      });
      setRuns(data.runs || []);
      setTotal(data.total || 0);
    } catch (err: any) {
      setError(err.message || 'Failed to retrieve runs list');
      setErrorStatus(typeof err?.status === 'number' ? err.status : null);
    } finally {
      setLoading(false);
    }
  }, [statusFilter, projectFilter, limit, offset]);

  useEffect(() => {
    fetchRuns();
  }, [fetchRuns]);

  return {
    runs,
    total,
    loading,
    error,
    errorStatus,
    statusFilter,
    setStatusFilter,
    projectFilter,
    setProjectFilter,
    limit,
    setLimit,
    offset,
    setOffset,
    refetch: fetchRuns,
  };
}
