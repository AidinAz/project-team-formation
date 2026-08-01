/**
 * useJob.ts
 * ---------
 * Polls /api/jobs/{id} every ~700ms until status is done|error.
 * Stops polling automatically when the component unmounts.
 */

import { useEffect, useState } from "react";
import { getJob } from "../lib/api";
import type { Job } from "../lib/types";

interface UseJobOptions {
  intervalMs?: number;
  enabled?: boolean;
}

export function useJob<T = unknown>(
  jobId: string | null,
  { intervalMs = 700, enabled = true }: UseJobOptions = {}
): {
  job: Job<T> | null;
  loading: boolean;
  error: string | null;
} {
  const [job, setJob]       = useState<Job<T> | null>(null);
  const [error, setError]   = useState<string | null>(null);
  const [loading, setLoad]  = useState<boolean>(false);

  useEffect(() => {
    if (!jobId || !enabled) return;

    let cancelled = false;
    let timeout: ReturnType<typeof setTimeout> | null = null;

    setLoad(true);
    setError(null);
    setJob(null);

    const tick = async () => {
      try {
        const j = await getJob<T>(jobId);
        if (cancelled) return;
        setJob(j);
        if (j.status === "done" || j.status === "error") {
          setLoad(false);
          return;
        }
      } catch (e: unknown) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        setLoad(false);
        return;
      }
      timeout = setTimeout(tick, intervalMs);
    };

    tick();
    return () => {
      cancelled = true;
      if (timeout) clearTimeout(timeout);
    };
  }, [jobId, intervalMs, enabled]);

  return { job, loading, error };
}
