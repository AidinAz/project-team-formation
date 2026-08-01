/**
 * api.ts
 * ------
 * Thin wrapper around fetch() that returns typed responses.
 * Goes through Vite's /api proxy in dev, hits same-origin in production.
 */

import type {
  HealthResponse,
  Job,
  ClassifyResult,
  FormTeamRequest,
  FormTeamResult,
  PoolResponse,
  PoolMemberFull,
} from "./types";

const BASE = ""; // same origin (Vite proxies /api in dev)

class APIError extends Error {
  constructor(public status: number, public detail: string) {
    super(`HTTP ${status}: ${detail}`);
    this.name = "APIError";
  }
}

async function jsonFetch<T>(input: string, init?: RequestInit): Promise<T> {
  const r = await fetch(BASE + input, init);
  if (!r.ok) {
    let detail = `HTTP ${r.status}`;
    try {
      const body = await r.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      /* ignore */
    }
    throw new APIError(r.status, detail);
  }
  return r.json() as Promise<T>;
}

// ── Health ─────────────────────────────────────────────────────────────────

export const getHealth = (): Promise<HealthResponse> =>
  jsonFetch("/api/health");

// ── Classify ───────────────────────────────────────────────────────────────

export interface ClassifyInput {
  url?: string;
  cv?: File | null;
  cvOnly?: boolean;
  saveToPool?: boolean;
}

export async function startClassify(input: ClassifyInput): Promise<{ job_id: string }> {
  const fd = new FormData();
  if (input.url)        fd.set("github_profile_url", input.url);
  if (input.cv)         fd.set("cv", input.cv);
  fd.set("cv_only",      input.cvOnly ? "true" : "false");
  fd.set("save_to_pool", input.saveToPool ? "true" : "false");

  return jsonFetch("/api/classify", { method: "POST", body: fd });
}

// ── Form team ──────────────────────────────────────────────────────────────

export const startFormTeam = (req: FormTeamRequest): Promise<{ job_id: string }> =>
  jsonFetch("/api/form-team", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });

// ── Jobs ───────────────────────────────────────────────────────────────────

export const getJob = <T = unknown>(id: string): Promise<Job<T>> =>
  jsonFetch(`/api/jobs/${id}`);

// ── Pool ───────────────────────────────────────────────────────────────────

export const getPool = (detail = false): Promise<PoolResponse> =>
  jsonFetch(`/api/pool?detail=${detail}`);

export const getPoolMember = (name: string): Promise<PoolMemberFull> =>
  jsonFetch(`/api/pool/${encodeURIComponent(name)}`);

export const deletePoolMember = (name: string): Promise<{ ok: boolean }> =>
  jsonFetch(`/api/pool/${encodeURIComponent(name)}`, { method: "DELETE" });

export { APIError };

// ── ClassifyResult re-export so callers don't need types.ts directly ───────
export type { ClassifyResult, FormTeamResult };
