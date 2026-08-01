/**
 * types.ts
 * --------
 * TypeScript shapes mirroring the FastAPI response payloads.
 * Keep these in sync with webapp/app.py:serialise_team / serialise_developer.
 */

export const ROLES = [
  "Backend", "Frontend", "Mobile", "DevOps", "DataScientist",
] as const;
export type Role = typeof ROLES[number];

export const ROLE_ICONS: Record<Role, string> = {
  Backend: "⚙️",
  Frontend: "🖥️",
  Mobile: "📱",
  DevOps: "🚀",
  DataScientist: "📊",
};

export const ROLE_COLORS: Record<Role, string> = {
  Backend:       "#60a5fa",
  Frontend:      "#c084fc",
  Mobile:        "#34d399",
  DevOps:        "#fbbf24",
  DataScientist: "#f472b6",
};

// ── /api/health ─────────────────────────────────────────────────────────────

export interface HealthResponse {
  ok: boolean;
  github_token: boolean;
  p2t_available: boolean;
  p2t_error: string | null;
  pool_size: number;
  pool_dir: string;
  roles: string[];
  known_domains: string[];
}

// ── /api/jobs/{id} ──────────────────────────────────────────────────────────

export type JobStatus = "pending" | "running" | "done" | "error";

export interface Job<T = unknown> {
  id: string;
  kind: string;
  status: JobStatus;
  progress: string;
  log: string[];
  result: T | null;
  error: string | null;
  created_at: number;
  finished_at: number | null;
  elapsed: number;
}

// ── /api/classify result ────────────────────────────────────────────────────

export interface ClassifyResult {
  url: string | null;
  predicted: Role[];
  probs: Record<Role, number>;
  domain_scores: Record<string, number>;
  saved_to_pool: boolean;
}

// ── /api/form-team ──────────────────────────────────────────────────────────

export interface BlueprintRole {
  role: Role;
  count: number;
}

export interface Blueprint {
  team_size: number;
  domain: string;
  roles: BlueprintRole[];
  source?: "manual" | "llm";
}

export interface DeveloperLite {
  name: string;
  probs: Record<Role, number>;
  domain_scores: Record<string, number>;
}

export interface MemberExplanation {
  name: string;
  marginal_drops: Record<Role, number>;
  primary_role: Role;
  score_without: number;
  score_drop: number;
  best_replacement: string | null;
  replacement_score: number;
  is_replaceable: boolean;
}

export interface RiskSummary {
  high_risk: string[];
  key_member: string[];
  flexible: string[];
}

export interface Team {
  members: DeveloperLite[];
  coverage: Record<Role, number>;
  adjusted_coverage: Record<Role, number>;
  team_score: number;
  weakest_role: [Role, number];
  gaps: Role[];
  skill_preferences: Record<string, string[]>;
  affinities: Record<string, Record<Role, number>>;
  project_domain: string;
  domain_affinities: Record<string, number | null>;
  is_viable: boolean;
  explanations?: MemberExplanation[];
  risk_summary?: RiskSummary;
}

export interface FormTeamResult {
  blueprint: Blueprint;
  domain_used: string;
  requirements: Record<Role, number>;
  pool_size: number;
  teams: Team[];
}

export interface FormTeamRequest {
  project_description?: string;
  requirements?: Partial<Record<Role, number>>;
  domain?: string | null;
  skill_preferences?: Partial<Record<Role, string[]>>;
  top_k?: number;
  explain?: boolean;
  min_confidence?: number;
  model?: string;
}

// ── /api/pool ───────────────────────────────────────────────────────────────

export interface PoolMemberLite {
  name: string;
  filename: string;
  mtime: number;
  size_bytes: number;
  domain_scores: Record<string, number>;
  feature_count: number;
  probs?: Record<Role, number>;
}

export interface PoolResponse {
  count: number;
  developers: PoolMemberLite[];
}

export interface PoolMemberFull {
  name: string;
  features: Record<string, unknown>;
}
