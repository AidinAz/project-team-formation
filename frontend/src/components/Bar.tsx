/**
 * Bar.tsx
 * --------
 * Shared horizontal-bar primitives used across the app:
 *  - <ProbRow>     — role probability with bar + percentage + selected flag
 *  - <CoverageRow> — team coverage with optional gap styling
 *  - <DomainRow>   — generic domain-score bar
 */

import { ROLE_ICONS, ROLE_COLORS, type Role } from "../lib/types";

interface ProbRowProps {
  role: Role;
  prob: number;
  predicted?: boolean;
}

export function ProbRow({ role, prob, predicted }: ProbRowProps) {
  return (
    <div className="grid grid-cols-[130px_1fr_60px_30px] items-center gap-3 py-1 font-mono text-xs">
      <span className="text-ink-soft">{ROLE_ICONS[role]} {role}</span>
      <div className="h-3.5 bg-bg-2 rounded-sm overflow-hidden">
        <div
          className="h-full transition-[width] duration-300 ease-out rounded-sm"
          style={{ width: `${(prob * 100).toFixed(1)}%`, background: ROLE_COLORS[role] }}
        />
      </div>
      <span className="text-right tabular-nums">{(prob * 100).toFixed(1)}%</span>
      <span className="text-accent text-center font-bold">{predicted ? "◀" : ""}</span>
    </div>
  );
}

interface CoverageRowProps {
  role: Role;
  coverage: number;
  gap?: boolean;
}

export function CoverageRow({ role, coverage, gap }: CoverageRowProps) {
  return (
    <div className="grid grid-cols-[130px_1fr_70px] items-center gap-2.5 py-0.5 font-mono text-xs">
      <span className="text-ink-soft">{ROLE_ICONS[role]} {role}</span>
      <div className="h-3 bg-bg-3 rounded-sm overflow-hidden">
        <div
          className="h-full rounded-sm"
          style={{ width: `${(coverage * 100).toFixed(1)}%`, background: ROLE_COLORS[role] }}
        />
      </div>
      <span className={`text-right tabular-nums ${gap ? "text-bad" : ""}`}>
        {(coverage * 100).toFixed(1)}%
      </span>
    </div>
  );
}

interface DomainRowProps {
  label: string;
  score: number;
}

export function DomainRow({ label, score }: DomainRowProps) {
  return (
    <div className="grid grid-cols-[140px_1fr_50px] items-center gap-2.5 py-0.5 font-mono text-xs">
      <span className="text-ink-soft">{label}</span>
      <div className="h-2.5 bg-bg-2 rounded-sm overflow-hidden">
        <div
          className="h-full bg-accent/80"
          style={{ width: `${(score * 100).toFixed(1)}%` }}
        />
      </div>
      <span className="text-right tabular-nums">{score.toFixed(2)}</span>
    </div>
  );
}
