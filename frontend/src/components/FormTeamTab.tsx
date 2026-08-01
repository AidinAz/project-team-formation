import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { startFormTeam, getHealth, type FormTeamResult } from "../lib/api";
import {
  ROLES, ROLE_ICONS, ROLE_COLORS,
  type Role, type Team, type MemberExplanation, type RiskSummary,
} from "../lib/types";
import { useJob } from "../hooks/useJob";
import { JobFeed } from "./JobFeed";
import { CoverageRow } from "./Bar";

type Mode = "llm" | "manual";

export function FormTeamTab() {
  const { data: health } = useQuery({ queryKey: ["health"], queryFn: getHealth });

  const [mode, setMode] = useState<Mode>("llm");
  // Force manual mode if backend reports the LLM isn't available.
  useEffect(() => {
    if (health && !health.p2t_available && mode === "llm") setMode("manual");
  }, [health, mode]);

  const [description, setDescription] = useState("");
  const [requirements, setRequirements] = useState<Record<Role, number>>({
    Backend: 0, Frontend: 0, Mobile: 0, DevOps: 0, DataScientist: 0,
  });
  const [skillPrefs, setSkillPrefs] = useState<Record<Role, string>>({
    Backend: "", Frontend: "", Mobile: "", DevOps: "", DataScientist: "",
  });
  const [domain, setDomain]               = useState("");
  const [topK, setTopK]                   = useState(3);
  const [minConfidence, setMinConfidence] = useState(0.40);
  const [explain, setExplain]             = useState(true);

  const [jobId, setJobId]         = useState<string | null>(null);
  const [submitErr, setSubmitErr] = useState<string | null>(null);
  const [busy, setBusy]           = useState(false);

  const { job } = useJob<FormTeamResult>(jobId);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitErr(null);

    if (mode === "llm" && !description.trim()) {
      setSubmitErr("Project description is required for LLM mode.");
      return;
    }
    if (mode === "manual") {
      const total = Object.values(requirements).reduce((a, b) => a + b, 0);
      if (total === 0) {
        setSubmitErr("Set at least one role count > 0.");
        return;
      }
    }

    const skills: Partial<Record<Role, string[]>> = {};
    for (const role of ROLES) {
      const tokens = skillPrefs[role].split(",").map(s => s.trim().toLowerCase()).filter(Boolean);
      if (tokens.length > 0) skills[role] = tokens;
    }

    const reqs: Partial<Record<Role, number>> = {};
    for (const role of ROLES) if (requirements[role] > 0) reqs[role] = requirements[role];

    setBusy(true);
    try {
      const { job_id } = await startFormTeam({
        project_description: mode === "llm" ? description.trim() : undefined,
        requirements:        mode === "manual" ? reqs : undefined,
        domain:              domain || null,
        skill_preferences:   Object.keys(skills).length > 0 ? skills : undefined,
        top_k:               topK,
        min_confidence:      minConfidence,
        explain,
      });
      setJobId(job_id);
    } catch (err) {
      setSubmitErr(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const llmAvailable = health?.p2t_available ?? true;

  return (
    <section className="bg-bg-1 border border-line rounded-lg mb-6 overflow-hidden">
      <header className="px-7 pt-5 pb-4 border-b border-line/50">
        <h2 className="text-lg font-semibold tracking-tight">Form an optimal team</h2>
        <p className="text-ink-dim text-[13px] max-w-3xl mt-1">
          Either (a) describe a project — an LLM extracts roles, count, and domain;
          or (b) specify role counts manually. Skill preferences and project domain
          further bias the coverage algorithm towards the right people.
        </p>
      </header>

      <div className="px-7 pt-3.5 flex gap-0">
        <ModeBtn active={mode === "llm"}    onClick={() => llmAvailable && setMode("llm")} disabled={!llmAvailable}>
          A · From description (LLM)
        </ModeBtn>
        <ModeBtn active={mode === "manual"} onClick={() => setMode("manual")}>
          B · Manual requirements
        </ModeBtn>
      </div>

      <form onSubmit={submit} className="flex flex-col gap-4 px-7 pt-5 pb-5">
        {mode === "llm" ? (
          <Field label="Project description">
            <textarea
              rows={4}
              className="input-base w-full bg-bg-2 border border-line text-ink px-3 py-2 rounded-md text-sm resize-y"
              placeholder="A mobile fitness app for iOS and Android with AI coaching, plus a small backend for sync…"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </Field>
        ) : (
          <div>
            <span className="block text-[11px] font-medium uppercase tracking-wider text-ink-soft mb-1.5">
              Required roles
            </span>
            <div className="grid grid-cols-[repeat(auto-fit,minmax(200px,1fr))] gap-2.5">
              {ROLES.map((role) => (
                <div key={role} className="bg-bg-2 border border-line rounded-md px-3 py-2.5 flex items-center gap-2.5">
                  <span className="flex-1 font-mono text-[12.5px]">
                    <span className="inline-block w-2 h-2 rounded-full mr-1.5 align-middle" style={{ background: ROLE_COLORS[role] }} />
                    {ROLE_ICONS[role]} {role}
                  </span>
                  <input
                    type="number"
                    min={0} max={10}
                    className="w-14 input-base bg-bg-3 border border-line text-ink px-2 py-1 rounded text-sm tabular-nums"
                    value={requirements[role]}
                    onChange={(e) => setRequirements({ ...requirements, [role]: parseInt(e.target.value) || 0 })}
                  />
                </div>
              ))}
            </div>
          </div>
        )}

        <Field label={<>Project domain <span className="font-normal lowercase tracking-normal text-ink-dim">(optional override)</span></>}>
          <select
            className="input-base w-full bg-bg-2 border border-line text-ink px-3 py-2 rounded-md text-sm"
            value={domain}
            onChange={(e) => setDomain(e.target.value)}
          >
            <option value="">— auto-detect / none —</option>
            {(health?.known_domains ?? []).map(d => (
              <option key={d} value={d}>{d}</option>
            ))}
          </select>
        </Field>

        <div>
          <span className="block text-[11px] font-medium uppercase tracking-wider text-ink-soft mb-1.5">
            Skill preferences <span className="font-normal lowercase tracking-normal text-ink-dim">(optional · per role)</span>
          </span>
          <div className="grid grid-cols-[repeat(auto-fit,minmax(200px,1fr))] gap-2.5">
            {ROLES.map((role) => (
              <div key={role} className="bg-bg-2 border border-line rounded-md px-3 py-2.5">
                <label className="block font-mono text-[11px] mb-1 text-ink-soft">
                  {ROLE_ICONS[role]} {role}
                </label>
                <input
                  type="text"
                  placeholder="e.g. python, django, postgresql"
                  className="input-base w-full bg-bg-3 border border-line text-ink px-2 py-1.5 rounded text-xs"
                  value={skillPrefs[role]}
                  onChange={(e) => setSkillPrefs({ ...skillPrefs, [role]: e.target.value })}
                />
              </div>
            ))}
          </div>
          <p className="text-ink-dim text-xs mt-1.5">
            Comma-separated tokens. Empty rows are ignored.
          </p>
        </div>

        <div className="flex flex-wrap gap-4 items-end">
          <Field label="Top-K alternatives">
            <input
              type="number" min={1} max={10}
              className="input-base bg-bg-2 border border-line text-ink px-3 py-2 rounded-md text-sm w-32"
              value={topK} onChange={(e) => setTopK(parseInt(e.target.value) || 3)}
            />
          </Field>
          <Field label="Min confidence">
            <input
              type="number" min={0} max={1} step={0.05}
              className="input-base bg-bg-2 border border-line text-ink px-3 py-2 rounded-md text-sm w-32 tabular-nums"
              value={minConfidence} onChange={(e) => setMinConfidence(parseFloat(e.target.value) || 0.40)}
            />
          </Field>
          <label className="flex items-center gap-2.5 text-[13px] text-ink-soft cursor-pointer pb-2">
            <input type="checkbox" className="tab-check"
              checked={explain} onChange={(e) => setExplain(e.target.checked)} />
            <span>Include explanations + risk summary</span>
          </label>
        </div>

        <div className="pt-1">
          <button
            type="submit"
            disabled={busy || job?.status === "running"}
            className="bg-accent hover:bg-accent-deep text-bg-0 font-semibold border border-accent px-4 py-2 rounded-md text-sm transition disabled:opacity-40 disabled:cursor-not-allowed"
          >
            Form team
          </button>
        </div>

        {submitErr && (
          <div className="bg-bad/10 border border-bad/30 text-bad font-mono text-xs px-3.5 py-3 rounded-md whitespace-pre-wrap">
            {submitErr}
          </div>
        )}
      </form>

      {jobId && job && (
        <div className="px-7 pb-6">
          <JobFeed job={job} kind="team formation" />
          {job.status === "error" && (
            <div className="bg-bad/10 border border-bad/30 text-bad font-mono text-xs px-3.5 py-3 rounded-md whitespace-pre-wrap">
              {job.error}
            </div>
          )}
          {job.status === "done" && job.result && (
            <FormTeamResultView result={job.result} />
          )}
        </div>
      )}
    </section>
  );
}

// ── Result rendering ───────────────────────────────────────────────────────

function FormTeamResultView({ result }: { result: FormTeamResult }) {
  const { blueprint, domain_used, pool_size, teams } = result;

  const roleLine = (blueprint.roles || []).map(r => `${ROLE_ICONS[r.role] || ""} ${r.role} × ${r.count}`).join("  ·  ");

  return (
    <div className="border-t border-line/50 pt-5 animate-fadein">
      <div className="bg-bg-2 border border-line rounded-md px-5 py-4 mb-4">
        <div className="flex flex-wrap gap-4 mb-2 font-mono text-xs">
          <span><b className="text-accent">source:</b> {blueprint.source === "manual" ? "manual" : "LLM blueprint"}</span>
          <span><b className="text-accent">team size:</b> {blueprint.team_size}</span>
          {domain_used
            ? <span><b className="text-accent">domain:</b> {domain_used}</span>
            : <span className="text-ink-dim">no domain</span>}
          <span><b className="text-accent">pool:</b> {pool_size} dev{pool_size === 1 ? "" : "s"}</span>
        </div>
        <div className="font-mono text-xs text-ink-soft">{roleLine}</div>
      </div>

      {teams.length === 0 ? (
        <div className="bg-bad/10 border border-bad/30 text-bad font-mono text-xs px-3.5 py-3 rounded-md">
          No viable team found. Try lowering min_confidence, expanding the pool, or relaxing requirements.
        </div>
      ) : (
        teams.map((team, i) => <TeamCard key={i} team={team} index={i} />)
      )}
    </div>
  );
}

function TeamCard({ team, index }: { team: Team; index: number }) {
  const isBest = index === 0;
  const label = isBest ? "Best team" : `Option ${index + 1}`;
  const scoreClass = team.is_viable ? "text-accent" : "text-warn";

  return (
    <div className={`bg-bg-2 border rounded-lg px-5 py-5 mb-4 ${isBest ? "border-accent shadow-[0_0_0_1px_rgba(125,211,252,0.1)]" : "border-line"}`}>
      <div className="flex justify-between items-baseline mb-3.5">
        <h4 className="text-sm font-semibold">{label}</h4>
        <span className={`font-mono text-sm ${scoreClass}`}>score {team.team_score.toFixed(4)}</span>
      </div>

      <div className="my-3.5">
        {(Object.keys(team.coverage) as Role[]).map((role) => (
          <CoverageRow key={role} role={role} coverage={team.adjusted_coverage[role] ?? 0} gap={team.gaps.includes(role)} />
        ))}
      </div>

      {team.gaps.length > 0 && (
        <div className="bg-bad/10 border border-bad/30 text-bad font-mono text-xs px-3.5 py-2 rounded-md my-2">
          ⚠ coverage gaps: {team.gaps.join(", ")}
        </div>
      )}

      <div className="grid grid-cols-[repeat(auto-fit,minmax(280px,1fr))] gap-2.5 mt-2.5">
        {team.members.map((m) => (
          <MemberCard key={m.name} member={m} team={team} />
        ))}
      </div>

      {isBest && team.risk_summary && <RiskSummaryView rs={team.risk_summary} />}
      {isBest && team.explanations && <ExplanationsView exps={team.explanations} />}
    </div>
  );
}

function MemberCard({ member, team }: { member: { name: string; probs: Record<Role, number> }; team: Team }) {
  const topRoles = (Object.entries(member.probs) as [Role, number][])
    .filter(([, p]) => p >= 0.20)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);

  const aff = team.project_domain ? team.domain_affinities[member.name] : null;
  const affCls =
    aff == null     ? ""
    : aff >= 0.70   ? "text-good"
    : aff <= 0.40   ? "text-warn"
    :                 "text-ink-dim";

  return (
    <div className="bg-bg-3 border border-line rounded-md px-3.5 py-3">
      <div className="font-mono font-semibold text-[13px] mb-1.5">
        <a
          href={`https://github.com/${encodeURIComponent(member.name)}`}
          target="_blank" rel="noopener"
          className="text-accent hover:underline"
        >
          @{member.name}
        </a>
      </div>
      <div className="flex flex-wrap gap-1.5 mb-1.5 font-mono text-[11px]">
        {topRoles.map(([r, p]) => (
          <span key={r} className="bg-bg-2 text-ink-soft px-1.5 py-0.5 rounded">
            <span className="inline-block w-1.5 h-1.5 rounded-full mr-1 align-middle" style={{ background: ROLE_COLORS[r] }} />
            {r} {(p * 100).toFixed(0)}%
          </span>
        ))}
      </div>
      {aff != null && team.project_domain && (
        <div className={`font-mono text-[11px] ${affCls}`}>
          {team.project_domain} affinity: {aff.toFixed(2)}
        </div>
      )}
    </div>
  );
}

function RiskSummaryView({ rs }: { rs: RiskSummary }) {
  const cells: { label: string; tone: "high" | "key" | "flex"; names: string[]; sub: string }[] = [];
  if (rs.high_risk?.length)  cells.push({ label: "🔴 high risk",  tone: "high", names: rs.high_risk,  sub: "critical, hard to replace" });
  if (rs.key_member?.length) cells.push({ label: "🟡 key member", tone: "key",  names: rs.key_member, sub: "critical, but replaceable" });
  if (rs.flexible?.length)   cells.push({ label: "🟢 flexible",   tone: "flex", names: rs.flexible,   sub: "swappable without major loss" });
  if (cells.length === 0)    cells.push({ label: "🟢 no single point of failure", tone: "flex", names: [], sub: "all members are replaceable" });

  const toneCls = (t: typeof cells[0]["tone"]) =>
    t === "high" ? "text-bad" : t === "key" ? "text-warn" : "text-good";

  return (
    <div className="grid grid-cols-[repeat(auto-fit,minmax(220px,1fr))] gap-2 mt-3.5">
      {cells.map((c, i) => (
        <div key={i} className="px-3.5 py-2.5 rounded-md border border-line bg-bg-3 font-mono text-xs">
          <div className={`font-bold uppercase tracking-wider text-[11px] mb-1 ${toneCls(c.tone)}`}>{c.label}</div>
          <div className="text-ink-soft">
            {c.names.map(n => "@" + n).join(", ")}
            {c.names.length > 0 && <br />}
            <span className="text-ink-dim text-[11px]">{c.sub}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

function ExplanationsView({ exps }: { exps: MemberExplanation[] }) {
  return (
    <div className="mt-3.5">
      <h3 className="text-[12px] uppercase tracking-wider text-ink-soft mb-2.5">Per-member contribution</h3>
      {exps.map((e) => {
        const tag =
          e.score_drop >= 0.10 ? "critical" :
          e.score_drop >= 0.04 ? "important" : "supporting";
        const tagCls =
          tag === "critical"  ? "bg-bad/15 text-bad" :
          tag === "important" ? "bg-warn/15 text-warn" :
                                "bg-good/15 text-good";
        const drops = (Object.entries(e.marginal_drops) as [Role, number][])
          .filter(([, d]) => d >= 0.005)
          .sort((a, b) => b[1] - a[1])
          .map(([r, d]) => `${r} −${(d * 100).toFixed(1)}%`)
          .join(" · ");

        return (
          <div key={e.name} className="bg-bg-3 border border-line rounded-md px-3.5 py-3 mb-2 font-mono text-xs">
            <div className="flex justify-between items-baseline mb-1.5">
              <span className="font-semibold">
                @{e.name} <span className="text-ink-dim font-normal">(primary: {e.primary_role})</span>
              </span>
              <span className={`text-[10px] px-1.5 py-0.5 rounded uppercase tracking-wider ${tagCls}`}>
                {tag} · −{e.score_drop.toFixed(4)} if removed
              </span>
            </div>
            <div className="text-ink-dim mt-1">
              <b className="text-ink-soft font-medium">contributes:</b> {drops || <i>marginal</i>}
            </div>
            <div className="text-ink-dim mt-1">
              <b className="text-ink-soft font-medium">replacement:</b>{" "}
              {e.best_replacement === null
                ? <span className="text-ink-dim">no replacement available</span>
                : e.is_replaceable
                  ? <>replaceable by <b>@{e.best_replacement}</b> (score {e.replacement_score.toFixed(4)})</>
                  : <>hard to replace · best: <b>@{e.best_replacement}</b> (score {e.replacement_score.toFixed(4)})</>}
            </div>
          </div>
        );
      })}
    </div>
  );
}

// ── Mode tab + field primitives ────────────────────────────────────────────

function ModeBtn({
  active, onClick, disabled, children,
}: {
  active: boolean;
  onClick: () => void;
  disabled?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={
        "border border-line border-b-0 rounded-t-md px-4 py-2 font-mono text-xs transition " +
        (active
          ? "bg-bg-2 text-accent"
          : "bg-transparent text-ink-dim hover:text-ink-soft") +
        (disabled ? " opacity-40 cursor-not-allowed" : " cursor-pointer")
      }
      title={disabled ? "LLM client not configured — set SAIA_API_KEY in config.py" : undefined}
    >
      {children}
    </button>
  );
}

function Field({ label, children }: { label: React.ReactNode; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="block text-[11px] font-medium uppercase tracking-wider text-ink-soft mb-1.5">
        {label}
      </span>
      {children}
    </label>
  );
}
