import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { startClassify, type ClassifyResult } from "../lib/api";
import { ROLES, ROLE_ICONS, ROLE_COLORS, type Role } from "../lib/types";
import { useJob } from "../hooks/useJob";
import { JobFeed } from "./JobFeed";
import { ProbRow, DomainRow } from "./Bar";

export function ClassifyTab() {
  const qc = useQueryClient();

  const [url, setUrl]               = useState("");
  const [cv, setCv]                 = useState<File | null>(null);
  const [cvOnly, setCvOnly]         = useState(false);
  const [saveToPool, setSaveToPool] = useState(true);
  const [jobId, setJobId]           = useState<string | null>(null);
  const [submitErr, setSubmitErr]   = useState<string | null>(null);
  const [busy, setBusy]             = useState(false);

  const { job } = useJob<ClassifyResult>(jobId);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitErr(null);
    if (!url && !cvOnly) {
      setSubmitErr("Provide a GitHub URL, or tick CV-only with a CV file.");
      return;
    }
    if (cvOnly && !cv) {
      setSubmitErr("CV-only mode requires a CV file upload.");
      return;
    }
    setBusy(true);
    try {
      const { job_id } = await startClassify({ url, cv, cvOnly, saveToPool });
      setJobId(job_id);
    } catch (err) {
      setSubmitErr(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  // Refresh health/pool data when the job completes (pool size may have changed).
  if (job?.status === "done" && job.result?.saved_to_pool) {
    qc.invalidateQueries({ queryKey: ["health"] });
    qc.invalidateQueries({ queryKey: ["pool"] });
  }

  return (
    <Panel
      title="Classify a developer"
      desc="Fetches their public repos, computes language / topic / dependency / README signals, runs the LightGBM v6 model, and returns role probabilities + detected project domains. Optional CV upload merges into the same feature vector."
    >
      <form onSubmit={submit} className="flex flex-col gap-4 px-7 py-5">
        <Field label="GitHub URL">
          <input
            type="text"
            name="github_profile_url"
            autoComplete="new-password"
            autoCorrect="off"
            spellCheck={false}
            className="input-base w-full bg-bg-2 border border-line text-ink px-3 py-2 rounded-md text-sm"
            placeholder="https://github.com/torvalds"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
          />
        </Field>

        <Field label="CV (optional, .pdf or .txt)">
          <input
            type="file"
            accept=".pdf,.txt"
            className="block w-full bg-bg-2 border border-dashed border-line text-ink-soft px-3 py-2 rounded-md font-mono text-xs file:mr-3 file:px-3 file:py-1 file:bg-bg-3 file:border-0 file:rounded file:text-ink file:cursor-pointer"
            onChange={(e) => setCv(e.target.files?.[0] ?? null)}
          />
        </Field>

        <CheckRow checked={cvOnly} onChange={setCvOnly}>
          CV only — skip the GitHub fetch entirely
        </CheckRow>

        <CheckRow checked={saveToPool} onChange={setSaveToPool}>
          Save to pool (writes <code className="text-ink-soft">output_features/&lt;name&gt;_features.json</code>)
        </CheckRow>

        <div className="flex items-center gap-3.5 pt-1">
          <button
            type="submit"
            disabled={busy || job?.status === "running"}
            className="bg-accent hover:bg-accent-deep text-bg-0 font-semibold border border-accent px-4 py-2 rounded-md text-sm transition disabled:opacity-40 disabled:cursor-not-allowed"
          >
            Run classifier
          </button>
          <span className="text-ink-dim text-xs">
            A full GitHub fetch usually takes 30-90s.
          </span>
        </div>

        {submitErr && (
          <div className="bg-bad/10 border border-bad/30 text-bad font-mono text-xs px-3.5 py-3 rounded-md whitespace-pre-wrap">
            {submitErr}
          </div>
        )}
      </form>

      {jobId && job && (
        <div className="px-7 pb-5">
          <JobFeed job={job} kind="classification" />
          {job.status === "error" && (
            <div className="bg-bad/10 border border-bad/30 text-bad font-mono text-xs px-3.5 py-3 rounded-md whitespace-pre-wrap">
              {job.error}
            </div>
          )}
          {job.status === "done" && job.result && (
            <ClassifyResultView result={job.result} />
          )}
        </div>
      )}
    </Panel>
  );
}

// ── Result view ─────────────────────────────────────────────────────────────

function ClassifyResultView({ result }: { result: ClassifyResult }) {
  const predicted = new Set<Role>(result.predicted);
  const login     = extractLogin(result.url);
  const sortedDomains = Object.entries(result.domain_scores).sort((a, b) => b[1] - a[1]).slice(0, 8);

  return (
    <div className="border-t border-line/50 pt-5 space-y-6 animate-fadein">
      <Block title={`Predicted roles${login ? `  — @${login}` : ""}`}>
        <div className="flex flex-wrap gap-2 mb-2">
          {ROLES.map((role) => (
            <Tag key={role} role={role} predicted={predicted.has(role)} />
          ))}
        </div>
        {result.saved_to_pool && (
          <p className="font-mono text-xs text-ink-dim mt-2.5">
            ✓ Saved to pool (output_features/)
          </p>
        )}
      </Block>

      <Block title="Role probabilities">
        {ROLES.map((role) => (
          <ProbRow key={role} role={role} prob={result.probs[role] ?? 0} predicted={predicted.has(role)} />
        ))}
      </Block>

      <Block title="Domain signals (top 8)">
        {sortedDomains.length === 0 ? (
          <p className="font-mono text-xs text-ink-dim">No domain signals detected.</p>
        ) : (
          sortedDomains.map(([d, s]) => <DomainRow key={d} label={d} score={s} />)
        )}
      </Block>
    </div>
  );
}

function extractLogin(url: string | null): string {
  if (!url) return "";
  return url.replace(/^https?:\/\/github\.com\//, "").replace(/\/$/, "").split("/")[0] ?? "";
}

function Tag({ role, predicted }: { role: Role; predicted: boolean }) {
  return (
    <span
      className={
        "inline-flex items-center gap-1.5 px-2.5 py-1 rounded font-mono text-xs border " +
        (predicted
          ? "bg-accent/10 text-accent border-accent"
          : "bg-bg-2 text-ink-soft border-line")
      }
    >
      <span className="w-2 h-2 rounded-full inline-block" style={{ background: ROLE_COLORS[role] }} />
      {ROLE_ICONS[role]} {role}
    </span>
  );
}

// ── Layout primitives (kept local to this file for now) ────────────────────

function Panel({
  title,
  desc,
  children,
}: {
  title: string;
  desc: string;
  children: React.ReactNode;
}) {
  return (
    <section className="bg-bg-1 border border-line rounded-lg mb-6 overflow-hidden">
      <header className="px-7 pt-5 pb-4 border-b border-line/50 bg-gradient-to-b from-white/[0.015] to-transparent">
        <h2 className="text-lg font-semibold tracking-tight">{title}</h2>
        <p className="text-ink-dim text-[13px] max-w-3xl mt-1">{desc}</p>
      </header>
      {children}
    </section>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="block text-[11px] font-medium uppercase tracking-wider text-ink-soft mb-1.5">
        {label}
      </span>
      {children}
    </label>
  );
}

function CheckRow({
  checked,
  onChange,
  children,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  children: React.ReactNode;
}) {
  return (
    <label className="flex items-center gap-2.5 text-[13px] text-ink-soft cursor-pointer">
      <input
        type="checkbox"
        className="tab-check"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span>{children}</span>
    </label>
  );
}

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <h3 className="text-[12px] font-semibold uppercase tracking-wider text-ink-soft mb-3">
        {title}
      </h3>
      {children}
    </div>
  );
}
