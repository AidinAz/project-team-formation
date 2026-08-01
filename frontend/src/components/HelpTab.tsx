/**
 * HelpTab.tsx
 * -----------
 * In-app "How to use" guide. Pure presentational component — no API calls.
 * Explains the three-step pipeline (Classify → Save → Form team), the Pool
 * browser, and the status indicators, styled to match the dark dashboard.
 */

import { useState } from "react";
import {
  Github, Users, Database, ShieldCheck, Sparkles, AlertTriangle,
  ChevronDown, Rocket,
} from "lucide-react";
import { ROLES, ROLE_ICONS, ROLE_COLORS, type Role } from "../lib/types";

export function HelpTab() {
  return (
    <div className="space-y-6 animate-fadein">
      {/* ── Intro ─────────────────────────────────────────────── */}
      <section className="bg-bg-1 border border-line rounded-lg overflow-hidden">
        <header className="px-4 sm:px-7 pt-5 pb-4 border-b border-line/50 bg-gradient-to-b from-white/[0.015] to-transparent">
          <div className="flex items-center gap-2.5">
            <Sparkles size={18} className="text-accent shrink-0" />
            <h2 className="text-lg font-semibold tracking-tight">How this app works</h2>
          </div>
          <p className="text-ink-dim text-[13px] max-w-3xl mt-1.5">
            This tool turns developers into a measured talent pool, then assembles
            the best possible team for a project. It does that in three steps —
            you only need the first two to get started.
          </p>
        </header>

        {/* Pipeline diagram */}
        <div className="px-4 sm:px-7 py-5">
          <div className="grid grid-cols-1 sm:grid-cols-[1fr_auto_1fr_auto_1fr] items-stretch gap-3">
            <PipelineCard
              n={1} icon={<Github size={16} />} title="Classify"
              body="Point the model at a GitHub profile (and/or a CV). It reads their public repos and predicts which engineering roles they fit."
            />
            <Arrow />
            <PipelineCard
              n={2} icon={<Database size={16} />} title="Save to pool"
              body="Store each classified developer in your pool. The pool is the set of candidates the team builder chooses from."
            />
            <Arrow />
            <PipelineCard
              n={3} icon={<Users size={16} />} title="Form team"
              body="Describe a project. The app picks the team from your pool that best covers every required role."
            />
          </div>
        </div>
      </section>

      {/* ── Step-by-step ──────────────────────────────────────── */}
      <Step
        n={1} icon={<Github size={15} />} title="Classify a developer"
        tab="① Classify Profile"
        defaultOpen
      >
        <ol className="list-decimal ml-5 space-y-2 text-[13px] text-ink-soft marker:text-ink-dim marker:font-mono">
          <li>
            Open the <b className="text-ink">Classify Profile</b> tab and paste a
            GitHub profile URL, e.g. <Code>https://github.com/torvalds</Code>.
          </li>
          <li>
            Optionally attach a <b className="text-ink">CV</b> (<Code>.pdf</Code> or{" "}
            <Code>.txt</Code>). Its skills merge into the same prediction.
          </li>
          <li>
            Tick <b className="text-ink">CV only</b> to skip GitHub entirely and
            classify from the CV alone — useful for people without much public code.
          </li>
          <li>
            Leave <b className="text-ink">Save to pool</b> checked so the result is
            stored for the team builder. Uncheck it if you just want a one-off read.
          </li>
          <li>
            Press <b className="text-ink">Run classifier</b>. A live log streams the
            pipeline's progress; a full GitHub fetch usually takes 30–90 seconds.
          </li>
        </ol>
        <Callout>
          The result shows <b>predicted roles</b>, a probability bar for every role,
          and <b>domain signals</b> (the kinds of projects this person works on, such
          as <i>web</i>, <i>ml</i>, or <i>mobile</i>).
        </Callout>
      </Step>

      <Step
        n={2} icon={<Database size={15} />} title="Manage your pool"
        tab="③ Pool Browser"
      >
        <ul className="list-disc ml-5 space-y-2 text-[13px] text-ink-soft marker:text-ink-dim">
          <li>
            The <b className="text-ink">Pool Browser</b> lists every developer you've
            saved. Each row links to their GitHub and shows domain signals.
          </li>
          <li>
            Click <b className="text-ink">load probabilities</b> to run the model
            across the whole pool and show each person's top roles (slower, but
            exact).
          </li>
          <li>
            Use <b className="text-ink">inspect</b> to view a developer's full raw
            feature vector, or <b className="text-ink">remove</b> to delete them from
            the pool.
          </li>
          <li>
            <b className="text-ink">Suspend</b> a developer to keep them in the pool but
            exclude them from team formation; <b className="text-ink">reactivate</b> them
            anytime. Only <b className="text-ink">active</b> developers are used when
            forming teams. Filter by status with the all / active / suspended buttons.
          </li>
          <li>Filter by name with the search box when the pool grows large.</li>
        </ul>
        <Callout tone="warn">
          The team builder can only choose from people in the pool. If you get
          "no viable team", the most common fix is simply to classify and save more
          developers first.
        </Callout>
      </Step>

      <Step
        n={3} icon={<Users size={15} />} title="Form an optimal team"
        tab="② Form Team"
      >
        <ol className="list-decimal ml-5 space-y-2 text-[13px] text-ink-soft marker:text-ink-dim marker:font-mono">
          <li>
            In <b className="text-ink">Form Team</b>, describe the project in plain
            English — e.g. <i>"A mobile fitness app for iOS and Android with AI
            coaching and a small sync backend."</i> An LLM reads it and works out
            which roles and how many of each are needed.
          </li>
          <li>
            Optionally set a <b className="text-ink">project domain</b> and{" "}
            <b className="text-ink">skill preferences</b> per role (comma-separated,
            e.g. <Code>python, django, postgresql</Code>) to bias selection toward the
            right people.
          </li>
          <li>
            Tune <b className="text-ink">Top-K</b> (how many alternative teams to
            return) and <b className="text-ink">Min confidence</b> (how sure the model
            must be that a person covers a role).
          </li>
          <li>
            Press <b className="text-ink">Form team</b>. You get a ranked <b>best
            team</b> plus alternatives, with role <b>coverage bars</b>, a <b>risk
            summary</b>, and a per-member contribution breakdown.
          </li>
          <li>
            Use <b className="text-ink">Save team</b> to keep a result (it appears in
            the <b className="text-ink">④ Saved Teams</b> tab), or{" "}
            <b className="text-ink">Export CSV / JSON</b> to download it.
          </li>
        </ol>
        <Callout>
          Reading the result: <b>coverage</b> is how well the team fills each role;{" "}
          <b>gaps</b> are roles left under-covered; the <b>risk summary</b> flags
          people who'd be hard to replace if they left.
        </Callout>
      </Step>

      {/* ── Roles reference ───────────────────────────────────── */}
      <section className="bg-bg-1 border border-line rounded-lg overflow-hidden">
        <header className="px-4 sm:px-7 pt-5 pb-4 border-b border-line/50">
          <h3 className="text-base font-semibold tracking-tight">The five roles</h3>
          <p className="text-ink-dim text-[13px] mt-1">
            Every developer is scored against these. A person can match several.
          </p>
        </header>
        <div className="px-4 sm:px-7 py-5 grid grid-cols-[repeat(auto-fit,minmax(150px,1fr))] gap-2.5">
          {ROLES.map((role) => (
            <div key={role} className="bg-bg-2 border border-line rounded-md px-3.5 py-3 flex items-center gap-2.5">
              <span
                className="w-2.5 h-2.5 rounded-full shrink-0"
                style={{ background: ROLE_COLORS[role as Role] }}
              />
              <span className="font-mono text-[13px] text-ink-soft">
                {ROLE_ICONS[role as Role]} {role}
              </span>
            </div>
          ))}
        </div>
      </section>

      {/* ── Status strip key ──────────────────────────────────── */}
      <section className="bg-bg-1 border border-line rounded-lg overflow-hidden">
        <header className="px-4 sm:px-7 pt-5 pb-4 border-b border-line/50">
          <div className="flex items-center gap-2.5">
            <ShieldCheck size={16} className="text-accent shrink-0" />
            <h3 className="text-base font-semibold tracking-tight">
              Reading the status pills (top-right)
            </h3>
          </div>
        </header>
        <div className="px-4 sm:px-7 py-5 space-y-3 text-[13px] text-ink-soft">
          <StatusLine label="GH token ✓" tone="good">
            A GitHub token is configured, so fetches are fast (5000 requests/hour).
            Without it you're limited to 60/hour and classification may stall.
          </StatusLine>
          <StatusLine label="LLM ready" tone="good">
            The language model that turns a project description into role
            requirements is available. If it shows <b>LLM disabled</b>, ask an admin
            to configure the server key.
          </StatusLine>
          <StatusLine label="pool: N devs" tone="neutral">
            How many developers are currently saved in your pool.
          </StatusLine>
          <StatusLine label="backend offline" tone="bad">
            The app can't reach the server. Your work isn't lost — wait a moment and
            it will reconnect automatically.
          </StatusLine>
        </div>
      </section>

      {/* ── Troubleshooting ───────────────────────────────────── */}
      <section className="bg-bg-1 border border-line rounded-lg overflow-hidden">
        <header className="px-4 sm:px-7 pt-5 pb-4 border-b border-line/50">
          <div className="flex items-center gap-2.5">
            <AlertTriangle size={16} className="text-warn shrink-0" />
            <h3 className="text-base font-semibold tracking-tight">Troubleshooting</h3>
          </div>
        </header>
        <div className="divide-y divide-line/40">
          <Faq q={'"No viable team found"'}>
            Your pool is too small or the bar is too high. Classify and save more
            developers, lower <b>Min confidence</b>, or relax the project
            requirements, then try again.
          </Faq>
          <Faq q={'"LLM disabled" and I can\'t form a team'}>
            Team formation from a written description needs the server's LLM key set.
            Until then, classifying and browsing the pool still work fully.
          </Faq>
          <Faq q={"Classification is slow or fails"}>
            A full GitHub fetch takes 30–90s. Repeated failures usually mean the
            GitHub token isn't set (look for "no GH token" in the status pills).
          </Faq>
          <Faq q={"It logged me out"}>
            Sessions expire for security. Just log back in — your pool and all saved
            developers are stored server-side and remain intact.
          </Faq>
        </div>
      </section>

      {/* ── Quick start footer ────────────────────────────────── */}
      <section className="bg-gradient-to-br from-accent/10 to-transparent border border-accent/30 rounded-lg px-5 sm:px-7 py-5">
        <div className="flex items-center gap-2.5 mb-2">
          <Rocket size={16} className="text-accent shrink-0" />
          <h3 className="text-base font-semibold tracking-tight">Quick start</h3>
        </div>
        <p className="text-[13px] text-ink-soft max-w-3xl">
          Classify 4–6 developers with <b>Save to pool</b> on → open{" "}
          <b>Form Team</b> → describe your project → read the best team. That's the
          whole loop.
        </p>
      </section>
    </div>
  );
}

/* ── Local primitives ─────────────────────────────────────────── */

function PipelineCard({
  n, icon, title, body,
}: {
  n: number; icon: React.ReactNode; title: string; body: string;
}) {
  return (
    <div className="bg-bg-2 border border-line rounded-md px-4 py-3.5 flex flex-col">
      <div className="flex items-center gap-2 mb-1.5">
        <span className="flex items-center justify-center w-5 h-5 rounded-full bg-accent/15 text-accent font-mono text-[11px] font-bold shrink-0">
          {n}
        </span>
        <span className="text-accent">{icon}</span>
        <span className="font-semibold text-[13px]">{title}</span>
      </div>
      <p className="text-ink-dim text-[12px] leading-relaxed">{body}</p>
    </div>
  );
}

function Arrow() {
  return (
    <div className="hidden sm:flex items-center justify-center text-ink-dim font-mono text-lg select-none">
      →
    </div>
  );
}

function Step({
  n, icon, title, tab, children, defaultOpen = false,
}: {
  n: number;
  icon: React.ReactNode;
  title: string;
  tab: string;
  children: React.ReactNode;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="bg-bg-1 border border-line rounded-lg overflow-hidden">
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center gap-3 px-4 sm:px-7 py-4 text-left bg-transparent border-none cursor-pointer hover:bg-bg-2/40 transition"
      >
        <span className="flex items-center justify-center w-7 h-7 rounded-full bg-accent/15 text-accent font-mono text-[12px] font-bold shrink-0">
          {n}
        </span>
        <span className="text-accent shrink-0">{icon}</span>
        <span className="flex-1 min-w-0">
          <span className="block text-[15px] font-semibold tracking-tight">{title}</span>
          <span className="block text-ink-dim font-mono text-[11px] mt-0.5">
            tab: {tab}
          </span>
        </span>
        <ChevronDown
          size={16}
          className={"text-ink-dim shrink-0 transition-transform " + (open ? "rotate-180" : "")}
        />
      </button>
      {open && (
        <div className="px-4 sm:px-7 pb-5 pt-1 border-t border-line/50 space-y-3.5">
          {children}
        </div>
      )}
    </section>
  );
}

function Callout({
  children, tone = "info",
}: {
  children: React.ReactNode;
  tone?: "info" | "warn";
}) {
  const cls =
    tone === "warn"
      ? "bg-warn/10 border-warn/30 text-warn"
      : "bg-accent/10 border-accent/25 text-ink-soft";
  return (
    <div className={`border rounded-md px-3.5 py-2.5 text-[12.5px] leading-relaxed ${cls}`}>
      {children}
    </div>
  );
}

function StatusLine({
  label, tone, children,
}: {
  label: string;
  tone: "good" | "bad" | "neutral";
  children: React.ReactNode;
}) {
  const pill =
    tone === "good"
      ? "text-good border-good/30"
      : tone === "bad"
        ? "text-bad border-bad/30"
        : "text-ink-soft border-line";
  return (
    <div className="flex flex-col sm:flex-row sm:items-baseline gap-1.5 sm:gap-3">
      <span className={`font-mono text-[11px] px-2.5 py-1 rounded-full border bg-bg-2 shrink-0 self-start ${pill}`}>
        {label}
      </span>
      <span className="text-ink-dim text-[12.5px]">{children}</span>
    </div>
  );
}

function Faq({ q, children }: { q: string; children: React.ReactNode }) {
  return (
    <div className="px-4 sm:px-7 py-4">
      <p className="font-mono text-[13px] text-ink mb-1">{q}</p>
      <p className="text-[12.5px] text-ink-dim leading-relaxed">{children}</p>
    </div>
  );
}

function Code({ children }: { children: React.ReactNode }) {
  return (
    <code className="font-mono text-[12px] bg-bg-3 border border-line rounded px-1.5 py-0.5 text-ink-soft">
      {children}
    </code>
  );
}
