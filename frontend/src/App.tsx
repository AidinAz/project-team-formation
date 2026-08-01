import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { getHealth } from "./lib/api";
import { HealthStrip } from "./components/HealthStrip";
import { ClassifyTab } from "./components/ClassifyTab";
import { FormTeamTab } from "./components/FormTeamTab";
import { PoolTab } from "./components/PoolTab";
import { HelpTab } from "./components/HelpTab";

type Tab = "classify" | "form" | "pool" | "help";

export function App() {
  const [tab, setTab] = useState<Tab>("classify");
  const { data: health } = useQuery({ queryKey: ["health"], queryFn: getHealth });
  const [helpSeen, setHelpSeen] = useState<boolean>(
    () => localStorage.getItem("ptf.helpSeen") === "1"
  );
  const markHelpSeen = () => {
    if (helpSeen) return;
    setHelpSeen(true);
    try { localStorage.setItem("ptf.helpSeen", "1"); } catch { /* ignore */ }
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* ── Top bar ───────────────────────────────────────────── */}
      <header className="flex items-center justify-between px-7 py-3.5 bg-gradient-to-b from-bg-1 to-bg-0 border-b border-line sticky top-0 z-20">
        <div className="flex items-center gap-3.5">
          <span
            className="text-3xl font-semibold leading-none bg-clip-text text-transparent"
            style={{ backgroundImage: "linear-gradient(135deg, #7dd3fc, #c084fc)" }}
          >⌥</span>
          <div>
            <h1 className="m-0 text-[16px] font-semibold tracking-tight font-mono">Github → Roles → Team</h1>
            <p className="m-0 text-ink-dim text-xs mt-0.5">
              Multi-Label Role Classifier · Probabilistic Team Coverage · Domain Affinity
            </p>
          </div>
        </div>
        <HealthStrip />
      </header>

      {/* ── Tabs ──────────────────────────────────────────────── */}
      <nav className="flex gap-0 px-7 bg-bg-0 border-b border-line">
        <TabBtn id="classify" active={tab === "classify"} onClick={setTab}>① Classify Profile</TabBtn>
        <TabBtn id="form" active={tab === "form"} onClick={setTab}>② Form Team</TabBtn>
        <TabBtn id="pool" active={tab === "pool"} onClick={setTab}>③ Pool Browser</TabBtn>
        <TabBtn
          id="help"
          active={tab === "help"}
          onClick={(id) => { markHelpSeen(); setTab(id); }}
          highlight={!helpSeen}
        >
          {helpSeen ? "? Help" : "? Help · New here? Start here"}
        </TabBtn>
      </nav>


      {/* ── Main ──────────────────────────────────────────────── */}
      <main className="max-w-[1180px] w-full mx-auto px-7 py-7 flex-1">
        {!helpSeen && (
          <div className="mb-5 flex items-center gap-3 rounded-lg border border-good/50 bg-good/10 px-4 py-3 text-[14px] text-ink">
            <span className="text-lg leading-none">👋</span>
            <span className="flex-1">
              <b>First time here?</b> The <b>Help</b> tab explains what each step
              does, including the input options. We recommend starting there.
            </span>
            <button
              onClick={() => { markHelpSeen(); setTab("help"); }}
              className="bg-good hover:bg-good/90 text-bg-0 font-semibold px-3 py-1.5 rounded text-[13px] transition shrink-0"
            >
              Open Help
            </button>
            <button
              onClick={markHelpSeen}
              aria-label="Dismiss"
              className="text-ink-dim hover:text-ink px-1 text-lg leading-none shrink-0"
            >
              ×
            </button>
          </div>
        )}
        {tab === "classify" && <ClassifyTab />}
        {tab === "form" && <FormTeamTab />}
        {tab === "pool" && <PoolTab />}
        {tab === "help" && <HelpTab />}

      </main>

      {/* ── Footer ────────────────────────────────────────────── */}
      <footer className="px-7 py-4 border-t border-line text-ink-dim font-mono text-[11.5px] text-center">
        v1.0 · LightGBM v6 model · pool dir: <code>{health?.pool_dir ?? "output_features/"}</code>
      </footer>
    </div>
  );
}

function TabBtn({
  id, active, onClick, children, highlight = false,
}: {
  id: Tab;
  active: boolean;
  onClick: (id: Tab) => void;
  children: React.ReactNode;
  highlight?: boolean;
}) {
  return (
    <button
      onClick={() => onClick(id)}
      className={
        "bg-transparent border-none border-b-2 px-3.5 sm:px-5 py-3.5 font-mono tracking-wide cursor-pointer transition whitespace-nowrap shrink-0 " +
        (highlight && !active
          ? "text-[13px] sm:text-[13.5px] font-bold text-good border-good animate-pulse "
          : "text-[12px] sm:text-[12.5px] ") +
        (active
          ? "text-accent border-accent"
          : (highlight ? "" : "text-ink-dim border-transparent hover:text-ink-soft"))
      }
    >
      {children}
    </button>
  );
}

