import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { getPool, getPoolMember, deletePoolMember } from "../lib/api";
import { ROLE_COLORS, type PoolMemberLite, type PoolMemberFull, type Role } from "../lib/types";

export function PoolTab() {
  const qc = useQueryClient();
  const [detailed, setDetailed] = useState(false);
  const [filter, setFilter]     = useState("");
  const [inspect, setInspect]   = useState<PoolMemberFull | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);

  const { data, isLoading, isError, error, refetch } = useQuery({
    queryKey: ["pool", detailed],
    queryFn:  () => getPool(detailed),
  });

  const filtered = (data?.developers ?? []).filter((d) =>
    !filter || d.name.toLowerCase().includes(filter.trim().toLowerCase())
  );

  const onInspect = async (name: string) => {
    setInspectLoading(true);
    try {
      const m = await getPoolMember(name);
      setInspect(m);
    } finally {
      setInspectLoading(false);
    }
  };

  const onDelete = async (name: string) => {
    if (!confirm(`Remove @${name} from the pool?\nThis deletes output_features/${name}_features.json`)) return;
    try {
      await deletePoolMember(name);
      qc.invalidateQueries({ queryKey: ["pool"] });
      qc.invalidateQueries({ queryKey: ["health"] });
    } catch (e) {
      alert(`Failed to remove: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  return (
    <section className="bg-bg-1 border border-line rounded-lg mb-6 overflow-hidden">
      <header className="px-7 pt-5 pb-4 border-b border-line/50">
        <h2 className="text-lg font-semibold tracking-tight">Developer pool</h2>
        <p className="text-ink-dim text-[13px] max-w-3xl mt-1">
          Each entry is a <code className="text-ink-soft">*_features.json</code> file in <code className="text-ink-soft">output_features/</code>.
          Click a row to inspect probabilities and domain scores, or remove someone from the pool.
        </p>
      </header>

      <div className="flex items-center gap-2.5 px-7 py-3.5 border-b border-line/50 flex-wrap">
        <button
          onClick={() => refetch()}
          className="bg-bg-2 hover:bg-bg-3 text-ink border border-line px-3 py-1.5 rounded text-[13px] transition"
        >
          ↻ refresh
        </button>
        <button
          onClick={() => setDetailed(true)}
          disabled={detailed}
          className="bg-bg-2 hover:bg-bg-3 text-ink-soft border border-line px-3 py-1.5 rounded text-[13px] transition disabled:opacity-50"
        >
          {detailed ? "probabilities loaded" : "load probabilities (slower)"}
        </button>
        <span className="flex-1" />
        <input
          type="search"
          placeholder="filter by name…"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          className="input-base bg-bg-2 border border-line text-ink px-3 py-1.5 rounded text-[13px] w-60"
        />
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr>
              <Th>name</Th>
              <Th>roles (top probabilities)</Th>
              <Th>domain signals</Th>
              <Th>features</Th>
              <Th />
            </tr>
          </thead>
          <tbody>
            {isLoading && (
              <tr><td colSpan={5} className="px-4 py-6 text-ink-dim">
                {detailed ? "running classifier on every profile…" : "loading…"}
              </td></tr>
            )}
            {isError && (
              <tr><td colSpan={5} className="px-4 py-3">
                <div className="bg-bad/10 border border-bad/30 text-bad font-mono text-xs px-3.5 py-3 rounded-md">
                  {error instanceof Error ? error.message : String(error)}
                </div>
              </td></tr>
            )}
            {!isLoading && !isError && filtered.length === 0 && (
              <tr><td colSpan={5} className="px-4 py-6 text-ink-dim">
                {data?.developers?.length === 0
                  ? `Pool is empty. Classify a profile with "Save to pool" enabled to add the first developer.`
                  : "No developers match the filter."}
              </td></tr>
            )}
            {filtered.map((d) => (
              <PoolRow key={d.name} dev={d} onInspect={onInspect} onDelete={onDelete} />
            ))}
          </tbody>
        </table>
      </div>

      {(inspect || inspectLoading) && (
        <Modal onClose={() => setInspect(null)} title={inspect ? `@${inspect.name}` : "Loading…"}>
          {inspectLoading && !inspect ? (
            <div className="text-ink-dim font-mono">Loading…</div>
          ) : (
            <pre className="text-[11.5px] leading-relaxed text-ink-soft whitespace-pre-wrap">
              {JSON.stringify(inspect?.features ?? {}, null, 2)}
            </pre>
          )}
        </Modal>
      )}
    </section>
  );
}

// ── Row ─────────────────────────────────────────────────────────────────────

function PoolRow({
  dev, onInspect, onDelete,
}: {
  dev: PoolMemberLite;
  onInspect: (name: string) => void;
  onDelete: (name: string) => void;
}) {
  const top = dev.probs
    ? (Object.entries(dev.probs) as [Role, number][])
        .filter(([, p]) => p >= 0.20)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4)
    : [];

  const domains = Object.entries(dev.domain_scores || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4);

  return (
    <tr className="hover:bg-bg-2 border-b border-line/50">
      <Td>
        <a
          href={`https://github.com/${encodeURIComponent(dev.name)}`}
          target="_blank" rel="noopener"
          className="font-mono font-semibold text-ink hover:text-accent"
        >
          @{dev.name}
        </a>
      </Td>
      <Td>
        {dev.probs ? (
          top.length > 0 ? (
            <div className="flex flex-wrap gap-1">
              {top.map(([r, p]) => (
                <span key={r} className="font-mono text-[10.5px] px-1.5 py-0.5 rounded bg-bg-2">
                  <span className="inline-block w-1.5 h-1.5 rounded-full mr-1 align-middle" style={{ background: ROLE_COLORS[r] }} />
                  {r} {(p * 100).toFixed(0)}%
                </span>
              ))}
            </div>
          ) : (
            <span className="font-mono text-[11px] text-ink-dim">no role &gt; 20%</span>
          )
        ) : (
          <span className="font-mono text-[11px] text-ink-dim">click "load probabilities" to compute</span>
        )}
      </Td>
      <Td>
        {domains.length === 0 ? (
          <span className="font-mono text-[11px] text-ink-dim">—</span>
        ) : (
          <div className="flex flex-wrap gap-1">
            {domains.map(([k, v]) => (
              <span key={k} className="font-mono text-[10.5px] px-1.5 py-0.5 rounded bg-accent/10 text-accent">
                {k} {v.toFixed(2)}
              </span>
            ))}
          </div>
        )}
      </Td>
      <Td>
        <span className="font-mono text-ink-dim">
          {dev.feature_count != null ? `${dev.feature_count} feat.` : ""}
        </span>
      </Td>
      <Td className="text-right whitespace-nowrap">
        <button
          onClick={() => onInspect(dev.name)}
          className="bg-bg-2 hover:bg-bg-3 text-ink-soft border border-line px-2.5 py-1 rounded text-[11.5px] mr-1"
        >
          inspect
        </button>
        <button
          onClick={() => onDelete(dev.name)}
          className="bg-transparent border border-line text-ink-dim hover:text-bad hover:border-bad px-2.5 py-1 rounded text-[11.5px]"
        >
          remove
        </button>
      </Td>
    </tr>
  );
}

// ── Cells + Modal ──────────────────────────────────────────────────────────

function Th({ children }: { children?: React.ReactNode }) {
  return (
    <th className="text-left px-4 py-2.5 font-mono text-[11px] font-medium uppercase tracking-wider text-ink-dim bg-bg-2 border-b border-line/50 sticky top-0">
      {children}
    </th>
  );
}

function Td({ children, className = "" }: { children?: React.ReactNode; className?: string }) {
  return <td className={`px-4 py-2.5 align-middle ${className}`}>{children}</td>;
}

function Modal({
  title, onClose, children,
}: {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <div
      className="fixed inset-0 bg-black/65 z-[100] flex items-center justify-center p-10"
      onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}
    >
      <div className="bg-bg-1 border border-line rounded-lg w-full max-w-3xl max-h-[80vh] flex flex-col shadow-2xl">
        <div className="flex justify-between items-center px-4.5 py-3 border-b border-line/50">
          <h3 className="m-0 font-mono text-sm">{title}</h3>
          <button
            onClick={onClose}
            className="bg-transparent border-none text-ink-dim hover:text-ink text-2xl leading-none px-1.5 cursor-pointer"
          >
            ×
          </button>
        </div>
        <div className="overflow-auto px-4.5 py-4">
          {children}
        </div>
      </div>
    </div>
  );
}
