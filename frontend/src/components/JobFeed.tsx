import { useEffect, useRef } from "react";
import type { Job } from "../lib/types";

interface JobFeedProps {
  job: Job<unknown> | null;
  kind: string;
}

export function JobFeed({ job, kind }: JobFeedProps) {
  const logRef = useRef<HTMLDivElement>(null);

  // Auto-scroll log to the bottom on every update.
  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [job?.log?.length]);

  const status = job?.status ?? "pending";
  const progress = job?.progress || `starting ${kind}…`;
  const elapsed = (job?.elapsed ?? 0).toFixed(1);
  const log = job?.log ?? [];

  const spinnerCls =
    status === "done"  ? "dot-spinner done"
    : status === "error" ? "dot-spinner err"
    : "dot-spinner";

  return (
    <div className="bg-bg-0 border border-line rounded-md mb-5 overflow-hidden">
      <div className="flex items-center gap-3 px-4 py-2.5 border-b border-line/50 font-mono text-xs">
        <div className={spinnerCls} />
        <div className="flex-1 text-ink-soft truncate">{progress}</div>
        <div className="text-ink-dim tabular-nums">{elapsed}s</div>
      </div>
      <div
        ref={logRef}
        className="max-h-56 overflow-y-auto px-4 py-2.5 font-mono text-[11.5px] leading-relaxed text-ink-dim"
      >
        {log.length === 0 ? (
          <div className="italic">no output yet…</div>
        ) : (
          log.map((line, i) => (
            <div key={i} className="py-px">
              {line}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
