import { useQuery } from "@tanstack/react-query";
import { getHealth } from "../lib/api";

interface HealthStripProps {
  pollMs?: number;
}

const pillBase = "font-mono text-[11px] px-2.5 py-1 rounded-full border";

export function HealthStrip({ pollMs = 5000 }: HealthStripProps) {
  const { data, isError } = useQuery({
    queryKey: ["health"],
    queryFn:  getHealth,
    refetchInterval: pollMs,
  });

  if (isError) {
    return (
      <div className="flex gap-2">
        <span className={`${pillBase} bg-bg-2 text-bad border-bad/30`}>backend offline</span>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="flex gap-2">
        <span className={`${pillBase} bg-bg-2 text-ink-soft border-line`}>·</span>
      </div>
    );
  }

  return (
    <div className="flex gap-2">
      <Pill ok={data.github_token}>
        {data.github_token ? "GH token ✓" : "no GH token (60 req/hr)"}
      </Pill>
      <Pill ok={data.p2t_available} warnIfOff>
        {data.p2t_available ? "LLM ready" : "LLM disabled"}
      </Pill>
      <Pill ok={data.pool_size > 0} warnIfOff>
        pool: {data.pool_size} dev{data.pool_size === 1 ? "" : "s"}
      </Pill>
    </div>
  );
}

function Pill({
  ok,
  warnIfOff = false,
  children,
}: {
  ok: boolean;
  warnIfOff?: boolean;
  children: React.ReactNode;
}) {
  const cls = ok
    ? "bg-bg-2 text-good border-good/30"
    : warnIfOff
      ? "bg-bg-2 text-warn border-warn/30"
      : "bg-bg-2 text-bad border-bad/30";
  return <span className={`${pillBase} ${cls}`}>{children}</span>;
}
