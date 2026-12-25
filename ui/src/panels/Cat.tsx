import { api } from "../api";
import { useStore } from "../store";
import { Bar, Empty, pct, signed, useFetch, useLink, useSize, utcDate } from "../ui";

interface Tail { skew: number; tail_up: number; tail_down: number; tail_normal: number; tv_fit: number; sd: number; x: number[]; target: number[]; fitted: number[] }

function TailChart({ t }: { t: Tail }) {
  const { ref, w } = useSize<HTMLDivElement>();
  const H = 74, max = Math.max(...t.target, ...t.fitted), bw = w / t.x.length;
  const y = (v: number) => H - (v / max) * (H - 6);
  return (
    <div ref={ref} style={{ padding: "0 0 2px" }}>
      <svg width="100%" height={H + 14} style={{ display: "block" }} role="img" aria-label="Distribution of forecast moves with quantum walk fit">
        {t.target.map((v, i) => <rect key={i} x={i * bw + 1} width={Math.max(bw - 2, 1)} y={y(v)} height={H - y(v)} fill="#3A4454"><title>{`move ${signed(t.x[i], 2)} logits\nscenarios ${pct(v)}%\nwalk ${pct(t.fitted[i])}%`}</title></rect>)}
        <polyline fill="none" stroke="#00D4FF" strokeWidth={2} points={t.fitted.map((v, i) => `${(i + 0.5) * bw},${y(v)}`).join(" ")} />
        <text x={4} y={H + 11} fill="#8A94A3" fontSize={10}>falls</text><text x={w - 4} y={H + 11} textAnchor="end" fill="#8A94A3" fontSize={10}>rises</text>
      </svg>
    </div>
  );
}

export function Cat() {
  const { cluster, market } = useLink("CAT");
  const { clusters, metas, status, log } = useStore();
  const stamp = useStore((s) => s.stamp[cluster] ?? 0);
  const c = clusters[cluster], m = metas[market];
  // The fit takes about a second, so it refreshes on every fourth forecast.
  const { data: t } = useFetch(() => api<Tail>(`/tail/${cluster}/${market}`), c?.forecastable && stamp ? `${market}:${Math.floor(stamp / 4)}` : "");
  if (!c || !m) return <><Bar panel="CAT" /><Empty>Pick a market in the scanner.</Empty></>;
  const now = status?.clock ?? 0;
  const away = (ts: number) => { const s = ts - now; const a = Math.abs(s); const v = a >= 172800 ? `${(a / 86400).toFixed(0)}d` : a >= 7200 ? `${(a / 3600).toFixed(0)}h` : `${(a / 60).toFixed(0)}m`; return s > 0 ? `in ${v}` : `${v} ago`; };
  return (
    <>
      <Bar panel="CAT"><b className="cy">{cluster}</b><span className="clip">{c.title}</span></Bar>
      <div className="scroll">
        <div className="kv">
          <div><small>SCORE</small><b className="am">{c.score || "—"}</b></div><div><small>CLOCK</small><b>{c.period || "—"}</b></div>
          <div><small>RESOLUTION</small><b>{m.resolution_status || "open"}</b></div><div><small>ENDS</small><b>{away(m.end_ts || c.end_ts)}</b></div>
        </div>
        <div className="h">SCHEDULE (UTC)</div>
        <table><tbody>
          {c.catalysts.map((k) => <tr key={k}><td className="dim">{utcDate(k)}</td><td>Scheduled catalyst</td><td className={`r ${k > now ? "am" : "dim"}`}>{away(k)}</td></tr>)}
          <tr><td className="dim">{utcDate(m.end_ts || c.end_ts)}</td><td>Market end date</td><td className="r">{away(m.end_ts || c.end_ts)}</td></tr>
        </tbody></table>
        {t && <><div className="h">CATALYST SKEW · {m.ticker}</div><TailChart t={t} />
          <div className="note">Grey: sampled scenarios. Cyan: quantum-walk fit. Skew {signed(t.skew, 2)}. Beyond 2σ: {pct(t.tail_up)}% up, {pct(t.tail_down)}% down (a normal curve has {pct(t.tail_normal)}% each side).</div></>}
        <div className="h">RULES</div><div className="rules">{m.question}{"\n\n"}{m.rules || "No rules text supplied."}</div>
        <div className="h">SESSION LOG</div>
        {[...log].reverse().slice(0, 25).map((l, i) => <div key={i} className={`note ${l.level === "error" ? "down" : l.level === "warn" ? "warn" : ""}`}>{utcDate(l.ts).slice(11)} {l.text}</div>)}
      </div>
    </>
  );
}
