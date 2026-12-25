import { useVirtualizer } from "@tanstack/react-virtual";
import { memo, useMemo, useRef, useState } from "react";
import { useStore } from "../store";
import type { Signal } from "../types";
import { Bar, compact, Empty, pct, signed, tone, useLink } from "../ui";

const COLS = "minmax(150px,2fr) 62px 62px 56px 66px 66px 62px 62px 56px 82px";
type Key = "ticker" | "mid" | "spread" | "volume" | "oi" | "fair" | "edge" | "sd" | "p_up";
const HEAD: [Key | "no", string, string][] = [
  ["ticker", "MARKET", ""], ["mid", "YES", "Midpoint in cents. Last trade if the spread is over 10c"], ["no", "NO", ""],
  ["spread", "SPRD", "Best ask minus best bid, cents"], ["volume", "VOL", "Shares"], ["oi", "OI", "Open interest, USD"],
  ["fair", "FAIR", "Market price plus the calibrated part of the model's predicted move"], ["edge", "EDGE", "Fair minus mid, cents, before costs"],
  ["sd", "UNC", "Spread of the model's scenarios, cents"], ["p_up", "P(UP)", "Share of sampled scenarios that end above today's price"],
];
/** The forecast is a move from the price it was made at, so carry that move to the current price. */
export const fairNow = (s: Signal, mid: number) => Math.min(Math.max(mid + s.edge, 0.001), 0.999);

interface Row { id: string; ticker: string; mid: number | null; spread: number | null; volume: number; oi: number; fair: number | null; edge: number | null; sd: number | null; p_up: number | null; dir: number; n: number }

const Line = memo(function Line({ r, top, cur, pick }: { r: Row; top: number; cur: boolean; pick: (id: string) => void }) {
  const flash = r.n ? (r.dir > 0 ? "fu" : "fd") : "";
  const sig = r.p_up == null ? "" : r.p_up > 0.6 ? "▲" : r.p_up < 0.4 ? "▼" : "◆";
  return (
    <div className={`row ${cur ? "cur" : ""}`} style={{ gridTemplateColumns: COLS, position: "absolute", top, left: 0, right: 0 }} onClick={() => pick(r.id)}>
      <span className="cy">{r.ticker}</span>
      <span key={r.n} className={`r hi ${flash}`}>{pct(r.mid)}</span>
      <span className="r dim">{r.mid == null ? "—" : pct(1 - r.mid)}</span>
      <span className="r">{pct(r.spread)}</span><span className="r">{compact(r.volume)}</span><span className="r">{compact(r.oi)}</span>
      <span className="r cy">{pct(r.fair)}</span>
      <span className={`r ${tone(r.edge ?? 0, 0.0005)}`}>{r.edge == null ? "—" : signed(100 * r.edge)}</span>
      <span className="r">{r.sd == null ? "—" : `±${pct(r.sd)}`}</span>
      <span className="r"><span className={tone((r.p_up ?? 0.5) - 0.5, 0.1)}>{sig}</span> {r.p_up == null ? "—" : `${pct(r.p_up, 0)}%`}</span>
    </div>
  );
});

export function Scan() {
  const { quotes, metas, clusters, signals, scanFilter } = useStore();
  const { group, market } = useLink("SCAN");
  const setFocus = useStore((s) => s.setFocus);
  const [sort, setSort] = useState<{ k: Key; up: boolean }>({ k: "volume", up: false });
  const box = useRef<HTMLDivElement>(null);
  const rows = useMemo(() => {
    const words = scanFilter.toLowerCase().split(/\s+/).filter(Boolean);
    const out: Row[] = [];
    for (const c of Object.values(clusters)) for (const id of c.markets) {
      const m = metas[id], q = quotes[id], s = signals[id];
      if (!m) continue;
      const text = `${m.ticker} ${m.question} ${m.category} ${c.title}`.toLowerCase();
      if (!words.every((w) => text.includes(w))) continue;
      out.push({ id, ticker: m.ticker, mid: q?.mid ?? null, spread: q?.bid != null && q.ask != null ? q.ask - q.bid : null, volume: m.volume,
        oi: m.open_interest, fair: s && q?.mid != null ? fairNow(s, q.mid) : null, edge: s?.edge ?? null, sd: s?.sd ?? null, p_up: s?.p_up ?? null, dir: q?.dir ?? 0, n: q?.n ?? 0 });
    }
    const sign = sort.up ? 1 : -1;
    return out.sort((a, b) => {
      const x = a[sort.k], y = b[sort.k];
      if (x == null || y == null) return (x == null ? 1 : 0) - (y == null ? 1 : 0);
      return sign * (typeof x === "string" ? x.localeCompare(y as string) : x - (y as number)) || a.ticker.localeCompare(b.ticker);
    });
  }, [quotes, metas, clusters, signals, scanFilter, sort]);
  const v = useVirtualizer({ count: rows.length, getScrollElement: () => box.current, estimateSize: () => 24, overscan: 8 });
  const pick = useMemo(() => (id: string) => setFocus(group, { market: id }), [group, setFocus]);
  return (
    <>
      <Bar panel="SCAN" right={<span className="dim">{rows.length} MKTS</span>}>
        <span className="seg">{["", "SPORTS", "POLITICS", "MACRO", "MULTI"].map((f) => (
          <button key={f} className={scanFilter === f ? "on" : ""} onClick={() => useStore.setState({ scanFilter: f })}>{f || "ALL"}</button>))}</span>
        <input style={{ width: 130 }} placeholder="filter" aria-label="Filter markets" value={scanFilter} onChange={(e) => useStore.setState({ scanFilter: e.target.value.toUpperCase() })} />
      </Bar>
      <div ref={box} className="scroll" tabIndex={0} onKeyDown={(e) => {
        const d = e.key === "ArrowDown" ? 1 : e.key === "ArrowUp" ? -1 : 0;
        if (!d) return;
        e.preventDefault();
        const i = Math.min(Math.max(rows.findIndex((r) => r.id === market) + d, 0), rows.length - 1);
        if (rows[i]) { pick(rows[i].id); v.scrollToIndex(i); }
      }}>
        <div style={{ minWidth: 730 }}>
          <div className="row head" style={{ gridTemplateColumns: COLS, position: "sticky", top: 0, zIndex: 2, background: "var(--panel)" }}>
            {HEAD.map(([k, label, tip]) => (
              <button key={k} title={tip} style={{ textAlign: k === "ticker" ? "left" : "right" }} className={sort.k === k ? "sorted" : ""} disabled={k === "no"}
                onClick={() => k !== "no" && setSort({ k, up: sort.k === k ? !sort.up : k === "ticker" })}>{label}{sort.k === k ? (sort.up ? "↑" : "↓") : ""}</button>))}
          </div>
          {rows.length === 0 && <Empty>No market matches this filter.</Empty>}
          <div style={{ height: v.getTotalSize(), position: "relative" }}>
            {v.getVirtualItems().map((i) => <Line key={rows[i.index].id} r={rows[i.index]} top={i.start} cur={rows[i.index].id === market} pick={pick} />)}
          </div>
        </div>
      </div>
    </>
  );
}
