import { useStore } from "../store";
import type { Level, Meta } from "../types";
import { Bar, compact, Empty, pct, useLink, utc } from "../ui";

export const feeOf = (m: Meta, shares: number, p: number) => shares * m.fee_rate * (p * (1 - p)) ** m.fee_exponent;

/** Average price for spending `dollars`, fees included, or null if depth runs out. */
export function walk(asks: Level[], dollars: number, m: Meta) {
  let left = dollars, shares = 0, notional = 0;
  for (const [p, size] of asks) {
    const per = p + feeOf(m, 1, p);
    const q = Math.min(size, left / per);
    shares += q; notional += q * p; left -= q * per;
    if (left < 1e-6) return { vwap: notional / shares, shares, all: dollars / shares };
  }
  return null;
}

function Side({ name, bids, asks, m }: { name: "YES" | "NO"; bids: Level[]; asks: Level[]; m: Meta }) {
  const N = 6;
  const a = asks.slice(0, N), b = bids.slice(0, N);
  const max = Math.max(1, ...a.map((x) => x[1]), ...b.map((x) => x[1]));
  const stage = (limit: number) => useStore.setState({ staged: [{ market_id: m.market_id, side: name, action: "BUY", kind: "LIMIT", limit }] });
  const line = ([p, s]: Level, cls: "up" | "down", total: number) => (
    <div key={p} className="lv" onClick={() => stage(p)} title="Copy this price to the ticket">
      <i style={{ width: `${(100 * s) / max}%`, background: `var(--${cls})` }} />
      <span className={cls}>{pct(p)}</span><span className="r">{compact(s)}</span><span className="r dim">{compact(total)}</span>
    </div>
  );
  let run = 0;
  const askRows = a.map((l) => line(l, "down", (run += l[0] * l[1])));
  run = 0;
  const bidRows = b.map((l) => line(l, "up", (run += l[0] * l[1])));
  return (
    <div className="lad">
      <div className="lv dim" style={{ cursor: "default" }}><span className="am"><b>{name}</b></span><span className="r">SHARES</span><span className="r">CUM $</span></div>
      <div style={{ minHeight: 22 * N, display: "flex", flexDirection: "column", justifyContent: "flex-end" }}>{askRows.reverse()}</div>
      <div className="mid"><b>{a[0] && b[0] ? pct((a[0][0] + b[0][0]) / 2) : "—"}</b><span className="dim">SPREAD {a[0] && b[0] ? pct(a[0][0] - b[0][0]) : "—"}</span></div>
      {bidRows}
    </div>
  );
}

export function Book() {
  const { market } = useLink("BOOK");
  const b = useStore((s) => s.ladders[market]);
  const m = useStore((s) => s.metas[market]);
  const all = useStore((s) => s.trades);
  if (!m) return <><Bar panel="BOOK" /><Empty>Pick a market in the scanner.</Empty></>;
  const tape = all.filter((t) => t.market_id === market).slice(-40).reverse();
  const buy = b ? (1 + b.imbalance) / 2 : 0.5;
  return (
    <>
      <Bar panel="BOOK" right={<span className="dim" title={`Taker fee: ${pct(m.fee_rate)}% × p(1−p) per share. Protocol ${m.protocol}.`}>FEE {pct(m.fee_rate)}% · TICK {pct(m.tick_size)}¢</span>}>
        <b className="cy">{m.ticker}</b><span className="clip dim">{m.question}</span>
      </Bar>
      {!b ? <Empty>Waiting for the order book.</Empty> : (
        <div className="cols">
          <div className="scroll" style={{ display: "flex", flexDirection: "column" }}>
            <div style={{ display: "flex" }}>
              <Side name="YES" bids={b.bids} asks={b.asks} m={m} /><Side name="NO" bids={b.no_bids} asks={b.no_asks} m={m} />
            </div>
            <div className="note">BOOK IMBALANCE · {pct(buy, 0)}% bid / {pct(1 - buy, 0)}% ask</div>
            <div className="imb"><i style={{ flex: buy }} /><i style={{ flex: 1 - buy }} /></div>
            <table>
              <thead><tr><th>BUY SIZE</th><th className="r">YES ALL-IN</th><th className="r">SLIP</th><th className="r">NO ALL-IN</th><th className="r">SLIP</th></tr></thead>
              <tbody>{[100, 500, 1000, 5000].map((d) => {
                const y = walk(b.asks, d, m), n = walk(b.no_asks, d, m);
                return <tr key={d}><td>${d.toLocaleString("en-US")}</td>
                  <td className="r">{y ? pct(y.all, 2) : <span className="dim">no depth</span>}</td><td className="r dim">{y ? pct(y.vwap - b.asks[0][0], 2) : ""}</td>
                  <td className="r">{n ? pct(n.all, 2) : <span className="dim">no depth</span>}</td><td className="r dim">{n ? pct(n.vwap - b.no_asks[0][0], 2) : ""}</td></tr>;
              })}</tbody>
            </table>
          </div>
          <div className="side" style={{ width: 168 }}>
            <table><thead><tr><th>TAPE</th><th className="r">¢</th><th className="r">SIZE</th></tr></thead>
              <tbody>{tape.map((t, i) => <tr key={`${t.ts}-${i}`}><td className="dim">{utc(t.ts)}</td><td className={`r ${t.side === "BUY" ? "up" : "down"}`}>{t.side === "BUY" ? "▲" : "▼"} {pct(t.price)}</td><td className="r">{compact(t.size)}</td></tr>)}</tbody></table>
            {!tape.length && <div className="note">No trades yet.</div>}
          </div>
        </div>
      )}
    </>
  );
}
