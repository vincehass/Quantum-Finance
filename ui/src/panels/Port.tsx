import { useEffect, useRef, useState } from "react";
import { AreaSeries, createChart, type Time } from "lightweight-charts";
import { api } from "../api";
import { attempt, useStore } from "../store";
import type { Portfolio } from "../types";
import { Bar, compact, Empty, pct, signed, tone, usd, useSize, utc } from "../ui";

type Tab = "POSITIONS" | "ORDERS" | "FILLS" | "SETTLED" | "EQUITY" | "SCORECARD";

function Equity({ data }: { data: [number, number][] }) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!el.current) return;
    const c = createChart(el.current, { autoSize: true, layout: { background: { color: "#12161C" }, textColor: "#8A94A3", fontFamily: "JetBrains Mono", fontSize: 10, attributionLogo: false },
      grid: { vertLines: { color: "#1A2029" }, horzLines: { color: "#1A2029" } }, rightPriceScale: { borderColor: "#232A35" }, timeScale: { borderColor: "#232A35", timeVisible: true } });
    const s = c.addSeries(AreaSeries, { lineColor: "#00D4FF", topColor: "rgba(0,212,255,.22)", bottomColor: "rgba(0,212,255,0)", lineWidth: 2, priceLineVisible: false });
    const by = new Map(data.map(([t, v]) => [Math.round(t), v]));
    s.setData([...by].sort((a, b) => a[0] - b[0]).map(([time, value]) => ({ time: time as Time, value })));
    c.timeScale().fitContent();
    return () => c.remove();
  }, [data]);
  return <div ref={el} style={{ height: "100%", minHeight: 160 }} />;
}

function Calibration({ rows }: { rows: { p: number; freq: number; n: number }[] }) {
  const { ref, w } = useSize<HTMLDivElement>();
  const s = Math.max(0, Math.min(w - 60, 200)), x = (v: number) => 40 + v * s, y = (v: number) => 8 + (1 - v) * s;
  const top = Math.max(...rows.map((r) => r.n), 1);
  return (
    <div ref={ref}><svg width="100%" height={s + 34} role="img" aria-label="Calibration chart">
      {[0, 0.5, 1].map((v) => <g key={v} fill="#8A94A3" fontSize={10}><line x1={x(0)} x2={x(1)} y1={y(v)} y2={y(v)} stroke="#232A35" /><text x={34} y={y(v) + 3} textAnchor="end">{pct(v, 0)}</text><text x={x(v)} y={s + 22} textAnchor="middle">{pct(v, 0)}</text></g>)}
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="#8A94A3" strokeDasharray="3 3" />
      {rows.map((r, i) => <circle key={i} cx={x(r.p)} cy={y(r.freq)} r={4 + 4 * Math.sqrt(r.n / top)} fill="#00D4FF" stroke="#12161C" strokeWidth={2}><title>{`forecast ${pct(r.p)}%\nhappened ${pct(r.freq)}%\n${r.n} forecasts`}</title></circle>)}
    </svg></div>
  );
}

export function Port() {
  const { account: a, metas, setFocus } = useStore();
  const [tab, setTab] = useState<Tab>("POSITIONS");
  const [p, setP] = useState<Portfolio | null>(null);
  const live = tab === "POSITIONS" || tab === "ORDERS";
  useEffect(() => {
    if (live) return;
    let on = true;
    const load = () => api<Portfolio>("/portfolio").then((x) => on && setP(x), () => {});
    void load();
    const t = setInterval(load, 3000);
    return () => { on = false; clearInterval(t); };
  }, [live]);
  if (!a) return <><Bar /><Empty>Connecting to the gateway.</Empty></>;
  const name = (id: string) => metas[id]?.ticker ?? id;
  const S = p?.scorecard, F = S?.forecast;
  const pick = (id: string) => ({ className: "pick", onClick: () => metas[id] && setFocus("A", { market: id }) });
  return (
    <>
      <Bar right={<button className="btn" title="Ctrl+Shift+C" onClick={() => void attempt(api("/cancel_all", {}))}>CANCEL ALL</button>}>
        <span className="seg">{(["POSITIONS", "ORDERS", "FILLS", "SETTLED", "EQUITY", "SCORECARD"] as Tab[]).map((t) => <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}{t === "POSITIONS" ? ` ${a.positions.length}` : t === "ORDERS" ? ` ${a.orders.length}` : ""}</button>)}</span>
      </Bar>
      <div className="kv">
        <div><small>EQUITY (MOCK)</small><b className="hi">{usd(a.equity)}</b></div><div><small>CASH</small><b>{usd(a.cash)}</b></div>
        <div><small>UNREALIZED</small><b className={tone(a.unrealized, 0.005)}>{usd(a.unrealized)}</b></div><div><small>REALIZED</small><b className={tone(a.realized, 0.005)}>{usd(a.realized)}</b></div>
        <div><small>AT RISK</small><b>{pct(a.gross / a.equity)}%</b></div><div><small>DRAWDOWN</small><b>{pct(a.drawdown)}%</b></div>
      </div>
      <div className="scroll">
        {tab === "POSITIONS" && (a.positions.length ? <table><thead><tr><th>MARKET</th><th className="r">SHARES</th><th className="r">AVG</th><th className="r">BID</th><th className="r">VALUE</th><th className="r">P&L</th></tr></thead>
          <tbody>{a.positions.map((x) => <tr key={x.market_id + x.side} {...pick(x.market_id)}><td title={x.question}><span className={x.side === "YES" ? "up" : "down"}>{x.side}</span> <span className="cy">{x.ticker}</span></td><td className="r">{x.shares.toFixed(1)}</td><td className="r">{pct(x.avg)}</td><td className="r">{pct(x.mark)}</td><td className="r">{usd(x.value)}</td><td className={`r ${tone(x.unrealized)}`}>{usd(x.unrealized)}</td></tr>)}</tbody></table>
          : <Empty>No positions. Buy from the EXEC ticket, or solve a basket in ALLOC.</Empty>)}
        {tab === "ORDERS" && (a.orders.length ? <table><thead><tr><th>MARKET</th><th>TYPE</th><th className="r">LIMIT</th><th className="r">SIZE</th><th /></tr></thead>
          <tbody>{a.orders.map((o) => <tr key={o.order_id}><td><span className={o.action === "BUY" ? "up" : "down"}>{o.action} {o.side}</span> <span className="cy">{name(o.market_id)}</span></td><td>{o.post_only ? "POST" : o.tif}</td><td className="r">{pct(o.limit)}</td><td className="r">{o.action === "BUY" ? usd(o.dollars - o.filled) : (o.shares - o.filled).toFixed(1)}</td><td className="r"><button onClick={() => void attempt(api(`/orders/${o.order_id}`, undefined, "DELETE"))}>CANCEL</button></td></tr>)}</tbody></table>
          : <Empty>No open orders.</Empty>)}
        {!live && !p && <Empty>Loading.</Empty>}
        {tab === "FILLS" && p && (p.fills.length ? <table><thead><tr><th>TIME</th><th>MARKET</th><th className="r">SHARES</th><th className="r">PRICE</th><th className="r">FEE</th></tr></thead>
          <tbody>{[...p.fills].reverse().map((f, i) => <tr key={i}><td className="dim">{utc(f.ts)}</td><td><span className={f.action === "BUY" ? "up" : "down"}>{f.action} {f.side}</span> <span className="cy">{name(f.market_id)}</span></td><td className="r">{f.shares.toFixed(1)}</td><td className="r">{pct(f.price, 2)}</td><td className="r dim">{f.liquidity === "maker" ? "maker" : usd(f.fee)}</td></tr>)}</tbody></table> : <Empty>No fills yet.</Empty>)}
        {tab === "SETTLED" && p && (p.closed.length ? <table><thead><tr><th>TIME</th><th>MARKET</th><th>HOW</th><th className="r">COST</th><th className="r">GOT</th><th className="r">P&L</th></tr></thead>
          <tbody>{[...p.closed].reverse().map((c, i) => <tr key={i}><td className="dim">{utc(c.ts)}</td><td>{c.side} <span className="cy">{name(c.market_id)}</span></td><td>{c.how}</td><td className="r">{usd(c.cost)}</td><td className="r">{usd(c.proceeds)}</td><td className={`r ${tone(c.pnl)}`}>{usd(c.pnl)}</td></tr>)}</tbody></table> : <Empty>Nothing has settled yet.</Empty>)}
        {tab === "EQUITY" && p && <Equity data={p.equity} />}
        {tab === "SCORECARD" && S && (
          <>
            <table><tbody>
              <tr><td>Sharpe / Sortino <span className="dim">annualised, unreliable on short runs</span></td><td className="r">{S.account.sharpe.toFixed(2)} / {S.account.sortino.toFixed(2)}</td></tr>
              <tr><td>Max drawdown</td><td className="r">{pct(S.account.max_drawdown)}%</td></tr>
              <tr><td>Win rate · trades · turnover</td><td className="r">{pct(S.account.win_rate, 0)}% · {S.account.trades} · ${compact(S.account.turnover)}</td></tr>
              {Object.entries(S.account.by_category).map(([k, v]) => <tr key={k}><td className="dim">{k}</td><td className="r"><span className={tone(v.pnl)}>{usd(v.pnl)}</span> · {pct(v.win_rate, 0)}% of {v.n}</td></tr>)}
            </tbody></table>
            {!F ? <Empty>Forecast scores appear once a few markets have settled.</Empty> : (
              <>
                <table><thead><tr><th>FORECAST QUALITY · {F.events} events</th><th className="r">MODEL</th><th className="r">MARKET</th></tr></thead><tbody>
                  <tr><td>Brier <span className="dim">lower is better</span></td><td className="r cy">{F.brier_model.toFixed(4)}</td><td className="r">{F.brier_market.toFixed(4)}</td></tr>
                  <tr><td>Log loss</td><td className="r cy">{F.log_loss_model.toFixed(4)}</td><td className="r">{F.log_loss_market.toFixed(4)}</td></tr>
                  <tr><td>Calibration error</td><td className="r cy">{F.ece_model.toFixed(3)}</td><td className="r">{F.ece_market.toFixed(3)}</td></tr>
                  <tr><td>Brier gain, 95% interval ×10⁴</td><td className="r" colSpan={2}>{signed(1e4 * F.brier_gain_ci[0])} to {signed(1e4 * F.brier_gain_ci[1])}</td></tr>
                </tbody></table>
                <div className="h">CALIBRATION · forecast % (across) against how often it happened</div><Calibration rows={S.calibration} />
              </>)}
            {S.graduation && <><div className="h">CHECKS BEFORE LIVE TRADING IS EVEN DISCUSSED</div>
              {Object.values(S.graduation.checks).map((c) => <div key={c.label} className="note"><span className={c.pass ? "up" : "down"}>{c.pass ? "✓ PASS" : "✗ NOT YET"}</span> {c.label}</div>)}
              {S.graduation.note && <div className="note warn">{S.graduation.note}</div>}</>}
          </>)}
      </div>
    </>
  );
}
