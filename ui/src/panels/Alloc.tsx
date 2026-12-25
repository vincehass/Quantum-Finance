import { useState } from "react";
import { api } from "../api";
import { SOLVERS } from "../command";
import { attempt, useStore } from "../store";
import type { AllocResult } from "../types";
import { Bar, Empty, pct, signed, usd } from "../ui";

const ABOUT: Record<string, string> = {
  qchop: "Q-CHOP: starts from an all-cash portfolio and rotates to the best one while staying inside the constraints.",
  qaoa: "QAOA: 3 layers, sampled on CUDA-Q.", exact: "Checks every combination. This is the reference answer.",
  greedy: "Classical one-change-at-a-time search.", random: "Best of 1,000 random draws. A quantum method has to beat this.",
  qsw: "Quantum stochastic walk: spreads the same capital as the exact answer by return, risk and correlation.",
};

export function Alloc() {
  const { solver, metas, account, status, say } = useStore();
  const [risk, setRisk] = useState(2);
  const [ticket, setTicket] = useState(0.01);
  const [cap, setCap] = useState(0.08);
  const [raw, setRaw] = useState(false);
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<AllocResult | null>(null);
  const solve = async () => {
    setBusy(true);
    const r = await attempt(api<AllocResult>("/alloc", { solver, risk_aversion: risk, ticket_fraction: ticket, max_market_fraction: cap, trust: raw ? 1 : null }));
    if (r) setRes(r);
    setBusy(false);
  };
  const send = async () => {
    if (!res) return;
    const orders = res.orders.map(({ market_id, side, action, kind, tif, dollars, shares, limit }) => ({ market_id, side, action, kind, tif, dollars, shares, limit, tag: "model" }));
    const r = await attempt(api<{ orders: { status: string }[] }>("/basket", orders));
    if (r) { say(`Mock basket sent: ${r.orders.filter((o) => o.status !== "rejected").length} of ${r.orders.length} accepted.`); setRes(null); }
  };
  const slide = (label: string, v: number, set: (x: number) => void, min: number, max: number, step: number, show: string, tip: string) => (
    <><label title={tip}>{label}</label><span style={{ display: "flex", gap: 8, alignItems: "center" }}><input type="range" aria-label={label} min={min} max={max} step={step} value={v} onChange={(e) => set(+e.target.value)} /><span className="val" style={{ width: 150, textAlign: "right" }}>{show}</span></span></>
  );
  const held = (id: string, side: string) => account?.positions.find((p) => p.market_id === id && p.side === side)?.cost ?? 0;
  const info = res?.solution?.info;
  return (
    <>
      <Bar panel="ALLOC" right={<button className="btn go2" disabled={busy} onClick={() => void solve()}>{busy ? "SOLVING…" : "SOLVE"}</button>}>
        <span className="seg">{SOLVERS.map((s) => <button key={s} className={solver === s.toLowerCase() ? "on" : ""} onClick={() => useStore.setState({ solver: s.toLowerCase() })}>{s}</button>)}</span>
      </Bar>
      <div className="scroll">
        <div className="note">{ABOUT[solver]}</div>
        <div className="form">
          <label>Bankroll</label><span className="val">{account ? usd(account.equity) : "—"} mock</span>
          {slide("Risk aversion", risk, setRisk, 0.5, 10, 0.5, `${risk.toFixed(1)}${risk === 1 ? " full Kelly" : risk === 2 ? " half Kelly" : ""}`, "1 = full Kelly, 2 = half Kelly. Higher is safer.")}
          {slide("Ticket", ticket, setTicket, 0.002, 0.03, 0.001, `${pct(ticket)}%`, "One unit of size, as a share of equity. Each pick gets 0, 1, 2 or 4 tickets.")}
          {slide("Market cap", cap, setCap, 0.01, 0.25, 0.01, `${pct(cap, 0)}%`, "Most equity allowed in one market. Also applies to manual orders.")}
          <label>Edge trust</label>
          <span className="seg"><button className={raw ? "" : "on"} onClick={() => setRaw(false)}>CALIBRATED {status?.trust.toFixed(2)}</button><button className={raw ? "on" : ""} onClick={() => setRaw(true)}>RAW MODEL 1.00</button></span>
        </div>
        {raw && <div className="note warn">Raw mode takes the model's full predicted move at face value. Held-out tests say most of it is noise. Use it to explore, not to judge the model.</div>}
        {!res && <Empty>Press SOLVE to turn the current forecasts into a mock basket.</Empty>}
        {res && !res.rows.length && <Empty>Stay in cash. No market has an edge left after spread, fees and calibration.</Empty>}
        {res && res.rows.length > 0 && (
          <>
            <table>
              <thead><tr><th>PICK</th><th className="r">COST</th><th className="r">FAIR</th><th className="r">EDGE</th><th className="r">NOW $</th><th className="r">ADD $</th><th className="r">WALK</th></tr></thead>
              <tbody>{res.rows.map((r) => {
                const o = res.orders.find((x) => x.market_id === r.market_id && x.side === r.side);
                return <tr key={r.market_id + r.side}><td><span className={r.side === "YES" ? "up" : "down"}>{r.side}</span> <span className="cy">{metas[r.market_id]?.ticker}</span></td>
                  <td className="r">{pct(r.cost)}</td><td className="r">{pct(r.fair)}</td><td className="r up">{signed(100 * r.edge)}</td>
                  <td className="r">{held(r.market_id, r.side).toFixed(0)}</td><td className="r hi">{o ? `+${o.dollars.toFixed(0)}` : "0"}</td><td className="r dim" title="Weight from the quantum stochastic walk">{pct(r.qsw_weight, 0)}%</td></tr>;
              })}</tbody>
            </table>
            {res.solution && <div className="note">{res.solution.method.toUpperCase()} on {res.solution.bits.length} qubits in {res.solution.ms.toFixed(0)} ms · objective {res.solution.objective.toFixed(4)}
              {info?.p_good != null && ` · ${pct(+info.p_good, 0)}% of shots within 10% of the best portfolio (uniform guessing ${pct(+info.p_good_uniform)}%)`}</div>}
            <div style={{ padding: 8 }}><button className="btn go2" disabled={!res.orders.length} onClick={() => void send()}>STAGE MOCK REBALANCE BASKET ({res.orders.length})</button></div>
          </>
        )}
      </div>
    </>
  );
}
