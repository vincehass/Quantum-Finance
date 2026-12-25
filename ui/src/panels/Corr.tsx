import { useState } from "react";
import { api } from "../api";
import { useStore } from "../store";
import type { Forecast, WhatIf } from "../types";
import { Bar, Empty, pct, short, signed, tone, useFetch, useLink } from "../ui";
import { diverging, Heat } from "./Heat";

type Mode = "excess" | "joint" | "corr";
const MODES: Record<Mode, [string, string]> = {
  excess: ["JOINT − INDEP", "P(A and B) minus P(A)·P(B), in points. Cyan: the two happen together more often than independent odds imply."],
  joint: ["P(A,B)", "Chance that both resolve YES, in percent"],
  corr: ["SCENARIO ρ", "Correlation of the sampled price scenarios"],
};

export function Corr() {
  const { group, cluster, market } = useLink("CORR");
  const stamp = useStore((s) => s.stamp[cluster] ?? 0);
  const model = useStore((s) => s.status?.model);
  const metas = useStore((s) => s.metas);
  const setFocus = useStore((s) => s.setFocus);
  const [mode, setMode] = useState<Mode>("excess");
  const [cond, setCond] = useState<{ market: string; dir: "up" | "down" } | null>(null);
  const key = cluster && stamp ? `${cluster}:${stamp}:${model}` : "";
  const { data: f, error } = useFetch(() => api<Forecast>(`/forecast/${cluster}`), key);
  const active = cond && f?.markets.includes(cond.market) ? cond : null;
  const { data: w } = useFetch(() => api<WhatIf>("/whatif", { cluster_id: f!.cluster_id, market: active!.market, direction: active!.dir }),
    active && key ? `${key}:${active.market}:${active.dir}` : "");
  const head = (
    <Bar panel="CORR" right={<span className="seg">{(Object.keys(MODES) as Mode[]).map((x) => <button key={x} className={mode === x ? "on" : ""} onClick={() => setMode(x)}>{MODES[x][0]}</button>)}</span>}>
      <b className="cy">{cluster}</b>
    </Bar>
  );
  if (!f) return <>{head}<Empty>{error || "Waiting for the first forecast of this event."}</Empty></>;
  const cut = active && w?.enough ? w : null;
  const j = cut ?? f.joint;
  const names = f.markets.map((id) => short(metas[id]?.ticker ?? id));
  const val = (a: number, b: number) => (mode === "corr" ? j.corr[a][b] : mode === "joint" ? j.joint[a][b] : j.joint[a][b] - j.independent[a][b]);
  const grid = f.markets.map((_, a) => f.markets.map((_, b) => val(a, b)));
  return (
    <>
      {head}
      <div className="scroll">
        <div className="note">{MODES[mode][1]}{cut ? ` Conditioned on ${short(metas[cut.market]?.ticker ?? "")} ${cut.direction}.` : ""}</div>
        <Heat values={grid} labels={names} long={f.markets.map((id) => metas[id]?.question ?? id)}
          fmt={(v) => (mode === "corr" ? signed(v, 2) : mode === "joint" ? pct(v) : signed(100 * v))}
          color={(v) => (mode === "joint" ? `rgb(${30 - 20 * v},${36 + 114 * v},${46 + 138 * v})` : diverging(v, mode === "corr" ? 0.8 : 0.15))}
          onPick={(a) => setFocus(group, { market: f.markets[a] })}
          tip={(a, b) => a === b ? `${names[a]}\nP(YES) ${pct(j.p[a])}%` :
            `${names[a]} and ${names[b]}\nP both YES      ${pct(j.joint[a][b])}%\nif independent  ${pct(j.independent[a][b])}%\nP(${names[a]} | ${names[b]})  ${pct(j.joint[a][b] / Math.max(j.p[b], 1e-6))}%`} />
        <div className="h">WHAT IF…</div>
        <table>
          <thead><tr><th>MARKET</th><th>ASSUME</th><th className="r">FAIR NOW</th><th className="r">FAIR THEN</th><th className="r">MOVE ¢</th></tr></thead>
          <tbody>{f.markets.map((id, i) => {
            const d = cut ? cut.after[i] - cut.before[i] : 0;
            return (
              <tr key={id} style={{ background: id === market ? "#1c2430" : undefined }}>
                <td className="cy" title={metas[id]?.question}>{names[i]}</td>
                <td><span className="seg">{(["up", "down"] as const).map((dir) => {
                  const on = active?.market === id && active.dir === dir;
                  return <button key={dir} className={on ? "on" : ""} onClick={() => setCond(on ? null : { market: id, dir })}>{dir === "up" ? "▲ UP" : "▼ DOWN"}</button>;
                })}</span></td>
                <td className="r">{pct(f.rows[i].fair)}</td><td className="r hi">{cut ? pct(cut.after[i]) : "—"}</td>
                <td className={`r ${tone(d, 0.002)}`}>{cut ? `${signed(100 * d)} ±${pct(2 * cut.se[i])}` : "—"}</td>
              </tr>);
          })}</tbody>
        </table>
        <div className="note">{active ? (w ? (w.enough ? `Averaged over ${w.n} of ${f.K} sampled scenarios, ±2 standard errors. ` : `Only ${w.n} scenarios match, too few to use. `) : "Calculating. ") : "Pick a move to see how the linked markets shift. "}
          This is association in the model, not cause and effect.</div>
        {cut && <div style={{ padding: "2px 6px 8px" }}><button className="btn" onClick={() => {
          const i = f.markets.map((_, k) => k).filter((k) => f.markets[k] !== cut.market).sort((a, b) => Math.abs(cut.after[b] - cut.before[b]) - Math.abs(cut.after[a] - cut.before[a]))[0];
          setFocus(group, { market: f.markets[i] });
        }}>FOLLOW THE BIGGEST MOVER</button></div>}
      </div>
    </>
  );
}
