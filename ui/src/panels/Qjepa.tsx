import { type AutoscaleInfo, createChart, createSeriesMarkers, type IChartApi, type LineData, LineSeries, LineStyle, type Time } from "lightweight-charts";
import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { useStore } from "../store";
import type { Forecast } from "../types";
import { Bar, Empty, pct, short, signed, tone, useFetch, useLink } from "../ui";
import { diverging, Heat } from "./Heat";

interface Shown { samples: boolean; base: boolean; branch: number | null }

function Chart({ f, base, m, show }: { f: Forecast; base: Forecast | null; m: number; show: Shown }) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!el.current) return;
    const chart: IChartApi = createChart(el.current, {
      autoSize: true,
      layout: { background: { color: "#12161C" }, textColor: "#8A94A3", fontFamily: "JetBrains Mono", fontSize: 10, attributionLogo: false },
      grid: { vertLines: { color: "#1A2029" }, horzLines: { color: "#1A2029" } },
      rightPriceScale: { borderColor: "#232A35" }, timeScale: { borderColor: "#232A35", timeVisible: true, secondsVisible: false },
      crosshair: { vertLine: { color: "#8A94A3" }, horzLine: { color: "#8A94A3" } },
    });
    const flat = (r: () => AutoscaleInfo | null) => {        // at least a 6-cent range, so noise does not fill the panel
      const i = r();
      if (!i?.priceRange) return i;
      const { minValue: a, maxValue: b } = i.priceRange, pad = Math.max(0, 6 - (b - a)) / 2;
      return { ...i, priceRange: { minValue: Math.max(0, a - pad), maxValue: Math.min(100, b + pad) } };
    };
    const add = (data: LineData[], color: string, width: 1 | 2, style = LineStyle.Solid, title = "") => {
      const s = chart.addSeries(LineSeries, { color, lineWidth: width, lineStyle: style, title, priceLineVisible: false, lastValueVisible: title !== "",
        crosshairMarkerVisible: title !== "", autoscaleInfoProvider: flat, priceFormat: { type: "custom", minMove: 0.1, formatter: (v: number) => (v < 0 || v > 100 ? "" : v.toFixed(1)) } });
      s.setData(data);
      return s;
    };
    const now = f.ts, dt = f.bar_seconds;
    const fut = (p: number[], start: number): LineData[] => [{ time: now as Time, value: 100 * start }, ...p.map((v, i) => ({ time: (now + (i + 1) * dt) as Time, value: 100 * v }))];
    if (show.samples) for (const s of f.samples) add(fut(s[m], f.mid[m]), "rgba(0,212,255,0.16)", 1);
    if (show.base && base) {
      add(fut(base.p10[m], base.mid[m]), "#8A94A3", 1, LineStyle.Dashed); add(fut(base.p90[m], base.mid[m]), "#8A94A3", 1, LineStyle.Dashed);
      add(fut(base.p50[m], base.mid[m]), "#8A94A3", 2, LineStyle.Dashed, "BASE");
    }
    add(fut(f.p10[m], f.mid[m]), "#00D4FF", 1, LineStyle.Dotted, "P10"); add(fut(f.p90[m], f.mid[m]), "#00D4FF", 1, LineStyle.Dotted, "P90");
    add(fut(f.p50[m], f.mid[m]), "#00D4FF", 2, LineStyle.Solid, "P50");
    if (show.branch != null && f.branches[show.branch]) add(fut(f.branches[show.branch].path[m], f.mid[m]), "#FF9900", 2, LineStyle.Solid, "BRANCH");
    const hist = add(f.history.ts.map((t, i) => ({ time: t as Time, value: 100 * f.history.mid[i][m] })), "#FFFFFF", 2);
    const seen = new Set(f.history.ts);
    createSeriesMarkers(hist, f.catalysts.map((c) => Math.round(c)).filter((c) => seen.has(c)).map((c) => ({ time: c as Time, position: "aboveBar" as const, color: "#FF9900", shape: "arrowDown" as const, text: "catalyst" })));
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [f, base, m, show]);
  return <div ref={el} style={{ flex: 1, minHeight: 0 }} />;
}

export function Qjepa() {
  const { group, cluster, market } = useLink("QJEPA");
  const stamp = useStore((s) => s.stamp[cluster] ?? 0);
  const status = useStore((s) => s.status);
  const metas = useStore((s) => s.metas);
  const setFocus = useStore((s) => s.setFocus);
  const now = useStore((s) => s.quotes[market]?.mid);
  const [show, setShow] = useState<Shown>({ samples: true, base: false, branch: null });
  const [latent, setLatent] = useState(true);
  const [other, setOther] = useState("");
  const models = status?.models ?? [];
  const base = other || models.find((x) => x.startsWith("mixture")) || models.find((x) => x !== status?.model) || "";
  const key = cluster && stamp ? `${cluster}:${stamp}:${status?.model}` : "";
  const { data: f, error } = useFetch(() => api<Forecast>(`/forecast/${cluster}`), key);
  const { data: b } = useFetch(() => api<Forecast>(`/forecast/${cluster}?model=${base}`), show.base && base && key ? `${key}:${base}` : "");
  const head = (
    <Bar panel="QJEPA" right={<>
      <span className="seg">
        <button className={show.samples ? "on" : ""} onClick={() => setShow({ ...show, samples: !show.samples })}>PATHS</button>
        <button className={show.base ? "on" : ""} disabled={!base} onClick={() => setShow({ ...show, base: !show.base })}>BASELINE</button>
        <button className={latent ? "on" : ""} onClick={() => setLatent(!latent)}>LATENT</button>
      </span>
      {show.base && <select value={base} aria-label="Baseline model" onChange={(e) => setOther(e.target.value)}>{models.filter((x) => x !== status?.model).map((x) => <option key={x}>{x}</option>)}</select>}
    </>}>
      <b className="cy">{metas[market]?.ticker ?? cluster}</b><span className="dim">{status?.model?.toUpperCase()}{f ? ` · K=${f.K}` : ""}</span>
    </Bar>
  );
  if (!f) return <>{head}<Empty>{error || "Waiting for the first forecast of this event."}</Empty></>;
  const m = Math.max(f.markets.indexOf(market), 0);
  const L = f.latent, bits = L ? L.z.length / f.markets.length : 3;
  const r = f.rows[m];
  const moved = now != null && f.markets[m] === market ? now - f.mid[m] : 0;
  return (
    <>
      {head}
      <div className="bar">
        <span className="seg">{f.markets.map((id, i) => <button key={id} className={i === m ? "on" : ""} onClick={() => setFocus(group, { market: id })}>{short(metas[id]?.ticker ?? id).slice(0, 12)}</button>)}</span>
        <span title="Price at the last closed bar, where this forecast starts">BAR MID <b className="hi">{pct(f.mid[m])}</b></span><span>FAIR <b className="cy">{pct(r.fair)}</b></span>
        {Math.abs(moved) >= 0.02 && <span className="am" title="The market has moved since this forecast. The next closed bar refreshes it.">MOVED {moved > 0 ? "+" : ""}{pct(moved)}¢ SINCE</span>}
        <span title="The model's own mean before shrinking">RAW {pct(r.raw)}</span><span>P(UP) {pct(r.p_up, 0)}%</span>
        <span className="dim" title="Lower bound on how much of the predicted move came true on held-out events. 0 means do not trade on it.">TRUST {f.shrink.toFixed(2)}</span>
      </div>
      <div className="cols">
        <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
          <Chart f={f} base={show.base ? b : null} m={m} show={show} />
          <div className="note">White: market. Cyan: model median, with P10 and P90 dotted.{show.base && " Grey dashed: baseline."}{show.branch != null && " Amber: selected branch."}</div>
        </div>
        {latent && (
          <div className="side" style={{ width: 250 }}>
            <div className="h">SCENARIO BRANCHES</div>
            <table><thead><tr>{f.markets.map((id) => <th key={id} className="r" style={{ padding: "0 4px" }}>{short(metas[id]?.ticker ?? id).slice(0, 5)}</th>)}<th className="r">PROB</th></tr></thead>
              <tbody>{f.branches.map((x, i) => <tr key={i} className="pick" style={{ background: show.branch === i ? "#2a1c00" : undefined }} onClick={() => setShow({ ...show, branch: show.branch === i ? null : i })}>
                {x.signs.map((s, k) => <td key={k} className={`r ${s}`}>{s === "up" ? "▲" : "▼"}</td>)}<td className="r hi">{pct(x.prob, 0)}%</td></tr>)}</tbody></table>
            {!L ? <div className="note">This model has no binary latent register.</div> : (
              <>
                <div className="h">QUBIT CORRELATION ⟨ZᵢZⱼ⟩</div>
                <Heat values={L.zz} labels={L.z.map((_, i) => `${i % bits === 0 ? short(metas[f.markets[Math.floor(i / bits)]]?.ticker ?? "").slice(0, 2) : ""}`)} long={L.z.map((_, i) => `${short(metas[f.markets[Math.floor(i / bits)]]?.ticker ?? "")} bit ${i % bits}`)} fmt={(v) => signed(v, 2)} color={(v) => diverging(v, 0.8)} text={false} blocks={bits} />
                <div className="h">LOCAL CODE → PRICE MOVE, ¢</div>
                <table><thead><tr><th>CODE</th>{f.markets.map((id) => <th key={id} className="r" style={{ padding: "0 4px" }}>{short(metas[id]?.ticker ?? id).slice(0, 5)}</th>)}</tr></thead>
                  <tbody>{L.moves[0].map((_, c) => <tr key={c}><td className="dim">{c.toString(2).padStart(bits, "0")}</td>{L.moves.map((mv, k) => <td key={k} className={`r ${tone(mv[c] ?? 0, 0.002)}`} style={{ padding: "0 4px" }}>{mv[c] == null ? "·" : signed(100 * mv[c]!)}</td>)}</tr>)}</tbody></table>
                <div className="h">MOST SAMPLED JOINT CODES</div>
                {L.top.map((t) => <div key={t.code} className="note" style={{ display: "flex", justifyContent: "space-between" }}><span>{t.code.match(new RegExp(`.{${bits}}`, "g"))?.join(" ")}</span><span>{pct(t.p)}%</span></div>)}
              </>
            )}
          </div>
        )}
      </div>
    </>
  );
}
