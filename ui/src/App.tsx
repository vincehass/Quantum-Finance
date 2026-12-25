import { type DockviewApi, DockviewReact, type DockviewReadyEvent, type IDockviewPanelProps, themeAbyss } from "dockview-react";
import { type FunctionComponent, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { ACTIONS, FUNCS, parse, PRESETS, SOLVERS, suggest, targets } from "./command";
import { Alloc } from "./panels/Alloc";
import { Book } from "./panels/Book";
import { Cat } from "./panels/Cat";
import { Corr } from "./panels/Corr";
import { Exec } from "./panels/Exec";
import { Port } from "./panels/Port";
import { Qjepa } from "./panels/Qjepa";
import { Scan } from "./panels/Scan";
import { attempt, useStore } from "./store";
import { usd, utc } from "./ui";

const wrap = (C: FunctionComponent): FunctionComponent<IDockviewPanelProps> => () => <div className="panel"><C /></div>;
const components = {
  SCAN: wrap(Scan), BOOK: wrap(Book), QJEPA: wrap(Qjepa), CORR: wrap(Corr), ALLOC: wrap(Alloc), CAT: wrap(Cat),
  EXEC: wrap(Exec), PORT: wrap(Port),
};
type Dir = "right" | "below" | "within";
/** Each preset is a list of [panel, placed relative to, direction, initial size]. */
const LAYOUTS: Record<string, [string, string?, Dir?, number?][]> = {
  DEFAULT: [["SCAN"], ["QJEPA", "SCAN", "right"], ["BOOK", "SCAN", "below"], ["CORR", "QJEPA", "below"], ["EXEC", "BOOK", "right", 340],
    ["ALLOC", "CORR", "within"], ["PORT", "CORR", "within"], ["CAT", "EXEC", "within"]],
  "SPORTS-LIVE": [["SCAN"], ["BOOK", "SCAN", "right"], ["CAT", "SCAN", "below"], ["EXEC", "BOOK", "below"], ["QJEPA", "CAT", "right"]],
  "POLITICS-CLUSTER": [["CORR"], ["QJEPA", "CORR", "right"], ["SCAN", "CORR", "below"], ["CAT", "QJEPA", "below"]],
  "QUANT-LAB": [["QJEPA"], ["CORR", "QJEPA", "right"], ["SCAN", "QJEPA", "below"], ["ALLOC", "CORR", "below"]],
  EXECUTION: [["BOOK"], ["EXEC", "BOOK", "right"], ["PORT", "BOOK", "below"], ["ALLOC", "EXEC", "below"]],
};
const FRONT: Record<string, string[]> = { DEFAULT: ["CORR", "EXEC"] };

function layout(dock: DockviewApi, name: string) {
  dock.clear();
  for (const [id, ref, direction, initialWidth] of LAYOUTS[name]) {
    dock.addPanel({ id, component: id, title: id, initialWidth, position: ref ? { referencePanel: ref, direction: direction! } : undefined });
  }
  for (const id of FRONT[name] ?? []) dock.getPanel(id)?.api.setActive();
}

function open(dock: DockviewApi, id: string) {
  const p = dock.getPanel(id);
  if (p) p.api.setActive();
  else dock.addPanel({ id, component: id, title: id });
}

function CommandBar({ run }: { run: (line: string) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [line, setLine] = useState("");
  const [on, setOn] = useState(false);
  const [sel, setSel] = useState(-1);
  const past = useRef<string[]>([]);
  // Read once per keystroke: the list should not reshuffle under the cursor.
  const { clusters, metas } = useStore.getState();
  const items = on ? suggest(line, clusters, metas) : [];
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLElement && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName);
      if (((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "k") || (e.key === "/" && !typing)) {
        e.preventDefault(); input.current?.focus(); input.current?.select();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  const go = (text: string) => {
    if (!text.trim()) return;
    past.current.unshift(text); run(text); setLine(""); setSel(-1); input.current?.blur();
  };
  return (
    <div className="cmd">
      <span className="prompt">&gt;</span>
      <input ref={input} value={line} spellCheck={false} autoComplete="off" aria-label="Command"
        placeholder="TICKER FUNCTION, then Enter   ( / or Ctrl+K )"
        onFocus={() => setOn(true)} onBlur={() => window.setTimeout(() => setOn(false), 120)}
        onChange={(e) => { setLine(e.target.value.toUpperCase()); setSel(-1); }}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") { e.preventDefault(); setSel(Math.min(sel + 1, items.length - 1)); }
          else if (e.key === "ArrowUp") { e.preventDefault(); if (sel <= 0 && !line) setLine(past.current[0] ?? ""); else setSel(Math.max(sel - 1, -1)); }
          else if (e.key === "Tab" && items.length) { e.preventDefault(); setLine(items[Math.max(sel, 0)].label + " "); setSel(-1); }
          else if (e.key === "Enter" && !e.shiftKey) go(sel >= 0 ? items[sel].label : line);
          else if (e.key === "Escape") input.current?.blur();
        }} />
      <button className="go" onMouseDown={(e) => { e.preventDefault(); go(line); }}>GO</button>
      {items.length > 0 && (
        <ul className="menu">
          {items.map((x, i) => (
            <li key={x.label} className={i === sel ? "sel" : ""} onMouseDown={(e) => { e.preventDefault(); go(x.label); }}>
              <b>{x.label}</b><span>{x.detail}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Footer() {
  const { ws, rtt, status: s } = useStore();
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t); }, []);
  const ok = ws === "open" && s?.connected;
  return (
    <footer>
      <span className={ok ? "up" : "down"}>● {ws === "open" ? (s?.connected ? "FEED UP" : "FEED DOWN") : "GATEWAY DOWN"}</span>
      <span>{s?.feed.toUpperCase()}</span>
      <span>UI {rtt == null ? "—" : `${rtt.toFixed(0)}ms`}</span>
      <span>FEED LAG {s?.latency_ms == null ? "—" : `${s.latency_ms.toFixed(0)}ms`}</span>
      <span className={s?.dropped ? "warn" : ""}>DROPPED {s?.dropped ?? 0}</span>
      <span title="Poly-RateLimit-Warning. The SDK reports it on order responses only, and this build sends no orders to Polymarket."
        className={s?.rate_limit_warning ? "warn" : ""}>RATE LIMIT {s?.mode === "live" ? (s.rate_limit_warning ? "WARNING" : "OK") : "N/A"}</span>
      <span className="cy">{s?.model?.toUpperCase() ?? "NO MODEL"} · {s?.backend}{s?.infer_ms != null && ` · ${s.infer_ms}ms`}</span>
      <span>CUDA-Q {s?.cudaq ?? "not installed"}</span>
      {s?.note && <span className="warn clip">{s.note}</span>}
      <span className="grow" />
      {s?.mode === "replay" && <span>MARKET {utc(s.clock)}</span>}
      <span className="hi">{new Date(now).toISOString().slice(11, 19)} UTC</span>
    </footer>
  );
}

function Help({ close }: { close: () => void }) {
  const table = (o: Record<string, string>) => Object.entries(o).map(([k, v]) => <tr key={k}><td className="am">{k}</td><td>{v}</td></tr>);
  return (
    <div className="modal" onClick={close}>
      <div className="sheet" onClick={(e) => e.stopPropagation()}>
        <h2>COMMANDS</h2>
        <p>Type an event or market, then a function: <b>FED QJEPA</b>, <b>SENATE CORR</b>, <b>SCAN SPORTS</b>, <b>ALLOC QCHOP</b>.</p>
        <table><tbody>{table(FUNCS)}</tbody></table>
        <h2>LAYOUTS AND ACTIONS</h2>
        <table><tbody>{table(PRESETS)}{table(ACTIONS)}</tbody></table>
        <h2>KEYS</h2>
        <table><tbody>{table({ "/ or Ctrl+K": "Command bar", "Shift+Enter": "Maximise the active panel", "Ctrl+Shift+X": "Kill switch",
          "Ctrl+Shift+C": "Cancel all orders", "?": "This page", Esc: "Close" })}</tbody></table>
        <button className="btn" onClick={close}>CLOSE</button>
      </div>
    </div>
  );
}

export function App() {
  const dock = useRef<DockviewApi | null>(null);
  const [preset, setPreset] = useState("DEFAULT");
  const [help, setHelp] = useState(false);
  const s = useStore((x) => x.status);
  const account = useStore((x) => x.account);
  const toast = useStore((x) => x.toast);
  const say = useStore((x) => x.say);

  const kill = async () => { if (await attempt(api("/kill", {}))) say("Kill switch on. Orders cancelled, new buys blocked.", true); };
  const cancelAll = async () => {
    const r = await attempt(api<{ cancelled: number }>("/cancel_all", {}));
    if (r) say(`Cancelled ${r.cancelled} open orders.`);
  };
  const setting = (b: object) => attempt(api("/settings", b));
  const show = (name: string) => { if (dock.current) { layout(dock.current, name); setPreset(name); } };

  const run = (raw: string) => {
    const line = raw.trim().toUpperCase().replace(/\s+GO$/, "");
    const st = useStore.getState();
    if (line in PRESETS) return show(line);
    if (line === "HELP") return setHelp(true);
    if (line === "KILL") return void kill();
    if (line === "CANCEL ALL") return void cancelAll();
    if (line === "REARM") return void attempt(api("/rearm", {}));
    if (line === "AUTO ON" || line === "AUTO OFF") return void setting({ auto: line === "AUTO ON" });
    if (line === "PAUSE" || line === "PLAY") return void setting({ paused: line === "PAUSE" });
    const { func, arg } = parse(line);
    if (func === "SCAN") useStore.setState({ scanFilter: arg === "ALL" ? "" : arg });
    else if (func === "ALLOC" && SOLVERS.includes(arg)) useStore.setState({ solver: arg.toLowerCase() });
    else if (arg) {
      const hit = targets(arg, st.clusters, st.metas)[0];
      if (!hit) return say(`Nothing matches "${arg}".`, true);
      const g = (func && st.links[func]) || "A";
      st.setFocus(g, { cluster: hit.cluster, market: hit.market });
      if (hit.s < 60) say(`No exact match for ${arg}. Showing ${hit.label}.`);
    } else if (!func) return say(`Unknown command "${line}". Type HELP.`, true);
    if (dock.current) open(dock.current, func ?? "QJEPA");
  };

  const act = useRef({ kill, cancelAll });
  act.current = { kill, cancelAll };
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLElement && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName);
      const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
      if (mod && e.shiftKey && k === "x") { e.preventDefault(); void act.current.kill(); }
      else if (mod && e.shiftKey && k === "c") { e.preventDefault(); void act.current.cancelAll(); }
      else if (e.shiftKey && e.key === "Enter") {
        e.preventDefault();
        const d = dock.current;
        if (d?.hasMaximizedGroup()) d.exitMaximizedGroup(); else d?.activePanel?.api.maximize();
      } else if (e.key === "?" && !typing) setHelp(true);
      else if (e.key === "Escape") setHelp(false);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  return (
    <div className="app">
      <header>
        <b className="logo">QPM</b>
        <span className="badge">[MOCK / PAPER DEMO]</span>
        <button className="live" title="Live trading is not built. It needs reviewed mock results and your approval first."
          aria-disabled="true" onClick={() => void attempt(api("/live", {}))}>[LIVE POLYGON — CREDENTIALS NOT CONFIGURED]</button>
        <CommandBar run={run} />
        <select value={preset} aria-label="Layout" onChange={(e) => show(e.target.value)}>
          {Object.keys(PRESETS).map((p) => <option key={p}>{p}</option>)}
        </select>
        <button className={`btn ${s?.auto ? "on" : ""}`} title="Let the model place mock orders on its own" onClick={() => void setting({ auto: !s?.auto })}>AUTO {s?.auto ? "ON" : "OFF"}</button>
        {account && <span className="eq">EQ <b>{usd(account.equity)}</b></span>}
        {account?.killed
          ? <button className="btn kill on" onClick={() => void attempt(api("/rearm", {}))}>RE-ARM</button>
          : <button className="btn kill" title="Ctrl+Shift+X" onClick={() => void kill()}>KILL</button>}
        <button className="btn" onClick={() => setHelp(true)}>?</button>
      </header>
      {s?.mode === "replay" && <div className="strip">SYNTHETIC REPLAY. Prices are simulated, not real Polymarket markets{s.regime === "null" ? " (control run with no edge to find)" : ""}.</div>}
      {s?.mode === "live" && s.trust === 0 && <div className="strip">LIVE PUBLIC PRICES, MOCK MONEY. This model was not calibrated on real markets, so it forecasts but does not trade.</div>}
      {account?.breaker && <div className="strip red">RISK BREAKER: {account.breaker}. New buys are blocked.</div>}
      <main>
        <DockviewReact components={components} theme={themeAbyss} disableFloatingGroups
          onReady={(e: DockviewReadyEvent) => { dock.current = e.api; layout(e.api, "DEFAULT"); }} />
      </main>
      <Footer />
      {toast && <div role="status" className={`toast ${toast.bad ? "bad" : ""}`}>{toast.text}</div>}
      {help && <Help close={() => setHelp(false)} />}
    </div>
  );
}
