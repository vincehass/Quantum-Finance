import { create } from "zustand";
import { api } from "./api";
import type { Account, Cluster, Ladder, LogRow, Meta, OpenOrder, Quote, Signal, Status, Trade } from "./types";

export type Group = "A" | "B" | "C";
export interface Focus { cluster: string; market: string }

interface State {
  ws: "connecting" | "open" | "closed";
  rtt: number | null;
  clusters: Record<string, Cluster>;
  metas: Record<string, Meta>;
  quotes: Record<string, Quote>;
  ladders: Record<string, Ladder>;
  trades: Trade[];
  signals: Record<string, Signal>;
  stamp: Record<string, number>;        // bumps when a cluster gets a new forecast
  status: Status | null;
  account: Account | null;
  log: LogRow[];
  focus: Record<Group, Focus>;
  links: Record<string, Group>;         // panel -> link group
  scanFilter: string;
  solver: string;
  staged: Partial<OpenOrder>[];
  toast: { text: string; bad: boolean } | null;
  setFocus: (g: Group, f: Partial<Focus>) => void;
  setLink: (panel: string, g: Group) => void;
  say: (text: string, bad?: boolean) => void;
}

let toastTimer = 0;
export const useStore = create<State>((set, get) => ({
  ws: "connecting", rtt: null, clusters: {}, metas: {}, quotes: {}, ladders: {}, trades: [], signals: {}, stamp: {},
  status: null, account: null, log: [],
  focus: { A: { cluster: "", market: "" }, B: { cluster: "", market: "" }, C: { cluster: "", market: "" } },
  links: {}, scanFilter: "", solver: "qchop", staged: [], toast: null,
  setFocus: (g, f) => {
    const cur = get().focus[g];
    const next = { ...cur, ...f };
    if (f.market && !f.cluster) next.cluster = get().metas[f.market]?.cluster_id ?? cur.cluster;
    if (f.cluster && !f.market) next.market = get().clusters[f.cluster]?.markets[0] ?? "";
    set({ focus: { ...get().focus, [g]: next } });
    watch();
  },
  setLink: (panel, g) => { set({ links: { ...get().links, [panel]: g } }); watch(); },
  say: (text, bad = false) => {
    set({ toast: { text, bad } });
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => set({ toast: null }), 6000);
  },
}));

/** Run an API call and put any failure on screen. */
export async function attempt<T>(p: Promise<T>): Promise<T | null> {
  try { return await p; } catch (e) { useStore.getState().say((e as Error).message, true); return null; }
}

// Ticks land in this plain object and reach React at most every 150 ms.
type RawQuote = [number | null, number | null, number, number | null, number, number | null, number, number];
const buf: { q: Record<string, RawQuote>; books: Record<string, Ladder>; trades: Trade[] } = { q: {}, books: {}, trades: [] };
const FLUSH_MS = 150;

function flush() {
  const ids = Object.keys(buf.q);
  if (!ids.length && !buf.trades.length && !Object.keys(buf.books).length) return;
  const s = useStore.getState();
  const quotes = { ...s.quotes };
  for (const id of ids) {
    const [mid, bid, bidSize, ask, askSize, last, imb] = buf.q[id];
    const old = quotes[id];
    const dir = old?.mid != null && mid != null ? Math.sign(mid - old.mid) : 0;
    quotes[id] = { mid, bid, bidSize, ask, askSize, last, imb, dir, n: (old?.n ?? 0) + (dir ? 1 : 0) };
  }
  useStore.setState({
    quotes,
    ladders: { ...s.ladders, ...buf.books },
    trades: buf.trades.length ? [...s.trades, ...buf.trades].slice(-600) : s.trades,
  });
  buf.q = {}; buf.books = {}; buf.trades = [];
}

let sock: WebSocket | null = null;
let retry = 500;
let sent = 0;

function watch() {
  const { focus } = useStore.getState();
  const markets = [...new Set(Object.values(focus).map((f) => f.market).filter(Boolean))];
  if (sock?.readyState === WebSocket.OPEN) sock.send(JSON.stringify({ op: "watch", markets }));
}

async function loadSignals() {
  const r = await api<{ rows: Signal[] }>("/signals").catch(() => null);
  if (r) useStore.setState({ signals: Object.fromEntries(r.rows.map((x) => [x.market_id, x])) });
}

function onCatalogue(m: { clusters: Cluster[]; metas: Meta[] }) {
  const s = useStore.getState();
  const clusters = Object.fromEntries(m.clusters.map((c) => [c.cluster_id, c]));
  // Metas of settled events stay, so the blotter can still name them.
  const metas = { ...s.metas, ...Object.fromEntries(m.metas.map((x) => [x.market_id, x])) };
  const live = new Set(m.metas.map((x) => x.market_id));
  const keep = <T,>(o: Record<string, T>) => Object.fromEntries(Object.entries(o).filter(([k]) => live.has(k)));
  const focus = { ...s.focus };
  // Live: the most traded event. Replay: one with time left, not one about to settle.
  const pick = [...m.clusters].filter((c) => c.forecastable).sort((a, b) => (a.source === "polymarket" ? 0 : b.end_ts - a.end_ts));
  const start = pick[pick[0]?.source === "polymarket" ? 0 : Math.min(2, pick.length - 1)] ?? m.clusters[0];
  for (const g of ["A", "B", "C"] as Group[]) {
    if (!clusters[focus[g].cluster] && start) focus[g] = { cluster: start.cluster_id, market: start.markets[0] };
  }
  useStore.setState({ clusters, metas, focus, quotes: keep(s.quotes), ladders: keep(s.ladders), signals: keep(s.signals) });
  watch();
}

export function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  sock = new WebSocket(`${proto}://${location.host}/ws`);
  useStore.setState({ ws: "connecting" });
  sock.onopen = () => { retry = 500; useStore.setState({ ws: "open" }); watch(); };
  sock.onclose = () => {
    useStore.setState({ ws: "closed" });
    window.setTimeout(connect, retry);
    retry = Math.min(retry * 2, 10_000);
  };
  sock.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "tick") {
      Object.assign(buf.q, m.q);
      buf.trades.push(...m.trades);
      for (const b of m.books) buf.books[b.market_id] = b;
    } else if (m.type === "catalogue") onCatalogue(m);
    else if (m.type === "forecast") {
      const stamp = { ...useStore.getState().stamp };
      for (const c of m.clusters) stamp[c] = (stamp[c] ?? 0) + 1;
      useStore.setState({ stamp });
      void loadSignals();
    } else if (m.type === "status") useStore.setState({ status: m.status, account: m.account, log: m.log });
    else if (m.type === "pong") useStore.setState({ rtt: performance.now() - sent });
  };
}

export function start() {
  connect();
  window.setInterval(flush, FLUSH_MS);
  window.setInterval(() => {
    if (sock?.readyState === WebSocket.OPEN) { sent = performance.now(); sock.send('{"op":"ping"}'); }
  }, 5000);
}
