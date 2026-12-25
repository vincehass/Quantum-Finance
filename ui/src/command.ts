import type { Cluster, Meta } from "./types";

export const FUNCS: Record<string, string> = {
  SCAN: "Market scanner. Add a category or word to filter",
  BOOK: "YES and NO order books, tape and slippage",
  QJEPA: "Model scenarios and latent actions",
  CORR: "Joint odds and what-if conditioning",
  ALLOC: "Portfolio allocation. Add QCHOP, QAOA, EXACT, GREEDY or QSW",
  CAT: "Catalysts, scores, rules and resolution",
  EXEC: "Order ticket",
  PORT: "Positions, orders, equity and calibration",
};
export const PRESETS: Record<string, string> = {
  "SPORTS-LIVE": "Scanner, books, scores and ticket",
  "POLITICS-CLUSTER": "Correlation and scenarios",
  "QUANT-LAB": "Model, correlation and allocator",
  EXECUTION: "Books, ticket and portfolio",
  DEFAULT: "Four-quadrant layout",
};
export const ACTIONS: Record<string, string> = {
  "AUTO ON": "Let the model trade mock money", "AUTO OFF": "Stop automatic mock trading",
  "CANCEL ALL": "Cancel every open mock order", KILL: "Cancel all and block new buys", REARM: "Release the kill switch",
  PAUSE: "Pause the replay", PLAY: "Resume the replay", HELP: "Commands and keys",
};
export const SOLVERS = ["QCHOP", "QAOA", "EXACT", "GREEDY", "RANDOM", "QSW"];

const norm = (s: string) => s.toUpperCase().replace(/[^A-Z0-9]+/g, " ").trim();

/** 0 = no match. Exact beats prefix beats all-words beats first-word. */
export function score(query: string, text: string): number {
  const q = norm(query), t = norm(text);
  if (!q) return 0;
  if (q === t) return 100;
  if (t.startsWith(q)) return 80;
  const words = t.split(" "), qs = q.split(" ");
  const hits = qs.filter((w) => words.some((x) => x.startsWith(w))).length;
  if (hits === qs.length) return 60;
  return hits && words.some((x) => x.startsWith(qs[0])) ? 20 + (20 * hits) / qs.length : 0;
}

export interface Target { cluster: string; market: string; label: string; detail: string; s: number }

export function targets(q: string, clusters: Record<string, Cluster>, metas: Record<string, Meta>): Target[] {
  const out: Target[] = [];
  for (const c of Object.values(clusters)) {
    const s = Math.max(score(q, c.cluster_id), score(q, c.title) - 5);
    if (s > 0) out.push({ cluster: c.cluster_id, market: c.markets[0], label: c.cluster_id, detail: c.title, s });
    for (const m of c.markets) {
      const x = metas[m];
      if (!x) continue;
      const k = Math.max(score(q, x.ticker), score(q, x.question) - 5) - 1;
      if (k > 0 && k > s) out.push({ cluster: c.cluster_id, market: m, label: x.ticker, detail: x.question, s: k });
    }
  }
  return out.sort((a, b) => b.s - a.s || (clusters[b.cluster].end_ts - clusters[a.cluster].end_ts));
}

export interface Parsed { func?: string; arg: string }

/** Accepts both `<TICKER> <FUNCTION>` and `<FUNCTION> <ARG>`. */
export function parse(line: string): Parsed {
  const w = line.trim().toUpperCase().split(/\s+/).filter((x) => x && x !== "GO");
  if (w.length && w[0] in FUNCS) return { func: w[0], arg: w.slice(1).join(" ") };
  if (w.length > 1 && w[w.length - 1] in FUNCS) return { func: w[w.length - 1], arg: w.slice(0, -1).join(" ") };
  return { arg: w.join(" ") };
}

export function suggest(line: string, clusters: Record<string, Cluster>, metas: Record<string, Meta>) {
  const q = line.trim().toUpperCase();
  const all = { ...FUNCS, ...PRESETS, ...ACTIONS };
  if (!q) return Object.entries(FUNCS).map(([label, detail]) => ({ label, detail }));
  const { func, arg } = parse(q);
  if (func === "ALLOC") return SOLVERS.filter((s) => s.startsWith(arg)).map((s) => ({ label: `ALLOC ${s}`, detail: "Solve with this method" }));
  if (func === "SCAN") return ["SPORTS", "POLITICS", "MACRO", "MULTI", "ALL"].filter((s) => s.startsWith(arg)).map((s) => ({ label: `SCAN ${s}`, detail: "Filter the scanner" }));
  if (func && arg) return targets(arg, clusters, metas).slice(0, 8).map((t) => ({ label: `${t.label} ${func}`, detail: t.detail }));
  const words = Object.entries(all).filter(([k]) => k.startsWith(q)).map(([label, detail]) => ({ label, detail }));
  const found = targets(q, clusters, metas).slice(0, 8).map((t) => ({ label: `${t.label} QJEPA`, detail: t.detail }));
  return [...words, ...found].slice(0, 9);
}
