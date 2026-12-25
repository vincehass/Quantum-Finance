import { useEffect, useState } from "react";
import { api } from "../api";
import { attempt, useStore } from "../store";
import type { OpenOrder } from "../types";
import { Bar, Empty, pct, signed, tone, useLink, usd } from "../ui";
import { feeOf, walk } from "./Book";
import { fairNow } from "./Scan";

type Kind = "MARKET" | "GTC" | "POST" | "FOK";
const KINDS: Record<Kind, [string, string]> = {
  MARKET: ["MKT", "Market order. Take what is on the book now, up to the size"], GTC: ["GTC", "Limit order. Take up to your price, rest the remainder"],
  POST: ["POST", "Rest on the book and pay no taker fee"], FOK: ["FOK", "Fill all of it at your price or better, or nothing"],
};

export function Exec() {
  const { group, market } = useLink("EXEC");
  const { staged, metas, account, say, setFocus } = useStore();
  const book = useStore((s) => s.ladders[market]);
  const signal = useStore((s) => s.signals[market]);
  const mid = useStore((s) => s.quotes[market]?.mid);
  const [side, setSide] = useState<"YES" | "NO">("YES");
  const [action, setAction] = useState<"BUY" | "SELL">("BUY");
  const [kind, setKind] = useState<Kind>("MARKET");
  const [size, setSize] = useState("100");
  const [price, setPrice] = useState("");
  const m = metas[market];
  useEffect(() => {                                     // a price clicked in the ladder
    const o = staged[0];
    if (!o) return;
    if (o.market_id && o.market_id !== market) setFocus(group, { market: o.market_id });
    if (o.side) setSide(o.side);
    setAction(o.action ?? "BUY");
    if (o.limit) setPrice((100 * o.limit).toFixed(1));
    setKind((k) => (k === "MARKET" ? "GTC" : k));
    useStore.setState({ staged: [] });
  }, [staged, group, market, setFocus]);
  if (!m) return <><Bar panel="EXEC" /><Empty>Pick a market in the scanner.</Empty></>;
  const pos = account?.positions.find((p) => p.market_id === market && p.side === side);
  const n = Number(size), lim = Number(price) / 100, buy = action === "BUY", limit = kind !== "MARKET";
  const asks = side === "YES" ? book?.asks : book?.no_asks, bids = side === "YES" ? book?.bids : book?.no_bids;
  const yes = signal && mid != null ? fairNow(signal, mid) : null;
  const fair = yes == null ? null : side === "YES" ? yes : 1 - yes;
  const w = buy && asks && n > 0 ? walk(kind === "MARKET" ? asks : asks.filter((l) => l[0] <= lim + 1e-9), n, m) : null;
  const paid = buy ? (kind === "POST" ? lim || null : w?.all ?? null) : null;
  const top = bids?.[0]?.[0];
  const got = buy ? null : kind === "POST" ? lim || null : top != null ? top - feeOf(m, 1, top) : null;
  const edge = fair == null ? null : paid != null ? fair - paid : got != null ? got - fair : null;
  const bad = !(n > 0) ? (buy ? "Enter a dollar amount" : "Enter a number of shares") : limit && !(lim > 0 && lim < 1) ? "Enter a price between 0 and 100 cents" : !buy && n > (pos?.shares ?? 0) + 1e-6 ? "You hold fewer shares than that" : "";
  const submit = async () => {
    if (bad) return say(bad, true);
    const r = await attempt(api<OpenOrder>("/orders", {
      market_id: market, side, action, kind: limit ? "LIMIT" : "MARKET", tif: kind === "FOK" ? "FOK" : kind === "MARKET" ? "FAK" : "GTC",
      dollars: buy ? n : 0, shares: buy ? 0 : n, limit: limit ? lim : null, post_only: kind === "POST",
    }));
    if (r) say(r.status === "rejected" ? `Rejected: ${r.reason}` : `Mock ${action} ${side} ${m.ticker}: ${r.status}`, r.status === "rejected");
  };
  const seg = <T extends string>(v: T, set: (x: T) => void, opts: T[], names?: Record<T, [string, string]>) => (
    <span className="seg">{opts.map((o) => <button type="button" key={o} title={names?.[o][1]} className={v === o ? "on" : ""} onClick={() => set(o)}>{names?.[o][0] ?? o}</button>)}</span>
  );
  return (
    <>
      <Bar panel="EXEC" right={<span className="am">MOCK</span>}><b className="cy">{m.ticker}</b></Bar>
      <div className="scroll">
        <form className="form" onSubmit={(e) => { e.preventDefault(); void submit(); }}
          onKeyDown={(e) => {
            if (!e.altKey) return;
            const hit = { b: () => setAction("BUY"), s: () => setAction("SELL"), y: () => setSide("YES"), n: () => setSide("NO") }[e.key.toLowerCase()];
            if (hit) { e.preventDefault(); hit(); }
          }}>
          <label>Action</label>{seg(action, (x) => { setAction(x); setSize(x === "SELL" ? String(Math.floor((pos?.shares ?? 0) * 100) / 100) : "100"); }, ["BUY", "SELL"])}
          <label>Outcome</label>{seg(side, setSide, ["YES", "NO"])}
          <label>Type</label>{seg(kind, setKind, ["MARKET", "GTC", "POST", "FOK"], KINDS)}
          <label htmlFor="size">{buy ? "Dollars" : "Shares"}</label><input id="size" inputMode="decimal" value={size} onChange={(e) => setSize(e.target.value)} />
          {limit && <><label htmlFor="price">Limit, ¢</label><input id="price" inputMode="decimal" value={price} onChange={(e) => setPrice(e.target.value)} /></>}
          <label>{buy ? "Cost/share" : "Net/share"}</label><span className="val">{pct(buy ? paid : got, 2)}¢ <span className="dim">{kind === "POST" ? "no fee" : "with fees"}</span></span>
          <label>Model fair</label><span className="cy">{pct(fair, 2)}¢</span>
          <label>Edge after fees</label><span className={tone(edge ?? 0)}>{edge == null ? "—" : `${signed(100 * edge, 2)}¢`}</span>
          <label>Held</label><span>{pos ? `${pos.shares.toFixed(1)} ${side} at ${pct(pos.avg)}¢, ${usd(pos.unrealized)}` : `no ${side} shares`}</span>
          <span /><button className={`send ${buy ? "buy" : "sell"}`} type="submit">MOCK {action} {side}</button>
        </form>
        <div className="note">{bad || (buy && kind !== "POST" && !w ? "Not enough depth for the full size at this price." : "Enter submits. Alt+B/S picks the action, Alt+Y/N the outcome.")}</div>
      </div>
    </>
  );
}
