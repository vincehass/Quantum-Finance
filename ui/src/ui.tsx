import { type ReactNode, useEffect, useRef, useState } from "react";
import { type Group, useStore } from "./store";

export const pct = (x: number | null | undefined, d = 1) => (x == null ? "—" : (100 * x).toFixed(d));
export const signed = (x: number, d = 1) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(d)}`;
export const usd = (x: number, d = 2) =>
  `${x < 0 ? "−" : ""}$${Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })}`;
export const compact = (x: number) =>
  Math.abs(x) >= 1e6 ? `${(x / 1e6).toFixed(1)}M` : Math.abs(x) >= 1e3 ? `${(x / 1e3).toFixed(1)}K` : x.toFixed(0);
export const tone = (x: number, eps = 1e-9) => (x > eps ? "up" : x < -eps ? "down" : "dim");
export const utc = (ts: number) => new Date(ts * 1000).toISOString().slice(11, 19);
export const utcDate = (ts: number) => (ts ? new Date(ts * 1000).toISOString().slice(0, 16).replace("T", " ") : "—");
export const short = (ticker: string) => ticker.split(".").pop() ?? ticker;

export function useLink(panel: string, fallback: Group = "A") {
  const g = useStore((s) => s.links[panel]) ?? fallback;
  const focus = useStore((s) => s.focus[g]);
  return { group: g, ...focus };
}

/** Shows and cycles a panel's link group. Panels in one group follow the same market. */
export function LinkDot({ panel }: { panel: string }) {
  const { group } = useLink(panel);
  const setLink = useStore((s) => s.setLink);
  return (
    <button className="link" title="Link group: panels with the same letter follow the same market. Click to change."
      onClick={() => setLink(panel, group === "A" ? "B" : group === "B" ? "C" : "A")}>{group}</button>
  );
}

export function Bar({ panel, children, right }: { panel?: string; children?: ReactNode; right?: ReactNode }) {
  return <div className="bar">{panel && <LinkDot panel={panel} />}{children}<span className="grow" />{right}</div>;
}

export function Empty({ children }: { children: ReactNode }) { return <div className="empty">{children}</div>; }

/** Refetch when `key` changes. Keeps the last good value and ignores late replies. */
export function useFetch<T>(fn: () => Promise<T>, key: string): { data: T | null; error: string } {
  const [st, setSt] = useState<{ data: T | null; error: string }>({ data: null, error: "" });
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    let on = true;
    if (!key) { setSt({ data: null, error: "" }); return; }
    ref.current().then((data) => on && setSt({ data, error: "" }),
      (e: Error) => on && setSt({ data: null, error: e.message }));
    return () => { on = false; };
  }, [key]);
  return st;
}

export function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, set] = useState({ w: 0, h: 0 });
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => set({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return { ref, ...size };
}
