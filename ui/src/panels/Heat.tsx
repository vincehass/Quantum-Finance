import { useState } from "react";
import { useSize } from "../ui";

/** Cyan above zero, amber below, panel grey at zero. */
export function diverging(v: number, max: number) {
  const t = Math.min(Math.abs(v) / max, 1) ** 0.8;
  const a = [30, 36, 46], b = v >= 0 ? [0, 150, 184] : [190, 108, 0];
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
}

interface Props {
  values: number[][]; labels: string[]; long?: string[]; fmt: (v: number) => string; color: (v: number) => string;
  text?: boolean; blocks?: number; tip?: (i: number, j: number) => string; onPick?: (i: number, j: number) => void;
}

export function Heat({ values, labels, long, fmt, color, text = true, blocks, tip, onPick }: Props) {
  const { ref, w } = useSize<HTMLDivElement>();
  const [hot, setHot] = useState<{ i: number; j: number; x: number; y: number } | null>(null);
  const n = values.length, left = text ? 62 : 22, top = text ? 20 : 4;
  const s = Math.max(6, Math.min((w - left - 8) / n, text ? 76 : 40)), h = text ? Math.min(s, 40) : s;
  const name = (i: number) => long?.[i] ?? labels[i];
  return (
    <div ref={ref} onMouseLeave={() => setHot(null)}>
      <svg width="100%" height={top + n * h + 4} style={{ display: "block" }} role="img" aria-label="Heatmap">
        {labels.map((l, i) => <g key={i} fill="#8A94A3" fontSize={text ? 11 : 9}>
          <text x={left - 5} y={top + (i + 0.5) * h + 3.5} textAnchor="end">{l.slice(0, 8)}</text>
          {text && <text x={left + (i + 0.5) * s} y={14} textAnchor="middle">{l.slice(0, 9)}</text>}</g>)}
        {values.map((row, i) => row.map((v, j) => {
          const gi = blocks ? Math.floor(i / blocks) * 2 : 0, gj = blocks ? Math.floor(j / blocks) * 2 : 0;
          return (
            <g key={`${i}-${j}`} style={{ cursor: onPick && i !== j ? "pointer" : "default" }} onClick={() => i !== j && onPick?.(i, j)}
              onMouseMove={(e) => setHot({ i, j, x: e.clientX, y: e.clientY })}>
              <rect x={left + j * s + 1 + gj} y={top + i * h + 1 + gi * 0.5} width={s - 2} height={h - 2} fill={i === j ? "#1A202A" : color(v)} stroke={hot?.i === i && hot.j === j ? "#fff" : "none"} />
              {text && <text x={left + (j + 0.5) * s} y={top + (i + 0.5) * h + 4} textAnchor="middle" fontSize={11} fill={i === j ? "#8A94A3" : "#fff"} pointerEvents="none">{fmt(v)}</text>}
            </g>
          );
        }))}
      </svg>
      {hot && <div className="tip" style={{ left: Math.min(hot.x + 12, window.innerWidth - 260), top: hot.y + 14 }}>{tip ? tip(hot.i, hot.j) : `${name(hot.i)} × ${name(hot.j)}\n${fmt(values[hot.i][hot.j])}`}</div>}
    </div>
  );
}
