export interface Meta {
  market_id: string; ticker: string; question: string; category: string; cluster_id: string; protocol: string;
  end_ts: number; tick_size: number; min_size: number; fee_rate: number; fee_exponent: number; rules: string;
  resolution_status: string; volume: number; open_interest: number; slug: string; neg_risk: boolean;
}
export interface Cluster {
  cluster_id: string; title: string; category: string; markets: string[]; end_ts: number; catalysts: number[];
  score: string; period: string; source: string; forecastable: boolean;
}
export interface Quote {
  mid: number | null; bid: number | null; bidSize: number; ask: number | null; askSize: number;
  last: number | null; imb: number; dir: number; n: number;
}
export type Level = [number, number];
export interface Ladder {
  market_id: string; ts: number; last: number | null; imbalance: number;
  bids: Level[]; asks: Level[]; no_bids: Level[]; no_asks: Level[];
}
export interface Trade { market_id: string; price: number; size: number; side: "BUY" | "SELL"; ts: number; seq: number }
export interface Signal { market_id: string; cluster_id: string; fair: number; edge: number; raw: number; sd: number; p_up: number }
export interface Status {
  feed: string; connected: boolean; latency_ms: number | null; dropped: number; rate_limit_warning: boolean; note: string;
  clock: number; mode: "replay" | "live"; regime: string | null; auto: boolean; model: string | null; models: string[];
  backend: string; cudaq: string | null; infer_ms: number | null; paused: boolean; speed: number | null; trust: number;
}
export interface Position {
  market_id: string; side: "YES" | "NO"; shares: number; cost: number; avg: number; ticker: string; question: string;
  cluster_id: string; value: number; unrealized: number; mark: number;
}
export interface OpenOrder {
  order_id: string; market_id: string; side: "YES" | "NO"; action: "BUY" | "SELL"; kind: string; tif: string;
  dollars: number; shares: number; limit: number | null; post_only: boolean; status: string; filled: number; ts: number;
  tag: string; reason: string;
}
export interface Account {
  cash: number; equity: number; start: number; realized: number; unrealized: number; fees: number; turnover: number;
  drawdown: number; gross: number; breaker: string | null; killed: boolean; positions: Position[]; orders: OpenOrder[];
  limits: Record<string, number>;
}
export interface LogRow { ts: number; level: "info" | "warn" | "error"; text: string }
export interface Joint { p: number[]; joint: number[][]; independent: number[][]; corr: number[][] }
export interface Forecast {
  cluster_id: string; markets: string[]; ts: number; model: string; shrink: number; mid: number[]; K: number;
  p10: number[][]; p50: number[][]; p90: number[][]; samples: number[][][]; horizon: number; bar_seconds: number;
  rows: { market_id: string; fair: number; raw: number; sd: number; p_up: number }[];
  branches: { signs: ("up" | "down")[]; prob: number; path: number[][] }[];
  latent: null | { z: number[]; zz: number[][]; top: { code: string; p: number }[]; moves: (number | null)[][] };
  history: { ts: number[]; mid: number[][] }; joint: Joint; catalysts: number[];
}
export interface WhatIf extends Joint {
  n: number; enough: boolean; market: string; direction: "up" | "down"; before: number[]; after: number[]; se: number[];
}
export interface AllocResult {
  rows: { market_id: string; side: "YES" | "NO"; fair: number; cost: number; edge: number; tickets: number; qsw_weight: number }[];
  orders: OpenOrder[]; equity: number; ticket: number;
  solution: null | { method: string; objective: number; ms: number; bits: number[]; info: Record<string, number | string> };
}
export interface Portfolio {
  snapshot: Account; equity: [number, number][];
  fills: { ts: number; order_id: string; market_id: string; side: string; action: string; shares: number; price: number; fee: number; liquidity: string; pnl: number }[];
  closed: { ts: number; market_id: string; side: string; shares: number; cost: number; proceeds: number; pnl: number; how: string }[];
  scorecard: {
    account: { pnl: number; sharpe: number; sortino: number; max_drawdown: number; win_rate: number; turnover: number; trades: number; by_category: Record<string, { pnl: number; win_rate: number; n: number }> };
    forecast: null | { n: number; events: number; brier_model: number; brier_market: number; brier_gain_ci: [number, number]; log_loss_model: number; log_loss_market: number; ece_model: number; ece_market: number };
    graduation: null | { pass: boolean; note?: string; checks: Record<string, { label: string; pass: boolean }> };
    calibration: { p: number; freq: number; n: number }[];
  };
}
