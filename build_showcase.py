#!/usr/bin/env python3
"""Build single-screen (zero-scroll desktop) dark visual-first Qwen4Flash vs mlx-serve showcase.html."""
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMG_PATH = ROOT / "mac-studio-hero.jpg"
OUT_PATH = ROOT / "showcase.html"

b64 = base64.b64encode(IMG_PATH.read_bytes()).decode("ascii")
IMG_DATA_URI = f"data:image/jpeg;base64,{b64}"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Qwen4Flash vs mlx-serve — Qwen4-35B-A3B-8bit on M1 Ultra</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    color-scheme: dark;
    --bg: #060a0e;
    --surface: #0c121a;
    --surface-2: #111a26;
    --border: #1d2b3c;
    --border-hi: #2b3f57;

    --ink: #f1f5f9;
    --ink-2: #a3b6ca;
    --ink-3: #7f95ad;

    --cyan: #22d3ee;
    --cyan-ink: #041d24;
    --cyan-soft: rgba(34, 211, 238, 0.14);
    --cyan-border: rgba(34, 211, 238, 0.42);

    --coral: #fb7185;
    --coral-soft: rgba(251, 113, 133, 0.14);
    --coral-border: rgba(251, 113, 133, 0.42);

    --emerald: #34d399;
    --emerald-soft: rgba(52, 211, 153, 0.14);
    --emerald-border: rgba(52, 211, 153, 0.42);

    --violet: #a78bfa;
    --violet-soft: rgba(167, 139, 250, 0.14);
    --violet-border: rgba(167, 139, 250, 0.42);

    --amber: #fbbf24;
    --mlx: #64748b;
    --mlx-track: #182332;

    --radius: 14px;
    --gap: 12px;
    --font-sans: "Schibsted Grotesk", -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;

    --scrollbar-track: #090e15;
    --scrollbar-thumb: #334861;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
    accent-color: var(--cyan);
  }

  @supports not (scrollbar-color: auto) {
    html { scrollbar-width: auto; }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: var(--scrollbar-track); }
    ::-webkit-scrollbar-thumb { background: var(--scrollbar-thumb); border-radius: 999px; }
  }

  *, *::before, *::after {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  ::selection {
    background: var(--cyan);
    color: var(--cyan-ink);
  }

  html, body {
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }

  body {
    block-size: 100dvb;
    overflow: hidden;
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }

  .stage {
    inline-size: 100%;
    max-inline-size: 1440px;
    block-size: 100%;
    display: grid;
    grid-template-rows: auto minmax(0, 1fr) minmax(0, 1fr);
    gap: var(--gap);
  }

  .num {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }

  /* ---- TOP BAR ---- */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding-inline: 2px;
  }

  .brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: -0.02em;
  }

  .brand-tag {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--cyan);
    background: var(--cyan-soft);
    border: 1px solid var(--cyan-border);
    padding: 2px 8px;
    border-radius: 6px;
  }

  .top-right {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .live-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 11px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--ink-2);
  }

  .live-dot {
    inline-size: 7px;
    block-size: 7px;
    border-radius: 50%;
    background: var(--mlx);
  }

  .live-pill[data-live="ready"] {
    border-color: var(--emerald-border);
    color: var(--ink);
  }

  .live-pill[data-live="ready"] .live-dot {
    background: var(--emerald);
  }

  .ctrl-btn {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-2);
    font-family: var(--font-sans);
    font-size: 0.78rem;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 999px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: background-color 140ms ease, color 140ms ease, border-color 140ms ease;
  }

  .ctrl-btn:hover {
    background: var(--surface-2);
    color: var(--ink);
    border-color: var(--border-hi);
  }

  .ctrl-btn:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 2px;
  }

  /* ---- TWO BENTO ROWS ---- */
  .row-top {
    display: grid;
    grid-template-columns: 1.24fr 1.02fr 0.96fr;
    gap: var(--gap);
    min-block-size: 0;
  }

  .row-bot {
    display: grid;
    grid-template-columns: 1.08fr 1.06fr 1.08fr;
    gap: var(--gap);
    min-block-size: 0;
  }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    min-block-size: 0;
    min-inline-size: 0;
    overflow: hidden;
  }

  .p-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-shrink: 0;
  }

  .p-title {
    font-size: 0.98rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }

  .badge {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    white-space: nowrap;
  }

  .b-cyan { color: var(--cyan); background: var(--cyan-soft); border: 1px solid var(--cyan-border); }
  .b-coral { color: var(--coral); background: var(--coral-soft); border: 1px solid var(--coral-border); }
  .b-emerald { color: var(--emerald); background: var(--emerald-soft); border: 1px solid var(--emerald-border); }
  .b-violet { color: var(--violet); background: var(--violet-soft); border: 1px solid var(--violet-border); }

  /* ---- PANEL 1: HERO + MAC STUDIO PHOTO ---- */
  .hero-panel {
    display: grid;
    grid-template-rows: auto minmax(0, 1fr) auto;
    gap: 10px;
  }

  .hero-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 10px;
  }

  .hero-h1 {
    font-size: clamp(1.42rem, 1.9vw, 1.88rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.05;
  }

  .hero-h1 .c { color: var(--cyan); }
  .hero-h1 .v { color: var(--ink-3); font-weight: 500; }

  .hero-photo-wrap {
    position: relative;
    border-radius: 10px;
    overflow: hidden;
    background: #060a0e;
    border: 1px solid var(--border);
    min-block-size: 0;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  .hero-photo-wrap img {
    inline-size: 100%;
    block-size: 100%;
    object-fit: cover;
    object-position: center 54%;
    display: block;
  }

  .hero-kpis {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
  }

  .kpi {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .kpi-val {
    font-family: var(--font-mono);
    font-size: 1.16rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.1;
  }

  .kpi-vs {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .kpi-lbl {
    font-size: 0.75rem;
    color: var(--ink-3);
  }

  /* ---- PANEL 2: CONCENTRIC 1,000-TOKEN RACE ---- */
  .race-legend-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    margin-block-start: 8px;
    flex-shrink: 0;
  }

  .rl-col {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 1px;
  }

  .rl-name {
    font-size: 0.74rem;
    color: var(--ink-2);
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }

  .dot {
    inline-size: 7px;
    block-size: 7px;
    border-radius: 50%;
    flex-shrink: 0;
  }

  .rl-time {
    font-family: var(--font-mono);
    font-size: 0.98rem;
    font-weight: 700;
  }

  .rl-tps {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--ink-3);
  }

  .race-svg-wrap {
    flex: 1;
    min-block-size: 0;
    display: grid;
    place-items: center;
    margin-block-start: 4px;
  }

  #race-svg {
    inline-size: 100%;
    block-size: 100%;
    max-inline-size: 316px;
    max-block-size: 254px;
  }

  /* ---- PANEL 3: MEMORY FOOTPRINT BUBBLES ---- */
  .mem-svg-wrap {
    flex: 1;
    min-block-size: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-block-start: 6px;
  }

  #mem-svg {
    inline-size: 100%;
    block-size: 100%;
  }

  /* ---- PANEL 4: THROUGHPUT DUEL BARS ---- */
  .duel-stack {
    flex: 1;
    min-block-size: 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
    margin-block-start: 10px;
  }

  .duel {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .duel-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.8rem;
  }

  .duel-name {
    font-weight: 600;
    color: var(--ink);
  }

  .duel-stat {
    font-family: var(--font-mono);
    font-size: 0.77rem;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }

  .track-pair {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .t-row {
    display: grid;
    grid-template-columns: 78px 1fr;
    align-items: center;
    gap: 8px;
  }

  .t-lbl {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--ink-3);
  }

  .rail {
    block-size: 8px;
    border-radius: 999px;
    background: var(--mlx-track);
    overflow: hidden;
  }

  .fill {
    block-size: 100%;
    border-radius: 999px;
    transform-origin: left center;
  }

  /* ---- PANEL 5: LIVE PEAK-BW TOKEN STREAM ---- */
  .stream-body {
    flex: 1;
    min-block-size: 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
    margin-block-start: 10px;
  }

  .stream-lane {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .lane-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 0.8rem;
  }

  .tok-grid {
    display: grid;
    grid-template-columns: repeat(16, 1fr);
    gap: 3px;
  }

  .tok-cell {
    aspect-ratio: 1;
    border-radius: 3px;
    background: #1a2535;
    transition: background-color 120ms ease;
  }

  .tok-cell.q4-on { background: var(--cyan); }
  .tok-cell.q4-hi { background: var(--emerald); }
  .tok-cell.mlx-on { background: var(--mlx); }

  .bw-metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 7px;
  }

  .mm-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 9px;
    display: flex;
    flex-direction: column;
    gap: 1px;
  }

  .mm-box strong {
    font-family: var(--font-mono);
    font-size: 0.94rem;
    font-weight: 700;
  }

  .mm-box span {
    font-size: 0.74rem;
    color: var(--ink-3);
  }

  /* ---- PANEL 6: WORKLOAD SWEEP & ENDURANCE ---- */
  .scatter-wrap {
    flex: 1;
    min-block-size: 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
    margin-block-start: 8px;
  }

  #scatter-svg {
    inline-size: 100%;
    block-size: 100%;
    min-block-size: 0;
    flex: 1;
  }

  .stack-strip {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    flex-shrink: 0;
  }

  .st-chip {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 0.76rem;
  }

  .st-chip span { color: var(--ink-2); }
  .st-chip strong { font-family: var(--font-mono); font-size: 0.77rem; }

  /* Responsive fallback */
  @media (max-width: 1060px), (max-height: 700px) {
    body {
      block-size: auto;
      min-block-size: 100dvb;
      overflow: auto;
      padding: 12px;
    }
    .stage {
      block-size: auto;
      grid-template-rows: auto auto auto;
    }
    .row-top, .row-bot {
      grid-template-columns: 1fr;
    }
    .hero-photo-wrap { aspect-ratio: 16 / 9; }
    #race-svg { max-block-size: 240px; }
    #mem-svg { min-block-size: 250px; }
    #scatter-svg { min-block-size: 230px; }
  }

  @media (max-width: 520px) {
    .hero-kpis, .race-legend-row, .bw-metrics, .stack-strip {
      grid-template-columns: 1fr;
    }
    .topbar { flex-wrap: wrap; }
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      transition-duration: 0.01ms !important;
      animation-duration: 0.01ms !important;
    }
  }

  @media (forced-colors: active) {
    .panel, .kpi, .rl-col, .duel, .stream-lane, .mm-box, .st-chip, .badge, .ctrl-btn {
      border: 1px solid CanvasText;
    }
  }
</style>
</head>
<body>
<div class="stage">

  <!-- TOP BAR -->
  <header class="topbar">
    <div class="brand">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <rect x="2" y="2" width="9" height="9" rx="2.5" fill="#22d3ee"/>
        <rect x="13" y="2" width="9" height="9" rx="2.5" fill="#fb7185"/>
        <rect x="2" y="13" width="9" height="9" rx="2.5" fill="#a78bfa"/>
        <rect x="13" y="13" width="9" height="9" rx="2.5" fill="#34d399"/>
      </svg>
      <span>Qwen4Flash Engine</span>
      <span class="brand-tag">Qwen4-35B-A3B-8bit · M1 Ultra</span>
    </div>

    <div class="top-right">
      <div class="live-pill" id="live-pill" data-live="offline">
        <span class="live-dot" aria-hidden="true"></span>
        <span id="live-pill-text">M1 Ultra · 48 GPU · Metal 3.0 · 128 GB</span>
      </div>
      <button type="button" class="ctrl-btn" id="btn-replay">
        <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <path d="M2.5 8a5.5 5.5 0 1 0 1.4-3.7M2.5 2.8v2.5H5"/>
        </svg>
        Replay
      </button>
      <button type="button" class="ctrl-btn" id="btn-pause">Pause</button>
    </div>
  </header>

  <!-- ==================== ROW 1 ==================== -->
  <section class="row-top" aria-label="Mac Studio hero, 1,000-token decode race, and unified memory footprint">

    <!-- 1. HERO + MAC STUDIO RENDER -->
    <article class="panel hero-panel">
      <div class="hero-top">
        <h1 class="hero-h1"><span class="c">Qwen4Flash</span> <span class="v">vs</span> mlx-serve</h1>
        <span class="badge b-cyan">260 KB C++/Metal</span>
      </div>

      <div class="hero-photo-wrap">
        <img src="__MAC_STUDIO_DATA_URI__" alt="Apple Mac Studio M1 Ultra brushed aluminum workstation on dark surface with cyan and coral rim lighting" width="1120" height="630">
      </div>

      <div class="hero-kpis">
        <div class="kpi">
          <span class="kpi-val" style="color: var(--cyan)">102.1 tok/s</span>
          <span class="kpi-vs">vs 80.5 · +26.8%</span>
          <span class="kpi-lbl">Chat 256 Decode</span>
        </div>
        <div class="kpi">
          <span class="kpi-val" style="color: var(--coral)">1,036 tok/s</span>
          <span class="kpi-vs">vs 928 · +11.6%</span>
          <span class="kpi-lbl">1.4K Prefill</span>
        </div>
        <div class="kpi">
          <span class="kpi-val" style="color: var(--emerald)">37.25 GB</span>
          <span class="kpi-vs">vs ~59 GB · −37%</span>
          <span class="kpi-lbl">Core RAM</span>
        </div>
      </div>
    </article>

    <!-- 2. LIVE 1,000-TOKEN CONCENTRIC RING RACE -->
    <article class="panel">
      <div class="p-head">
        <h2 class="p-title">1,000-Token Decode Race</h2>
        <span class="badge b-cyan">▲ 2.6 s faster</span>
      </div>

      <div class="race-legend-row">
        <div class="rl-col">
          <span class="rl-name"><span class="dot" style="background: var(--cyan)"></span>Q4Flash Chat</span>
          <span class="rl-time" style="color: var(--cyan)" id="t-chat">9.8 s</span>
          <span class="rl-tps">102.1 tok/s</span>
        </div>
        <div class="rl-col">
          <span class="rl-name"><span class="dot" style="background: var(--coral)"></span>Q4Flash 1.4K</span>
          <span class="rl-time" style="color: var(--coral)" id="t-ctx">10.9 s</span>
          <span class="rl-tps">92.1 tok/s</span>
        </div>
        <div class="rl-col">
          <span class="rl-name"><span class="dot" style="background: var(--mlx)"></span>mlx-serve</span>
          <span class="rl-time" style="color: var(--ink-2)" id="t-mlx">12.4 s</span>
          <span class="rl-tps">80.5 tok/s</span>
        </div>
      </div>

      <div class="race-svg-wrap">
        <svg id="race-svg" viewBox="0 0 320 268" aria-label="Animated concentric 1,000-token decode race: Qwen4Flash Chat, Qwen4Flash 1.4K context, and mlx-serve">
          <g stroke="#223247" stroke-width="1.2">
            <line x1="160" y1="18" x2="160" y2="27"/>
            <line x1="272" y1="134" x2="281" y2="134"/>
            <line x1="160" y1="241" x2="160" y2="250"/>
            <line x1="39"  y1="134" x2="48"  y2="134"/>
          </g>
          <g fill="#8ca2ba" font-size="11" font-family="IBM Plex Mono, monospace" text-anchor="middle">
            <text x="160" y="13">0</text>
            <text x="286" y="138" text-anchor="start">250</text>
            <text x="160" y="264">500 tok</text>
            <text x="34"  y="138" text-anchor="end">750</text>
          </g>

          <circle cx="160" cy="134" r="98" fill="none" stroke="#182332" stroke-width="13"/>
          <circle cx="160" cy="134" r="78" fill="none" stroke="#182332" stroke-width="13"/>
          <circle cx="160" cy="134" r="58" fill="none" stroke="#182332" stroke-width="13"/>

          <circle id="arc-mlx"  cx="160" cy="134" r="98" fill="none" stroke="#64748b" stroke-width="13" stroke-linecap="round" transform="rotate(-90 160 134)"/>
          <circle id="arc-ctx"  cx="160" cy="134" r="78" fill="none" stroke="#fb7185" stroke-width="13" stroke-linecap="round" transform="rotate(-90 160 134)"/>
          <circle id="arc-chat" cx="160" cy="134" r="58" fill="none" stroke="#22d3ee" stroke-width="13" stroke-linecap="round" transform="rotate(-90 160 134)"/>

          <text x="160" y="130" text-anchor="middle" fill="#f1f5f9" font-size="22" font-weight="700" font-family="IBM Plex Mono, monospace" id="race-center">1,000</text>
          <text x="160" y="148" text-anchor="middle" fill="#8ca2ba" font-size="11" font-family="Schibsted Grotesk, sans-serif">tokens · 2.5×</text>
        </svg>
      </div>
    </article>

    <!-- 3. MEMORY FOOTPRINT & 21.76 GB PLE STREAMER -->
    <article class="panel">
      <div class="p-head">
        <h2 class="p-title">RAM &amp; 21.8 GB PLE Stream</h2>
        <span class="badge b-violet">▼ 21.8 GB saved</span>
      </div>

      <div class="mem-svg-wrap">
        <svg id="mem-svg" viewBox="0 0 360 288" aria-label="Proportional memory footprint bubbles comparing full mlx-serve load, Qwen4Flash core weights, 128K KV cache, and PLE mmap cache">
          <!-- Row 1: Full checkpoint in RAM (~59.0 GB) -->
          <g class="mem-g">
            <circle cx="54" cy="42" r="32" fill="rgba(100,116,139,0.18)" stroke="#64748b" stroke-width="1.6"/>
            <circle class="mem-inner" cx="54" cy="42" r="32" fill="#64748b" opacity="0.78"/>
            <text x="102" y="38" fill="#cbd5e1" font-family="IBM Plex Mono, monospace" font-size="14" font-weight="700">~59.0 GB</text>
            <text x="102" y="55" fill="#a3b6ca" font-size="12">Full Qwen4-8bit + 16 PLE tables</text>
          </g>

          <!-- Row 2: Qwen4Flash core weights (37.25 GB) -->
          <g class="mem-g">
            <circle cx="54" cy="112" r="25" fill="rgba(34,211,238,0.16)" stroke="#22d3ee" stroke-width="1.6"/>
            <circle class="mem-inner" cx="54" cy="112" r="25" fill="#22d3ee" opacity="0.88"/>
            <text x="102" y="108" fill="#22d3ee" font-family="IBM Plex Mono, monospace" font-size="14" font-weight="700">37.25 GB  <tspan fill="#34d399" font-size="12">−37% RAM</tspan></text>
            <text x="102" y="125" fill="#a3b6ca" font-size="12">Qwen4Flash · 64B-aligned arenas</text>
          </g>

          <!-- Row 3: 21.76 GB PLE streamed via MAP_SHARED -->
          <g class="mem-g">
            <circle cx="54" cy="174" r="19" fill="rgba(167,139,250,0.16)" stroke="#a78bfa" stroke-width="1.6"/>
            <circle class="mem-inner" cx="54" cy="174" r="19" fill="#a78bfa" opacity="0.82"/>
            <text x="102" y="170" fill="#a78bfa" font-family="IBM Plex Mono, monospace" font-size="14" font-weight="700">21.76 GB  <tspan fill="#fbbf24" font-size="12">on SSD</tspan></text>
            <text x="102" y="187" fill="#a3b6ca" font-size="12">16 prime PLE tables · 0 syscalls</text>
          </g>

          <!-- Row 4: Full 128K KV + QSA Cache (3.04 GB) -->
          <g class="mem-g">
            <circle cx="54" cy="226" r="11" fill="rgba(251,113,133,0.18)" stroke="#fb7185" stroke-width="1.6"/>
            <circle class="mem-inner" cx="54" cy="226" r="11" fill="#fb7185" opacity="0.88"/>
            <text x="102" y="223" fill="#fb7185" font-family="IBM Plex Mono, monospace" font-size="14" font-weight="700">3.04 GB  <tspan fill="#94a3b8" font-size="12">23.2 KB/t</tspan></text>
            <text x="102" y="239" fill="#a3b6ca" font-size="12">Full 128K KV + QSA (10 full layers)</text>
          </g>

          <!-- Row 5: In-RAM PLE Cache (0.13 GB, 99.0% hit) -->
          <g class="mem-g">
            <circle cx="54" cy="268" r="7" fill="rgba(52,211,153,0.22)" stroke="#34d399" stroke-width="1.6"/>
            <circle class="mem-inner" cx="54" cy="268" r="7" fill="#34d399"/>
            <text x="102" y="266" fill="#34d399" font-family="IBM Plex Mono, monospace" font-size="14" font-weight="700">0.13 GB  <tspan fill="#22d3ee" font-size="12">99.0% hit</tspan></text>
            <text x="102" y="281" fill="#a3b6ca" font-size="12">262K-slot PLE cache (4.5 ms/256t)</text>
          </g>
        </svg>
      </div>
    </article>

  </section>

  <!-- ==================== ROW 2 ==================== -->
  <section class="row-bot" aria-label="Head-to-head throughput duels, 734.8 GB/s GEMV stream visualizer, and workload comparison chart">

    <!-- 4. HEAD-TO-HEAD THROUGHPUT DUELS -->
    <article class="panel">
      <div class="p-head">
        <h2 class="p-title">Head-to-Head vs mlx-serve</h2>
        <span class="badge b-emerald">▲ 4/4 sweep</span>
      </div>

      <div class="duel-stack">
        <div class="duel">
          <div class="duel-top">
            <span class="duel-name">Chat 256 Decode (steady)</span>
            <span class="duel-stat"><strong style="color: var(--cyan)">102.1</strong> <span style="color: var(--ink-3)">vs 80.5 tok/s</span> <span class="badge b-cyan">+26.8%</span></span>
          </div>
          <div class="track-pair">
            <div class="t-row"><span class="t-lbl">Qwen4Flash</span><div class="rail"><div class="fill anim-bar" style="background: var(--cyan); inline-size: 100%"></div></div></div>
            <div class="t-row"><span class="t-lbl">mlx-serve</span><div class="rail"><div class="fill anim-bar" style="background: var(--mlx); inline-size: 78.9%"></div></div></div>
          </div>
        </div>

        <div class="duel">
          <div class="duel-top">
            <span class="duel-name">Long Prefill (~1.4K tok)</span>
            <span class="duel-stat"><strong style="color: var(--emerald)">1,036.4</strong> <span style="color: var(--ink-3)">vs 928.3 tok/s</span> <span class="badge b-emerald">+11.6%</span></span>
          </div>
          <div class="track-pair">
            <div class="t-row"><span class="t-lbl">Qwen4Flash</span><div class="rail"><div class="fill anim-bar" style="background: var(--emerald); inline-size: 100%"></div></div></div>
            <div class="t-row"><span class="t-lbl">mlx-serve</span><div class="rail"><div class="fill anim-bar" style="background: var(--mlx); inline-size: 89.6%"></div></div></div>
          </div>
        </div>

        <div class="duel">
          <div class="duel-top">
            <span class="duel-name">Long-Ctx Decode (1.4K)</span>
            <span class="duel-stat"><strong style="color: var(--violet)">92.1</strong> <span style="color: var(--ink-3)">vs 76.0 tok/s</span> <span class="badge b-violet">+21.1%</span></span>
          </div>
          <div class="track-pair">
            <div class="t-row"><span class="t-lbl">Qwen4Flash</span><div class="rail"><div class="fill anim-bar" style="background: var(--violet); inline-size: 100%"></div></div></div>
            <div class="t-row"><span class="t-lbl">mlx-serve</span><div class="rail"><div class="fill anim-bar" style="background: var(--mlx); inline-size: 82.6%"></div></div></div>
          </div>
        </div>

        <div class="duel">
          <div class="duel-top">
            <span class="duel-name">Raw Code Oracle (128t)</span>
            <span class="duel-stat"><strong style="color: var(--coral)">98.6</strong> <span style="color: var(--ink-3)">vs 60.0 tok/s</span> <span class="badge b-coral">+64.3%</span></span>
          </div>
          <div class="track-pair">
            <div class="t-row"><span class="t-lbl">Qwen4Flash</span><div class="rail"><div class="fill anim-bar" style="background: var(--coral); inline-size: 100%"></div></div></div>
            <div class="t-row"><span class="t-lbl">mlx-serve</span><div class="rail"><div class="fill anim-bar" style="background: var(--mlx); inline-size: 60.9%"></div></div></div>
          </div>
        </div>
      </div>
    </article>

    <!-- 5. LIVE 99.8% PEAK-BW TOKEN STREAM VISUALIZER -->
    <article class="panel">
      <div class="p-head">
        <h2 class="p-title">Single-CB Peak-BW Stream</h2>
        <span class="badge b-emerald">99.8% M1 Ultra BW</span>
      </div>

      <div class="stream-body">
        <div class="stream-lane">
          <div class="lane-head">
            <span style="font-weight: 600; color: var(--cyan)">Qwen4Flash · 1 CB/tok · 0 syncs</span>
            <span class="num" style="color: var(--cyan)" id="st-q4-cnt">32 / 32 tok · 9.80 ms/tok</span>
          </div>
          <div class="tok-grid" id="grid-q4" aria-label="Qwen4Flash token emission grid"></div>
        </div>

        <div class="stream-lane">
          <div class="lane-head">
            <span style="font-weight: 600; color: var(--ink-2)">mlx-serve 26.11 · 80.5 tok/s</span>
            <span class="num" style="color: var(--ink-2)" id="st-mlx-cnt">25 / 32 tok · 12.42 ms/tok</span>
          </div>
          <div class="tok-grid" id="grid-mlx" aria-label="mlx-serve token emission grid"></div>
        </div>

        <div class="bw-metrics">
          <div class="mm-box">
            <strong style="color: var(--cyan)">734.8 GB/s</strong>
            <span>Q8 GEMV (736.6 roof)</span>
          </div>
          <div class="mm-box">
            <strong style="color: var(--violet)">9.60 TFLOPS</strong>
            <span>AMX 64×64 K=32</span>
          </div>
          <div class="mm-box">
            <strong style="color: var(--emerald)">73.4 tok/s</strong>
            <span>Sustained @ 90K ctx</span>
          </div>
        </div>
      </div>
    </article>

    <!-- 6. WORKLOAD DECODE CURVE + ENGINE STACK -->
    <article class="panel">
      <div class="p-head">
        <h2 class="p-title">Decode Across Workloads</h2>
        <span class="badge b-coral">Qwen4Flash wins all 4</span>
      </div>

      <div class="scatter-wrap">
        <svg id="scatter-svg" viewBox="0 0 380 218" aria-label="Comparison chart of decode speed across Raw Oracle #1, Raw Code #2, Chat 256, and 1.4K Context for Qwen4Flash vs mlx-serve">
          <rect x="46" y="14" width="320" height="162" rx="8" fill="#090f17" stroke="#1d2b3c" stroke-width="1"/>
          <g stroke="#152130" stroke-width="1">
            <line x1="46" y1="54"  x2="366" y2="54"/>
            <line x1="46" y1="95"  x2="366" y2="95"/>
            <line x1="46" y1="136" x2="366" y2="136"/>
          </g>

          <!-- Legend cleanly placed in open lower-left space (zero overlap with 102.1 peak!) -->
          <circle cx="64" cy="160" r="4.5" fill="#22d3ee"/>
          <text x="73" y="164" font-size="11" fill="#e2e8f0" font-weight="600">Qwen4Flash</text>
          <circle cx="156" cy="160" r="4.5" fill="#64748b"/>
          <text x="165" y="164" font-size="11" fill="#94a3b8">mlx-serve</text>

          <!-- Y axis (0..120 tok/s -> y=176..14, scale = 1.35 px per tok/s) -->
          <text x="14" y="96" text-anchor="middle" font-size="11" fill="#8ca2ba" transform="rotate(-90 14 96)">Decode (tok/s ↑)</text>
          <g font-family="IBM Plex Mono, monospace" font-size="11" fill="#7f95ad" text-anchor="end">
            <text x="40" y="20">120</text>
            <text x="40" y="58">90</text>
            <text x="40" y="99">60</text>
            <text x="40" y="140">30</text>
          </g>

          <!-- X axis labels -->
          <g font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#8ca2ba" text-anchor="middle">
            <text x="90"  y="194">Oracle #1</text>
            <text x="168" y="194">Code #2</text>
            <text x="246" y="194">Chat 256</text>
            <text x="324" y="194">1.4K Ctx</text>
          </g>
          <text x="206" y="212" text-anchor="middle" font-size="10.5" fill="#7f95ad">Same checkpoint: Qwen4-35B-A3B-8bit · M1 Ultra</text>

          <!-- mlx-serve: 59.6 (y=96), 60.0 (y=95), 80.5 (y=67), 76.0 (y=73) -->
          <path d="M 90 96 L 168 95 L 246 67 L 324 73" fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="4 4" opacity="0.88"/>
          <circle cx="90"  cy="96" r="5" fill="#64748b" stroke="#0c121a" stroke-width="1.5"/>
          <circle cx="168" cy="95" r="5" fill="#64748b" stroke="#0c121a" stroke-width="1.5"/>
          <circle cx="246" cy="67" r="5" fill="#64748b" stroke="#0c121a" stroke-width="1.5"/>
          <circle cx="324" cy="73" r="5" fill="#64748b" stroke="#0c121a" stroke-width="1.5"/>
          <g font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#94a3b8" text-anchor="middle">
            <text x="90"  y="114">59.6</text>
            <text x="168" y="113">60.0</text>
            <text x="246" y="86">80.5</text>
            <text x="324" y="92">76.0</text>
          </g>

          <!-- Qwen4Flash: 97.8 (y=44), 98.6 (y=43), 102.1 (y=38), 92.1 (y=52) -->
          <path id="scatter-path" d="M 90 44 L 168 43 L 246 38 L 324 52" fill="none" stroke="#22d3ee" stroke-width="2.5"/>
          <circle id="pt-peak-ring" cx="246" cy="38" r="11" fill="rgba(34,211,238,0.2)"/>
          <circle cx="90"  cy="44" r="6" fill="#fb7185" stroke="#0c121a" stroke-width="1.8"/>
          <circle cx="168" cy="43" r="6" fill="#a78bfa" stroke="#0c121a" stroke-width="1.8"/>
          <circle cx="246" cy="38" r="6" fill="#22d3ee" stroke="#0c121a" stroke-width="1.8"/>
          <circle cx="324" cy="52" r="6" fill="#34d399" stroke="#0c121a" stroke-width="1.8"/>
          <g font-family="IBM Plex Mono, monospace" font-size="11" font-weight="700" text-anchor="middle">
            <text x="90"  y="34" fill="#fb7185">97.8</text>
            <text x="168" y="33" fill="#a78bfa">98.6</text>
            <text x="246" y="27" fill="#22d3ee">102.1</text>
            <text x="324" y="42" fill="#34d399">92.1</text>
          </g>
        </svg>

        <div class="stack-strip">
          <div class="st-chip">
            <span style="white-space:nowrap">RoofAI</span>
            <strong style="color: var(--cyan); white-space:nowrap">3.1m · 83.3 t/s</strong>
          </div>
          <div class="st-chip">
            <span style="white-space:nowrap">128K KV</span>
            <strong style="color: var(--emerald); white-space:nowrap">23.2 KB/tok</strong>
          </div>
        </div>
      </div>
    </article>

  </section>

</div>

<script>
(() => {
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let paused = prefersReduced;
  const btnPause = document.getElementById('btn-pause');
  const btnReplay = document.getElementById('btn-replay');

  function syncPause() { btnPause.textContent = paused ? 'Play' : 'Pause'; }
  syncPause();
  btnPause.addEventListener('click', () => { paused = !paused; syncPause(); });

  // 1. Concentric 1,000-Token Decode Race (exact measured Qwen4-35B-A3B-8bit!)
  const RINGS = [
    { id: 'arc-chat', tId: 't-chat', r: 58, dur: 9.80 },
    { id: 'arc-ctx',  tId: 't-ctx',  r: 78, dur: 10.86 },
    { id: 'arc-mlx',  tId: 't-mlx',  r: 98, dur: 12.42 }
  ];
  const RACE_MAX = 12.42;
  const RACE_SPD = 2.5;
  const RACE_HOLD = 2.4;
  let raceSim = prefersReduced ? RACE_MAX : 0.0;

  RINGS.forEach(c => {
    const el = document.getElementById(c.id);
    const circ = 2 * Math.PI * c.r;
    el.dataset.circ = circ;
    el.setAttribute('stroke-dasharray', circ.toFixed(2));
  });

  function renderRace(simSec) {
    let leadToks = 0;
    RINGS.forEach((c, idx) => {
      const el = document.getElementById(c.id);
      const circ = parseFloat(el.dataset.circ);
      const t = Math.min(simSec, c.dur);
      const f = t / c.dur;
      el.setAttribute('stroke-dashoffset', (circ * (1 - f)).toFixed(2));
      document.getElementById(c.tId).textContent = t.toFixed(1) + ' s';
      if (idx === 0) leadToks = Math.round(f * 1000);
    });
    document.getElementById('race-center').textContent = leadToks.toLocaleString();
  }
  renderRace(raceSim);

  // 2. Live Single-CB Peak-BW Token Stream Grid (102.07 vs 80.51 tok/s)
  const N_CELLS = 32;
  const gridQ4 = document.getElementById('grid-q4');
  const gridMlx = document.getElementById('grid-mlx');
  const q4Cells = [], mlxCells = [];
  for (let i = 0; i < N_CELLS; i++) {
    const a = document.createElement('div');
    a.className = 'tok-cell';
    gridQ4.appendChild(a);
    q4Cells.push(a);
    const b = document.createElement('div');
    b.className = 'tok-cell';
    gridMlx.appendChild(b);
    mlxCells.push(b);
  }
  const q4CntEl = document.getElementById('st-q4-cnt');
  const mlxCntEl = document.getElementById('st-mlx-cnt');

  const STREAM_CYCLE = 4.6;
  let streamT = prefersReduced ? 3.5 : 0.0;

  function renderStream(t) {
    const simMs = t * 115;
    const qToks = Math.min(N_CELLS, Math.floor(simMs / 9.80));
    const mToks = Math.min(N_CELLS, Math.floor(simMs / 12.42));

    for (let i = 0; i < N_CELLS; i++) {
      q4Cells[i].className = 'tok-cell' + (i < qToks ? ((i % 8 === 7) ? ' q4-hi' : ' q4-on') : '');
      mlxCells[i].className = 'tok-cell' + (i < mToks ? ' mlx-on' : '');
    }
    q4CntEl.textContent = `${qToks} / ${N_CELLS} tok · 9.80 ms/tok`;
    mlxCntEl.textContent = `${mToks} / ${N_CELLS} tok · 12.42 ms/tok`;
  }
  renderStream(streamT);

  // 3. Entry reveal animations
  const animBars = document.querySelectorAll('.anim-bar');
  const memInners = document.querySelectorAll('.mem-inner');
  const scatterPath = document.getElementById('scatter-path');
  const pathLen = scatterPath.getTotalLength();

  function triggerEntrance() {
    if (prefersReduced) return;
    animBars.forEach(b => {
      b.style.transition = 'none';
      b.style.transform = 'scaleX(0)';
    });
    memInners.forEach(c => {
      c.style.transition = 'none';
      c.style.transformBox = 'fill-box';
      c.style.transformOrigin = 'center';
      c.style.transform = 'scale(0.15)';
    });
    scatterPath.style.transition = 'none';
    scatterPath.style.strokeDasharray = `${pathLen}`;
    scatterPath.style.strokeDashoffset = `${pathLen}`;

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        animBars.forEach((b, i) => {
          b.style.transition = `transform 720ms cubic-bezier(0.16, 1, 0.3, 1) ${i * 50}ms`;
          b.style.transform = 'scaleX(1)';
        });
        memInners.forEach((c, i) => {
          c.style.transition = `transform 680ms cubic-bezier(0.16, 1, 0.3, 1) ${i * 65}ms`;
          c.style.transform = 'scale(1)';
        });
        scatterPath.style.transition = 'stroke-dashoffset 1100ms cubic-bezier(0.16, 1, 0.3, 1) 120ms';
        scatterPath.style.strokeDashoffset = '0';
        setTimeout(() => { scatterPath.style.strokeDasharray = 'none'; }, 1250);
      });
    });
  }
  triggerEntrance();

  // 4. Main RAF loop
  const peakRing = document.getElementById('pt-peak-ring');
  let lastTs = null;
  let clock = 0;

  btnReplay.addEventListener('click', () => {
    raceSim = 0;
    streamT = 0;
    renderRace(0);
    renderStream(0);
    triggerEntrance();
    if (paused) { paused = false; syncPause(); }
  });

  function tick(now) {
    if (lastTs === null) lastTs = now;
    const dt = Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;

    if (!paused) {
      clock += dt;

      raceSim += dt * RACE_SPD;
      if (raceSim > RACE_MAX + RACE_HOLD * RACE_SPD) raceSim = 0;
      renderRace(raceSim);

      streamT += dt;
      if (streamT > STREAM_CYCLE) streamT = 0;
      renderStream(streamT);

      const pulseR = 11 + 3.5 * (0.5 + 0.5 * Math.sin(clock * 3.0));
      peakRing.setAttribute('r', pulseR.toFixed(1));
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  // 5. Live /health telemetry pill (polls :8081 when running!)
  async function checkLiveServer() {
    const pill = document.getElementById('live-pill');
    const txt = document.getElementById('live-pill-text');
    try {
      const healthUrl = (location.protocol === 'http:' || location.protocol === 'https:')
        ? `${location.origin}/health`
        : 'http://127.0.0.1:8081/health';
      const res = await fetch(healthUrl, { signal: AbortSignal.timeout(900) });
      if (!res.ok) return;
      const j = await res.json();
      if (j.status === 'ready') {
        pill.dataset.live = 'ready';
        const ctx = j.max_ctx ? ` · ${Math.round(j.max_ctx / 1024)}K ctx` : '';
        const d = j.last_metrics && j.last_metrics.decode_tok_s > 0
          ? ` · last ${j.last_metrics.decode_tok_s.toFixed(1)} tok/s`
          : '';
        txt.textContent = `qwen4flash live · ${j.core_gb.toFixed(1)} GB${ctx}${d}`;
      }
    } catch {
      pill.dataset.live = 'offline';
      txt.textContent = 'M1 Ultra · 48 GPU · Metal 3.0 · 128 GB';
    }
  }
  checkLiveServer();
  setInterval(checkLiveServer, 5000);
})();
</script>
</body>
</html>
"""

OUT_PATH.write_text(HTML.replace("__MAC_STUDIO_DATA_URI__", IMG_DATA_URI), encoding="utf-8")
print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
