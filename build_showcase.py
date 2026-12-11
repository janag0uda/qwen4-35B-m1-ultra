#!/usr/bin/env python3
"""Build a distinct 16:9 Swiss/Braun editorial light-mode Qwen4Flash vs mlx-serve showcase.html."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "showcase.html"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Qwen4Flash vs mlx-serve — Bare-Metal M1 Ultra Telemetry</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    color-scheme: light;
    --paper: #f4f1ea;
    --sheet: #fffdf8;
    --recess: #ebe6db;
    --rule: #d5cebf;
    --rule-strong: #171512;

    --ink: #171512;
    --ink-2: #514b42;
    --ink-3: #756e62;

    --vermilion: #e03e1a;
    --vermilion-deep: #b82d0f;
    --vermilion-tint: #fdece7;
    --vermilion-line: #f3b5a4;

    --forest: #0f764b;
    --forest-tint: #e6f4ed;
    --forest-line: #9ed4ba;

    --cobalt: #1d4ed8;
    --cobalt-tint: #eaeffb;

    --stone: #989082;
    --stone-light: #d9d3c6;

    --font-display: "Space Grotesk", -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, monospace;

    --scrollbar-track: #ebe6db;
    --scrollbar-thumb: #a69f91;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
    accent-color: var(--vermilion);
  }

  @supports not (scrollbar-color: auto) {
    html { scrollbar-width: auto; }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: var(--scrollbar-track); }
    ::-webkit-scrollbar-thumb { background: var(--scrollbar-thumb); border-radius: 4px; }
  }

  *, *::before, *::after {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  ::selection {
    background: var(--vermilion);
    color: #fffdf8;
  }

  html, body {
    background: var(--paper);
    color: var(--ink);
    font-family: var(--font-display);
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }

  body {
    block-size: 100dvb;
    overflow: hidden;
    padding: 16px 22px 14px;
    display: flex;
    justify-content: center;
  }

  .sheet {
    inline-size: 100%;
    max-inline-size: 1440px;
    block-size: 100%;
    background: var(--sheet);
    border: 1.5px solid var(--rule-strong);
    display: grid;
    grid-template-rows: auto minmax(0, 1fr) auto;
    overflow: hidden;
  }

  .mono {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }

  /* ==================== MASTHEAD ==================== */
  .masthead {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 11px 20px;
    border-bottom: 1.5px solid var(--rule-strong);
    background: var(--paper);
  }

  .mast-left {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  .mark {
    inline-size: 24px;
    block-size: 24px;
    background: var(--vermilion);
    color: #fffdf8;
    font-family: var(--font-mono);
    font-weight: 700;
    font-size: 0.82rem;
    display: grid;
    place-items: center;
    letter-spacing: -0.04em;
  }

  .wordmark {
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ink);
  }

  .spec-sep {
    color: var(--rule);
    font-family: var(--font-mono);
  }

  .spec-tag {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--ink-2);
    letter-spacing: 0.01em;
  }

  .mast-right {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .live-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 10px;
    border: 1px solid var(--rule);
    background: var(--sheet);
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--ink-2);
  }

  .live-dot {
    inline-size: 7px;
    block-size: 7px;
    border-radius: 50%;
    background: var(--stone);
  }

  .live-chip[data-live="ready"] {
    border-color: var(--forest-line);
    background: var(--forest-tint);
    color: var(--forest);
  }

  .live-chip[data-live="ready"] .live-dot {
    background: var(--forest);
  }

  .btn {
    appearance: none;
    border: 1px solid var(--rule-strong);
    background: var(--sheet);
    color: var(--ink);
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 600;
    padding: 4px 11px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: background-color 120ms ease, color 120ms ease;
  }

  .btn:hover {
    background: var(--ink);
    color: var(--sheet);
  }

  .btn:focus-visible {
    outline: 2px solid var(--vermilion);
    outline-offset: 2px;
  }

  /* ==================== MAIN BROADSHEET SPLIT ==================== */
  .main-grid {
    display: grid;
    grid-template-columns: 44.5% 55.5%;
    min-block-size: 0;
  }

  /* ---- LEFT COLUMN: HERO METRIC + DRAG STRIP + ROOFLINE ---- */
  .col-left {
    border-right: 1.5px solid var(--rule-strong);
    display: grid;
    grid-template-rows: auto minmax(0, 1fr) auto;
    min-block-size: 0;
  }

  .hero-block {
    padding: 18px 22px 16px;
    border-bottom: 1px solid var(--rule);
  }

  .hero-title {
    font-size: 1.52rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.12;
    color: var(--ink);
  }

  .hero-title .accent {
    color: var(--vermilion);
  }

  .hero-sub {
    margin-top: 5px;
    font-size: 0.85rem;
    color: var(--ink-2);
    line-height: 1.38;
  }

  .mega-row {
    margin-top: 14px;
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
  }

  .mega-num {
    font-family: var(--font-mono);
    font-size: clamp(2.6rem, 3.6vw, 3.45rem);
    font-weight: 700;
    letter-spacing: -0.04em;
    line-height: 0.96;
    color: var(--ink);
  }

  .mega-unit {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--ink-3);
    margin-left: 3px;
  }

  .delta-stamp {
    font-family: var(--font-mono);
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--sheet);
    background: var(--vermilion);
    padding: 5px 10px;
    white-space: nowrap;
  }

  .mini-trio {
    margin-top: 14px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    border-top: 1px solid var(--rule);
    border-left: 1px solid var(--rule);
  }

  .mini-cell {
    padding: 8px 10px;
    border-right: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
    background: var(--paper);
  }

  .mini-cell strong {
    display: block;
    font-family: var(--font-mono);
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--ink);
  }

  .mini-cell span {
    display: block;
    font-size: 0.72rem;
    color: var(--ink-2);
    margin-top: 2px;
  }

  /* ---- DRAG-STRIP 1,000-TOKEN CHRONOMETER ---- */
  .race-block {
    padding: 15px 22px;
    border-bottom: 1px solid var(--rule);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-block-size: 0;
  }

  .sec-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 10px;
  }

  .sec-title {
    font-size: 0.94rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }

  .sec-meta {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--vermilion-deep);
  }

  .ruler {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--ink-3);
    padding-bottom: 4px;
    border-bottom: 1px solid var(--rule);
    margin-top: 8px;
    margin-right: 96px;
  }

  .lane-stack {
    display: flex;
    flex-direction: column;
    gap: 12px;
    margin-top: 10px;
  }

  .drag-lane {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .drag-meta {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.78rem;
  }

  .drag-name {
    font-weight: 700;
    color: var(--ink);
  }

  .drag-name.muted {
    font-weight: 600;
    color: var(--ink-2);
  }

  .drag-readout {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    font-weight: 700;
  }

  .drag-row {
    display: grid;
    grid-template-columns: 1fr 88px;
    align-items: center;
    gap: 8px;
  }

  .drag-rail {
    position: relative;
    block-size: 20px;
    background: var(--recess);
    border: 1px solid var(--rule);
    overflow: hidden;
  }

  .drag-fill {
    position: absolute;
    inset-block: 0;
    inset-inline-start: 0;
    inline-size: 0%;
  }

  .drag-fill.q4 { background: var(--vermilion); }
  .drag-fill.q4c { background: var(--cobalt); }
  .drag-fill.mlx { background: var(--stone); }

  .drag-tag {
    font-family: var(--font-mono);
    font-size: 0.71rem;
    font-weight: 700;
    color: var(--ink-2);
    text-align: right;
    white-space: nowrap;
  }

  .drag-tag.done {
    color: var(--forest);
  }

  .race-footer {
    margin-top: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--ink-2);
  }

  .race-lead {
    color: var(--vermilion);
    font-weight: 700;
  }

  /* ---- ROOFLINE BANDWIDTH GAUGE ---- */
  .roof-block {
    padding: 14px 22px 16px;
    background: var(--paper);
  }

  .roof-bar-wrap {
    margin-top: 9px;
    position: relative;
    block-size: 24px;
    background: var(--recess);
    border: 1px solid var(--rule-strong);
  }

  .roof-fill {
    block-size: 100%;
    inline-size: 99.75%;
    background: var(--forest);
    transform-origin: left center;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-inline: 10px;
    color: #fffdf8;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 700;
  }

  .roof-sub {
    margin-top: 6px;
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--ink-2);
  }

  /* ---- RIGHT COLUMN: 4/4 BARS + MEMORY SPLIT + LIVE TYPING RACE ---- */
  .col-right {
    display: grid;
    grid-template-rows: auto auto minmax(0, 1fr);
    min-block-size: 0;
  }

  /* 1. 4-WORKLOAD COMPARISON LEDGER */
  .bench-block {
    padding: 15px 22px 14px;
    border-bottom: 1px solid var(--rule);
  }

  .bench-list {
    margin-top: 10px;
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px 18px;
  }

  .b-item {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .b-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 6px;
  }

  .b-name {
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--ink);
  }

  .b-delta {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--vermilion);
    background: var(--vermilion-tint);
    border: 1px solid var(--vermilion-line);
    padding: 1px 6px;
  }

  .b-row {
    display: grid;
    grid-template-columns: 74px 1fr 78px;
    align-items: center;
    gap: 8px;
  }

  .b-eng {
    font-family: var(--font-mono);
    font-size: 0.71rem;
    color: var(--ink-2);
  }

  .b-rail {
    block-size: 9px;
    background: var(--recess);
    overflow: hidden;
  }

  .b-fill {
    block-size: 100%;
    transform-origin: left center;
  }

  .b-val {
    font-family: var(--font-mono);
    font-size: 0.73rem;
    font-weight: 700;
    text-align: right;
    color: var(--ink);
  }

  .b-val.muted {
    font-weight: 500;
    color: var(--ink-3);
  }

  /* 2. MEMORY ARCHITECTURE STACKED STRIP */
  .mem-block {
    padding: 13px 22px 14px;
    border-bottom: 1px solid var(--rule);
    background: var(--paper);
  }

  .mem-rows {
    margin-top: 9px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .mem-row {
    display: grid;
    grid-template-columns: 108px 1fr 122px;
    align-items: center;
    gap: 10px;
  }

  .mem-lbl {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--ink);
  }

  .mem-lbl.muted {
    font-weight: 500;
    color: var(--ink-2);
  }

  .mem-track {
    block-size: 22px;
    background: var(--recess);
    border: 1px solid var(--rule);
    display: flex;
    overflow: hidden;
  }

  .seg {
    block-size: 100%;
    display: flex;
    align-items: center;
    padding-inline: 8px;
    font-family: var(--font-mono);
    font-size: 0.69rem;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
  }

  .seg-mlx { background: var(--stone); color: #fffdf8; }
  .seg-core { background: var(--ink); color: #fffdf8; }
  .seg-kv { background: var(--cobalt); color: #fffdf8; justify-content: center; padding-inline: 4px; }
  .seg-ple {
    background: repeating-linear-gradient(
      -45deg,
      #f6f2e9,
      #f6f2e9 5px,
      #e6dfd1 5px,
      #e6dfd1 10px
    );
    color: var(--ink-2);
    border-left: 1px dashed var(--ink-3);
  }

  .mem-stat {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 700;
    text-align: right;
  }

  /* 3. LIVE SIDE-BY-SIDE CODE GENERATION RACE */
  .type-block {
    padding: 14px 22px 15px;
    display: flex;
    flex-direction: column;
    min-block-size: 0;
  }

  .type-grid {
    margin-top: 9px;
    flex: 1;
    min-block-size: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }

  .term-pane {
    border: 1px solid var(--rule);
    background: #171512;
    color: #f4f1ea;
    display: flex;
    flex-direction: column;
    min-block-size: 0;
    overflow: hidden;
  }

  .term-pane.win {
    border-color: var(--vermilion);
    border-width: 1.5px;
  }

  .term-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 10px;
    border-bottom: 1px solid #2d2924;
    font-family: var(--font-mono);
    font-size: 0.71rem;
  }

  .term-tag-q4 {
    color: #ff6b47;
    font-weight: 700;
  }

  .term-tag-mlx {
    color: #a8a093;
    font-weight: 600;
  }

  .term-stat {
    color: #d6cfc2;
    font-weight: 600;
  }

  .term-stat.done {
    color: #4ade80;
  }

  .term-code {
    flex: 1;
    min-block-size: 0;
    padding: 9px 11px;
    font-family: var(--font-mono);
    font-size: 0.73rem;
    line-height: 1.44;
    white-space: pre-wrap;
    overflow: hidden;
    color: #ede8dd;
  }

  .cursor {
    display: inline-block;
    inline-size: 7px;
    block-size: 13px;
    background: #ff6b47;
    vertical-align: -2px;
    margin-left: 1px;
  }

  .cursor.mlx {
    background: #989082;
  }

  /* ==================== FOOTER SPEC LEDGER ==================== */
  .ledger {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    border-top: 1.5px solid var(--rule-strong);
    background: var(--paper);
  }

  .l-cell {
    padding: 8px 18px;
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    border-right: 1px solid var(--rule);
    font-family: var(--font-mono);
    font-size: 0.74rem;
  }

  .l-cell:last-child { border-right: none; }
  .l-cell span { color: var(--ink-3); }
  .l-cell strong { color: var(--ink); font-weight: 700; }

  /* Responsive fallback for narrow viewports */
  @media (max-width: 1120px), (max-height: 700px) {
    body { block-size: auto; min-block-size: 100dvb; overflow: auto; padding: 10px; }
    .sheet { block-size: auto; grid-template-rows: auto auto auto; }
    .main-grid { grid-template-columns: 1fr; }
    .col-left { border-right: none; border-bottom: 1.5px solid var(--rule-strong); }
    .ledger { grid-template-columns: repeat(2, 1fr); }
    .type-grid { grid-template-columns: 1fr; }
    .term-pane { min-block-size: 170px; }
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      transition-duration: 0.01ms !important;
      animation-duration: 0.01ms !important;
    }
  }

  @media (forced-colors: active) {
    .sheet, .btn, .live-chip, .drag-rail, .mem-track, .term-pane {
      border: 1px solid CanvasText;
    }
  }
</style>
</head>
<body>
<main class="sheet">

  <!-- MASTHEAD -->
  <header class="masthead">
    <div class="mast-left">
      <div class="mark" aria-hidden="true">Q4</div>
      <span class="wordmark">Qwen4Flash</span>
      <span class="spec-sep">/</span>
      <span class="spec-tag">Qwen4-35B-A3B-8bit · Apple M1 Ultra · Bare-Metal Metal 3.0</span>
    </div>
    <div class="mast-right">
      <div class="live-chip" id="live-chip" data-live="offline">
        <span class="live-dot" aria-hidden="true"></span>
        <span id="live-text">M1 Ultra · 48 GPU · 128 GB</span>
      </div>
      <button type="button" class="btn" id="btn-replay">Replay</button>
      <button type="button" class="btn" id="btn-pause">Pause</button>
    </div>
  </header>

  <!-- MAIN BROADSHEET -->
  <div class="main-grid">

    <!-- LEFT COLUMN -->
    <section class="col-left" aria-label="Headline throughput, 1,000-token drag race, and M1 Ultra memory roofline">

      <!-- 1. HERO STATEMENT -->
      <div class="hero-block">
        <h1 class="hero-title"><span class="accent">Qwen4Flash</span> beats mlx-serve on every benchmark.</h1>
        <p class="hero-sub">Zero-dependency C++/Metal 3.0 engine built for one model on one chip — 64B-aligned arenas, 0-syscall mmap PLE streaming, and 64×64 AMX prefill.</p>

        <div class="mega-row">
          <div class="mega-num">102.1<span class="mega-unit">tok/s</span></div>
          <div class="delta-stamp">+26.8% vs mlx-serve</div>
        </div>

        <div class="mini-trio">
          <div class="mini-cell">
            <strong>1,036 tok/s</strong>
            <span>1.4K prefill (+11.6%)</span>
          </div>
          <div class="mini-cell">
            <strong style="color: var(--forest)">37.25 GB</strong>
            <span>Core RAM (−37%)</span>
          </div>
          <div class="mini-cell">
            <strong style="color: var(--cobalt)">73.4 tok/s</strong>
            <span>Sustained @ 90K ctx</span>
          </div>
        </div>
      </div>

      <!-- 2. HORIZONTAL DRAG-STRIP 1,000-TOKEN CHRONOMETER -->
      <div class="race-block">
        <div class="sec-head">
          <h2 class="sec-title">1,000-Token Decode Chronometer</h2>
          <span class="sec-meta" id="race-tok-readout">0 / 1,000 tok</span>
        </div>

        <div class="ruler" aria-hidden="true">
          <span>0</span><span>250</span><span>500</span><span>750</span><span>1,000 tok</span>
        </div>

        <div class="lane-stack">
          <div class="drag-lane">
            <div class="drag-meta">
              <span class="drag-name">Qwen4Flash · Chat 256 steady</span>
              <span class="drag-readout" style="color: var(--vermilion)" id="rt-q4">0.00 s · 102.1 tok/s</span>
            </div>
            <div class="drag-row">
              <div class="drag-rail"><div class="drag-fill q4" id="rf-q4"></div></div>
              <span class="drag-tag" id="rp-q4">0 tok</span>
            </div>
          </div>

          <div class="drag-lane">
            <div class="drag-meta">
              <span class="drag-name">Qwen4Flash · 1.4K long context</span>
              <span class="drag-readout" style="color: var(--cobalt)" id="rt-q4c">0.00 s · 92.1 tok/s</span>
            </div>
            <div class="drag-row">
              <div class="drag-rail"><div class="drag-fill q4c" id="rf-q4c"></div></div>
              <span class="drag-tag" id="rp-q4c">0 tok</span>
            </div>
          </div>

          <div class="drag-lane">
            <div class="drag-meta">
              <span class="drag-name muted">mlx-serve 26.11 · Chat 256 baseline</span>
              <span class="drag-readout" style="color: var(--ink-2)" id="rt-mlx">0.00 s · 80.5 tok/s</span>
            </div>
            <div class="drag-row">
              <div class="drag-rail"><div class="drag-fill mlx" id="rf-mlx"></div></div>
              <span class="drag-tag" id="rp-mlx">0 tok</span>
            </div>
          </div>
        </div>

        <div class="race-footer">
          <span>Same Qwen4-35B-A3B-8bit checkpoint · 2× playback</span>
          <span class="race-lead" id="race-delta">Lead: +0.00 s</span>
        </div>
      </div>

      <!-- 3. HARDWARE BANDWIDTH ROOFLINE GAUGE -->
      <div class="roof-block">
        <div class="sec-head">
          <h2 class="sec-title">M1 Ultra Q8 GEMV Memory Roofline</h2>
          <span class="mono" style="font-size: 0.76rem; font-weight: 700; color: var(--forest)">99.8% of silicon peak</span>
        </div>
        <div class="roof-bar-wrap">
          <div class="roof-fill anim-bar">
            <span>LM_HEAD Q8 GEMV (half4 + uint4, 0 barriers)</span>
            <span>734.8 / 736.6 GB/s</span>
          </div>
        </div>
        <div class="roof-sub">
          <span>Raw M1 Ultra Metal uint4 read: 736.6 GB/s</span>
          <span>1 single CB/tok · 0 CPU syncs</span>
        </div>
      </div>

    </section>

    <!-- RIGHT COLUMN -->
    <section class="col-right" aria-label="Head-to-head workloads, memory architecture, and live code generation race">

      <!-- 1. 4/4 HEAD-TO-HEAD WORKLOAD COMPARISON -->
      <div class="bench-block">
        <div class="sec-head">
          <h2 class="sec-title">Head-to-Head vs mlx-serve (4 / 4 Sweep)</h2>
          <span class="mono" style="font-size: 0.74rem; color: var(--ink-3)">Higher is faster ↑</span>
        </div>

        <div class="bench-list">
          <div class="b-item">
            <div class="b-top"><span class="b-name">Chat 256 Decode</span><span class="b-delta">+26.8%</span></div>
            <div class="b-row">
              <span class="b-eng">Qwen4Flash</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:100%; background: var(--vermilion)"></div></div>
              <span class="b-val">102.1 t/s</span>
            </div>
            <div class="b-row">
              <span class="b-eng">mlx-serve</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:78.9%; background: var(--stone)"></div></div>
              <span class="b-val muted">80.5 t/s</span>
            </div>
          </div>

          <div class="b-item">
            <div class="b-top"><span class="b-name">Long Prefill (~1.4K)</span><span class="b-delta">+11.6%</span></div>
            <div class="b-row">
              <span class="b-eng">Qwen4Flash</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:100%; background: var(--cobalt)"></div></div>
              <span class="b-val">1,036 t/s</span>
            </div>
            <div class="b-row">
              <span class="b-eng">mlx-serve</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:89.6%; background: var(--stone)"></div></div>
              <span class="b-val muted">928 t/s</span>
            </div>
          </div>

          <div class="b-item">
            <div class="b-top"><span class="b-name">Long-Ctx Decode (1.4K)</span><span class="b-delta">+21.1%</span></div>
            <div class="b-row">
              <span class="b-eng">Qwen4Flash</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:100%; background: var(--forest)"></div></div>
              <span class="b-val">92.1 t/s</span>
            </div>
            <div class="b-row">
              <span class="b-eng">mlx-serve</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:82.6%; background: var(--stone)"></div></div>
              <span class="b-val muted">76.0 t/s</span>
            </div>
          </div>

          <div class="b-item">
            <div class="b-top"><span class="b-name">Raw Code Oracle (128t)</span><span class="b-delta">+64.3%</span></div>
            <div class="b-row">
              <span class="b-eng">Qwen4Flash</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:100%; background: var(--vermilion)"></div></div>
              <span class="b-val">98.6 t/s</span>
            </div>
            <div class="b-row">
              <span class="b-eng">mlx-serve</span>
              <div class="b-rail"><div class="b-fill anim-bar" style="inline-size:60.9%; background: var(--stone)"></div></div>
              <span class="b-val muted">60.0 t/s</span>
            </div>
          </div>
        </div>
      </div>

      <!-- 2. STACKED MEMORY ARCHITECTURE DIAGRAM -->
      <div class="mem-block">
        <div class="sec-head">
          <h2 class="sec-title">Unified Memory Footprint (Zero-Syscall PLE Streaming)</h2>
          <span class="mono" style="font-size: 0.74rem; font-weight: 700; color: var(--forest)">−21.76 GB saved from RAM</span>
        </div>

        <div class="mem-rows">
          <div class="mem-row">
            <span class="mem-lbl muted">mlx-serve full</span>
            <div class="mem-track">
              <div class="seg seg-mlx anim-bar" style="inline-size: 95%">~59.0 GB full checkpoint + 16 PLE tables in RAM</div>
            </div>
            <span class="mem-stat" style="color: var(--ink-2)">~59.0 GB RAM</span>
          </div>

          <div class="mem-row">
            <span class="mem-lbl">Qwen4Flash</span>
            <div class="mem-track">
              <div class="seg seg-core anim-bar" style="inline-size: 59%">37.25 GB core weights</div>
              <div class="seg seg-kv anim-bar" style="inline-size: 9%">3G KV</div>
              <div class="seg seg-ple" style="inline-size: 32%">21.8 GB PLE (SSD)</div>
            </div>
            <span class="mem-stat" style="color: var(--forest)">37.25 GB core</span>
          </div>
        </div>
      </div>

      <!-- 3. LIVE SIDE-BY-SIDE CODE STREAMING RACE -->
      <div class="type-block">
        <div class="sec-head">
          <h2 class="sec-title">Live Output Race — Same LIS Prompt</h2>
          <span class="mono" style="font-size: 0.73rem; color: var(--ink-2)">9.80 ms/tok vs 12.42 ms/tok</span>
        </div>

        <div class="type-grid">
          <div class="term-pane win" id="pane-q4">
            <div class="term-head">
              <span class="term-tag-q4">QWEN4FLASH · 102.1 tok/s</span>
              <span class="term-stat" id="code-stat-q4">0 tok · 0.00 s</span>
            </div>
            <div class="term-code" id="code-q4"></div>
          </div>

          <div class="term-pane" id="pane-mlx">
            <div class="term-head">
              <span class="term-tag-mlx">MLX-SERVE · 80.5 tok/s</span>
              <span class="term-stat" id="code-stat-mlx">0 tok · 0.00 s</span>
            </div>
            <div class="term-code" id="code-mlx"></div>
          </div>
        </div>
      </div>

    </section>

  </div>

  <!-- FOOTER SPEC LEDGER -->
  <footer class="ledger">
    <div class="l-cell"><span>BINARY</span><strong>260 KB · 0 deps</strong></div>
    <div class="l-cell"><span>AMX PREFILL</span><strong>9.60 TFLOPS (64×64)</strong></div>
    <div class="l-cell"><span>90K ENDURANCE</span><strong>73.4 tok/s (20.4m)</strong></div>
    <div class="l-cell"><span>ROOFAI (HIGH)</span><strong>3.1m · 83.3 tok/s</strong></div>
  </footer>

</main>

<script>
(() => {
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let paused = prefersReduced;
  const btnPause = document.getElementById('btn-pause');
  const btnReplay = document.getElementById('btn-replay');

  function syncPause() { btnPause.textContent = paused ? 'Play' : 'Pause'; }
  syncPause();
  btnPause.addEventListener('click', () => { paused = !paused; syncPause(); });

  // 1. Horizontal 1,000-Token Drag-Strip Chronometer (measured exact durations)
  const LANES = [
    { fill: 'rf-q4',  time: 'rt-q4',  pos: 'rp-q4',  dur: 9.80,  tps: '102.1' },
    { fill: 'rf-q4c', time: 'rt-q4c', pos: 'rp-q4c', dur: 10.86, tps: '92.1'  },
    { fill: 'rf-mlx', time: 'rt-mlx', pos: 'rp-mlx', dur: 12.42, tps: '80.5'  },
  ];
  const RACE_MAX = 12.42;
  const RACE_SPD = 2.15;
  const RACE_HOLD = 2.6;
  let raceSim = prefersReduced ? RACE_MAX : 0.0;

  function renderRace(sim) {
    let q4Toks = 0;
    LANES.forEach((l, i) => {
      const t = Math.min(sim, l.dur);
      const frac = t / l.dur;
      const toks = Math.round(frac * 1000);
      document.getElementById(l.fill).style.inlineSize = `${(frac * 100).toFixed(2)}%`;
      document.getElementById(l.time).textContent = `${t.toFixed(2)} s · ${l.tps} tok/s`;
      const posEl = document.getElementById(l.pos);
      posEl.textContent = toks >= 1000 ? 'DONE · 1,000' : `${toks} tok`;
      posEl.className = 'drag-tag' + (toks >= 1000 ? ' done' : '');
      if (i === 0) q4Toks = toks;
    });
    document.getElementById('race-tok-readout').textContent = `${q4Toks.toLocaleString()} / 1,000 tok`;
    const mlxNow = Math.min(sim, 12.42);
    const q4Now = Math.min(sim, 9.80);
    const lead = Math.max(0, mlxNow - q4Now);
    document.getElementById('race-delta').textContent =
      sim >= 9.80 ? `Qwen4Flash finished +${lead.toFixed(2)} s ahead` : `Lead: +${Math.round((sim / 9.80 - sim / 12.42) * 1000)} tok`;
  }
  renderRace(raceSim);

  // 2. Live Side-by-Side Code Typing Race (exact Qwen4-35B-A3B LIS output at 102.1 vs 80.5 tok/s)
  const CODE_SAMPLE =
`from bisect import bisect_left

def lis_length(nums: list[int]) -> int:
    tails: list[int] = []
    for x in nums:
        i = bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)

# Patience sorting: O(n log n) time, O(n) space`;

  const CHARS_PER_TOK = 3.6;
  const TOTAL_TOKS = Math.round(CODE_SAMPLE.length / CHARS_PER_TOK);
  // Synchronized with the 1,000-token race cycle (Qwen4Flash finishes at sim=9.80s, mlx-serve at sim=12.42s)
  const Q4_SIM_DUR = 9.80;
  const MLX_SIM_DUR = 12.42;

  const elCodeQ4 = document.getElementById('code-q4');
  const elCodeMlx = document.getElementById('code-mlx');
  const elStatQ4 = document.getElementById('code-stat-q4');
  const elStatMlx = document.getElementById('code-stat-mlx');

  function renderTyping(sim) {
    const fQ4 = Math.min(1, Math.max(0, sim / Q4_SIM_DUR));
    const fMlx = Math.min(1, Math.max(0, sim / MLX_SIM_DUR));
    const nQ4 = Math.floor(fQ4 * CODE_SAMPLE.length);
    const nMlx = Math.floor(fMlx * CODE_SAMPLE.length);
    const doneQ4 = fQ4 >= 1;
    const doneMlx = fMlx >= 1;

    elCodeQ4.textContent = CODE_SAMPLE.slice(0, nQ4);
    if (!doneQ4) {
      const c = document.createElement('span');
      c.className = 'cursor';
      elCodeQ4.appendChild(c);
    }

    elCodeMlx.textContent = CODE_SAMPLE.slice(0, nMlx);
    if (!doneMlx) {
      const c = document.createElement('span');
      c.className = 'cursor mlx';
      elCodeMlx.appendChild(c);
    }

    const tokQ4 = Math.round(fQ4 * TOTAL_TOKS);
    const tokMlx = Math.round(fMlx * TOTAL_TOKS);
    const realQ4 = (tokQ4 / 102.07).toFixed(2);
    const realMlx = (tokMlx / 80.51).toFixed(2);

    elStatQ4.textContent = doneQ4 ? `DONE · ${TOTAL_TOKS} tok · ${(TOTAL_TOKS / 102.07).toFixed(2)} s` : `${tokQ4} tok · ${realQ4} s`;
    elStatQ4.className = 'term-stat' + (doneQ4 ? ' done' : '');

    elStatMlx.textContent = doneMlx ? `DONE · ${TOTAL_TOKS} tok · ${(TOTAL_TOKS / 80.51).toFixed(2)} s` : `${tokMlx} tok · ${realMlx} s`;
    elStatMlx.className = 'term-stat' + (doneMlx ? ' done' : '');
  }
  renderTyping(raceSim);

  // 3. Crisp authored bar entrance
  const animBars = document.querySelectorAll('.anim-bar');
  function triggerEntrance() {
    if (prefersReduced) return;
    animBars.forEach(b => {
      b.style.transition = 'none';
      b.style.transform = 'scaleX(0)';
    });
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        animBars.forEach((b, i) => {
          b.style.transition = `transform 720ms cubic-bezier(0.16, 1, 0.3, 1) ${i * 42}ms`;
          b.style.transform = 'scaleX(1)';
        });
      });
    });
  }
  triggerEntrance();

  btnReplay.addEventListener('click', () => {
    raceSim = 0;
    renderRace(0);
    renderTyping(0);
    triggerEntrance();
    if (paused) { paused = false; syncPause(); }
  });

  let lastTs = null;
  function tick(now) {
    if (lastTs === null) lastTs = now;
    const dt = Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;

    if (!paused) {
      raceSim += dt * RACE_SPD;
      if (raceSim > RACE_MAX + RACE_HOLD * RACE_SPD) raceSim = 0;
      renderRace(raceSim);
      renderTyping(raceSim);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  // 4. Live :8081/health telemetry pill
  async function checkLive() {
    const chip = document.getElementById('live-chip');
    const txt = document.getElementById('live-text');
    try {
      const url = (location.protocol === 'http:' || location.protocol === 'https:')
        ? `${location.origin}/health`
        : 'http://127.0.0.1:8081/health';
      const r = await fetch(url, { signal: AbortSignal.timeout(900) });
      if (!r.ok) return;
      const j = await r.json();
      if (j.status === 'ready') {
        chip.dataset.live = 'ready';
        txt.textContent = `LIVE :8081 · ${j.core_gb.toFixed(1)} GB · ${Math.round(j.max_ctx / 1024)}K ctx`;
      }
    } catch {
      chip.dataset.live = 'offline';
      txt.textContent = 'M1 Ultra · 48 GPU · 128 GB';
    }
  }
  checkLive();
  setInterval(checkLive, 5000);
})();
</script>
</body>
</html>
"""

OUT_PATH.write_text(HTML, encoding="utf-8")
print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
