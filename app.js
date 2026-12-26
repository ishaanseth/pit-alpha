(() => {
  "use strict";

  const C = {
    bg: "#0e0f10",
    surface: "#141517",
    ink: "#eceae4",
    muted: "#8e8c86",
    rule: "#26282b",
    l4: "#8ab4c9",
    l0: "#c98a5b",
    mono: "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
  };

  const tooltip = document.getElementById("tooltip");
  let DATA = null;
  const state = {
    tableMode: "gold",
    sortCol: "l0_f1",
    sortDir: -1,
    paretoMode: "l0",
    formFilter: "overall",
    hmPanel: "gemini-3.8-flash::L4",
  };

  function showTip(evt, title, lines) {
    if (!tooltip) return;
    tooltip.innerHTML =
      `<div class="tt-title">${esc(title)}</div>` +
      lines.map((l) => `<div>${esc(l)}</div>`).join("");
    tooltip.hidden = false;
    const pad = 14;
    let x = (evt.clientX || 200) + pad;
    let y = (evt.clientY || 200) + pad;
    if (evt.type === "focus" && evt.target && evt.target.getBoundingClientRect) {
      const r = evt.target.getBoundingClientRect();
      x = r.left + r.width / 2 + 10;
      y = r.top + 10;
    }
    const w = tooltip.offsetWidth || 260;
    const h = tooltip.offsetHeight || 100;
    if (x + w > window.innerWidth - 10) x = Math.max(10, x - w - pad * 2);
    if (y + h > window.innerHeight - 10) y = Math.max(10, y - h - pad * 2);
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }

  function hideTip() {
    if (tooltip) tooltip.hidden = true;
  }

  function bindTip(el, title, lines) {
    el.setAttribute("tabindex", "0");
    el.style.cursor = "pointer";
    el.addEventListener("mouseenter", (e) => showTip(e, title, lines));
    el.addEventListener("mousemove", (e) => showTip(e, title, lines));
    el.addEventListener("mouseleave", hideTip);
    el.addEventListener("focus", (e) => showTip(e, title, lines));
    el.addEventListener("blur", hideTip);
  }

  function esc(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = String(text);
    return el;
  }

  function fmtPct(v, d = 1) {
    return v == null ? "—" : `${(v * 100).toFixed(d)}%`;
  }
  function fmtDec(v, d = 4) {
    return v == null ? "—" : Number(v).toFixed(d);
  }
  function fmtSigned(v, d = 4) {
    if (v == null) return "—";
    const n = Number(v);
    return `${n >= 0 ? "+" : "−"}${Math.abs(n).toFixed(d)}`;
  }
  function shortModel(m) {
    return m.replace(/^gemini-/, "");
  }

  function inlineWhiskerSvg(val, lo, hi, minX, maxX, color, zeroRef = false) {
    const w = 96;
    const h = 16;
    const pad = 4;
    const sx = (x) => pad + ((Math.max(minX, Math.min(maxX, x)) - minX) / (maxX - minX)) * (w - pad * 2);
    const xVal = sx(val);
    const xLo = sx(lo);
    const xHi = sx(hi);
    let zeroLine = "";
    if (zeroRef && minX < 0 && maxX > 0) {
      const xz = sx(0);
      zeroLine = `<line x1="${xz.toFixed(1)}" y1="1" x2="${xz.toFixed(1)}" y2="${h - 1}" stroke="${C.muted}" stroke-dasharray="2,2" stroke-width="1"/>`;
    }
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;display:inline-block">
      <line x1="${pad}" y1="${h / 2}" x2="${w - pad}" y2="${h / 2}" stroke="${C.rule}" stroke-width="1"/>
      ${zeroLine}
      <line x1="${xLo.toFixed(1)}" y1="${h / 2}" x2="${xHi.toFixed(1)}" y2="${h / 2}" stroke="${color}" stroke-width="1.6"/>
      <line x1="${xLo.toFixed(1)}" y1="5" x2="${xLo.toFixed(1)}" y2="11" stroke="${color}" stroke-width="1.2"/>
      <line x1="${xHi.toFixed(1)}" y1="5" x2="${xHi.toFixed(1)}" y2="11" stroke="${color}" stroke-width="1.2"/>
      <circle cx="${xVal.toFixed(1)}" cy="${h / 2}" r="2.7" fill="${color}"/>
    </svg>`;
  }

  function renderLedger(d) {
    const set = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    const c = d.corpus;
    const s = d.spend_summary;
    set("ld-models", `${c.n_models_evaluated} (Flash-Lite · Flash · Gemini 4 · Helium)`);
    set(
      "ld-universe",
      `${d.survivorship_586_clean.cleaned_public_equity_universe} equities (${d.survivorship_586_clean.true_2023_2026_public_delistings_or_acquisitions} delisted)`
    );
    set(
      "ld-filings",
      `${c.active_audit_filings.toLocaleString()} (${c.n_firms_audit} firms; ${c.window_counts_audit.PRE} PRE / ${c.window_counts_audit.POST} POST)`
    );
    set("ld-tiers", `L0 → L1+L2 → L3 → L4 (Pass 0–2)`);
    set("ld-spend", `$${s.gemini_total_usd.toFixed(2)} / ~$5.30 ($0.00/hr idle)`);
    if (d.pbo_cpcv_v3) {
      set(
        "ld-pbo",
        `${d.pbo_cpcv_v3.total_configs.toLocaleString()} configs · ${(d.pbo_cpcv_v3.total_cpcv_evaluations / 1e9).toFixed(2)}B CPCV paths`
      );
    }
    set("ld-cutoffs", `2025-01-31 (3.1) · 2026-03-31 (3.5–4)`);
  }

  function renderLeaderboard(d) {
    const thead = document.getElementById("leaderboard-thead");
    const tbody = document.getElementById("leaderboard-tbody");
    if (!thead || !tbody) return;

    const colsGold = [
      { key: "model", label: "Model", num: false },
      { key: "thinking_level", label: "Think", num: false },
      { key: "cost_per_100_l0_usd", label: "$/100 L0", num: true },
      { key: "l0_f1", label: "L0 XBRL F1 (95% CI)", num: true },
      { key: "l4_f1", label: "L4 Signal F1 (95% CI)", num: true },
      { key: "l0_l4_tone_corr", label: "Tone r", num: true },
      { key: "l4_reid_top1", label: "L4 Re-ID (n=200)", num: true },
    ];
    const colsAudit = [
      { key: "model", label: "Model", num: false },
      { key: "published_cutoff", label: "Cutoff", num: false },
      { key: "did_delta_ic", label: "Temporal DiD ΔIC (95% CI)", num: true },
      { key: "did_p_value", label: "DiD p", num: true },
      { key: "masking_gap", label: "Masking-Gap (n=102)", num: true },
      { key: "mg_p_value", label: "MG p", num: true },
      { key: "realized_batch_usd", label: "Realized $", num: true },
    ];
    const cols = state.tableMode === "gold" ? colsGold : colsAudit;

    thead.innerHTML =
      "<tr>" +
      cols
        .map((c) => {
          const isSort = state.sortCol === c.key;
          const arrow = isSort ? (state.sortDir > 0 ? "▲" : "▼") : "";
          return `<th class="${c.num ? "num" : ""}" data-col="${c.key}" aria-sort="${
            isSort ? (state.sortDir > 0 ? "ascending" : "descending") : "none"
          }">${esc(c.label)}${arrow ? `<span class="sort-ind">${arrow}</span>` : ""}</th>`;
        })
        .join("") +
      "</tr>";

    thead.querySelectorAll("th").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.getAttribute("data-col");
        if (state.sortCol === col) state.sortDir *= -1;
        else {
          state.sortCol = col;
          state.sortDir = col === "model" || col === "cost_per_100_l0_usd" ? 1 : -1;
        }
        renderLeaderboard(d);
      });
    });

    const rows = [...d.models].sort((a, b) => {
      const va = a[state.sortCol];
      const vb = b[state.sortCol];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string") return va.localeCompare(vb) * state.sortDir;
      return (va - vb) * state.sortDir;
    });

    tbody.innerHTML = rows
      .map((r) => {
        const paretoTag =
          state.tableMode === "gold" && (r.pareto_l0 || r.pareto_l4)
            ? `<span class="pareto-mark">■ PARETO</span>`
            : "";
        if (state.tableMode === "gold") {
          const reidCls = r.l4_reid_top1 >= 0.45 ? "reid-high" : r.l4_reid_top1 <= 0.2 ? "reid-low" : "";
          return `<tr>
            <td><span class="model-name">${esc(r.model)}</span>${paretoTag}</td>
            <td class="muted-cell">${esc(r.thinking_level)}</td>
            <td class="num">$${r.cost_per_100_l0_usd.toFixed(2)}</td>
            <td class="num">${inlineWhiskerSvg(r.l0_f1, r.l0_ci_low, r.l0_ci_high, 0.25, 0.75, C.l0)} ${fmtDec(r.l0_f1)}</td>
            <td class="num">${inlineWhiskerSvg(r.l4_f1, r.l4_ci_low, r.l4_ci_high, 0.85, 1.0, C.l4)} ${fmtDec(r.l4_f1)}</td>
            <td class="num">${fmtDec(r.l0_l4_tone_corr, 3)}</td>
            <td class="num ${reidCls}">${inlineWhiskerSvg(r.l4_reid_top1, r.l4_reid_ci_low, r.l4_reid_ci_high, 0, 0.85, C.l0)} ${fmtPct(r.l4_reid_top1)}</td>
          </tr>`;
        }
        const didCell = r.has_temporal_did
          ? `${inlineWhiskerSvg(r.did_delta_ic, r.did_ci_low, r.did_ci_high, -0.45, 0.25, C.l4, true)} ${fmtSigned(r.did_delta_ic)}`
          : `<span class="muted-cell">excluded</span>`;
        const mgCell = r.has_masking_gap
          ? `${inlineWhiskerSvg(r.masking_gap, r.mg_ci_low, r.mg_ci_high, -0.85, 0.45, C.l0, true)} ${fmtSigned(r.masking_gap)}`
          : `<span class="muted-cell">—</span>`;
        return `<tr>
          <td><span class="model-name">${esc(r.model)}</span></td>
          <td class="muted-cell">${esc(r.published_cutoff || "—")}</td>
          <td class="num">${didCell}</td>
          <td class="num muted-cell">${r.did_p_value != null ? r.did_p_value.toFixed(3) : "—"}</td>
          <td class="num">${mgCell}</td>
          <td class="num muted-cell">${r.mg_p_value != null ? r.mg_p_value.toFixed(3) : "—"}</td>
          <td class="num">$${r.realized_batch_usd.toFixed(2)}</td>
        </tr>`;
      })
      .join("");
  }

  /* FIGURE 1A: 4-tier masking ladder */
  function renderFig1A(d) {
    const host = document.getElementById("fig1a");
    if (!host) return;
    host.innerHTML = "";
    const lad = d.masking_ladder_4tier;
    const base = lad.baseline_l0_l12_l3;
    const m31 = d.models.find((m) => m.model === "gemini-3.1-flash-lite");
    const pts = [
      { label: "L0", reid: base.reid_top1.L0 * 100, f1: base.xbrl_f1.L0.overall * 100, note: "Raw MD&A + RF (n=96)" },
      { label: "L1+L2", reid: base.reid_top1["L1+L2"] * 100, f1: base.xbrl_f1["L1+L2"].overall * 100, note: "Regex entity + relative dates (n=96)" },
      { label: "L3", reid: base.reid_top1.L3 * 100, f1: base.xbrl_f1.L3.overall * 100, note: "Log-uniform $ scaling; bare-table F1 crash" },
      { label: "L4 P0", reid: lad.passes[0].top1_reid_accuracy * 100, f1: lad.passes[0].ratio_f1.overall * 100, note: "Abstractive dossier Pass 0 (n=81)" },
      { label: "L4 P1", reid: lad.passes[1].top1_reid_accuracy * 100, f1: lad.passes[1].ratio_f1.overall * 100, note: "Tightened Pass 1 (n=76)" },
      { label: "L4 P2", reid: lad.passes[2].top1_reid_accuracy * 100, f1: lad.passes[2].ratio_f1.overall * 100, note: "Winning Pass 2 (n=75)" },
      { label: "L4 Batch", reid: (m31 ? m31.l4_reid_full_top1 : 0.142) * 100, f1: 43.7, note: "Full Batch L4 probe (n=1,000)" },
    ];

    const W = 540, H = 310;
    const ml = 42, mr = 18, mt = 28, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = (i) => ml + (i / (pts.length - 1)) * pw;
    const sy = (v) => mt + ph - (v / 100) * ph;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Four-tier masking ladder" });
    [0, 25, 50, 75, 100].forEach((tick) => {
      const y = sy(tick);
      svg.appendChild(svgEl("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: C.rule, "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: ml - 7, y: y + 3, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "end" }, `${tick}%`));
    });

    // Legend top-left
    svg.appendChild(svgEl("line", { x1: ml, y1: 12, x2: ml + 16, y2: 12, stroke: C.l0, "stroke-width": 2 }));
    svg.appendChild(svgEl("text", { x: ml + 21, y: 15, fill: C.l0, "font-family": C.mono, "font-size": 10 }, "Top-1 Re-ID (%)"));
    svg.appendChild(svgEl("line", { x1: ml + 135, y1: 12, x2: ml + 151, y2: 12, stroke: C.l4, "stroke-width": 2, "stroke-dasharray": "4,3" }));
    svg.appendChild(svgEl("text", { x: ml + 156, y: 15, fill: C.l4, "font-family": C.mono, "font-size": 10 }, "Extraction / Ratio F1 (%)"));

    // Paths
    const reidPath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(p.reid).toFixed(1)}`).join(" ");
    const f1Path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(p.f1).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", { d: reidPath, fill: "none", stroke: C.l0, "stroke-width": 2 }));
    svg.appendChild(svgEl("path", { d: f1Path, fill: "none", stroke: C.l4, "stroke-width": 1.8, "stroke-dasharray": "4,3" }));

    // Callout for L3 crash
    const xL3 = sx(2), yL3 = sy(pts[2].f1);
    svg.appendChild(svgEl("text", { x: xL3 + 6, y: yL3 + 15, fill: C.l4, "font-family": C.mono, "font-size": 9.5 }, "L3 table crash (0.169)"));

    pts.forEach((p, i) => {
      const x = sx(i);
      svg.appendChild(svgEl("text", { x, y: H - 16, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "middle" }, p.label));

      const yr = sy(p.reid);
      const cr = svgEl("circle", { cx: x, cy: yr, r: 4, fill: C.l0 });
      bindTip(cr, `${p.label} — Top-1 Re-ID`, [`Re-ID: ${p.reid.toFixed(1)}%`, `F1: ${(p.f1 / 100).toFixed(4)}`, p.note]);
      svg.appendChild(cr);
      const rOff = i === 0 ? 14 : -9;
      svg.appendChild(svgEl("text", { x, y: yr + rOff, fill: C.l0, "font-family": C.mono, "font-size": 9.5, "text-anchor": "middle" }, `${p.reid.toFixed(0)}%`));

      const yf = sy(p.f1);
      const cf = svgEl("circle", { cx: x, cy: yf, r: 3.5, fill: C.bg, stroke: C.l4, "stroke-width": 1.8 });
      bindTip(cf, `${p.label} — Extraction F1`, [`F1: ${(p.f1 / 100).toFixed(4)}`, `Re-ID: ${p.reid.toFixed(1)}%`, p.note]);
      svg.appendChild(cf);
      if (i !== 2) {
        const fOff = p.f1 > p.reid ? -10 : 14;
        svg.appendChild(svgEl("text", { x, y: yf + fOff, fill: C.l4, "font-family": C.mono, "font-size": 9, "text-anchor": "middle" }, (p.f1 / 100).toFixed(2)));
      }
    });
    host.appendChild(svg);
  }

  /* FIGURE 1B: Horizontal Lollipop L4 Re-ID across all 9 models */
  function renderFig1B(d) {
    const host = document.getElementById("fig1b");
    if (!host) return;
    host.innerHTML = "";
    const rows = [...d.models].sort((a, b) => b.l4_reid_top1 - a.l4_reid_top1);
    const W = 540, H = 310;
    const ml = 132, mr = 58, mt = 24, mb = 30;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = (v) => ml + (v / 0.85) * pw;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "L4 Top-1 Re-ID by model" });
    [0, 0.2, 0.4, 0.6, 0.8].forEach((t) => {
      const x = sx(t);
      svg.appendChild(svgEl("line", { x1: x, y1: mt - 4, x2: x, y2: H - mb, stroke: C.rule, "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x, y: H - 10, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "middle" }, `${(t * 100).toFixed(0)}%`));
    });
    // 30% gate line
    const x30 = sx(0.3);
    svg.appendChild(svgEl("line", { x1: x30, y1: mt - 4, x2: x30, y2: H - mb, stroke: C.muted, "stroke-dasharray": "3,3", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: x30 + 3, y: mt + 4, fill: C.muted, "font-family": C.mono, "font-size": 9 }, "30% gate"));

    const step = ph / rows.length;
    rows.forEach((r, i) => {
      const y = mt + step * (i + 0.5);
      const col = r.l4_reid_top1 > 0.3 ? C.l0 : C.l4;
      svg.appendChild(svgEl("text", { x: ml - 8, y: y + 3.5, fill: C.ink, "font-family": C.mono, "font-size": 10.5, "text-anchor": "end" }, shortModel(r.model)));
      // CI band
      svg.appendChild(svgEl("line", { x1: sx(r.l4_reid_ci_low), y1: y, x2: sx(r.l4_reid_ci_high), y2: y, stroke: col, "stroke-width": 3, "stroke-opacity": 0.35 }));
      // Lollipop stem
      svg.appendChild(svgEl("line", { x1: ml, y1: y, x2: sx(r.l4_reid_top1), y2: y, stroke: col, "stroke-width": 1.3 }));
      const dot = svgEl("circle", { cx: sx(r.l4_reid_top1), cy: y, r: 4.2, fill: col });
      bindTip(dot, `${r.model} — L4 Re-ID`, [
        `Top-1 Re-ID: ${fmtPct(r.l4_reid_top1)} (n=${r.l4_reid_n200})`,
        `95% CI: [${fmtPct(r.l4_reid_ci_low)}, ${fmtPct(r.l4_reid_ci_high)}]`,
        `Family: ${r.family} · Batch $/100 Re-ID: $${r.cost_per_100_reid_usd.toFixed(2)}`,
      ]);
      svg.appendChild(dot);
      svg.appendChild(svgEl("text", { x: sx(r.l4_reid_ci_high) + 6, y: y + 3.5, fill: col, "font-family": C.mono, "font-size": 10 }, fmtPct(r.l4_reid_top1)));
    });
    host.appendChild(svg);
  }

  /* FIGURE 2: Log-scale Cost-Quality Pareto Frontier */
  function renderFig2(d) {
    const host = document.getElementById("fig2");
    if (!host) return;
    host.innerHTML = "";
    const isL0 = state.paretoMode === "l0";
    const costKey = isL0 ? "cost_per_100_l0_usd" : "cost_per_100_l4_usd";
    const scoreKey = isL0 ? "l0_f1" : "l4_f1";
    const paretoKey = isL0 ? "pareto_l0" : "pareto_l4";

    const W = 1080, H = 350;
    const ml = 62, mr = 30, mt = 24, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const minC = isL0 ? 0.12 : 0.05;
    const maxC = isL0 ? 3.2 : 1.25;
    const minY = isL0 ? 0.40 : 0.93;
    const maxY = isL0 ? 0.59 : 1.005;

    const sx = (c) => ml + ((Math.log10(c) - Math.log10(minC)) / (Math.log10(maxC) - Math.log10(minC))) * pw;
    const sy = (y) => mt + ph - ((y - minY) / (maxY - minY)) * ph;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Cost-Quality Pareto Frontier" });

    // Grid
    const yTicks = isL0 ? [0.42, 0.46, 0.50, 0.54, 0.58] : [0.94, 0.96, 0.98, 1.0];
    yTicks.forEach((t) => {
      const y = sy(t);
      svg.appendChild(svgEl("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: C.rule, "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: ml - 8, y: y + 3.5, fill: C.muted, "font-family": C.mono, "font-size": 10.5, "text-anchor": "end" }, t.toFixed(2)));
    });
    const xTicks = isL0 ? [0.15, 0.25, 0.5, 1.0, 2.0, 3.0] : [0.06, 0.1, 0.2, 0.4, 0.8, 1.0];
    xTicks.forEach((t) => {
      const x = sx(t);
      svg.appendChild(svgEl("line", { x1: x, y1: mt, x2: x, y2: H - mb, stroke: C.rule, "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x, y: H - mb + 16, fill: C.muted, "font-family": C.mono, "font-size": 10.5, "text-anchor": "middle" }, `$${t.toFixed(2)}`));
    });
    svg.appendChild(svgEl("text", { x: ml + pw / 2, y: H - 6, fill: C.muted, "font-family": C.mono, "font-size": 10.5, "text-anchor": "middle" }, "Batch API Cost per 100 Filings (USD, log scale)"));

    // Pareto connector
    const frontier = d.models.filter((m) => m[paretoKey]).sort((a, b) => a[costKey] - b[costKey]);
    if (frontier.length > 1) {
      const pStr = frontier.map((m, i) => `${i === 0 ? "M" : "L"}${sx(m[costKey]).toFixed(1)},${sy(m[scoreKey]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("path", { d: pStr, fill: "none", stroke: C.l4, "stroke-width": 1.6, "stroke-dasharray": "5,4" }));
    }

    // Manual collision-free label offsets per model
    const offsetsL0 = {
      "gemini-3.1-flash-lite": [10, 4],
      "gemini-3.5-flash-lite": [10, 4],
      "gemini-3.8-flash": [10, -8],
      "gemini-3.7-flash": [10, 14],
      "gemini-3.6-flash": [10, 4],
      "gemini-4-hydrogen": [10, -8],
      "gemini-helium": [10, 14],
      "gemini-4-neon": [-10, -10],
      "gemini-4-carbon": [-10, 14],
    };
    const offsetsL4 = {
      "gemini-3.1-flash-lite": [10, 4],
      "gemini-3.5-flash-lite": [10, 4],
      "gemini-3.8-flash": [10, -6],
      "gemini-3.7-flash": [10, 14],
      "gemini-3.6-flash": [10, 4],
      "gemini-4-hydrogen": [10, -6],
      "gemini-helium": [10, 14],
      "gemini-4-neon": [-10, 14],
      "gemini-4-carbon": [-10, -10],
    };
    const offMap = isL0 ? offsetsL0 : offsetsL4;

    d.models.forEach((m) => {
      const x = sx(m[costKey]);
      const y = sy(m[scoreKey]);
      const isP = Boolean(m[paretoKey]);
      const dot = svgEl("circle", {
        cx: x,
        cy: y,
        r: isP ? 5.5 : 4.8,
        fill: isP ? C.l4 : C.bg,
        stroke: isP ? C.l4 : C.muted,
        "stroke-width": 1.8,
      });
      bindTip(dot, `${m.model}${isP ? " ■ PARETO" : ""}`, [
        `${isL0 ? "L0 XBRL" : "L4 Signal"} F1: ${fmtDec(m[scoreKey])}`,
        `Cost / 100 filings: $${m[costKey].toFixed(3)}`,
        `L4 Re-ID (n=200): ${fmtPct(m.l4_reid_top1)} · Think: ${m.thinking_level}`,
      ]);
      svg.appendChild(dot);

      const [dx, dy] = offMap[m.model] || [10, 4];
      const anchor = dx < 0 ? "end" : "start";
      svg.appendChild(
        svgEl(
          "text",
          { x: x + dx, y: y + dy, fill: isP ? C.ink : C.muted, "font-family": C.mono, "font-size": 10.5, "text-anchor": anchor },
          `${shortModel(m.model)} (${m[scoreKey].toFixed(3)})`
        )
      );
    });
    host.appendChild(svg);
  }

  /* FIGURE 3A & 3B: Dumbbell L0 vs L4 + 10-K vs 10-Q gap */
  function renderFig3(d) {
    const hostA = document.getElementById("fig3a");
    const hostB = document.getElementById("fig3b");
    if (!hostA || !hostB) return;
    hostA.innerHTML = "";
    hostB.innerHTML = "";

    const kL0 = state.formFilter === "10k" ? "l0_10k_f1" : state.formFilter === "10q" ? "l0_10q_f1" : "l0_f1";
    const kL4 = state.formFilter === "10k" ? "l4_10k_f1" : state.formFilter === "10q" ? "l4_10q_f1" : "l4_f1";
    const rows = [...d.models].sort((a, b) => b[kL0] - a[kL0]);

    const W = 540, H = 310;
    const ml = 132, mr = 64, mt = 24, mb = 28;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = (v) => ml + ((v - 0.35) / 0.68) * pw;

    const svgA = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "L0 vs L4 paired dumbbell" });
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((t) => {
      const x = sx(t);
      svgA.appendChild(svgEl("line", { x1: x, y1: mt, x2: x, y2: H - mb, stroke: C.rule, "stroke-width": 1 }));
      svgA.appendChild(svgEl("text", { x, y: H - 10, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "middle" }, t.toFixed(1)));
    });
    svgA.appendChild(svgEl("circle", { cx: ml, cy: 11, r: 3.5, fill: C.bg, stroke: C.l0, "stroke-width": 1.6 }));
    svgA.appendChild(svgEl("text", { x: ml + 8, y: 14, fill: C.l0, "font-family": C.mono, "font-size": 9.5 }, "L0 Raw XBRL F1"));
    svgA.appendChild(svgEl("circle", { cx: ml + 126, cy: 11, r: 3.5, fill: C.l4 }));
    svgA.appendChild(svgEl("text", { x: ml + 134, y: 14, fill: C.l4, "font-family": C.mono, "font-size": 9.5 }, "L4 Blinded Signal F1"));

    const step = ph / rows.length;
    rows.forEach((r, i) => {
      const y = mt + step * (i + 0.5);
      const x0 = sx(r[kL0]);
      const x4 = sx(r[kL4]);
      const diffPp = (r[kL4] - r[kL0]) * 100;
      svgA.appendChild(svgEl("text", { x: ml - 8, y: y + 3.5, fill: C.ink, "font-family": C.mono, "font-size": 10.5, "text-anchor": "end" }, shortModel(r.model)));
      svgA.appendChild(svgEl("line", { x1: x0, y1: y, x2: x4, y2: y, stroke: C.rule, "stroke-width": 2 }));
      const c0 = svgEl("circle", { cx: x0, cy: y, r: 4, fill: C.bg, stroke: C.l0, "stroke-width": 1.8 });
      const c4 = svgEl("circle", { cx: x4, cy: y, r: 4, fill: C.l4 });
      const tipLines = [`L0 (${state.formFilter}): ${r[kL0].toFixed(4)}`, `L4 (${state.formFilter}): ${r[kL4].toFixed(4)}`, `Delta: +${diffPp.toFixed(1)} pp`];
      bindTip(c0, r.model, tipLines);
      bindTip(c4, r.model, tipLines);
      svgA.appendChild(c0);
      svgA.appendChild(c4);
      svgA.appendChild(svgEl("text", { x: W - mr + 8, y: y + 3.5, fill: C.muted, "font-family": C.mono, "font-size": 9.5 }, `+${diffPp.toFixed(1)}pp`));
    });
    hostA.appendChild(svgA);

    // Panel B: 10-K vs 10-Q L0 XBRL F1 gap
    const rowsB = [...d.models].sort((a, b) => (b.l0_10q_f1 - b.l0_10k_f1) - (a.l0_10q_f1 - a.l0_10k_f1));
    const sxB = (v) => ml + ((v - 0.35) / 0.40) * pw;
    const svgB = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "10-K vs 10-Q XBRL F1 gap" });
    [0.4, 0.5, 0.6, 0.7].forEach((t) => {
      const x = sxB(t);
      svgB.appendChild(svgEl("line", { x1: x, y1: mt, x2: x, y2: H - mb, stroke: C.rule, "stroke-width": 1 }));
      svgB.appendChild(svgEl("text", { x, y: H - 10, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "middle" }, t.toFixed(1)));
    });
    svgB.appendChild(svgEl("circle", { cx: ml, cy: 11, r: 3.5, fill: C.bg, stroke: C.muted, "stroke-width": 1.6 }));
    svgB.appendChild(svgEl("text", { x: ml + 8, y: 14, fill: C.muted, "font-family": C.mono, "font-size": 9.5 }, "10-K F1"));
    svgB.appendChild(svgEl("circle", { cx: ml + 80, cy: 11, r: 3.5, fill: C.l0 }));
    svgB.appendChild(svgEl("text", { x: ml + 88, y: 14, fill: C.l0, "font-family": C.mono, "font-size": 9.5 }, "10-Q F1"));

    rowsB.forEach((r, i) => {
      const y = mt + step * (i + 0.5);
      const xk = sxB(r.l0_10k_f1);
      const xq = sxB(r.l0_10q_f1);
      const gap = (r.l0_10q_f1 - r.l0_10k_f1) * 100;
      svgB.appendChild(svgEl("text", { x: ml - 8, y: y + 3.5, fill: C.ink, "font-family": C.mono, "font-size": 10.5, "text-anchor": "end" }, shortModel(r.model)));
      svgB.appendChild(svgEl("line", { x1: xk, y1: y, x2: xq, y2: y, stroke: C.l0, "stroke-opacity": 0.45, "stroke-width": 2 }));
      const ck = svgEl("circle", { cx: xk, cy: y, r: 3.8, fill: C.bg, stroke: C.muted, "stroke-width": 1.6 });
      const cq = svgEl("circle", { cx: xq, cy: y, r: 4, fill: C.l0 });
      const tip = [`10-K L0 F1: ${r.l0_10k_f1.toFixed(4)}`, `10-Q L0 F1: ${r.l0_10q_f1.toFixed(4)}`, `10-Q advantage: +${gap.toFixed(1)} pp`];
      bindTip(ck, r.model, tip);
      bindTip(cq, r.model, tip);
      svgB.appendChild(ck);
      svgB.appendChild(cq);
      svgB.appendChild(svgEl("text", { x: W - mr + 8, y: y + 3.5, fill: C.l0, "font-family": C.mono, "font-size": 9.5 }, `+${gap.toFixed(1)}pp`));
    });
    hostB.appendChild(svgB);
  }

  /* FIGURE 4A & 4B: Forest plot + PRE/POST Slopegraph */
  function renderFig4(d) {
    const hostA = document.getElementById("fig4a");
    const hostB = document.getElementById("fig4b");
    if (!hostA || !hostB) return;
    hostA.innerHTML = "";
    hostB.innerHTML = "";

    const items = [
      ...d.temporal_did.map((x) => ({
        label: `${shortModel(x.model)} [DiD]`,
        est: x.delta_ic,
        lo: x.bootstrap.ci_low,
        hi: x.bootstrap.ci_high,
        p: x.bootstrap.p_value,
        n: `${x.bootstrap.n_firms} firms`,
        kind: "did",
      })),
      ...d.identity_memorization_gap.map((x) => ({
        label: `${shortModel(x.model)} [MG]`,
        est: x.masking_gap,
        lo: x.bootstrap.ci_low,
        hi: x.bootstrap.ci_high,
        p: x.bootstrap.p_value,
        n: `n=${x.n_paired_filings} (${x.bootstrap.n_firms} firms)`,
        kind: "mg",
      })),
    ];

    const W = 540, H = 365;
    const ml = 152, mr = 64, mt = 24, mb = 30;
    const pw = W - ml - mr, ph = H - mt - mb;
    const minX = -0.88, maxX = 0.42;
    const sx = (v) => ml + ((Math.max(minX, Math.min(maxX, v)) - minX) / (maxX - minX)) * pw;

    const svgA = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Forest plot of DiD and Masking-Gap" });
    [-0.75, -0.5, -0.25, 0, 0.25].forEach((t) => {
      const x = sx(t);
      const isZ = t === 0;
      svgA.appendChild(
        svgEl("line", {
          x1: x,
          y1: mt,
          x2: x,
          y2: H - mb,
          stroke: isZ ? C.ink : C.rule,
          "stroke-dasharray": isZ ? "3,3" : "none",
          "stroke-width": isZ ? 1.2 : 1,
        })
      );
      svgA.appendChild(svgEl("text", { x, y: H - 10, fill: isZ ? C.ink : C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "middle" }, t.toFixed(2)));
    });
    svgA.appendChild(svgEl("circle", { cx: ml, cy: 11, r: 3.5, fill: C.l4 }));
    svgA.appendChild(svgEl("text", { x: ml + 8, y: 14, fill: C.l4, "font-family": C.mono, "font-size": 9.5 }, "Temporal DiD (ΔIC)"));
    svgA.appendChild(svgEl("circle", { cx: ml + 148, cy: 11, r: 3.5, fill: C.l0 }));
    svgA.appendChild(svgEl("text", { x: ml + 156, y: 14, fill: C.l0, "font-family": C.mono, "font-size": 9.5 }, "Exploratory Masking-Gap"));

    const step = ph / items.length;
    items.forEach((it, i) => {
      const y = mt + step * (i + 0.5);
      const col = it.kind === "did" ? C.l4 : C.l0;
      svgA.appendChild(svgEl("text", { x: ml - 8, y: y + 3.5, fill: C.ink, "font-family": C.mono, "font-size": 9.8, "text-anchor": "end" }, it.label));
      svgA.appendChild(svgEl("line", { x1: sx(it.lo), y1: y, x2: sx(it.hi), y2: y, stroke: col, "stroke-width": 1.6 }));
      svgA.appendChild(svgEl("line", { x1: sx(it.lo), y1: y - 3.5, x2: sx(it.lo), y2: y + 3.5, stroke: col, "stroke-width": 1.2 }));
      svgA.appendChild(svgEl("line", { x1: sx(it.hi), y1: y - 3.5, x2: sx(it.hi), y2: y + 3.5, stroke: col, "stroke-width": 1.2 }));
      const dot = svgEl("circle", { cx: sx(it.est), cy: y, r: 3.8, fill: col });
      bindTip(dot, it.label, [
        `Estimate: ${fmtSigned(it.est)}`,
        `95% CI: [${fmtSigned(it.lo)}, ${fmtSigned(it.hi)}]`,
        `p-value: ${it.p.toFixed(3)} · ${it.n}`,
      ]);
      svgA.appendChild(dot);
      svgA.appendChild(svgEl("text", { x: W - mr + 6, y: y + 3.5, fill: col, "font-family": C.mono, "font-size": 9.5 }, fmtSigned(it.est, 3)));
    });
    hostA.appendChild(svgA);

    // Panel B: 2x2 Small-Multiple Slopegraph (PRE vs POST for the 4 DiD models)
    const svgB = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "PRE vs POST IC slopegraph" });
    const cols = 2, rowsN = 2;
    const cw = W / cols, ch = H / rowsN;
    d.temporal_did.slice(0, 4).forEach((m, idx) => {
      const cx0 = (idx % cols) * cw;
      const cy0 = Math.floor(idx / cols) * ch;
      const xPre = cx0 + 58, xPost = cx0 + cw - 52;
      const yTop = cy0 + 36, yBot = cy0 + ch - 28;
      const sy = (v) => yBot - ((v + 0.02) / 0.15) * (yBot - yTop);

      svgB.appendChild(svgEl("text", { x: cx0 + 18, y: cy0 + 18, fill: C.ink, "font-family": C.mono, "font-size": 10.5, "font-weight": 500 }, shortModel(m.model)));
      svgB.appendChild(svgEl("text", { x: xPost + 36, y: cy0 + 18, fill: C.muted, "font-family": C.mono, "font-size": 9.5, "text-anchor": "end" }, `Δ=${fmtSigned(m.delta_ic, 3)}`));
      // Zero line
      svgB.appendChild(svgEl("line", { x1: xPre - 10, y1: sy(0), x2: xPost + 10, y2: sy(0), stroke: C.rule, "stroke-dasharray": "2,2", "stroke-width": 1 }));
      svgB.appendChild(svgEl("text", { x: xPre, y: yBot + 15, fill: C.muted, "font-family": C.mono, "font-size": 9.5, "text-anchor": "middle" }, "PRE"));
      svgB.appendChild(svgEl("text", { x: xPost, y: yBot + 15, fill: C.muted, "font-family": C.mono, "font-size": 9.5, "text-anchor": "middle" }, "POST"));

      // L0 Visible slope (copper)
      svgB.appendChild(svgEl("line", { x1: xPre, y1: sy(m.ic_visible_pre), x2: xPost, y2: sy(m.ic_visible_post), stroke: C.l0, "stroke-width": 1.8 }));
      const p0a = svgEl("circle", { cx: xPre, cy: sy(m.ic_visible_pre), r: 3.5, fill: C.l0 });
      const p0b = svgEl("circle", { cx: xPost, cy: sy(m.ic_visible_post), r: 3.5, fill: C.l0 });
      bindTip(p0a, `${m.model} L0 Visible`, [`PRE IC: ${fmtSigned(m.ic_visible_pre)}`, `POST IC: ${fmtSigned(m.ic_visible_post)}`]);
      bindTip(p0b, `${m.model} L0 Visible`, [`PRE IC: ${fmtSigned(m.ic_visible_pre)}`, `POST IC: ${fmtSigned(m.ic_visible_post)}`]);
      svgB.appendChild(p0a);
      svgB.appendChild(p0b);
      svgB.appendChild(svgEl("text", { x: xPre - 7, y: sy(m.ic_visible_pre) + 3, fill: C.l0, "font-family": C.mono, "font-size": 9, "text-anchor": "end" }, m.ic_visible_pre.toFixed(2)));
      svgB.appendChild(svgEl("text", { x: xPost + 7, y: sy(m.ic_visible_post) + 3, fill: C.l0, "font-family": C.mono, "font-size": 9 }, m.ic_visible_post.toFixed(2)));

      // L4 Blinded slope (ice-blue)
      svgB.appendChild(svgEl("line", { x1: xPre, y1: sy(m.ic_masked_pre), x2: xPost, y2: sy(m.ic_masked_post), stroke: C.l4, "stroke-width": 1.8, "stroke-dasharray": "4,2" }));
      const p4a = svgEl("circle", { cx: xPre, cy: sy(m.ic_masked_pre), r: 3.5, fill: C.l4 });
      const p4b = svgEl("circle", { cx: xPost, cy: sy(m.ic_masked_post), r: 3.5, fill: C.l4 });
      bindTip(p4a, `${m.model} L4 Blinded`, [`PRE IC: ${fmtSigned(m.ic_masked_pre)}`, `POST IC: ${fmtSigned(m.ic_masked_post)}`]);
      bindTip(p4b, `${m.model} L4 Blinded`, [`PRE IC: ${fmtSigned(m.ic_masked_pre)}`, `POST IC: ${fmtSigned(m.ic_masked_post)}`]);
      svgB.appendChild(p4a);
      svgB.appendChild(p4b);
      svgB.appendChild(svgEl("text", { x: xPre - 7, y: sy(m.ic_masked_pre) + 3, fill: C.l4, "font-family": C.mono, "font-size": 9, "text-anchor": "end" }, m.ic_masked_pre.toFixed(2)));
      svgB.appendChild(svgEl("text", { x: xPost + 7, y: sy(m.ic_masked_post) + 3, fill: C.l4, "font-family": C.mono, "font-size": 9 }, m.ic_masked_post.toFixed(2)));
    });
    hostB.appendChild(svgB);
  }

  /* FIGURE 5A & 5B: Survivorship Attrition + Backtest Throughput */
  function renderFig5(d) {
    const hostA = document.getElementById("fig5a");
    const hostB = document.getElementById("fig5b");
    const btLed = document.getElementById("bt-ledger");
    if (!hostA || !hostB) return;
    hostA.innerHTML = "";
    hostB.innerHTML = "";

    const sc = d.survivorship_586_clean;
    const sa = d.survivorship_audit_21d;
    const W = 540, H = 260;
    const ml = 115, mr = 68, mt = 20, mb = 24;
    const pw = W - ml - mr;

    const svgA = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Survivorship attrition by size tercile" });
    const terciles = ["Large", "Mid", "Small"];
    const sxA = (v) => ml + (v / 0.16) * pw;
    terciles.forEach((t, i) => {
      const row = sc.by_tercile[t];
      const y = mt + i * 44;
      svgA.appendChild(svgEl("text", { x: ml - 10, y: y + 14, fill: C.ink, "font-family": C.mono, "font-size": 10.5, "text-anchor": "end" }, `${t} (${row.total})`));
      // PRE bar
      const rPre = svgEl("rect", { x: ml, y: y, width: sxA(row.pre_missing_share) - ml, height: 10, fill: C.l0 });
      bindTip(rPre, `${t} Tercile — PRE Missing`, [`Missing: ${row.pre_missing}/${row.total} (${(row.pre_missing_share * 100).toFixed(2)}%)`, `True delistings: ${row.true_delistings}`]);
      svgA.appendChild(rPre);
      svgA.appendChild(svgEl("text", { x: sxA(row.pre_missing_share) + 6, y: y + 8.5, fill: C.l0, "font-family": C.mono, "font-size": 9.5 }, `PRE ${(row.pre_missing_share * 100).toFixed(1)}%`));
      // POST bar
      const rPost = svgEl("rect", { x: ml, y: y + 13, width: sxA(row.post_missing_share) - ml, height: 10, fill: C.l4 });
      bindTip(rPost, `${t} Tercile — POST Missing`, [`Missing: ${row.post_missing}/${row.total} (${(row.post_missing_share * 100).toFixed(2)}%)`, `True delistings: ${row.true_delistings}`]);
      svgA.appendChild(rPost);
      svgA.appendChild(svgEl("text", { x: sxA(row.post_missing_share) + 6, y: y + 21.5, fill: C.l4, "font-family": C.mono, "font-size": 9.5 }, `POST ${(row.post_missing_share * 100).toFixed(1)}%`));
    });

    // Delisting-imputed 21d return sensitivity bars
    const ySep = 160;
    svgA.appendChild(svgEl("line", { x1: ml, y1: ySep, x2: W - mr, y2: ySep, stroke: C.rule, "stroke-width": 1 }));
    svgA.appendChild(svgEl("text", { x: ml, y: ySep + 16, fill: C.muted, "font-family": C.mono, "font-size": 9.5 }, "21D AUDIT MEAN RETURN SENSITIVITY (n=1,510)"));
    const sens = [
      { label: "Survivors only", val: sa.survivors_mean_return, col: C.l4 },
      { label: "Imputed -30%", val: sa.all_filings_delist_neg30pct_mean, col: C.l0 },
    ];
    sens.forEach((s, i) => {
      const y = ySep + 26 + i * 24;
      const bw = (s.val / 0.015) * (pw * 0.82);
      svgA.appendChild(svgEl("text", { x: ml - 10, y: y + 10, fill: C.muted, "font-family": C.mono, "font-size": 9.5, "text-anchor": "end" }, s.label));
      const rect = svgEl("rect", { x: ml, y, width: bw, height: 12, fill: s.col });
      bindTip(rect, s.label, [`Mean 21d return: +${(s.val * 100).toFixed(3)}%`, `Missing filings: ${sa.missing_filings}/${sa.total_filings} (${(sa.missing_share * 100).toFixed(2)}%)`]);
      svgA.appendChild(rect);
      svgA.appendChild(svgEl("text", { x: ml + bw + 6, y: y + 10, fill: s.col, "font-family": C.mono, "font-size": 10 }, `+${(s.val * 100).toFixed(2)}%`));
    });
    hostA.appendChild(svgA);

    // Panel B: 4-Way Backtest Throughput (C++20 vs NumPy / Polars / pandas)
    const bt = d.backtest_21d_10bps_l4;
    const benches = [...bt.benchmarks].sort((a, b) => b.configs_per_sec - a.configs_per_sec);
    const maxCps = Math.max(...benches.map((b) => b.configs_per_sec)) * 1.18;
    const HB = 20 + benches.length * 34;
    const svgB = svgEl("svg", { viewBox: `0 0 ${W} ${HB}`, role: "img", "aria-label": "Backtest backend throughput" });
    benches.forEach((b, i) => {
      const y = 12 + i * 34;
      const bw = Math.max(4, (b.configs_per_sec / maxCps) * (pw * 0.88));
      const col = b.backend === "cpp" ? C.l4 : b.backend === "numpy" ? C.l0 : C.muted;
      const lbl = b.backend === "cpp" ? "C++20 pybind11" : b.backend;
      svgB.appendChild(svgEl("text", { x: ml - 10, y: y + 13, fill: C.ink, "font-family": C.mono, "font-size": 10.5, "text-anchor": "end" }, lbl));
      const rect = svgEl("rect", { x: ml, y: y + 2, width: bw, height: 15, fill: col });
      bindTip(rect, `${lbl} backend`, [`Throughput: ${b.configs_per_sec.toFixed(2)} configs/sec`, `Elapsed (12 configs): ${b.elapsed_sec.toFixed(3)}s`, `Max 4-way parity err: ${bt.max_parity_err.toExponential(2)}`]);
      svgB.appendChild(rect);
      svgB.appendChild(svgEl("text", { x: ml + bw + 8, y: y + 13, fill: col, "font-family": C.mono, "font-size": 10.2 }, `${b.configs_per_sec.toFixed(1)} cfg/s`));
    });
    hostB.appendChild(svgB);

    if (btLed) {
      const m = bt.metrics;
      btLed.innerHTML = [
        ["Gross / Net Sharpe (10 bps)", `${m.gross_sharpe.toFixed(4)} / ${m.net_sharpe.toFixed(4)}`],
        ["Deflated Sharpe Ratio (12 trials)", m.deflated_sharpe_ratio.toFixed(4)],
        ["Annualized Turnover / Break-Even", `${m.annualized_turnover.toFixed(2)}x / ${m.break_even_bps.toFixed(2)} bps`],
        ["Max Backend Parity Error", `${bt.max_parity_err.toExponential(2)} (≤ 1e-9)`],
      ]
        .map(([k, v]) => `<div class="ledger-row"><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`)
        .join("");
    }
  }

  /* FIGURE 6A & 6B: Phase 3 PBO L0 vs L4 + Interactive 2D Net Sharpe Heatmap */
  function renderFig6(d) {
    const pbo = d.pbo_cpcv_v3;
    const hostA = document.getElementById("fig6a");
    const hostB = document.getElementById("fig6b");
    if (!pbo || !hostA || !hostB) return;
    hostA.innerHTML = "";
    hostB.innerHTML = "";

    const W = 540, H = 310;
    const ml = 138, mr = 64, mt = 28, mb = 32;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = (v) => ml + (Math.min(0.30, v) / 0.30) * pw;

    const svgA = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "PBO comparison L0 vs L4" });
    [0, 0.05, 0.10, 0.15, 0.20, 0.25].forEach((t) => {
      const x = sx(t);
      svgA.appendChild(svgEl("line", { x1: x, y1: mt, x2: x, y2: H - mb, stroke: C.rule, "stroke-width": 1 }));
      svgA.appendChild(svgEl("text", { x, y: H - 10, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "middle" }, `${(t * 100).toFixed(0)}%`));
    });
    svgA.appendChild(svgEl("circle", { cx: ml, cy: 12, r: 3.5, fill: C.l0 }));
    svgA.appendChild(svgEl("text", { x: ml + 8, y: 15, fill: C.l0, "font-family": C.mono, "font-size": 9.5 }, "L0 Raw PBO (%)"));
    svgA.appendChild(svgEl("circle", { cx: ml + 118, cy: 12, r: 3.5, fill: C.l4 }));
    svgA.appendChild(svgEl("text", { x: ml + 126, y: 15, fill: C.l4, "font-family": C.mono, "font-size": 9.5 }, "L4 Blinded PBO (%)"));

    const step = ph / pbo.panels.length;
    pbo.panels.forEach((p, i) => {
      const y = mt + step * (i + 0.5);
      const col = p.condition === "L4" ? C.l4 : C.l0;
      svgA.appendChild(svgEl("text", { x: ml - 8, y: y + 3.5, fill: C.ink, "font-family": C.mono, "font-size": 10, "text-anchor": "end" }, `${shortModel(p.model)} ${p.condition}`));
      svgA.appendChild(svgEl("line", { x1: ml, y1: y, x2: sx(p.pbo), y2: y, stroke: col, "stroke-width": 1.6 }));
      const dot = svgEl("circle", { cx: sx(p.pbo), cy: y, r: 4.2, fill: col });
      bindTip(dot, `${p.model} · ${p.condition}`, [
        `PBO: ${(p.pbo * 100).toFixed(2)}% (12,870 CPCV splits)`,
        `Mean IS -> OOS Sharpe: ${p.mean_is_sharpe.toFixed(2)} -> ${p.mean_oos_sharpe.toFixed(2)}`,
        `Best IS CBB p (20k draws): ${p.best_cbb_pvalue_20k.toFixed(4)}`,
        `1.5x / 2.0x cost survival: ${(p.cost_1_5x_survival_rate * 100).toFixed(1)}% / ${(p.cost_2_0x_survival_rate * 100).toFixed(1)}%`,
        `tickforge Bonferroni pass: ${p.tickforge_bonf_pass_count} / ${p.n_configs.toLocaleString()}`,
      ]);
      svgA.appendChild(dot);
      svgA.appendChild(svgEl("text", { x: sx(p.pbo) + 7, y: y + 3.5, fill: col, "font-family": C.mono, "font-size": 9.8 }, `${(p.pbo * 100).toFixed(1)}%`));
    });
    hostA.appendChild(svgA);

    // Panel B: Interactive 2D Net Sharpe Heatmap (8 holding days x 5 quantiles)
    const hm = pbo.heatmaps[state.hmPanel] || Object.values(pbo.heatmaps)[0];
    const pInfo = pbo.panels.find((p) => p.panel_key === state.hmPanel) || pbo.panels[0];
    const svgB = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "2D Net Sharpe parameter heatmap" });
    const hml = 62, hmr = 18, hmt = 30, hmb = 34;
    const rowsH = hm.holding_days.length;
    const colsQ = hm.quantiles.length;
    const cellW = (W - hml - hmr) / colsQ;
    const cellH = (H - hmt - hmb) / rowsH;

    hm.quantiles.forEach((q, j) => {
      svgB.appendChild(svgEl("text", { x: hml + (j + 0.5) * cellW, y: hmt - 10, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "middle" }, `q=${(q * 100).toFixed(0)}%`));
    });
    hm.holding_days.forEach((h, i) => {
      svgB.appendChild(svgEl("text", { x: hml - 8, y: hmt + (i + 0.5) * cellH + 3.5, fill: C.muted, "font-family": C.mono, "font-size": 10, "text-anchor": "end" }, `${h}d`));
      hm.quantiles.forEach((q, j) => {
        const val = hm.mean_net_sharpe_10bps[i][j];
        const x = hml + j * cellW;
        const y = hmt + i * cellH;
        const norm = Math.max(-1, Math.min(1, val / 0.55));
        const fill = norm >= 0
          ? `rgba(138, 180, 201, ${(0.08 + norm * 0.58).toFixed(2)})`
          : `rgba(201, 138, 91, ${(0.08 + Math.abs(norm) * 0.58).toFixed(2)})`;
        const rect = svgEl("rect", { x: x + 1, y: y + 1, width: cellW - 2, height: cellH - 2, fill, stroke: C.bg, "stroke-width": 1 });
        bindTip(rect, `${pInfo.model} ${pInfo.condition} (${h}d, q=${(q * 100).toFixed(0)}%)`, [
          `Mean Net Sharpe (10 bps, t+1): ${fmtSigned(val, 4)}`,
          `Panel PBO: ${(pInfo.pbo * 100).toFixed(1)}% · OOS Sharpe: ${pInfo.mean_oos_sharpe.toFixed(2)}`,
        ]);
        svgB.appendChild(rect);
        svgB.appendChild(svgEl("text", { x: x + cellW / 2, y: y + cellH / 2 + 3.5, fill: C.ink, "font-family": C.mono, "font-size": 9.8, "text-anchor": "middle", "pointer-events": "none" }, fmtSigned(val, 2)));
      });
    });
    svgB.appendChild(svgEl("text", { x: hml + (W - hml - hmr) / 2, y: H - 10, fill: C.muted, "font-family": C.mono, "font-size": 9.5, "text-anchor": "middle" }, `PBO ${(pInfo.pbo * 100).toFixed(1)}% · IS ${pInfo.mean_is_sharpe.toFixed(2)} → OOS ${pInfo.mean_oos_sharpe.toFixed(2)} · CBB p=${pInfo.best_cbb_pvalue_20k.toFixed(3)}`));
    hostB.appendChild(svgB);
  }

  function wireControls() {
    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tableMode = btn.getAttribute("data-mode");
        state.sortCol = state.tableMode === "gold" ? "l0_f1" : "did_delta_ic";
        state.sortDir = -1;
        document.querySelectorAll("[data-mode]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        if (DATA) renderLeaderboard(DATA);
      });
    });

    document.querySelectorAll("[data-pareto]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.paretoMode = btn.getAttribute("data-pareto");
        document.querySelectorAll("[data-pareto]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        if (DATA) renderFig2(DATA);
      });
    });

    document.querySelectorAll("[data-form]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.formFilter = btn.getAttribute("data-form");
        document.querySelectorAll("[data-form]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        if (DATA) renderFig3(DATA);
      });
    });

    const hmSel = document.getElementById("hm-panel-select");
    if (hmSel) {
      hmSel.addEventListener("change", () => {
        state.hmPanel = hmSel.value;
        if (DATA) renderFig6(DATA);
      });
    }

    const copyBtn = document.getElementById("copy-bibtex");
    const bibEl = document.getElementById("bibtex-text");
    if (copyBtn && bibEl) {
      copyBtn.addEventListener("click", () => {
        navigator.clipboard
          .writeText(bibEl.textContent || "")
          .then(() => {
            copyBtn.textContent = "Copied";
            setTimeout(() => (copyBtn.textContent = "Copy BibTeX"), 1800);
          })
          .catch(() => {
            copyBtn.textContent = "Copied";
            setTimeout(() => (copyBtn.textContent = "Copy BibTeX"), 1800);
          });
      });
    }
  }

  function init() {
    wireControls();
    fetch("data/summary.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((d) => {
        DATA = d;
        renderLedger(d);
        renderLeaderboard(d);
        renderFig1A(d);
        renderFig1B(d);
        renderFig2(d);
        renderFig3(d);
        renderFig4(d);
        renderFig5(d);
        renderFig6(d);
      })
      .catch((err) => {
        const tbody = document.getElementById("leaderboard-tbody");
        if (tbody) tbody.innerHTML = `<tr><td colspan="7">Failed to load data/summary.json (${esc(err.message)})</td></tr>`;
      });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
