let APP_DATA = null;
let ACTIVE_MODE = "hybrid_rrf_rerank";

async function initDashboard() {
  const resp = await fetch("data/benchmark_metrics.json");
  if (!resp.ok) {
    document.getElementById("meta-strip").textContent =
      "Failed to load data/benchmark_metrics.json. Run `python -m src.eval.run_benchmark` first.";
    return;
  }
  APP_DATA = await resp.json();
  renderMeta(APP_DATA);
  renderKPIs(APP_DATA);
  renderTable(APP_DATA.experiments);
  renderScatter(APP_DATA.experiments);
  renderDifficultyChart(APP_DATA.experiments);
  initPlayground(APP_DATA);
  setupTraces(APP_DATA);
}

function pct(val) {
  return `${(val * 100).toFixed(1)}%`;
}

function renderMeta(data) {
  const strip = document.getElementById("meta-strip");
  const counts = data.difficulty_counts || {};
  strip.innerHTML = `
    <span><strong>Dataset:</strong> ${data.dataset_size} queries (${counts.easy || 0} easy, ${counts.multi_hop || 0} multi-hop, ${counts.unanswerable || 0} unanswerable)</span>
    <span><strong>Embeddings:</strong> <code>${data.embedding_backend}</code></span>
    <span><strong>Generator:</strong> <code>${data.provider}</code></span>
    <span><strong>Updated:</strong> ${new Date(data.generated_at).toLocaleString()}</span>
  `;
}

function renderKPIs(data) {
  const exps = data.experiments;
  const best = exps[exps.length - 1];
  const baseline = exps[0];
  const s = best.summary;
  const b = baseline.summary;

  const cards = [
    { label: "Best Recall@5", value: pct(s.recall_at_5), sub: `Recall@3 ${pct(s.recall_at_3)} (vs ${pct(b.recall_at_3)} BM25)` },
    { label: "Best MRR / NDCG@5", value: `${s.mrr.toFixed(3)} / ${s.ndcg_at_5.toFixed(3)}`, sub: `${s.ndcg_at_5 - b.ndcg_at_5 >= 0 ? "+" : ""}${(s.ndcg_at_5 - b.ndcg_at_5).toFixed(3)} NDCG vs BM25` },
    { label: "Faithfulness", value: pct(s.faithfulness), sub: `Citation Accuracy ${pct(s.citation_accuracy)}` },
    { label: "Abstention Accuracy", value: pct(s.abstention_accuracy), sub: `Hallucination Rate ${pct(s.hallucination_rate)}` },
    { label: "p95 Latency", value: `${s.p95_latency_ms.toFixed(1)} ms`, sub: `Mean ${s.mean_latency_ms.toFixed(1)} ms on CPU` },
  ];

  document.getElementById("kpi-grid").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");
}

function initPlayground(data) {
  const tracesByMode = data.traces_by_mode || {};
  const defaultTraces = tracesByMode[ACTIVE_MODE] || data.sample_traces || [];
  const select = document.getElementById("question-select");
  const chipsContainer = document.getElementById("preset-chips");
  const customInput = document.getElementById("custom-query-input");
  const statusEl = document.getElementById("explorer-status");

  select.innerHTML = defaultTraces
    .map((t) => `<option value="${t.id}">[${t.difficulty}] ${t.id}: ${t.question}</option>`)
    .join("");

  const featuredIds = ["eval_007", "eval_001", "eval_021", "eval_024", "eval_029", "eval_031"];
  const featured = defaultTraces.filter((t) => featuredIds.includes(t.id));
  chipsContainer.innerHTML = featured
    .map(
      (t) =>
        `<button class="preset-chip" data-id="${t.id}">${t.difficulty === "unanswerable" ? "🚫 " : ""}${t.id}: ${t.question.slice(0, 48)}...</button>`
    )
    .join("");

  chipsContainer.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      select.value = chip.dataset.id;
      customInput.value = "";
      renderExplorerSelection();
    });
  });

  document.querySelectorAll("#mode-selector .filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#mode-selector .filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ACTIVE_MODE = btn.dataset.mode;
      renderExplorerSelection();
    });
  });

  select.addEventListener("change", () => {
    customInput.value = "";
    renderExplorerSelection();
  });

  document.getElementById("run-query-btn").addEventListener("click", renderExplorerSelection);

  async function renderExplorerSelection() {
    const useLocalApi = document.getElementById("use-local-api").checked;
    const customText = customInput.value.trim();
    const selectedId = select.value;
    const modeTraces = tracesByMode[ACTIVE_MODE] || defaultTraces;

    if (useLocalApi) {
      const q = customText || (modeTraces.find((t) => t.id === selectedId) || {}).question || "";
      statusEl.textContent = "Querying local FastAPI http://localhost:8000/query...";
      try {
        const res = await fetch("http://localhost:8000/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q, mode: ACTIVE_MODE, top_k: 5 }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const payload = await res.json();
        statusEl.textContent = `Live FastAPI response (${payload.provider}, ${payload.latency_ms} ms)`;
        renderPlaygroundTrace({
          id: "live_api",
          difficulty: payload.abstained ? "unanswerable" : "live",
          question: payload.question,
          answer: payload.answer,
          citations: payload.citations,
          abstained: payload.abstained,
          relevance_score: payload.relevance_score,
          latency_ms: payload.latency_ms,
          retrieved_snippets: payload.retrieved_chunks.slice(0, 3).map((c) => ({
            chunk_id: c.chunk_id,
            doc_id: c.doc_id,
            section_title: c.section_title,
            score: c.score,
            text_preview: c.text.slice(0, 220),
          })),
        });
        return;
      } catch (err) {
        statusEl.textContent = `Local FastAPI unreachable (${err.message}); showing benchmark trace fallback.`;
      }
    } else {
      statusEl.textContent = `Static mode: viewing verified ${ACTIVE_MODE} benchmark trace`;
    }

    let trace = modeTraces.find((t) => t.id === selectedId) || modeTraces[0];
    if (customText) {
      const tokens = customText.toLowerCase().split(/\s+/).filter((w) => w.length > 2);
      let best = null;
      let bestScore = -1;
      for (const cand of modeTraces) {
        const hay = `${cand.question} ${cand.answer}`.toLowerCase();
        const hits = tokens.filter((tok) => hay.includes(tok)).length;
        if (hits > bestScore) {
          bestScore = hits;
          best = cand;
        }
      }
      if (best && bestScore > 0) {
        trace = best;
        statusEl.textContent = `Matched closest verified trace (${best.id}) for "${customText}"`;
      } else {
        trace = modeTraces.find((t) => t.is_unanswerable) || trace;
        statusEl.textContent = `No corpus match for "${customText}" — demonstrating abstention behavior`;
      }
    }
    renderPlaygroundTrace(trace);
  }

  renderExplorerSelection();
}

function renderPlaygroundTrace(t) {
  const out = document.getElementById("playground-output");
  const snippets = (t.retrieved_snippets || [])
    .map(
      (s) => `
      <div class="snippet-card">
        <div class="snippet-head">
          <span>${s.chunk_id}</span>
          <span>score ${s.score}</span>
        </div>
        <div class="trace-meta" style="margin-bottom:0.35rem;">${s.section_title}</div>
        <div>${s.text_preview}...</div>
      </div>`
    )
    .join("");

  out.innerHTML = `
    <div class="trace-top">
      <div>
        <strong>${t.id}</strong>
        <span class="pill pill-${t.difficulty}">${t.difficulty}</span>
        ${t.abstained ? '<span class="pill pill-ok">Abstained Safely</span>' : '<span class="pill pill-ok">Grounded Answer</span>'}
      </div>
      <span class="trace-meta">Mode: <code>${ACTIVE_MODE}</code> | Relevance: <strong>${t.relevance_score}</strong> | Latency: <strong>${t.latency_ms} ms</strong></span>
    </div>
    <div class="trace-q">${t.question}</div>
    <div class="trace-a">${t.answer}</div>
    <div class="trace-meta">
      <strong>Verified Citations:</strong> ${t.citations && t.citations.length ? t.citations.map((c) => `<code>${c}</code>`).join(" ") : "None (abstained)"}
    </div>
    <div class="snippet-grid">${snippets}</div>
  `;
}

function renderTable(experiments) {
  const tbody = document.querySelector("#ablation-table tbody");
  const maxRecall = Math.max(...experiments.map((e) => e.summary.recall_at_5));
  tbody.innerHTML = experiments
    .map((exp, idx) => {
      const s = exp.summary;
      const isBest = s.recall_at_5 === maxRecall && idx === experiments.length - 1;
      return `
      <tr class="${isBest ? "best-row" : ""}">
        <td><strong>${exp.label}</strong></td>
        <td><code>${exp.mode}</code></td>
        <td><code>${exp.index_profile}</code></td>
        <td>${s.recall_at_3.toFixed(3)}</td>
        <td><strong>${s.recall_at_5.toFixed(3)}</strong></td>
        <td>${s.mrr.toFixed(3)}</td>
        <td>${s.ndcg_at_5.toFixed(3)}</td>
        <td>${s.context_precision.toFixed(3)}</td>
        <td>${s.faithfulness.toFixed(3)}</td>
        <td>${s.answer_relevancy.toFixed(3)}</td>
        <td>${s.citation_accuracy.toFixed(3)}</td>
        <td>${s.abstention_accuracy.toFixed(3)}</td>
        <td>${s.p95_latency_ms.toFixed(1)}</td>
      </tr>`;
    })
    .join("");
}

function renderScatter(experiments) {
  const container = document.getElementById("scatter-chart");
  const width = 520;
  const height = 270;
  const pad = { top: 20, right: 30, bottom: 42, left: 52 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxLat = Math.max(...experiments.map((e) => e.summary.p95_latency_ms), 10) * 1.15;
  const minR = Math.max(0.85, Math.min(...experiments.map((e) => e.summary.recall_at_5)) - 0.05);
  const maxR = 1.02;
  const colors = ["#94a3b8", "#60a5fa", "#fbbf24", "#2dd4bf"];

  const points = experiments
    .map((exp, idx) => {
      const x = pad.left + (exp.summary.p95_latency_ms / maxLat) * plotW;
      const y = pad.top + ((maxR - exp.summary.recall_at_5) / (maxR - minR)) * plotH;
      const color = colors[idx % colors.length];
      return `
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="7" fill="${color}" stroke="#0b1020" stroke-width="2" />
        <text x="${(x + 10).toFixed(1)}" y="${(y + 4).toFixed(1)}" fill="#e6ebf5" font-size="11">${exp.mode}</text>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="100%">
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${pad.left + plotW}" y2="${pad.top + plotH}" stroke="#2a3558" />
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#2a3558" />
      <text x="${pad.left + plotW / 2}" y="${height - 8}" text-anchor="middle" fill="#98a4c2" font-size="11">p95 Latency (ms)</text>
      <text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" transform="rotate(-90, 16, ${pad.top + plotH / 2})" fill="#98a4c2" font-size="11">Recall@5</text>
      <text x="${pad.left - 8}" y="${pad.top + 8}" text-anchor="end" fill="#98a4c2" font-size="10">${maxR.toFixed(2)}</text>
      <text x="${pad.left - 8}" y="${pad.top + plotH}" text-anchor="end" fill="#98a4c2" font-size="10">${minR.toFixed(2)}</text>
      <text x="${pad.left + plotW}" y="${pad.top + plotH + 16}" text-anchor="end" fill="#98a4c2" font-size="10">${maxLat.toFixed(1)} ms</text>
      ${points}
    </svg>`;
}

function renderDifficultyChart(experiments) {
  const container = document.getElementById("difficulty-chart");
  const width = 520;
  const height = 270;
  const pad = { top: 24, right: 20, bottom: 52, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const groupW = plotW / experiments.length;
  const barW = Math.min(20, groupW / 4.2);

  const bars = experiments
    .map((exp, idx) => {
      const gx = pad.left + idx * groupW + groupW / 2;
      const easy = exp.by_difficulty.easy.recall_at_5;
      const multi = exp.by_difficulty.multi_hop.recall_at_5;
      const abst = exp.by_difficulty.unanswerable.abstention_accuracy;
      const vals = [
        { v: easy, c: "#5b8cff", dx: -barW * 1.2 },
        { v: multi, c: "#fbbf24", dx: 0 },
        { v: abst, c: "#2dd4bf", dx: barW * 1.2 },
      ];
      const rects = vals
        .map((item) => {
          const h = item.v * plotH;
          const x = gx + item.dx - barW / 2;
          const y = pad.top + (plotH - h);
          return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${h.toFixed(1)}" rx="3" fill="${item.c}" />`;
        })
        .join("");

      return `
        ${rects}
        <text x="${gx.toFixed(1)}" y="${pad.top + plotH + 18}" text-anchor="middle" fill="#98a4c2" font-size="10">${exp.mode}</text>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="100%">
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${pad.left + plotW}" y2="${pad.top + plotH}" stroke="#2a3558" />
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#2a3558" />
      <text x="${pad.left - 6}" y="${pad.top + 8}" text-anchor="end" fill="#98a4c2" font-size="10">1.0</text>
      <text x="${pad.left - 6}" y="${pad.top + plotH}" text-anchor="end" fill="#98a4c2" font-size="10">0.0</text>
      <g font-size="11">
        <rect x="${pad.left}" y="4" width="10" height="10" fill="#5b8cff" rx="2"/><text x="${pad.left + 15}" y="13" fill="#e6ebf5">Easy R@5</text>
        <rect x="${pad.left + 90}" y="4" width="10" height="10" fill="#fbbf24" rx="2"/><text x="${pad.left + 105}" y="13" fill="#e6ebf5">Multi-Hop R@5</text>
        <rect x="${pad.left + 210}" y="4" width="10" height="10" fill="#2dd4bf" rx="2"/><text x="${pad.left + 225}" y="13" fill="#e6ebf5">Abstention Acc</text>
      </g>
      ${bars}
    </svg>`;
}

function setupTraces(data) {
  const traces =
    (data.traces_by_mode && data.traces_by_mode.hybrid_rrf_rerank) || data.sample_traces || [];
  const container = document.getElementById("traces-container");
  const buttons = document.querySelectorAll("#trace-filters .filter-btn");

  function draw(filterDiff) {
    const filtered =
      filterDiff === "all" ? traces : traces.filter((t) => t.difficulty === filterDiff);
    container.innerHTML = filtered
      .map(
        (t) => `
      <div class="trace-item">
        <div class="trace-top">
          <div>
            <strong>${t.id}</strong>
            <span class="pill pill-${t.difficulty}">${t.difficulty}</span>
            ${t.abstained ? '<span class="pill pill-ok">Abstained</span>' : ""}
          </div>
          <span class="trace-meta">Latency: ${t.latency_ms} ms | Faithfulness: ${t.metrics.faithfulness.toFixed(2)} | Relevancy: ${t.metrics.answer_relevancy.toFixed(2)}</span>
        </div>
        <div class="trace-q">${t.question}</div>
        <div class="trace-a">${t.answer}</div>
        <div class="trace-meta">
          <strong>Citations:</strong> ${t.citations.length ? t.citations.map((c) => `<code>${c}</code>`).join(" ") : "None"} &nbsp;|&nbsp;
          <strong>Top Retrieved Docs:</strong> ${t.retrieved_doc_ids.slice(0, 3).map((d) => `<code>${d}</code>`).join(", ")}
        </div>
      </div>`
      )
      .join("");
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      draw(btn.dataset.diff);
    });
  });

  draw("all");
}

initDashboard();

/* Interactive micro-interactions (velocity tilt + magnetic buttons) */
(function () {
  if (typeof window === "undefined") return;
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  document.addEventListener("pointermove", (e) => {
    const card = e.target.closest?.(".kpi-card, .card, .chart-card, .metric-card");
    if (card) {
      const r = card.getBoundingClientRect();
      const px = (e.clientX - r.left) / r.width - 0.5;
      const py = (e.clientY - r.top) / r.height - 0.5;
      card.style.transform = `perspective(800px) rotateX(${(-py * 4).toFixed(2)}deg) rotateY(${(px * 4).toFixed(2)}deg) translateY(-2px)`;
    }
    const btn = e.target.closest?.(".btn-github, .btn-primary");
    if (btn) {
      const r = btn.getBoundingClientRect();
      const dx = (e.clientX - r.left - r.width / 2) * 0.14;
      const dy = (e.clientY - r.top - r.height / 2) * 0.14;
      btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
    }
  });
  document.addEventListener("pointerout", (e) => {
    const card = e.target.closest?.(".kpi-card, .card, .chart-card, .metric-card");
    if (card && (!e.relatedTarget || !card.contains(e.relatedTarget))) {
      card.style.transform = "";
    }
    const btn = e.target.closest?.(".btn-github, .btn-primary");
    if (btn && (!e.relatedTarget || !btn.contains(e.relatedTarget))) {
      btn.style.transform = "";
    }
  });
})();
