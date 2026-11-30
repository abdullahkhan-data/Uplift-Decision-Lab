/* Uplift Decision Lab site. No build step: reads window.UPLIFT_DATA from data/results.js. */
(function () {
  "use strict";

  const DATA = window.UPLIFT_DATA;
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  const state = { ds: "hillstrom" };

  // ------------------------------------------------------------------ formatting
  const money = (v, d = 0) =>
    (v < 0 ? "-$" : "$") + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const num = (v, d = 3) => (v == null || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d));
  const int = (v) => Math.round(v).toLocaleString("en-US");
  const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  }
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // ------------------------------------------------------------------ theme
  const themeBtn = $("theme");
  function syncThemeButton() {
    const light = document.documentElement.dataset.theme === "light";
    themeBtn.textContent = light ? "Dark" : "Light";
    themeBtn.setAttribute("aria-label", light ? "Switch to dark theme" : "Switch to light theme");
  }
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("udl-theme", next); } catch (e) { /* storage unavailable */ }
    syncThemeButton();
    renderAll();
  });
  syncThemeButton();

  if (!DATA || !DATA.datasets) {
    $("tiles").textContent = "Results data could not be loaded.";
    return;
  }
  const ds = () => DATA.datasets[state.ds];
  const isCount = () => ds().data.outcome_unit === "count";
  // An amount of the modelled outcome: dollars for spend, a plain number for conversions.
  const amt = (v, perCustomer) => (isCount() ? Number(v).toLocaleString("en-US", {
    minimumFractionDigits: perCustomer ? 4 : 1, maximumFractionDigits: perCustomer ? 4 : 1 }) : money(v, perCustomer ? 3 : 0));
  const selectedEstimator = () => ds().estimators.find((e) => e.selected) || ds().estimators[0];

  // ------------------------------------------------------------------ dataset header
  function renderHeader() {
    const d = ds();
    const badge = $("ds-badge");
    badge.textContent = d.data.synthetic ? "SYNTHETIC DATA" : "REAL PUBLIC DATA";
    badge.className = "badge" + (d.data.synthetic ? " warn" : "");
    $("ds-desc").textContent =
      (d.data.synthetic
        ? "Simulated experiment with known effects, used to validate the method. "
        : "Hillstrom (2008): 64,000 customers randomised to a men's e-mail, a women's e-mail or no e-mail. ") +
      `Models trained on ${int(d.data.n_train)} customers; all figures below are on the ${int(d.data.n_test)} held-out customers. Outcome: two-week ${d.data.outcome}.`;
    const rec = d.decision.policies[0];
    const est = selectedEstimator();
    const q = est.arms.map((a) => `${a.arm_name} ${num(a.qini_coefficient.estimate, 2)}`).join(" / ");
    const o = rec.incremental_outcome, p = rec.incremental_profit;
    $("tiles").innerHTML = [
      ["Customers targeted", int(rec.n_targeted), `of ${int(d.decision.population)} within ${money(d.decision.budget)} budget`],
      [`Incremental ${d.data.outcome}`, amt(o.estimate), `95% CI ${amt(o.lower)} to ${amt(o.upper)}`],
      ["Incremental profit", money(p.estimate), `95% CI ${money(p.lower)} to ${money(p.upper)}`],
      ["Qini coefficient (selected model)", est.arms.map((a) => num(a.qini_coefficient.estimate, 2)).join(" / "), `${est.display_name}: ${q}`],
    ].map(([k, v, c]) => `<div class="tile"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="c">${esc(c)}</div></div>`).join("");
    const m = d.metadata;
    $("run-meta").textContent = `Run ${m.run_id} (seed ${m.seed}, commit ${String(m.git_sha).slice(0, 7)}).`;
    const memo = `data/memo-${state.ds}.html`;
    $("memo-frame").src = memo;
    $("memo-link").href = memo;
  }

  // ------------------------------------------------------------------ line chart
  function lineChart(svg, tip, legend, series, opts) {
    svg.querySelectorAll(":scope > :not(title)").forEach((n) => n.remove());
    const W = svg.clientWidth || 800, H = svg.clientHeight || 340;
    const m = { l: 64, r: 16, t: 14, b: 40 };
    const xs = series[0].x;
    const allY = series.flatMap((s) => s.y);
    let lo = Math.min(0, ...allY), hi = Math.max(0, ...allY);
    const pad = (hi - lo) * 0.06 || 1;
    lo -= lo < 0 ? pad : 0; hi += pad;
    const X = (v) => m.l + v * (W - m.l - m.r);
    const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const g = el("g", { class: "grid" }, svg);
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const v = lo + ((hi - lo) * i) / ticks;
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, g);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = opts.yfmt(v);
    }
    for (let i = 0; i <= 5; i++) {
      const v = i / 5;
      el("text", { x: X(v), y: H - m.b + 18, "text-anchor": "middle" }, svg).textContent = pct(v, 0);
    }
    el("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "axis-label" }, svg).textContent = opts.xlabel;
    el("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: css("--muted"), "stroke-width": 1 }, svg);
    for (const s of series) {
      const d = s.y.map((v, i) => `${i ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(v).toFixed(1)}`).join("");
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash ? "5 4" : "none", "stroke-linejoin": "round" }, svg);
    }
    legend.innerHTML = series.map((s) => `<span><i class="${s.dash ? "dash" : ""}" style="border-color:${s.color}"></i>${esc(s.name)}</span>`).join("");
    // hover: crosshair + tooltip
    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: css("--muted"), "stroke-width": 1, opacity: 0 }, svg);
    const dots = series.map((s) => el("circle", { r: 4, fill: s.color, stroke: css("--surface"), "stroke-width": 2, opacity: 0 }, svg));
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    function move(evt) {
      const r = svg.getBoundingClientRect();
      const px = ((evt.clientX - r.left) / r.width) * W;
      const f = Math.min(1, Math.max(0, (px - m.l) / (W - m.l - m.r)));
      let i = 0, best = Infinity;
      xs.forEach((x, j) => { const dd = Math.abs(x - f); if (dd < best) { best = dd; i = j; } });
      cross.setAttribute("x1", X(xs[i])); cross.setAttribute("x2", X(xs[i])); cross.setAttribute("opacity", 1);
      series.forEach((s, k) => { dots[k].setAttribute("cx", X(xs[i])); dots[k].setAttribute("cy", Y(s.y[i])); dots[k].setAttribute("opacity", 1); });
      tip.innerHTML = `<div class="t">Top ${pct(xs[i], 0)} targeted</div>` +
        series.map((s) => `<div><span style="color:${s.color}">&#9679;</span> ${esc(s.name)}: <b>${opts.yfmt(s.y[i], true)}</b></div>`).join("");
      tip.style.opacity = 1;
      const left = (X(xs[i]) / W) * r.width;
      tip.style.left = Math.min(left + 16, r.width - tip.offsetWidth - 8) + "px";
      tip.style.top = "20px";
    }
    hit.addEventListener("mousemove", move);
    hit.addEventListener("touchstart", (e) => move(e.touches[0]), { passive: true });
    hit.addEventListener("mouseleave", () => { tip.style.opacity = 0; cross.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0)); });
  }

  // ------------------------------------------------------------------ curves section
  function fillSelect(sel, options, value) {
    sel.innerHTML = options.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
    if (value != null && options.some(([v]) => String(v) === String(value))) sel.value = value;
  }
  function setupCurveControls() {
    const d = ds();
    fillSelect($("c-arm"), d.estimators[0].arms.map((a, i) => [i, a.arm_name]), $("c-arm").value || 0);
    fillSelect($("c-est"), d.estimators.map((e) => [e.name, e.display_name + (e.selected ? " (selected)" : "")]), selectedEstimator().name);
  }
  function renderCurves() {
    const d = ds();
    const arm = Number($("c-arm").value || 0);
    const est = d.estimators.find((e) => e.name === $("c-est").value) || selectedEstimator();
    const kind = $("c-kind").value;
    const a = est.arms[arm];
    const c = a.curves;
    const end = c[kind][c[kind].length - 1];
    const series = [{ name: est.display_name, x: c.fraction, y: c[kind], color: css("--accent") }];
    if (kind === "qini" && $("c-oracle").checked) series.push({ name: "Oracle (ex-post best ranking)", x: c.fraction, y: c.qini_perfect, color: css("--series-2"), dash: true });
    series.push({ name: "Random targeting", x: c.fraction, y: c.fraction.map((f) => f * end), color: css("--neutral"), dash: true });
    $("curve-title").textContent = `${kind === "qini" ? "Qini" : "Uplift"} curve, ${a.arm_name} vs no e-mail`;
    lineChart($("curve"), $("curve-tip"), $("curve-legend"), series, {
      xlabel: "Share of customers targeted (ranked by predicted uplift)",
      yfmt: (v, precise) => (isCount() ? Number(v).toFixed(precise ? 5 : 3) : money(v, precise ? 3 : 2)),
    });
    const q = a.qini_coefficient;
    $("curve-note").textContent = `Incremental ${d.data.outcome} per customer in the population (y-axis). ${est.display_name}, ${a.arm_name}: Qini coefficient ${num(q.estimate)} (95% CI ${num(q.lower)} to ${num(q.upper)}); uplift@${pct(a.k, 0)} ${amt(a.uplift_at_k.estimate, true)} per customer; calibration slope ${num(a.calibration_slope, 2)}.`;
  }

  // ------------------------------------------------------------------ simulator
  function setupSimulator() {
    const d = ds();
    const names = Object.keys(d.decision.deciles);
    const counts = d.decision.policies[0].counts_by_arm;
    const main = Object.keys(counts).sort((x, y) => counts[y] - counts[x])[0];
    fillSelect($("s-arm"), names.map((n) => [n, n]), main);
    const econ = d.decision.economics[0];
    const base = d.decision.population;
    $("s-base").value = base;
    $("s-cost").value = econ.cost_per_contact;
    const m = $("s-margin");
    if (isCount()) { m.min = 1; m.max = 200; m.step = 1; $("s-margin-l").textContent = "Gross profit per incremental purchase"; }
    else { m.min = 0.05; m.max = 1; m.step = 0.01; $("s-margin-l").textContent = "Margin on incremental revenue"; }
    m.value = econ.value_per_unit;
    const maxBudget = Math.max(1, econ.cost_per_contact * base);
    $("s-budget").max = Math.ceil(maxBudget);
    $("s-budget").step = 1;
    $("s-budget").value = d.decision.budget ?? maxBudget / 2;
  }
  function simulate() {
    const d = ds();
    const rows = d.decision.deciles[$("s-arm").value];
    const budget = Number($("s-budget").value), cost = Number($("s-cost").value), margin = Number($("s-margin").value);
    const base = Math.max(1, Number($("s-base").value) || d.decision.population);
    const scale = base / d.decision.population;
    const stop = $("s-stop").checked;
    let remaining = cost > 0 ? budget / cost : Infinity;
    let targeted = 0, revenue = 0, conversions = 0, spent = 0;
    const taken = rows.map((r) => {
      if (remaining <= 0) return 0;
      if (stop && margin * r.predicted_uplift - cost <= 0) { remaining = 0; return 0; }
      const n = Math.min(r.n * scale, remaining);
      remaining -= n; targeted += n; spent += n * cost;
      revenue += n * r.observed_uplift;
      conversions += n * (r.observed_secondary || 0);
      return n / (r.n * scale);
    });
    const profit = margin * revenue - spent;
    $("s-budget-o").textContent = money(budget);
    $("s-cost-o").textContent = money(cost, 2);
    $("s-margin-o").textContent = isCount() ? money(margin) : pct(margin, 0);
    const sec = d.data.secondary_outcome;
    $("s-out").innerHTML = [
      ["Customers targeted", int(targeted)],
      ["Contact cost", money(spent)],
      [sec ? `Incremental ${sec}s` : "Secondary outcome", sec ? int(conversions) : "n/a"],
      [`Incremental ${d.data.outcome}${isCount() ? "s" : ""}`, isCount() ? int(revenue) : money(revenue)],
      ["Incremental profit", money(profit)],
      ["ROI on contact spend", spent > 0 ? (profit / spent).toFixed(2) + "x" : "n/a"],
    ].map(([k, v]) => `<div class="tile"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
    drawDeciles(rows, taken);
  }
  function drawDeciles(rows, taken) {
    const svg = $("deciles"), tip = $("dec-tip");
    svg.querySelectorAll(":scope > :not(title)").forEach((n) => n.remove());
    const W = svg.clientWidth || 700, H = svg.clientHeight || 280;
    const m = { l: 56, r: 12, t: 12, b: 36 };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const vals = rows.map((r) => r.observed_uplift);
    let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
    const pad = (hi - lo) * 0.08 || 1; hi += pad; if (lo < 0) lo -= pad;
    const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const g = el("g", { class: "grid" }, svg);
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4;
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, g);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = isCount() ? v.toFixed(3) : money(v, 2);
    }
    const bw = (W - m.l - m.r) / rows.length;
    rows.forEach((r, i) => {
      const x = m.l + i * bw + 2, w = Math.max(2, bw - 4);
      const y0 = Y(0), y1 = Y(r.observed_uplift);
      const color = taken[i] > 0 ? css("--accent") : css("--neutral");
      const h = Math.max(1, Math.abs(y1 - y0));
      el("rect", { x, y: Math.min(y0, y1), width: w, height: h, rx: 4, fill: color, opacity: taken[i] > 0 && taken[i] < 1 ? 0.6 : 1 }, svg);
      el("text", { x: x + w / 2, y: H - m.b + 16, "text-anchor": "middle" }, svg).textContent = r.decile;
      const hit = el("rect", { x: m.l + i * bw, y: m.t, width: bw, height: H - m.t - m.b, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (evt) => {
        const rect = svg.getBoundingClientRect();
        tip.innerHTML = `<div class="t">Decile ${r.decile} (${int(r.n)} held-out customers)</div>` +
          `<div>Predicted uplift: <b>${amt(r.predicted_uplift, true)}</b></div>` +
          `<div>Held-out uplift: <b>${amt(r.observed_uplift, true)}</b> &plusmn; ${amt(1.96 * (r.observed_se || 0), true)}</div>` +
          `<div>Targeted: <b>${pct(taken[i], 0)}</b></div>`;
        tip.style.opacity = 1;
        tip.style.left = Math.min(evt.clientX - rect.left + 12, rect.width - tip.offsetWidth - 8) + "px";
        tip.style.top = "16px";
      });
      hit.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
    });
    el("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: css("--muted") }, svg);
    el("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "axis-label" }, svg).textContent = "Decile of predicted uplift (1 = highest)";
  }

  // ------------------------------------------------------------------ tables
  function ciCell(e, d = 3, f = num) {
    return `<td class="num">${f(e.estimate, d)} <span class="ci">[${f(e.lower, d)}, ${f(e.upper, d)}]</span></td>`;
  }
  function renderTables() {
    const d = ds();
    const arms = d.estimators[0].arms.map((a) => a.arm_name);
    let h = "<thead><tr><th>Estimator</th><th>Treatment</th><th class='num'>Qini coefficient [95% CI]</th><th class='num'>AUUC</th><th class='num'>Uplift@30% per customer</th><th class='num'>Calibration slope</th><th class='num'>Fit (s)</th></tr></thead><tbody>";
    for (const e of d.estimators) {
      e.arms.forEach((a, i) => {
        h += `<tr class="${e.selected ? "sel" : ""}"><td>${i === 0 ? esc(e.display_name) + (e.selected ? " &#9733;" : "") : ""}</td><td>${esc(arms[i])}</td>` +
          ciCell(a.qini_coefficient) + `<td class="num">${num(a.auuc.estimate)}</td>` +
          `<td class="num">${amt(a.uplift_at_k.estimate, true)}</td><td class="num">${num(a.calibration_slope, 2)}</td>` +
          `<td class="num">${i === 0 ? num(e.fit_seconds, 1) : ""}</td></tr>`;
      });
    }
    $("est-table").innerHTML = h + "</tbody>";
    let p = `<thead><tr><th>Policy</th><th class='num'>Contacted</th><th class='num'>Cost</th><th class='num'>Incremental ${esc(d.data.outcome)} [95% CI]</th><th class='num'>Incremental profit [95% CI]</th></tr></thead><tbody>`;
    d.decision.policies.forEach((r, i) => {
      p += `<tr class="${i === 0 ? "sel" : ""}"><td>${esc(r.policy)}${r.within_budget === false ? ' <span class="badge">over budget</span>' : ""}</td><td class="num">${int(r.n_targeted)}</td><td class="num">${money(r.total_cost)}</td>` +
        ciCell(r.incremental_outcome, 0, (v) => amt(v)) + ciCell(r.incremental_profit, 0, money) + "</tr>";
    });
    $("pol-table").innerHTML = p + "</tbody>";
    const vs = d.decision.vs_random;
    $("vs-random").textContent = vs
      ? `Uplift ranking minus random selection of the same number of customers: ${money(vs.incremental_profit.estimate)} profit (95% CI ${money(vs.incremental_profit.lower)} to ${money(vs.incremental_profit.upper)}, paired doubly robust scores).` +
        (vs.incremental_profit.lower > 0 ? " The model adds value beyond the offer and budget choice." : " The interval includes zero: on this outcome the ranking is not reliably better than random.")
      : "";

    const counts = d.decision.policies[0].counts_by_arm;
    const main = Object.keys(counts).sort((x, y) => counts[y] - counts[x])[0];
    const segs = d.decision.segments[main] || [];
    $("seg-sub").textContent = `Shallow tree distilled from the selected model for the ${main}, with each segment's effect re-measured on held-out customers (difference in means, 95% interval).`;
    $("segments").innerHTML = segs.map((s) => {
      const cls = s.label === "Persuadables" ? "pos" : s.label === "Sleeping dogs" ? "neg" : "";
      return `<div class="seg"><div class="lbl ${cls}">${esc(s.label)}</div><div>${esc(s.rule)}<div class="note" style="margin:2px 0 0">${int(s.n_eval)} held-out customers (${pct(s.share, 0)})</div></div>` +
        `<div class="val">${amt(s.observed_uplift, true)} <span class="ci">[${amt(s.lower, true)}, ${amt(s.upper, true)}]</span></div></div>`;
    }).join("");
  }

  // ------------------------------------------------------------------ wiring
  function renderAll() { renderHeader(); renderCurves(); simulate(); renderTables(); }
  document.querySelectorAll(".switch button").forEach((b) =>
    b.addEventListener("click", () => {
      state.ds = b.dataset.ds;
      document.querySelectorAll(".switch button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      $("c-arm").value = "";
      setupCurveControls(); setupSimulator(); renderAll();
    }));
  ["c-arm", "c-est", "c-kind", "c-oracle"].forEach((id) => $(id).addEventListener("change", renderCurves));
  ["s-arm", "s-budget", "s-cost", "s-margin", "s-base", "s-stop"].forEach((id) => $(id).addEventListener("input", simulate));
  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { renderCurves(); simulate(); }, 150); });

  if (!DATA.datasets[state.ds]) state.ds = Object.keys(DATA.datasets)[0];
  setupCurveControls(); setupSimulator(); renderAll();
})();
