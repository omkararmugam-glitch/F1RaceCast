/* F1 Race Predictor frontend: plain JS, no build step. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;

async function api(path, opts) {
  const r = await fetch(`/api${path}`, opts);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(typeof m === "string" ? m : JSON.stringify(m)); }
  return r.json();
}
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.add("hidden"), 4000); }

/* ---------- team colours (approximate liveries, used only to tell teams apart) ---------- */
const TEAM = { "red-bull": "#3671C6", ferrari: "#E8002D", mercedes: "#27F4D2", mclaren: "#FF8000", "aston-martin": "#229971",
  alpine: "#0093CC", williams: "#64C4FF", haas: "#B6BABD", "racing-bulls": "#6692FF", rb: "#6692FF", "kick-sauber": "#52E252",
  audi: "#BB0A30", cadillac: "#C9A227", sauber: "#9B0000", "alfa-romeo": "#C92D4B", alphatauri: "#4E7C9B", "toro-rosso": "#469BFF",
  "racing-point": "#F596C8", "force-india": "#F596C8", renault: "#FFD800", "lotus-f1": "#FFB800", manor: "#ED1C24", marussia: "#6E0000", caterham: "#048646" };
const teamColor = (id) => TEAM[id] || `hsl(${[...String(id)].reduce((a, c) => a + c.charCodeAt(0), 0) % 360} 60% 55%)`;

/* ---------- theme ---------- */
const root = document.documentElement;
root.dataset.theme = new URLSearchParams(location.search).get("theme") || localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
const themeIcon = () => $("#theme").textContent = root.dataset.theme === "dark" ? "☀" : "☾";
themeIcon();
$("#theme").onclick = () => { root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"; localStorage.setItem("theme", root.dataset.theme); themeIcon(); };

/* ---------- tabs ---------- */
function showTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  history.replaceState(null, "", `#${name}`);
  if (name === "mlops") loadMlops();
  if (name === "grid") initGrid();
  if (name === "data") initUpload();
  if (name === "sim") initSim();
  if (name === "next") initNext();
}
$$(".tab").forEach((b) => b.onclick = () => showTab(b.dataset.tab));

/* ---------- tooltip ---------- */
const tip = $("#tooltip");
function showTip(e, html) { tip.innerHTML = html; tip.classList.remove("hidden"); tip.style.left = `${Math.min(e.clientX + 12, innerWidth - 250)}px`; tip.style.top = `${e.clientY + 12}px`; }
const hideTip = () => tip.classList.add("hidden");

/* =====================================================================
   RACE VIEW
   ===================================================================== */
let race = null, sortBy = "pred";

async function loadSeasons() {
  const seasons = await api("/seasons");
  $("#season").innerHTML = seasons.map((y) => `<option>${y}</option>`).join("");
  $("#season").onchange = () => loadRounds();
  await loadRounds();
}
async function loadRounds(selectRound) {
  const races = await api(`/seasons/${$("#season").value}/races`);
  $("#rounds").innerHTML = races.map((r) => `<button class="round" data-round="${r.round}" title="${esc(r.circuit)} · ${r.date}">
      <b>R${r.round}</b><span>${esc(r.name)}</span></button>`).join("");
  $$("#rounds .round").forEach((b) => b.onclick = () => loadRace(+b.dataset.round));
  await loadRace(selectRound ?? races[races.length - 1].round);
}
async function loadRace(rnd) {
  $$("#rounds .round").forEach((b) => b.classList.toggle("on", +b.dataset.round === rnd));
  const on = $("#rounds .round.on"), strip = $("#rounds");
  if (on) strip.scrollTo({ left: on.offsetLeft - strip.offsetLeft - strip.clientWidth / 2 + on.clientWidth / 2, behavior: "smooth" });
  try { race = await api(`/races/${$("#season").value}/${rnd}/prediction`); }
  catch (e) { return toast(e.message); }
  renderHero(); renderPodiums(); renderSlope(); renderTable();
}

function renderHero() {
  const d = race, m = d.metrics;
  $("#hero-eyebrow").textContent = `${d.year} · Round ${d.round}`;
  const t = $("#hero-title"); t.classList.remove("skeleton-text"); t.textContent = `${d.name} Grand Prix`;
  $("#hero-meta").innerHTML = [d.circuit, d.date && new Date(d.date).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" }),
    d.laps && `${d.laps} laps`, d.circuit_type && `${d.circuit_type} circuit`].filter(Boolean).map((x) => `<span>${esc(x)}</span>`).join("");
  $("#race-kpis").innerHTML = m ? [
    mini("Winner", m.winner_hit ? "✓" : "✗", m.winner_hit ? "good" : "bad"),
    mini("Podium", `${Math.round(m.podium_hit * 3)}/3`),
    mini("Top 10", `${Math.round(m.top10_hit * 10)}/10`),
    mini("Avg error", `${m.position_mae.toFixed(1)}`, "", "places"),
  ].join("") : "";
  $("#race-note").classList.toggle("hidden", !d.in_training_data);
  $("#race-note").textContent = "Heads-up: the live model was retrained on every past race, including this one, so this comparison flatters it. The honest scores on races it never saw are on the Model & MLOps tab.";
}
const mini = (l, v, cls = "", unit = "") => `<div class="mini"><div class="l">${l}</div><div class="v ${cls}">${v}${unit ? `<small class="muted" style="font-size:.7rem;font-weight:600"> ${unit}</small>` : ""}</div></div>`;

function podiumHTML(title, rows, key, actualTop3) {
  const by = (p) => rows.find((r) => r[key] === p);
  const step = (p) => { const r = by(p); if (!r) return `<div class="step p${p}"></div>`;
    const miss = actualTop3 && !actualTop3.has(r.driverId);
    const hit = actualTop3 && actualTop3.has(r.driverId);
    return `<div class="step p${p} ${miss ? "miss" : ""}"><div class="who"><b>${esc(r.code)}</b><small>${esc(r.team)}</small>${hit ? '<div><span class="check">on podium</span></div>' : ""}</div>
      <div class="block" style="background:${teamColor(r.constructorId)}">${p}</div></div>`; };
  return `<div><div class="podium-title">${title}</div><div class="podium">${step(2)}${step(1)}${step(3)}</div></div>`;
}
function renderPodiums() {
  const rs = race.results, hasActual = rs[0].actual_position != null;
  const actualTop3 = hasActual ? new Set(rs.filter((r) => r.actual_position <= 3).map((r) => r.driverId)) : null;
  $("#podiums").innerHTML = podiumHTML("Predicted", rs, "predicted_position", actualTop3) +
    (hasActual ? podiumHTML("Actual", rs, "actual_position") : "");
  if (!hasActual) { $("#surprises").innerHTML = ""; return; }
  const sur = [...rs].sort((a, b) => Math.abs(b.actual_position - b.predicted_position) - Math.abs(a.actual_position - a.predicted_position)).slice(0, 5);
  $("#surprises").innerHTML = `<div class="podium-title" style="text-align:left;margin-top:1.2rem">Biggest surprises</div>` + sur.map((r) => {
    const d = r.actual_position - r.predicted_position;
    return `<div class="surprise"><span class="teambar" style="background:${teamColor(r.constructorId)};height:20px"></span><b>${esc(r.code)}</b>
      <span class="muted small">predicted P${r.predicted_position} → finished P${r.actual_position}${r.dnf ? " (retired)" : ""}</span>
      <span class="chip ${d < 0 ? "up" : "down"}">${d < 0 ? "▲" : "▼"} ${Math.abs(d)}</span></div>`; }).join("");
}

function renderSlope() {
  const rs = race.results, n = rs.length, hasActual = rs[0].actual_position != null;
  const cols = hasActual ? ["Grid", "Predicted", "Actual"] : ["Grid", "Predicted"];
  const keys = hasActual ? ["grid", "predicted_position", "actual_position"] : ["grid", "predicted_position"];
  const W = 560, rowH = 17, top = 28, H = top + n * rowH + 6, L = 46, R = W - 46;
  const x = (i) => L + i * (R - L) / (cols.length - 1), y = (p) => top + (p - .5) * rowH;
  let svg = cols.map((c, i) => `<text class="axis-label" x="${x(i)}" y="14" text-anchor="middle">${c}</text>`).join("");
  svg += rs.map((r) => {
    const pts = keys.map((k, i) => [x(i), y(r[k])]);
    const bend = (R - L) / (cols.length - 1) / 2;
    const d = pts.map((p, i) => i ? `C ${pts[i - 1][0] + bend} ${pts[i - 1][1]} ${p[0] - bend} ${p[1]} ${p[0]} ${p[1]}` : `M ${p[0]} ${p[1]}`).join(" ");
    const c = teamColor(r.constructorId);
    return `<g data-d="${r.driverId}" class="ln"><path d="${d}" stroke="${c}"/>${pts.map((p) => `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="${c}"/>`).join("")}
      <text class="lbl" x="${L - 8}" y="${y(r.grid) + 3.5}" text-anchor="end">${esc(r.code)}</text>
      <text class="lbl" x="${R + 8}" y="${y(r[keys.at(-1)]) + 3.5}">${esc(r.code)}</text></g>`;
  }).join("");
  $("#slope").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;
  $$("#slope g.ln").forEach((g) => {
    g.onmouseenter = (e) => focusDriver(g.dataset.d);
    g.onmousemove = (e) => { const r = rs.find((x) => x.driverId === g.dataset.d);
      showTip(e, `<b>${esc(r.driver)}</b> · ${esc(r.team)}<br>Grid ${r.grid} → predicted ${r.predicted_position}${hasActual ? ` → actual ${r.actual_position}${r.dnf ? " (DNF)" : ""}` : ""}`); };
    g.onmouseleave = () => { focusDriver(null); hideTip(); };
  });
}
function focusDriver(id) {
  $("#slope").classList.toggle("focus", !!id);
  $$("#slope g.ln").forEach((g) => g.classList.toggle("on", g.dataset.d === id));
  $$("#race-table tbody tr").forEach((tr) => tr.classList.toggle("on", tr.dataset.d === id));
}

function whyChips(fs, k = 2) {
  if (!fs || !fs.length) return `<span class="muted small">close to the grid</span>`;
  return fs.slice(0, k).map((f) => `<span class="why ${f.effect > 0 ? "up" : "down"}" title="${esc(f.label)}: ${f.effect > 0 ? "gains" : "loses"} ${Math.abs(f.effect).toFixed(1)} places vs a typical value">${f.effect > 0 ? "▲" : "▼"} ${esc(f.label)}</span>`).join("");
}
function whyTip(r) {
  return (r.factors || []).map((f) => `${f.effect > 0 ? "▲" : "▼"} ${esc(f.label)} <b>${f.effect > 0 ? "+" : "−"}${Math.abs(f.effect).toFixed(1)}</b>`).join("<br>") || "No factor moves this driver much from the grid";
}
function riskHTML(p) {
  if (p == null) return "–";
  const cls = p >= .2 ? "down" : p >= .12 ? "same" : "up";
  return `<span class="chip ${cls}" title="chance of not finishing">${Math.round(p * 100)}%</span>`;
}
function chip(delta, invert = false) {
  if (!delta) return `<span class="chip same">–</span>`;
  const good = invert ? delta < 0 : delta > 0;
  return `<span class="chip ${good ? "up" : "down"}">${delta > 0 ? "▲" : "▼"} ${Math.abs(delta)}</span>`;
}
function renderTable() {
  const hasActual = race.results[0].actual_position != null;
  $("#sort-seg").classList.toggle("hidden", !hasActual);
  const rows = [...race.results].sort((a, b) => sortBy === "act" && hasActual ? a.actual_position - b.actual_position : a.predicted_position - b.predicted_position);
  const maxErr = Math.max(...race.results.map((r) => Math.abs((r.actual_position ?? r.predicted_position) - r.predicted_position)), 1);
  $("#race-table").innerHTML = `<thead><tr><th class="num">Pred</th><th>Driver</th><th>Team</th><th class="num">Grid</th><th>vs grid</th>
      <th class="num">Pred pts</th><th class="num" title="Chance of not finishing, from the retirement-risk model">Retire risk</th>${hasActual ? `<th class="num">Actual</th><th>Miss</th><th class="num">Actual pts</th>` : ""}<th>Why (main factors)</th></tr></thead><tbody>` +
    rows.map((r) => {
      const err = hasActual ? r.actual_position - r.predicted_position : 0;
      return `<tr data-d="${r.driverId}">
        <td class="num"><span class="pos ${r.predicted_position <= 3 ? "top" : ""}">${r.predicted_position}</span></td>
        <td><div class="drv"><span class="teambar" style="background:${teamColor(r.constructorId)}"></span><span class="code">${esc(r.code)}</span><span class="name">${esc(r.driver)}</span></div></td>
        <td class="muted">${esc(r.team)}</td><td class="num">${r.grid}</td><td>${chip(r.grid - r.predicted_position)}</td>
        <td class="num pts">${r.predicted_points || "<span class='muted'>0</span>"}</td><td class="num">${riskHTML(r.retire_risk)}</td>
        ${hasActual ? `<td class="num"><span class="pos">${r.actual_position}</span></td>
        <td>${r.dnf ? '<span class="chip dnf">DNF</span>' : err === 0 ? '<span class="chip up">exact</span>' : `<span class="muted small">${err > 0 ? "+" : ""}${err}</span><span class="errbar" style="width:${Math.abs(err) / maxErr * 60}px"></span>`}</td>
        <td class="num pts">${r.actual_points || "<span class='muted'>0</span>"}</td>` : ""}<td>${whyChips(r.factors, 2)}</td></tr>`;
    }).join("") + "</tbody>";
  $$("#race-table tbody tr").forEach((tr) => { tr.onmouseenter = () => focusDriver(tr.dataset.d); tr.onmouseleave = () => focusDriver(null); });
}
$$("#sort-seg button").forEach((b) => b.onclick = () => { sortBy = b.dataset.sort; $$("#sort-seg button").forEach((x) => x.classList.toggle("on", x === b)); renderTable(); });

/* =====================================================================
   GRID BUILDER
   ===================================================================== */
let entry = null, order = [], simTimer = null;

async function initGrid() {
  if (entry) return;
  try { entry = await api("/entry-list"); } catch (e) { return toast(e.message); }
  $("#circuit").innerHTML = entry.circuits.map((c) => `<option value="${c.circuitId}" ${c.circuitId === "monza" ? "selected" : ""}>${esc(c.name)}</option>`).join("");
  $("#circuit").onchange = simulate;
  $$("[data-preset]").forEach((b) => b.onclick = () => preset(b.dataset.preset));
  preset("latest");
}
function preset(kind) {
  const base = entry.drivers.map((d) => d.driverId);
  order = kind === "shuffle" ? base.sort(() => Math.random() - .5) : kind === "reverse" ? (order.length ? [...order] : base).reverse() : base;
  renderGridList(); simulate();
}
const drv = (id) => entry.drivers.find((d) => d.driverId === id);
function renderGridList() {
  $("#grid-list").innerHTML = order.map((id, i) => { const d = drv(id);
    return `<li draggable="true" data-i="${i}" style="border-left:4px solid ${teamColor(d.constructorId)}">
      <span class="gp">P${i + 1}</span><div><div class="code">${esc(d.code)}</div><div class="tm">${esc(d.team)}</div></div>
      <span class="arrows"><button data-mv="-1" aria-label="Move up">▲</button><button data-mv="1" aria-label="Move down">▼</button></span></li>`; }).join("");
  let from = null;
  $$("#grid-list li").forEach((li) => {
    li.ondragstart = (e) => { from = +li.dataset.i; li.classList.add("dragging"); e.dataTransfer.effectAllowed = "move"; };
    li.ondragend = () => { li.classList.remove("dragging"); $$("#grid-list li").forEach((x) => x.classList.remove("over")); };
    li.ondragover = (e) => { e.preventDefault(); li.classList.add("over"); };
    li.ondragleave = () => li.classList.remove("over");
    li.ondrop = (e) => { e.preventDefault(); move(from, +li.dataset.i); };
    $$("button[data-mv]", li).forEach((b) => b.onclick = () => move(+li.dataset.i, +li.dataset.i + +b.dataset.mv));
  });
}
function move(a, b) {
  if (a == null || b < 0 || b >= order.length || a === b) return;
  const [x] = order.splice(a, 1); order.splice(b, 0, x); renderGridList(); simulate();
}
function simulate() {
  clearTimeout(simTimer); $("#sim-state").textContent = "predicting…";
  simTimer = setTimeout(async () => {
    const body = { circuitId: $("#circuit").value, entries: order.map((id, i) => ({ driverId: id, constructorId: drv(id).constructorId, grid: i + 1 })) };
    try {
      const d = await api("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      renderSim(d);
      $("#sim-state").textContent = `${d.circuit} · as round ${d.round} of ${d.year}`;
    } catch (e) { $("#sim-state").textContent = ""; toast(e.message); }
  }, 250);
}
function renderSim(d) {
  const rs = d.results;
  $("#sim-podium").innerHTML = podiumHTML("Predicted podium", rs, "predicted_position");
  const max = Math.max(...rs.map((r) => r.expected_finish), rs.length);
  $("#sim-result").innerHTML = rs.map((r, i) => {
    const gain = r.grid - r.predicted_position, c = teamColor(r.constructorId);
    return `<div class="sim-row" data-i="${i}" style="animation-delay:${i * 15}ms">
      <span class="pos ${r.predicted_position <= 3 ? "top" : ""}">${r.predicted_position}</span>
      <div class="drv"><span class="teambar" style="background:${c};height:18px"></span><span class="code">${esc(r.code)}</span><span class="name small">P${r.grid}</span></div>
      <div class="sim-track"><div class="sim-fill" style="width:${(1 - (r.expected_finish - 1) / max) * 100}%;background:${c}"></div></div>
      ${chip(gain)}<span class="pts">${r.predicted_points || ""}</span></div>`; }).join("");
  $$("#sim-result .sim-row").forEach((el) => {
    el.onmousemove = (e) => { const r = rs[+el.dataset.i]; showTip(e, `<b>${esc(r.driver)}</b> · from P${r.grid}, expected ${r.expected_finish}<br>${whyTip(r)}`); };
    el.onmouseleave = hideTip;
  });
}

/* =====================================================================
   MLOPS
   ===================================================================== */
let mlopsLoaded = false;
async function loadMlops() {
  if (mlopsLoaded) return; mlopsLoaded = true;
  let card, races, mon, runs, plog;
  try { [card, races, mon, runs, plog] = await Promise.all([api("/model"), api("/mlops/test-races"), api("/mlops/monitoring"), api("/mlops/runs"), api("/mlops/prediction-log")]); }
  catch (e) { mlopsLoaded = false; return toast(e.message); }
  const c = card.candidate, b = card.baseline;

  // pipeline strip
  const monSt = mon.status === "alert" ? "bad" : mon.status === "warn" ? "warn" : "";
  const stages = [["Data", `F1DB · ${card.data.latest_year} R${card.data.latest_round}`, ""], ["Features", `${card.features.length} pre-race signals`, ""],
    ["Train", `HistGBM · lr ${card.params.learning_rate}, depth ${card.params.max_depth}`, ""], ["Gate", card.gate.passed ? "passed" : "failed", card.gate.passed ? "" : "bad"],
    ["Registry", `v${card.model_version ?? "?"} · alias champion`, ""], ["Serve", `${plog.total} predictions`, ""], ["Monitor", mon.status || "not run", monSt]];
  $("#pipeline").innerHTML = stages.map(([t, s, st], i) => `${i ? '<span class="pipe-arrow">›</span>' : ""}<div class="stage"><span class="st ${st}"></span><b>${t}</b><small>${esc(s)}</small></div>`).join("");

  $("#eval-eyebrow").textContent = `Held-out test · ${card.test_seasons.join("–")}`;
  $("#eval-meta").innerHTML = `<span>${c.n_races} races the model never trained on</span><span>compared with “everyone finishes where they start”</span><span>run ${card.run_id.slice(0, 8)}</span>`;

  const kpis = [["Head-to-head accuracy", c.head_to_head_finishers_acc, b.head_to_head_finishers_acc, false, pct], ["Position error", c.position_mae, b.position_mae, true, (v) => v.toFixed(2)],
    ["Top 10 correct", c.top10_hit, b.top10_hit, false, pct], ["Podium correct", c.podium_hit, b.podium_hit, false, pct], ["Winner correct", c.winner_hit, b.winner_hit, false, pct]];
  $("#eval-kpis").innerHTML = kpis.map(([l, m, base, lower, f]) => {
    const better = lower ? m < base : m > base, same = Math.abs(m - base) < 1e-9, mx = Math.max(m, base) * 1.05;
    return `<div class="kpi"><div class="l">${l}</div><div class="v">${f(m)}</div>
      <div class="cmp"><span>Model</span><span class="bar"><i style="width:${m / mx * 100}%;background:var(--red)"></i></span><span>${f(m)}</span></div>
      <div class="cmp"><span>Grid only</span><span class="bar"><i style="width:${base / mx * 100}%;background:var(--muted)"></i></span><span>${f(base)}</span></div>
      <div class="delta" style="color:${same ? "var(--muted)" : better ? "var(--ok)" : "var(--bad)"}">${same ? "same as baseline" : better ? "better than baseline" : "worse than baseline"}</div></div>`;
  }).join("");

  $("#mlops-acc").innerHTML = accuracyHTML(c, b);
  drawRaceChart(races, c.position_mae, b.position_mae);

  const labels = { beats_grid_baseline: ["Beats the grid-only baseline", `${c.position_mae.toFixed(2)} vs ${b.position_mae.toFixed(2)}`],
    min_rank_correlation: ["Rank correlation at least 0.6", c.spearman.toFixed(2)],
    beats_grid_head_to_head: ["Beats the grid on head-to-head accuracy", `${pct(c.head_to_head_finishers_acc)} vs ${pct(b.head_to_head_finishers_acc)}`],
    retirement_model_beats_base_rate: ["Retirement-risk model beats the average retirement rate", c.dnf_brier != null ? `Brier ${c.dnf_brier.toFixed(3)} vs ${c.dnf_brier_base_rate.toFixed(3)}` : ""],
    no_regression_vs_champion: ["No worse than the previous model", card.champion ? `${c.position_mae.toFixed(2)} vs ${card.champion.position_mae.toFixed(2)}` : ""] };
  $("#gate").innerHTML = Object.entries(card.gate.checks).map(([k, v]) => `<li><span class="ic ${v ? "y" : "n"}">${v ? "✓" : "✕"}</span>${labels[k]?.[0] || k}<small>${labels[k]?.[1] || ""}</small></li>`).join("");
  $("#gate-pill").textContent = card.gate.passed ? "promoted" : "blocked"; $("#gate-pill").className = `pill ${card.gate.passed ? "ok" : "bad"}`;

  const imp = Object.entries(card.feature_importance).filter(([, v]) => v > 0), mx = Math.max(...imp.map((x) => x[1]));
  const NICE = { grid: "Grid slot", team_pts5: "Team points (last 5)", drv_pts5: "Driver points (last 5)", champ_pos: "Championship position",
    teammate_gap: "Gap to team-mate", team_form5: "Team finish (last 5)", drv_form5: "Driver finish (last 5)", drv_circuit: "History at circuit",
    drv_dnf10: "Retirement rate", experience: "Experience", round: "Round", street: "Street circuit",
    grid_frac: "Grid slot (share of field)", n_cars: "Field size", drv_gain10: "Places gained (last 10)", drv_rank: "Driver form rank in field",
    team_rank: "Team form rank in field", team_dnf10: "Team retirement rate", quali_gap: "Qualifying gap to pole",
    teammate_quali_gap: "Qualifying gap to team-mate", grid_penalty: "Grid penalty", fp_gap: "Practice pace",
    teammate_fp_gap: "Practice gap to team-mate", fp_vs_quali: "Practice vs qualifying", circuit_stops: "Tyre wear at circuit (stops)",
    team_pit5: "Team pit-stop speed", circuit_dnf: "Retirements at circuit", rain: "Rain", air_temp: "Air temperature", drv_wet_gain: "Driver in the wet" };
  $("#importance").innerHTML = imp.map(([k, v]) => `<div class="row"><span title="${k}">${NICE[k] || k}</span><div class="track"><div class="fill" style="width:${v / mx * 100}%"></div></div><span class="muted num">${v.toFixed(2)}</span></div>`).join("");

  if (mon.status) {
    $("#mon-pill").textContent = mon.status; $("#mon-pill").className = `pill ${mon.status}`;
    const lp = mon.live_performance;
    $("#mon-rec").innerHTML = `Last ${mon.window.races} races compared with the training data. <b>Action:</b> ${esc(mon.recommendation)}.` +
      (lp.metrics ? ` Live error ${lp.metrics.position_mae.toFixed(2)} vs expected ${lp.expected_position_mae.toFixed(2)}.` : " No races yet since the model was trained.") +
      ` Bars show PSI; marks at 0.1 (watch) and 0.25 (alert).`;
    const scale = Math.max(0.5, ...mon.drift.map((d) => d.psi));
    $("#drift").innerHTML = mon.drift.map((d) => `<div class="row"><span>${NICE[d.feature] || d.feature}</span>
      <div class="track"><div class="fill" style="width:${Math.min(d.psi / scale, 1) * 100}%;background:var(--${d.status === "alert" ? "bad" : d.status === "warn" ? "warn" : "ok"})"></div>
        <span class="thr" style="left:${.1 / scale * 100}%"></span><span class="thr" style="left:${.25 / scale * 100}%"></span></div>
      <span class="num">${d.psi.toFixed(2)}</span><span class="pill ${d.status}">${d.status}</span>
      <span class="means">training avg ${d.ref_mean} → recent ${d.cur_mean}</span></div>`).join("");
  } else { $("#mon-rec").textContent = "No monitoring report yet. Run `make monitor`."; }

  $("#runs").innerHTML = `<thead><tr><th>Started</th><th>Data</th><th class="num">Error</th><th class="num">Baseline</th><th>Gate</th></tr></thead><tbody>` +
    runs.map((r) => `<tr><td>${new Date(r.start_time).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</td><td>${esc(r.data_latest ?? "")}</td>
      <td class="num">${r.position_mae?.toFixed(3) ?? "–"}</td><td class="num muted">${r.baseline_mae?.toFixed(3) ?? "–"}</td>
      <td><span class="pill ${r.gate_passed ? "ok" : "bad"}">${r.gate_passed ? "pass" : "fail"}</span></td></tr>`).join("") + "</tbody>";

  renderDnf(c);
  $("#data-card").innerHTML = `<p><b>Tyre wear:</b> F1DB has every pit stop since 2014, so the model uses how many stops a circuit usually needs and how fast each team's pit stops are. Tyre compounds per stint are not in F1DB.</p>
    <p><b>Weather:</b> ${c.rain_coverage ? `rain and air temperature from Open-Meteo for ${pct(c.rain_coverage)} of races.` : "the Open-Meteo fetcher is built in (<code>python -m f1predict.weather</code>), but no weather has been cached yet, so the model trains without it."} Upcoming races within 16 days get a live forecast.</p>`;
  loadVersions();

  $("#pred-total").textContent = `${plog.total} logged`;
  $("#pred-log").innerHTML = `<thead><tr><th>When</th><th>Type</th><th>Request</th><th>Predicted top 3</th></tr></thead><tbody>` +
    (plog.recent.length ? plog.recent.slice(0, 8).map((p) => `<tr><td>${new Date(p.ts).toLocaleTimeString(undefined, { timeStyle: "short" })}</td><td>${p.kind}</td>
      <td class="muted">${p.kind === "race" ? `${p.request.year} R${p.request.round}` : p.kind === "dataset" ? `${p.request.races} races${p.position_mae != null ? ` · error ${p.position_mae.toFixed(2)}` : ""}` : esc(p.request.circuitId)}</td><td>${p.top3.map((x) => esc(x.split("-").filter((w) => w !== "jr").at(-1).replace(/^./, (c) => c.toUpperCase()))).join(", ")}</td></tr>`).join("")
      : `<tr><td colspan="4" class="muted">No predictions yet.</td></tr>`) + "</tbody>";
}


function renderDnf(c) {
  if (c.dnf_brier == null) { $("#dnf-card").innerHTML = `<p class="muted small">Retrain to evaluate the retirement-risk model.</p>`; return; }
  const rows = [["Brier score (lower is better)", c.dnf_brier.toFixed(3), c.dnf_brier_base_rate.toFixed(3)], ["Log loss (lower is better)", c.dnf_log_loss.toFixed(3), c.dnf_log_loss_base_rate.toFixed(3)],
    ["Ranking quality (AUC, 0.5 = coin flip)", c.dnf_auc.toFixed(2), "0.50"], ["Riskiest cars that did retire", pct(c.dnf_precision_at_k), pct(c.dnf_rate)]];
  $("#dnf-card").innerHTML = `<table class="plain acc"><thead><tr><th></th><th class="num">Model</th><th class="num">Average rate</th></tr></thead><tbody>` +
    rows.map(([l, m, b]) => `<tr><td>${l}</td><td class="num"><b>${m}</b></td><td class="num muted">${b}</td></tr>`).join("") + `</tbody></table>
    <p class="muted small" style="margin-top:.6rem">${pct(c.dnf_rate)} of cars retired in the test races. Most retirements are crashes and failures nobody can see coming, so the model only modestly beats the average rate. It feeds the season simulator and the retire-risk column.</p>`;
}

async function loadVersions() {
  let v; try { v = await api("/models"); } catch (e) { return toast(e.message); }
  const M = (x, f) => x == null ? "–" : f(x);
  $("#versions").innerHTML = `<thead><tr><th>Model</th><th>Status</th><th>Settings</th><th class="num">Head-to-head</th><th class="num">Position error</th><th class="num">Points yes/no</th><th class="num">Winner</th><th class="num">Retire AUC</th><th></th></tr></thead><tbody>` +
    v.versions.map((r) => `<tr><td><b>v${r.model_version ?? "?"}</b> <span class="muted small">${r.run_id.slice(0, 8)} · ${r.created_at ? new Date(r.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : ""}</span></td>
      <td><span class="pill ${r.status === "champion" ? "ok" : r.status === "challenger" ? "warn" : ""}">${r.status}</span></td>
      <td class="muted small">${r.params ? `lr ${r.params.learning_rate}, depth ${r.params.max_depth}` : ""}</td>
      <td class="num"><b>${M(r.metrics.head_to_head_finishers_acc, (x) => (x * 100).toFixed(1) + "%")}</b></td><td class="num">${M(r.metrics.position_mae, (x) => x.toFixed(3))}</td>
      <td class="num">${M(r.metrics.points_finish_acc, pct)}</td><td class="num">${M(r.metrics.winner_hit, pct)}</td><td class="num">${M(r.metrics.dnf_auc, (x) => x.toFixed(2))}</td>
      <td>${r.status === "champion" ? '<span class="muted small">serving</span>' : r.compatible ? `<button class="ghost" data-promote="${r.run_id}">${r.status === "archived" ? "Roll back to this" : "Make champion"}</button>` : '<span class="muted small" title="trained by older code with different features">older format</span>'}</td></tr>`).join("") + "</tbody>";
  $("#versions-note").textContent = v.events.length ? `Last change: ${v.events[0].action} to ${v.events[0].run_id.slice(0, 8)} on ${new Date(v.events[0].at).toLocaleString()}. Every switch keeps the previous champion, so it can be undone the same way.`
    : "All metrics are on the same held-out test races. Train a challenger to compare settings; switching keeps the previous champion, so it can be undone the same way.";
  $$("[data-promote]").forEach((b) => b.onclick = async () => {
    b.disabled = true; b.textContent = "Switching…";
    try { await api(`/models/${b.dataset.promote}/promote`, { method: "POST" }); toast("Model switched. Reloading…"); setTimeout(() => location.reload(), 900); }
    catch (e) { toast(e.message); b.disabled = false; }
  });
  $("#ch-train").onclick = async () => {
    const b = $("#ch-train"); b.disabled = true; b.textContent = "Training (about 30 s)…";
    try { await api("/models/challenger", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ learning_rate: +$("#ch-lr").value, max_depth: +$("#ch-depth").value }) }); toast("Challenger trained"); loadVersions(); }
    catch (e) { toast(e.message); }
    finally { b.disabled = false; b.textContent = "Train a challenger"; }
  };
}

/* accuracy-style view of the same predictions, model vs grid-only */
const ACC = [["head_to_head_acc", "Head-to-head", "pick which of two drivers finishes ahead"],
  ["head_to_head_finishers_acc", "Head-to-head, finishers only", "same, ignoring cars that retired"],
  ["podium_acc", "Podium yes/no", "each driver correctly called on or off the podium"],
  ["points_finish_acc", "Points yes/no", "each driver correctly called in or out of the top 10"],
  ["within3_acc", "Within 3 places", "predicted position within 3 of the actual one"],
  ["exact_acc", "Exact position", "predicted position exactly right"]];
function accuracyHTML(m, b) {
  if (m.head_to_head_acc == null) return "";
  return `<table class="plain acc"><thead><tr><th>Accuracy view</th><th class="num">Model</th><th class="num">Grid only</th><th></th></tr></thead><tbody>` +
    ACC.map(([k, l, hint]) => { const d = m[k] - b[k];
      return `<tr><td><b>${l}</b><div class="muted small">${hint}</div></td><td class="num"><b>${pct(m[k])}</b></td><td class="num muted">${pct(b[k])}</td>
        <td><span class="chip ${Math.abs(d) < .0005 ? "same" : d > 0 ? "up" : "down"}">${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)} pts</span></td></tr>`; }).join("") +
    `</tbody></table><p class="muted small" style="margin:.6rem .2rem 0">${pct(m.dnf_rate)} of drivers in these races retired. Retirements and incidents can't be known before the start, which caps every pre-race model.</p>`;
}

function drawRaceChart(rows, modelMae, baseMae, target = "#race-chart") {
  const W = 1100, H = 250, L = 34, R = 10, T = 14, B = 26, n = rows.length;
  const hasBase = rows[0]?.baseline_position_mae != null;
  const max = Math.ceil(Math.max(...rows.map((r) => Math.max(r.position_mae, r.baseline_position_mae ?? 0))) + .5);
  const bw = (W - L - R) / n, y = (v) => T + (1 - v / max) * (H - T - B);
  let s = "";
  for (let t = 0; t <= max; t += 2) s += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 3}" text-anchor="end">${t}</text>`;
  s += rows.map((r, i) => {
    const x0 = L + i * bw, better = hasBase && r.position_mae < r.baseline_position_mae - 1e-9, worse = hasBase && r.position_mae > r.baseline_position_mae + 1e-9;
    return `<g class="hit" data-i="${i}"><rect x="${x0}" y="${T}" width="${bw}" height="${H - T - B}" fill="transparent"/>
      <rect class="bar ${better ? "better" : worse ? "" : "same"}" x="${x0 + bw * .18}" y="${y(r.position_mae)}" width="${bw * .64}" height="${y(0) - y(r.position_mae)}" rx="2"/>
      ${hasBase ? `<line x1="${x0 + bw * .08}" x2="${x0 + bw * .92}" y1="${y(r.baseline_position_mae)}" y2="${y(r.baseline_position_mae)}" class="basemark"/>` : ""}</g>`;
  }).join("");
  const custom = rows.some((r) => r.race);
  s += rows.map((r, i) => (custom ? n <= 12 || i % Math.ceil(n / 12) === 0 : r.round === 1)
    ? `<text x="${L + i * bw + (custom ? bw / 2 : 0)}" y="${H - 8}" text-anchor="${custom ? "middle" : "start"}" style="font-weight:700">${esc(custom ? String(r.race).slice(0, 18) : r.year)}</text>` : "").join("");
  $(target).innerHTML = `<div class="chart-legend"><span><i class="sw" style="background:var(--ok)"></i>model beat grid-only</span>
    <span><i class="sw" style="background:var(--red)"></i>model worse</span><span><i class="sw" style="background:var(--muted)"></i>tie</span>
    <span><i class="tick"></i>grid-only error</span><span>Averages: model ${modelMae.toFixed(2)} · grid-only ${baseMae.toFixed(2)}</span></div>
    <svg viewBox="0 0 ${W} ${H}">${s}</svg>`;
  $$(`${target} g.hit`).forEach((el) => {
    el.onmousemove = (e) => { const r = rows[+el.dataset.i];
      showTip(e, `<b>${esc(r.race || `${r.year} round ${r.round}`)}</b><br>Model error ${r.position_mae.toFixed(2)} places${hasBase ? `<br>Grid-only error ${r.baseline_position_mae.toFixed(2)}` : ""}<br>Top 10 ${Math.round(r.top10_hit * 10)}/10 · podium ${Math.round(r.podium_hit * 3)}/3 · winner ${r.winner_hit ? "✓" : "✗"}`); };
    el.onmouseleave = hideTip;
  });
}

/* =====================================================================
   DATASET UPLOAD
   ===================================================================== */
let uploadReady = false, lastUpload = null;
function initUpload() {
  if (uploadReady) return; uploadReady = true;
  const drop = $("#drop"), input = $("#file");
  drop.onclick = () => input.click();
  input.onchange = () => input.files[0] && runUpload(input.files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && runUpload(e.dataTransfer.files[0]));
  $("#try-sample").onclick = async (e) => {
    e.stopPropagation();
    const text = await (await fetch("/api/sample-dataset")).text();
    runUpload(new File([text], "f1_sample_dataset.csv", { type: "text/csv" }));
  };
}
async function runUpload(file) {
  $("#drop-title").textContent = `Scoring ${file.name}…`; $("#drop").classList.add("busy");
  try {
    const res = await api("/evaluate", { method: "POST", headers: { "Content-Type": "text/csv" }, body: await file.text() });
    lastUpload = res; renderUpload(res, file.name);
  } catch (e) { toast(e.message); $("#upload-out").classList.add("hidden"); }
  finally { $("#drop-title").textContent = "Drop a CSV here, or click to choose a file"; $("#drop").classList.remove("busy"); }
}
function renderUpload(r, name) {
  $("#upload-out").classList.remove("hidden");
  $("#up-title").textContent = name;
  $("#up-meta").innerHTML = `<span>${r.n_races} race${r.n_races > 1 ? "s" : ""}</span><span>${r.n_rows} driver rows</span><span>${r.has_actual ? "has actual results, so it is scored" : "no finish column, so predictions only"}</span>`;
  const notes = [...r.warnings];
  if (r.races_in_model_training) notes.unshift(`${r.races_in_model_training} of these races are in the data the live model was trained on, so its scores on them are optimistic. Races after the model's data cut-off are an honest test.`);
  $("#up-warn").innerHTML = notes.map((w) => `<li>${esc(w)}</li>`).join("");
  $("#up-warn").classList.toggle("hidden", !notes.length);

  const scored = r.has_actual;
  $("#up-scores").classList.toggle("hidden", !scored);
  if (scored) {
    const c = r.model, b = r.baseline, fm = (r.finishers || {}).model || c, fb = (r.finishers || {}).baseline || b;
    const kpis = [["Head-to-head accuracy", c.head_to_head_finishers_acc, b.head_to_head_finishers_acc, false, pct],
      ["Position error, finishers", fm.position_mae, fb.position_mae, true, (v) => v.toFixed(2)],
      ["Position error, everyone", c.position_mae, b.position_mae, true, (v) => v.toFixed(2)],
      ["Podium correct, finishers", fm.podium_hit, fb.podium_hit, false, pct], ["Winner correct", c.winner_hit, b.winner_hit, false, pct]];
    $("#up-kpis").innerHTML = kpis.map(([l, m, base, lower, f]) => {
      const better = lower ? m < base : m > base, same = Math.abs(m - base) < 1e-9, mx = Math.max(m, base, 1e-9) * 1.05;
      return `<div class="kpi"><div class="l">${l}</div><div class="v">${f(m)}</div>
        <div class="cmp"><span>Model</span><span class="bar"><i style="width:${m / mx * 100}%;background:var(--red)"></i></span><span>${f(m)}</span></div>
        <div class="cmp"><span>Grid only</span><span class="bar"><i style="width:${base / mx * 100}%;background:var(--muted)"></i></span><span>${f(base)}</span></div>
        <div class="delta" style="color:${same ? "var(--muted)" : better ? "var(--ok)" : "var(--bad)"}">${same ? "same as baseline" : better ? "better than baseline" : "worse than baseline"}</div></div>`;
    }).join("");
    $("#up-acc").innerHTML = accuracyHTML(c, b);
    const rt = r.retirements || { n: 0 };
    $("#up-dnf").innerHTML = !rt.n ? `<p class="small">No retirements in this file, so every miss is a racing miss.</p>` :
      `<p class="small"><b>${rt.n}</b> cars retired (${pct(rt.rate)} of entries). A pre-race model cannot know which car will crash or break down,
        so these are scored separately: the "finishers" scores above leave them out and re-rank everyone else. Every retired car is still shown in the table with its DNF.</p>
       <p class="small">The retirement-risk model gave cars that retired an average risk of <b>${pct(rt.avg_risk_retired)}</b>, against <b>${pct(rt.avg_risk_finished)}</b> for cars that finished.
        Of the ${rt.n} cars it rated riskiest, <b>${pct(rt.caught_by_risk_model)}</b> did retire (${pct(rt.rate)} if picked at random).</p>
       <table class="plain"><thead><tr><th>Biggest retirement misses</th><th class="num">Grid</th><th class="num">Predicted</th><th class="num">Retire risk</th></tr></thead><tbody>` +
      rt.list.slice(0, 6).map((x) => `<tr><td>${esc(x.driver)} <span class="muted small">${esc(x.race)}</span></td><td class="num">${x.grid}</td><td class="num">P${x.predicted_position}</td><td class="num">${riskHTML(x.retire_risk)}</td></tr>`).join("") + "</tbody></table>";
    drawRaceChart(r.per_race, c.position_mae, b.position_mae, "#up-chart");
  }
  const races = [...new Set(r.predictions.map((p) => p.race))];
  $("#up-race").innerHTML = `<option value="">All races</option>` + races.map((x) => `<option>${esc(x)}</option>`).join("");
  $("#up-race").onchange = () => renderUploadTable(r);
  if (races.length === 1) $("#up-race").value = races[0];
  renderUploadTable(r);
  $("#up-download").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([r.csv], { type: "text/csv" })); a.download = name.replace(/\.csv$/i, "") + "_predictions.csv"; a.click();
  };
  $("#upload-out").scrollIntoView({ behavior: "smooth", block: "start" });
}
function renderUploadTable(r) {
  const sel = $("#up-race").value, rows = r.predictions.filter((p) => !sel || p.race === sel), act = r.has_actual;
  $("#up-table").innerHTML = `<thead><tr>${sel ? "" : "<th>Race</th>"}<th class="num">Pred</th><th>Driver</th><th class="num">Grid</th><th>vs grid</th><th class="num" title="10th-90th percentile finishing place if the car finishes">Likely</th><th class="num">Retire risk</th><th class="num">Pred pts</th>
      ${act ? `<th class="num">Actual</th><th>Miss</th><th class="num">Actual pts</th>` : ""}</tr></thead><tbody>` +
    rows.slice(0, 400).map((p) => { const err = act ? p.actual_position - p.predicted_position : 0;
      return `<tr>${sel ? "" : `<td class="muted">${esc(p.race)}</td>`}<td class="num"><span class="pos ${p.predicted_position <= 3 ? "top" : ""}">${p.predicted_position}</span></td>
        <td><div class="drv"><span class="teambar" style="background:${teamColor(p.team_id)}"></span><span>${esc(p.driver)}</span></div></td>
        <td class="num">${p.grid}</td><td>${chip(p.grid - p.predicted_position)}</td>
        <td class="num muted">${p.likely_from != null ? `P${p.likely_from}–${p.likely_to}` : ""}</td><td class="num">${riskHTML(p.retire_risk)}</td><td class="num pts">${p.predicted_points || "<span class='muted'>0</span>"}</td>
        ${act ? `<td class="num"><span class="pos">${p.dnf ? "DNF" : p.actual_position}</span></td><td>${p.dnf ? '<span class="chip dnf">retired</span>' : err === 0 ? '<span class="chip up">exact</span>' : (p.actual_position >= p.likely_from && p.actual_position <= p.likely_to) ? `<span class="muted small">${err > 0 ? "+" : ""}${err} · in range</span>` : `<span class="muted small">${err > 0 ? "+" : ""}${err}</span>`}</td>
        <td class="num pts">${p.actual_points || "<span class='muted'>0</span>"}</td>` : ""}</tr>`; }).join("") + "</tbody>";
}

/* =====================================================================
   NEXT RACES (upcoming, next season from the announced calendar)
   ===================================================================== */
let nextReady = false, upcomingRaces = [];
async function initNext() {
  if (nextReady) return; nextReady = true;
  try { upcomingRaces = (await api("/upcoming")).races; } catch (e) { nextReady = false; return toast(e.message); }
  if (!upcomingRaces.length) { $("#next-title").textContent = "No upcoming races in the calendar"; return; }
  $("#next-rounds").innerHTML = upcomingRaces.map((r, i) => `<button class="round ${i ? "" : "on"}" data-id="${r.raceId}" title="${esc(r.name)} · ${r.date}"><b>${r.year === upcomingRaces[0].year ? "" : `${String(r.year).slice(2)}·`}R${r.round}</b><span>${esc(r.name.slice(0, 12))}</span></button>`).join("");
  $$("#next-rounds .round").forEach((b) => b.onclick = () => { $$("#next-rounds .round").forEach((x) => x.classList.toggle("on", x === b)); loadNext(+b.dataset.id); });
  loadNext(upcomingRaces[0].raceId);
  loadLiveRecord();
}
async function loadLiveRecord() {
  let r; try { r = await api("/live-record"); } catch (e) { return; }
  const el = $("#live-record");
  const expect = `Back-test on 2025–26 for what to expect: pre-qualifying forecasts get head-to-head right about 77% of the time (finishers), race-day predictions with the real grid about 83%.`;
  if (!r.races.length) {
    el.innerHTML = `<p class="small">${r.snapshots ? `<b>${r.snapshots}</b> forecasts saved so far (first on ${esc(r.first_snapshot)}), each before its race.` : "No forecasts saved yet."}
      The first score appears after the next race's result is published (the weekly update runs on Mondays).</p><p class="muted small">${expect}</p>`;
    return;
  }
  const row = (label, part) => part ? `<tr><td><b>${label}</b><div class="muted small">vs ${esc(part.baseline_name)}</div></td>
    <td class="num"><b>${pct(part.model.head_to_head_finishers_acc)}</b></td><td class="num muted">${pct(part.baseline.head_to_head_finishers_acc)}</td>
    <td class="num">${part.model.position_mae.toFixed(2)}</td><td class="num muted">${part.baseline.position_mae.toFixed(2)}</td><td class="num">${pct(part.model.winner_hit)}</td></tr>` : "";
  el.innerHTML = `<table class="plain acc"><thead><tr><th>${r.races.length} race(s) scored</th><th class="num">Head-to-head</th><th class="num">Baseline</th><th class="num">Position error</th><th class="num">Baseline</th><th class="num">Winner</th></tr></thead><tbody>
    ${row("Pre-qualifying forecast", r.pre_qualifying)}${row("Race-day (real grid)", r.race_day)}</tbody></table>
    <table class="plain" style="margin-top:.8rem"><thead><tr><th>Race</th><th>Forecast saved</th><th>Predicted winner</th><th>Actual winner</th><th class="num">Head-to-head</th></tr></thead><tbody>` +
    r.races.map((x) => `<tr><td>${x.year} R${x.round} · ${esc(x.race)}</td><td class="muted">${esc(x.forecast_made)}</td><td>${esc(x.predicted_winner)}</td>
      <td>${x.predicted_winner === x.actual_winner ? "✓ " : ""}${esc(x.actual_winner)}</td><td class="num">${pct(x.pre_qualifying.head_to_head_finishers_acc)}</td></tr>`).join("") +
    `</tbody></table><p class="muted small" style="margin-top:.6rem">${r.pending} saved race(s) still waiting for results. ${expect}</p>`;
}
async function loadNext(id) {
  $("#next-title").textContent = "Predicting…";
  let d; try { d = await api(`/upcoming/${id}/prediction`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }); } catch (e) { return toast(e.message); }
  const rs = d.results;
  $("#next-eyebrow").textContent = `${d.year} · Round ${d.round} · ${new Date(d.date).toLocaleDateString(undefined, { dateStyle: "long" })}`;
  $("#next-title").textContent = `${d.name} Grand Prix`;
  const wx = d.weather ? `${d.weather.rain > 0.5 ? "🌧" : "☀"} forecast ${d.weather.air_temp ?? "?"}°C, ${d.weather.rain ?? 0} mm rain` : "no forecast yet (Open-Meteo covers 16 days ahead)";
  $("#next-meta").innerHTML = `<span>${esc(d.circuit)}</span><span>${esc(wx)}</span><span>calendar: ${esc(d.source)}</span>`;
  $("#next-kpis").innerHTML = mini("Predicted winner", esc(rs[0].code)) + mini("Avg retire risk", pct(rs.reduce((a, r) => a + r.retire_risk, 0) / rs.length)) +
    mini("Days to go", Math.max(0, Math.ceil((new Date(d.date) - new Date()) / 864e5)));
  $("#next-note").textContent = `This is a pre-qualifying forecast: the grid is projected from each driver's last 5 starts. ${d.lineup_note}`;
  $("#next-podium").innerHTML = podiumHTML("Predicted podium", rs, "predicted_position");
  const risky = [...rs].sort((a, b) => b.retire_risk - a.retire_risk).slice(0, 6), mx = Math.max(...risky.map((r) => r.retire_risk));
  $("#next-risk").innerHTML = risky.map((r) => `<div class="odds-row"><span class="drv"><span class="teambar" style="background:${teamColor(r.constructorId)};height:20px"></span><b>${esc(r.code)}</b><span class="muted small">${esc(r.team)}</span></span>
    <div class="track"><div class="fill" style="width:${r.retire_risk / mx * 100}%;background:${teamColor(r.constructorId)}"></div></div><b class="num">${pct(r.retire_risk)}</b></div>`).join("");
  $("#next-table").innerHTML = `<thead><tr><th class="num">Pred</th><th>Driver</th><th>Team</th><th class="num">Projected grid</th><th>vs grid</th><th class="num">Pred pts</th><th class="num">Retire risk</th><th>Why (main factors)</th></tr></thead><tbody>` +
    rs.map((r) => `<tr><td class="num"><span class="pos ${r.predicted_position <= 3 ? "top" : ""}">${r.predicted_position}</span></td>
      <td><div class="drv"><span class="teambar" style="background:${teamColor(r.constructorId)}"></span><span class="code">${esc(r.code)}</span><span class="name">${esc(r.driver)}</span></div></td>
      <td class="muted">${esc(r.team)}</td><td class="num">${r.grid}</td><td>${chip(r.grid - r.predicted_position)}</td>
      <td class="num pts">${r.predicted_points || "<span class='muted'>0</span>"}</td><td class="num">${riskHTML(r.retire_risk)}</td><td>${whyChips(r.factors, 2)}</td></tr>`).join("") + "</tbody>";
}

/* =====================================================================
   SEASON SIMULATOR
   ===================================================================== */
let simReady = false;
async function initSim() {
  if (simReady) return; simReady = true;
  const seasons = await api("/seasons");
  let up = []; try { up = (await api("/upcoming")).races; } catch {}
  const future = [...new Set(up.map((x) => x.year))].filter((y) => !seasons.includes(y));
  $("#sim-season").innerHTML = [...future.sort((a, b) => b - a), ...seasons].map((y) => `<option>${y}</option>`).join("");
  const setRounds = async () => {
    const y = +$("#sim-season").value;
    const races = future.includes(y) ? [] : await api(`/seasons/${y}/races`);
    const r = $("#sim-round"); r.max = races.length; r.value = races.length ? Math.max(1, Math.round(races.length / 2)) : 0;
    r.dataset.names = JSON.stringify(Object.fromEntries(races.map((x) => [x.round, x.name])));
    showRound();
  };
  const showRound = () => { const r = $("#sim-round"), names = JSON.parse(r.dataset.names || "{}");
    $("#sim-round-label").textContent = +r.value === 0 ? "before the season starts (pre-season odds)" : `after round ${r.value} of ${r.max}${names[r.value] ? ` (${names[r.value]})` : ""}`; };
  $("#sim-season").onchange = setRounds; $("#sim-round").oninput = showRound;
  $("#sim-run").onclick = runSim;
  await setRounds(); runSim();
}
async function runSim() {
  const y = $("#sim-season").value, r = $("#sim-round").value, n = $("#sim-n").value;
  $("#sim-run").disabled = true; $("#sim-run").textContent = "Simulating…";
  try { renderSimResult(await api(`/simulate?year=${y}&after_round=${r}&n=${n}`)); }
  catch (e) { toast(e.message); }
  finally { $("#sim-run").disabled = false; $("#sim-run").textContent = "Run simulation"; }
}
function renderSimResult(s) {
  const ds = s.drivers, top = ds.filter((d) => d.p_champion >= 0.001 || d.p_top3 >= 0.05).slice(0, 8);
  $("#sim-head").innerHTML = `<div class="hero-main"><div class="eyebrow">${s.year} · ${s.after_round ? `after round ${s.after_round}` : "pre-season"} · ${s.rounds_left} races left · ${s.n_sims.toLocaleString()} simulated seasons</div>
    <h1>${ds[0].p_champion >= .5 ? `${esc(ds[0].driver)} is the favourite` : "Open title fight"}</h1>
    <div class="hero-meta"><span>${pct(ds[0].p_champion)} title chance for ${esc(ds[0].code)}</span>${ds[1] ? `<span>${esc(ds[1].code)} ${pct(ds[1].p_champion)}</span>` : ""}${ds[2] ? `<span>${esc(ds[2].code)} ${pct(ds[2].p_champion)}</span>` : ""}</div></div>`;
  const mx = Math.max(...top.map((d) => d.p_champion), .01);
  $("#sim-odds").innerHTML = top.map((d) => `<div class="odds-row"><span class="drv"><span class="teambar" style="background:${teamColor(d.constructorId)};height:20px"></span><b>${esc(d.code)}</b><span class="muted small">${esc(d.team)}</span></span>
      <div class="track"><div class="fill" style="width:${d.p_champion / mx * 100}%;background:${teamColor(d.constructorId)}"></div></div><b class="num">${d.p_champion < .001 ? "<0.1%" : pct(d.p_champion)}</b></div>`).join("");
  const pmax = Math.max(...ds.map((d) => d.points_p90), 1);
  $("#sim-table").innerHTML = `<thead><tr><th>Driver</th><th class="num">Points now</th><th>Expected final points (10th–90th percentile)</th><th class="num">Title</th><th class="num">Top 3</th><th class="num">Exp. wins</th></tr></thead><tbody>` +
    ds.map((d) => `<tr><td><div class="drv"><span class="teambar" style="background:${teamColor(d.constructorId)}"></span><span class="code">${esc(d.code)}</span><span class="name">${esc(d.driver)}</span></div></td>
      <td class="num">${d.points_now}</td>
      <td><div class="range"><div class="rbar" style="left:${d.points_p10 / pmax * 100}%;width:${Math.max((d.points_p90 - d.points_p10) / pmax * 100, .5)}%;background:${teamColor(d.constructorId)}"></div>
        <div class="rmid" style="left:${d.expected_points / pmax * 100}%"></div></div><span class="muted small">${Math.round(d.expected_points)} (${Math.round(d.points_p10)}–${Math.round(d.points_p90)})</span></td>
      <td class="num"><b>${d.p_champion < .001 ? "–" : pct(d.p_champion)}</b></td><td class="num">${d.p_top3 < .001 ? "–" : pct(d.p_top3)}</td><td class="num">${d.expected_wins.toFixed(1)}</td></tr>`).join("") + "</tbody>";
  $("#sim-actual").innerHTML = s.actual_final ? `<div class="card-head"><h3>What actually happened</h3><span class="hint">final ${s.year} standings</span></div>` +
    s.actual_final.slice(0, 5).map((a) => `<div class="surprise"><span class="pos ${a.position === 1 ? "top" : ""}">${a.position}</span><b style="width:auto">${esc(a.driver)}</b><span class="muted small" style="margin-left:auto">${a.points} pts</span></div>`).join("") +
    `<p class="muted small" style="margin-top:.6rem">Back-tested on every season since 2014 from one third, half and two thirds of the way through, the simulator's favourite became champion 72% of the time.</p>` : `<p class="muted small">Season not finished in the data yet.${s.after_round ? "" : " Pre-season odds use last season's line-up; driver moves for the new season are not in the data yet."}</p>`;
}

/* =====================================================================
   BOOT
   ===================================================================== */
(async () => {
  const st = $("#model-status");
  try {
    const card = await api("/model");
    st.classList.add("live");
    $(".txt", st).textContent = `Model v${card.model_version ?? "?"} live · data to ${card.data.latest_year} R${card.data.latest_round}`;
  } catch (e) { st.classList.add("down"); $(".txt", st).textContent = "Model offline"; toast(e.message); return; }
  await loadSeasons();
  const want = location.hash.slice(1);
  if (["grid", "mlops", "data", "sim", "next"].includes(want)) showTab(want);
})();
