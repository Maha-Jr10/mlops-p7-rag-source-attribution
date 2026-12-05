// Source Ledger front end. No framework: one request per question, then plain DOM rendering.
(() => {
  const $ = (s) => document.querySelector(s);
  const state = { method: "exact", k: 8, sort: "phi", archived: false, last: null, data: null, preset: null };
  const METHOD = { exact: "Exact Shapley", loo: "Leave One Out", monte_carlo: "Monte Carlo, 8 permutations", kernel_shap: "KernelSHAP, 32 coalitions" };
  const fmt = (x, d = 2) => (x >= 0 ? "" : "−") + Math.abs(x).toFixed(d);
  const sfmt = (x) => (x > 0 ? "+" : x < 0 ? "−" : "±") + Math.abs(x).toFixed(3);
  const pct = (x) => `${Math.max(0, Math.min(1, x)) * 100}%`;
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ---------- controls
  function bindSeg(id, key, cb) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      $(id).querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      state[key] = key === "k" ? Number(b.dataset.v) : b.dataset.v;
      cb();
    });
  }
  bindSeg("#method", "method", () => state.last && run(state.last));
  bindSeg("#k", "k", () => state.last && run(state.last));
  bindSeg("#sort", "sort", () => state.data && renderLedger(state.data));
  $("#archived").addEventListener("change", (e) => { state.archived = e.target.checked; if (state.last && !state.last.preset) run(state.last); });
  $("#labview").addEventListener("change", (e) => { document.body.classList.toggle("lab", e.target.checked); state.data && render(state.data); });

  $("#ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("#q").value.trim();
    if (q.length < 4) { $("#q").focus(); return; }
    markPreset(null);
    run({ question: q });
  });

  function markPreset(id) {
    state.preset = id;
    document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
  }

  async function loadPresets() {
    const r = await fetch("/api/presets");
    const { presets } = await r.json();
    $("#presets").innerHTML = presets.map((p, i) =>
      `<li><button type="button" data-id="${p.id}" aria-pressed="false" title="${esc(p.note)}"><span class="n">${String(i + 1).padStart(2, "0")}</span>${esc(p.label)}</button></li>`).join("");
    $("#presets").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const p = presets.find((x) => x.id === b.dataset.id);
      $("#q").value = p.question;
      markPreset(p.id);
      history.replaceState(null, "", `#${p.id}`);
      run({ preset: p.id });
    });
    // open on the first case so the board is never empty in a demo
    const first = presets.find((p) => `#${p.id}` === location.hash) || presets[0];
    $("#q").value = first.question;
    markPreset(first.id);
    run({ preset: first.id });
  }

  // ---------- request
  async function run(req) {
    state.last = req;
    $("#board").classList.add("loading");
    try {
      const r = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...req, k: state.k, method: state.method, archived: state.archived }),
      });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      state.data = await r.json();
      render(state.data);
    } catch (err) {
      $("#verdict").dataset.status = "idle";
      $("#verdict-word").textContent = "Something broke.";
      $("#verdict-text").textContent = String(err.message || err);
    } finally {
      $("#board").classList.remove("loading");
    }
  }

  // ---------- rendering
  function render(d) {
    renderVerdict(d);
    renderAnswer(d);
    renderCitations(d);
    renderLedger(d);
    const lab = document.body.classList.contains("lab");
    $("#runmeta").innerHTML =
      `<b>${METHOD[d.method]}</b> · ${d.calls} generator calls (exact needs ${d.exact_calls}) · ${d.ms} ms<br>` +
      (d.method === "exact" ? "Reference method." :
        `Agreement with exact: Spearman ${d.spearman_vs_exact ?? "n/a"} · top passage ${d.top_agrees ? "matches" : "differs"}.`) +
      (lab ? `<br>Lab view: generator mode <b>${d.mode}</b>${d.preset ? ` · case ${d.preset.qid} / ${d.preset.scenario}` : ""}` : "");
  }

  function renderVerdict(d) {
    const v = $("#verdict");
    v.dataset.status = d.status;
    const top = d.passages.find((p) => p.id === d.top);
    const words = { grounded: "Grounded.", unsupported: "Unsupported.", stale: "Stale source." };
    const text = {
      grounded: `The answer rests on “${top.title}”. Remove the retrieved pages and the answer falls apart, which is what a real source does.`,
      unsupported: `No passage carries this answer. Writing it with every page or with none gives almost the same text: the content was made up. Do not show it to the customer.`,
      stale: `The answer is grounded, but in “${top.title}”, a page marked outdated. It quotes an old policy.`,
    };
    $("#verdict-word").textContent = words[d.status];
    $("#verdict-text").textContent = text[d.status];
    $("#total").textContent = fmt(d.total);
    $("#gauge-fill").style.width = pct(d.total);
    $("#gauge-dot").style.left = pct(d.total);
    $("#gauge-line").style.left = pct(d.threshold);
    $("#gauge-line").querySelector("span").textContent = `alert below ${d.threshold.toFixed(2)}`;
  }

  function renderAnswer(d) {
    $("#answer").innerHTML = d.pieces.map((p) => p.source
      ? `<span class="src">${esc(p.text)}</span><sup>${p.source}</sup>`
      : `<span class="nosrc">${esc(p.text)}</span><sup>no source</sup>`).join(" ");
  }

  function renderCitations(d) {
    const tot = d.passages.reduce((a, p) => a + Math.max(p.phi, 0), 0) || 1;
    const rows = d.citations.map((id, i) => {
      const p = d.passages.find((x) => x.id === id);
      const share = Math.max(p.phi, 0) / tot;
      const used = Math.round(share * 100) >= 20;
      return `<li class="${used ? "used" : "idle"}"><span class="cn">[${i + 1}]</span><span class="ct">${esc(p.title)}</span>` +
        `<span class="cv">${used ? "carried " : ""}${Math.round(share * 100)}%</span></li>`;
    });
    const n = d.citations.filter((id) => {
      const p = d.passages.find((x) => x.id === id);
      return Math.round((Math.max(p.phi, 0) / tot) * 100) >= 20;
    }).length;
    const missed = d.passages.filter((p) => !p.cited && Math.round((Math.max(p.phi, 0) / tot) * 100) >= 20).length;
    rows.push(`<li class="summary">${n} of 3 cited pages really shaped the answer` +
      (missed ? `, and ${missed} page that did was not cited.` : ".") + "</li>");
    $("#citations").innerHTML = rows.join("");
  }

  // x scale of the ledger: [0, 1] unless the running sum leaves it (negative contributions)
  let dom = [0, 1];
  const X = (v) => `${((v - dom[0]) / (dom[1] - dom[0])) * 100}%`;
  const W = (v) => `${(v / (dom[1] - dom[0])) * 100}%`;

  function renderLedger(d) {
    const ps = [...d.passages];
    if (state.sort === "phi") ps.sort((a, b) => b.phi - a.phi || a.rank - b.rank);
    let c = d.v_empty, lo0 = Math.min(0, c), hi0 = Math.max(1, c);
    for (const p of ps) { c += p.phi; lo0 = Math.min(lo0, c); hi0 = Math.max(hi0, c); }
    dom = [lo0 < 0 ? Math.floor(lo0 * 4) / 4 : 0, hi0 > 1 + 1e-6 ? Math.ceil(hi0 * 4) / 4 : 1];
    const ticks = [];
    for (let t = dom[0]; t <= dom[1] + 1e-9; t += 0.25) ticks.push(Math.round(t * 100) / 100);
    $(".axis").innerHTML = ticks.map((t, i) => {
      const tr = i === 0 ? "0" : i === ticks.length - 1 ? "-100%" : "-50%";
      const label = Number.isInteger(t) ? String(t) : t.toFixed(2);
      return `<span style="left:${X(t)};transform:translateX(${tr})">${label}</span>`;
    }).join("");
    $("#rows").style.setProperty("--grid", `${(0.25 / (dom[1] - dom[0])) * 100}%`);
    let x = d.v_empty;
    const rows = [];
    rows.push(anchorRow("∅", "Answer written with no pages", d.v_empty, false));
    for (const p of ps) {
      const start = x, end = x + p.phi;
      x = end;
      const lo = Math.min(start, end), w = Math.abs(p.phi);
      const cls = Math.abs(p.phi) < 0.0005 ? "zero" : p.outdated && p.phi > 0 ? "old" : p.phi < 0 ? "neg" : "";
      const vcls = Math.abs(p.phi) < 0.0005 ? "dim" : p.phi > 0 ? "pos" : "neg";
      const tags = [
        p.cited ? `<span class="cite">cited [${d.citations.indexOf(p.id) + 1}]</span>` : "",
        p.outdated ? `<span class="old">outdated</span>` : "",
        p.illustrative ? `<span>illustrative</span>` : "",
        `<span>${p.id}</span>`,
        p.copied ? `<span class="copied lab-only">copied</span>` : "",
      ].join("");
      rows.push(`<li class="row" data-id="${p.id}" tabindex="0">
        <div class="lab"><span class="rk">${String(p.rank).padStart(2, "0")}</span><span class="tt">${esc(p.title)}</span><span class="tags">${tags}</span></div>
        <div class="bar-area"><div class="bar ${cls}" style="left:${X(lo)};width:${W(w)}"></div></div>
        <div class="val ${vcls}">${sfmt(p.phi)}</div>
        <div class="body">${esc(p.text)}<span class="src">${esc(p.source)} · retrieval cosine ${p.retrieval.toFixed(3)}${state.method !== "exact" ? ` · exact &phi; ${sfmt(p.phi_exact)}` : ""}</span></div>
      </li>`);
    }
    rows.push(anchorRow("N", `Final answer, all ${d.k} pages`, d.v_full, true));
    $("#rows").innerHTML = rows.join("");
  }

  function anchorRow(sym, label, value, final) {
    return `<li class="row anchor ${final ? "final" : ""}">
      <div class="lab"><span class="rk">${sym}</span><span class="tt">${label}</span></div>
      <div class="bar-area"><div class="tick" style="left:${X(value)}"></div></div>
      <div class="val dim">${value.toFixed(3)}</div></li>`;
  }

  // ---------- interactions on rows
  $("#rows").addEventListener("click", (e) => {
    const row = e.target.closest(".row:not(.anchor)");
    if (row) row.classList.toggle("open");
  });
  $("#rows").addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && e.target.matches(".row")) { e.preventDefault(); e.target.classList.toggle("open"); }
  });
  const tip = $("#tip");
  $("#rows").addEventListener("mousemove", (e) => {
    const row = e.target.closest(".row:not(.anchor)");
    if (!row || !state.data || !e.target.closest(".bar-area, .val")) { tip.hidden = true; return; }
    const p = state.data.passages.find((x) => x.id === row.dataset.id);
    tip.innerHTML = `<b>${p.id}</b> · retrieved #${p.rank}<br>&phi; = <b>${sfmt(p.phi)}</b>` +
      (state.method !== "exact" ? ` (exact <b>${sfmt(p.phi_exact)}</b>)` : "") +
      `<br>${p.cited ? "Cited by the bot. " : "Not cited. "}${p.outdated ? "Outdated page." : ""}`;
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - 300)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  $("#rows").addEventListener("mouseleave", () => { tip.hidden = true; });

  loadPresets();
})();
