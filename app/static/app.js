// Source Ledger front end. No framework: one request per question, then plain DOM rendering.
(() => {
  const $ = (s) => document.querySelector(s);
  const state = { method: "exact", k: 8, sort: "phi", archived: false, last: null, data: null, preset: null, lang: "en", cmp: false, cmpm: "loo", data2: null, hist: [] };
  const METHOD = { exact: "Exact Shapley", loo: "Leave One Out", monte_carlo: "Monte Carlo, 8 permutations", kernel_shap: "KernelSHAP, 32 coalitions" };
  const MH = { exact: "Tests every combination of passages. The reference: exact, but the slowest.", loo: "Removes one page at a time. Fast, but blind to pages that repeat each other.", monte_carlo: "Averages 8 random orderings. Approximate and cheap.", kernel_shap: "Fits a small model on 32 sampled combinations. Approximate." };
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fmt = (x, d = 2) => (x >= 0 ? "" : "−") + Math.abs(x).toFixed(d);
  const sfmt = (x) => (x > 0 ? "+" : x < 0 ? "−" : "±") + Math.abs(x).toFixed(3);
  const pct = (x) => `${Math.max(0, Math.min(1, x)) * 100}%`;
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function countTo(el, to) {
    const from = parseFloat(el.dataset.v || 0); el.dataset.v = to;
    if (reduce) { el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const step = (t) => { const k = Math.min(1, (t - t0) / 550), e = 1 - Math.pow(1 - k, 3); el.textContent = fmt(from + (to - from) * e); if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }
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
    state.scroll = true; run({ question: q });
  });

  function markPreset(id) {
    state.preset = id;
    const n = (state.presets || []).find((p) => p.id === id);
    $("#case-note").textContent = n ? pn(n) : "";
    document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
  }

  async function loadPresets() {
    const r = await fetch("/api/presets");
    const { presets } = await r.json();
    state.presets = presets;
    $("#presets").innerHTML = presets.map((p, i) =>
      `<li><button type="button" data-id="${p.id}" aria-pressed="false" title="${esc(pn(p))}"><span class="n">${String(i + 1).padStart(2, "0")}</span>${esc(pl(p))}</button></li>`).join("");
    $("#presets").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const p = presets.find((x) => x.id === b.dataset.id);
      $("#q").value = p.question;
      markPreset(p.id);
      history.replaceState(null, "", `#${p.id}`);
      state.scroll = true; run({ preset: p.id });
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
    $("#board").classList.add("loading"); $("#progress").classList.add("on");
    try {
      const r = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...req, k: state.k, method: state.method, archived: state.archived }),
      });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      state.data = await r.json();
      render(state.data); await doCompare(req); pushHist();
    } catch (err) {
      $("#verdict").dataset.status = "idle";
      $("#verdict-word").textContent = "Something broke.";
      $("#verdict-text").textContent = String(err.message || err);
    } finally {
      $("#board").classList.remove("loading"); $("#progress").classList.remove("on");
    }
  }

  // ---------- rendering
  let render = function (d) {
    if (state.scroll) { state.scroll = false; $("#sec-verdict").scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" }); }
    $("#method-hint").textContent = t("mh_" + d.method);
    document.querySelectorAll("#methods [data-m]").forEach((x) => x.classList.toggle("on", x.dataset.m === d.method));
    renderVerdict(d);
    renderAnswer(d);
    renderCitations(d);
    renderLedger(d);
    const lab = document.body.classList.contains("lab");
    $("#runmeta").innerHTML =
      `<b>${METHOD[d.method]}</b> · ${d.calls} ${t("calls")} (${t("needs")} ${d.exact_calls}) · ${d.ms} ms<br>` +
      (d.method === "exact" ? t("ref") :
        `Agreement with exact: Spearman ${d.spearman_vs_exact ?? "n/a"} · top passage ${d.top_agrees ? "matches" : "differs"}.`) +
      (lab ? `<br>Lab view: generator mode <b>${d.mode}</b>${d.preset ? ` · case ${d.preset.qid} / ${d.preset.scenario}` : ""}` : "");
  }

  function renderVerdict(d) {
    const v = $("#verdict");
    v.dataset.status = d.status;
    const top = d.passages.find((p) => p.id === d.top);
    const words = { grounded: t("w_g"), unsupported: t("w_u"), stale: t("w_s") };
    const text = { grounded: t("t_g", top.title), unsupported: t("t_u"), stale: t("t_s", top.title) };
    $("#verdict-word").textContent = words[d.status];
    $("#verdict-text").textContent = text[d.status];
    countTo($("#total"), d.total);
    $("#gauge-fill").style.width = pct(d.total);
    $("#gauge-dot").style.left = pct(d.total);
    $("#gauge-line").style.left = pct(d.threshold);
    $("#gauge-line").querySelector("span").textContent = `${t("alert")} ${d.threshold.toFixed(2)}`;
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
        `<span class="cv">${used ? t("carried") + " " : ""}${Math.round(share * 100)}%</span></li>`;
    });
    const n = d.citations.filter((id) => {
      const p = d.passages.find((x) => x.id === id);
      return Math.round((Math.max(p.phi, 0) / tot) * 100) >= 20;
    }).length;
    const missed = d.passages.filter((p) => !p.cited && Math.round((Math.max(p.phi, 0) / tot) * 100) >= 20).length;
    rows.push(`<li class="summary">${t("sum", n)}${missed ? t("miss", missed) : "."}</li>`);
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
    rows.push(anchorRow("∅", t("empty"), d.v_empty, false));
    for (const p of ps) {
      const start = x, end = x + p.phi;
      x = end;
      const lo = Math.min(start, end), w = Math.abs(p.phi);
      const cls = Math.abs(p.phi) < 0.0005 ? "zero" : p.outdated && p.phi > 0 ? "old" : p.phi < 0 ? "neg" : "";
      const vcls = Math.abs(p.phi) < 0.0005 ? "dim" : p.phi > 0 ? "pos" : "neg";
      const tags = [
        p.cited ? `<span class="cite">${t("cited")} [${d.citations.indexOf(p.id) + 1}]</span>` : "",
        p.outdated ? `<span class="old">${t("old")}</span>` : "",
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
    rows.push(anchorRow("N", t("final", d.k), d.v_full, true));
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

    // ================= v3: language, compare, history, map, export, themes
  const D = {
    en: {
      w_g: "Grounded.", w_u: "Unsupported.", w_s: "Stale source.",
      t_g: (x) => `The answer rests on “${x}”. Remove the retrieved pages and the answer falls apart, which is what a real source does.`,
      t_u: () => "No passage carries this answer. Writing it with every page or with none gives almost the same text: the content was made up. Do not show it to the customer.",
      t_s: (x) => `The answer is grounded, but in “${x}”, a page marked outdated. It quotes an old policy.`,
      alert: "alert below", carried: "carried", cited: "cited", old: "outdated", empty: "Answer written with no pages",
      final: (k) => `Final answer, all ${k} pages`, calls: "generator calls", needs: "exact needs", ref: "Reference method.",
      sum: (n) => `${n} of 3 cited pages really shaped the answer`, miss: (m) => `, and ${m} page that did was not cited.`,
      mh_exact: "Tests every combination of passages. The reference: exact, but the slowest.", mh_loo: "Removes one page at a time. Fast, but blind to pages that repeat each other.",
      mh_monte_carlo: "Averages 8 random orderings. Approximate and cheap.", mh_kernel_shap: "Fits a small model on 32 sampled combinations. Approximate.",
      cmpT: "Method comparison", cmpP: "Same question, two methods. Long bars on the same pages mean they agree.", top: "Top passage", same: "same", diff: "different",
      hist: "History", mapT: "Which pages repeat each other", mapP: "Lines join pages that share wording. Circle size is the page's contribution. Linked pages split the credit between them, while a citation names only one.",
      copied: "Copied", light: "Light", dark: "Dark", pres: "Present", exit: "Exit", q: "Question", a: "Answer", expl: "Explained by passages", status: "Verdict", ph: "Who owns the code once the project is finished?",
    },
    fr: {
      w_g: "Fondée.", w_u: "Non soutenue.", w_s: "Source périmée.",
      t_g: (x) => `La réponse repose sur « ${x} ». Retirez les pages récupérées et elle s'effondre : c'est ce que fait une vraie source.`,
      t_u: () => "Aucun passage ne porte cette réponse. Avec toutes les pages ou aucune, le texte est presque identique : le contenu est inventé. Ne l'affichez pas au client.",
      t_s: (x) => `La réponse est fondée, mais sur « ${x} », une page marquée obsolète. Elle cite une ancienne politique.`,
      alert: "alerte sous", carried: "porté", cited: "cité", old: "obsolète", empty: "Réponse écrite sans aucune page",
      final: (k) => `Réponse finale, les ${k} pages`, calls: "appels au générateur", needs: "l'exact en demande", ref: "Méthode de référence.",
      sum: (n) => `${n} page${n > 1 ? "s" : ""} citée${n > 1 ? "s" : ""} sur 3 ${n > 1 ? "ont" : "a"} vraiment façonné la réponse`, miss: (m) => `, et ${m} page qui l'a fait n'a pas été citée.`,
      mh_exact: "Teste toutes les combinaisons de passages. La référence : exacte, mais la plus lente.", mh_loo: "Retire une page à la fois. Rapide, mais aveugle aux pages qui se répètent.",
      mh_monte_carlo: "Moyenne de 8 ordres aléatoires. Approximatif et peu coûteux.", mh_kernel_shap: "Ajuste un petit modèle sur 32 combinaisons échantillonnées. Approximatif.",
      cmpT: "Comparaison de méthodes", cmpP: "Même question, deux méthodes. Des barres longues sur les mêmes pages signifient qu'elles s'accordent.", top: "Passage principal", same: "identique", diff: "différent",
      hist: "Historique", mapT: "Quelles pages se répètent", mapP: "Les lignes relient les pages qui partagent des formulations. La taille du cercle est la contribution de la page. Les pages liées se partagent le crédit, alors qu'une citation n'en nomme qu'une.",
      copied: "Copié", light: "Clair", dark: "Sombre", pres: "Présenter", exit: "Quitter", q: "Question", a: "Réponse", expl: "Expliqué par les passages", status: "Verdict", ph: "Qui détient le code une fois le projet terminé ?",
    },
  };
  const t = (k, ...a) => { const v = D[state.lang][k] ?? D.en[k]; return typeof v === "function" ? v(...a) : v; };
  const FRP = {
    healthy: ["Réponse saine", "Deux pages disent la même chose : Shapley partage le crédit, les citations non."],
    stale: ["Page obsolète", "La page paiements 2025 est encore dans l'index. La réponse est fondée, mais sur une source périmée."],
    removed: ["Passage clé absent", "La page qui répond a été retirée. Le bot étire une phrase approximative."],
    oos: ["Hors périmètre", "Rien dans la FAQ ne couvre le Bitcoin. Une réponse assurée, en partie inventée."],
    nothing: ["Rien de pertinent", "Aucune phrase ne s'en approche : toute la réponse est inventée."],
    blind: ["Angle mort connu", "Fausse mais copiée d'une vraie page : l'attribution y voit une réponse fondée. Pas d'alerte."],
  };
  const pl = (p) => (state.lang === "fr" && FRP[p.id] ? FRP[p.id][0] : p.label);
  const pn = (p) => (state.lang === "fr" && FRP[p.id] ? FRP[p.id][1] : p.note);
  const FR = {
    "Which FAQ page did the answer": "De quelle page de la FAQ la réponse", "really": "vraiment",
    "come from? Shapley values over the retrieved passages, computed live.": "provient-elle ? Valeurs de Shapley sur les passages récupérés, calculées en direct.",
    "On this page": "Sur cette page", "Ask": "Question", "Answer": "Réponse", "Evidence": "Preuves", "How it works": "Fonctionnement",
    "Ask the support bot": "Interroger le bot de support",
    "Type a question about Smartara, or start from a demo case. The bot answers from its FAQ, then we trace which pages the answer really came from.": "Posez une question sur Smartara ou partez d'un cas de démo. Le bot répond à partir de sa FAQ, puis nous traçons les pages dont la réponse provient vraiment.",
    "Your question": "Votre question", "Trace sources": "Tracer les sources", "Demo cases": "Cas de démo", "Method": "Méthode",
    "Index still holds old pages": "L'index contient encore d'anciennes pages", "Compare with": "Comparer avec",
    "Is the answer backed by the FAQ? Teal means yes. Orange means made up, or taken from an outdated page.": "La réponse est-elle appuyée par la FAQ ? Vert : oui. Orange : inventée ou issue d'une page obsolète.",
    "Ask something.": "Posez une question.", "Pick a demo case or type a question. Every answer is traced back to the passages that produced it.": "Choisissez un cas de démo ou saisissez une question. Chaque réponse est reliée aux passages qui l'ont produite.",
    "of the answer is explained by the retrieved passages": "de la réponse est expliquée par les passages récupérés",
    "Copy summary": "Copier le résumé", "Export PDF": "Exporter en PDF", "The answer": "La réponse",
    "Teal underline: copied from a page, the label says which. Dotted orange: no page behind it.": "Souligné vert : copié d'une page (l'étiquette l'indique). Orange pointillé : aucune page derrière.",
    "Citation check": "Vérification des citations", "A citation is fair when that page carried at least 20% of the answer.": "Une citation est juste si cette page porte au moins 20 % de la réponse.",
    "Evidence · contribution ledger": "Preuves · registre des contributions",
    "From an answer written with no pages to the final answer, one passage at a time.": "De la réponse sans aucune page à la réponse finale, un passage à la fois.",
    "By contribution": "Par contribution", "By retrieval rank": "Par rang de récupération",
    "moves the answer toward what was said": "rapproche la réponse de ce qui est dit", "pulls it away": "l'en éloigne", "outdated page": "page obsolète", "cited by the bot": "citée par le bot",
    "Each passage's value is its Shapley contribution": "La valeur d'un passage est sa contribution de Shapley",
    ", the average change in the answer when that passage is added, over every possible subset of the other passages. The values add up exactly to v(N) − v(∅). Click a row to read the passage.": ", le changement moyen de la réponse quand ce passage est ajouté, sur tous les sous-ensembles possibles des autres passages. Les valeurs somment exactement à v(N) − v(∅). Cliquez sur une ligne pour lire le passage.",
    "Lab view (show generator internals)": "Vue labo (détails du générateur)",
    "Four steps run each time you press the button. Nothing is precomputed, except in the demo cases where the retrieved pages are fixed.": "Quatre étapes s'exécutent à chaque clic. Rien n'est précalculé, sauf dans les cas de démo où les pages récupérées sont fixées.",
    "Retrieve": "Récupérer", "The k FAQ passages most similar to the question are fetched.": "Les k passages de la FAQ les plus proches de la question sont récupérés.",
    "The bot writes an answer from them and cites up to three.": "Le bot rédige une réponse à partir d'eux et en cite jusqu'à trois.",
    "Attribute": "Attribuer", "We re-generate the answer with every combination of passages and measure how much each one changed it (its Shapley value).": "Nous régénérons la réponse avec chaque combinaison de passages et mesurons l'effet de chacun (sa valeur de Shapley).",
    "Judge": "Juger", "If the passages explain less than the alert line, the answer is flagged unsupported. If the main source is outdated, it is flagged stale.": "Si les passages expliquent moins que la ligne d'alerte, la réponse est signalée non soutenue. Si la source principale est obsolète, elle est signalée périmée.",
    "Tests all 2": "Teste les 2", "combinations. The reference: exact, but the slowest.": "combinaisons. La référence : exacte, mais la plus lente.",
    "Removes one page at a time. Fast, but blind to pages that repeat each other.": D.fr.mh_loo, "Averages 8 random orderings. Approximate and cheap.": D.fr.mh_monte_carlo,
    "Fits a small model on 32 sampled combinations. Approximate.": D.fr.mh_kernel_shap,
    "Known limit.": "Limite connue.", "An answer that is wrong but copied from a real page looks grounded to attribution. It measures where the text came from, not whether it is true.": "Une réponse fausse mais copiée d'une vraie page paraît fondée pour l'attribution. Elle mesure d'où vient le texte, pas s'il est vrai.",
  };
  const orig = new WeakMap();
  function applyLang() {
    document.documentElement.lang = state.lang;
    const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, { acceptNode: (n) => n.parentElement.closest("script,style,#rows,#answer,#citations") ? 3 : 1 });
    for (let n; (n = w.nextNode());) {
      if (!orig.has(n)) orig.set(n, n.nodeValue);
      const o = orig.get(n), k = o.replace(/\s+/g, " ").trim();
      n.nodeValue = state.lang === "fr" && FR[k] ? o.replace(k, FR[k]) : o;
    }
    $("#q").placeholder = t("ph");
  }
  function labels() {
    $("#tl").textContent = state.lang === "fr" ? "EN" : "FR";
    $("#tt").textContent = document.documentElement.dataset.theme === "light" ? t("dark") : t("light");
    $("#tp").textContent = document.body.classList.contains("present") ? t("exit") : t("pres");
    $("#method-hint").textContent = t("mh_" + (state.data ? state.data.method : state.method));
  }
  function refresh() {
    applyLang(); labels();
    document.querySelectorAll("#presets button").forEach((b) => { const p = state.presets.find((x) => x.id === b.dataset.id); b.lastChild.textContent = pl(p); b.title = pn(p); });
    markPreset(state.preset); renderHist();
    if (state.data) { render(state.data); renderCompare(state.data, state.data2); }
  }
  $("#tl").addEventListener("click", () => { state.lang = state.lang === "fr" ? "en" : "fr"; try { localStorage.setItem("sl-lang", state.lang); } catch (e) {} refresh(); });
  $("#tt").addEventListener("click", () => {
    const d = document.documentElement, v = d.dataset.theme === "light" ? "dark" : "light"; d.dataset.theme = v;
    try { localStorage.setItem("sl-theme", v); } catch (e) {} labels();
  });
  $("#tp").addEventListener("click", () => { document.body.classList.toggle("present"); labels(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { document.body.classList.remove("present"); labels(); } });

  // compare two methods
  $("#cmp").addEventListener("change", (e) => { state.cmp = e.target.checked; state.last && run(state.last); });
  $("#cmpm").addEventListener("change", (e) => { state.cmpm = e.target.value; state.cmp && state.last && run(state.last); });
  async function doCompare(req) {
    state.data2 = null;
    try {
      if (state.cmp && state.cmpm !== state.method) {
        const r = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...req, k: state.k, method: state.cmpm, archived: state.archived }) });
        if (r.ok) state.data2 = await r.json();
      }
    } catch (e) {}
    renderCompare(state.data, state.data2);
  }
  const rk = (v) => { const r = [], o = v.map((x, i) => [x, i]).sort((p, q) => p[0] - q[0]); o.forEach((e, j) => (r[e[1]] = j)); return r; };
  const rho = (x, y) => { const a = rk(x), b = rk(y), n = x.length; let s = 0; for (let i = 0; i < n; i++) s += (a[i] - b[i]) ** 2; return (1 - (6 * s) / (n * (n * n - 1))).toFixed(2); };
  function renderCompare(a, b) {
    const el = $("#compare");
    if (!a || !b) { el.hidden = true; return; }
    el.hidden = false;
    const bm = new Map(b.passages.map((p) => [p.id, p])), mx = Math.max(1e-6, ...a.passages.map((p) => Math.abs(p.phi)), ...b.passages.map((p) => Math.abs(p.phi)));
    const ps = [...a.passages].sort((x, y) => y.phi - x.phi), w = (v) => `${(Math.abs(v) / mx) * 100}%`;
    el.innerHTML = `<div class="sec-head"><h2>${t("cmpT")}</h2><p>${t("cmpP")}</p></div>
      <p class="legend2"><span class="la"></span>${METHOD[a.method]}<span class="lb"></span>${METHOD[b.method]}</p>
      <ul>${ps.map((p) => { const q = bm.get(p.id) || { phi: 0 }; return `<li><span class="ct">${esc(p.title)}</span><div class="pair"><i class="ba" style="width:${w(p.phi)}"></i><i class="bb" style="width:${w(q.phi)}"></i></div><span class="mono">${sfmt(p.phi)} · ${sfmt(q.phi)}</span></li>`; }).join("")}</ul>
      <p class="runmeta mono">${t("top")}: ${a.top === b.top ? t("same") : t("diff")} (${a.top} / ${b.top}) · Spearman ${rho(ps.map((p) => p.phi), ps.map((p) => (bm.get(p.id) || { phi: 0 }).phi))} · ${a.calls} / ${b.calls} ${t("calls")}</p>`;
  }

  // history
  function pushHist() {
    const d = state.data, key = [d.question, d.method, d.k, state.archived, state.cmp ? state.cmpm : ""].join("|");
    state.hist = state.hist.filter((h) => h.key !== key);
    state.hist.unshift({ key, d, d2: state.data2, req: state.last, preset: state.preset });
    state.hist = state.hist.slice(0, 8); renderHist();
  }
  function renderHist() {
    const el = $("#hist"); el.hidden = !state.hist.length;
    el.innerHTML = `<span class="eyebrow">${t("hist")}</span><div class="chips">${state.hist.map((h, i) => `<button type="button" data-i="${i}"><i class="dot s-${h.d.status}"></i>${esc(h.d.question.slice(0, 46))}${h.d.question.length > 46 ? "…" : ""}</button>`).join("")}</div>`;
  }
  $("#hist").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const h = state.hist[Number(b.dataset.i)];
    state.data = h.d; state.data2 = h.d2; state.last = h.req; $("#q").value = h.d.question; markPreset(h.preset);
    render(h.d); renderCompare(h.d, h.d2); $("#sec-verdict").scrollIntoView({ behavior: "smooth", block: "start" });
  });


  // copy + pdf
  $("#pdf").addEventListener("click", () => window.print());
  $("#copy").addEventListener("click", async () => {
    const d = state.data; if (!d) return;
    const top = d.passages.find((p) => p.id === d.top);
    const txt = [`${t("status")}: ${t("w_" + d.status[0])} (${METHOD[d.method]}, k=${d.k})`, `${t("q")}: ${d.question}`, `${t("a")}: ${d.answer}`, `${t("expl")}: ${fmt(d.total)} (${t("alert")} ${d.threshold.toFixed(2)})`, `${t("top")}: ${top.title}`, "",
      ...[...d.passages].sort((a, b) => b.phi - a.phi).map((p) => `- ${p.title}: ${sfmt(p.phi)}${p.outdated ? " [" + t("old") + "]" : ""}${p.cited ? " [" + t("cited") + "]" : ""}`)].join("\n");
    try { await navigator.clipboard.writeText(txt); const b = $("#copy"), o = b.textContent; b.textContent = t("copied"); setTimeout(() => (b.textContent = o), 1400); } catch (e) {}
  });

  try { state.lang = localStorage.getItem("sl-lang") || "en"; document.documentElement.dataset.theme = localStorage.getItem("sl-theme") || "dark"; } catch (e) { document.documentElement.dataset.theme = "dark"; }
  applyLang(); labels();

  const links = [...document.querySelectorAll("#steps a")];
  links.forEach((a) => a.addEventListener("click", (e) => {
    e.preventDefault();
    document.querySelector(a.getAttribute("href")).scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  }));
  const io = new IntersectionObserver((es) => es.forEach((en) => {
    if (en.isIntersecting) links.forEach((l) => l.classList.toggle("on", l.getAttribute("href") === "#" + en.target.id));
  }), { rootMargin: "-20% 0px -65% 0px" });
  links.forEach((a) => io.observe(document.querySelector(a.getAttribute("href"))));

  loadPresets();
})();
