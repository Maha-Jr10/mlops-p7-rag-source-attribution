// Shared renderer for one checked answer: verdict, the answer with page numbers, the source
// support score, and the chart of each page's Shapley share. Used by the source check page and the
// chat. Input: the JSON of /api/ask or /api/attribute (computed live by the server).
window.Check = (() => {
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const METHOD = { exact: "Exact Shapley", loo: "Leave One Out", monte_carlo: "Monte Carlo", kernel_shap: "KernelSHAP", tmc: "TMC-Shapley", context_cite: "ContextCite" };
  const USED = 0.2;      // a page "shaped" the answer when it holds at least 20% of the positive contribution
  const SHOWN = 0.05;    // pages under 5% are grouped into "Other pages"

  const quiet = (d) => d.status === "unsupported" || d.status === "not_covered";

  function shares(d) {
    const pos = d.passages.reduce((a, p) => a + Math.max(p.phi, 0), 0) || 1;
    return d.passages.map((p) => ({ ...p, share: Math.max(p.phi, 0) / pos })).sort((a, b) => b.phi - a.phi || a.rank - b.rank);
  }

  function verdict(d, who = "bot") {
    const top = d.passages.find((p) => p.id === d.top) || d.passages[0];
    const [cls, icon, title, text] = {
      grounded: ["ok", "✓", "Supported by Smartara's pages",
        `Mostly from “${esc(top.title)}”. Without the retrieved pages the ${who} would have said something else.`],
      stale: ["bad", "!", "Supported, but by an outdated page",
        `“${esc(top.title)}” is an old version. The answer quotes a policy that no longer applies.`],
      unsupported: ["bad", "!", "No page supports this answer",
        `The ${who} writes almost the same thing with or without the pages, so it came from the model. Do not send it to the customer.`],
      not_covered: ["info", "i", "Not covered by the pages",
        `The ${who} said so itself instead of guessing. A person should answer this one.`],
    }[d.status];
    return `<div class="verdict ${cls}" role="status"><span class="icon" aria-hidden="true">${icon}</span><div><strong>${title}</strong><p>${text}</p></div></div>`;
  }

  function answer(d) {
    const rank = Object.fromEntries(d.passages.map((p) => [p.id, p.rank]));
    const anyNone = d.pieces.some((p) => !p.source);
    const html = d.pieces.map((p) => p.source
      ? `<span class="s" data-ref="${esc(p.source)}">${esc(p.text)}<sup>${rank[p.source]}</sup></span>`
      : `<span class="none">${esc(p.text)}</span>`).join(" ");
    return `<p class="answer">${html}</p>` +
      (anyNone ? `<p class="legend-line"><span class="none">Highlighted</span> text matches no retrieved page. Numbers point to the page a sentence comes from.</p>` : "");
  }

  function score(d) {
    const bad = d.total < d.threshold;
    const pct = (x) => `${Math.max(0, Math.min(1, x)) * 100}%`;
    return `<div class="score"><span class="num ${bad ? "bad" : ""}">${d.total.toFixed(2)}</span>
      <span class="lab">Source support: how much the pages changed the answer (0 = not at all, 1 = completely)</span>
      <div class="track ${bad ? "bad" : ""}"><i style="width:${pct(d.total)}"></i><b style="left:${pct(d.threshold)}"></b>
        <span style="left:${pct(d.threshold)}">alert below ${d.threshold.toFixed(2)}</span></div></div>`;
  }

  function row(p, cls, d) {
    const ci = d.citations.indexOf(p.id);
    return `<li class="${cls}" data-ref="${esc(p.id)}">
      <button type="button" class="bar-row" aria-expanded="false">
        <span class="n">${p.rank}</span>
        <span class="t">${esc(p.title)}${ci >= 0 ? `<em class="tag">cited</em>` : ""}${p.outdated ? `<em class="tag old">outdated</em>` : ""}${p.illustrative ? `<em class="tag mute">illustrative</em>` : ""}</span>
        <span class="v">${Math.round(p.share * 100)}%</span>
        <span class="bar"><i style="width:${p.share * 100}%"></i></span>
      </button>
      <div class="page-text">${esc(p.text)}<small>${esc(p.source)} · retrieved #${p.rank} · Shapley value ${p.phi >= 0 ? "+" : "−"}${Math.abs(p.phi).toFixed(3)}${d.method !== "exact" && p.phi_exact !== undefined ? ` (exact ${p.phi_exact >= 0 ? "+" : "−"}${Math.abs(p.phi_exact).toFixed(3)})` : ""}</small></div>
    </li>`;
  }

  function sources(d) {
    const rows = shares(d);
    const q = quiet(d);
    const shown = rows.filter((r) => r.share >= SHOWN).slice(0, 5);
    const rest = rows.filter((r) => !shown.includes(r));
    const restShare = rest.reduce((a, r) => a + r.share, 0);
    const used = d.citations.filter((id) => rows.find((r) => r.id === id).share >= USED).length;
    const missed = rows.filter((r) => !d.citations.includes(r.id) && r.share >= USED).length;
    const sum = d.passages.reduce((a, p) => a + p.phi, 0);
    const gap = d.v_full - d.v_empty - sum;
    const cls = (r) => [q ? "dim" : "", r.outdated && !q ? "old" : ""].join(" ");
    return `<h2>Which pages the answer came from</h2>
      <p class="sub">Each page's share of the answer, measured with ${METHOD[d.method] || d.method} over the ${d.k} retrieved pages. Click a page to read it.</p>
      ${q ? `<p class="warn-note">The pages barely changed the answer, so these shares split almost nothing.</p>` : ""}
      <ol class="bars">
        ${shown.map((r) => row(r, cls(r), d)).join("")}
        ${rest.length ? `<li class="dim" data-others>
          <button type="button" class="bar-row" aria-expanded="false"><span class="n">+${rest.length}</span><span class="t">Other pages</span>
            <span class="v">${Math.round(restShare * 100)}%</span><span class="bar"><i style="width:${restShare * 100}%"></i></span></button>
          <ul class="others">${rest.map((r) => `<li><span>${r.rank}. ${esc(r.title)}${r.phi < -0.0005 ? " (pulls the answer away)" : ""}</span><span>${Math.round(r.share * 100)}%</span></li>`).join("")}</ul>
        </li>` : ""}
      </ol>
      <div class="cites">The ${d.generator === "llm" ? "assistant" : "bot"} would cite its top <b>${d.citations.length} pages</b>.
        ${q ? "None of them backs the answer." : `<b>${used}</b> of them really shaped the answer${missed ? `, and ${missed} page that did is not among them` : ""}.`}</div>
      <details class="how"><summary>How this is measured</summary>
        <dl>
          <dt>With no pages</dt><dd><q>${esc(d.empty_answer)}</q></dd>
          <dt>Similarity to the final answer</dt><dd>${d.v_empty.toFixed(3)} with no pages, ${d.v_full.toFixed(3)} with all ${d.k}</dd>
          <dt>Source support</dt><dd>${d.total.toFixed(3)} (alert below ${d.threshold.toFixed(2)}${d.calibrated === false ? ", not tuned for this model yet" : ""})</dd>
          <dt>Method</dt><dd>${METHOD[d.method] || d.method}, ${d.calls} ${d.generator === "llm" ? "LLM calls" : "generator calls"}${d.method !== "exact" ? ` (exact needs ${d.exact_calls})` : ""}, ${d.ms >= 1000 ? `${(d.ms / 1000).toFixed(1)} s` : `${d.ms} ms`}</dd>
          ${d.method !== "exact" && d.spearman_vs_exact !== null && d.spearman_vs_exact !== undefined ? `<dt>Agreement with exact</dt><dd>Spearman ${d.spearman_vs_exact}, top page ${d.top_agrees ? "the same" : "different"}</dd>` : ""}
          ${Math.abs(gap) > 0.0005 ? `<dt>Not allocated</dt><dd>${gap.toFixed(3)}: ${METHOD[d.method]} values do not add up to the source support, unlike exact Shapley values.</dd>` : ""}
        </dl>
        <p>A page's Shapley value is its average effect on the answer over every combination of the other pages. The values add up to the source support.</p>
      </details>`;
  }

  // hover a sentence and its page lights up; click a page row to read it
  function wire(root) {
    const light = (ref, on) => root.querySelectorAll(`[data-ref="${CSS.escape(ref)}"]`).forEach((el) => el.classList.toggle("lit", on));
    root.addEventListener("mouseover", (e) => { const el = e.target.closest("[data-ref]"); if (el) light(el.dataset.ref, true); });
    root.addEventListener("mouseout", (e) => { const el = e.target.closest("[data-ref]"); if (el) light(el.dataset.ref, false); });
    root.addEventListener("click", (e) => {
      const b = e.target.closest(".bar-row");
      if (b) {
        const li = b.parentElement;
        li.classList.toggle("open");
        b.setAttribute("aria-expanded", String(li.classList.contains("open")));
        return;
      }
      const s = e.target.closest(".answer .s");
      if (s) {
        const li = root.querySelector(`.bars > li[data-ref="${CSS.escape(s.dataset.ref)}"]`);
        if (li) { li.classList.add("open"); li.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
      }
    });
  }

  return { esc, METHOD, verdict, answer, score, sources, wire, shares, quiet };
})();
