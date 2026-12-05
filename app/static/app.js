// Source check page: one question, its answer, a verdict and the chart of which pages it came from.
// Every number comes from POST /api/ask, computed live by the attribution code.
(() => {
  const $ = (s) => document.querySelector(s);
  const C = window.Check;
  const state = { presets: [], preset: null, llmMaxK: 5 };

  async function run(body) {
    $("#main").classList.add("loading");
    $("#go").disabled = true;
    try {
      const r = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...body, k: +$("#k").value, method: $("#method").value, generator: $("#gen").value, archived: $("#archived").checked }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || r.statusText);
      render(d);
    } catch (err) {
      $("#left").innerHTML = `<p class="err">Could not check this answer: ${C.esc(err.message || err)}</p>`;
      $("#right").innerHTML = "";
    } finally {
      $("#main").classList.remove("loading");
      $("#go").disabled = false;
    }
  }

  function render(d) {
    $("#left").innerHTML = `${C.verdict(d)}<h2>The ${d.generator === "llm" ? "assistant" : "bot"}'s answer</h2>${C.answer(d)}${C.score(d)}`;
    $("#right").innerHTML = C.sources(d);
    $("#note").textContent = d.preset ? d.preset.note : "";
  }

  function current() {
    return state.preset ? { preset: state.preset } : { question: $("#q").value.trim() };
  }

  function pick(id) {
    const p = state.presets.find((x) => x.id === id) || state.presets[0];
    state.preset = p.id;
    $("#q").value = p.question;
    document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === p.id)));
    history.replaceState(null, "", `#${p.id}`);
    run({ preset: p.id });
  }

  $("#ask").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("#q").value.trim();
    if (q.length < 4) return $("#q").focus();
    state.preset = null;
    document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-current", "false"));
    history.replaceState(null, "", location.pathname);
    run({ question: q });
  });
  $("#examples").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) pick(b.dataset.id); });
  ["#method", "#k", "#archived"].forEach((id) => $(id).addEventListener("change", () => run(current())));
  $("#gen").addEventListener("change", () => {
    // a real LLM costs 2^k calls per answer for exact Shapley: cap the number of pages
    const llm = $("#gen").value === "llm";
    [...$("#k").options].forEach((o) => { o.disabled = llm && +o.value > state.llmMaxK; });
    if (llm && +$("#k").value > state.llmMaxK) $("#k").value = "4";
    run(current());
  });

  fetch("/api/presets").then((r) => r.json()).then(({ presets, llm }) => {
    state.presets = presets;
    state.llmMaxK = llm.max_k;
    if (!llm.available) {
      const o = $('#gen option[value="llm"]');
      o.disabled = true;
      o.textContent = "Groq LLM (no key)";
    }
    $("#examples").innerHTML = "Examples:" + presets.map((p) => `<button type="button" data-id="${p.id}" title="${C.esc(p.note)}">${C.esc(p.label)}</button>`).join("");
    pick(location.hash.slice(1));
  });
  C.wire($("#main"));
})();
