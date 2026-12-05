// Support chat. Each turn sends the whole conversation (the server is stateless). Step 1 /api/chat
// returns the reply (one LLM call). Step 2 /api/attribute checks it: the same reply rewritten from
// every subset of the retrieved pages, then Shapley values. The right panel shows the check of the
// selected reply. Conversations, with their checks, are saved in this browser (localStorage) and
// listed on the left, so "New chat" never loses an earlier one.
(() => {
  const $ = (s) => document.querySelector(s);
  const C = window.Check;
  const esc = C.esc;
  const KEY = "smartara.chats.v1";
  const LABEL = { grounded: "Supported", stale: "Outdated source", unsupported: "Not supported", not_covered: "Not covered" };
  const panel = $("#check");
  const box = $("#msg");
  // a conversation: { id, title, updated_at, messages: [{role, content}], turns: [{question, reply, status, data, error, k, method}] }
  let chats = load();
  let active = null;          // the open conversation (null = a new one, saved at its first reply)
  let selected = -1;          // index of the reply shown on the right
  let busy = false;
  let example = null;
  let confirming = null;

  function load() {
    try {
      const list = JSON.parse(localStorage.getItem(KEY) || "[]");
      // a check still running when the page was closed will never finish
      list.forEach((c) => c.turns.forEach((t) => { if (t.status === "pending") { t.status = "error"; t.error = "interrupted, the page was closed"; } }));
      return list;
    } catch { return []; }
  }
  // save without the DOM references
  function persist() {
    const plain = chats.map((c) => ({ ...c, turns: c.turns.map(({ el, ...t }) => t) }));
    try { localStorage.setItem(KEY, JSON.stringify(plain)); } catch { /* storage full: keep working in memory */ }
    renderHistory();
  }
  const newChat = () => ({ id: `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, title: "", updated_at: new Date().toISOString(), messages: [], turns: [] });

  // ---------- history sidebar
  const DAY = 864e5;
  const startOfDay = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  function groupOf(iso) {
    const diff = (startOfDay(new Date()) - startOfDay(new Date(iso))) / DAY;
    return diff <= 0 ? "Today" : diff === 1 ? "Yesterday" : diff < 7 ? "Previous 7 days" : "Older";
  }
  const timeOf = (iso) => groupOf(iso) === "Today"
    ? new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : new Date(iso).toLocaleDateString([], { day: "numeric", month: "short" });

  function renderHistory() {
    const list = [...chats].sort((a, b) => b.updated_at.localeCompare(a.updated_at));
    if (!list.length) { $("#hist-list").innerHTML = `<p class="hist-note">Your conversations will appear here, so you can come back to any of them.</p>`; return; }
    $("#hist-list").innerHTML = ["Today", "Yesterday", "Previous 7 days", "Older"].map((g) => {
      const items = list.filter((c) => groupOf(c.updated_at) === g);
      if (!items.length) return "";
      return `<section class="hist-group"><h2>${g}</h2><ul>${items.map((c) => {
        const on = active && c.id === active.id;
        const done = c.turns.filter((t) => t.status === "done");
        const bad = done.filter((t) => t.data.status !== "grounded").length;
        return `<li class="hist-item ${on ? "is-active" : ""}" data-id="${c.id}">
          <button type="button" class="hist-open" ${on ? 'aria-current="true"' : ""}>
            <span class="hist-title">${esc(c.title)}</span>
            <span class="hist-meta">${done.length ? `<span class="dot ${bad ? "bad" : ""}"></span>${bad ? `${bad} alert${bad > 1 ? "s" : ""}` : "all supported"} · ` : ""}${timeOf(c.updated_at)}</span>
          </button>
          ${confirming === c.id
            ? `<span class="hist-confirm"><button type="button" class="yes" data-act="delete">Delete</button><button type="button" data-act="keep" aria-label="Keep conversation">✕</button></span>`
            : `<button type="button" class="hist-del" data-act="ask" aria-label="Delete conversation: ${esc(c.title)}">✕</button>`}
        </li>`;
      }).join("")}</ul></section>`;
    }).join("");
  }

  $("#hist-list").addEventListener("click", (e) => {
    const li = e.target.closest(".hist-item");
    if (!li || busy) return;
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "ask") { confirming = li.dataset.id; return renderHistory(); }
    if (act === "keep") { confirming = null; return renderHistory(); }
    if (act === "delete") {
      chats = chats.filter((c) => c.id !== li.dataset.id);
      confirming = null;
      persist();
      if (active && active.id === li.dataset.id) startNew();
      return;
    }
    open(chats.find((c) => c.id === li.dataset.id));
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && confirming) { confirming = null; renderHistory(); } });

  // Wide screens: the conversations column folds away (remembered in this browser).
  // Narrow screens: it slides in as a drawer over the chat.
  const SIDE_KEY = "smartara.sidebar.collapsed";
  const wide = window.matchMedia("(min-width: 1181px)");
  let collapsed = localStorage.getItem(SIDE_KEY) === "1";
  const syncToggle = () => {
    const shown = wide.matches ? !collapsed : $("#history").classList.contains("is-open");
    const label = shown ? "Hide conversations" : "Show conversations";
    $("#hist-toggle").setAttribute("aria-expanded", String(shown));
    $("#hist-toggle").setAttribute("aria-label", label);
    $("#hist-toggle").title = label;
    $("#new-mini").hidden = shown;
  };
  const setCollapsed = (v) => {
    collapsed = v;
    document.body.classList.toggle("hist-collapsed", v);
    try { localStorage.setItem(SIDE_KEY, v ? "1" : "0"); } catch { /* ignore */ }
    syncToggle();
  };
  const sidebar = (show) => {
    $("#history").classList.toggle("is-open", show);
    $("#scrim").hidden = !show;
    syncToggle();
  };
  $("#hist-toggle").addEventListener("click", () => {
    if (wide.matches) setCollapsed(!collapsed);
    else sidebar(!$("#history").classList.contains("is-open"));
  });
  $("#scrim").addEventListener("click", () => sidebar(false));
  wide.addEventListener("change", () => { sidebar(false); });
  document.body.classList.toggle("hist-collapsed", collapsed);
  syncToggle();

  // ---------- open / new
  function startNew() {
    active = null;
    selected = -1;
    $("#thread").innerHTML = "";
    $("#welcome").hidden = false;
    renderHistory();
    showExample();
    sidebar(false);
    box.focus();
  }
  $("#reset").addEventListener("click", () => { if (!busy) startNew(); });
  $("#new-mini").addEventListener("click", () => { if (!busy) startNew(); });

  function open(c) {
    if (!c) return;
    active = c;
    selected = -1;
    $("#welcome").hidden = true;
    $("#thread").innerHTML = "";
    c.turns.forEach((t, i) => {
      add("user", esc(t.question));
      t.el = add("bot", "");
      t.el.dataset.turn = i;
      bubble(t);
      if (t.status !== "off") chip(t);
    });
    renderHistory();
    sidebar(false);
    if (c.turns.length) select(c.turns.length - 1); else showExample();
  }

  // ---------- conversation
  $("#starters").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) send(b.textContent.trim()); });
  box.addEventListener("input", () => { box.style.height = "auto"; box.style.height = box.scrollHeight + "px"; });
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); } });
  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const t = box.value.trim();
    if (t.length >= 2) send(t);
  });

  async function post(url, body) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail ? (typeof d.detail === "string" ? d.detail : JSON.stringify(d.detail)) : r.statusText);
    return d;
  }

  function add(role, html) {
    const li = document.createElement("li");
    li.className = `msg ${role}`;
    li.innerHTML = `<div class="bubble">${html}</div>`;
    $("#thread").appendChild(li);
    li.scrollIntoView({ block: "end" });
    return li;
  }

  // the reply, with the number of the page each sentence comes from once it is checked
  function bubble(t) {
    const b = t.el.querySelector(".bubble");
    if (t.status === "done") {
      const rank = Object.fromEntries(t.data.passages.map((p) => [p.id, p.rank]));
      b.innerHTML = t.data.pieces.map((p) => p.source ? `${esc(p.text)}<sup>${rank[p.source]}</sup>` : esc(p.text)).join(" ");
    } else {
      b.textContent = t.reply;
    }
  }

  async function send(text) {
    if (busy) return;
    busy = true;
    $("#send").disabled = true;
    $("#welcome").hidden = true;
    box.value = ""; box.style.height = "auto";
    if (!active) {
      active = newChat();
      active.title = text.length > 60 ? `${text.slice(0, 57)}…` : text;
    }
    const conv = active;
    add("user", esc(text));
    const messages = [...conv.messages, { role: "user", content: text }];
    const el = add("bot", `<span class="typing" aria-label="typing"><span></span><span></span><span></span></span>`);
    const turn = { question: text, reply: "", status: "pending", data: null, k: +$("#k").value, method: $("#method").value };
    try {
      const d = await post("/api/chat", { messages, k: turn.k });
      turn.reply = d.reply;
      turn.el = el;
      conv.messages = [...messages, { role: "assistant", content: d.reply }];
      conv.turns.push(turn);
      conv.updated_at = new Date().toISOString();
      if (!chats.includes(conv)) chats.push(conv);
      el.dataset.turn = conv.turns.length - 1;
      if (turn.method === "off") turn.status = "off";
      bubble(turn);
      persist();
      if (turn.method !== "off") {
        chip(turn);
        select(conv.turns.length - 1);
        check(conv, turn, messages);
      }
    } catch (err) {
      el.classList.add("error");
      el.querySelector(".bubble").textContent = `Something went wrong: ${err.message}`;
    } finally {
      busy = false;
      $("#send").disabled = false;
      box.focus();
    }
  }

  async function check(conv, turn, messages) {
    try {
      turn.data = await post("/api/attribute", { messages, k: turn.k, method: turn.method });
      turn.status = "done";
    } catch (err) {
      turn.status = "error";
      turn.error = err.message;
    }
    persist();
    if (active !== conv) return;          // the user opened another conversation meanwhile
    bubble(turn);
    chip(turn);
    if (conv.turns[selected] === turn) select(selected);
  }

  function chip(turn) {
    let c = turn.el.querySelector(".chip");
    if (!c) {
      c = document.createElement("button");
      c.type = "button";
      c.className = "chip";
      c.addEventListener("click", () => select(+turn.el.dataset.turn));
      turn.el.appendChild(c);
    }
    const st = turn.status === "done" ? turn.data.status : turn.status;
    c.dataset.status = st;
    c.innerHTML = turn.status === "pending" ? `<span class="dot"></span>Checking sources<span class="more">${turn.method === "loo" ? turn.k + 1 : 2 ** turn.k} rewrites</span>`
      : turn.status === "error" ? `<span class="dot"></span>Not checked<span class="more">${esc(turn.error)}</span>`
      : `<span class="dot"></span>${LABEL[st]}<span class="more">source support ${turn.data.total.toFixed(2)}</span>`;
  }

  function select(i) {
    selected = i;
    document.querySelectorAll(".msg.bot").forEach((m) => m.classList.toggle("selected", +m.dataset.turn === i));
    const t = active && active.turns[i];
    if (!t) return;
    const head = `<h3>Source check · reply ${i + 1}</h3><p class="q">${esc(t.question)}</p>`;
    if (t.status === "pending") {
      const n = t.method === "loo" ? t.k + 1 : 2 ** t.k;
      panel.innerHTML = `${head}<div class="pending">Rewriting this reply from ${n} combinations of the ${t.k} retrieved pages to measure what each page is worth. Cached combinations come back at once.<div class="bar"><i></i></div></div>`;
    } else if (t.status === "error") {
      panel.innerHTML = `${head}<p class="err">This reply was not checked: ${esc(t.error)}</p>`;
    } else {
      panel.innerHTML = `${head}${C.verdict(t.data, "assistant")}${C.score(t.data)}${C.sources(t.data)}`;
    }
  }

  async function showExample() {
    try {
      if (!example) example = await post("/api/ask", { preset: "healthy", k: 4, method: "exact" });
      if (active && active.turns.length) return;
      const d = example;
      panel.innerHTML = `<p class="example-flag"><b>Example.</b> This is how a reply gets checked. Ask a question and its check appears here.</p>
        <p class="q">${esc(d.question)}</p>${C.verdict(d)}<h2>The answer</h2>${C.answer(d)}<div style="height:18px"></div>${C.score(d)}<div style="margin-top:22px">${C.sources(d)}</div>`;
    } catch (err) {
      panel.innerHTML = `<p class="err">${esc(err.message)}</p>`;
    }
  }

  C.wire(panel);
  startNew();
  fetch("/api/presets").then((r) => r.json()).then((d) => {
    if (!d.llm.available) { $("#setup").hidden = false; $("#send").disabled = true; return; }
    $("#model-line").textContent = `${d.llm.model} on Groq · answers from smartara.co FAQ, terms and policies`;
  });
})();
