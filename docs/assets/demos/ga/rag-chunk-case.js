// Chapter XII's live plate "Many short candidates, a few long ones": type cases. Each document is a case
// whose area follows its length in characters, with one filled slot per chunk the splitter made at the
// chosen maximum chunk size, so shorter chunks fill the case with many more, smaller sorts. Under
// the cases, every document and size is a point: the mean score of the two retrieved chunks against
// the number of chunks they were chosen from. Until the reader touches it, the chunk size steps from
// 1,500 characters down to 200 and back. Every number and sentence comes from rag-chunk-case-model.js,
// which tools/ga/rag-chunk-case.check.mjs holds to the study's results and the paper.
const KIND = "rag-chunk-case";
const VER = new URL(import.meta.url).search;
const M = await import(`./${KIND}-model.js${VER}`);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const dark = matchMedia("(prefers-color-scheme: dark)");

{
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = new URL(`./${KIND}.css${VER}`, import.meta.url).href;
  document.head.append(link);
}

let uid = 0;
for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((err) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="cc-error">The live plate could not load its data.</p>`;
    console.warn(err);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
/** A key's mark, drawn as the plot draws it: hollow, solid in ink (the document read), or solid in the chapter's ink. */
const keyMark = (kind, cls) => `<svg class="cc-k${cls ? ` ${cls}` : ""}" viewBox="0 0 12 12" aria-hidden="true">${kind === "circle" ? '<circle cx="6" cy="6" r="4.4"/>' : kind === "square" ? '<rect x="2" y="2" width="8" height="8"/>' : '<path d="M6 1.4 L10.6 9.6 L1.4 9.6 Z"/>'}</svg>`;
const T = { step: 1900, fade: 420, first: 1400, hold: 2400 };
const MARKS = ["circle", "square", "triangle"];

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !data.docs?.length || !data.sizes?.length || !data.cells?.length || data.docs.some((_, d) => data.sizes.some((s) => !data.cells.find((c) => c.doc === d && c.size === s)))) {
    root.innerHTML = `<p class="cc-error">The data for this plate is not available.</p>`;
    return;
  }

  root.innerHTML = `
<div class="cc">
  <div class="cc-controls">
    <fieldset class="cc-set cc-sizes"><legend>Maximum chunk size, in characters</legend>${data.sizes.map((s) => `
      <label class="cc-opt cc-num"><input type="radio" name="cc-size-${id}" value="${s}"><span>${M.n0(s)}</span></label>`).join("")}
    </fieldset>
    <fieldset class="cc-set"><legend>Scores for</legend>
      <label class="cc-opt"><input type="radio" name="cc-q-${id}" value="all"><span>All three queries</span></label>${data.queries.map((q) => `
      <label class="cc-opt"><input type="radio" name="cc-q-${id}" value="${q.i}"><span>Query ${q.i}</span></label>`).join("")}
    </fieldset>
    <fieldset class="cc-set"><legend>Read a document</legend>${data.docs.map((d, i) => `
      <label class="cc-opt"><input type="radio" name="cc-doc-${id}" value="${i}"><span>${esc(d.label)}</span></label>`).join("")}
    </fieldset>
  </div>
  <div class="cc-stage"><canvas tabindex="0" role="application" aria-roledescription="type cases" aria-label="The three documents cut into chunks, and the scores of the two chunks retrieved" aria-describedby="cc-help-${id}"></canvas></div>
  <div class="cc-key" aria-hidden="true">${data.docs.map((d, i) => `<span>${keyMark(MARKS[i], "")}${esc(d.label)}</span>`).join("")}<span class="cc-k-read">${keyMark(MARKS[0], "is-solid")}${esc(M.KEY.read)}</span><span>${keyMark("circle", "is-on")}${esc(M.KEY.chosen)}</span></div>
  <p class="cc-say"></p>
  <p class="cc-rule">${esc(M.sayRule(data))}</p>
  <p class="cc-help" id="cc-help-${id}">${esc(M.HELP)}</p>
  <p class="cc-status"></p>
  <p class="cc-live vh" aria-live="polite"></p>
  <section class="cc-slip" aria-label="The document being read"></section>
  <div class="cc-notes">
    <p>${esc(M.notes(data))}</p>
    <p class="cc-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const canvas = $("canvas"), ctx = canvas.getContext && canvas.getContext("2d"), slipEl = $(".cc-slip"), statusEl = $(".cc-status");
  const sizeInputs = [...root.querySelectorAll(`input[name="cc-size-${id}"]`)], qInputs = [...root.querySelectorAll(`input[name="cc-q-${id}"]`)], docInputs = [...root.querySelectorAll(`input[name="cc-doc-${id}"]`)];
  const st = { size: data.sizes.at(-1), was: null, fade: 1, q: "all", doc: 0, touched: false, visible: false, timer: 0, dir: -1, inside: false, pointer: false, fadeTimer: 0 };
  if (!ctx) $(".cc-stage").innerHTML = `<p class="cc-error">This browser cannot draw the cases; the document being read is on the slip below.</p>`;
  const liveEl = $(".cc-live");
  const say = (text) => { liveEl.textContent = ""; requestAnimationFrame(() => { liveEl.textContent = text; }); };
  let G = null, C = {}, frame = 0, t0 = 0;
  const dpr = () => Math.min(2, window.devicePixelRatio || 1);

  function inks() {
    const box = root.querySelector(".cc"), probe = document.createElement("span");
    box.append(probe);
    const res = (c) => { probe.style.color = c; return getComputedStyle(probe).color; };
    const cs = getComputedStyle(box);
    C = { ink: res("var(--ink)"), ink2: res("var(--ink-2)"), ink3: res("var(--ink-3)"), rule: res("var(--rule)"), paper: res("var(--paper-2)"), slip: res("var(--paper)"),
      accent: res("var(--accent-ink)"), sort: res("var(--cc-sort)"), sortOn: res("var(--cc-sort-on)"), fat: cs.getPropertyValue("--fat").trim() || "sans-serif",
      serif: cs.getPropertyValue("--serif").trim() || "serif", type: cs.getPropertyValue("--type").trim() || "monospace" };
    probe.remove();
  }
  function size() {
    if (!ctx) return;
    const w = Math.max(280, Math.floor($(".cc-stage").getBoundingClientRect().width));
    G = M.geometry(data, w);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(G.height * dpr);
    canvas.style.height = `${G.height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  // ---------------------------------------------------------------- drawing
  function caseAt(k, size, alpha) {
    const box = G.cases[k], n = M.cellOf(data, k, size).n, g = M.grid(n, box.side);
    ctx.globalAlpha = alpha;
    ctx.fillStyle = k === st.doc ? C.sortOn : C.sort;
    if (g.cell >= 3) {
      for (let i = 0; i < n; i++) {
        const c = i % g.cols, r = Math.floor(i / g.cols);
        ctx.fillRect(box.x + c * g.cell, box.y + r * g.cell, g.cell - g.gap, g.cell - g.gap);
      }
    } else {
      // sorts too small to print apart: the filled rows as one tone, the compartments ruled lightly
      // in paper on whole device pixels, so the fine grid does not beat against the screen's
      const full = Math.floor(n / g.cols), rest = n % g.cols, px = 1 / dpr();
      ctx.fillRect(box.x, box.y, g.cols * g.cell, full * g.cell);
      if (rest) ctx.fillRect(box.x, box.y + full * g.cell, rest * g.cell, g.cell);
      ctx.globalAlpha = alpha * 0.45;
      ctx.fillStyle = C.slip;
      const snap = (v) => Math.round(v / px) * px;
      for (let c = 1; c < g.cols; c++) ctx.fillRect(snap(box.x + c * g.cell), box.y, px, (c < rest ? full + 1 : full) * g.cell);
      for (let r = 1; r <= full; r++) ctx.fillRect(box.x, snap(box.y + r * g.cell), (r < full ? g.cols : rest) * g.cell, px);
    }
    ctx.globalAlpha = 1;
  }
  function draw() {
    if (!G || !ctx) return;
    ctx.clearRect(0, 0, G.width, G.height);
    const fs = G.small ? { name: 12, count: 17, small: 9, tick: 9 } : { name: 15, count: 24, small: 10.5, tick: 10 };
    // the cases
    data.docs.forEach((d, k) => {
      const box = G.cases[k], on = k === st.doc;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = on ? C.accent : C.ink;
      ctx.font = `750 ${fs.name}px ${C.fat}`;
      ctx.fillText(d.label, box.col, G.caseTop - 8);
      // the case: its frame on proofing paper
      ctx.fillStyle = C.slip;
      ctx.fillRect(box.x - 3, box.y - 3, box.side + 6, box.side + 6);
      ctx.strokeStyle = on ? C.accent : C.ink;
      ctx.lineWidth = on ? 1.6 : 1;
      ctx.strokeRect(box.x - 3.5, box.y - 3.5, box.side + 7, box.side + 7);
      // only the chosen size's slots, the same ones the count gives; a change fades them up from a lighter print
      caseAt(k, st.size, st.fade < 1 ? 0.3 + 0.7 * st.fade : 1);
      // the count, in figures, under the case
      const n = M.cellOf(data, k, st.size).n;
      ctx.fillStyle = on ? C.accent : C.ink;
      ctx.font = `800 ${fs.count}px ${C.fat}`;
      ctx.fillText(M.n0(n), box.col, G.countY);
      ctx.fillStyle = C.ink2;
      ctx.font = `400 ${fs.small}px ${C.serif}`;
      ctx.fillText("chunks", box.col, G.countY + fs.small + 4);
    });
    // the points: mean score of the top 2 against the chunks they were chosen from
    const P = G.plot;
    ctx.fillStyle = C.ink;
    ctx.fillRect(P.x0, P.y1, P.x1 - P.x0, 1);
    ctx.fillRect(P.x0, P.y0, 1, P.y1 - P.y0);
    ctx.font = `500 ${fs.tick}px ${C.type}`;
    ctx.fillStyle = C.ink2;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of P.yticks) {
      const y = M.plotY(G, v);
      ctx.fillStyle = C.rule;
      ctx.fillRect(P.x0 + 1, Math.round(y), P.x1 - P.x0 - 1, 1);
      ctx.fillStyle = C.ink2;
      ctx.fillText(v.toFixed(2), P.x0 - 5, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of P.xticks) {
      const x = M.plotX(G, v);
      ctx.fillStyle = C.ink;
      ctx.fillRect(Math.round(x), P.y1, 1, 5);
      ctx.fillStyle = C.ink2;
      ctx.fillText(M.n0(v), x, P.y1 + 7);
    }
    ctx.font = `400 ${fs.small}px ${C.serif}`;
    ctx.fillText("chunks to choose from (log scale)", (P.x0 + P.x1) / 2, P.y1 + 9 + fs.tick);
    ctx.save();
    ctx.translate(P.x0 - (G.small ? 30 : 38), (P.y0 + P.y1) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "bottom";
    ctx.fillText("mean score of the top 2", 0, 0);
    ctx.restore();
    for (const c of data.cells) {
      const v = M.scoreOf(data, c, st.q), x = M.plotX(G, c.n), y = M.plotY(G, v.mean), on = c.size === st.size;
      mark(MARKS[c.doc], x, y, on ? (G.small ? 5 : 6.5) : (G.small ? 3.4 : 4.2), on ? C.accent : C.ink, on || c.doc === st.doc);
    }
    // the labels, placed so none touches another or a point: the chosen size's scores, then the sizes of the document read
    for (const l of M.plotLabels(data, G, st.size, st.q, st.doc)) {
      ctx.font = `${l.chosen ? 700 : 500} ${l.font}px ${C.type}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      if (l.lead) {
        // a label set away from its point, or nearer another point than its own, keeps a hairline back to it
        const c = M.cellOf(data, l.doc, l.size), px = M.plotX(G, c.n), py = M.plotY(G, M.scoreOf(data, c, st.q).mean);
        ctx.strokeStyle = l.chosen ? C.accent : C.ink3; ctx.lineWidth = 0.8;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(Math.min(Math.max(px, l.box.x), l.box.x + l.box.w), l.box.y + l.box.h / 2); ctx.stroke();
      }
      if (l.chosen) { ctx.fillStyle = C.paper; ctx.fillRect(l.box.x, l.box.y, l.box.w, l.box.h); }
      ctx.fillStyle = l.chosen ? C.accent : C.ink3;
      ctx.fillText(l.text, l.x, l.y);
    }
  }
  function mark(kind, x, y, r, color, filled) {
    ctx.beginPath();
    if (kind === "circle") ctx.arc(x, y, r, 0, 2 * Math.PI);
    else if (kind === "square") ctx.rect(x - r * 0.88, y - r * 0.88, r * 1.76, r * 1.76);
    else { ctx.moveTo(x, y - r * 1.1); ctx.lineTo(x + r, y + r * 0.75); ctx.lineTo(x - r, y + r * 0.75); ctx.closePath(); }
    if (filled) { ctx.fillStyle = color; ctx.fill(); }
    else { ctx.fillStyle = C.paper; ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.stroke(); }
  }

  // ---------------------------------------------------------------- words
  function words() {
    $(".cc-say").textContent = M.saySize(data, st.size, st.q);
    // the key's solid mark takes the shape of the document read, as its marks on the plot are solid
    $(".cc-k-read").innerHTML = `${keyMark(MARKS[st.doc], "is-solid")}${esc(M.KEY.read)}`;
    const d = data.docs[st.doc], c = M.cellOf(data, st.doc, st.size), v = M.scoreOf(data, c, st.q);
    const rows = M.slipRows(data, st.doc, st.q).map((r) => `<div class="cc-tr${r.size === M.n0(st.size) ? " is-on" : ""}" role="row"><span role="cell">${r.size}</span><span role="cell">${r.n}</span><span role="cell">${r.top1}</span><span role="cell">${r.top2}</span><span role="cell"><b>${r.mean}</b></span><span role="cell">${r.ctx}</span></div>`).join("");
    docInputs.forEach((x) => { x.checked = Number(x.value) === st.doc; });
    slipEl.innerHTML = `<p class="cc-slip-head"><b>${esc(d.label)}</b><span>${st.q === "all" ? "means of the three queries" : `query ${st.q}: “${esc(data.queries[st.q - 1].text)}”`}</span></p>
      <div class="cc-tab" role="table" aria-label="${esc(d.label)} at every chunk size"><div class="cc-tr cc-th" role="row"><span role="columnheader">At most</span><span role="columnheader">Chunks</span><span role="columnheader">First</span><span role="columnheader">Second</span><span role="columnheader">Mean</span><span role="columnheader">Context</span></div>${rows}</div>
      <p class="cc-say-doc">${esc(M.sayDoc(data, st.doc, st.size, st.q))}</p>`;
    void v;
  }
  function animateTo(size) {
    if (size === st.size) return;
    st.was = st.size;
    st.size = size;
    st.fade = reduced.matches ? 1 : 0;
    sizeInputs.forEach((x) => { x.checked = Number(x.value) === size; });
    words();
    if (reduced.matches) { st.was = null; draw(); return; }
    t0 = performance.now();
    const tick = (now) => {
      frame = 0;
      st.fade = Math.min(1, (now - t0) / T.fade);
      draw();
      if (st.fade < 1) frame = requestAnimationFrame(tick);
      else st.was = null;
    };
    if (!frame) frame = requestAnimationFrame(tick);
    // a page that is not being drawn may never run the frames: finish by the clock
    clearTimeout(st.fadeTimer);
    st.fadeTimer = setTimeout(settle, T.fade + 200);
  }
  /** Every fade finished where it is going: by the clock, and when motion is reduced. */
  function settle() {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    clearTimeout(st.fadeTimer);
    st.fade = 1;
    st.was = null;
    draw();
  }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    st.timer = 0;
    statusEl.textContent = "";
  }
  sizeInputs.forEach((x) => x.addEventListener("change", () => { touch(); animateTo(Number(x.value)); say(M.announceSize(data, st.size, st.q)); }));
  docInputs.forEach((x) => x.addEventListener("change", () => { touch(); st.doc = Number(x.value); words(); draw(); say(M.sayDoc(data, st.doc, st.size, st.q)); }));
  qInputs.forEach((x) => x.addEventListener("change", () => { touch(); st.q = x.value === "all" ? "all" : Number(x.value); words(); draw(); say(M.announceSize(data, st.size, st.q)); }));
  canvas.addEventListener("click", (e) => {
    touch();
    const r = canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const k = G.cases.findIndex((b) => px >= b.col && px <= b.col + b.colW && py <= G.countY + 20);
    if (k >= 0) { st.doc = k; words(); draw(); say(M.sayDoc(data, k, st.size, st.q)); return; }
    // the nearest point, if a tap lands near one
    let best = null, d = 22;
    for (const c of data.cells) {
      const dd = Math.hypot(M.plotX(G, c.n) - px, M.plotY(G, M.scoreOf(data, c, st.q).mean) - py);
      if (dd < d) { d = dd; best = c; }
    }
    if (best) { st.doc = best.doc; words(); animateTo(best.size); draw(); say(M.sayDoc(data, best.doc, best.size, st.q)); }
  });
  canvas.addEventListener("keydown", (e) => {
    const i = data.sizes.indexOf(st.size);
    if (e.key === "ArrowRight") animateTo(data.sizes[Math.min(data.sizes.length - 1, i + 1)]);
    else if (e.key === "ArrowLeft") animateTo(data.sizes[Math.max(0, i - 1)]);
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") { st.doc = (st.doc + (e.key === "ArrowDown" ? 1 : data.docs.length - 1)) % data.docs.length; words(); draw(); }
    else return;
    e.preventDefault();
    touch();
    say(M.sayDoc(data, st.doc, st.size, st.q));
  });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // the tour waits while a pointer is over the plate or focus is in it
  root.addEventListener("pointerenter", () => { st.pointer = true; wake(); });
  root.addEventListener("pointerleave", () => { st.pointer = false; wake(); });
  root.addEventListener("focusin", () => { st.inside = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.inside = false; wake(); } });

  // ---------------------------------------------------------------- alive: from the longest chunks to the shortest and back
  function next() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden || st.inside || st.pointer) return;
    const i = data.sizes.indexOf(st.size);
    if ((st.dir < 0 && i === 0) || (st.dir > 0 && i === data.sizes.length - 1)) st.dir = -st.dir;
    const j = i + st.dir;
    animateTo(data.sizes[j]);
    if (j === 0) st.doc = (st.doc + 1) % data.docs.length, words(), draw();
    st.timer = setTimeout(next, j === 0 || j === data.sizes.length - 1 ? T.hold : T.step);
  }
  function wake() {
    if (st.touched || reduced.matches) return;
    if (st.visible && !document.hidden && !st.inside && !st.pointer) { if (!st.timer) st.timer = setTimeout(next, T.first); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }

  const repaint = () => { inks(); draw(); };
  new MutationObserver(repaint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", repaint);
  let lastW = 0;
  if (!ctx) { words(); return; }
  new ResizeObserver(() => {
    const w = Math.floor($(".cc-stage").getBoundingClientRect().width);
    if (w !== lastW) { lastW = w; size(); }
  }).observe($(".cc-stage"));

  // ---------------------------------------------------------------- first print: the shortest chunks with motion off, else the longest
  if (reduced.matches) st.size = data.sizes[0];
  sizeInputs.forEach((x) => { x.checked = Number(x.value) === st.size; });
  qInputs.forEach((x) => { x.checked = x.value === "all"; });
  await document.fonts?.ready;
  inks();
  size();
  words();
  new IntersectionObserver((es) => { st.visible = es[es.length - 1].isIntersecting; wake(); }, { threshold: 0.2 }).observe(canvas);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-fade: the cases snap to the size chosen, and the tour stops
  reduced.addEventListener("change", () => { if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; if (!st.touched) statusEl.textContent = ""; settle(); } else wake(); });
  if (!reduced.matches) statusEl.textContent = "Stepping through the chunk sizes on its own · pick a size, a query, or a document to take over";

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".cc-checked").textContent = c.line;
  }).catch(() => {});
}
