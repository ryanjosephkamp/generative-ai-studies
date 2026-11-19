// Chapter XII's live figure "Every rerun answer in the top_k sweep" (the paper's Fig. 2), set as eight
// galleys of type. Each rerun answer is a line as long as the answer against the 768-token budget,
// the measure: an answer that ended on its own stops short with a full stop, so the galley's right
// edge is ragged, and one the budget stopped runs to the margin and is cut. In each galley, the heavy
// rule is the median and the dotted rule the March runs' 300-token budget. The lines can be set by
// document or by length, and one document or query can be inked alone. Until the reader touches it,
// the plate compares the answers for one document, query, and replicate across top_k (a separate answer,
// with its own seed, at each), and the lines are reset between readings. Every number and sentence comes from
// rag-answer-galley-model.js, which tools/ga/rag-answer-galley.check.mjs holds to the study.
const KIND = "rag-answer-galley";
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
    if (root) root.innerHTML = `<p class="ag-error">The live plate could not load its data.</p>`;
    console.warn(err);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const T = { reset: 760, set: 900, read: 1900, first: 1400 };
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !Array.isArray(data.answers) || !data.answers.length || !data.ks?.length || data.ks.some((k) => !data.answers.some((a) => a.k === k))) {
    root.innerHTML = `<p class="ag-error">The data for this plate is not available.</p>`;
    return;
  }
  const radio = (name, legend, opts) => `<fieldset class="ag-set ag-set-${name}"><legend>${legend}</legend>${opts.map((o) => `
      <label class="ag-opt"><input type="radio" name="ag-${name}-${id}" value="${o.v}"><span>${o.html}</span></label>`).join("")}</fieldset>`;

  root.innerHTML = `
<div class="ag">
  <div class="ag-controls">
    ${radio("mode", "Set the lines", [{ v: "doc", html: "By document" }, { v: "length", html: "By length" }])}
    ${radio("doc", "Ink a document", [{ v: "all", html: "All" }, ...data.docs.map((d, i) => ({ v: String(i), html: esc(d.label) }))])}
    ${radio("q", "Ink a query", [{ v: "all", html: "All" }, ...data.queries.map((q) => ({ v: String(q.i), html: `Query ${q.i}` }))])}
  </div>
  <div class="ag-stage"><canvas tabindex="0" role="application" aria-roledescription="answer galleys" aria-label="Eight galleys of answer lengths, one per top_k" aria-describedby="ag-help-${id}"></canvas></div>
  <div class="ag-key" aria-hidden="true">
    <span><i class="ag-k-eos"></i>ended on its own</span>
    <span><i class="ag-k-cap"></i>stopped at the ${M.n0(data.cap)}-token budget</span>
    <span><i class="ag-k-med"></i>median of the galley</span>
    <span><i class="ag-k-mmed"></i>median of the inked answers</span>
    <span><i class="ag-k-old"></i>March budget, ${data.march_budget} tokens</span>
  </div>
  <p class="ag-sweep"></p>
  <p class="ag-mark"></p>
  <p class="ag-help" id="ag-help-${id}">${esc(M.HELP)}</p>
  <p class="ag-status"></p>
  <p class="ag-live vh" aria-live="polite"></p>
  <section class="ag-slip" aria-label="The answer being read"></section>
  <div class="ag-notes">
    <p>${esc(M.notes(data))}</p>
    <p class="ag-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const canvas = $("canvas"), ctx = canvas.getContext && canvas.getContext("2d"), slipEl = $(".ag-slip"), statusEl = $(".ag-status");
  const inputs = (name) => [...root.querySelectorAll(`input[name="ag-${name}-${id}"]`)];
  const A = data.answers;
  if (!ctx) {
    $(".ag-stage").innerHTML = `<p class="ag-error">This browser cannot draw the galleys; the answer being read is on the slip below.</p>`;
  }
  const liveEl = $(".ag-live");
  const say = (text) => { liveEl.textContent = ""; requestAnimationFrame(() => { liveEl.textContent = text; }); };

  // ---------------------------------------------------------------- state
  const st = { fade: 1, mode: "doc", mark: { doc: "all", q: "all" }, sel: A.findIndex((a) => a.k === data.ks[0]), touched: false, visible: false, timer: 0, tour: 0, step: 0, intro: 0, introTimer: 0, drawn: false, focus: false, pointer: false };
  // where each line is, and where it is going: y in its galley, and how much of its length is set
  const at = A.map(() => ({ y: 0, y0: 0, y1: 0 }));
  let G = null, C = {}, frame = 0;

  // ---------------------------------------------------------------- inks, read from the page at draw time
  function inks() {
    const cs = getComputedStyle(root.querySelector(".ag"));
    const v = (n) => cs.getPropertyValue(n).trim();
    const probe = document.createElement("span");
    root.querySelector(".ag").append(probe);
    const res = (c) => { probe.style.color = c; return getComputedStyle(probe).color; };
    C = { ink: res("var(--ink)"), ink2: res("var(--ink-2)"), ink3: res("var(--ink-3)"), rule: res("var(--rule)"), rule2: res("var(--rule-2)"), paper: res("var(--paper-2)"), slip: res("var(--paper)"),
      accent: res("var(--accent-ink)"), faint: res("var(--ag-faint)"), fat: v("--fat") || "sans-serif", type: v("--type") || "monospace" };
    probe.remove();
  }

  // ---------------------------------------------------------------- geometry
  function size() {
    if (!ctx) return;
    const w = Math.max(280, Math.floor($(".ag-stage").getBoundingClientRect().width));
    G = M.geometry(w);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(G.height * dpr);
    canvas.style.height = `${G.height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    place(false);
  }
  /** Each line's slot in its galley under the current setting; animate = slide there. */
  function place(animate) {
    if (!G) return;
    for (const k of data.ks) {
      M.arrange(data, k, st.mode).forEach((a, slot) => {
        const p = at[A.indexOf(a)];
        p.y0 = p.y;
        p.y1 = M.lineY(G, slot, st.mode);
        if (!animate) p.y = p.y0 = p.y1;
      });
    }
    for (const p of at) p.y = p.y0 = p.y1;
    if (animate && !reduced.matches) run("reset", 320);
    else { anims.reset = null; st.fade = 1; draw(); }
  }
  // two motions can run at once: the first setting of the lines, and a reset to a new order
  const anims = { set: null, reset: null };
  function run(kind, dur) {
    anims[kind] = { t0: performance.now(), dur };
    if (!frame) frame = requestAnimationFrame(tick);
  }
  function tick(now) {
    frame = 0;
    if (anims.reset) {
      const t = Math.min(1, (now - anims.reset.t0) / anims.reset.dur);
      st.fade = 0.25 + 0.75 * ease(t);
      if (t >= 1) { st.fade = 1; anims.reset = null; }
    }
    if (anims.set) {
      st.intro = Math.min(1, (now - anims.set.t0) / anims.set.dur);
      if (st.intro >= 1) anims.set = null;
    }
    draw();
    if (anims.reset || anims.set) frame = requestAnimationFrame(tick);
  }
  /** Every line set at once: before any input is applied, and when motion is reduced. */
  function finishIntro() {
    anims.set = null;
    clearTimeout(st.introTimer);
    st.intro = 1;
  }
  /** Reduced motion: stop every motion where it is going. */
  function settle() {
    finishIntro();
    anims.reset = null;
    st.fade = 1;
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    for (const p of at) p.y = p.y0 = p.y1;
    draw();
  }

  // ---------------------------------------------------------------- drawing
  function draw() {
    if (!G || !ctx) return;
    ctx.clearRect(0, 0, G.width, G.height);
    const gs = M.galleys(data, st.mark), marking = M.isMarking(st.mark);
    const sel = A[st.sel];
    const fs = { ...G.hd, foot: G.small ? 8 : 9 };
    data.ks.forEach((k, i) => {
      const o = M.galleyAt(G, i), g = gs[i];
      const x0 = o.x, top = o.y + G.head, bot = o.y + G.head + G.body;
      const on = sel && sel.k === k;
      // the head: top_k in the display face, the median in figures
      // (on a phone, the small labels head only the first galley of each row)
      const label = !G.small || i % G.cols === 0;
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = C.ink2;
      ctx.font = `500 ${fs.lab}px ${C.type}`;
      ctx.textAlign = "left";
      if (label) ctx.fillText("top_k", x0, o.y + fs.labY);
      ctx.fillStyle = on ? C.accent : C.ink;
      ctx.font = `800 ${fs.num}px ${C.fat}`;
      ctx.fillText(String(k), x0, o.y + fs.numY);
      ctx.textAlign = "right";
      ctx.fillStyle = C.ink2;
      ctx.font = `500 ${fs.lab}px ${C.type}`;
      if (label) ctx.fillText("median", x0 + G.gw, o.y + fs.labY);
      ctx.fillStyle = C.ink;
      ctx.font = `700 ${fs.fig}px ${C.type}`;
      ctx.fillText(M.tok(g.median), x0 + G.gw, o.y + fs.medY);
      if (marking && g.markedMedian !== null) {
        // right-aligned in its own row (on a phone, under the numeral), so it never runs into the top_k figure
        ctx.fillStyle = C.ink2;
        ctx.font = `500 ${fs.lab}px ${C.type}`;
        ctx.fillText(`inked ${M.tok(g.markedMedian)}`, x0 + G.gw, o.y + fs.inkedY);
      }
      // the galley: a slip of proofing paper, its edge, its margins, and the March budget
      ctx.fillStyle = C.slip;
      ctx.fillRect(x0, top - 4, G.gw, G.body + 6);
      ctx.fillStyle = C.ink;
      ctx.fillRect(x0, top - 4, G.gw, 1);
      ctx.fillStyle = C.rule2;
      ctx.fillRect(x0, top - 3, 1, G.body + 3);
      const X = (tokens) => x0 + M.tokenX(G, tokens, data.cap);
      ctx.fillStyle = C.ink2;
      ctx.fillRect(X(data.cap), top - 3, 1, G.body + 3);
      ctx.fillStyle = C.ink3;
      const xm = X(data.march_budget);
      for (let y = top - 1; y < bot; y += 3) ctx.fillRect(xm, y, 1, 1.4);
      // the lines: each drawn complete, to its measured length; the first showing fades them in, galley by galley
      const intro = st.intro;
      for (const a of M.atK(data, k)) {
        const j = A.indexOf(a), p = at[j];
        const y = o.y + p.y, inked = !marking || M.marked(a, st.mark), me = j === st.sel;
        const alpha = (intro >= 1 ? 1 : Math.max(0, Math.min(1, (intro - (i / data.ks.length) * 0.6) / 0.4))) * st.fade;
        if (alpha <= 0) continue;
        const sk = M.stroke(G, a, data.cap), th = me ? G.selThick : G.thick;
        ctx.globalAlpha = alpha;
        ctx.fillStyle = me ? C.accent : inked ? C.ink : C.faint;
        ctx.fillRect(x0 + sk.x0, y - th / 2, sk.x1 - sk.x0, th);
        if (sk.dot !== null) {
          // the full stop, centered on the answer's end
          ctx.beginPath();
          ctx.arc(x0 + sk.dot, y, Math.max(1.3, th * 0.62), 0, 2 * Math.PI);
          ctx.fill();
        } else {
          // cut at the margin: a stroke through the line at the budget
          ctx.strokeStyle = ctx.fillStyle;
          ctx.lineWidth = G.small ? 1.2 : 1.5;
          ctx.beginPath();
          ctx.moveTo(x0 + sk.cut - 2, y + th / 2 + 2);
          ctx.lineTo(x0 + sk.cut + (G.small ? 3 : 5), y - th / 2 - 2);
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
      if (intro >= 1) {
        // the median, and the inked answers' median
        const xmed = X(g.median);
        ctx.fillStyle = C.ink;
        ctx.fillRect(Math.round(xmed) - 1, top - 3, 2.2, G.body + 5);
        ctx.beginPath();
        ctx.moveTo(xmed - 4, top - 8); ctx.lineTo(xmed + 4, top - 8); ctx.lineTo(xmed, top - 3); ctx.closePath();
        ctx.fill();
        if (marking && g.markedMedian !== null) {
          const xmm = X(g.markedMedian);
          ctx.strokeStyle = C.ink;
          ctx.lineWidth = 1.2;
          ctx.setLineDash([3, 2]);
          ctx.beginPath(); ctx.moveTo(xmm, top - 3); ctx.lineTo(xmm, bot + 3); ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath(); ctx.moveTo(xmm - 3.5, bot + 7); ctx.lineTo(xmm + 3.5, bot + 7); ctx.lineTo(xmm, bot + 2); ctx.closePath();
          ctx.fillStyle = C.paper; ctx.fill(); ctx.stroke();
        }
      }
      // the foot: the galley's scale in tokens
      ctx.fillStyle = C.ink3;
      ctx.font = `500 ${fs.foot}px ${C.type}`;
      ctx.textBaseline = "top";
      const fy = bot + (G.small ? 9 : 10);
      ctx.textAlign = "left"; ctx.fillText("0", X(0), fy);
      ctx.textAlign = "center"; ctx.fillText(String(data.march_budget), xm, fy);
      ctx.textAlign = "right"; ctx.fillText(String(data.cap), X(data.cap) + 2, fy);
    });
  }

  // ---------------------------------------------------------------- words
  function words() {
    $(".ag-sweep").textContent = M.saySweep(data);
    $(".ag-mark").textContent = M.sayMark(data, st.mark);
    const a = A[st.sel];
    slipEl.innerHTML = a ? `<p class="ag-slip-head"><b>${esc(data.docs[a.doc].label)}</b><span>${esc(M.slipHead(data, a))}</span></p>
      <p class="ag-slip-fig"><span class="ag-big">${M.n0(a.tokens)}</span><span class="ag-unit">tokens<br>${a.stop === "eos" ? "ended on its own" : "stopped at the budget"}</span></p>
      <p class="ag-say">${esc(M.sayAnswer(data, a))}</p>
      <p class="ag-say ag-say-g">${esc(M.sayGalley(data, a.k, st.mark))}</p>` : "";
  }
  function update(animate) { place(animate); words(); }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    st.timer = 0;
    finishIntro();
    statusEl.textContent = "";
  }
  const sync = () => {
    inputs("mode").forEach((x) => { x.checked = x.value === st.mode; });
    inputs("doc").forEach((x) => { x.checked = x.value === String(st.mark.doc); });
    inputs("q").forEach((x) => { x.checked = x.value === String(st.mark.q); });
  };
  // a new mark keeps the answer read inside the inked group
  const remark = () => { st.sel = M.keepInked(data, st.sel, st.mark); update(false); say(M.sayMark(data, st.mark).split(". ")[0] + "."); };
  inputs("mode").forEach((x) => x.addEventListener("change", () => { touch(); st.mode = x.value; update(true); say(x.value === "doc" ? "Set by document, query, and replicate." : "Set by length, longest first."); }));
  inputs("doc").forEach((x) => x.addEventListener("change", () => { touch(); st.mark = { ...st.mark, doc: x.value === "all" ? "all" : Number(x.value) }; remark(); }));
  inputs("q").forEach((x) => x.addEventListener("change", () => { touch(); st.mark = { ...st.mark, q: x.value === "all" ? "all" : Number(x.value) }; remark(); }));

  /** The answer under a point on the canvas, or -1. */
  function hit(px, py) {
    if (!G) return -1;
    for (let i = 0; i < data.ks.length; i++) {
      const o = M.galleyAt(G, i);
      if (px < o.x - G.gx / 2 || px > o.x + G.gw + G.gx / 2 || py < o.y + G.head - 6 || py > o.y + G.head + G.body + 6) continue;
      let best = -1, d = Infinity;
      for (const a of M.atK(data, data.ks[i])) {
        if (!M.pickable(a, st.mark)) continue;
        const j = A.indexOf(a), dy = Math.abs(o.y + at[j].y - py);
        if (dy < d) { d = dy; best = j; }
      }
      return d <= G.pitch * 1.5 ? best : -1;
    }
    return -1;
  }
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect(), j = hit(e.clientX - r.left, e.clientY - r.top);
    touch();
    if (j >= 0) { st.sel = j; words(); draw(); say(M.announce(data, A[j])); }
  });
  canvas.addEventListener("keydown", (e) => {
    if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const j = M.navigate(data, st.sel, e.key, st.mode, st.mark);
    e.preventDefault();
    touch();
    st.sel = j;
    words();
    draw();
    say(M.announce(data, A[j]));
  });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // the tour waits while a pointer is over the plate or focus is in it
  root.addEventListener("pointerenter", () => { st.pointer = true; wake(); });
  root.addEventListener("pointerleave", () => { st.pointer = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- alive: one answer followed across top_k, then the lines reset
  // the readings: each document's first query and replicate, then the next, so every paragraph is visited
  const tour = [];
  for (const rep of [0, 1, 2]) for (const q of [1, 2, 3]) for (let d = 0; d < data.docs.length; d++) tour.push({ doc: d, q, rep });
  function next() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden || st.focus || st.pointer) return;
    const t = tour[st.tour % tour.length];
    if (st.step >= data.ks.length) {
      // a reading is done: reset the lines the other way, and start the next one
      st.step = 0;
      st.tour++;
      st.mode = st.mode === "doc" ? "length" : "doc";
      sync();
      update(true);
      st.timer = setTimeout(next, T.reset + 500);
      return;
    }
    st.sel = A.findIndex((a) => a.k === data.ks[st.step] && a.doc === t.doc && a.q === t.q && a.rep === t.rep);
    st.step++;
    words();
    draw();
    st.timer = setTimeout(next, T.read);
  }
  function wake() {
    if (st.touched || reduced.matches) return;
    if (st.visible && !document.hidden && !st.focus && !st.pointer) { if (!st.timer) st.timer = setTimeout(next, T.read); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }

  // ---------------------------------------------------------------- the printing changes: day stock or night board
  const repaint = () => { inks(); draw(); };
  new MutationObserver(repaint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", repaint);
  let lastW = 0;
  if (!ctx) { words(); return; }
  new ResizeObserver(() => {
    const w = Math.floor($(".ag-stage").getBoundingClientRect().width);
    if (w !== lastW) { lastW = w; size(); }
  }).observe($(".ag-stage"));

  // ---------------------------------------------------------------- first print: by document, all inked
  sync();
  await document.fonts?.ready;
  inks();
  st.intro = reduced.matches ? 1 : 0;
  size();
  words();
  new IntersectionObserver((es) => {
    st.visible = es[es.length - 1].isIntersecting;
    if (!st.visible && (anims.set || anims.reset)) settle();
    // the first impression: the lines are set, galley by galley, as the plate comes into view
    if (st.visible && !st.drawn) {
      st.drawn = true;
      if (!reduced.matches && !st.touched) {
        run("set", T.set * 2.2);
        // a page that is not being drawn (a hidden tab) may never run the frames: finish by the clock
        st.introTimer = setTimeout(() => { if (st.intro < 1) { finishIntro(); draw(); } }, T.set * 2.2 + 400);
        if (!st.focus && !st.pointer) st.timer = setTimeout(next, T.set * 2.2 + T.first);
        return;
      }
    }
    wake();
  }, { threshold: 0.2 }).observe(canvas);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => { if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; if (!st.touched) statusEl.textContent = ""; settle(); } else wake(); });
  if (!reduced.matches) statusEl.textContent = M.TOUR;

  // the latest check run, quietly, when it exists
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".ag-checked").textContent = c.line;
  }).catch(() => {});
}
