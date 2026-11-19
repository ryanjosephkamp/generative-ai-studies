// The batch-gauge plate (chapter I): Experiment 1's logged training losses, every batch of the three runs,
// placed either by images seen or by updates made, with a printer's line gauge under them. A line gauge
// carries several scales on one rule; here the rule under the curves is the chosen count, and beneath it
// each run's own scale in the other count, so one finger position reads in images and in every run's
// updates at once. Switching the count moves the same measured points to their new places at once: the
// logs count batches, and images seen is that count times the batch size. Dots are single batches; the line
// is the running mean of the last 10; the square at each end is the run's test MSE after the epoch.
//
// Every number and sentence comes from batch-gauge-model.js, which tools/ga/batch-gauge.check.mjs holds
// to the study's logs, results, and paper.
const KIND = "batch-gauge";
const VQ = new URL(import.meta.url).search;
const M = await import(new URL(`./${KIND}-model.js${VQ}`, import.meta.url).href);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const darkQuery = matchMedia("(prefers-color-scheme: dark)");

{
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = new URL(`./${KIND}.css${VQ}`, import.meta.url).href;
  document.head.append(link);
}

let uid = 0;
for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((e) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="bg-fail">${M.FAIL}</p>`;
    console.warn(`${KIND}:`, e);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const res = await fetch(fig.dataset.src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { root.innerHTML = `<p class="bg-fail">${M.FAIL}</p>`; return; }
  const R = data.runs, A = data.again;
  const st = { mode: "images", x: reduced.matches ? data.n_train : 0, auto: !reduced.matches, forced: false, clock: 0, touched: false, visible: false };

  root.innerHTML = `
<div class="bg">
  <div class="bg-top">
    <div class="bg-modes" role="radiogroup" aria-label="Place the losses by">
      <button type="button" role="radio" data-m="images" aria-checked="true">Images seen</button>
      <button type="button" role="radio" data-m="updates" aria-checked="false">Updates made</button>
    </div>
    <button type="button" class="bg-play" aria-pressed="false"></button>
  </div>
  <p class="bg-still" hidden>${esc(M.STILL)}</p>
  <p class="bg-axis">${esc(M.axisNote(data))}</p>
  <p class="bg-yl" aria-hidden="true">Training loss (dots and lines) and test MSE (squares), log scale</p>
  <canvas class="bg-cv" tabindex="0" role="slider" aria-label="Position along the epoch"></canvas>
  <p class="bg-key">${esc(M.key(data))}</p>
  <p class="bg-gauge"></p>
  <table class="bg-read">
    <thead><tr><th scope="col">Batch size</th><th scope="col">Batch</th><th scope="col"><span class="bg-lg">Updates before it</span><span class="bg-sm">${esc(M.PHONE_HEAD.updates)}</span></th><th scope="col"><span class="bg-lg">Images before it</span><span class="bg-sm">${esc(M.PHONE_HEAD.images)}</span></th><th scope="col"><span class="bg-lg">Its loss</span><span class="bg-sm">${esc(M.PHONE_HEAD.loss)}</span></th><th scope="col">Running mean, up to ${M.WINDOW}</th><th scope="col"><span class="bg-lg">Test MSE after the epoch</span><span class="bg-sm">Test MSE</span></th></tr></thead>
    <tbody>${[...R, A].map((r, i) => `<tr data-i="${i}"><th scope="row">${r === A ? `${r.bs} <small>again, Exp. 2</small>` : r.bs}<small class="bg-st"></small></th><td class="k"></td><td class="u"></td><td class="m"></td><td class="l"></td><td class="a"></td><td class="t"></td></tr>`).join("")}</tbody>
  </table>
  <p class="bg-say" id="bg-say-${id}"></p>
  <p class="vh" aria-live="polite"></p>
  <p class="bg-ends">${esc(M.sayEnds(data))}</p>
  <p class="bg-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const cv = $(".bg-cv"), say = $(".bg-say"), play = $(".bg-play"), live = $(".vh[aria-live]");
  if (!cv.getContext || !cv.getContext("2d")) { root.innerHTML = `<p class="bg-fail">${M.FAIL}</p>`; return; }
  const announce = (t) => { live.textContent = t; };

  // ---------------------------------------------------------------------------------------- inks
  let ink = {};
  function readInks() {
    const cs = getComputedStyle(fig), v = (n) => cs.getPropertyValue(n).trim();
    ink = { ink: v("--ink"), ink2: v("--ink-2"), ink3: v("--ink-3"), rule: v("--rule"), rule2: v("--rule-2"), paper: v("--paper-2"), accent: v("--accent-ink"), type: v("--type") || "monospace", fat: v("--fat") || "sans-serif" };
  }

  // ---------------------------------------------------------------------------------------- geometry
  let dpr = 1, W = 0, H = 0, G = null;
  function size() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.round(cv.getBoundingClientRect().width);
    G = M.geom(W);
    H = G.rows + 4 * G.rowH + 6;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    cv.style.height = H + "px";
  }
  const px = (mode, x) => M.pxOf(data, G, mode, x);
  const py = (v) => M.pyOf(G, v);
  /** A point's pixel x: one mapping, from the count, for every mark. */
  const pxAt = (run, k) => px(st.mode, M.xOf(run, k, st.mode));
  const pxEnd = (run) => px(st.mode, M.endX(data, run, st.mode));

  // ---------------------------------------------------------------------------------------- drawing
  function draw() {
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const [d0, d1] = M.domain(data, st.mode);
    // the loss scale
    c.font = `500 ${G.narrow ? 9.5 : 10.5}px ${ink.type}`; c.textBaseline = "middle"; c.textAlign = "right";
    for (const v of [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]) {
      const y = Math.round(py(v)) + 0.5;
      c.strokeStyle = ink.rule; c.lineWidth = 1; c.beginPath(); c.moveTo(G.l, y); c.lineTo(G.r, y); c.stroke();
      c.fillStyle = ink.ink2; c.fillText(String(v), G.l - 6, y);
    }
    // the runs: single batches as dots, then the running means as lines
    c.save(); c.beginPath(); c.rect(G.l - 2, G.t - 2, G.r - G.l + 60, G.b - G.t + 4); c.clip();
    for (const r of R) {
      c.fillStyle = ink.ink; c.globalAlpha = r.bs === 64 ? 0.16 : 0.22;
      const s = r.bs === 64 ? 1.6 : 2;
      for (let k = 1; k <= r.losses.length; k++) c.fillRect(pxAt(r, k) - s / 2, py(r.losses[k - 1]) - s / 2, s, s);
    }
    c.globalAlpha = 1;
    // every running-mean line as points, for drawing and for keeping the end labels off them
    const lines = [...R, A].map((r) => { const m = M.means(r), out = []; for (let k = 1; k <= r.losses.length; k++) out.push([pxAt(r, k), py(m[k])]); return out; });
    // the same setting run again: a hairline
    c.strokeStyle = ink.ink3; c.lineWidth = 1; c.setLineDash([]);
    c.beginPath(); lines[R.length].forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.stroke();
    for (const r of R) {
      const m = M.means(r), S = M.LINE[r.bs];
      c.strokeStyle = ink.paper; c.lineWidth = S.w + 3; c.setLineDash(S.dash); c.lineCap = r.bs === 256 ? "round" : "butt";
      c.beginPath(); for (let k = 1; k <= r.losses.length; k++) { const x = pxAt(r, k), y = py(m[k]); k === 1 ? c.moveTo(x, y) : c.lineTo(x, y); } c.stroke();
      c.strokeStyle = ink.ink; c.lineWidth = S.w; c.stroke();
    }
    c.setLineDash([]); c.lineCap = "butt";
    c.restore();
    // the ends: the test MSE after each epoch, a solid square, labeled with the batch size. A run that ends at the
    // axis's end is labeled in the margin beside it; one that ends inside the plot, beside its square, off every line
    const fName = `800 ${G.narrow ? 13 : 15}px ${ink.fat}`, fVal = `500 ${G.narrow ? 9.5 : 10.5}px ${ink.type}`, sN = G.narrow ? 13 : 15, sV = G.narrow ? 9.5 : 10.5;
    const ends = R.map((r) => ({ r, x: pxEnd(r), y: py(r.test_mse), edge: M.endX(data, r, st.mode) === M.domain(data, st.mode)[1] }));
    const inside = ends.filter((e) => !e.edge).map((e) => {
      c.font = fName; const wN = c.measureText(String(e.r.bs)).width; c.font = fVal; const wV = c.measureText(M.loss4(e.r.test_mse)).width;
      const w = Math.ceil(Math.max(wN, wV)), h = Math.ceil(sN + sV + 1), spot = M.endSpot(G, e.x, e.y, w, h, lines);
      if (spot === null) e.edge = true;
      return { e, w, h, spot };
    }).filter((q) => q.spot !== null);
    const edge = ends.filter((e) => e.edge), labY = dodge(edge.map((e) => e.y), 27);
    for (const e of ends) { c.fillStyle = ink.ink; c.fillRect(e.x - 3.5, e.y - 3.5, 7, 7); }
    edge.forEach((e, i) => {
      const lx = e.x + 8, ly = labY[i];
      c.strokeStyle = ink.ink3; c.lineWidth = 0.8; c.beginPath(); c.moveTo(e.x + 4, e.y); c.lineTo(lx - 1, ly); c.stroke();
      halo(c, `${e.r.bs}`, lx, ly - 6, fName, ink.ink, "left");
      halo(c, M.loss4(e.r.test_mse), lx, ly + 7, fVal, ink.ink2, "left");
    });
    for (const { e, w, h, spot } of inside) {
      const b = M.spotBox(spot, e.x, e.y, w, h), right = spot.endsWith("right"), tx = right ? b.x0 : b.x1;
      halo(c, `${e.r.bs}`, tx, b.y0 + sN / 2, fName, ink.ink, right ? "left" : "right");
      halo(c, M.loss4(e.r.test_mse), tx, b.y1 - sV / 2, fVal, ink.ink2, right ? "left" : "right");
    }
    // the chosen count's rule, then each run's other count beneath it
    const yA = G.axis;
    c.strokeStyle = ink.ink; c.lineWidth = 1.2; c.beginPath(); c.moveTo(G.l, yA + 0.5); c.lineTo(G.r, yA + 0.5); c.stroke();
    c.font = `500 ${G.narrow ? 9.5 : 10.5}px ${ink.type}`; c.fillStyle = ink.ink2; c.textBaseline = "top";
    const major = st.mode === "images" ? 10000 : 200, minor = st.mode === "images" ? 2000 : 50;
    for (let v = 0; v <= d1; v += minor) {
      const x = Math.round(px(st.mode, v)) + 0.5, big = v % major === 0;
      c.strokeStyle = ink.ink; c.lineWidth = 1; c.beginPath(); c.moveTo(x, yA); c.lineTo(x, yA + (big ? 6 : 3)); c.stroke();
      if (big && !(G.narrow && st.mode === "images" && v % 20000)) { c.textAlign = v === 0 ? "left" : v + minor > d1 ? "right" : "center"; c.fillText(st.mode === "images" ? (v ? `${v / 1000}k` : "0") : String(v), x, yA + 8); }
    }
    c.textAlign = "left";
    c.fillText(st.mode === "images" ? "images" : "updates", G.r + 6, yA + 8);
    // the rows of the gauge: for each run, the other count's ticks along its own extent
    R.forEach((r, i) => {
      const y = G.rows + i * G.rowH + G.rowH / 2;
      const x0 = px(st.mode, 0), x1 = px(st.mode, M.endX(data, r, st.mode));
      c.fillStyle = ink.ink; c.font = `800 ${G.narrow ? 10.5 : 11.5}px ${ink.fat}`; c.textAlign = "right"; c.textBaseline = "middle";
      c.fillText(String(r.bs), G.l - 6, y);
      // the row's rule in its run's line, as on the plot above
      c.strokeStyle = ink.ink; c.lineWidth = 1.4; c.setLineDash(M.LINE[r.bs].dash); c.lineCap = r.bs === 256 ? "round" : "butt";
      c.beginPath(); c.moveTo(x0, y + 0.5); c.lineTo(x1, y + 0.5); c.stroke();
      c.setLineDash([]); c.lineCap = "butt";
      c.strokeStyle = ink.ink2;
      for (const g of M.gauge(data, r, st.mode)) {
        const x = Math.round(px(st.mode, g.x)) + 0.5;
        c.beginPath(); c.moveTo(x, y - (g.end ? 5 : g.long ? 5 : 2.5)); c.lineTo(x, y + (g.end ? 5 : 3)); c.lineWidth = g.end ? 1.6 : 1; c.stroke();
      }
      c.lineWidth = 1;
    });
    // the finger: one position, read on every scale
    {
      const xf = px(st.mode, st.x);
      c.strokeStyle = ink.accent; c.lineWidth = 1.5; c.beginPath(); c.moveTo(xf, G.t); c.lineTo(xf, H - 2); c.stroke();
      for (const r of R) {
        const a = M.at(data, r, st.mode, st.x);
        if (a.kind !== "batch") continue;
        const x = px(st.mode, M.xOf(r, a.k, st.mode)), y = py(M.means(r)[a.k]);
        c.fillStyle = ink.accent; c.strokeStyle = ink.paper; c.lineWidth = 2;
        c.beginPath(); c.arc(x, y, 3.8, 0, 2 * Math.PI); c.stroke(); c.fill();
      }
    }
  }
  function halo(c, text, x, y, font, color, align) {
    c.font = font; c.textAlign = align; c.textBaseline = "middle";
    c.strokeStyle = ink.paper; c.lineWidth = 3.5; c.lineJoin = "round"; c.strokeText(text, x, y);
    c.fillStyle = color; c.fillText(text, x, y);
  }
  function dodge(ys, gap) {
    const o = ys.map((y, i) => [y, i]).sort((a, b) => a[0] - b[0]), out = [];
    let prev = -Infinity;
    for (const [y, i] of o) { const v = Math.max(y, prev + gap); out[i] = v; prev = v; }
    const over = Math.max(...out) - (G.b - 6);
    if (over > 0) for (let i = 0; i < out.length; i++) out[i] -= over;
    return out;
  }

  // ---------------------------------------------------------------------------------------- readouts
  let lastSay = "", lastSayAt = -Infinity;
  function render() {
    for (const b of $$(".bg-modes button")) { const on = b.dataset.m === st.mode; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; }
    [...R, A].forEach((r, i) => {
      const w = M.cells(data, r, st.mode, st.x), tr = root.querySelector(`tr[data-i="${i}"]`);
      ["k", "u", "m", "l", "a", "t"].forEach((c, j) => { tr.querySelector(`.${c}`).textContent = w.cells[j]; });
      // on a phone the Batch column is hidden, so a run at or past its epoch's end says so under its batch size
      tr.querySelector(".bg-st").textContent = M.STATE[w.kind] || "";
      tr.dataset.kind = w.kind;
    });
    cv.setAttribute("aria-valuemin", "0");
    cv.setAttribute("aria-valuemax", String(M.domain(data, st.mode)[1]));
    cv.setAttribute("aria-valuenow", String(st.x));
    cv.setAttribute("aria-valuetext", M.valueText(st.mode, st.x));
    $(".bg-gauge").textContent = M.gaugeNote(data, st.mode);
    const [d0, d1] = M.domain(data, st.mode);
    if (M.sayDue(st.auto && !held(), (performance.now() - lastSayAt) / 1000, st.x === d0 || st.x === d1)) flushSay();
    draw();
  }
  // while the plate sweeps on its own, the sentence changes at a readable beat; it names its own position
  function flushSay() {
    const t = M.say(data, st.mode, st.x);
    if (t !== lastSay) { say.textContent = t; lastSay = t; lastSayAt = performance.now(); }
  }

  // ---------------------------------------------------------------------------------------- motion
  let loop = 0, last = 0;
  const wake = () => { if (!loop) loop = requestAnimationFrame(frame); };
  function frame(now) {
    loop = 0;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
    last = now;
    if (!st.visible || document.hidden || !st.auto) { last = 0; return; }
    // the sweep waits while a pointer or focus is on the plate
    if (held()) flushSay();
    else {
      const before = M.sweepCount(st.clock);
      st.clock += dt;
      if (M.sweepCount(st.clock) !== before) setMode(st.mode === "images" ? "updates" : "images");
      const x = M.snap(data, st.mode, M.sweep(st.clock) * M.domain(data, st.mode)[1]);
      if (x !== st.x) { st.x = x; render(); }
    }
    loop = requestAnimationFrame(frame);
  }
  function setMode(m) {
    if (m === st.mode) return;
    st.x = M.carry(data, st.mode, m, st.x);
    st.mode = m;
    render();
  }
  function setAuto(on, forced = false) {
    st.auto = on && !reduced.matches;
    st.forced = st.auto && forced;
    play.hidden = reduced.matches; $(".bg-still").hidden = !reduced.matches;
    play.textContent = st.auto ? "Pause" : "Play";
    play.setAttribute("aria-pressed", String(st.auto));
    play.setAttribute("aria-label", st.auto ? "Pause the sweep" : "Play the sweep");
    if (st.auto) { st.clock = (st.x / M.domain(data, st.mode)[1]) * M.T.sweep; last = 0; wake(); }
    else flushSay();
  }
  function touch() { st.touched = true; if (st.auto) setAuto(false); }
  // the sweep waits while a pointer or focus is on the plate, unless the reader asked for it with Play
  const hold = { pointer: false, focus: false }, held = () => !st.forced && (hold.pointer || hold.focus);
  fig.addEventListener("pointerenter", () => { hold.pointer = true; });
  fig.addEventListener("pointerleave", () => { hold.pointer = false; wake(); });
  fig.addEventListener("focusin", () => { hold.focus = true; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { hold.focus = false; wake(); } });

  // ---------------------------------------------------------------------------------------- input
  const xAt = (e) => { const r = cv.getBoundingClientRect(), [a, b] = M.domain(data, st.mode); return a + ((e.clientX - r.left - G.l) / (G.r - G.l)) * (b - a); };
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { quiet(); touch(); dragging = true; st.x = M.snap(data, st.mode, xAt(e)); render(); });
  cv.addEventListener("pointermove", (e) => {
    if (e.pointerType === "mouse" || dragging) { touch(); const x = M.snap(data, st.mode, xAt(e)); if (x !== st.x) { st.x = x; render(); } }
  });
  // one short announcement when a drag ends, not one per position crossed
  cv.addEventListener("pointerup", () => { if (dragging) announce(M.short(data, st.mode, st.x)); dragging = false; });
  for (const ev of ["pointercancel", "pointerleave"]) cv.addEventListener(ev, () => { dragging = false; });
  cv.addEventListener("keydown", (e) => {
    const step = st.mode === "images" ? 64 : 1, [a, b] = M.domain(data, st.mode);
    const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 100, PageDown: -100 }[e.key];
    let x = null;
    if (d) x = st.x + d * step * (e.shiftKey && Math.abs(d) === 1 ? 10 : 1);
    else if (e.key === "Home") x = a; else if (e.key === "End") x = b;
    else if (e.key === " ") { e.preventDefault(); st.touched = true; setAuto(!st.auto, true); return; }
    if (x === null) return;
    e.preventDefault(); touch(); st.x = M.snap(data, st.mode, x); render();
    // one short announcement once the keys rest, not one per step
    clearTimeout(keyTimer); keyTimer = setTimeout(() => announce(M.short(data, st.mode, st.x)), 450);
  });
  let keyTimer = 0;
  // a pending keyboard announcement gives way to any other input
  function quiet() { clearTimeout(keyTimer); }
  const modes = $$(".bg-modes button");
  modes.forEach((b, k) => {
    b.addEventListener("click", () => { quiet(); touch(); setMode(b.dataset.m); announce(`${M.modeLine(b.dataset.m)} ${M.short(data, st.mode, st.x)}`); });
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      if (!d) return;
      e.preventDefault(); const nb = modes[(k + d + modes.length) % modes.length]; nb.focus(); nb.click();
    });
  });
  play.addEventListener("click", () => { quiet(); st.touched = true; setAuto(!st.auto, true); });

  // ---------------------------------------------------------------------------------------- lifecycle
  readInks(); size(); render(); setAuto(st.auto);
  new ResizeObserver(() => { const w = Math.round(cv.getBoundingClientRect().width); if (w && w !== W) { size(); draw(); } }).observe(cv);
  const recolor = () => { readInks(); draw(); };
  new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  darkQuery.addEventListener("change", recolor);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => { setAuto(false); render(); });

  fetch(fig.dataset.src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".bg-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
