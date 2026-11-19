// The error-strips plate (chapter II): the model's MSE on all 10,000 test images for each of the seven
// filters, one strip per filter, each image a hairline inked on a log scale, so a strip is the shape of
// that filter's errors, with its mean as a heavy tick. The rows stand in rank order, least error first,
// with the rank set large. Switching the measure divides each filter's errors by its own baseline: on a
// log scale that moves the whole strip sideways without changing its shape, and the rows take their new
// order at once. Picking a digit inks that digit's images in the chapter's color and ranks the rows by
// its mean. Resting on a strip reads one image and marks the same image on every filter.
//
// Every number and sentence comes from error-strips-model.js, which tools/ga/error-strips.check.mjs holds
// to the study's per-image results, summary, and paper.
const KIND = "error-strips";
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

for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((e) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="es-fail">${M.FAIL}</p>`;
    console.warn(`${KIND}:`, e);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

async function mount(fig) {
  const root = fig.querySelector(".demo-root");
  const res = await fetch(fig.dataset.src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { root.innerHTML = `<p class="es-fail">${M.FAIL}</p>`; return; }
  const F = data.filters;
  const st = { key: "raw", digit: null, hover: null, auto: !reduced.matches, forced: false, clock: 0, start: 0, visible: false };

  root.innerHTML = `
<div class="es">
  <div class="es-measures" role="radiogroup" aria-label="Measure">
    ${M.MEASURES.map((m) => `<button type="button" role="radio" data-k="${m.key}" aria-checked="false">${esc(m.label)}</button>`).join("")}
  </div>
  <p class="es-still" hidden>${esc(M.STILL)}</p>
  <div class="es-digits" role="radiogroup" aria-label="Digit">
    <button type="button" role="radio" data-d="all" aria-checked="true">All</button>
    ${Array.from({ length: M.N_DIGITS }, (_, d) => `<button type="button" role="radio" data-d="${d}" aria-checked="false" aria-label="${d}s">${d}</button>`).join("")}
  </div>
  <div class="es-plate">
    <canvas class="es-cv" tabindex="0" role="application" aria-label="Image picker" aria-describedby="es-keys es-image es-ranks"></canvas>
  </div>
  <p class="es-image" id="es-image">${esc(M.HINT)}</p>
  <p class="es-keys" id="es-keys">${esc(M.KEYS)}</p>
  <p class="vh" id="es-ranks"></p>
  <div class="es-bar">
    <p class="es-say"></p>
    <button type="button" class="es-play" aria-pressed="false"></button>
  </div>
  <p class="vh" aria-live="polite"></p>
  <p class="es-limits">${esc(M.LIMITS)}</p>
  <p class="es-note">${esc(M.NOTE)}</p>
  <p class="es-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const cv = $(".es-cv"), say = $(".es-say"), play = $(".es-play"), live = $(".vh[aria-live]"), imageLine = $(".es-image");
  const announce = (t) => { live.textContent = t; };
  if (!cv.getContext || !cv.getContext("2d")) { root.innerHTML = `<p class="es-fail">${M.FAIL}</p>`; return; }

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
    const narrow = W < 520;
    G = { narrow, l: narrow ? 30 : 40, r: W - 2, ...M.rows(F.length, narrow) };
    H = G.axis + 42;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    cv.style.height = H + "px";
  }
  const X = (u) => G.l + u * (G.r - G.l);

  // ---------------------------------------------------------------------------------------- drawing
  function draw() {
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const dom = M.domain(data, st.key), ord = M.order(data, st.digit, st.key), PW = Math.max(1, Math.round(G.r - G.l)), txt = M.rowTexts(data, st.digit, st.key);
    // the scale's grid
    for (const t of M.ticks(dom)) {
      const x = Math.round(X(M.at(t.v, dom))) + 0.5;
      c.strokeStyle = t.major ? ink.rule2 : ink.rule; c.lineWidth = 1;
      c.beginPath(); c.moveTo(x, G.top); c.lineTo(x, G.axis + (t.major ? 6 : 3)); c.stroke();
      if (t.major || !G.narrow) { c.fillStyle = ink.ink2; c.font = `500 ${G.narrow ? 9.5 : 10.5}px ${ink.type}`; c.textAlign = "center"; c.textBaseline = "top"; c.fillText(t.text, x, G.axis + 9); }
    }
    ord.forEach((fi, rank) => {
      const f = F[fi], y0 = G.top + rank * G.rowH, ys = y0 + G.nameH;
      // the name line: the rank set large, the filter, and its value under the measure
      c.textBaseline = "alphabetic";
      c.fillStyle = ink.ink; c.font = `800 ${G.narrow ? 15 : 17}px ${ink.fat}`; c.textAlign = "right";
      c.fillText(String(rank + 1), G.l - 9, ys + G.stripH - 3);
      c.font = `600 ${G.narrow ? 10.5 : 11.5}px ${ink.type}`; c.textAlign = "left";
      c.fillText(f.id, G.l, y0 + G.nameH - 5);
      const v = M.rowValue(data, fi, st.digit, st.key);
      c.textAlign = "right"; c.fillStyle = st.digit === null ? ink.ink : ink.accent;
      c.fillText(`${st.digit === null ? "mean" : `${st.digit}s`} ${txt[fi]}`, G.r, y0 + G.nameH - 5);
      // the strip: every image a hairline, darker where more share an error
      const all = new Float32Array(PW + 1), dig = new Float32Array(PW + 1);
      const div = M.divisor(f, st.key), lo = Math.log10(dom.lo), span = Math.log10(dom.hi) - lo;
      for (let i = 0; i < f.e7.length; i++) {
        const u = (Math.log10((f.e7[i] * data.scale) / div) - lo) / span, k = Math.max(0, Math.min(PW, Math.round(u * PW)));
        all[k]++; if (st.digit !== null && data.labels[i] === st.digit) dig[k]++;
      }
      c.fillStyle = ink.rule; c.fillRect(G.l, ys, PW, G.stripH);
      for (let k = 0; k <= PW; k++) {
        if (all[k]) { c.globalAlpha = 1 - Math.exp(-all[k] / 24); c.fillStyle = ink.ink; c.fillRect(G.l + k, ys, 1, G.stripH); }
        if (dig[k]) { c.globalAlpha = Math.min(1, 0.25 + 1 - Math.exp(-dig[k] / 3)); c.fillStyle = ink.accent; c.fillRect(G.l + k, ys + G.stripH * 0.25, 1, G.stripH * 0.5); }
      }
      c.globalAlpha = 1;
      // the mean: a heavy tick, with a paper edge so it reads on the ink
      // the two means: the all-image mean a tall tick across the strip, the digit's a diamond under it
      const mk = M.meanMarks(data, fi, st.digit, st.key), sh = M.markShapes(G, ys, X(mk.all), mk.digit === null ? null : X(mk.digit));
      c.fillStyle = ink.paper; c.fillRect(sh.all.x - 1, sh.all.y, sh.all.w + 2, sh.all.h);
      c.fillStyle = ink.ink; c.fillRect(sh.all.x, sh.all.y, sh.all.w, sh.all.h);
      if (sh.digit) {
        const d = sh.digit;
        c.fillStyle = ink.accent; c.strokeStyle = ink.paper; c.lineWidth = 1.5;
        c.beginPath(); c.moveTo(d.cx, d.cy - d.r); c.lineTo(d.cx + d.r, d.cy); c.lineTo(d.cx, d.cy + d.r); c.lineTo(d.cx - d.r, d.cy); c.closePath(); c.stroke(); c.fill();
      }
      // the image under the finger, on every filter
      if (st.hover !== null) {
        const xh = X(M.at(M.value(data, f, st.hover.i, st.key), dom));
        c.fillStyle = ink.accent; c.beginPath(); c.moveTo(xh, ys - 1); c.lineTo(xh - 4.5, ys - 7.5); c.lineTo(xh + 4.5, ys - 7.5); c.closePath(); c.fill();
        c.strokeStyle = ink.accent; c.lineWidth = 1.5; c.beginPath(); c.moveTo(xh, ys); c.lineTo(xh, ys + G.stripH); c.stroke();
      }
    });
    // the scale's title, under its numbers
    c.fillStyle = ink.ink2; c.font = `italic 500 ${G.narrow ? 9.5 : 10.5}px ${ink.type}`; c.textAlign = "left"; c.textBaseline = "top";
    c.fillText(M.scaleTitle(st.key), G.l, G.axis + 25);
    $("#es-ranks").textContent = `Rows in rank order, least error first, ${M.measureOf(st.key).label}${st.digit === null ? "" : `, ${st.digit}s`}: ${ord.map((fi, r) => `${r + 1}, ${F[fi].id}, ${txt[fi]}`).join("; ")}.`;
  }

  // ---------------------------------------------------------------------------------------- render
  function render() {
    st.hover = M.keepHover(data, st.hover, st.digit);
    for (const b of $$(".es-measures button")) { const on = b.dataset.k === st.key; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; }
    for (const b of $$(".es-digits button")) { const on = b.dataset.d === (st.digit === null ? "all" : String(st.digit)); b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; }
    say.textContent = M.say(data, st.digit, st.key);
    imageLine.textContent = st.hover === null ? M.HINT : M.imageLine(data, st.hover.fi, st.hover.i, st.key);
    draw();
  }

  // ---------------------------------------------------------------------------------------- motion
  let loop = 0, last = 0;
  const wake = () => { if (!loop) loop = requestAnimationFrame(frame); };
  function frame(now) {
    loop = 0;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
    last = now;
    if (!st.visible || document.hidden || !st.auto) { last = 0; return; }
    if (!held()) {
      st.clock += dt;
      const k = M.MEASURES[M.tourIndex(st.clock, M.MEASURES.length, st.start)].key;
      if (k !== st.key) { st.key = k; render(); }
    } else last = 0;
    loop = requestAnimationFrame(frame);
  }
  function setAuto(on, forced = false) {
    st.auto = on && !reduced.matches;
    st.forced = st.auto && forced;
    play.hidden = reduced.matches; $(".es-still").hidden = !reduced.matches;
    play.textContent = st.auto ? "Pause" : "Play";
    play.setAttribute("aria-pressed", String(st.auto));
    play.setAttribute("aria-label", st.auto ? "Pause the tour of the three measures" : "Play the tour of the three measures");
    if (st.auto) { st.clock = 0; st.start = M.MEASURES.findIndex((m) => m.key === st.key); last = 0; wake(); }
  }
  function touch() { if (st.auto) setAuto(false); }
  // the tour waits while a pointer or focus is on the plate, unless the reader asked for it with Play
  const hold = { pointer: false, focus: false }, held = () => !st.forced && (hold.pointer || hold.focus);
  fig.addEventListener("pointerenter", () => { hold.pointer = true; });
  fig.addEventListener("pointerleave", () => { hold.pointer = false; wake(); });
  fig.addEventListener("focusin", () => { hold.focus = true; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { hold.focus = false; wake(); } });

  // ---------------------------------------------------------------------------------------- input
  function radios(sel, onPick) {
    const bs = $$(sel);
    bs.forEach((b, k) => {
      b.addEventListener("click", () => { touch(); onPick(b); render(); });
      b.addEventListener("keydown", (e) => {
        const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
        if (!d) return;
        e.preventDefault(); const nb = bs[(k + d + bs.length) % bs.length]; nb.focus(); nb.click();
      });
    });
  }
  radios(".es-measures button", (b) => { st.key = b.dataset.k; quiet(); announce(M.short(data, st.digit, st.key)); });
  radios(".es-digits button", (b) => { st.digit = b.dataset.d === "all" ? null : +b.dataset.d; st.hover = M.keepHover(data, st.hover, st.digit); quiet(); announce(M.short(data, st.digit, st.key)); });
  play.addEventListener("click", () => { quiet(); setAuto(!st.auto, true); });
  // only the painted strip picks a row, measured from the canvas's own box
  const rowAt = (y) => { const r = M.hitRow(y, G, F.length); return r === null ? null : M.order(data, st.digit, st.key)[r]; };
  function hoverAt(e) {
    // only a point on a painted strip picks: not the rank gutter, the name line, or past the end
    const r = cv.getBoundingClientRect(), fi = rowAt(((e.clientY - r.top) * H) / r.height), u = M.hitX(((e.clientX - r.left) * W) / r.width, G);
    if (fi === null || u === null) return;
    const i = M.nearest(data, fi, u, st.key, st.digit);
    if (st.hover && st.hover.i === i && st.hover.fi === fi) return;
    st.hover = { fi, i }; render();
  }
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { touch(); dragging = true; hoverAt(e); });
  cv.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse" || dragging) { touch(); hoverAt(e); } });
  cv.addEventListener("pointerup", () => { if (dragging && st.hover) { quiet(); announce(M.imageLine(data, st.hover.fi, st.hover.i, st.key)); } dragging = false; });
  // a keyboard move is announced once the keys rest; any other input cancels it
  let keyTimer = 0;
  const quiet = () => clearTimeout(keyTimer);
  cv.addEventListener("pointercancel", () => { dragging = false; });
  // the keyboard: left and right step through one filter's images in order, up and down change the filter
  cv.addEventListener("keydown", (e) => {
    const ord = M.order(data, st.digit, st.key);
    let h = st.hover || { fi: ord[0], i: M.nearest(data, ord[0], 0.5, st.key, st.digit) };
    const by = { ArrowLeft: -1, ArrowRight: 1, PageDown: -100, PageUp: 100 }[e.key];
    if (by !== undefined && st.hover) h = { fi: h.fi, i: M.step(data, h.fi, h.i, e.shiftKey ? by * 10 : by, st.digit) };
    else if (e.key === "ArrowUp" || e.key === "ArrowDown") { const r = ord.indexOf(h.fi), r2 = Math.max(0, Math.min(ord.length - 1, r + (e.key === "ArrowDown" ? 1 : -1))); h = { fi: ord[r2], i: h.i }; }
    else if (e.key === "Escape") { quiet(); st.hover = null; render(); announce(""); return; }
    else if (by === undefined) return;
    e.preventDefault(); touch();
    st.hover = h; render();
    quiet(); keyTimer = setTimeout(() => { if (st.hover) announce(M.imageLine(data, st.hover.fi, st.hover.i, st.key)); }, 450);
  });

  // ---------------------------------------------------------------------------------------- lifecycle
  readInks(); size(); render(); setAuto(st.auto);
  new ResizeObserver(() => { const w = Math.round(cv.getBoundingClientRect().width); if (w && w !== W) { size(); draw(); } }).observe(cv);
  const recolor = () => { readInks(); draw(); };
  new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  darkQuery.addEventListener("change", recolor);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => setAuto(false));

  fetch(fig.dataset.src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".es-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
