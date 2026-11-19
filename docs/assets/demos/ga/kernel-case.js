// The kernel-case plate (chapter II): the seven filters as a type case. Each compartment holds one
// filter's kernel as a sort, its weights as squares whose area is their size (solid for positive, open
// for negative). Pick one, and the plate sets its kernel large as a table of weights (negatives reversed
// out of the ink), prints the study's three test digits as input, target, and the model's output (each
// tile cropped from the study's committed figures), and stands the model's test MSE and the three
// baselines' on one log-scale ladder. A new filter replaces the whole ladder at once, rungs and labels
// together. Rest a finger on a tile, or focus the digits and use the arrow keys, to see which input
// pixels the kernel reads. Until touched, the case steps through the seven filters on its own.
//
// Every number and sentence comes from kernel-case-model.js, which tools/ga/kernel-case.check.mjs holds
// to the study's summary, per-image results, figures, figure script, chapter, and paper.
const KIND = "kernel-case";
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
    if (root) root.innerHTML = `<p class="kc-fail">${M.FAIL}</p>`;
    console.warn(`${KIND}:`, e);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const f1 = (x) => (Math.round(x * 10) / 10).toString();
const wbr = (s) => esc(s).replace(/_/g, "_<wbr>");

/** The small sort: the kernel's weights as squares in a grid. */
function sort(f, size) {
  const out = M.sortRects(f, size).map((r) => r.kind === "zero"
    ? `<circle class="z" cx="${f1(r.cx)}" cy="${f1(r.cy)}" r="${f1(r.r)}"/>`
    : `<rect class="${r.kind}" x="${f1(r.x)}" y="${f1(r.y)}" width="${f1(r.s)}" height="${f1(r.s)}"/>`);
  return `<svg class="kc-sort" viewBox="-1 -1 ${size + 2} ${size + 2}" aria-hidden="true">${out.join("")}</svg>`;
}

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const res = await fetch(src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { root.innerHTML = `<p class="kc-fail">${M.FAIL}</p>`; return; }
  const media = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;
  const F = data.filters, K = data.examples.length;
  const st = { fi: 0, auto: !reduced.matches, clock: 0, start: 0, touched: false, visible: false, lens: null };

  root.innerHTML = `
<div class="kc">
  <div class="kc-case" role="radiogroup" aria-label="Filter">
    ${F.map((f, i) => `<button type="button" role="radio" data-i="${i}" aria-checked="false" aria-label="${esc(f.id.replace(/_/g, " "))}">${sort(f, 30)}<span class="kc-nm">${wbr(f.id)}</span>${f.offset ? `<small>+${f.offset}</small>` : ""}</button>`).join("")}
  </div>
  <p class="kc-still" hidden>${esc(M.STILL)}</p>
  <div class="kc-body">
    <div class="kc-main">
      <div class="kc-kernel">
        <div class="kc-weights" role="img"></div>
        <div class="kc-what">
          <p class="kc-name"></p>
          <p class="kc-words"></p>
          <p class="kc-arith"></p>
          <p class="kc-border"></p>
        </div>
      </div>
      <div class="kc-trip" tabindex="0" role="group" aria-label="The three test digits. Arrow keys move the pixel lens; Page Up and Page Down change the digit; Escape clears it." aria-describedby="kc-lens-${id}">
        <div class="kc-th" aria-hidden="true"><span></span><span>Input</span><span>Target</span><span>Model output</span></div>
        ${data.examples.map((e, k) => `
        <div class="kc-tr" data-k="${k}">
          <p class="kc-dl"><b>${e.label}</b><span>test image ${e.index}</span><span class="kc-dm"></span></p>
          ${["input", "target", "model"].map((w) => `<canvas class="kc-tile" data-w="${w}" data-k="${k}" role="img"></canvas>`).join("")}
        </div>`).join("")}
        <p class="kc-lens" id="kc-lens-${id}"></p>
      </div>
    </div>
    <div class="kc-ladderbox">
      <p class="kc-lh">Test MSE, all ${data.filters[0].n_test.toLocaleString("en-US")} test images <span>log scale; lower is better</span></p>
      <svg class="kc-ladder" role="img"></svg>
    </div>
  </div>
  <div class="kc-bar">
    <p class="kc-say" id="kc-say-${id}"></p>
    <button type="button" class="kc-play" aria-pressed="false"></button>
  </div>
  <p class="vh" aria-live="polite"></p>
  <p class="kc-note">${esc(M.note(data))} ${esc(M.CREDIT)}</p>
  <p class="kc-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const say = $(".kc-say"), play = $(".kc-play"), ladder = $(".kc-ladder"), lensLine = $(".kc-lens"), live = $(".vh[aria-live]"), trip = $(".kc-trip");
  const tiles = $$(".kc-tile");
  const announce = (t) => { live.textContent = t; };
  if (!tiles.length || !tiles[0].getContext || !tiles[0].getContext("2d")) { root.innerHTML = `<p class="kc-fail">${M.FAIL}</p>`; return; }

  // ---------------------------------------------------------------------------------------- the figures
  const load = (name) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error(`could not load ${name}`)); im.src = media(name); });
  const [imgEx, imgMod] = await Promise.all([load(data.figures.examples.file), load(data.figures.models.file)]);
  const imgOf = (w) => (w === "model" ? imgMod : imgEx);

  // ---------------------------------------------------------------------------------------- inks
  let ink = {};
  function readInks() {
    const cs = getComputedStyle(fig), v = (n) => cs.getPropertyValue(n).trim();
    ink = { ink: v("--ink"), ink2: v("--ink-2"), ink3: v("--ink-3"), rule2: v("--rule-2"), paper: v("--paper-2"), accent: v("--accent-ink") };
  }

  // ---------------------------------------------------------------------------------------- the kernel, set large
  function drawKernel() {
    const f = F[st.fi], n = f.size, cell = n === 5 ? 30 : 42;
    const box = $(".kc-weights");
    box.innerHTML = `<div class="kc-grid" style="grid-template-columns:repeat(${n}, ${cell}px)">${f.weights.flat().map((w, k) => {
      const cls = w > 0 ? "pos" : w < 0 ? "neg" : "zero", center = k === (n * n - 1) / 2;
      return `<span class="kc-w ${cls}${center ? " is-c" : ""}" style="height:${cell}px">${esc(M.weightText(w))}</span>`;
    }).join("")}</div>`;
    box.setAttribute("aria-label", `${f.id.replace(/_/g, " ")} kernel, ${n} by ${n}, rows from the top: ${f.weights.map((r) => r.map(M.weightText).join(", ")).join("; ")}.`);
    $(".kc-name").innerHTML = wbr(f.id);
    $(".kc-words").textContent = f.words;
    $(".kc-arith").textContent = M.kernelLine(f);
    $(".kc-border").textContent = M.borderLine(f);
  }

  // ---------------------------------------------------------------------------------------- the tiles
  let dpr = 1;
  function sizeTiles() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const c of tiles) {
      const w = Math.round(c.getBoundingClientRect().width);
      if (!w) continue;
      const t = M.tile(data, c.dataset.w, st.fi, +c.dataset.k);
      c.width = Math.round(w * dpr); c.height = Math.round((w * dpr * t.h) / t.w);
    }
  }
  function drawTile(c) {
    const f = F[st.fi], k = +c.dataset.k, what = c.dataset.w, t = M.tile(data, what, st.fi, k);
    const g = c.getContext("2d"), W = c.width, H = c.height;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, W, H);
    g.imageSmoothingEnabled = W < t.w;
    g.imageSmoothingQuality = "high";
    g.drawImage(imgOf(what), ...M.drawRect(t), 0, 0, W, H);
    // the lens: the pixel under the finger on every tile of its row; on the input, the kernel window and
    // the pixels it weights (the rest of the input washed back)
    if (st.lens && st.lens.k === k) {
      const { i, j } = st.lens, cw = W / 28, ch = H / 28, lw = Math.max(1.5, dpr * 1.25), L = M.lens(f, i, j);
      g.save();
      g.globalAlpha = 0.5; g.strokeStyle = ink.accent; g.lineWidth = Math.max(1, dpr * 0.75);
      g.beginPath(); g.moveTo((j + 0.5) * cw, 0); g.lineTo((j + 0.5) * cw, H); g.moveTo(0, (i + 0.5) * ch); g.lineTo(W, (i + 0.5) * ch); g.stroke();
      g.restore();
      if (what === "input" && !L.copied) {
        const { i0, j0, size } = L.window;
        g.save();
        g.fillStyle = ink.paper; g.globalAlpha = 0.62;
        g.beginPath(); g.rect(0, 0, W, H); g.rect(j0 * cw + size * cw, i0 * ch, -size * cw, size * ch); g.fill("evenodd");
        g.restore();
        g.strokeStyle = ink.accent; g.lineWidth = Math.max(1, dpr * 0.75); g.setLineDash([lw, lw * 1.5]);
        g.strokeRect(j0 * cw, i0 * ch, size * cw, size * ch);
        g.lineWidth = lw;
        for (const q of L.cells) { g.setLineDash(q.w < 0 ? [lw * 1.6, lw * 1.2] : []); g.strokeRect(q.j * cw + lw / 2, q.i * ch + lw / 2, cw - lw, ch - lw); }
        g.setLineDash([]);
      } else {
        g.strokeStyle = ink.accent; g.lineWidth = lw * 1.6;
        g.strokeRect(j * cw - lw * 0.8, i * ch - lw * 0.8, cw + lw * 1.6, ch + lw * 1.6);
      }
    }
    c.setAttribute("aria-label", M.tileLabel(data, f, what, k));
  }
  const drawTiles = () => tiles.forEach(drawTile);

  // ---------------------------------------------------------------------------------------- the ladder
  function ladderGeom() {
    const w = Math.max(200, Math.round(ladder.getBoundingClientRect().width || 240));
    // beside the digits, the ladder runs their height; under them, a phone's
    const body = root.querySelector(".kc-body"), side = getComputedStyle(body).gridTemplateColumns.split(" ").length > 1;
    const mainH = root.querySelector(".kc-main").getBoundingClientRect().height;
    return { w, h: side ? Math.max(320, Math.round(mainH - 46)) : 290, ax: 34, l: 44, r: 80, lx: 112 };
  }
  function drawLadder() {
    const G = ladderGeom(), f = F[st.fi], P = M.ladderLayout(f, G.h);
    ladder.setAttribute("viewBox", `0 0 ${G.w} ${G.h}`);
    ladder.style.height = `${G.h}px`;
    const s = [];
    for (const t of M.TICKS) {
      const yy = f1(P.y(M.ladderAt(t)));
      s.push(`<path class="tk" d="M${G.ax} ${yy}H${G.l - 3}"/><text class="tkl" x="${G.ax - 4}" y="${yy}" dy="0.32em">${t}</text>`);
    }
    for (const d of [0.002, 0.003, 0.005, 0.02, 0.03, 0.05, 0.2, 0.3, 0.5]) { const yy = f1(P.y(M.ladderAt(d))); s.push(`<path class="tk2" d="M${G.ax + 4} ${yy}H${G.l - 3}"/>`); }
    s.push(`<path class="rail" d="M${G.l} 8V${G.h - 8}M${G.r} 8V${G.h - 8}"/>`);
    P.rs.forEach((r, k) => {
      const ry = f1(P.ys[k]), ly = f1(P.ly[k]), cls = r.key === "model" ? "rg-model" : r.fair ? "rg-base" : "rg-off";
      s.push(`<g class="${cls}">`);
      s.push(r.key === "model" ? `<path class="rung" d="M${G.l - 6} ${ry}H${G.r + 6}"/>` : `<path class="rung" d="M${G.l} ${ry}H${G.r}"/>`);
      // the leader runs from the rung's end to its mark, which heads the label
      const mx = G.lx - 12, my = +ly - 4;
      s.push(`<path class="lead" d="M${G.r + 3} ${ry}C${G.r + 14} ${ry} ${mx - 16} ${f1(my)} ${mx - 7} ${f1(my)}"/>`);
      if (r.mark === "solid") s.push(`<rect class="mk" x="${mx - 5}" y="${f1(my - 5)}" width="10" height="10"/>`);
      else if (r.mark === "diamond") s.push(`<path class="mk" d="M${mx} ${f1(my - 5.5)}L${mx + 5.5} ${f1(my)}L${mx} ${f1(my + 5.5)}L${mx - 5.5} ${f1(my)}Z"/>`);
      else if (r.mark === "square") s.push(`<rect class="mk" x="${mx - 4.5}" y="${f1(my - 4.5)}" width="9" height="9"/>`);
      else s.push(`<path class="mk" d="M${mx} ${f1(my - 5.5)}L${mx + 5.5} ${f1(my + 4.5)}L${mx - 5.5} ${f1(my + 4.5)}Z"/>`);
      s.push(`<text class="lab" x="${G.lx}" y="${ly}" dy="-0.15em">${esc(r.name)}</text>`);
      s.push(`<text class="val" x="${G.lx}" y="${ly}" dy="1.05em">${r.text}</text>`);
      if (r.note) s.push(`<text class="off" x="${G.lx}" y="${ly}" dy="2.25em">${esc(r.note)}</text>`);
      s.push(`</g>`);
    });
    ladder.innerHTML = s.join("");
    ladder.setAttribute("aria-label", M.ladderLabel(f));
  }

  // ---------------------------------------------------------------------------------------- render
  function render(fresh) {
    const f = F[st.fi];
    $$(".kc-case button").forEach((b, i) => { const on = i === st.fi; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; });
    drawKernel();
    data.examples.forEach((e, k) => {
      const r = M.digitRow(data, f, k), row = root.querySelector(`.kc-tr[data-k="${k}"]`);
      row.querySelector(".kc-dm").textContent = `MSE ${r.text}`;
      row.setAttribute("aria-label", r.words);
    });
    drawTiles();
    // a new filter's tiles ink in; the ladder is replaced whole, its rungs and labels at their own places
    if (fresh && !reduced.matches) for (const c of tiles) if (c.dataset.w !== "input") { c.classList.remove("is-new"); void c.offsetWidth; c.classList.add("is-new"); }
    drawLadder();
    say.textContent = M.say(data, f);
    lensLine.textContent = st.lens ? M.lens(f, st.lens.i, st.lens.j).text : M.LENS_HINT;
  }

  // ---------------------------------------------------------------------------------------- motion
  let loop = 0, last = 0;
  const wake = () => { if (!loop) loop = requestAnimationFrame(frame); };
  function frame(now) {
    loop = 0;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
    last = now;
    if (!st.visible || document.hidden || !st.auto) { last = 0; return; }
    // the tour waits while a pointer or focus is on the plate
    if (!held()) {
      st.clock += dt;
      const i = M.tourIndex(st.clock, F.length, st.start);
      if (i !== st.fi) { st.fi = i; render(true); }
    } else last = 0;
    loop = requestAnimationFrame(frame);
  }
  function setAuto(on, forced = false) {
    st.auto = on && !reduced.matches;
    st.forced = st.auto && forced;
    play.hidden = reduced.matches; $(".kc-still").hidden = !reduced.matches;
    play.textContent = st.auto ? "Pause" : "Play";
    play.setAttribute("aria-pressed", String(st.auto));
    play.setAttribute("aria-label", st.auto ? "Pause the tour of the seven filters" : "Play the tour of the seven filters");
    if (st.auto) { st.clock = 0; st.start = st.fi; last = 0; wake(); }
  }
  function touch() { st.touched = true; if (st.auto) setAuto(false); }
  // the tour waits while a pointer or focus is on the plate, unless the reader asked for it with Play
  const hold = { pointer: false, focus: false }, held = () => !st.forced && (hold.pointer || hold.focus);
  fig.addEventListener("pointerenter", () => { hold.pointer = true; });
  fig.addEventListener("pointerleave", () => { hold.pointer = false; wake(); });
  fig.addEventListener("focusin", () => { hold.focus = true; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { hold.focus = false; wake(); } });

  // ---------------------------------------------------------------------------------------- input
  const cases = $$(".kc-case button");
  cases.forEach((b, k) => {
    b.addEventListener("click", () => { touch(); if (st.fi !== k) { st.fi = k; render(true); announce(M.short(F[k])); } });
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      let to = null;
      if (d) to = (k + d + cases.length) % cases.length; else if (e.key === "Home") to = 0; else if (e.key === "End") to = cases.length - 1;
      if (to === null) return;
      e.preventDefault(); cases[to].focus(); cases[to].click();
    });
  });
  play.addEventListener("click", () => { st.touched = true; setAuto(!st.auto, true); });
  function setLens(i, j, k) {
    if (st.lens && st.lens.i === i && st.lens.j === j && st.lens.k === k) return false;
    st.lens = { i, j, k }; drawTiles(); lensLine.textContent = M.lens(F[st.fi], i, j).text;
    return true;
  }
  function lensAt(c, e) {
    const r = c.getBoundingClientRect(), [i, j] = M.cellAt((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
    setLens(i, j, +c.dataset.k);
  }
  let dragging = false;
  for (const c of tiles) {
    c.addEventListener("pointerdown", (e) => { touch(); dragging = true; lensAt(c, e); });
    c.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse" || dragging) { touch(); lensAt(c, e); } });
  }
  for (const ev of ["pointerup", "pointercancel"]) trip.addEventListener(ev, () => { dragging = false; });
  trip.addEventListener("pointerleave", (e) => { dragging = false; if (e.pointerType === "mouse" && st.lens) { st.lens = null; drawTiles(); lensLine.textContent = M.LENS_HINT; } });
  let lensTimer = 0;
  // the keyboard lens: arrows move it by a pixel, Page Up and Page Down change the digit, Escape clears it
  trip.addEventListener("keydown", (e) => {
    if (e.target !== trip) return;
    const L = st.lens || { i: 13, j: 13, k: 0 };
    const mv = { ArrowUp: [-1, 0, 0], ArrowDown: [1, 0, 0], ArrowLeft: [0, -1, 0], ArrowRight: [0, 1, 0], PageUp: [0, 0, -1], PageDown: [0, 0, 1] }[e.key];
    if (e.key === "Escape") { if (st.lens) { st.lens = null; drawTiles(); lensLine.textContent = M.LENS_HINT; e.preventDefault(); } return; }
    if (!mv) return;
    e.preventDefault(); touch();
    const i = Math.max(0, Math.min(27, L.i + (st.lens ? mv[0] : 0))), j = Math.max(0, Math.min(27, L.j + (st.lens ? mv[1] : 0))), k = Math.max(0, Math.min(K - 1, L.k + mv[2]));
    setLens(i, j, k);
    // one short result once the keys rest: where the lens is and what the filter does there
    clearTimeout(lensTimer); lensTimer = setTimeout(() => { if (st.lens) announce(M.lensShort(data, F[st.fi], st.lens.k, st.lens.i, st.lens.j)); }, 450);
  });

  // ---------------------------------------------------------------------------------------- lifecycle
  readInks(); sizeTiles(); render(false); setAuto(st.auto);
  let lastW = 0;
  new ResizeObserver(() => { const w = Math.round(root.getBoundingClientRect().width); if (w !== lastW) { lastW = w; sizeTiles(); drawTiles(); drawLadder(); } }).observe(root);
  const recolor = () => { readInks(); drawTiles(); drawLadder(); };
  new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  darkQuery.addEventListener("change", recolor);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => { setAuto(false); for (const c of tiles) c.classList.remove("is-new"); });

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".kc-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
