// The bottleneck-scale plate (chapter III): the skip-free UNet's narrowest layer drawn to scale against
// the 32 x 32 input image, one cell per value at the size of one pixel, so the 2-value and 16-value
// layers are slivers and the 4,096-value layer (64 maps of 8 x 8) is a square with room for the image
// four times over. A slider on a ruler of powers of two sets the width and snaps to the three widths
// the study ran; every other width is drawn but marked "not run", with no errors. Beside the drawing,
// the clean test error; below it, the copy tests as a ladder on a log scale, each rung's input shown as a
// small 32 x 32 bitmap (a 4 set in type, or three rectangles: an illustration, not a study image), with
// the run's seed mean and range and the autoencoder's error. Left alone, it tours the three widths one
// whole width at a time; it holds while a pointer or the keyboard focus is on the plate.
//
// Every frame is drawn from one slider position through the model's frame(), so the drawing, its labels,
// and the scores always name the same width. The drawing is a 2D canvas redrawn from the page's inks
// whenever the printing changes. Every number, label, and sentence comes from bottleneck-scale-model.js,
// which the check script tests.
const VQ = new URL(import.meta.url).search; // the page's version, passed on so a browser never mixes versions
const M = await import(new URL(`./bottleneck-scale-model.js${VQ}`, import.meta.url).href);

const KIND = M.KIND;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const dark = matchMedia("(prefers-color-scheme: dark)");

const link = document.createElement("link");
link.rel = "stylesheet";
link.href = new URL(`./${KIND}.css${VQ}`, import.meta.url).href;
document.head.append(link);

for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) mount(fig).catch(() => fail(fig, "The live plate could not load its data."));
function fail(fig, text) {
  const root = fig.querySelector(".demo-root");
  if (root) { root.textContent = ""; const p = document.createElement("p"); p.className = "bs-fail"; p.textContent = text; root.append(p); }
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const pct = (x) => `${(100 * x).toFixed(3)}%`;

// ------------------------------------------------------------------------------------------ the bitmaps
/** A 32 x 32 bitmap (values 0 to 1) of the test's input: a 4 set in the display face, transformed as the
 *  study transforms its digits (rotated 90 degrees counterclockwise, flipped, shifted 6 pixels down and
 *  right, inverted), or the model's three rectangles. */
function bitmap(test, side, family) {
  const cv = document.createElement("canvas");
  cv.width = cv.height = side;
  const g = cv.getContext("2d", { willReadFrequently: true });
  if (!g) return new Float32Array(side * side);
  g.fillStyle = "#000"; g.fillRect(0, 0, side, side);
  g.fillStyle = "#fff";
  if (test === "rect") for (const [r, c, h, w] of M.RECTS) g.fillRect(c, r, w, h);
  else {
    g.save();
    g.translate(side / 2, side / 2);
    if (test === "shift") g.translate(6, 6);
    if (test === "rot") g.rotate(-Math.PI / 2);
    if (test === "flip") g.scale(-1, 1);
    g.font = `800 ${Math.round(side * 0.8)}px ${family}`;
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText("4", 0, side * 0.04);
    g.restore();
  }
  const px = g.getImageData(0, 0, side, side).data, out = new Float32Array(side * side);
  for (let i = 0; i < out.length; i++) out[i] = px[4 * i] / 255;
  if (test === "inv") for (let i = 0; i < out.length; i++) out[i] = 1 - out[i];
  return out;
}

// ------------------------------------------------------------------------------------------ the plate
async function mount(fig) {
  const root = fig.querySelector(".demo-root");
  const res = await fetch(fig.dataset.src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { fail(fig, "This plate has no values to show."); return; }
  const side = data.image.side, testIds = data.tests.map((t) => t.id), T = M.text(data);
  const kRuns = M.runKs(data), start = kRuns[kRuns.length - 1];
  const st = { k: start, test: M.DEFAULT_TEST, auto: !reduced.matches, clock: M.tourClockAt(start), visible: false, hold: { pointer: false, focus: false, play: false }, shown: null };
  const ticks = Array.from({ length: M.K_MAX + 1 }, (_, k) => k), imgK = M.kOf(data.image.pixels);

  root.innerHTML = `
<div class="bs">
  <div class="bs-gauge">
    <label class="bs-kicker" for="bs-range-${fig.id}">${esc(T.slider)}</label>
    <div class="bs-track">
      <div class="bs-ruler" aria-hidden="true">${ticks.map((k) => {
        const run = kRuns.includes(k), img = k === imgK;
        return `<span class="bs-tick${run ? " is-run" : ""}${img ? " is-img" : ""}" style="--k:${k}"><i></i>${run ? `<b>${M.comma(M.widthOf(k))}</b>` : img ? `<em><span class="bs-num">${M.comma(M.widthOf(k))}</span>, the image's size</em>` : `<small>${M.comma(M.widthOf(k))}</small>`}</span>`;
      }).join("")}</div>
      <input id="bs-range-${fig.id}" class="bs-range" type="range" min="0" max="${M.K_MAX}" step="1" value="${start}" aria-describedby="bs-runs-${fig.id}">
    </div>
    <p class="bs-runs" id="bs-runs-${fig.id}">${esc(T.runs)}</p>
  </div>
  <div class="bs-main">
    <div class="bs-draw"><canvas class="bs-canvas" role="img"></canvas></div>
    <div class="bs-read">
      <p class="bs-kicker">${esc(T.layerHead)}</p>
      <p class="bs-w"><span class="bs-wn"></span> <span class="bs-wu"></span></p>
      <p class="bs-status"></p>
      <p class="bs-ratio"><b></b> <span></span></p>
      <div class="bs-clean">
        <p class="bs-kicker">${esc(T.cleanHead)}</p>
        <p class="bs-cv"></p>
        <p class="bs-cr"></p>
        <p class="bs-ae"><i class="bs-key-ae" aria-hidden="true"></i>${esc(T.aeLine)} <span>${M.fmtClean(data.reference.clean)}</span></p>
      </div>
    </div>
  </div>
  <div class="bs-ladder">
    <div class="bs-lhead">
      <p class="bs-kicker">${esc(T.copyHead)}</p>
      <p class="bs-inputs">${esc(T.copyInputs)}</p>
      <p class="bs-legend"><span><i class="bs-key-run" aria-hidden="true"></i>${esc(T.legendRun)}</span><span><i class="bs-key-ae" aria-hidden="true"></i>${esc(T.legendAe)}</span><span><i class="bs-key-line" aria-hidden="true"></i>${esc(T.legendLine)}</span></p>
    </div>
    <div class="bs-axis" aria-hidden="true"><span></span><span class="bs-axis-scale">${M.axisTicks().filter((t) => t.major).map((t) => `<b style="left:${pct(t.x)}">${t.label}</b>`).join("")}</span><span></span></div>
    <div class="bs-rungs" role="radiogroup" aria-label="Copy tests; pick one to show its input in the drawing">
      ${testIds.map((id) => `
      <div class="bs-rung" role="radio" data-id="${id}" aria-checked="false" tabindex="-1">
        <canvas class="bs-pict" width="${side}" height="${side}" aria-hidden="true"></canvas>
        <span class="bs-rl">${esc(M.TESTS[id].label)}</span>
        <span class="bs-rt" aria-hidden="true">
          ${M.axisTicks().map((t) => `<i class="${t.major ? "bs-gm" : "bs-gn"}" style="left:${pct(t.x)}"></i>`).join("")}
          <i class="bs-ref" style="left:${pct(M.xOf(data.reference.copy.digits))}"></i>
          <i class="bs-bar"></i><i class="bs-mae" style="left:${pct(M.rung(data, M.widthOf(start), id).aeX)}"></i><i class="bs-mrun"></i>
        </span>
        <span class="bs-rv"><b></b><small></small></span>
      </div>`).join("")}
    </div>
  </div>
  <p class="bs-say"></p>
  <p class="bs-live vh" aria-live="polite"></p>
  <div class="bs-foot">
    <button type="button" class="bs-play" aria-pressed="false"></button>
    <p class="bs-note">${esc(T.note)}</p>
  </div>
  <p class="bs-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const range = $(".bs-range"), canvas = $(".bs-canvas"), draw = $(".bs-draw"), say = $(".bs-say"), live = $(".bs-live"), play = $(".bs-play");
  const rungs = $$(".bs-rung");
  if (!canvas.getContext("2d")) { fail(fig, "This browser could not draw the plate."); return; }

  // ---------------------------------------------------------------------------------------- inks
  const probe = document.createElement("span");
  probe.style.cssText = "position:absolute;width:0;height:0;overflow:hidden;visibility:hidden";
  root.append(probe);
  let ink = {};
  const rgb = (v) => { probe.style.color = ""; probe.style.color = v; return getComputedStyle(probe).color.match(/[\d.]+/g).map(Number).slice(0, 3); };
  const css = (a) => `rgb(${a.map((v) => Math.round(v)).join(",")})`;
  const mix = (a, b, t) => a.map((v, i) => v * t + b[i] * (1 - t));
  function readInks() {
    const cs = getComputedStyle(root);
    ink = {
      accent: rgb("var(--accent-ink)"), stage: rgb("var(--paper-2)"), ink: rgb("var(--ink)"), ink2: rgb("var(--ink-2)"), ink3: rgb("var(--ink-3)"),
      rule: rgb("var(--rule-2)"), black: rgb("var(--n10)"), white: rgb("var(--n1)"), grid: rgb("var(--n8)"),
      type: cs.getPropertyValue("--type").trim() || "monospace", serif: cs.getPropertyValue("--serif").trim() || "serif", fat: cs.getPropertyValue("--fat").trim() || "sans-serif",
    };
  }

  // ---------------------------------------------------------------------------------------- bitmaps
  const maps = {};
  function makeMaps() { for (const id of testIds) maps[id] = bitmap(id, side, ink.fat); }
  function paintPicts() {
    for (const r of rungs) {
      const g = r.querySelector("canvas").getContext("2d");
      if (!g) continue;
      const im = g.createImageData(side, side), b = maps[r.dataset.id];
      for (let i = 0; i < b.length; i++) { const c = mix(ink.white, ink.black, b[i]); im.data.set([c[0], c[1], c[2], 255], 4 * i); }
      g.putImageData(im, 0, 0);
    }
  }

  // ---------------------------------------------------------------------------------------- the drawing
  let geo = null;
  function layout() {
    const W = Math.max(240, draw.clientWidth), gap = W < 420 ? 30 : 52;
    let c = Math.min(4, (W - gap - 8) / (3 * side));
    c = Math.max(1.5, Math.floor(c * 4) / 4);
    const top = 26, H = Math.round(top + 2 * side * c + 50), dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    const x0 = Math.round((W - (3 * side * c + gap)) / 2);
    geo = { W, H, c, dpr, cy: top + side * c, xi: x0, xl: x0 + side * c + gap };
  }
  function paint() {
    if (!geo) return;
    const { W, H, c, dpr, cy, xi, xl } = geo, g = canvas.getContext("2d");
    const f = M.frame(data, st.k, st.test), run = f.scores, shape = M.layerShape(f.cells);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const ih = side * c, iy = cy - ih / 2, lh = shape.rows * c, ly = cy - lh / 2;
    // the funnel: the down path from the image's right edge to the layer's left edge
    g.strokeStyle = css(ink.ink3); g.lineWidth = 1; g.beginPath();
    g.moveTo(xi + ih + 0.5, iy + 0.5); g.lineTo(xl - 0.5, ly + 0.5);
    g.moveTo(xi + ih + 0.5, iy + ih - 0.5); g.lineTo(xl - 0.5, ly + Math.max(lh, c) - 0.5);
    g.stroke();
    // the image: a 32 x 32 bitmap of the chosen test's input
    const b = maps[st.test], inset = c >= 3 ? 0.5 : 0.35;
    g.fillStyle = css(ink.grid); g.fillRect(xi, iy, ih, ih);
    for (let i = 0; i < side * side; i++) {
      g.fillStyle = css(mix(ink.white, ink.black, b[i]));
      g.fillRect(xi + (i % side) * c + inset / 2, iy + Math.floor(i / side) * c + inset / 2, c - inset, c - inset);
    }
    g.strokeStyle = css(ink.rule); g.strokeRect(xi - 0.5, iy - 0.5, ih + 1, ih + 1);
    // the layer: one cell per value, in tints of the chapter's ink
    g.fillStyle = css(mix(ink.accent, ink.stage, run ? 0.5 : 0.22));
    const li = c >= 3 ? 0.6 : 0.4;
    for (let i = 0; i < shape.n; i++) { const [col, row] = M.cellOf(i); g.fillRect(xl + col * c + li / 2, ly + row * c + li / 2, c - li, c - li); }
    const runRow = M.runAt(data, f.width);
    if (runRow && runRow.maps) {
      g.strokeStyle = css(mix(ink.accent, ink.stage, 0.85)); g.lineWidth = 1; g.beginPath();
      for (let q = runRow.maps.side; q < M.ROW; q += runRow.maps.side) { g.moveTo(xl + q * c, ly); g.lineTo(xl + q * c, ly + lh); g.moveTo(xl, ly + q * c); g.lineTo(xl + M.ROW * c, ly + q * c); }
      g.stroke();
    }
    g.strokeStyle = css(run ? ink.accent : mix(ink.accent, ink.stage, 0.55)); g.lineWidth = 1.5; g.beginPath();
    if (shape.rows === 1) g.rect(xl, ly, shape.n * c, c);
    else {
      const full = shape.rows - (shape.last < M.ROW ? 1 : 0), yb = ly + full * c;
      g.moveTo(xl, ly); g.lineTo(xl + shape.cols * c, ly); g.lineTo(xl + shape.cols * c, yb);
      if (shape.last < M.ROW) { g.lineTo(xl + shape.last * c, yb); g.lineTo(xl + shape.last * c, yb + c); g.lineTo(xl, yb + c); } else g.lineTo(xl, yb);
      g.closePath();
    }
    g.stroke();
    // one image's worth of values, outlined and counted
    const outl = M.imageOutlines(f.cells, side);
    g.setLineDash([4, 3]); g.strokeStyle = css(ink.ink); g.lineWidth = 1; g.textAlign = "left"; g.textBaseline = "top";
    g.font = `italic 400 ${c >= 3 ? 12 : 11}px ${ink.serif}`;
    outl.forEach(([cx0, cy0, cw, ch], j) => {
      g.strokeRect(xl + cx0 * c + 0.5, ly + cy0 * c + 0.5, cw * c - 1, ch * c - 1);
      g.fillStyle = css(ink.ink); g.fillText(M.outlineLabel(side), xl + cx0 * c + 4, ly + cy0 * c + 3);
    });
    g.setLineDash([]);
    // labels over the two shapes, in the reading face
    g.fillStyle = css(ink.ink2); g.font = `italic 400 12px ${ink.serif}`; g.textBaseline = "alphabetic"; g.textAlign = "left";
    g.fillText("input image", xi, iy - 8);
    g.fillText("narrowest layer", xl, Math.max(12, ly - 8));
    // a dimension line under each shape, then its count (a number) and its form (words)
    const dim = (x0, x1, y0, lab, formInk) => {
      const y = Math.round(y0 + 9) + 0.5;
      g.strokeStyle = css(ink.ink); g.lineWidth = 1; g.beginPath();
      g.moveTo(x0, y); g.lineTo(x1, y);
      for (const x of [x0 + 0.5, x1 - 0.5]) { g.moveTo(x, y - 4); g.lineTo(x, y + 4); }
      g.stroke();
      g.font = `700 12px ${ink.type}`; g.fillStyle = css(ink.ink); g.fillText(lab.count, x0, y + 17);
      if (lab.form) { g.font = `italic 400 12px ${ink.serif}`; g.fillStyle = css(formInk); g.fillText(lab.form, x0, y + 32); }
    };
    dim(xi, xi + ih, iy + ih, M.imageLabel(data), ink.ink2);
    dim(xl, xl + Math.max(c, shape.cols * c), ly + Math.max(lh, c), f.layer, run ? ink.ink2 : ink.ink);
    canvas.setAttribute("aria-label", f.drawing);
  }

  // ---------------------------------------------------------------------------------------- the readout
  function render() {
    const w = M.widthOf(st.k), r = M.readout(data, w);
    if (st.k !== st.shown) {
      const wasRun = st.shown !== null && kRuns.includes(st.shown);
      st.shown = st.k;
      root.querySelector(".bs").dataset.run = String(r.run);
      const wn = $(".bs-wn");
      wn.textContent = r.width;
      if (r.run && !wasRun && !reduced.matches) { wn.classList.remove("is-inking"); void wn.offsetWidth; wn.classList.add("is-inking"); }
      $(".bs-wu").textContent = r.unit;
      $(".bs-status").textContent = r.status;
      $(".bs-ratio b").textContent = r.ratioBig;
      $(".bs-ratio span").textContent = r.ratioRest;
      $(".bs-cv").textContent = r.clean;
      $(".bs-cr").textContent = r.cleanRange;
      range.value = String(st.k);
      range.setAttribute("aria-valuetext", M.valueText(data, w));
      for (const el of rungs) {
        const id = el.dataset.id, q = M.rung(data, w, id), mk = M.rungMarks(data, w, id), t = el.querySelector(".bs-rt");
        // at a width the study did not run, the run's marks go at once, with no old position kept
        el.dataset.run = String(mk.visible);
        for (const v of ["--x", "--x0", "--x1"]) t.style.removeProperty(v);
        if (mk.visible) { t.style.setProperty("--x", pct(mk.x)); t.style.setProperty("--x0", pct(mk.x0)); t.style.setProperty("--x1", pct(mk.x1)); }
        el.querySelector(".bs-rv b").textContent = q.run ? q.value : "not run";
        el.querySelector(".bs-rv small").textContent = `AE ${q.ae}`;
        el.setAttribute("aria-label", M.rungLabel(data, w, id));
      }
      say.textContent = M.say(data, w);
    }
    for (const el of rungs) { const on = el.dataset.id === st.test; el.setAttribute("aria-checked", String(on)); el.tabIndex = on ? 0 : -1; }
    play.disabled = reduced.matches;
    play.textContent = reduced.matches ? "Tour off: reduced motion" : st.auto ? "Pause the tour" : "Play the tour";
    play.setAttribute("aria-pressed", String(st.auto));
    paint();
  }
  /** One short line for a screen reader, for a change the reader made. */
  const announce = (what) => { live.textContent = M.short(data, M.widthOf(st.k), st.test, what); };

  // ---------------------------------------------------------------------------------------- motion
  let loop = 0, last = 0;
  const wake = () => { if (!loop) loop = requestAnimationFrame(frame); };
  function frame(now) {
    loop = 0;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
    last = now;
    if (!st.auto || !st.visible || document.hidden) { last = 0; return; }
    if (!M.heldBy(st.hold)) {
      st.clock += dt;
      const k = M.tourAt(st.clock).k;
      if (k !== st.k) { st.k = k; render(); }
    }
    loop = requestAnimationFrame(frame);
  }
  function setAuto(on) {
    st.auto = on && !reduced.matches;
    if (st.auto) st.clock = M.tourClockAt(kRuns.includes(st.k) ? st.k : M.snapK(data, st.k));
    render(); wake();
  }
  const touch = () => { if (st.auto) st.auto = false; };
  const goK = (k, quiet) => { touch(); st.k = k; render(); if (!quiet) announce("width"); };

  // ---------------------------------------------------------------------------------------- input
  range.addEventListener("keydown", (e) => {
    const d = { ArrowRight: 1, ArrowUp: 1, PageUp: 1, ArrowLeft: -1, ArrowDown: -1, PageDown: -1 }[e.key];
    let k = null;
    if (d) k = M.stepK(data, st.k, d);
    else if (e.key === "Home") k = kRuns[0];
    else if (e.key === "End") k = kRuns[kRuns.length - 1];
    if (k === null) return;
    e.preventDefault(); goK(k);
  });
  // dragging shows each width it crosses, quietly; letting go snaps to a run width and says it once
  range.addEventListener("input", () => goK(Number(range.value), true));
  range.addEventListener("change", () => goK(M.snapK(data, Number(range.value))));
  const pick = (id) => { touch(); st.test = id; render(); announce("test"); };
  rungs.forEach((el, i) => {
    el.addEventListener("click", () => pick(el.dataset.id));
    el.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : e.key === "ArrowUp" || e.key === "ArrowLeft" ? -1 : 0;
      if (e.key === " " || e.key === "Enter") { e.preventDefault(); pick(el.dataset.id); return; }
      if (!d) return;
      e.preventDefault();
      const nb = rungs[(i + d + rungs.length) % rungs.length]; pick(nb.dataset.id); nb.focus();
    });
  });
  play.addEventListener("click", () => { st.hold.play = !st.auto; setAuto(!st.auto); });
  // the tour holds while a pointer or the keyboard focus is on the plate
  // (pressing Play lets it run until the reader moves on to anything else in the plate)
  fig.addEventListener("pointerenter", () => { st.hold.pointer = true; st.hold.play = false; });
  fig.addEventListener("pointerleave", () => { st.hold.pointer = false; wake(); });
  fig.addEventListener("focusin", (e) => { st.hold.focus = true; if (e.target !== play) st.hold.play = false; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { st.hold.focus = false; wake(); } });

  // ---------------------------------------------------------------------------------------- lifecycle
  readInks();
  makeMaps(); paintPicts();
  layout(); render();
  const fam = ink.fat.split(",")[0].trim();
  document.fonts.load(`800 26px ${fam}`).then(() => { makeMaps(); paintPicts(); paint(); }).catch(() => {});
  document.fonts.ready.then(() => paint());
  const reprint = () => { readInks(); paintPicts(); paint(); };
  new MutationObserver(reprint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", reprint);
  new ResizeObserver(() => { layout(); paint(); }).observe(draw);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-tour: stop where it is, a whole width, with nothing in flight
  reduced.addEventListener("change", () => { if (reduced.matches) { st.auto = false; st.k = kRuns.includes(st.k) ? st.k : M.snapK(data, st.k); } render(); });
  setAuto(st.auto);

  // the latest check run, quietly under the plate
  fetch(fig.dataset.src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".bs-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
