// The lr-drawdown plate (chapter I): Experiment 3's learning-rate schedules as ink drawdowns. Each strip
// is one schedule pulled across the epoch's 938 batches: the band's height is the rate each batch trains
// at (the dashed top edge is the constant starting rate), inked solid up to the batch under the finger
// and left as a tint beyond it, so the solid ink is the rate spent so far. The rule rising across each
// strip is that running sum, as a share of the constant rate's whole-epoch sum, with the constant rate's
// own sum as the dotted diagonal; it ends at the schedule's whole-epoch share. Below the drawdown, each
// run's measured test MSE, and the run's own figure of its test loss and logged rate.
//
// Every number and sentence comes from lr-drawdown-model.js, which tools/ga/lr-drawdown.check.mjs holds
// to the study's script, results, figures, and paper.
const KIND = "lr-drawdown";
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
    if (root) root.innerHTML = `<p class="ld-fail">${M.FAIL}</p>`;
    console.warn(`${KIND}:`, e);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const res = await fetch(src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { root.innerHTML = `<p class="ld-fail">${M.FAIL}</p>`; return; }
  const media = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;
  const N = data.batches;
  const rows = M.ORDER.map((k) => M.byId(data, k));
  const st = { b: reduced.matches ? N : 1, sel: "step", auto: !reduced.matches, clock: 0, sweeps: 0, touched: false, visible: false, panel: "loss" };

  root.innerHTML = `
<div class="ld">
  <div class="ld-top">
    <p class="ld-batch" aria-hidden="true"><span class="ld-k">Batch</span><b class="ld-b"></b><span class="ld-of">${esc(M.batchLine(data))}</span></p>
    <button type="button" class="ld-play" aria-pressed="false"></button>
  </div>
  <p class="ld-still" hidden>${esc(M.STILL)}</p>
  <div class="ld-card">
    <div class="ld-head" aria-hidden="true"><span>Schedule</span><span>Rate at this batch</span><span>Summed so far</span></div>
    ${rows.map((s) => `
    <div class="ld-row" data-s="${s.id}">
      <p class="ld-label"><b>${esc(M.NAME[s.id])}</b><span class="ld-set ld-long">${esc(M.setting(data, s))}</span><span class="ld-set ld-short" aria-hidden="true">${esc(M.settingShort(data, s))}</span><span class="vh">; ${esc(M.shareLine(data, s))}</span></p>
      <p class="ld-rate"><span class="vh">Rate at this batch: </span><span class="v"></span></p>
      <p class="ld-sum"><span class="vh">Summed so far: </span><span class="v"></span></p>
      <canvas class="ld-strip" aria-hidden="true"></canvas>
    </div>`).join("")}
    <canvas class="ld-axis" tabindex="0" role="slider" aria-label="Batch" aria-valuemin="1" aria-valuemax="${N}"></canvas>
    <p class="ld-key"><span><i class="sw sw-ink"></i>rate spent so far</span><span><i class="sw sw-tint"></i>still to spend</span><span><i class="sw sw-dash"></i>the constant rate</span><span><i class="sw sw-rule"></i>running sum, ending at its share of the constant rate's</span><span><i class="sw sw-dot"></i>the constant rate's running sum</span></p>
    <p class="ld-unit">${esc(M.unitLine(data))}</p>
  </div>
  <p class="ld-say" id="ld-say-${id}"></p>
  <p class="vh" aria-live="polite"></p>
  <section class="ld-measured" aria-labelledby="ld-mh-${id}">
    <h4 id="ld-mh-${id}"><i class="ld-solid" aria-hidden="true"></i>Measured: one run of each</h4>
    <div class="ld-runs" role="radiogroup" aria-label="Which run to read">
      ${rows.map((s) => { const m = M.measured(data, s); return `<button type="button" role="radio" data-s="${s.id}" aria-checked="false"><span>${esc(M.NAME[s.id])}</span><b>${m.mse}</b><small>${m.inside ? "inside" : "outside"} the range</small></button>`; }).join("")}
    </div>
    <p class="ld-msay"></p>
    <div class="ld-own">
      <div class="ld-tabs" role="radiogroup" aria-label="Which panel of the run's own figure">
        <button type="button" role="radio" data-p="loss" aria-checked="true">Test loss</button>
        <button type="button" role="radio" data-p="rate" aria-checked="false">Logged rate</button>
      </div>
      <div class="ld-crops">
        <figure class="ld-crop" data-p="loss"><div class="ld-win"><span class="ld-load"></span><img alt="" decoding="async"></div><figcaption></figcaption></figure>
        <figure class="ld-crop" data-p="rate"><div class="ld-win"><span class="ld-load"></span><img alt="" decoding="async"></div><figcaption></figcaption></figure>
      </div>
      <p class="ld-from"></p>
    </div>
  </section>
  <p class="ld-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const card = $(".ld-card"), say = $(".ld-say"), play = $(".ld-play"), live = $(".vh[aria-live]");
  const announce = (t) => { live.textContent = t; };
  const rowEls = Object.fromEntries($$(".ld-row").map((r) => [r.dataset.s, r]));
  const axis = $(".ld-axis");
  if (!axis.getContext || !axis.getContext("2d")) { root.innerHTML = `<p class="ld-fail">${M.FAIL}</p>`; return; }

  // ---------------------------------------------------------------------------------------- inks
  let ink = {};
  function readInks() {
    const cs = getComputedStyle(fig);
    const v = (n) => cs.getPropertyValue(n).trim();
    ink = { ink: v("--ink"), ink2: v("--ink-2"), ink3: v("--ink-3"), rule: v("--rule"), rule2: v("--rule-2"), paper: v("--paper-2"), accent: v("--accent-ink"), type: v("--type") || "monospace" };
    // the unspent ink: a light tint of the ink on the proof
    ink.tint = mix(ink.ink, ink.paper, 0.16);
  }
  function mix(a, b, t) {
    const p = (h) => { const c = document.createElement("canvas").getContext("2d"); c.fillStyle = h; const s = c.fillStyle; return s.startsWith("#") ? [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)) : s.match(/\d+/g).slice(0, 3).map(Number); };
    const x = p(a), y = p(b);
    return `rgb(${x.map((v, i) => Math.round(v * t + y[i] * (1 - t))).join(",")})`;
  }

  // ---------------------------------------------------------------------------------------- geometry
  let dpr = 1, W = 0, H = 0, GUT = 52;
  const strips = rows.map((s) => ({ s, cv: rowEls[s.id].querySelector("canvas"), band: null, rule: null, diag: null }));
  function size() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(card.querySelector(".ld-row").getBoundingClientRect().width);
    const narrow = w < 520;
    W = w; H = narrow ? 34 : 46; GUT = narrow ? 46 : 56;
    for (const t of strips) {
      t.cv.width = Math.round(W * dpr); t.cv.height = Math.round(H * dpr);
      t.cv.style.width = W + "px"; t.cv.style.height = H + "px";
      t.band = t.rule = t.diag = null;
    }
    axis.width = Math.round(W * dpr); axis.height = Math.round(22 * dpr);
    axis.style.width = W + "px"; axis.style.height = "22px";
  }
  const PW = () => W - GUT;                      // the drawdown's width; the gutter holds the share
  const TOP = 3, BOT = () => H - 1.5;            // rate 1 at TOP, rate 0 at BOT
  const X = (k) => M.stripX(k, N, PW());         // the left edge of batch k + 1 (k = 0 .. N)
  const Y = (v) => M.stripY(v, TOP, BOT());
  function paths(t) {
    if (t.band) return;
    const { f, cum } = M.series(data, t.s);
    const band = new Path2D();
    band.moveTo(0, Y(0));
    for (let i = 0; i < N; i++) { band.lineTo(X(i), Y(f[i])); band.lineTo(X(i + 1), Y(f[i])); }
    band.lineTo(X(N), Y(0)); band.closePath();
    const rule = new Path2D();
    rule.moveTo(0, Y(0));
    for (let k = 1; k <= N; k++) rule.lineTo(X(k), Y(cum[k] / N));
    const diag = new Path2D();
    diag.moveTo(0, Y(0)); diag.lineTo(X(N), Y(1));
    Object.assign(t, { band, rule, diag });
  }

  // ---------------------------------------------------------------------------------------- drawing
  function drawStrip(t) {
    const c = t.cv.getContext("2d"), b = st.b;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    paths(t);
    const { cum, total } = M.series(data, t.s);
    // the unspent ink, then the spent ink up to the batch under the finger
    c.fillStyle = ink.tint; c.fill(t.band);
    c.save(); c.beginPath(); c.rect(0, 0, X(b), H); c.clip();
    c.fillStyle = ink.ink; c.fill(t.band); c.restore();
    // the constant rate's level and the baseline
    c.lineWidth = 1; c.strokeStyle = ink.rule2; c.setLineDash([3, 3]);
    c.beginPath(); c.moveTo(0, TOP + 0.5); c.lineTo(PW(), TOP + 0.5); c.stroke();
    c.setLineDash([]); c.strokeStyle = ink.ink3;
    c.beginPath(); c.moveTo(0, BOT() + 0.5); c.lineTo(PW(), BOT() + 0.5); c.stroke();
    // the constant rate's running sum, dotted, then the schedule's, with a paper halo so it reads on the ink
    if (t.s.id !== "none") { c.strokeStyle = ink.ink3; c.setLineDash([1, 3]); c.lineWidth = 1; c.stroke(t.diag); c.setLineDash([]); }
    c.lineJoin = "round"; c.lineCap = "round";
    c.strokeStyle = ink.paper; c.lineWidth = 4; c.stroke(t.rule);
    c.strokeStyle = ink.ink; c.lineWidth = 1.6; c.stroke(t.rule);
    // the share it ends at, in the gutter
    const ye = Y(total / N);
    c.fillStyle = ink.ink; c.beginPath(); c.arc(X(N), ye, 2.4, 0, 2 * Math.PI); c.fill();
    c.font = `600 ${W < 520 ? 10.5 : 11.5}px ${ink.type}`; c.textBaseline = "middle"; c.textAlign = "left";
    c.fillText(`${M.read(data, t.s, N).shareText}%`, X(N) + 6, Math.max(8, Math.min(H - 7, ye)));
    // the finger: the blade's edge, and the point on the rule
    const xb = X(b);
    c.strokeStyle = ink.accent; c.lineWidth = 2;
    c.beginPath(); c.moveTo(xb, 0); c.lineTo(xb, H); c.stroke();
    c.fillStyle = ink.accent; c.strokeStyle = ink.paper; c.lineWidth = 2;
    c.beginPath(); c.arc(xb, Y(cum[b] / N), 3.6, 0, 2 * Math.PI); c.stroke(); c.fill();
  }
  function drawAxis() {
    const c = axis.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, 22);
    c.strokeStyle = ink.ink3; c.fillStyle = ink.ink2; c.lineWidth = 1;
    c.font = `500 ${W < 520 ? 10 : 11}px ${ink.type}`; c.textBaseline = "top";
    const ticks = [1, 200, 400, 600, 800, N];
    for (const k of ticks) {
      const x = Math.round(X(k - 0.5)) + 0.5;
      c.beginPath(); c.moveTo(x, 0); c.lineTo(x, 4); c.stroke();
      c.textAlign = k === 1 ? "left" : k === N ? "right" : "center";
      c.fillText(String(k), k === 1 ? 0 : k === N ? X(N) : x, 7);
    }
    // the finger's batch on the axis
    const xb = X(st.b - 0.5);
    c.fillStyle = ink.accent;
    c.beginPath(); c.moveTo(xb, 0); c.lineTo(xb - 4, 5); c.lineTo(xb + 4, 5); c.closePath(); c.fill();
    c.textAlign = "left"; c.fillStyle = ink.ink2;
    if (W >= 420) c.fillText("batch", X(N) + 6, 7);
  }
  function draw() { for (const t of strips) drawStrip(t); drawAxis(); }

  // ---------------------------------------------------------------------------------------- readouts
  // while the plate sweeps on its own, the sentence changes at a readable beat; it names its own batch
  let lastSay = "", lastSayAt = -Infinity;
  function flushSay() {
    const text = M.say(data, st.b);
    if (text !== lastSay) { say.textContent = text; lastSay = text; lastSayAt = performance.now(); }
  }
  function render() {
    const b = st.b;
    $(".ld-b").textContent = String(b);
    const sums = M.sumTexts(data, b);
    for (const s of rows) {
      const r = M.read(data, s, b), el = rowEls[s.id];
      el.querySelector(".ld-rate .v").textContent = r.rateText;
      el.querySelector(".ld-sum .v").textContent = sums[s.id];
      el.classList.toggle("is-sel", s.id === st.sel);
    }
    axis.setAttribute("aria-valuenow", String(b));
    axis.setAttribute("aria-valuetext", M.valueText(data, b));
    if (M.sayDue(st.auto && !held(), (performance.now() - lastSayAt) / 1000, b, N)) flushSay();
    draw();
  }
  function renderMeasured() {
    const s = M.byId(data, st.sel);
    for (const bt of $$(".ld-runs button")) { const on = bt.dataset.s === st.sel; bt.setAttribute("aria-checked", String(on)); bt.tabIndex = on ? 0 : -1; }
    for (const bt of $$(".ld-tabs button")) { const on = bt.dataset.p === st.panel; bt.setAttribute("aria-checked", String(on)); bt.tabIndex = on ? 0 : -1; }
    $(".ld-own").dataset.panel = st.panel;
    $(".ld-msay").textContent = M.sayMeasured(data, s);
    const F = s.figure;
    for (const cr of $$(".ld-crop")) {
      const box = F[cr.dataset.p], img = cr.querySelector("img"), win = cr.querySelector(".ld-win"), cs = M.cropStyle(F, box);
      win.style.aspectRatio = cs.aspect;
      img.style.width = `${cs.width}%`;
      img.style.left = `${cs.left}%`;
      img.style.top = `${cs.top}%`;
      cr.querySelector("figcaption").textContent = M.cropCaption(cr.dataset.p, s);
      const url = media(F.file);
      // until the new run's figure has loaded, the window says so, and says so if it fails
      const msg = cr.querySelector(".ld-load");
      if (img.dataset.src !== url) {
        img.dataset.src = url; msg.textContent = M.LOADING; msg.hidden = false; img.style.visibility = "hidden";
        img.onload = () => { if (img.dataset.src === url) { msg.hidden = true; img.style.visibility = ""; } };
        img.onerror = () => { if (img.dataset.src === url) msg.textContent = M.LOAD_FAILED; };
        img.src = media(M.panelImage(s));
      }
      img.alt = M.alt(s, cr.dataset.p);
    }
    $(".ld-from").textContent = M.credit(s);
    for (const s2 of rows) rowEls[s2.id].classList.toggle("is-sel", s2.id === st.sel);
  }

  // ---------------------------------------------------------------------------------------- motion
  let loop = 0, last = 0;
  const wake = () => { if (!loop) loop = requestAnimationFrame(frame); };
  function frame(now) {
    loop = 0;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
    last = now;
    if (!st.visible || document.hidden || !st.auto) { last = 0; return; }
    if (held()) { flushSay(); last = 0; loop = requestAnimationFrame(frame); return; }
    const before = Math.floor(st.clock / sweepLength());
    st.clock += dt;
    const after = Math.floor(st.clock / sweepLength());
    if (after !== before) { st.sweeps++; st.sel = M.SCHEDULES[st.sweeps % M.SCHEDULES.length]; renderMeasured(); }
    const b = M.sweep(st.clock, N);
    if (b !== st.b) { st.b = b; render(); }
    loop = requestAnimationFrame(frame);
  }
  const sweepLength = () => M.T.down + M.T.holdEnd + M.T.back + M.T.holdStart;
  function setAuto(on, forced = false) {
    st.auto = on && !reduced.matches;
    st.forced = st.auto && forced;
    play.hidden = reduced.matches; $(".ld-still").hidden = !reduced.matches;
    play.textContent = st.auto ? "Pause" : "Play";
    play.setAttribute("aria-pressed", String(st.auto));
    play.setAttribute("aria-label", st.auto ? "Pause the sweep across the epoch" : "Play the sweep across the epoch");
    if (st.auto) { st.clock = ((st.b - 1) / (N - 1)) * M.T.down; last = 0; wake(); }
    else flushSay();
  }
  function touch() { st.touched = true; if (st.auto) setAuto(false); }
  // the sweep waits while a pointer or focus is on the plate
  const hold = { pointer: false, focus: false }, held = () => !st.forced && (hold.pointer || hold.focus);
  fig.addEventListener("pointerenter", () => { hold.pointer = true; });
  fig.addEventListener("pointerleave", () => { hold.pointer = false; wake(); });
  fig.addEventListener("focusin", () => { hold.focus = true; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { hold.focus = false; wake(); } });
  function setBatch(b) { b = M.clampBatch(data, b); if (b !== st.b) { st.b = b; render(); } }

  // ---------------------------------------------------------------------------------------- input
  const batchAt = (e) => {
    const r = card.querySelector(".ld-strip").getBoundingClientRect();
    return 1 + Math.floor(((e.clientX - r.left) / PW()) * N);
  };
  let dragging = false;
  card.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    touch();
    dragging = true;
    const row = e.target.closest(".ld-row");
    if (row && row.dataset.s !== st.sel) { st.sel = row.dataset.s; renderMeasured(); }
    setBatch(batchAt(e));
    if (e.pointerType === "mouse") card.setPointerCapture(e.pointerId);
  });
  // a mouse reads the batch it rests on; a finger or pen, the batch it drags to
  card.addEventListener("pointermove", (e) => {
    if (e.pointerType === "mouse" && !e.target.closest(".ld-key")) { touch(); setBatch(batchAt(e)); }
    else if (dragging) setBatch(batchAt(e));
  });
  // one short announcement when a press or drag ends; a mouse resting on the strips announces nothing
  let keyTimer = 0;
  const quiet = () => clearTimeout(keyTimer);
  card.addEventListener("pointerup", () => { quiet(); if (dragging) announce(M.short(data, st.b)); dragging = false; });
  const stop = () => { dragging = false; };
  card.addEventListener("pointercancel", stop); card.addEventListener("lostpointercapture", stop);
  axis.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 100, PageDown: -100 }[e.key];
    let b = null;
    if (step) b = st.b + step * (e.shiftKey && Math.abs(step) === 1 ? 10 : 1);
    else if (e.key === "Home") b = 1;
    else if (e.key === "End") b = N;
    else if (e.key === " " || e.key === "Spacebar") { e.preventDefault(); st.touched = true; setAuto(!st.auto, true); return; }
    if (b === null) return;
    e.preventDefault(); touch(); setBatch(b);
    // one short summary once the keys rest; any other input cancels it
    clearTimeout(keyTimer); keyTimer = setTimeout(() => announce(M.short(data, st.b)), 450);
  });
  play.addEventListener("click", () => { quiet(); st.touched = true; setAuto(!st.auto, true); });
  function radios(sel, key, set) {
    const bs = $$(sel);
    bs.forEach((bt, k) => {
      bt.addEventListener("click", () => { quiet(); touch(); set(bt.dataset[key]); renderMeasured(); render(); if (key === "s") announce(M.shortRun(data, M.byId(data, st.sel))); });
      bt.addEventListener("keydown", (e) => {
        const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
        if (!d) return;
        e.preventDefault();
        const nb = bs[(k + d + bs.length) % bs.length]; nb.focus(); nb.click();
      });
    });
  }
  radios(".ld-runs button", "s", (v) => { st.sel = v; });
  radios(".ld-tabs button", "p", (v) => { st.panel = v; });

  // ---------------------------------------------------------------------------------------- lifecycle
  readInks(); size(); renderMeasured(); render(); setAuto(st.auto);
  new ResizeObserver(() => { const w = Math.round(card.querySelector(".ld-row").getBoundingClientRect().width); if (w !== W) { size(); draw(); } }).observe(card);
  const recolor = () => { readInks(); draw(); };
  new MutationObserver(recolor).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  darkQuery.addEventListener("change", recolor);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => { setAuto(false); if (reduced.matches) { st.b = N; render(); } });

  // the latest check run, quietly under the plate
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".ld-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
