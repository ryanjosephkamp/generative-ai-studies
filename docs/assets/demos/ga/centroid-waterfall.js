// Chapter VII's live plate "Seed against setting": the five settings of one sweep set as a type
// waterfall, one line per setting, its name set heavier as the setting grows. Each line carries a
// frequency rule, and on it the three clips the study made at that setting, one mark per seed (a
// circle, a diamond, and a triangle), a bracket spanning them, and their mean as a heavy tick; a line
// joins the means down the waterfall, and a hatched band spans the five means. Where the brackets are
// as wide as the band, the seeds moved the centroid as much as the setting did. Under it, a bar splits
// the centroid's variation into the setting's share, the seeds', and the rest. Left alone, it tours
// the twelve sweeps and pipelines, each view set at once, marks and labels together; a pointer or focus
// on the plate pauses the tour, and a touch stops it.
// Every number and sentence comes from centroid-waterfall-model.js, which
// tools/ga/centroid-waterfall.check.mjs holds to the study's files and the paper.
const KIND = "centroid-waterfall";
const VER = new URL(import.meta.url).search;
const M = await import(`./${KIND}-model.js${VER}`);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const SVGNS = "http://www.w3.org/2000/svg";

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
    if (root) root.innerHTML = `<p class="cw-error">The live plate could not load (${esc(String(err.message || err))}).</p>`;
  });
}

function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

/** A seed's mark, centered on (x, y), as an SVG path. */
function markPath(shape, x, y, r) {
  if (shape === "circle") return `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0z`;
  if (shape === "diamond") { const d = r * 1.28; return `M${x},${y - d}L${x + d},${y}L${x},${y + d}L${x - d},${y}z`; }
  const h = r * 1.25; return `M${x},${y - h}L${x + h * 1.08},${y + h * 0.78}L${x - h * 1.08},${y + h * 0.78}z`;
}

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !Array.isArray(data.sweeps) || !data.sweeps.length || !Array.isArray(data.pipelines) || !data.pipelines.length) {
    root.innerHTML = `<p class="cw-error">This plate has no measurements to show.</p>`;
    return;
  }
  const marks = M.sayMarks(data.seeds);
  const TOUR = M.tour(data);

  root.innerHTML = `
<div class="cw">
  <div class="cw-controls">
    <fieldset class="cw-sweeps"><legend>Sweep</legend>${data.sweeps.map((s) => `
      <label class="cw-key"><input type="radio" name="cw-sweep-${id}" value="${s.key}"><span><b>${esc(s.label)}</b></span></label>`).join("")}
    </fieldset>
    <fieldset class="cw-pipes"><legend>Pipeline, run date, and GPU</legend>${data.pipelines.map((p) => {
      const l = M.pipeLabel(p);
      return `
      <label class="cw-key"><input type="radio" name="cw-pipe-${id}" value="${p.id}"><span><b>${esc(l.name)}</b><i>${esc(l.sub)}</i></span></label>`; }).join("")}
    </fieldset>
    <fieldset class="cw-scales"><legend>Scale</legend>${M.SCALES.map((x) => `
      <label class="cw-key"><input type="radio" name="cw-scale-${id}" value="${x.id}"><span><b>${esc(x.label)}</b></span></label>`).join("")}
    </fieldset>
  </div>
  <p class="cw-pipe-say"></p>
  <ul class="cw-legend" aria-hidden="true">
    ${marks.map((m) => `<li><svg viewBox="-7 -7 14 14" width="14" height="14"><path class="cw-seed" d="${markPath(m.shape, 0, 0, 4.2)}"/></svg>${esc(m.text)}</li>`).join("")}
    <li><svg viewBox="0 -8 6 16" width="6" height="16"><path class="cw-mean" d="M3,-7V7"/></svg>mean of the three</li>
    <li><svg viewBox="0 -6 22 12" width="22" height="12"><path class="cw-bracket" d="M1,4V-2H21V4"/></svg>the seeds' span</li>
    <li><svg viewBox="0 0 22 12" width="22" height="12"><rect class="cw-band-key" x="0.5" y="0.5" width="21" height="11"/></svg>the five means' span</li>
  </ul>
  <div class="cw-stage"><svg class="cw-svg" tabindex="0" role="group" aria-roledescription="waterfall of settings"></svg></div>
  <p class="cw-row"></p>
  <p class="cw-live vh" aria-live="polite"></p>
  <div class="cw-ladder">
    <p class="cw-ladder-head">Where the centroid's variation goes</p>
    <div class="cw-bar" aria-hidden="true"><span class="cw-seg is-set"></span><span class="cw-seg is-seed"></span><span class="cw-seg is-rest"></span></div>
    <ul class="cw-figs" aria-hidden="true"><li class="is-set"><b></b><span><i></i><em class="cw-what-set"></em></span></li><li class="is-seed"><b></b><span><i></i><em>the seeds</em></span></li><li class="is-rest"><b></b><span><i></i><em>neither</em></span></li></ul>
  </div>
  <div class="cw-say">
    <p class="cw-what"></p>
    <p class="cw-compare"></p>
    <p class="cw-shares"></p>
    <p class="cw-change"></p>
    <p class="cw-tests"></p>
    <p class="cw-default"></p>
  </div>
  <p class="cw-status" aria-hidden="true"></p>
  <div class="cw-notes">
    <p>The spectral centroid is computed for each 64 ms Hann frame of a clip (1,024 samples, each overlapping the last by half) as the average frequency, each frequency weighted by its magnitude; frames with no signal are skipped, and the rest are averaged over the clip; a higher centroid means only a brighter clip by that measure, since no clip was listened to. Each mark is one clip as the study logged it. Nothing between two settings was run, so nothing is drawn between them except the line that joins the measured means. The scale fits the 15 clips on view (the brackets and the band share it, so their widths compare); choose 0 to 5,000 Hz to compare pipelines and sweeps on one scale.</p>
    <p>Guidance 1.0 turns guidance off in all three pipelines (the unconditional pass runs only above 1), so the first guidance step compares no guidance with guidance. The variance shares split the 15 clips' sum of squares into the setting's part, the seeds' part (the same three seeds run at every setting), and the rest. The p-values are the study's: a one-way ANOVA across settings and an exact Friedman test blocked by seed, each Holm-adjusted over the ${data.n_tests} centroid tests. With three seeds, an effect that doesn't stand out is undetected, not shown to be absent.</p>
    <p class="cw-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const svg = $(".cw-svg"), stage = $(".cw-stage"), rowEl = $(".cw-row"), statusEl = $(".cw-status"), liveEl = $(".cw-live");
  const sweepInputs = [...root.querySelectorAll(`input[name="cw-sweep-${id}"]`)];
  const pipeInputs = [...root.querySelectorAll(`input[name="cw-pipe-${id}"]`)];
  const scaleInputs = [...root.querySelectorAll(`input[name="cw-scale-${id}"]`)];

  const st = { sweep: TOUR[0].sweep, pipe: TOUR[0].pipe, scale: "fit", sel: -1, touched: false, visible: false, hover: false, focus: false, tourAt: 0, timer: 0, v: null, W: 0 };

  // ---------------------------------------------------------------- layout: every mark at its measured place
  function positions(v) {
    return {
      rows: v.rows.map((r) => ({ seeds: r.seeds.map((s) => s.hz), mean: r.mean, lo: r.lo, hi: r.hi })),
      band: [v.meanLo, v.meanHi],
      dom: M.domain(v, st.scale),
    };
  }

  // ---------------------------------------------------------------- drawing
  function geom() {
    const W = Math.max(280, Math.round(stage.clientWidth));
    const narrow = W < 520;
    // on a phone the readout takes its own line under the setting's name, so a long name never covers it
    const padL = 9, padR = 9, top = 52, RH = narrow ? 80 : 68, rule = narrow ? 60 : 46, readY = narrow ? 36 : 19;
    return { W, narrow, x0: padL, x1: W - padR, top, RH, rule, readY, H: top + 5 * RH + 30 };
  }
  function draw() {
    const v = st.v, g = geom(), p = positions(v);
    const D = p.dom, X = (hz) => g.x0 + M.at(hz, D) * (g.x1 - g.x0);
    svg.setAttribute("viewBox", `0 0 ${g.W} ${g.H}`);
    svg.setAttribute("width", g.W);
    svg.setAttribute("height", g.H);
    let h = `<defs><pattern id="cw-hatch-${id}" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)"><line class="cw-hatch" x1="0" y1="0" x2="0" y2="5"/></pattern></defs>`;
    // the axis: kilohertz along the top
    // the head: what the lines vary, and the unit of the scale
    h += `<text class="cw-head" x="${g.x0}" y="13">${esc(M.sweepHead(v.sweep))}</text>`;
    h += `<text class="cw-axis" x="${g.x1}" y="13" text-anchor="end">spectral centroid, Hz</text>`;
    const t0 = Math.ceil((D.lo - 1e-6) / D.step) * D.step;
    const every = (X(D.step) - X(0)) < (g.narrow ? 50 : 40) ? 2 : 1;
    for (let hz = t0, k = 0; hz <= D.hi + 1e-6; hz += D.step, k++) {
      const x = X(hz), last = hz + D.step > D.hi + 1e-6, first = hz === t0;
      if (x < g.x0 - 0.5 || x > g.x1 + 0.5) continue;
      h += `<line class="cw-tick" x1="${x}" x2="${x}" y1="36" y2="${g.top + 5 * g.RH - 8}"/>`;
      if (k % every) continue;
      h += `<text class="cw-axis" x="${x}" y="31" text-anchor="${first ? "start" : last ? "end" : "middle"}">${M.ratio(hz, 1, 0)}</text>`;
    }
    // the band: the five means' span, down the whole waterfall
    const b0 = X(p.band[0]), b1 = X(p.band[1]);
    const yTop = g.top - 4, yBot = g.top + 5 * g.RH - 8;
    h += `<rect class="cw-band" x="${b0}" y="${yTop}" width="${Math.max(1, b1 - b0)}" height="${yBot - yTop}" fill="url(#cw-hatch-${id})"/>`;
    h += `<path class="cw-band-edge" d="M${b0},${yTop}V${yBot}M${b1},${yTop}V${yBot}"/>`;
    // under it, the band's own bracket and its width
    const yb = yBot + 6;
    h += `<path class="cw-band-bracket" d="M${b0},${yb - 4}V${yb}H${b1}V${yb - 4}"/>`;
    const bandSay = `the five means span ${v.rangeText} Hz`;
    const cx = Math.min(Math.max((b0 + b1) / 2, g.x0 + 92), g.x1 - 92);
    h += `<text class="cw-band-say" x="${cx}" y="${yb + 15}" text-anchor="middle">${esc(bandSay)}</text>`;
    // the selected row, in the chapter's ink
    if (st.sel >= 0) {
      const y = g.top + st.sel * g.RH;
      h += `<rect class="cw-sel" x="0" y="${y - 2}" width="${g.W}" height="${g.RH - 4}"/>`;
    }
    // the line through the means (numeric sweeps only: the prompts have no order)
    const ruleY = (i) => g.top + i * g.RH + g.rule;
    if (v.change) h += `<polyline class="cw-meanline" points="${p.rows.map((r, i) => `${X(r.mean)},${ruleY(i)}`).join(" ")}"/>`;
    v.rows.forEach((row, i) => {
      const r = p.rows[i], y = g.top + i * g.RH, ry = ruleY(i);
      const isSel = i === st.sel;
      // the setting's name, set at its weight, and its tags
      h += `<text class="cw-name${isSel ? " is-sel" : ""}" x="${g.x0}" y="${y + 19}" style="font-size:${(g.narrow ? 0.94 : 1) * row.size * (v.sweep.key === "prompt" ? 1 : 1.12)}px;font-variation-settings:'wght' ${row.weight},'opsz' ${Math.round(row.size + 6)}">${esc(row.label.value)}`;
      if (row.label.unit) h += `<tspan class="cw-unit" dx="4">${esc(row.label.unit)}</tspan>`;
      if (row.off) h += `<tspan class="cw-tag" dx="8">guidance off</tspan>`;
      if (row.isDefault) h += `<tspan class="cw-tag" dx="8">default</tspan>`;
      h += `</text>`;
      // its readout
      const read = `mean ${row.meanText} Hz · seeds span ${row.spreadText} Hz`;
      h += `<text class="cw-read${isSel ? " is-sel" : ""}" x="${g.narrow ? g.x0 : g.x1}" y="${y + g.readY}" text-anchor="${g.narrow ? "start" : "end"}">${esc(read)}</text>`;
      // the rule, the seeds' bracket, the mean, and the three marks
      h += `<line class="cw-rule" x1="${g.x0}" x2="${g.x1}" y1="${ry}" y2="${ry}"/>`;
      // the rule is a scale: a long tick at each labeled value, short ticks between
      let ticks = "";
      const minor = D.step / (D.step % 4 === 0 || D.step === 100 ? 4 : 5);
      for (let hz = Math.ceil((D.lo - 1e-6) / minor) * minor; hz <= D.hi + 1e-6; hz += minor) ticks += `M${X(hz)},${ry}V${ry + (Math.abs(hz / D.step - Math.round(hz / D.step)) < 1e-6 ? 5 : 2.5)}`;
      h += `<path class="cw-rticks" d="${ticks}"/>`;
      const l = X(r.lo), rr = X(r.hi);
      h += `<path class="cw-bracket" d="M${l},${ry - 14}V${ry - 19}H${rr}V${ry - 14}"/>`;
      h += `<path class="cw-mean${isSel ? " is-sel" : ""}" d="M${X(r.mean)},${ry - 16}V${ry + 13}"/>`;
      const xs = r.seeds.map(X), lane = M.lanes(xs, 9);
      r.seeds.forEach((hz, j) => {
        h += `<path class="cw-seed" d="${markPath(M.SEED_SHAPES[j], xs[j], ry + lane[j] * 9, 4.2)}"/>`;
      });
      // the row's hit area
      h += `<rect class="cw-hit" data-row="${i}" x="0" y="${y - 2}" width="${g.W}" height="${g.RH - 4}"/>`;
    });
    svg.innerHTML = h;
    knockOut();
  }
  // each setting's name and readout print on a patch of the proof's stock, so the line joining the means and
  // the band pass behind the words, never through them (measured once the text is set; each row's own marks
  // still print over its patch)
  function knockOut() {
    for (const t of svg.querySelectorAll(".cw-name, .cw-read")) {
      if (typeof t.getBBox !== "function") return;
      const b = t.getBBox();
      if (!b.width) continue;
      const r = document.createElementNS(SVGNS, "rect");
      r.setAttribute("class", `cw-knock${t.classList.contains("is-sel") ? " is-sel" : ""}`);
      r.setAttribute("x", (b.x - 3).toFixed(1));
      r.setAttribute("y", (b.y - 1).toFixed(1));
      r.setAttribute("width", (b.width + 6).toFixed(1));
      r.setAttribute("height", (b.height + 2).toFixed(1));
      t.before(r);
    }
  }

  // ---------------------------------------------------------------- the words
  function say() {
    const v = st.v;
    $(".cw-pipe-say").textContent = M.sayPipeline(v.pipe);
    $(".cw-what").textContent = M.sayWhat(v);
    $(".cw-compare").textContent = M.sayCompare(v);
    $(".cw-shares").textContent = M.sayShares(v);
    $(".cw-change").textContent = M.sayChange(v);
    $(".cw-tests").textContent = M.sayTests(v, data.n_tests);
    $(".cw-default").textContent = M.sayDefault(v);
    const segs = root.querySelectorAll(".cw-seg"), keys = root.querySelectorAll(".cw-figs b");
    $(".cw-what-set").textContent = M.settingWord(v.sweep);
    const sh = [v.stats.eta, v.stats.seed, Math.max(0, v.stats.rest)];
    segs.forEach((s, i) => { s.style.width = `${(100 * sh[i]).toFixed(3)}%`; });
    [v.etaPct, v.seedPct, v.restPct].forEach((t, i) => { keys[i].textContent = `${t}%`; });
    svg.setAttribute("aria-label", `${M.sayWhat(v)} ${M.sayCompare(v)} Use the up and down arrow keys to read each setting.`);
    sayRow();
  }
  function sayRow() {
    rowEl.textContent = st.sel >= 0 ? M.sayRow(st.v, st.sel) : "Tap a setting, or use the arrow keys, to read its three clips.";
  }

  // ---------------------------------------------------------------- changing the view
  // a new view is set at once: every mark at its measured place, with its labels (a short ink-in, never a
  // slide through values that weren't measured); the reader's own change is announced in one sentence
  function setView(sweep, pipe, how = {}) {
    st.sweep = sweep; st.pipe = pipe;
    st.v = M.view(data, sweep, pipe);
    sweepInputs.forEach((x) => { x.checked = x.value === sweep; });
    pipeInputs.forEach((x) => { x.checked = x.value === pipe; });
    scaleInputs.forEach((x) => { x.checked = x.value === st.scale; });
    draw();
    say();
    // the marks and the bar ink in together (the bar's widths and figures are already the new view's); the words and
    // figures under the bar stay fully opaque
    if (!reduced.matches && !how.instant) for (const el of [svg, $(".cw-bar")]) { el.classList.remove("is-inked"); void el.getBoundingClientRect(); el.classList.add("is-inked"); }
    if (how.announce) liveEl.textContent = M.sayViewShort(st.v);
  }

  // ---------------------------------------------------------------- the reader's hand
  /** The tour's line shows only while the tour can run on its own. */
  function status() { statusEl.textContent = !st.touched && !reduced.matches ? "Touring the sweeps on its own · tap anything to take over" : ""; }
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer); st.timer = 0;
    status();
  }
  sweepInputs.forEach((x) => x.addEventListener("change", () => { touch(); setView(x.value, st.pipe, { announce: true }); }));
  pipeInputs.forEach((x) => x.addEventListener("change", () => { touch(); setView(st.sweep, x.value, { announce: true }); }));
  scaleInputs.forEach((x) => x.addEventListener("change", () => { touch(); st.scale = x.value; setView(st.sweep, st.pipe); liveEl.textContent = M.sayScale(st.scale, st.v); }));
  svg.addEventListener("click", (e) => {
    const hit = e.target.closest(".cw-hit");
    if (!hit) return;
    touch();
    st.sel = Number(hit.dataset.row);
    draw(); sayRow();
    liveEl.textContent = M.sayRowShort(st.v, st.sel);
  });
  svg.addEventListener("keydown", (e) => {
    const k = st.v.rows.length;
    let next = st.sel;
    if (e.key === "ArrowDown") next = st.sel < 0 ? 0 : Math.min(k - 1, st.sel + 1);
    else if (e.key === "ArrowUp") next = st.sel < 0 ? 0 : Math.max(0, st.sel - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = k - 1;
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      // the arrow keys across change the pipeline
      const ps = data.pipelines.map((p) => p.id), i = ps.indexOf(st.pipe);
      const j = (i + (e.key === "ArrowRight" ? 1 : ps.length - 1)) % ps.length;
      e.preventDefault(); touch(); setView(st.sweep, ps[j], { announce: true }); return;
    } else return;
    e.preventDefault();
    touch();
    if (next === st.sel) return;
    st.sel = next;
    draw(); sayRow();
    liveEl.textContent = M.sayRowShort(st.v, st.sel);
  });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });

  // ---------------------------------------------------------------- alive: the tour
  function next() {
    st.timer = 0;
    if (!st.auto()) return;
    st.tourAt = (st.tourAt + 1) % TOUR.length;
    const t = TOUR[st.tourAt];
    setView(t.sweep, t.pipe);
    st.timer = setTimeout(next, M.TOUR_MS);
  }
  st.auto = () => !st.touched && !st.hover && !st.focus && !reduced.matches && st.visible && !document.hidden;
  function wake() {
    if (st.auto()) { if (!st.timer) st.timer = setTimeout(next, M.TOUR_MS); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }
  // a pointer or focus on the plate pauses the tour; leaving it resumes, unless the reader has taken over
  root.addEventListener("pointerenter", () => { st.hover = true; wake(); });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });
  // the plate moves on its own while it is in reading view (the model's rule), so a plate taller than a
  // phone's screen moves once it fills that screen
  new IntersectionObserver((es) => {
    const e = es[es.length - 1];
    st.visible = e.isIntersecting && M.inReadingView(e.intersectionRect.height, e.boundingClientRect.height, e.rootBounds ? e.rootBounds.height : innerHeight);
    wake();
  }, { threshold: M.VIEW_STEPS }).observe(root);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on: the tour stops where it is and the ink-in is dropped
  // reduced motion turned on: the tour stops where it is and the ink-in is dropped; turned off again: the tour and its line return
  reduced.addEventListener("change", () => { if (reduced.matches) { svg.classList.remove("is-inked"); $(".cw-bar").classList.remove("is-inked"); } status(); wake(); });
  new ResizeObserver(() => { if (Math.round(stage.clientWidth) !== st.W) { st.W = Math.round(stage.clientWidth); draw(); } }).observe(stage);

  // ---------------------------------------------------------------- first view: AudioLDM 2's guidance sweep
  setView(TOUR[0].sweep, TOUR[0].pipe, { instant: true });
  status();

  // the latest check run, quietly, when it exists
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".cw-checked").textContent = c.line;
  }).catch(() => {});
}
