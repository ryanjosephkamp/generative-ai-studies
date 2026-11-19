// The timestep-draws plate (chapter IV): where the noise in one recorded loss comes from. Above, the loss
// of every one of the 6,000 images the six evaluations drew, by its timestep, on a log scale, with the
// study's bin means as steps; the first 100 timesteps, where a draw costs the most, are drawn wider than
// the rest, with a break in the axis. Below, one row per evaluation, from the lowest loss to the highest:
// a tick for each of its 1,000 recorded timesteps, and how many fell below the chosen timestep. The last
// row is the spread the study estimates but did not run, ten timesteps from each 10-step bin, drawn as its
// bins (where in each bin the draws fall is left to chance). A gauge compares one evaluation's SD with
// random timesteps (measured over six seeds, and by the study's formula) with the study's estimate for
// ten from each bin. Left alone, it steps through the rows; it holds while a pointer or the keyboard focus
// is on the plate.
//
// Drawn on 2D canvases redrawn from the page's inks whenever the printing changes. Every number, label,
// and sentence comes from timestep-draws-model.js, which the check script tests.
const VQ = new URL(import.meta.url).search; // the page's version, passed on so a browser never mixes versions
const M = await import(new URL(`./timestep-draws-model.js${VQ}`, import.meta.url).href);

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
  if (root) { root.textContent = ""; const p = document.createElement("p"); p.className = "td-fail"; p.textContent = text; root.append(p); }
}
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const pct = (x) => `${(100 * x).toFixed(3)}%`;

/** Ids for each mounted gauge's heading and its spoken scale. */
let gaugeIds = 0;

// ------------------------------------------------------------------------------------------ the plate
async function mount(fig) {
  const root = fig.querySelector(".demo-root");
  const res = await fetch(fig.dataset.src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { fail(fig, "This plate has no values to show."); return; }
  const T = M.text(data);
  const evals = M.evaluations(data), rows = [...M.byLoss(data).map((e) => e.seed), null];
  const all = M.draws(data), cuts = M.cutoffs(data), n = data.seeds[0].t.length;
  const st = { row: rows[0], cut: M.DEFAULT_CUT, auto: !reduced.matches, clock: 0, visible: false, hold: { pointer: false, focus: false, play: false } };
  const LABEL = { six: T.gaugeSix, formula: T.gaugeFormula, even: T.gaugeEven }, gauge = M.gaugeRows(data), gid = ++gaugeIds;

  root.innerHTML = `
<div class="td">
  <fieldset class="td-cuts">
    <legend>${esc(T.cuts)}</legend>
    <div class="td-cutset" role="radiogroup" aria-label="${esc(T.cuts)}">
      ${cuts.map((c) => `<button type="button" role="radio" data-c="${c}" aria-checked="${c === st.cut}" tabindex="${c === st.cut ? 0 : -1}">${c}</button>`).join("")}
    </div>
  </fieldset>
  <div class="td-grid">
    <p class="td-h td-h-a">${esc(T.scatterHead)}</p>
    <div class="td-yl" aria-hidden="true">${M.lossTicks().map((t) => `<span style="bottom:${pct(t.y)}">${t.label}</span>`).join("")}<em>${esc(T.lossAxis)}</em></div>
    <div class="td-sc"><canvas class="td-scatter" role="img"></canvas></div>
    <div class="td-yr" aria-hidden="true"></div>
    <div class="td-tl" aria-hidden="true"></div>
    <div class="td-ticks" aria-hidden="true"></div>
    <div class="td-tr" aria-hidden="true"></div>
    <p class="td-steps">${esc(T.steps)}</p>
    <p class="td-h td-h-b">${esc(T.rowsHead)}</p>
    <p class="td-ch" aria-hidden="true"><span class="td-ch-c"></span></p>
    <div class="td-rows" role="radiogroup" aria-label="Evaluations, from the lowest loss to the highest, then ${esc(T.evenName.toLowerCase())} (not run)">
      ${rows.map((s) => {
        const e = s === null ? null : evals.find((x) => x.seed === s);
        return `<div class="td-row${s === null ? " is-even" : ""}" role="radio" data-s="${s === null ? "even" : s}" aria-checked="false" tabindex="-1">
          <span class="td-rl">${s === null ? `<b>${esc(T.evenName)}</b><small>${esc(T.evenNote)}</small>` : `<b>Seed ${s}</b><small>${M.fmtPct(e.p)}</small>`}</span>
          <canvas class="td-bar" aria-hidden="true"></canvas>
          <span class="td-rc"><b></b><small></small></span>
        </div>`;
      }).join("")}
    </div>
  </div>
  <div class="td-gauge" role="group" aria-labelledby="td-gh-${gid}" aria-describedby="td-gscale-${gid}">
    <p class="td-h" id="td-gh-${gid}">${esc(T.gaugeHead)}</p>
    <p class="vh" id="td-gscale-${gid}">${esc(T.gaugeScale)}</p>
    ${gauge.map((g) => `<div class="td-g" data-k="${g.key}"><span class="td-gl">${esc(LABEL[g.key])}</span><span class="td-gb" aria-hidden="true"><i style="width:${pct(g.rel / M.GAUGE.max)}"></i></span><span class="td-gv">${g.sd} <small>(${g.pct}%)</small></span></div>`).join("")}
    <div class="td-g td-gs" aria-hidden="true"><span class="td-gl"></span><span class="td-gsc">${M.GAUGE.labels.map((v) => `<b style="left:${pct(v / M.GAUGE.max)}">${v}%</b>`).join("")}</span><span class="td-gv"></span></div>
    <p class="td-gnote">${esc(T.gaugeNote)}</p>
  </div>
  <p class="td-say"></p>
  <p class="td-live vh" aria-live="polite"></p>
  <div class="td-foot">
    <button type="button" class="td-play" aria-pressed="false"></button>
    <p class="td-note">${esc(T.note)}</p>
  </div>
  <p class="td-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const scatter = $(".td-scatter"), say = $(".td-say"), live = $(".td-live"), play = $(".td-play"), sc = $(".td-sc");
  const rowEls = $$(".td-row"), cutBtns = $$(".td-cutset button");
  if (!scatter.getContext("2d")) { fail(fig, "This browser could not draw the plate."); return; }

  // ---------------------------------------------------------------------------------------- inks
  const probe = document.createElement("span");
  probe.style.cssText = "position:absolute;width:0;height:0;overflow:hidden;visibility:hidden";
  root.append(probe);
  let ink = {};
  const rgb = (v) => { probe.style.color = ""; probe.style.color = v; return getComputedStyle(probe).color.match(/[\d.]+/g).map(Number).slice(0, 3); };
  const css = (a, alpha = 1) => `rgba(${a.map((v) => Math.round(v)).join(",")},${alpha})`;
  const mix = (a, b, t) => a.map((v, i) => v * t + b[i] * (1 - t));
  function readInks() {
    const cs = getComputedStyle(root);
    ink = { accent: rgb("var(--accent-ink)"), stage: rgb("var(--paper-2)"), ink: rgb("var(--ink)"), ink2: rgb("var(--ink-2)"), ink3: rgb("var(--ink-3)"),
      rule: rgb("var(--rule)"), rule2: rgb("var(--rule-2)"), type: cs.getPropertyValue("--type").trim() || "monospace", serif: cs.getPropertyValue("--serif").trim() || "serif" };
  }

  // ---------------------------------------------------------------------------------------- drawing
  const dpr = () => Math.min(2, window.devicePixelRatio || 1);
  function size(cv, W, H) {
    const r = dpr();
    cv.width = Math.round(W * r); cv.height = Math.round(H * r);
    cv.style.width = `${W}px`; cv.style.height = `${H}px`;
    const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
    return g;
  }
  /** The shared furniture of every strip: the enlarged part tinted, the break, and the cutoff. */
  function furniture(g, W, H, cutLine) {
    const a = M.AXIS;
    g.fillStyle = css(mix(ink.ink, ink.stage, 0.045)); g.fillRect(0, 0, a.left * W, H);
    // the break: two short slashes in a gap of plain stock
    g.fillStyle = css(ink.stage); g.fillRect(a.left * W, 0, a.gap * W, H);
    g.strokeStyle = css(ink.ink3); g.lineWidth = 1; g.beginPath();
    const bx = (a.left + a.gap / 2) * W;
    for (const d of [-2.5, 2.5]) { g.moveTo(bx + d - 3, H * 0.5 + 6); g.lineTo(bx + d + 3, H * 0.5 - 6); }
    g.stroke();
    if (cutLine) {
      const x = Math.round(M.cutX(data, st.cut) * W) + 0.5;
      g.strokeStyle = css(ink.accent); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); g.setLineDash([]);
    }
  }
  /** On a phone, the chart spans the full width and carries its own loss labels. */
  const narrow = () => getComputedStyle($(".td-yl")).display === "none";
  function paintTicks() {
    const nw = narrow();
    $(".td-ticks").innerHTML = M.tTicks(data, nw).map((t) => `<span style="left:${pct(t.x)}">${t.label}</span>`).join("") + `<em style="max-width:${pct(M.AXIS.left)}">${esc(T.stretch)}</em>`;
  }
  function paintScatter() {
    const W = sc.clientWidth, H = W < 420 ? 170 : 210, g = size(scatter, W, H);
    $(".td-yl").style.height = `${H}px`;
    furniture(g, W, H, false);
    const Y = (v) => H - 4 - M.yOf(v) * (H - 8);
    // grid at each power of ten
    g.strokeStyle = css(ink.rule); g.lineWidth = 1; g.beginPath();
    for (const t of M.lossTicks()) { const y = Math.round(Y(t.v)) + 0.5; g.moveTo(0, y); g.lineTo(W, y); }
    g.stroke();
    // the counting region below the cutoff, in the chapter's ink, faintly, ending at timestep cut − 1
    const cx = M.cutX(data, st.cut) * W;
    g.fillStyle = css(ink.accent, 0.07); g.fillRect(0, 0, cx, H);
    // every draw, then the chosen evaluation's on top, each kept inside its own timestep's column
    const u = (i) => 0.1 + 0.8 * (((i * 2654435761) % 1000) / 1000);
    g.fillStyle = css(ink.ink3, 0.32);
    all.forEach((d, i) => { const [x, w] = M.markSpan(data, d.t, W, 1.8, u(i)); g.fillRect(x, Y(d.loss) - 0.9, w, 1.8); });
    if (st.row !== null) {
      g.fillStyle = css(ink.accent, 0.7);
      all.forEach((d, i) => { if (d.seed !== st.row) return; const [x, w] = M.markSpan(data, d.t, W, 2.4, u(i)); g.fillRect(x, Y(d.loss) - 1.2, w, 2.4); });
    }
    // the study's bin means as steps
    const B = M.bins(data);
    g.strokeStyle = css(ink.ink); g.lineWidth = 1.5; g.beginPath();
    B.forEach((b, i) => {
      const x0 = M.tSpan(data, b.lo)[0] * W, x1 = M.tSpan(data, b.hi)[1] * W, y = Y(b.mean);
      if (b.lo === M.AXIS.split) { g.stroke(); g.beginPath(); g.moveTo(x0, y); }
      else if (i === 0) g.moveTo(x0, y); else g.lineTo(x0, y);
      g.lineTo(x1, y);
    });
    g.stroke();
    // the cutoff line
    const x = Math.round(cx) + 0.5;
    g.strokeStyle = css(ink.accent); g.lineWidth = 1; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); g.setLineDash([]);
    // on a phone, the loss labels sit inside the chart, just under their lines, on top of everything
    if (narrow()) {
      g.font = `500 10px ${ink.type}`; g.textAlign = "left"; g.lineJoin = "round";
      for (const t of M.lossTicks()) { const y = Y(t.v) + 11; g.strokeStyle = css(ink.stage); g.lineWidth = 3; g.strokeText(t.label, 3, y); g.fillStyle = css(ink.ink2); g.fillText(t.label, 3, y); }
      // and the axis's title, top right, where the late timesteps' losses never reach
      g.font = `italic 400 11px ${ink.serif}`; g.textAlign = "right";
      g.strokeStyle = css(ink.stage); g.lineWidth = 3; g.strokeText(T.lossAxis, W - 3, 13); g.fillStyle = css(ink.ink2); g.fillText(T.lossAxis, W - 3, 13);
    }
    scatter.setAttribute("aria-label", M.scatterSay(data, st.row));
  }
  function paintRow(el) {
    const cv = el.querySelector("canvas"), Wd = sc.clientWidth, H = 26;
    const g = size(cv, Wd, H), s = el.dataset.s === "even" ? null : Number(el.dataset.s), on = s === st.row;
    furniture(g, Wd, H, true);
    const col = on ? ink.accent : ink.ink;
    if (s === null) {
      // the spread the study estimates: every 10-step bin holds the same number of draws, at places within
      // the bin left to chance, so each bin is one even block, with a gap at its edges
      g.fillStyle = css(col, 0.42);
      for (let lo = 0; lo < data.timesteps; lo += M.STRATUM) {
        const a = M.tSpan(data, lo)[0] * Wd, b = M.tSpan(data, lo + M.STRATUM - 1)[1] * Wd, gap = b - a > 4 ? 1.5 : 0;
        g.fillRect(a, 3, b - a - gap, H - 6);
      }
      return;
    }
    g.fillStyle = css(col, 0.5);
    // each draw fills exactly its own timestep's column (several draws there darken it), never a neighbor's
    for (const t of data.seeds.find((q) => q.seed === s).t) { const [x, w] = M.markSpan(data, t, Wd, Infinity); g.fillRect(x, 3, w, H - 6); }
  }
  function paintRows() { for (const el of rowEls) paintRow(el); }
  function paintAll() { paintTicks(); paintScatter(); paintRows(); }

  // ---------------------------------------------------------------------------------------- the words
  function render() {
    for (const el of rowEls) {
      const s = el.dataset.s === "even" ? null : Number(el.dataset.s), on = s === st.row;
      el.setAttribute("aria-checked", String(on)); el.tabIndex = on ? 0 : -1;
      el.querySelector(".td-rc b").textContent = s === null ? M.evenBelow(data, st.cut).toLocaleString("en-US") : String(M.countBelow(data, s, st.cut));
      el.querySelector(".td-rc small").textContent = s === null ? "exactly" : `of ${n.toLocaleString("en-US")}`;
      el.setAttribute("aria-label", M.rowLabel(data, s, st.cut));
    }
    for (const b of cutBtns) { const on = Number(b.dataset.c) === st.cut; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; }
    $(".td-ch-c").textContent = `below ${st.cut}`;
    for (const g of $$(".td-g")) g.classList.toggle("is-on", g.dataset.k === (st.row === null ? "even" : "six"));
    say.textContent = M.say(data, st.row, st.cut);
    play.disabled = reduced.matches;
    play.textContent = reduced.matches ? "Tour off: reduced motion" : st.auto ? "Pause the tour" : "Play the tour";
    play.setAttribute("aria-pressed", String(st.auto));
  }
  /** One short line for a screen reader, for a change the reader made. */
  const announce = () => { live.textContent = M.short(data, st.row, st.cut); };

  // ---------------------------------------------------------------------------------------- motion
  let loop = 0, last = 0;
  const wake = () => { if (!loop) loop = requestAnimationFrame(frame); };
  function frame(now) {
    loop = 0;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
    last = now;
    if (!st.visible || document.hidden || !st.auto) { last = 0; return; }
    if (!M.heldBy(st.hold)) {
      st.clock += dt;
      const r = M.tourRow(data, st.clock);
      if (r !== st.row) { st.row = r; render(); paintAll(); }
    }
    loop = requestAnimationFrame(frame);
  }
  function setAuto(on) {
    st.auto = on && !reduced.matches;
    if (st.auto) st.clock = rows.indexOf(st.row) * M.TOUR.hold;
    render(); wake();
  }
  const touch = () => { if (st.auto) st.auto = false; };

  // ---------------------------------------------------------------------------------------- input
  // a chosen row reads its own label, so nothing more is announced
  const pickRow = (s) => { touch(); st.row = s; render(); paintAll(); };
  rowEls.forEach((el, i) => {
    const s = el.dataset.s === "even" ? null : Number(el.dataset.s);
    el.addEventListener("click", () => pickRow(s));
    el.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : e.key === "ArrowUp" || e.key === "ArrowLeft" ? -1 : 0;
      if (e.key === " " || e.key === "Enter") { e.preventDefault(); pickRow(s); return; }
      if (!d) return;
      e.preventDefault();
      const nb = rowEls[(i + d + rowEls.length) % rowEls.length]; nb.click(); nb.focus();
    });
  });
  cutBtns.forEach((b, i) => {
    b.addEventListener("click", () => { touch(); st.cut = Number(b.dataset.c); render(); paintAll(); announce(); });
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      const nb = cutBtns[(i + d + cutBtns.length) % cutBtns.length]; nb.click(); nb.focus();
    });
  });
  play.addEventListener("click", () => { st.hold.play = !st.auto; setAuto(!st.auto); });
  // the tour holds while a pointer or the keyboard focus is on the plate, except right after Play
  fig.addEventListener("pointerenter", () => { st.hold.pointer = true; st.hold.play = false; });
  fig.addEventListener("pointerleave", () => { st.hold.pointer = false; wake(); });
  fig.addEventListener("focusin", (e) => { st.hold.focus = true; if (e.target !== play) st.hold.play = false; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { st.hold.focus = false; wake(); } });

  // ---------------------------------------------------------------------------------------- lifecycle
  readInks();
  render(); paintAll();
  document.fonts.ready.then(() => paintAll());
  const reprint = () => { readInks(); paintAll(); };
  new MutationObserver(reprint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", reprint);
  let lastW = 0;
  new ResizeObserver(() => { const w = sc.clientWidth; if (Math.abs(w - lastW) < 1) return; lastW = w; paintAll(); }).observe(sc);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-tour: stop on the row shown, with nothing in flight
  reduced.addEventListener("change", () => { if (reduced.matches) st.auto = false; render(); });
  setAuto(st.auto);

  // the latest check run, quietly under the plate
  fetch(fig.dataset.src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".td-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
