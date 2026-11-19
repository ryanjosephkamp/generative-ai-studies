// The skip-pairs plate (chapter III): the UNet with and without its skips, seed by seed, as paired lines.
// Each seed's two runs start from the same weights and see the same batches and noise, so each line joins a
// matched pair: with skips on the left, without on the right, on a log scale for the errors so that equal
// ratios rise equally. The chosen seed's line is in the chapter's ink, with a mark at twice its with-skips
// value; brackets give each side's range over the three seeds, and a band shows the gap between the ranges
// (or their overlap, for the standard SSIM). Left alone, it steps through the seeds; it holds while a
// pointer or the keyboard focus is on the plate.
//
// Drawn in SVG with the page's inks as CSS variables, so it follows the printing without a redraw. Every
// number, label, and sentence comes from skip-pairs-model.js, which the check script tests.
const VQ = new URL(import.meta.url).search; // the page's version, passed on so a browser never mixes versions
const M = await import(new URL(`./skip-pairs-model.js${VQ}`, import.meta.url).href);

const KIND = M.KIND;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

const link = document.createElement("link");
link.rel = "stylesheet";
link.href = new URL(`./${KIND}.css${VQ}`, import.meta.url).href;
document.head.append(link);

for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) mount(fig).catch(() => fail(fig, "The live plate could not load its data."));
function fail(fig, text) {
  const root = fig.querySelector(".demo-root");
  if (root) { root.textContent = ""; const p = document.createElement("p"); p.className = "sp-fail"; p.textContent = text; root.append(p); }
}

const f1 = (x) => (Math.round(x * 10) / 10).toString();
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

// ------------------------------------------------------------------------------------------ the plate
async function mount(fig) {
  const root = fig.querySelector(".demo-root");
  const res = await fetch(fig.dataset.src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { fail(fig, "This plate has no values to show."); return; }
  const measures = M.measureIds(data), seeds = data.seeds.map((s) => s.seed);
  const st = { m: measures[0], seed: seeds[0], auto: !reduced.matches, clock: 0, visible: false, hold: { pointer: false, focus: false, play: false } };

  root.innerHTML = `
<div class="sp">
  <div class="sp-controls">
    <div class="sp-set"><span class="sp-lab" id="sp-m-${fig.id}">Measure</span><div class="sp-btns" role="radiogroup" aria-labelledby="sp-m-${fig.id}">
      ${measures.map((m) => `<button type="button" role="radio" data-m="${m}">${esc(M.MEASURES[m].label)}</button>`).join("")}</div></div>
    <div class="sp-set"><span class="sp-lab" id="sp-s-${fig.id}">Seed</span><div class="sp-btns" role="radiogroup" aria-labelledby="sp-s-${fig.id}">
      ${seeds.map((s) => `<button type="button" role="radio" data-s="${s}">${s}</button>`).join("")}</div></div>
  </div>
  <div class="sp-main">
    <div class="sp-plotbox"><svg class="sp-plot" role="img"></svg></div>
    <div class="sp-read">
      <p class="sp-seed"></p>
      <p class="sp-big"></p>
      <p class="sp-note"></p>
      <dl class="sp-vals"><div><dt>${M.COLUMNS.skip}</dt><dd class="sp-v-skip"></dd></div><div><dt>${M.COLUMNS.noskip}</dt><dd class="sp-v-noskip"></dd></div></dl>
      <p class="sp-over"></p>
      <p class="sp-ranges"></p>
    </div>
  </div>
  <p class="sp-say"></p>
  <p class="sp-live vh" aria-live="polite"></p>
  <div class="sp-foot">
    <button type="button" class="sp-play" aria-pressed="false"></button>
    <p class="sp-foot-note">Each line joins two runs that started from the same weights and saw the same batches and noise. Values from the study's summary.csv; ratios and differences computed in the page.</p>
  </div>
  <p class="sp-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const svg = $(".sp-plot"), box = $(".sp-plotbox"), say = $(".sp-say"), live = $(".sp-live"), play = $(".sp-play");
  const mBtns = $$(".sp-btns [data-m]"), sBtns = $$(".sp-btns [data-s]");

  // ---------------------------------------------------------------------------------------- the plot
  function draw() {
    const W = Math.max(260, box.clientWidth), H = W < 420 ? 300 : 330;
    const sc = M.plotScene(data, st.m, st.seed, W, H), s = [];
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    // the scale
    for (const t of sc.ticks) s.push(`<path class="sp-grid" d="M${sc.axis} ${f1(t.y)}H${W - 4}"/><text class="sp-tick" x="${sc.axis - 6}" y="${f1(t.y + 3.5)}">${t.label}</text>`);
    s.push(`<text class="sp-axis" x="${sc.axisTitle.x}" y="${sc.axisTitle.y}">${esc(sc.axisTitle.text)}</text>`);
    // the gap between the ranges, or their overlap
    const b = sc.band, gy = (b.y0 + b.y1) / 2;
    s.push(`<rect class="${b.kind === "overlap" ? "sp-overlap" : "sp-gap"}" x="${b.x0}" y="${f1(b.y0)}" width="${f1(b.x1 - b.x0)}" height="${f1(b.y1 - b.y0)}"/>`);
    s.push(`<text class="sp-gap-label" x="${b.x0 + 5}" y="${f1(gy - 2)}">${b.text[0]}</text><text class="sp-gap-label sp-num" x="${b.x0 + 5}" y="${f1(gy + 11)}">${b.text[1]}</text>`);
    // the columns and their ranges
    for (const h of sc.heads) s.push(`<text class="sp-col" x="${f1(h.x)}" y="${h.y}">${esc(h.text)}</text>`);
    for (const k of ["skip", "noskip"]) { const r = sc.brackets[k]; s.push(`<path class="sp-bracket" d="M${f1(r.x + r.side * 5)} ${f1(r.y0)}H${f1(r.x)}V${f1(r.y1)}H${f1(r.x + r.side * 5)}"/>`); }
    // twice the chosen seed's with-skips value, where it is on the scale, or a note that it is not
    if (sc.twice && !sc.twice.off) s.push(`<path class="sp-twice" d="M${f1(sc.twice.x0)} ${f1(sc.twice.y)}H${f1(sc.twice.x1)}"/><text class="sp-twice-label" x="${f1(sc.twice.x0 - 4)}" y="${f1(sc.twice.y + 3.5)}">${sc.twice.label}</text>`);
    if (sc.twice && sc.twice.off) s.push(`<text class="sp-twice-off" x="${f1(sc.twice.x)}" y="${f1(sc.twice.y)}">${sc.twice.label}</text>`);
    // the lines, the chosen one last, each with its seed's label (and a leader where the label moved)
    for (const q of [...sc.lines].sort((a, c) => a.on - c.on)) {
      s.push(`<g class="sp-pair${q.on ? " is-on" : ""}" data-s="${q.seed}"><path class="sp-line" d="M${f1(q.x0)} ${f1(q.y0)}L${f1(q.x1)} ${f1(q.y1)}"/><circle class="sp-dot" cx="${f1(q.x0)}" cy="${f1(q.y0)}" r="${q.on ? 5 : 4}"/><circle class="sp-dot" cx="${f1(q.x1)}" cy="${f1(q.y1)}" r="${q.on ? 5 : 4}"/>`
        + (q.leader ? `<path class="sp-leader" d="M${f1(q.x1 + 7)} ${f1(q.y1)}L${f1(q.lx - 4)} ${f1(q.ly)}"/>` : "")
        + `<text class="sp-seedlab" x="${f1(q.lx)}" y="${f1(q.ly + 4)}">${q.seed}</text></g>`);
    }
    svg.innerHTML = s.join("");
    svg.setAttribute("aria-label", sc.aria);
  }

  // ---------------------------------------------------------------------------------------- the words
  function render() {
    const r = M.readout(data, st.m, st.seed);
    $(".sp-seed").textContent = r.seed;
    $(".sp-big").textContent = r.big;
    $(".sp-note").textContent = r.bigNote;
    $(".sp-v-skip").textContent = r.skip;
    $(".sp-v-noskip").textContent = r.noskip;
    $(".sp-over").textContent = r.over;
    $(".sp-ranges").textContent = r.ranges;
    say.textContent = M.say(data, st.m, st.seed);
    for (const b of mBtns) { const on = b.dataset.m === st.m; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; }
    for (const b of sBtns) { const on = Number(b.dataset.s) === st.seed; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; }
    play.disabled = reduced.matches;
    play.textContent = reduced.matches ? "Tour off: reduced motion" : st.auto ? "Pause the tour" : "Play the tour";
    play.setAttribute("aria-pressed", String(st.auto));
    draw();
  }
  /** A change the reader made: one short line for a screen reader. */
  const announce = () => { live.textContent = M.short(data, st.m, st.seed); };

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
      const s = M.tourSeed(data, st.clock);
      if (s !== st.seed) { st.seed = s; render(); }
    }
    loop = requestAnimationFrame(frame);
  }
  function setAuto(on) {
    st.auto = on && !reduced.matches;
    if (st.auto) st.clock = seeds.indexOf(st.seed) * M.TOUR.hold;
    render(); wake();
  }
  function touch() { if (st.auto) st.auto = false; }

  // ---------------------------------------------------------------------------------------- input
  const radios = (btns, set) => btns.forEach((b, i) => {
    b.addEventListener("click", () => { touch(); set(b); render(); announce(); });
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      const nb = btns[(i + d + btns.length) % btns.length]; nb.click(); nb.focus();
    });
  });
  radios(mBtns, (b) => { st.m = b.dataset.m; });
  radios(sBtns, (b) => { st.seed = Number(b.dataset.s); });
  svg.addEventListener("click", (e) => {
    const g = e.target.closest(".sp-pair");
    if (!g) return;
    touch(); st.seed = Number(g.dataset.s); render(); announce();
  });
  play.addEventListener("click", () => { st.hold.play = !st.auto; setAuto(!st.auto); });
  // the tour holds while a pointer or the keyboard focus is on the plate, except right after Play
  fig.addEventListener("pointerenter", () => { st.hold.pointer = true; st.hold.play = false; });
  fig.addEventListener("pointerleave", () => { st.hold.pointer = false; wake(); });
  fig.addEventListener("focusin", (e) => { st.hold.focus = true; if (e.target !== play) st.hold.play = false; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { st.hold.focus = false; wake(); } });

  // ---------------------------------------------------------------------------------------- lifecycle
  render();
  let lastW = 0;
  new ResizeObserver(() => { const w = box.clientWidth; if (Math.abs(w - lastW) < 1) return; lastW = w; draw(); }).observe(box);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => { if (reduced.matches) { st.auto = false; render(); } });
  setAuto(st.auto);

  // the latest check run, quietly under the plate
  fetch(fig.dataset.src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".sp-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
