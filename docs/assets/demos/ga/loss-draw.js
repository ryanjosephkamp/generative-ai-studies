// The loss-draw plate (chapter IV): the six recorded losses of the frozen 50-epoch model are six sorts in
// a tray, each cast with its seed's number. "Draw the loss" takes one out, in a shuffled order, and drops
// it onto a ruled strip at its percentage above or below the six's mean, 100 × (loss − mean) / mean.
// Facing it across one shared scale, the 45 later-epoch losses sit on their own strip as beads, each at its
// percentage above or below their mean. When all six are down, each strip shows its SD as a bracket. The
// page computes no new loss: the sorts are the six recorded values. Left alone, it draws one every few
// seconds, holds, and starts over; it holds while a pointer or the keyboard focus is on the plate.
//
// Drawn in SVG with the page's inks as CSS variables, so it follows the printing without a redraw. Every
// number, label, and sentence comes from loss-draw-model.js, which the check script tests; what the sheet
// shows after each draw (the callout and the six's bracket) comes from the model's sheetState().
const VQ = new URL(import.meta.url).search; // the page's version, passed on so a browser never mixes versions
const M = await import(new URL(`./loss-draw-model.js${VQ}`, import.meta.url).href);

const KIND = M.KIND;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

const link = document.createElement("link");
link.rel = "stylesheet";
link.href = new URL(`./${KIND}.css${VQ}`, import.meta.url).href;
document.head.append(link);

for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) mount(fig).catch(() => fail(fig, "The live plate could not load its data."));
function fail(fig, text) {
  const root = fig.querySelector(".demo-root");
  if (root) { root.textContent = ""; const p = document.createElement("p"); p.className = "ld-fail"; p.textContent = text; root.append(p); }
}

const f1 = (x) => (Math.round(x * 10) / 10).toString();
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
/** Falling, with a short bounce at the end. */
function fall(t) {
  if (t < 0.72) return (t / 0.72) ** 2;
  const u = (t - 0.86) / 0.14;
  return 1 - 0.06 * (1 - u * u);
}

// ------------------------------------------------------------------------------------------ the plate
async function mount(fig) {
  const root = fig.querySelector(".demo-root");
  const res = await fetch(fig.dataset.src);
  const data = res.ok ? await res.json() : null;
  if (!M.usable(data)) { fail(fig, "This plate has no values to show."); return; }
  const F = M.frozen(data), L = M.later(data), n = F.marks.length, T = M.text(data);
  const qs = new URLSearchParams(location.search).get("seed");
  const rand = M.rng(qs !== null && /^\d+$/.test(qs) ? Number(qs) : Math.floor(Math.random() * 2 ** 31));
  const order = M.byValue(data);
  const st = { order: M.shuffle(n, rand), drawn: [], auto: !reduced.matches, clock: 0, round: 0, visible: false, hold: { pointer: false, focus: false, play: false }, chosen: order[0], hover: null };
  // the sorts still falling, and when each started; with reduced motion, none ever falls
  const falls = new Map();

  root.innerHTML = `
<div class="ld">
  <div class="ld-top">
    <div class="ld-controls">
      <button type="button" class="ld-draw"></button>
      <button type="button" class="ld-reset">Start over</button>
    </div>
    <div class="ld-trayrow">
      <div class="ld-tray" aria-hidden="true">${F.marks.map((m, i) => `<span class="ld-slot" data-i="${i}"><b>${m.seed}</b></span>`).join("")}</div>
      <p class="ld-count"></p>
    </div>
  </div>
  <p class="ld-read"><span class="ld-big"></span> <span class="ld-line"></span></p>
  <div class="ld-sheet">
    <p class="ld-head ld-head-a"><b>${esc(T.headA)}</b><span>${esc(T.subA)}</span></p>
    <svg class="ld-svg" tabindex="0" role="slider" aria-label="Read one later epoch" aria-valuemin="1" aria-valuemax="${L.n}" aria-describedby="ld-desc-${fig.id}"></svg>
    <p class="ld-head ld-head-b"><b>${esc(T.headB)}</b><span>${esc(T.subB)}</span></p>
    <p class="ld-formula">${esc(T.formula)}</p>
    <p class="ld-pick"></p>
    <p class="ld-hint">${esc(T.hint)}</p>
    <p class="vh" id="ld-desc-${fig.id}"></p>
  </div>
  <p class="ld-say"></p>
  <p class="ld-live vh" aria-live="polite"></p>
  <div class="ld-foot">
    <button type="button" class="ld-play" aria-pressed="false"></button>
    <p class="ld-note">${esc(T.note)}</p>
  </div>
  <p class="ld-checked" hidden></p>
</div>`;

  const $ = (s) => root.querySelector(s), $$ = (s) => [...root.querySelectorAll(s)];
  const svg = $(".ld-svg"), sheet = $(".ld-sheet"), say = $(".ld-say"), live = $(".ld-live"), play = $(".ld-play"), drawBtn = $(".ld-draw");
  const slots = $$(".ld-slot"), desc = $(`#ld-desc-${fig.id}`);

  // ---------------------------------------------------------------------------------------- geometry
  const SORT = { w: 15, h: 19 };
  let BEAD = 4.2, G = null;
  function layout() {
    const W = Math.max(280, sheet.clientWidth);
    // larger sorts and beads on a wide sheet; the sorts' layout is the model's, which also places the callout
    const S = M.sortLayout(F.marks.map((m) => m.p), W), k = S.k, X = S.X, pad = S.pad, aLev = S.lev, yA = S.yA;
    SORT.w = S.w; SORT.h = S.h; BEAD = 4.2 * k;
    const bLev = M.dodge(L.marks.map((m) => X(m.p)), M.BEAD_GAP * k);
    const yB = yA + 54;
    const H = Math.ceil(yB + 8 + (Math.max(...bLev) + 1) * (2 * BEAD + 1.5) + 8);
    G = { W, H, pad, X, aLev, bLev, yA, yB, k, S };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    build();
  }
  const sortY = (i) => G.S.y(i);
  const beadY = (i) => G.yB + 3 + BEAD + G.bLev[i] * (2 * BEAD + 1.5);

  // ---------------------------------------------------------------------------------------- the sheet
  let sortEls = [], beadEls = [], callout = null, bracketA = null, ring = null;
  function build() {
    const { W, X, yA, yB, H } = G, s = [];
    // the shared scale, printed as a band between the two strips, and the mean through both
    s.push(`<rect class="ld-band" x="${f1(X(M.AXIS.lo))}" y="${yA}" width="${f1(X(M.AXIS.hi) - X(M.AXIS.lo))}" height="${yB - yA}"/>`);
    s.push(`<path class="ld-zero" d="M${f1(X(0))} 4V${H - 2}"/>`);
    s.push(`<path class="ld-rule" d="M${f1(X(M.AXIS.lo))} ${yA}H${f1(X(M.AXIS.hi))}M${f1(X(M.AXIS.lo))} ${yB}H${f1(X(M.AXIS.hi))}"/>`);
    for (const t of M.ticks()) {
      const x = f1(X(t.p)), h = t.major ? 7 : 3.5;
      s.push(`<path class="${t.major ? "ld-tick-major" : "ld-tick"}" d="M${x} ${yA}v${h}M${x} ${yB}v${-h}"/>`);
      if (t.label) s.push(`<text class="ld-tick-label${t.p === 0 ? " is-mean" : ""}" x="${x}" y="${f1((yA + yB) / 2 + 4)}">${t.label}</text>`);
    }
    // the later epochs' SD, always; the six's, once all six are down and landed
    const BR = M.brackets(data);
    s.push(bracket("ld-br-b", X(BR.later.lo), X(BR.later.hi), yB - 13, BR.later.label, W));
    s.push(`<g class="ld-br-a-wrap">${bracket("ld-br-a", X(BR.six.lo), X(BR.six.hi), yA + 13, BR.six.label, W)}</g>`);
    s.push(`<g class="ld-beads">${L.marks.map((m, i) => `<circle class="ld-bead" data-i="${i}" cx="${f1(X(m.p))}" cy="${f1(beadY(i))}" r="${BEAD}"/>`).join("")}</g>`);
    s.push(`<circle class="ld-bead-ring" r="${BEAD + 3}" style="display:none"/>`);
    s.push(`<g class="ld-sorts">${F.marks.map((m, i) => `<g class="ld-sort" data-i="${i}" style="display:none"><rect width="${SORT.w}" height="${SORT.h}"/><text x="${SORT.w / 2}" y="${f1(SORT.h * 0.72)}" style="font-size:${f1(11 * G.k)}px">${m.seed}</text></g>`).join("")}</g>`);
    s.push(`<g class="ld-callout" style="display:none"><path/><text/></g>`);
    s.push(`<rect class="ld-hit" x="0" y="${yB - 4}" width="${W}" height="${H - yB + 4}"/>`);
    svg.innerHTML = s.join("");
    sortEls = [...svg.querySelectorAll(".ld-sort")];
    beadEls = [...svg.querySelectorAll(".ld-bead")];
    callout = svg.querySelector(".ld-callout");
    bracketA = svg.querySelector(".ld-br-a-wrap");
    ring = svg.querySelector(".ld-bead-ring");
    placeAll();
    showPick();
  }
  function bracket(cls, x0, x1, y, label, W) {
    const tx = x1 + 6, end = tx + 52 < W;
    return `<g class="${cls}"><path d="M${f1(x0)} ${y - 4}v8M${f1(x0)} ${y}H${f1(x1)}M${f1(x1)} ${y - 4}v8"/><text x="${f1(end ? tx : x0 - 6)}" y="${y + 3.5}" text-anchor="${end ? "start" : "end"}">${label}</text></g>`;
  }

  // ---------------------------------------------------------------------------------------- placing
  /** Place every drawn sort (falling ones partway down, at their own x) and the callout and bracket the
   *  model says the sheet shows; returns true when nothing is still falling. */
  function placeAll(now = performance.now()) {
    for (const [i, f] of falls) if (reduced.matches || now - f.t0 >= 560) falls.delete(i);
    st.drawn.forEach((i) => {
      const el = sortEls[i], x = G.X(F.marks[i].p) - SORT.w / 2, y1 = sortY(i), f = falls.get(i);
      // a falling sort drops from the top of the sheet, never over the heading above it
      const y = f ? y1 * fall(Math.min(1, (now - f.t0) / 560)) : y1;
      el.style.display = ""; el.setAttribute("transform", `translate(${f1(x)} ${f1(y)})`);
    });
    sortEls.forEach((el, i) => { if (!st.drawn.includes(i)) el.style.display = "none"; });
    const S = M.sheetState(st.drawn, [...falls.keys()], n);
    if (S.callout !== null) {
      // the label sits above every landed sort it would cover, not only the stack it rises from
      const x = G.X(F.marks[S.callout].p), txt = M.fmtPct(F.marks[S.callout].p);
      const c = M.calloutPlace(st.drawn.filter((j) => !falls.has(j)).map((j) => G.S.box(j)), x, txt, G.W);
      callout.style.display = "";
      callout.querySelector("path").setAttribute("d", `M${f1(x)} ${f1(c.lead[0])}V${f1(c.lead[1])}`);
      const t = callout.querySelector("text");
      t.setAttribute("x", f1(c.tx)); t.setAttribute("y", f1(c.base)); t.setAttribute("text-anchor", c.anchor);
      t.textContent = txt;
    } else callout.style.display = "none";
    bracketA.classList.toggle("is-on", S.bracket);
    return falls.size === 0;
  }

  // ---------------------------------------------------------------------------------------- the words
  function render() {
    const r = M.readout(data, st.drawn), b = M.drawButton(st.drawn, n);
    $(".ld-big").textContent = r.big;
    $(".ld-read").dataset.empty = String(!st.drawn.length);
    $(".ld-line").textContent = r.line;
    $(".ld-count").textContent = M.countLine(st.drawn, n);
    drawBtn.textContent = b.label;
    drawBtn.setAttribute("aria-label", b.name);
    slots.forEach((el, i) => el.classList.toggle("is-out", st.drawn.includes(i)));
    say.textContent = M.say(data, st.drawn);
    play.disabled = reduced.matches;
    play.textContent = reduced.matches ? "Draws off: reduced motion" : st.auto ? "Pause the draws" : "Play the draws";
    play.setAttribute("aria-pressed", String(st.auto));
    desc.textContent = M.sheetSay(data, st.drawn);
  }
  const announce = (what) => { live.textContent = M.short(data, st.drawn, what); };

  // ---------------------------------------------------------------------------------------- acting
  function drawOne(now = performance.now()) {
    if (st.drawn.length === n) clear();
    const i = st.order[st.drawn.length];
    st.drawn.push(i);
    if (!reduced.matches) falls.set(i, { t0: now });
    render(); placeAll(now); wake();
  }
  function clear() { st.drawn = []; falls.clear(); st.order = M.shuffle(n, rand); }
  function startOver() { clear(); render(); placeAll(); }
  const touch = () => { if (st.auto) { st.auto = false; render(); } };

  // ---------------------------------------------------------------------------------------- motion
  let loop = 0, last = 0;
  const wake = () => { if (!loop) loop = requestAnimationFrame(frame); };
  function frame(now) {
    loop = 0;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
    last = now;
    if (!st.visible || document.hidden) { last = 0; return; }
    if (st.auto && !M.heldBy(st.hold)) {
      st.clock += dt;
      const t = M.tourCount(st.clock, n);
      if (t.round !== st.round) { st.round = t.round; startOver(); }
      while (st.drawn.length < t.count) drawOne(now);
    }
    const settled = placeAll(now);
    if (st.auto || !settled) loop = requestAnimationFrame(frame); else last = 0;
  }
  function setAuto(on) {
    st.auto = on && !reduced.matches;
    if (st.auto) { st.clock = 0; st.round = 0; startOver(); }
    render(); wake();
  }

  // ---------------------------------------------------------------------------------------- input
  drawBtn.addEventListener("click", () => { touch(); drawOne(); announce("draw"); });
  $(".ld-reset").addEventListener("click", () => { touch(); startOver(); announce("reset"); });
  play.addEventListener("click", () => { st.hold.play = !st.auto; setAuto(!st.auto); });
  // reading one epoch: a chosen bead (a tap, or the slider's keys) that stays chosen, and a hovered bead
  // that only shows while the mouse is over it
  function showPick() {
    const i = st.hover ?? st.chosen;
    for (const b of beadEls) b.classList.toggle("is-picked", Number(b.dataset.i) === i);
    ring.style.display = ""; ring.setAttribute("cx", f1(G.X(L.marks[i].p))); ring.setAttribute("cy", f1(beadY(i)));
    $(".ld-pick").textContent = M.epochLine(data, i);
    svg.setAttribute("aria-valuenow", String(order.indexOf(st.chosen) + 1)); svg.setAttribute("aria-valuetext", M.epochLine(data, st.chosen));
  }
  /** A bead the reader chose on purpose: the tour stops for it. */
  function choose(i, speak) {
    if (st.auto) { st.auto = false; render(); }
    const fresh = i !== st.chosen;
    st.chosen = i; st.hover = null; showPick();
    if (fresh && speak) live.textContent = M.epochLine(data, i);
  }
  function nearest(e) {
    const r = svg.getBoundingClientRect(), sx = G.W / r.width, x = (e.clientX - r.left) * sx, y = (e.clientY - r.top) * sx;
    let best = null, bd = 1e9;
    L.marks.forEach((m, i) => { const d = Math.hypot(G.X(m.p) - x, beadY(i) - y); if (d < bd) { bd = d; best = i; } });
    return bd < 26 ? best : null;
  }
  // a hovering mouse only shows a bead; it neither stops the tour, nor speaks, nor changes the choice
  svg.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse") { const i = nearest(e); if (i !== st.hover) { st.hover = i; showPick(); } } });
  svg.addEventListener("pointerleave", () => { st.hover = null; showPick(); });
  svg.addEventListener("click", (e) => { const i = nearest(e); if (i !== null) choose(i, true); });
  svg.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { st.hover = null; showPick(); return; }
    const to = M.sliderKey(order.indexOf(st.chosen), e.key, order.length);
    if (to === null) return;
    e.preventDefault();
    // the slider's value text is read out; no second announcement
    choose(order[to], false);
  });
  svg.addEventListener("blur", () => { st.hover = null; showPick(); });
  // the tour holds while a pointer or the keyboard focus is on the plate, except right after Play
  fig.addEventListener("pointerenter", () => { st.hold.pointer = true; st.hold.play = false; });
  fig.addEventListener("pointerleave", () => { st.hold.pointer = false; wake(); });
  fig.addEventListener("focusin", (e) => { st.hold.focus = true; if (e.target !== play) st.hold.play = false; });
  fig.addEventListener("focusout", (e) => { if (!fig.contains(e.relatedTarget)) { st.hold.focus = false; wake(); } });

  // ---------------------------------------------------------------------------------------- lifecycle
  if (reduced.matches) st.drawn = [...st.order]; // a still state: all six down
  layout(); render();
  new ResizeObserver(() => { const w = sheet.clientWidth; if (G && Math.abs(w - G.W) < 1) return; layout(); }).observe(sheet);
  new IntersectionObserver((es) => { st.visible = es[0].isIntersecting; if (st.visible) wake(); }, { threshold: 0.02 }).observe(fig);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-draw: every falling sort lands at once, and the tour stops
  reduced.addEventListener("change", () => { if (reduced.matches) { st.auto = false; falls.clear(); } render(); placeAll(); });
  setAuto(st.auto);

  // the latest check run, quietly under the plate
  fetch(fig.dataset.src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c || !c.line) return;
    const p = $(".ld-checked"); p.textContent = c.line; p.hidden = false;
  }).catch(() => {});
}
