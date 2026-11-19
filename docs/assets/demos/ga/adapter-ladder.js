// Chapter X's live figures "The scale sweeps, seed by seed" (adapter-ladder) and its 4A slice
// (adapter-ladder-4a): the paper's Fig. 3 drawn from every seed's own measured points. The IP-Adapter
// scale is a tint ladder across the middle, the chapter's ink at 0% to 100%, a rung for every scale the
// sweep ran and a hatched slot for every scale it did not, with the scale's figure under each. Above
// the ladder, each seed's change (from its own 1.0 output, or from the scale before) stands as a stem
// with the seed's mark; in the panel below, each seed's color-histogram overlap with the reference
// stands on that panel's own foot, so both panels read upward as the paper's do; a bar across each
// rung's column marks the seed mean, the point the paper plots. The reader's finger moves along the ladder
// and snaps to the rungs the sweep ran; the docket beside it reads that rung, seed by seed. Left alone,
// the finger climbs the ladder on its own, then shows the other change, then the next sweep.
//
// Drawn in SVG with the page's inks as CSS variables, so both printings come for free. Every number
// and sentence comes from adapter-ladder-model.js, which the check script tests.
const VER = new URL(import.meta.url).search;
const M = await import(new URL(`./adapter-ladder-model.js${VER}`, import.meta.url).href);
const NS = "http://www.w3.org/2000/svg";
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const T = { rung: 1700, first: 1200, turn: 2600, grow: 420 };
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const svg = (tag, attrs = {}, text) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
};

{
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = new URL(`./adapter-ladder.css${VER}`, import.meta.url).href;
  document.head.append(link);
}

let uid = 0;
// This module mounts the figures of one kind: adapter-ladder, or the kind named in its query's "as"
// (adapter-ladder-4a.js imports it as a separate module, with ?...&as=adapter-ladder-4a).
const KIND = new URL(import.meta.url).searchParams.get("as") || "adapter-ladder";

/** A seed's mark, centered on (x, y). */
function markPath(kind, x, y, r) {
  if (kind === "circle") return `M${x - r},${y} a${r},${r} 0 1,0 ${2 * r},0 a${r},${r} 0 1,0 ${-2 * r},0 Z`;
  if (kind === "square") { const h = r * 0.88; return `M${x - h},${y - h} H${x + h} V${y + h} H${x - h} Z`; }
  const h = r * 1.18;
  return `M${x},${y - h} L${x + h},${y + h * 0.72} L${x - h},${y + h * 0.72} Z`;
}
const markSvg = (kind) => kind === "mean"
  ? `<svg class="al-key" viewBox="0 0 16 12" aria-hidden="true"><line x1="1" x2="15" y1="6" y2="6"/></svg>`
  : `<svg class="al-key" viewBox="0 0 16 12" aria-hidden="true"><path d="${markPath(kind, 8, 6, 4)}"/></svg>`;

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  // a failed response, a page that is not JSON, or data that cannot be drawn: one plain message
  let data = null;
  try { const res = await fetch(fig.dataset.src); if (res.ok) data = await res.json(); } catch { data = null; }
  if (!M.valid(data)) { root.innerHTML = `<p class="al-error">${esc(M.unavailable)}</p>`; return; }
  const one = data.sweeps.length === 1;
  // every fixed string the figure prints, from the model
  const Wl = M.words(data);

  root.innerHTML = `
<div class="al${one ? " is-one" : ""}">
  <div class="al-controls">
    ${one ? "" : `<div class="al-group"><span class="al-legend" id="${KIND}-sl-${id}">Sweep</span>
      <div class="al-radios" role="radiogroup" aria-labelledby="${KIND}-sl-${id}" data-k="sweep">${data.sweeps.map((s) => `
        <button type="button" role="radio" data-v="${s.id}"><span>${esc(s.label)}</span><small>${esc(s.ref)}${s.prompt ? " + prompt" : ""}</small></button>`).join("")}
      </div></div>`}
    <div class="al-group"><span class="al-legend" id="${KIND}-tl-${id}">Above the ladder</span>
      <div class="al-radios" role="radiogroup" aria-labelledby="${KIND}-tl-${id}" data-k="top">
        <button type="button" role="radio" data-v="top"><span>Change from 1.0</span><small>the paper's measure</small></button>
        <button type="button" role="radio" data-v="prev"><span>Change per step</span><small>from the scale before</small></button>
      </div></div>
  </div>
  <p class="al-title"></p>
  <p class="al-notrun" id="${KIND}-nr-${id}"></p>
  <div class="al-body">
    <div class="al-chartwrap">
      <p class="al-axisname al-axistop"></p>
      <div class="al-chart" tabindex="0" role="slider" aria-valuemin="0" aria-valuemax="1" aria-describedby="${KIND}-nr-${id}"><svg class="al-svg" aria-hidden="true"></svg></div>
      <p class="al-axisname al-axisbot"></p>
    </div>
    <aside class="al-docket">
      <p class="al-scale"><span>Scale</span><b></b></p>
      <table class="al-table"><thead><tr><th scope="col"><span class="vh">Seed</span></th><th scope="col">from 1.0</th><th scope="col" class="al-prevh">from before</th><th scope="col">overlap</th></tr></thead><tbody></tbody></table>
      <p class="al-unit">${esc(Wl.unit)}</p>
    </aside>
  </div>
  <p class="al-say al-sayrung"></p>
  <p class="al-say al-saysweep"></p>
  <p class="al-status" aria-hidden="true"></p>
  <p class="vh al-live" aria-live="polite"></p>
  <div class="al-notes">
    <p>${Wl.notes}</p>
    <p class="al-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const chart = $(".al-chart"), sv = $(".al-svg"), statusEl = $(".al-status"), live = $(".al-live");
  const groups = Object.fromEntries([...root.querySelectorAll(".al-radios")].map((g) => [g.dataset.k, g]));

  const st = { sweep: data.sweeps[0].id, top: "top", i: 0, touched: false, held: false, visible: false, timer: 0, printed: false, grow: 0 };
  const sw = () => M.sweepOf(data, st.sweep);

  // ---------------------------------------------------------------- controls
  function setRadios() {
    for (const [k, g] of Object.entries(groups)) {
      g.querySelectorAll("button").forEach((b) => {
        const on = b.dataset.v === st[k];
        b.setAttribute("aria-checked", String(on));
        b.tabIndex = on ? 0 : -1;
      });
    }
  }
  for (const g of Object.values(groups)) {
    g.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      touch();
      if (g.dataset.k === "sweep") setSweep(b.dataset.v);
      else setTop(b.dataset.v);
    });
    g.addEventListener("keydown", (e) => {
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!d) return;
      const bs = [...g.querySelectorAll("button")], i = bs.indexOf(document.activeElement);
      if (i < 0) return;
      e.preventDefault();
      const nx = bs[(i + d + bs.length) % bs.length];
      nx.click(); nx.focus();
    });
  }

  // ---------------------------------------------------------------- geometry
  let geo = null;
  function geometry() {
    const W = chart.clientWidth || 480;
    return M.ladderScale(W, W < 420);
  }
  const seedX = (g, k, j, n) => g.cx(k) + (j - (n - 1) / 2) * g.colW * (n > 2 ? 0.25 : 0.3);

  // ---------------------------------------------------------------- the figure
  function draw() {
    geo = geometry();
    const g = geo, s = sw(), rs = M.rungs(s), k0 = M.GRID.findIndex((x) => Math.abs(x - s.scales[st.i]) < 1e-9);
    sv.setAttribute("viewBox", `0 0 ${g.W} ${g.H}`);
    sv.setAttribute("height", g.H);
    sv.replaceChildren();

    // the chosen column, under everything
    sv.append(svg("rect", { class: "al-col", x: g.L + k0 * g.colW, y: g.y0 - 6, width: g.colW, height: g.y3 - g.y0 + 12 }));

    // the grids
    const back = svg("g", { class: "al-grid" });
    for (let v = 0; v <= M.CHANGE_MAX; v += 20) {
      back.append(svg("line", { class: v ? "al-gl" : "al-base", x1: g.L, x2: g.R, y1: g.yTop(v), y2: g.yTop(v) }));
      back.append(svg("text", { class: "al-fig", x: g.L - 6, y: g.yTop(v) + 3.5, "text-anchor": "end" }, String(v)));
    }
    for (let v = 0; v <= M.OVERLAP_MAX + 1e-9; v += 0.2) {
      back.append(svg("line", { class: v > 1e-9 ? "al-gl" : "al-base", x1: g.L, x2: g.R, y1: g.yBot(v), y2: g.yBot(v) }));
      back.append(svg("text", { class: "al-fig", x: g.L - 6, y: g.yBot(v) + 3.5, "text-anchor": "end" }, M.dec(v, 1)));
    }
    $(".al-axistop").textContent = M.axisTop(st.top);
    $(".al-axisbot").textContent = M.axisBottom(s);
    sv.append(back);

    // the ladder: a tint of the chapter's ink for every rung, an empty hatched slot where none was run
    const lad = svg("g", { class: "al-ladder" });
    const defs = svg("defs");
    const hatch = `al-hatch-${KIND}-${id}`;
    const pat = svg("pattern", { id: hatch, width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    pat.append(svg("line", { class: "al-hatchline", x1: 0, y1: 0, x2: 0, y2: 5 }));
    defs.append(pat);
    sv.append(defs);
    rs.forEach((r, k) => {
      const x = g.L + k * g.colW + 1, w = g.colW - 2;
      if (r.run) {
        const p = svg("rect", { class: "al-patch", x, y: g.lad0, width: w, height: g.lad1 - g.lad0 });
        p.style.fill = `color-mix(in srgb, var(--accent-ink) ${Math.round(r.scale * 100)}%, var(--paper-2))`;
        lad.append(p);
      } else {
        lad.append(svg("rect", { class: "al-slot", x: x + 0.5, y: g.lad0 + 0.5, width: w - 1, height: g.lad1 - g.lad0 - 1, fill: `url(#${hatch})` }));
      }
      // the scale's figure, on the stock under its rung (never on the tint, whose middle shades no ink reads on)
      const t = svg("text", { class: `al-rungfig${r.run ? (k === k0 ? " is-on" : "") : " is-none"}`, x: g.cx(k), y: g.labY, "text-anchor": "middle" }, g.phone ? (r.scale === 0 || r.scale === 1 ? M.scaleText(r.scale) : M.scaleText(r.scale).slice(1)) : M.scaleText(r.scale));
      lad.append(t);
    });
    // the finger: the chosen rung, outlined, with a caret above and below
    const fx = g.L + k0 * g.colW;
    lad.append(svg("rect", { class: "al-finger", x: fx - 1.5, y: g.lad0 - 2.5, width: g.colW + 3, height: g.lad1 - g.lad0 + 5 }));
    sv.append(lad);

    // the seeds' stems and marks, and the seed means: one group standing on the ladder, one standing on the lower panel's foot
    const up = svg("g", { class: "al-up" }), down = svg("g", { class: "al-down" });
    const top = st.top;
    rs.forEach((r, k) => {
      if (!r.run) return;
      const on = k === k0, n = s.seeds.length;
      s.seeds.forEach((seed, j) => {
        const x = seedX(g, k, j, n), kind = M.markOf(s, seed);
        const tv = s[top][seed][r.i], hv = s.hist[seed][r.i];
        if (tv !== null) {
          const y = g.yTop(tv);
          up.append(svg("line", { class: `al-stem${on ? " is-on" : ""}`, x1: x, x2: x, y1: g.y1, y2: y }));
          up.append(svg("path", { class: `al-mark is-${kind}${on ? " is-on" : ""}`, d: markPath(kind, x, y, on ? g.r + 0.8 : g.r) }));
        }
        const yb = g.yBot(hv);
        down.append(svg("line", { class: `al-stem${on ? " is-on" : ""}`, x1: x, x2: x, y1: g.y3, y2: yb }));
        down.append(svg("path", { class: `al-mark is-${kind}${on ? " is-on" : ""}`, d: markPath(kind, x, yb, on ? g.r + 0.8 : g.r) }));
      });
      // the paper's point: the seed mean, a bar across the column
      const half = g.colW * (n > 2 ? 0.42 : 0.36);
      const mt = M.meanAt(s, top, r.i), mh = M.meanAt(s, "hist", r.i);
      if (mt !== null) up.append(svg("line", { class: `al-mean${on ? " is-on" : ""}`, x1: g.cx(k) - half, x2: g.cx(k) + half, y1: g.yTop(mt), y2: g.yTop(mt) }));
      down.append(svg("line", { class: `al-mean${on ? " is-on" : ""}`, x1: g.cx(k) - half, x2: g.cx(k) + half, y1: g.yBot(mh), y2: g.yBot(mh) }));
      if (top === "prev" && r.i === 0) up.append(svg("text", { class: "al-nofig", x: g.cx(k), y: g.y1 - 6, "text-anchor": "middle" }, "start"));
    });
    sv.append(up, down);
    // a new print: the marks fade in where they stand (on the clock, so a page not being drawn still ends printed)
    if (st.grow) {
      st.grow = 0;
      const o = { duration: T.grow, easing: "cubic-bezier(.2,.7,.2,1)" };
      // a fade only: every mark stands at its measured place from the first frame
      up.animate([{ opacity: 0 }, { opacity: 1 }], o);
      down.animate([{ opacity: 0 }, { opacity: 1 }], o);
    }
  }

  // ---------------------------------------------------------------- the docket and the words
  function read() {
    const s = sw(), i = st.i;
    $(".al-title").textContent = M.sweepTitle(s);
    $(".al-notrun").textContent = M.notRunText(s);
    $(".al-scale b").textContent = M.scaleText(s.scales[i]);
    $(".al-prevh").textContent = i > 0 ? `from ${M.scaleText(M.before(s, i))}` : "from before";
    $(".al-table tbody").innerHTML = M.readout(data, s, i).map((r) => `<tr class="${r.mark === "mean" ? "is-mean" : ""}"><th scope="row">${markSvg(r.mark)}${esc(r.label)}</th><td class="${st.top === "top" ? "is-shown" : ""}">${esc(r.top)}</td><td class="${st.top === "prev" ? "is-shown" : ""}">${esc(r.prev)}</td><td class="is-shown">${esc(r.hist)}</td></tr>`).join("");
    $(".al-sayrung").textContent = M.sayRung(data, s, i, st.top);
    $(".al-saysweep").textContent = M.saySweep(data, s, st.top);
    chart.setAttribute("aria-valuenow", String(s.scales[i]));
    chart.setAttribute("aria-valuetext", M.sayValue(s, i));
    chart.setAttribute("aria-label", `${M.sweepTitle(s)}. The IP-Adapter scale; use the arrow keys to move between the scales the sweep ran.`);
  }

  // ---------------------------------------------------------------- changes
  function regrow() { if (!reduced.matches) st.grow = 1; }
  function setSweep(v) {
    if (v === st.sweep) return;
    const old = sw().scales[st.i];
    st.sweep = v;
    st.i = M.snap(sw(), old);
    setRadios(); regrow(); draw(); read(); tell();
  }
  function setTop(v) {
    if (v === st.top) return;
    st.top = v;
    setRadios(); regrow(); draw(); read(); tell();
  }
  function setRung(i, quiet) {
    if (i === st.i) return;
    st.i = i;
    draw(); read();
    if (!quiet) tell();
  }
  /** One short announcement per discrete change the reader makes (the plate's own reading is silent). */
  function tell() {
    if (!st.touched) return;
    live.textContent = "";
    const text = M.announce(data, sw(), st.i, st.top);
    setTimeout(() => { live.textContent = text; }, 40);
  }

  // ---------------------------------------------------------------- the reader's finger on the ladder
  function pick(e) {
    const r = sv.getBoundingClientRect(), k = geo.W / r.width;
    const x = (e.clientX - r.left) * k;
    const col = Math.max(0, Math.min(M.GRID.length - 1, Math.floor((x - geo.L) / geo.colW)));
    setRung(M.snap(sw(), M.GRID[col]), true);
  }
  let dragging = false;
  chart.addEventListener("pointerdown", (e) => { touch(); dragging = true; try { chart.setPointerCapture(e.pointerId); } catch { /* a pointer the browser no longer tracks */ } pick(e); });
  chart.addEventListener("pointermove", (e) => { if (dragging) pick(e); });
  // a drag announces where it ends, once
  chart.addEventListener("pointerup", () => { if (dragging) tell(); dragging = false; });
  chart.addEventListener("pointercancel", () => { dragging = false; });
  chart.addEventListener("keydown", (e) => {
    const s = sw(), last = s.scales.length - 1;
    const to = { ArrowRight: st.i + 1, ArrowUp: st.i + 1, ArrowLeft: st.i - 1, ArrowDown: st.i - 1, Home: 0, End: last }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    touch();
    setRung(Math.max(0, Math.min(last, to)));
  });

  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    statusEl.textContent = "Drag along the ladder, or use the arrow keys, to read another scale.";
  }
  root.addEventListener("pointerdown", touch);
  // the figure holds still while a pointer is over it or focus is inside it
  const hold = (on) => { st.held = on; if (on) { clearTimeout(st.timer); st.timer = 0; } else wake(); };
  root.addEventListener("pointerenter", () => hold(true));
  root.addEventListener("pointerleave", () => { if (!root.contains(document.activeElement)) hold(false); });
  root.addEventListener("focusin", () => hold(true));
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget) && !root.matches(":hover")) hold(false); });

  // ---------------------------------------------------------------- alive: the finger climbs the ladder on its own
  function step() {
    st.timer = 0;
    if (st.touched || st.held || reduced.matches || !st.visible || document.hidden) return;
    const nx = M.nextState(data, { sweep: st.sweep, top: st.top, i: st.i });
    const turned = nx.sweep !== st.sweep || nx.top !== st.top;
    if (nx.sweep !== st.sweep) { st.sweep = nx.sweep; st.top = nx.top; st.i = nx.i; setRadios(); regrow(); draw(); read(); }
    else if (nx.top !== st.top) { st.top = nx.top; st.i = nx.i; setRadios(); regrow(); draw(); read(); }
    else setRung(nx.i, true);
    schedule(turned || nx.i === sw().scales.length - 1 ? T.turn : T.rung);
  }
  function schedule(ms) {
    clearTimeout(st.timer);
    if (st.touched || st.held || reduced.matches) return;
    st.timer = setTimeout(step, ms);
  }
  function wake() {
    if (st.touched || st.held || reduced.matches) return;
    if (st.visible && !document.hidden) { if (!st.timer) schedule(T.first); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }
  new IntersectionObserver((es) => {
    st.visible = es[es.length - 1].isIntersecting;
    // the first impression: the marks print in
    if (st.visible && !st.printed) { st.printed = true; regrow(); draw(); }
    wake();
  }, { threshold: 0.25 }).observe(chart);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-animation: the print finishes at once
  reduced.addEventListener("change", () => {
    if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; statusEl.textContent = ""; for (const a of root.getAnimations({ subtree: true })) a.finish(); }
    else wake();
  });

  let lastW = 0;
  new ResizeObserver(() => { const w = chart.clientWidth; if (w !== lastW) { lastW = w; draw(); } }).observe(chart);
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);

  // ---------------------------------------------------------------- first print: the first sweep at 0.0
  setRadios();
  draw();
  read();
  if (!reduced.matches) statusEl.textContent = "Climbing the ladder on its own · touch it to take over";
  fetch(fig.dataset.src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".al-checked").textContent = c.line;
  }).catch(() => {});
}

for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((err) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="al-error">The live figure could not load (${esc(err.message || err)}).</p>`;
  });
}
