// Chapter X's live plate "Which attention layers carry the painting": Experiment 3 as maps. Every
// setting is drawn as a small map of SDXL's three upsampling blocks, a cell for each attention layer,
// inked where the adapter acts and filled to its scale; up block 2, which has no attention layers, is a
// hatched stub. Each image (a setting at one seed) is its map, set on a chart at its measured change from
// the adapter-off image (across) and its color overlap with the painting (up), framed solid for seed 42
// and dashed for seed 123. The maps with the middle layer of up block 0 on gather far from the
// adapter-off pair; the rest stay near it. A picker of the same maps chooses a setting, whose map is
// drawn large in the docket with its values per seed; 3A's one unrun layer pattern is in the picker,
// marked not run. Left alone, the plate reads the settings one by one.
//
// Drawn in SVG with the page's inks as CSS variables, so both printings come for free. Every number
// and sentence comes from adapter-layer-map-model.js, which the check script tests.
const KIND = "adapter-layer-map";
const VER = new URL(import.meta.url).search;
const M = await import(new URL(`./${KIND}-model.js${VER}`, import.meta.url).href);
const NS = "http://www.w3.org/2000/svg";
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const T = { read: 2900, first: 1300, fade: 320 };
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
  link.href = new URL(`./${KIND}.css${VER}`, import.meta.url).href;
  document.head.append(link);
}

/**
 * A map of the upsampling blocks for a setting: a column per block, a cell per attention layer (layer 1
 * on top), filled from the bottom to the layer's scale (a scale above 1 fills it and doubles its edge);
 * a block without attention layers is a narrow hatched stub. u is the cell's side.
 */
function mapGlyph(setting, u, hatchId, labels = false) {
  const g = svg("g", { class: "lm-map" });
  const eff = setting ? M.effective(setting) : M.BLOCKS.map((b) => new Array(b.layers).fill(0));
  const gap = Math.max(1, u * 0.22), colGap = Math.max(2, u * 0.5), H = 3 * u + 2 * gap;
  let x = 0;
  M.BLOCKS.forEach((b, bi) => {
    if (!b.layers) {
      const w = u * 0.55;
      g.append(svg("rect", { class: "lm-stub", x, y: 0, width: w, height: H, fill: `url(#${hatchId})` }));
      if (labels) g.append(svg("text", { class: "lm-mapl", x: x + w / 2, y: H + 14, "text-anchor": "middle" }, `up ${bi}`));
      x += w;
      return;
    }
    for (let k = 0; k < b.layers; k++) {
      const y = k * (u + gap), s = eff[bi][k];
      g.append(svg("rect", { class: "lm-cell", x, y, width: u, height: u }));
      if (s > 0) {
        const f = M.fillOf(s);
        g.append(svg("rect", { class: "lm-ink", x, y: y + u * (1 - f), width: u, height: u * f }));
        if (M.doubled(s)) g.append(svg("rect", { class: "lm-over", x: x - 1.5, y: y - 1.5, width: u + 3, height: u + 3 }));
      }
      // large maps: the scale in each lit cell, and the layer numbers down the left of the first block
      if (labels && s > 0) g.append(svg("text", { class: `lm-celll${s >= 0.5 ? " is-rev" : ""}`, x: x + u / 2, y: y + u / 2 + 4, "text-anchor": "middle" }, M.scaleWord(s)));
      if (labels && bi === 0) g.append(svg("text", { class: "lm-rowl", x: x - 6, y: y + u / 2 + 4, "text-anchor": "end" }, `layer ${k + 1}`));
    }
    if (labels) g.append(svg("text", { class: "lm-mapl", x: x + u / 2, y: H + 14, "text-anchor": "middle" }, `up ${bi}`));
    x += u + colGap;
  });
  return { g, w: x, h: H };
}

let uid = 0;
for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((err) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="lm-error">The live plate could not load (${esc(err.message || err)}).</p>`;
  });
}

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  // a failed response, a page that is not JSON, or data that cannot be drawn: one plain message
  let data = null;
  try { const res = await fetch(src); if (res.ok) data = await res.json(); } catch { data = null; }
  if (!M.valid(data)) { root.innerHTML = `<p class="lm-error">${esc(M.unavailable)}</p>`; return; }
  const hatch = `${KIND}-hatch-${id}`;
  const order = M.readingOrder(data);
  const off = M.offOf(data);
  // every fixed string the figure prints, from the model
  const Wl = M.words(data);

  root.innerHTML = `
<div class="lm">
  <div class="lm-controls">
    <div class="lm-group"><span class="lm-legend" id="lm-gl-${id}">Experiment</span>
      <div class="lm-radios" role="radiogroup" aria-labelledby="lm-gl-${id}" data-k="group">${M.GROUPS.map((g) => `
        <button type="button" role="radio" data-v="${g.id}"><span>${g.label}</span><small>${esc(g.what)}</small></button>`).join("")}
      </div></div>
  </div>
  <div class="lm-picker" role="radiogroup" aria-label="Setting"></div>
  <div class="lm-body">
    <div class="lm-chartwrap">
      <p class="lm-axisname">${esc(Wl.axis)}</p>
      <svg class="lm-chart" role="img"></svg>
      <p class="lm-key"><span class="lm-k-solid"></span>${esc(Wl.key[0])} <span class="lm-k-dash"></span>${esc(Wl.key[1])} <span class="lm-k-cell"></span>${esc(Wl.key[2])} <span class="lm-k-over"></span>${esc(Wl.key[3])} <span class="lm-k-stub"></span>${esc(Wl.key[4])}</p>
      <p class="lm-hint">${esc(Wl.hint)}</p>
    </div>
    <aside class="lm-docket">
      <svg class="lm-big" aria-hidden="true"></svg>
      <div class="lm-dtext">
        <p class="lm-name"></p>
        <table class="lm-table"><thead><tr><th scope="col">Seed</th><th scope="col">change from off</th><th scope="col">overlap</th></tr></thead><tbody></tbody></table>
      </div>
    </aside>
  </div>
  <p class="lm-say lm-saysetting"></p>
  <p class="lm-say lm-saygroup"></p>
  <p class="lm-status" aria-hidden="true"></p>
  <p class="vh lm-live" aria-live="polite"></p>
  <div class="lm-notes">
    <p>${Wl.notes}</p>
    <p class="lm-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const chart = $(".lm-chart"), big = $(".lm-big"), picker = $(".lm-picker"), statusEl = $(".lm-status"), live = $(".lm-live");
  const groupG = $('.lm-radios[data-k="group"]');
  const st = { group: "3a", sel: null, touched: false, held: false, visible: false, timer: 0, tourAt: 0, printed: false };
  st.sel = M.groupSettings(data, "3a").find((s) => M.isDefault(s)).id;

  // one hatch pattern for the whole plate, with an ID no other plate uses
  {
    const holder = svg("svg", { class: "lm-defs", width: 0, height: 0, "aria-hidden": "true" });
    const d = svg("defs"), p = svg("pattern", { id: hatch, width: 4, height: 4, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    p.append(svg("line", { class: "lm-hatchline", x1: 0, y1: 0, x2: 0, y2: 4 }));
    d.append(p);
    holder.append(d);
    root.querySelector(".lm").prepend(holder);
  }

  // ---------------------------------------------------------------- controls
  function setGroupRadios() {
    groupG.querySelectorAll("button").forEach((b) => { const on = b.dataset.v === st.group; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; });
  }
  groupG.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; touch(); setGroup(b.dataset.v); });
  const arrows = (g) => g.addEventListener("keydown", (e) => {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!d) return;
    const bs = [...g.querySelectorAll("button:not([aria-disabled='true'])")], i = bs.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    const nx = bs[(i + d + bs.length) % bs.length];
    nx.click(); nx.focus();
  });
  arrows(groupG);
  arrows(picker);
  picker.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.getAttribute("aria-disabled") === "true") return;
    touch();
    setSetting(b.dataset.v, true);
  });

  /** The picker: the adapter-off control, the group's settings, and 3A's unrun pattern. */
  function drawPicker() {
    const items = [off, ...M.groupSettings(data, st.group).filter((s) => !s.off)];
    picker.innerHTML = "";
    for (const s of items) {
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("role", "radio"); b.dataset.v = s.id;
      const sv = svg("svg", { class: "lm-pglyph", "aria-hidden": "true" });
      const m = mapGlyph(s, 7, hatch);
      sv.setAttribute("viewBox", `-2 -2 ${m.w + 4} ${m.h + 4}`); sv.setAttribute("width", m.w + 4); sv.setAttribute("height", m.h + 4);
      sv.append(m.g);
      b.append(sv);
      const t = document.createElement("span");
      t.textContent = M.labelWithDefault(s);
      b.append(t);
      picker.append(b);
    }
    if (st.group === "3a") for (const p of M.notRun3A(data)) {
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("role", "radio"); b.setAttribute("aria-disabled", "true"); b.className = "is-notrun";
      const fake = { config: { block_0: p.split("").map(Number) } };
      const sv = svg("svg", { class: "lm-pglyph", "aria-hidden": "true" });
      const m = mapGlyph(fake, 7, hatch);
      sv.setAttribute("viewBox", `-2 -2 ${m.w + 4} ${m.h + 4}`); sv.setAttribute("width", m.w + 4); sv.setAttribute("height", m.h + 4);
      sv.append(m.g);
      b.append(sv);
      const t = document.createElement("span");
      t.textContent = "not run";
      b.append(t);
      b.title = M.sayNotRun(p);
      b.setAttribute("aria-label", M.sayNotRun(p));
      picker.append(b);
    }
    markPicker();
  }
  function markPicker() {
    picker.querySelectorAll("button").forEach((b) => { const on = b.dataset.v === st.sel; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; });
  }

  // ---------------------------------------------------------------- the chart: every image as its map
  let geo = null;
  function drawChart(fade) {
    const W = chart.clientWidth || 440, phone = W < 420;
    const { H, L, R, top, bot, offY, x, y } = M.chartScale(W, phone);
    geo = { x, y, L, R, top, bot, pts: [] };
    chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
    chart.setAttribute("height", H);
    chart.replaceChildren();
    const grid = svg("g", { class: "lm-grid" });
    for (let v = 0; v <= M.X_MAX; v += 10) {
      grid.append(svg("line", { class: v ? "lm-gl" : "lm-base", x1: x(v), x2: x(v), y1: top, y2: bot }));
      grid.append(svg("text", { class: "lm-fig", x: x(v), y: bot + 16, "text-anchor": "middle" }, String(v)));
    }
    for (let k = 1; k <= 5; k++) {
      const v = k / 10;
      grid.append(svg("line", { class: k === 1 ? "lm-base" : "lm-gl", x1: L, x2: R, y1: y(v), y2: y(v) }));
      grid.append(svg("text", { class: "lm-fig", x: L - 6, y: y(v) + 3.5, "text-anchor": "end" }, M.dec(v, 1)));
    }
    chart.append(grid);
    // the group's images, and the adapter-off pair; the chosen setting's pair joined, on top
    const shown = [off, ...M.groupSettings(data, st.group).filter((s) => !s.off)];
    const marks = svg("g", { class: "lm-marks" }), sel = shown.find((s) => s.id === st.sel);
    const u = phone ? 4.6 : 6;
    const place = (s) => s.images.filter((i) => i.change !== null).map((i) => ({ s, i, cx: x(i.change), cy: y(i.overlap) }));
    const items = shown.flatMap(place);
    if (sel) {
      const pts = place(sel);
      if (pts.length === 2) marks.append(svg("line", { class: "lm-pair", x1: pts[0].cx, y1: pts[0].cy, x2: pts[1].cx, y2: pts[1].cy }));
    }
    geo.pts = items.map((it) => ({ key: `${it.s.id}|${it.i.seed}`, id: it.s.id, cx: it.cx, cy: it.cy }));
    for (const it of items.sort((a, b) => (a.s === sel) - (b.s === sel))) {
      const m = mapGlyph(it.s, u, hatch);
      const gg = svg("g", { class: `lm-img${it.s === sel ? " is-on" : ""}${it.s.off ? " is-off" : ""}`, "data-id": it.s.id, "data-seed": it.i.seed, transform: `translate(${(it.cx - m.w / 2).toFixed(2)},${(it.cy - m.h / 2).toFixed(2)})` });
      gg.append(svg("rect", { class: `lm-frame${it.i.seed === 123 ? " is-dash" : ""}`, x: -3, y: -3, width: m.w + 6, height: m.h + 6 }));
      gg.append(m.g);
      // the measured point itself, at the center
      gg.append(svg("circle", { class: "lm-pt", cx: m.w / 2, cy: m.h / 2, r: 1.2 }));
      marks.append(gg);
    }
    chart.append(marks);
    // the shared control, named under the axis at 0, where its pair stands (each is 0 from itself), so the
    // name never runs under another map
    chart.append(svg("text", { class: "lm-offl", x: x(0) - 4, y: offY }, M.OFF_LABEL));
    if (fade && !reduced.matches) marks.animate([{ opacity: 0 }, { opacity: 1 }], { duration: T.fade, easing: "ease-out" });
    chart.setAttribute("aria-label", `${M.GROUPS.find((g) => g.id === st.group).label} and the adapter-off images: ${M.sayGroup(data, st.group)}`);
  }

  // ---------------------------------------------------------------- the docket: the chosen setting's map, large
  function drawDocket() {
    const s = M.settingOf(data, st.sel);
    big.replaceChildren();
    const m = mapGlyph(s, 26, hatch, true);
    big.setAttribute("viewBox", `-50 -4 ${m.w + 54} ${m.h + 26}`);
    big.setAttribute("width", m.w + 54); big.setAttribute("height", m.h + 26);
    big.append(m.g);
    $(".lm-name").textContent = M.labelWithDefault(s);
    $(".lm-table tbody").innerHTML = s.images.map((i) => `<tr><th scope="row">${i.seed}</th><td>${i.change === null ? "no off image" : esc(M.fmtChange(i.change))}</td><td>${esc(M.fmtOverlap(i.overlap))}</td></tr>`).join("");
    $(".lm-saysetting").textContent = M.saySetting(data, s);
    $(".lm-saygroup").textContent = M.sayGroup(data, st.group);
  }

  // ---------------------------------------------------------------- changes
  function setGroup(g, quiet) {
    if (g === st.group) return;
    resetCycle();
    st.group = g;
    const ss = M.groupSettings(data, g);
    if (!ss.some((s) => s.id === st.sel) && st.sel !== off.id) st.sel = (ss.find((s) => M.isDefault(s)) || ss[0]).id;
    setGroupRadios(); drawPicker(); drawChart(true); drawDocket();
    if (!quiet) say(M.announceGroup(data, g, M.settingOf(data, st.sel)));
  }
  function setSetting(sid, loud, fromChart) {
    if (!fromChart) resetCycle();
    if (sid === st.sel) return;
    st.sel = sid;
    markPicker(); drawChart(false); drawDocket();
    if (loud) say(M.announce(data, M.settingOf(data, sid)));
  }
  // one announcement at a time: a newer choice cancels a pending one, and only the settled choice is read
  function say(text) { if (!st.touched) return; clearTimeout(st.sayT); st.sayT = setTimeout(() => { live.textContent = text; }, 250); }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    statusEl.textContent = "Choose a setting, or use the arrow keys in the row of maps, to read another.";
  }
  root.addEventListener("pointerdown", touch);
  // a tap on a map in the chart chooses its setting
  let lastPick = null, lastAt = null;
  chart.addEventListener("click", (e) => {
    const r = chart.getBoundingClientRect(), k = (chart.viewBox.baseVal.width || r.width) / r.width;
    const px = (e.clientX - r.left) * k, py = (e.clientY - r.top) * k;
    // a tap somewhere new starts a new cycle at the nearest point
    if (!lastAt || Math.hypot(px - lastAt[0], py - lastAt[1]) > 4) lastPick = null;
    const p = M.pickNearest(geo.pts, px, py, lastPick, 8);
    if (!p || Math.hypot(p.cx - px, p.cy - py) > 24) return;
    touch();
    lastPick = p.key; lastAt = [px, py];
    setSetting(p.id, true, true);
  });
  const resetCycle = () => { lastPick = null; lastAt = null; };
  // the plate holds still while a pointer is over it or focus is inside it
  const hold = (on) => { st.held = on; if (on) { clearTimeout(st.timer); st.timer = 0; } else wake(); };
  root.addEventListener("pointerenter", () => hold(true));
  root.addEventListener("pointerleave", () => { if (!root.contains(document.activeElement)) hold(false); });
  root.addEventListener("focusin", () => hold(true));
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget) && !root.matches(":hover")) hold(false); });

  // ---------------------------------------------------------------- alive: the settings one by one
  function readNext() {
    st.timer = 0;
    if (st.touched || st.held || reduced.matches || !st.visible || document.hidden) return;
    st.tourAt = (st.tourAt + 1) % order.length;
    const nx = order[st.tourAt];
    if (nx.group !== st.group) setGroup(nx.group, true);
    setSetting(nx.id, false);
    schedule(T.read);
  }
  function schedule(ms) { clearTimeout(st.timer); if (st.touched || st.held || reduced.matches) return; st.timer = setTimeout(readNext, ms); }
  function wake() {
    if (st.touched || st.held || reduced.matches) return;
    if (st.visible && !document.hidden) { if (!st.timer) schedule(T.first); } else { clearTimeout(st.timer); st.timer = 0; }
  }
  new IntersectionObserver((es) => {
    st.visible = es[es.length - 1].isIntersecting;
    if (st.visible && !st.printed) { st.printed = true; drawChart(true); }
    wake();
  }, { threshold: 0.2 }).observe(chart);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => {
    if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; statusEl.textContent = ""; for (const a of root.getAnimations({ subtree: true })) a.finish(); }
    else wake();
  });
  let lastW = 0;
  new ResizeObserver(() => { const w = chart.clientWidth; if (w !== lastW) { lastW = w; drawChart(false); } }).observe(chart);
  new MutationObserver(() => drawChart(false)).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawChart(false));

  // ---------------------------------------------------------------- first print: 3A, the default
  st.tourAt = order.findIndex((o) => o.id === st.sel && o.group === "3a");
  setGroupRadios();
  drawPicker();
  drawChart(false);
  drawDocket();
  if (!reduced.matches) statusEl.textContent = "Reading the settings one by one · choose one to take over";
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".lm-checked").textContent = c.line;
  }).catch(() => {});
}
