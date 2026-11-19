// Chapter IX's live plate "Each photo's true captions, set at CLIP's score": a weight waterfall. One of
// the study's photos sits beside its true captions, L1 to L4 (three where it has no L3), each set in the display face at the type
// weight its fixed-arm margin gives it, so a caption CLIP scores higher prints heavier. Under them, a
// line gauge carries the four margins as the level numerals, with the chosen step bracketed in the
// chapter's ink. Below, every photo of the step is a square in a swarm on one axis of paired change,
// beside the study's mean change and its 95% interval: a tap on a square sets that photo's captions.
// Until the reader touches it, the plate reads a few photos of each step on its own, from the largest
// rise to the largest fall, and moves on to the next step.
//
// Drawn in HTML and SVG with the page's inks as CSS variables, so both printings come for free.
// Every number and sentence comes from clip-waterfall-model.js, which the check script tests.
const KIND = "clip-waterfall";
const VER = new URL(import.meta.url).search;
const M = await import(new URL(`./${KIND}-model.js${VER}`, import.meta.url).href);
const NS = "http://www.w3.org/2000/svg";
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

{
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = new URL(`./${KIND}.css${VER}`, import.meta.url).href;
  document.head.append(link);
}

// timings, in milliseconds
const T = { read: 3600, first: 1400, fade: 360, stepPause: 1200 };
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const svg = (tag, attrs = {}) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};

let uid = 0;
for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((err) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="cw-error">The live plate could not load (${esc(err.message || err)}).</p>`;
  });
}

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  // a failed response, a page that is not JSON, or data that cannot be drawn: one plain message
  let data = null;
  try { const res = await fetch(src); if (res.ok) data = await res.json(); } catch { data = null; }
  if (!M.valid(data)) { root.innerHTML = `<p class="cw-error">${esc(M.unavailable)}</p>`; return; }
  const S = M.shape(data);
  const G = M.gaugeRange(S), C = M.changeRange(S);
  const mediaUrl = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;
  const levels = data.levels;
  // every fixed string the plate prints, from the model
  const Wd = M.words(S);

  root.innerHTML = `
<div class="cw">
  <div class="cw-controls">
    <div class="cw-group"><span class="cw-legend" id="cw-ml-${id}">Model</span>
      <div class="cw-radios" role="radiogroup" aria-labelledby="cw-ml-${id}" data-k="model">${data.models.map((m) => `
        <button type="button" role="radio" data-v="${m.key}"><span>${esc(m.label.replace(/ \(.*/, ""))}</span><small>${esc(m.label.replace(/.*\((.*)\)/, "$1"))}</small></button>`).join("")}
      </div></div>
    <div class="cw-group"><span class="cw-legend" id="cw-sl-${id}">Step</span>
      <div class="cw-radios cw-steps" role="radiogroup" aria-labelledby="cw-sl-${id}" data-k="step">${data.steps.map(([a, b], i) => `
        <button type="button" role="radio" data-v="${i}" aria-label="${a} to ${b}"><span>${a}<i aria-hidden="true">→</i>${b}</span></button>`).join("")}
      </div></div>
  </div>
  <div class="cw-specimen">
    <figure class="cw-photo">
      <div class="cw-box"><div class="cw-frame"><img alt="" decoding="async"><span class="cw-crop" aria-hidden="true"></span><span class="cw-wait" aria-hidden="true"></span></div></div>
      <figcaption class="cw-credit"></figcaption>
    </figure>
    <div class="cw-fallwrap">
      <ol class="cw-fall" aria-label="The photo's true captions, one per level">${levels.map((L, i) => `
        <li class="cw-line" data-li="${i}"><span class="cw-lv"><b>${L.id}</b> ${esc(L.name)}</span><span class="cw-m"></span><span class="cw-cap"></span></li>`).join("")}
      </ol>
      <div class="cw-key" aria-hidden="true">${M.weightKey(G.hi).map((k) => `<span><b style="font-variation-settings:'opsz' 24,'wght' ${k.w}">Aa</b><i>${M.dec(k.m, 0)}</i></span>`).join("")}</div>
      <p class="cw-keysay">${esc(M.sayKey(G.hi))}</p>
    </div>
  </div>
  <div class="cw-gaugewrap"><svg class="cw-gauge" aria-hidden="true"></svg>
    <p class="cw-axisname">${esc(Wd.axis)}</p></div>
  <div class="cw-swarmhead">
    <p class="cw-swarmtitle"></p>
    <div class="cw-namedbox"><button type="button" class="cw-named" aria-pressed="false" aria-describedby="cw-nw-${id}">${esc(Wd.named)}</button>
      <p class="cw-namedwhy" id="cw-nw-${id}" hidden></p></div>
  </div>
  <div class="cw-swarmwrap" tabindex="0" role="group"><svg class="cw-swarm"></svg></div>
  <p class="cw-swarmaxis">${esc(Wd.swarmAxis)}</p>
  <p class="cw-say cw-saystep"></p>
  <p class="cw-say cw-sayphoto"></p>
  <p class="cw-status" aria-hidden="true"></p>
  <p class="vh cw-live" aria-live="polite"></p>
  <div class="cw-notes">
    <p>${esc(Wd.notes[0])}</p>
    <p>${esc(Wd.notes[1])}</p>
    <p class="cw-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const img = $(".cw-frame img"), frame = $(".cw-frame"), box = $(".cw-box"), crop = $(".cw-crop");
  const lines = [...root.querySelectorAll(".cw-line")];
  const gauge = $(".cw-gauge"), sw = $(".cw-swarm"), swWrap = $(".cw-swarmwrap");
  const namedBtn = $(".cw-named"), namedWhy = $(".cw-namedwhy"), statusEl = $(".cw-status"), sayPhotoEl = $(".cw-sayphoto"), live = $(".cw-live"), wait = $(".cw-wait");
  const groups = Object.fromEntries([...root.querySelectorAll(".cw-radios")].map((g) => [g.dataset.k, g]));

  // ---------------------------------------------------------------- state
  const startPhoto = S.byId[data.explainer] ? data.explainer : data.photos[0].id;
  // the first print's ink-in, on the page's clock; every change of weights stops it
  const ink = M.inkIn(root.classList, {
    frame: (f) => requestAnimationFrame(f), cancelFrame: (h) => cancelAnimationFrame(h),
    timer: (f, ms) => setTimeout(f, ms), clearTimer: (h) => clearTimeout(h),
  });
  const st = {
    model: M.START.model, step: M.START.step, subset: M.START.subset, photo: startPhoto,
    touched: false, visible: false, held: false, timer: 0, tourAt: 0, tourIds: [], printed: false, rounds: 0,
  };

  // ---------------------------------------------------------------- controls
  function setRadios() {
    for (const [k, g] of Object.entries(groups)) {
      const want = String(k === "model" ? st.model : st.step);
      g.querySelectorAll("button").forEach((b) => {
        const on = b.dataset.v === want;
        b.setAttribute("aria-checked", String(on));
        b.tabIndex = on ? 0 : -1;
      });
    }
    const can = M.touchesL3(S, st.step);
    namedBtn.disabled = !can;
    namedBtn.setAttribute("aria-pressed", String(can && st.subset === "unnamed"));
    // why the key is off, printed under it: a phone shows no tooltip
    namedWhy.hidden = can;
    namedWhy.textContent = can ? "" : M.namedWhy(S, st.step);
  }
  for (const g of Object.values(groups)) {
    g.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      touch();
      if (g.dataset.k === "model") setModel(b.dataset.v);
      else setStep(Number(b.dataset.v));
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
  namedBtn.addEventListener("click", () => {
    if (namedBtn.disabled) return;
    touch();
    st.subset = st.subset === "unnamed" ? "all" : "unnamed";
    setRadios();
    drawSwarm();
    sayAll();
    say(M.announceStep(S, st.model, st.step, st.subset));
  });

  // ---------------------------------------------------------------- the specimen: photo and waterfall
  let photoReq = 0;
  function fitPhoto() {
    const p = S.byId[st.photo];
    const W = box.clientWidth || 300, H = box.clientHeight || 220;
    const k = Math.min(W / p.w, H / p.h);
    frame.style.width = `${Math.round(p.w * k)}px`;
    frame.style.height = `${Math.round(p.h * k)}px`;
    // CLIP's view: the short side scaled to 224 and the center square cropped
    const s = Math.min(p.w, p.h);
    Object.assign(crop.style, { left: `${(100 * (p.w - s)) / 2 / p.w}%`, top: `${(100 * (p.h - s)) / 2 / p.h}%`, width: `${(100 * s) / p.w}%`, height: `${(100 * s) / p.h}%` });
  }
  function setPhotoImage() {
    const p = S.byId[st.photo];
    const req = ++photoReq;
    // the old photo goes at once: the captions and credit beside it already belong to the new one
    frame.classList.add("is-waiting");
    img.removeAttribute("src");
    img.alt = "";
    wait.textContent = `Loading ${p.id}`;
    fitPhoto();
    const next = new Image();
    next.decoding = "async";
    next.onload = () => {
      if (req !== photoReq) return;
      img.src = next.src;
      img.alt = `${p.id}, the photo whose captions are set beside it`;
      frame.classList.remove("is-waiting");
      if (!reduced.matches) img.animate([{ opacity: 0.25 }, { opacity: 1 }], { duration: 380, easing: "ease-out" });
    };
    next.onerror = () => { if (req === photoReq) wait.textContent = `${p.id} did not load`; };
    next.src = mediaUrl(p.media);
    $(".cw-credit").innerHTML = `<span class="cw-pid">${esc(p.id)}</span> <span>Photo: <a href="${esc(p.link)}" rel="noopener">${esc(p.photographer)}</a>, Unsplash</span>`;
  }
  function setWaterfall() {
    const p = S.byId[st.photo], step = M.stepOf(S, st.step);
    // a new weight is set at once: only the first print eases, and any change cancels it (and anything it
    // still has queued), so no caption passes through weights that are no photo's margin
    ink.stop();
    lines.forEach((li, i) => {
      const m = M.margin(p, st.model, i), cap = p.captions[i];
      li.classList.toggle("is-none", m === null);
      li.classList.toggle("is-step", i === step.a || i === step.b);
      li.querySelector(".cw-cap").textContent = cap === null ? `no ${levels[i].name} caption for this photo` : cap;
      li.querySelector(".cw-m").textContent = m === null ? "none" : M.v2(m);
      const w = m === null ? M.W_MIN : M.weightOf(m, G.hi);
      li.querySelector(".cw-cap").style.setProperty("--w", w.toFixed(1));
      li.setAttribute("aria-label", M.captionLabel(S, p, i, st.model));
    });
  }

  // ---------------------------------------------------------------- the gauge: one photo's four margins
  function drawGauge() {
    const p = S.byId[st.photo], step = M.stepOf(S, st.step);
    const W = gauge.clientWidth || 600;
    const { phone, H, L, R, base, x, rowY, labelY } = M.gaugeFrame(S, W);
    gauge.setAttribute("viewBox", `0 0 ${W} ${H}`);
    gauge.setAttribute("height", H);
    gauge.replaceChildren();
    // the rule: a printer's line gauge, a tick every logit and a figure every five
    gauge.append(svg("line", { class: "cw-g-rule", x1: L, x2: R, y1: base, y2: base }));
    for (let m = G.lo; m <= G.hi; m++) {
      const big = m % 5 === 0;
      gauge.append(svg("line", { class: big ? "cw-g-tick is-big" : "cw-g-tick", x1: x(m), x2: x(m), y1: base, y2: base + (big ? 7 : 4) }));
      if (big) {
        const t = svg("text", { class: "cw-g-fig", x: x(m), y: base + 18, "text-anchor": "middle" });
        t.textContent = M.dec(m, 0);
        gauge.append(t);
      }
    }
    // zero: a tie with the best false caption
    gauge.append(svg("line", { class: "cw-g-zero", x1: x(0), x2: x(0), y1: labelY + 6, y2: base }));
    // the four margins, each as its level numeral at its weight, raised a row where two would touch
    const ms = levels.map((_, i) => M.margin(p, st.model, i));
    const xs = ms.map((m) => (m === null ? null : x(m)));
    const rows = M.gaugeRows(xs, phone ? 13 : 15);
    // the step's bracket, in the chapter's ink, where the photo has both captions; the step's label in
    // every case, so a photo with no L3 caption says why it has no bracket
    const a = ms[step.a], b = ms[step.b];
    if (a !== null && b !== null) {
      const y = base - 3;
      gauge.append(svg("line", { class: "cw-g-step", x1: x(a), x2: x(b), y1: y, y2: y }));
    }
    const lbl = svg("text", { class: "cw-g-stepfig", x: R, y: labelY, "text-anchor": "end" });
    lbl.textContent = M.gaugeLabel(S, p, st.model, st.step);
    gauge.append(lbl);
    ms.forEach((m, i) => {
      if (m === null) return;
      const on = i === step.a || i === step.b;
      gauge.append(svg("line", { class: on ? "cw-g-lead is-on" : "cw-g-lead", x1: xs[i], x2: xs[i], y1: rowY(rows[i]) + 2, y2: base }));
      const t = svg("text", { class: on ? "cw-g-num is-on" : "cw-g-num", x: xs[i], y: rowY(rows[i]), "text-anchor": "middle" });
      t.style.fontVariationSettings = `'opsz' 24, 'wght' ${M.weightOf(m, G.hi).toFixed(0)}`;
      t.textContent = String(i + 1);
      gauge.append(t);
    });
  }

  // ---------------------------------------------------------------- the swarm: every photo's change
  let swGeo = null;
  function swarmGeometry() {
    const W = swWrap.clientWidth || 600, phone = W < 520;
    const size = phone ? 6 : 8, gap = phone ? 1 : 1.5, L = 12, R = W - 12;
    const x = (d) => L + ((d - C.lo) / (C.hi - C.lo)) * (R - L);
    // one height for every model, step, and subset, so the plate never jumps
    let rowsMax = 0;
    for (const m of data.models) for (let i = 0; i < data.steps.length; i++) for (const sub of ["all", "unnamed"]) {
      if (sub === "unnamed" && !M.touchesL3(S, i)) continue;
      const lay = M.swarm(M.stepValues(S, m.key, i, sub), x, size, gap);
      rowsMax = Math.max(rowsMax, ...Object.values(lay));
    }
    const top = 46, base = top + (rowsMax + 1) * (size + gap) + 8;
    return { W, phone, size, gap, L, R, x, base, H: base + 30, top };
  }
  function layout() {
    const vals = M.stepValues(S, st.model, st.step, st.subset);
    const lay = M.swarm(vals, swGeo.x, swGeo.size, swGeo.gap);
    const out = {};
    for (const v of vals) out[v.id] = { x: swGeo.x(v.d), y: swGeo.base - 4 - (lay[v.id] + 0.5) * (swGeo.size + swGeo.gap), d: v.d, named: v.named };
    return { vals, out };
  }
  const squares = new Map();
  function drawSwarm(fade = true) {
    swGeo = swarmGeometry();
    const g = swGeo;
    sw.setAttribute("viewBox", `0 0 ${g.W} ${g.H}`);
    sw.setAttribute("height", g.H);
    const { vals, out } = layout();
    const row = M.contrastOf(S, st.model, st.step, st.subset);
    const step = M.stepOf(S, st.step);
    // the frame: the study's interval and mean, zero, and the axis
    let back = sw.querySelector(".cw-s-back");
    if (!back) { back = svg("g", { class: "cw-s-back" }); sw.append(back); }
    back.replaceChildren();
    back.append(svg("rect", { class: "cw-s-ci", x: g.x(row.lo), y: g.top - 4, width: g.x(row.hi) - g.x(row.lo), height: g.base - g.top + 4 }));
    back.append(svg("line", { class: "cw-s-mean", x1: g.x(row.mean), x2: g.x(row.mean), y1: g.top - 4, y2: g.base }));
    back.append(svg("line", { class: "cw-s-zero", x1: g.x(0), x2: g.x(0), y1: g.top - 4, y2: g.base }));
    back.append(svg("line", { class: "cw-s-axis", x1: g.L, x2: g.R, y1: g.base, y2: g.base }));
    for (let d = C.lo; d <= C.hi; d++) {
      const big = d % 4 === 0;
      back.append(svg("line", { class: "cw-s-tick", x1: g.x(d), x2: g.x(d), y1: g.base, y2: g.base + (big ? 6 : 3) }));
      if (big) {
        const t = svg("text", { class: "cw-s-fig", x: g.x(d), y: g.base + 18, "text-anchor": "middle" });
        t.textContent = d > 0 ? `+${d}` : M.dec(d, 0);
        back.append(t);
      }
    }
    // zero: which way is a rise
    const fell = svg("text", { class: "cw-s-zerol", x: g.x(0) - 6, y: g.top - 9, "text-anchor": "end" });
    fell.textContent = "← fell";
    const rose = svg("text", { class: "cw-s-zerol", x: g.x(0) + 6, y: g.top - 9 });
    rose.textContent = "rose →";
    back.append(fell, rose);
    // the study's mean and interval, on a row of their own, kept inside the plate
    const ml = svg("text", { class: "cw-s-meanl", x: g.x(row.mean), y: 12, "text-anchor": "middle" });
    ml.textContent = `mean ${M.sg2(row.mean)} · 95% interval ${M.v2(row.lo)} to ${M.v2(row.hi)}`;
    back.append(ml);
    const mlw = ml.getComputedTextLength ? ml.getComputedTextLength() : 200;
    const mx = Math.max(g.L + mlw / 2, Math.min(g.R - mlw / 2, g.x(row.mean)));
    ml.setAttribute("x", mx.toFixed(1));
    // the lead stops short of the row that says which way is a rise
    back.append(svg("line", { class: "cw-s-meanlead", x1: g.x(row.mean), x2: g.x(row.mean), y1: 17, y2: g.top - 20 }));

    // the squares: drawn afresh at their measured places for every change, so none ever stands
    // between two measured values; squares that join the swarm fade in
    let front = sw.querySelector(".cw-s-front");
    if (!front) { front = svg("g", { class: "cw-s-front" }); sw.append(front); }
    front.replaceChildren();
    const touchL3 = M.touchesL3(S, st.step), was = st.shown || new Set(), fresh = [];
    for (const v of vals) {
      const o = out[v.id];
      const el = svg("rect", { class: `cw-s-sq${touchL3 && v.named ? " is-open" : ""}`, x: (o.x - g.size / 2).toFixed(2), y: (o.y - g.size / 2).toFixed(2), width: g.size, height: g.size });
      el.dataset.id = v.id;
      front.append(el);
      if (!was.has(v.id)) fresh.push(el);
    }
    st.shown = new Set(vals.map((v) => v.id));
    if (fade && !reduced.matches && was.size) for (const el of fresh) el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: T.fade, easing: "ease-out" });
    let cur = sw.querySelector(".cw-s-cursor");
    if (!cur) {
      cur = svg("g", { class: "cw-s-cursor" });
      cur.append(svg("line", { class: "cw-s-curline" }), svg("path", { class: "cw-s-caret" }));
      sw.append(cur);
    }
    markSelected();
    const t = M.swarmTitle(S, st.model, st.step, st.subset);
    $(".cw-swarmtitle").innerHTML = `<b>${esc(t.title)}</b> <span>${esc(t.sub)}</span>`;
    swWrap.setAttribute("aria-label", `${t.title}. Use the left and right arrow keys to read the photos, from the largest rise to the largest fall.`);
  }
  /** The selected square on top, ringed, with a cursor down to its place on the axis. */
  function markSelected() {
    const front = sw.querySelector(".cw-s-front"), cur = sw.querySelector(".cw-s-cursor");
    if (!front || !cur) return;
    let on = null;
    for (const el of front.children) { const is = el.dataset.id === st.photo; el.classList.toggle("is-on", is); if (is) on = el; }
    if (on) front.append(on);
    cur.style.display = on ? "" : "none";
    if (!on) return;
    const g = swGeo, x = Number(on.getAttribute("x")) + g.size / 2, y = Number(on.getAttribute("y")) + g.size / 2, [line, caret] = cur.children;
    line.setAttribute("x1", x); line.setAttribute("x2", x); line.setAttribute("y1", y + g.size / 2 + 2); line.setAttribute("y2", g.base + 3);
    caret.setAttribute("d", `M${x - 5},${g.base + 11} L${x + 5},${g.base + 11} L${x},${g.base + 4} Z`);
  }

  // ---------------------------------------------------------------- words
  function sayAll() {
    $(".cw-saystep").textContent = M.sayStep(S, st.model, st.step, st.subset);
    sayPhotoEl.textContent = M.sayPhoto(S, st.photo, st.model, st.step, st.subset);
  }

  // ---------------------------------------------------------------- changes
  function setPhoto(pid) {
    if (pid === st.photo) return;
    st.photo = pid;
    setPhotoImage();
    setWaterfall();
    drawGauge();
    markSelected();
    sayAll();
  }
  function setModel(key) {
    if (key === st.model) return;
    st.model = key;
    setRadios();
    setWaterfall();
    drawGauge();
    drawSwarm();
    sayAll();
    if (st.touched) say(M.announceStep(S, st.model, st.step, st.subset));
  }
  function setStep(i) {
    if (i === st.step) return;
    st.step = i;
    if (!M.touchesL3(S, i)) st.subset = "all";
    setRadios();
    setWaterfall();
    drawGauge();
    drawSwarm();
    sayAll();
    if (st.touched) say(M.announceStep(S, st.model, st.step, st.subset));
  }
  /** One short announcement per discrete change (the tour, before a touch, announces nothing). */
  // one announcement at a time: a newer state cancels a pending one, and only the settled state is read
  function say(text) { clearTimeout(st.sayT); st.sayT = setTimeout(() => { live.textContent = text; }, 250); }

  // ---------------------------------------------------------------- the reader's hand on the swarm
  const currentIds = () => M.order(M.stepValues(S, st.model, st.step, st.subset));
  function pick(e) {
    const r = sw.getBoundingClientRect();
    const k = swGeo.W / r.width;
    const px = (e.clientX - r.left) * k, py = (e.clientY - r.top) * k;
    const { out } = layout();
    let best = null, bd = Infinity;
    for (const [pid, o] of Object.entries(out)) {
      const d = (o.x - px) ** 2 + 0.35 * (o.y - py) ** 2;
      if (d < bd) { bd = d; best = pid; }
    }
    if (best) setPhoto(best);
  }
  let dragging = false;
  swWrap.addEventListener("pointerdown", (e) => { touch(); dragging = true; try { swWrap.setPointerCapture(e.pointerId); } catch { /* a pointer the browser no longer tracks */ } pick(e); });
  swWrap.addEventListener("pointermove", (e) => { if (dragging) pick(e); });
  // a drag announces where it ends, once
  const stopDrag = () => { if (dragging) say(M.announcePhoto(S, st.photo, st.model, st.step, st.subset)); dragging = false; };
  swWrap.addEventListener("pointerup", stopDrag);
  swWrap.addEventListener("pointercancel", stopDrag);
  swWrap.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    touch();
    setPhoto(M.move(currentIds(), st.photo, e.key));
    say(M.announcePhoto(S, st.photo, st.model, st.step, st.subset));
  });

  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    statusEl.textContent = M.STATUS.touched;
  }
  root.addEventListener("pointerdown", touch);
  // the plate holds still while a pointer is over it or focus is inside it
  const hold = (on) => { st.held = on; if (on) { clearTimeout(st.timer); st.timer = 0; } else wake(); };
  root.addEventListener("pointerenter", () => hold(true));
  root.addEventListener("pointerleave", () => { if (!root.contains(document.activeElement)) hold(false); });
  root.addEventListener("focusin", () => hold(true));
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget) && !root.matches(":hover")) hold(false); });

  // ---------------------------------------------------------------- alive: a few photos of each step, then the next step
  function readNext() {
    st.timer = 0;
    if (st.touched || st.held || reduced.matches || !st.visible || document.hidden) return;
    if (st.tourAt < st.tourIds.length) {
      setPhoto(st.tourIds[st.tourAt++]);
      preload(st.tourIds[st.tourAt]);
      schedule(T.read);
      return;
    }
    // the step is read: the next step, and after all three, the next model
    let next = (st.step + 1) % data.steps.length;
    if (next === 0) {
      st.rounds++;
      const ms = data.models.map((m) => m.key);
      setModel(ms[(ms.indexOf(st.model) + 1) % ms.length]);
    }
    setStep(next);
    st.tourIds = M.tour(M.stepValues(S, st.model, st.step, st.subset));
    st.tourAt = 0;
    schedule(T.stepPause);
  }
  function preload(pid) {
    if (!pid) return;
    const im = new Image();
    im.src = mediaUrl(S.byId[pid].media);
  }
  function schedule(ms) {
    clearTimeout(st.timer);
    if (st.touched || st.held || reduced.matches) return;
    st.timer = setTimeout(readNext, ms);
  }
  function wake() {
    if (st.touched || st.held || reduced.matches) return;
    if (st.visible && !document.hidden) { if (!st.timer) schedule(T.first); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }
  new IntersectionObserver((es) => {
    st.visible = es[es.length - 1].isIntersecting;
    // the first impression: the captions ink in from the lightest weight to CLIP's
    if (st.visible && !st.printed) {
      st.printed = true;
      if (!reduced.matches) ink.start();
    }
    wake();
  }, { threshold: 0.25 }).observe(root);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-animation: everything goes to its final state at once
  reduced.addEventListener("change", () => {
    if (reduced.matches) {
      clearTimeout(st.timer); st.timer = 0; statusEl.textContent = "";
      ink.stop();
      for (const a of root.getAnimations({ subtree: true })) a.finish();
    } else wake();
  });

  // redraw on a new width or a new printing (the SVG takes its inks from the page, so this only re-measures)
  let lastW = 0;
  new ResizeObserver(() => {
    const w = root.clientWidth;
    if (w === lastW) return;
    lastW = w;
    fitPhoto();
    drawGauge();
    drawSwarm(false);
  }).observe(root);
  const repaint = () => { drawGauge(); drawSwarm(false); };
  new MutationObserver(repaint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", repaint);

  // ---------------------------------------------------------------- first print: the chapter's tree frog, ViT-L/14, L1 to L2
  setRadios();
  setPhotoImage();
  setWaterfall();
  drawGauge();
  drawSwarm(false);
  sayAll();
  st.tourIds = M.tour(M.stepValues(S, st.model, st.step, st.subset)).filter((pid) => pid !== st.photo);
  if (!reduced.matches) statusEl.textContent = M.STATUS.tour;

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".cw-checked").textContent = c.line;
  }).catch(() => {});
}
