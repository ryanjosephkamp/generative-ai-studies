// Chapter IX's live plate "The margin change, split between the true caption and the false captions": a galley of every photo's
// margin change between two levels, one line per photo. Each line is set as a solid rule for the true
// caption's change (the same in both arms, and with the fixed arm's unchanging false captions, the whole
// of its margin change), then leader dots for the far arm's false captions' fall, ending at a tick at
// the far arm's margin change. Above the galley, the mean line of each arm is set large, with the far
// arm's share. The lines are sorted by the true caption's change, so the fixed arm's ends make a clean
// edge and the far arm's leaders run on past it. A tap or the arrow keys read one photo's line in the
// docket. Until the reader touches it, the plate reads a few lines of each step on its own.
//
// Drawn in SVG with the page's inks as CSS variables, so both printings come for free. Every number
// and sentence comes from clip-margin-split-model.js, which the check script tests.
const KIND = "clip-margin-split";
const VER = new URL(import.meta.url).search;
const M = await import(new URL(`./${KIND}-model.js${VER}`, import.meta.url).href);
const NS = "http://www.w3.org/2000/svg";
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const T = { read: 3400, first: 1400, stepPause: 1600, set: 480 };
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

let uid = 0;
for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((err) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="ms-error">The live plate could not load (${esc(err.message || err)}).</p>`;
  });
}

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  // a failed response, a page that is not JSON, or data that cannot be drawn: one plain message
  let data = null;
  try { const res = await fetch(src); if (res.ok) data = await res.json(); } catch { data = null; }
  if (!M.valid(data)) { root.innerHTML = `<p class="ms-error">${esc(M.unavailable)}</p>`; return; }
  const S = M.shape(data), AX = M.axis(S);
  // every fixed string the figure prints, from the model
  const Wm = M.words(data);

  root.innerHTML = `
<div class="ms">
  <div class="ms-controls">
    <div class="ms-group"><span class="ms-legend" id="ms-ml-${id}">Model</span>
      <div class="ms-radios" role="radiogroup" aria-labelledby="ms-ml-${id}" data-k="model">${data.models.map((m) => `
        <button type="button" role="radio" data-v="${m.key}"><span>${esc(m.label.replace(/ \(.*/, ""))}</span><small>${esc(m.label.replace(/.*\((.*)\)/, "$1"))}</small></button>`).join("")}
      </div></div>
    <div class="ms-group"><span class="ms-legend" id="ms-sl-${id}">From one level to another</span>
      <div class="ms-radios ms-steps" role="radiogroup" aria-labelledby="ms-sl-${id}" data-k="step">${data.steps.map(([a, b], i) => `
        <button type="button" role="radio" data-v="${i}" aria-label="${a} to ${b}"><span>${a}<i aria-hidden="true">→</i>${b}</span></button>`).join("")}
      </div></div>
  </div>
  <p class="ms-sample">${esc(Wm.sample)}</p>
  <svg class="ms-hero" aria-hidden="true"></svg>
  <p class="ms-key"><span class="ms-k-rule"></span>${esc(Wm.keyRule)} <span class="ms-k-dots"></span>${esc(Wm.keyDots)} <span class="ms-k-tick"></span>${esc(Wm.keyTick)}</p>
  <div class="ms-galleywrap" tabindex="0" role="group"><svg class="ms-galley"></svg></div>
  <p class="ms-axisname">${esc(Wm.axis)}</p>
  <div class="ms-step" role="group" aria-label="Read the line above or below">
    <button type="button" class="ms-prev" data-key="ArrowUp"><span aria-hidden="true">↑</span> ${esc(M.STEP_BUTTONS.prev)}</button>
    <span class="ms-pos" aria-hidden="true"></span>
    <button type="button" class="ms-next" data-key="ArrowDown">${esc(M.STEP_BUTTONS.next)} <span aria-hidden="true">↓</span></button>
  </div>
  <div class="ms-docket">
    <table class="ms-table"><thead><tr>${Wm.heads.map((h, k) => `<th scope="col"${k === 3 ? ' class="ms-photoh"' : ""}>${esc(h)}</th>`).join("")}</tr></thead><tbody></tbody></table>
    <p class="ms-tablenote"></p>
  </div>
  <p class="ms-say ms-saystep"></p>
  <p class="ms-swap" hidden></p>
  <p class="ms-say ms-sayphoto"></p>
  <p class="ms-status" aria-hidden="true"></p>
  <p class="vh ms-live" aria-live="polite"></p>
  <div class="ms-notes">
    <p>${esc(Wm.notes)}</p>
    <p class="ms-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const hero = $(".ms-hero"), galley = $(".ms-galley"), wrap = $(".ms-galleywrap"), statusEl = $(".ms-status"), sayPhotoEl = $(".ms-sayphoto");
  const groups = Object.fromEntries([...root.querySelectorAll(".ms-radios")].map((g) => [g.dataset.k, g]));
  const st = { model: M.START.model, step: M.START.step, photo: null, touched: false, held: false, visible: false, timer: 0, tourIds: [], tourAt: 0, set: false, printed: false };
  const live = root.querySelector(".ms-live");
  /** One short announcement per discrete change the reader makes. */
  // one announcement at a time: a newer choice cancels a pending one, and only the settled choice is read
  function say(text) { if (!st.touched) return; clearTimeout(st.sayT); st.sayT = setTimeout(() => { live.textContent = text; }, 250); }
  const rowsNow = () => M.rows(S, st.model, st.step);

  // ---------------------------------------------------------------- controls
  function setRadios() {
    for (const [k, g] of Object.entries(groups)) {
      const want = String(k === "model" ? st.model : st.step);
      g.querySelectorAll("button").forEach((b) => { const on = b.dataset.v === want; b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; });
    }
  }
  for (const g of Object.values(groups)) {
    g.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      touch();
      if (g.dataset.k === "model") setModel(b.dataset.v); else setStep(Number(b.dataset.v));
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

  // ---------------------------------------------------------------- the scale shared by the hero and the galley
  function scale(W) {
    const L = 10, R = W - 10;
    return { L, R, x: (v) => L + ((v - AX.lo) / (AX.hi - AX.lo)) * (R - L), px: (R - L) / (AX.hi - AX.lo) };
  }
  function ticks(g, sc, y, fig) {
    for (let v = AX.lo; v <= AX.hi; v++) {
      const big = v % 4 === 0;
      g.append(svg("line", { class: "ms-tick", x1: sc.x(v), x2: sc.x(v), y1: y, y2: y + (big ? 5 : 3) }));
      if (big && fig) g.append(svg("text", { class: "ms-fig", x: sc.x(v), y: y + 16, "text-anchor": "middle" }, v > 0 ? `+${v}` : M.dec(v, 0)));
    }
  }

  // ---------------------------------------------------------------- the hero: each arm's mean line, set large
  function drawHero() {
    const W = hero.clientWidth || 600, sc = scale(W), Mn = M.means(rowsNow());
    const F = M.heroFrame(W), H = F.H;
    hero.setAttribute("viewBox", `0 0 ${W} ${H}`);
    hero.setAttribute("height", H);
    hero.replaceChildren();
    const x0 = sc.x(0), h = F.h, rowY = F.rowY, phone = F.phone;
    hero.append(svg("line", { class: "ms-zero", x1: x0, x2: x0, y1: 14, y2: F.axisY }));
    const arms = [["fixed arm", Mn.mFix, 0], ["far arm", Mn.mFar, Mn.f]];
    arms.forEach(([name, total, f], k) => {
      const y = rowY[k];
      const xt = sc.x(Mn.t);
      hero.append(svg("rect", { class: "ms-rule", x: Math.min(x0, xt), y: y - h / 2, width: Math.abs(xt - x0), height: h }));
      if (k === 1) {
        const dots = svg("g", { class: "ms-dots" });
        const pitch = (phone ? 8 : 10) / sc.px;
        for (const v of M.leaders(Mn.t, Mn.mFar, pitch)) dots.append(svg("rect", { class: "ms-dot", x: sc.x(v) - h * 0.2, y: y - h * 0.2, width: h * 0.4, height: h * 0.4 }));
        // a part shorter than one dot still shows: a small mark pointing its way, past the end of the rule
        const mark = M.heroMark(Mn, pitch);
        if (mark.arrow) {
          const xe = sc.x(Mn.mFar), dir = mark.arrow === "right" ? 1 : -1, tip = xe + dir * 7;
          dots.append(svg("path", { class: "ms-dot", d: `M${tip},${y} L${tip - dir * 6},${y - 4.5} L${tip - dir * 6},${y + 4.5} Z` }));
        }
        hero.append(dots);
        // the far arm's extra, bracketed under its leaders
        const xe = sc.x(Mn.mFar);
        hero.append(svg("path", { class: "ms-brace", d: `M${xt},${y + h / 2 + 4} v4 H${xe} v-4` }));
        // the label under the brace: one line where it fits the drawing, else one part to a line
        M.braceLines(Mn, sc.R - sc.L).forEach((t, k) => hero.append(svg("text", { class: "ms-bracel", x: (xt + xe) / 2, y: F.braceY + k * F.pitch, "text-anchor": "middle" }, t)));
        if (dots.animate && st.set && !reduced.matches) dots.animate([{ opacity: 0 }, { opacity: 1 }], { duration: T.set, easing: "ease-out" });
      }
      const xe = sc.x(total);
      hero.append(svg("line", { class: "ms-end", x1: xe, x2: xe, y1: y - h / 2 - 5, y2: y + h / 2 + 3 }));
      const name_ = svg("text", { class: "ms-armname", x: sc.L, y: y - h / 2 - 7 }, name);
      const val = svg("text", { class: "ms-armval", x: xe + 6, y: y + 5 }, M.sg2(total));
      hero.append(name_, val);
      // keep the value inside the plate
      const w = val.getComputedTextLength ? val.getComputedTextLength() : 50;
      if (xe + 6 + w > sc.R) { val.setAttribute("x", xe - 6); val.setAttribute("text-anchor", "end"); val.classList.add("is-in"); }
    });
    // keep each line of the brace label inside the plate
    for (const bl of hero.querySelectorAll(".ms-bracel")) {
      const w = bl.getComputedTextLength ? bl.getComputedTextLength() : 200, cx = Number(bl.getAttribute("x"));
      bl.setAttribute("x", Math.max(sc.L + w / 2, Math.min(sc.R - w / 2, cx)).toFixed(1));
    }
    const ax = svg("g", { class: "ms-axis" });
    ax.append(svg("line", { class: "ms-axisline", x1: sc.L, x2: sc.R, y1: F.axisY, y2: F.axisY }));
    ticks(ax, sc, F.axisY, true);
    hero.append(ax);
  }

  // ---------------------------------------------------------------- the galley: one line per photo
  let geo = null;
  function drawGalley() {
    const W = wrap.clientWidth || 600, phone = W < 520, sc = scale(W), rs = rowsNow();
    const pitch = phone ? 3 : 4, h = phone ? 2 : 2.6, top = 8, nMax = data.photos.length;
    const H = top + nMax * pitch + 26;
    geo = { sc, pitch, top, rs, phone };
    galley.setAttribute("viewBox", `0 0 ${W} ${H}`);
    galley.setAttribute("height", H);
    galley.replaceChildren();
    const x0 = sc.x(0);
    const k = rs.findIndex((r) => r.id === st.photo);
    // the selected photo's hairline, behind everything
    if (k >= 0) { const y = top + k * pitch + pitch / 2; galley.append(svg("line", { class: "ms-pickline", x1: sc.L, x2: sc.R, y1: y, y2: y })); }
    galley.append(svg("line", { class: "ms-zero", x1: x0, x2: x0, y1: top - 4, y2: top + rs.length * pitch + 2 }));
    const lines = svg("g", { class: "ms-lines" }), dots = svg("g", { class: "ms-dots" }), ends = svg("g", { class: "ms-ends" });
    const dp = (phone ? 3 : 4) / sc.px;
    rs.forEach((r, j) => {
      const y = top + j * pitch + pitch / 2, on = j === k;
      const xt = sc.x(r.t);
      lines.append(svg("rect", { class: `ms-line${on ? " is-on" : ""}`, x: Math.min(x0, xt), y: y - h / 2, width: Math.max(0.6, Math.abs(xt - x0)), height: h }));
      for (const v of M.leaders(r.t, r.mFar, dp)) {
        // a leader dot that lies over the rule (the far arm's false captions rose) is knocked out of it
        const over = v * (v - r.t) < 0;
        dots.append(svg("rect", { class: `ms-ldot${on ? " is-on" : ""}${over ? " is-over" : ""}`, x: sc.x(v) - h / 2, y: y - h / 2, width: h, height: h }));
      }
      // a nonzero false-caption part shorter than one dot still shows: a small mark beside the tick, pointing its way
      const mk = M.heroMark(r, dp);
      if (mk.arrow) {
        const xe = sc.x(r.mFar), dir = mk.arrow === "right" ? 1 : -1, tip = xe + dir * (h + 3);
        dots.append(svg("path", { class: `ms-ldot${on ? " is-on" : ""}`, d: `M${tip},${y} L${tip - dir * (h + 1.5)},${y - pitch * 0.45} L${tip - dir * (h + 1.5)},${y + pitch * 0.45} Z` }));
      }
      ends.append(svg("line", { class: `ms-lend${on ? " is-on" : ""}`, x1: sc.x(r.mFar), x2: sc.x(r.mFar), y1: y - pitch * 0.9, y2: y + pitch * 0.9 }));
    });
    galley.append(lines, dots, ends);
    if (st.set && !reduced.matches && dots.animate) dots.animate([{ opacity: 0 }, { opacity: 1 }], { duration: T.set, easing: "ease-out" });
    st.set = false;
    // the selected photo's name, at the end of its line
    if (k >= 0) {
      const r = rs[k], y = top + k * pitch + pitch / 2, xe = sc.x(Math.max(r.t, r.mFar, 0));
      const t = svg("text", { class: "ms-pick", x: xe + 8, y: y + 3.5 }, st.photo);
      galley.append(t);
      // after the line's end if it fits, else at the right edge, just above its line
      const w = t.getComputedTextLength ? t.getComputedTextLength() : 90;
      if (xe + 8 + w > sc.R) { t.setAttribute("x", sc.R); t.setAttribute("y", y - 3); t.setAttribute("text-anchor", "end"); }
    }
    const ax = svg("g", { class: "ms-axis" }), ay = top + rs.length * pitch + 4;
    ax.append(svg("line", { class: "ms-axisline", x1: sc.L, x2: sc.R, y1: ay, y2: ay }));
    ticks(ax, sc, ay, true);
    galley.append(ax);
    wrap.setAttribute("aria-label", `${M.sayStep(S, st.model, st.step)} Use the up and down arrow keys to read the photos' lines.`);
  }

  // ---------------------------------------------------------------- the docket and the words
  function read() {
    const rows = M.docket(S, st.model, st.step, st.photo);
    const anyCi = rows.some((r) => r.ci);
    $(".ms-table tbody").innerHTML = rows.map((r) => `<tr class="ms-r-${r.key}"><th scope="row">${esc(r.label)}</th><td>${esc(r.mean)}</td><td>${r.ci ? esc(r.ci) + (r.tested ? " *" : "") : ""}</td><td>${r.photo === null ? "none" : esc(r.photo)}</td></tr>`).join("");
    $(".ms-table").classList.toggle("no-ci", !anyCi);
    $(".ms-tablenote").textContent = M.docketNote(S, st.model, st.step);
    $(".ms-saystep").textContent = M.sayStep(S, st.model, st.step);
    sayPhotoEl.textContent = st.photo ? M.sayPhoto(S, st.photo, st.model, st.step) : "";
    // the Previous and Next buttons: where the line read sits, and which way is left at the ends
    const pos = M.position(rowsNow(), st.photo);
    $(".ms-pos").textContent = pos.text;
    $(".ms-prev").setAttribute("aria-disabled", String(pos.first));
    $(".ms-next").setAttribute("aria-disabled", String(pos.last));
  }
  function draw() { drawHero(); drawGalley(); read(); }

  // ---------------------------------------------------------------- changes
  function ensurePhoto() {
    const rs = rowsNow(), swap = $(".ms-swap");
    if (!rs.some((r) => r.id === st.photo)) {
      const old = st.photo;
      st.photo = rs[0].id;
      if (old && st.touched) { swap.textContent = M.sayReplaced(old, st.photo); swap.hidden = false; return { from: old, to: st.photo }; }
    }
    swap.hidden = true;
    return null;
  }
  // the note about a replaced photo belongs to the step change that made it: any other change clears it
  function setModel(v) { if (v === st.model) return; st.model = v; st.set = true; $(".ms-swap").hidden = true; setRadios(); draw(); say(M.announceStep(S, st.model, st.step)); }
  function setStep(i) { if (i === st.step) return; st.step = i; st.set = true; const swapped = ensurePhoto(); setRadios(); draw(); say(M.announceStep(S, st.model, st.step, swapped)); }
  function setPhoto(pid) { if (pid === st.photo) return; st.photo = pid; $(".ms-swap").hidden = true; drawGalley(); read(); }

  // ---------------------------------------------------------------- the reader's hand on the galley
  function pick(e) {
    const r = galley.getBoundingClientRect(), k = (galley.viewBox.baseVal.width || r.width) / r.width;
    const y = (e.clientY - r.top) * k;
    // only the measured rows choose a photo; the blank space kept below them for steadiness does not
    const i = Math.floor((y - geo.top) / geo.pitch);
    if (i < 0 || i >= geo.rs.length) return;
    setPhoto(geo.rs[i].id);
  }
  let dragging = false;
  let downAt = null;
  wrap.addEventListener("pointerdown", (e) => {
    touch();
    if (e.pointerType === "mouse") { dragging = true; try { wrap.setPointerCapture(e.pointerId); } catch { /* a pointer the browser no longer tracks */ } pick(e); }
    else downAt = { x: e.clientX, y: e.clientY };
  });
  wrap.addEventListener("pointermove", (e) => { if (dragging) pick(e); });
  wrap.addEventListener("pointerup", (e) => {
    // a touch that did not travel is a tap on a line; one that did was a scroll, and the page took it
    if (downAt && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) < 10) { pick(e); say(M.announcePhoto(S, st.photo, st.model, st.step)); }
    downAt = null;
    if (dragging) say(M.announcePhoto(S, st.photo, st.model, st.step));
    dragging = false;
  });
  wrap.addEventListener("pointercancel", () => { dragging = false; downAt = null; });
  wrap.addEventListener("keydown", (e) => {
    if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    touch();
    setPhoto(M.move(rowsNow().map((r) => r.id), st.photo, e.key));
    say(M.announcePhoto(S, st.photo, st.model, st.step));
  });
  // Previous and Next: one line at a time, where a finger cannot pick out lines 3 pixels apart; a press
  // (a tap, a click, or Enter or Space) takes the plate over like any other touch
  for (const b of root.querySelectorAll(".ms-step button")) {
    b.addEventListener("click", () => {
      touch();
      if (b.getAttribute("aria-disabled") === "true") return;
      setPhoto(M.move(rowsNow().map((r) => r.id), st.photo, b.dataset.key));
      say(M.announcePhoto(S, st.photo, st.model, st.step));
    });
  }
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

  // ---------------------------------------------------------------- alive: a few lines of each step, then the next step
  function readNext() {
    st.timer = 0;
    if (st.touched || st.held || reduced.matches || !st.visible || document.hidden) return;
    if (st.tourAt < st.tourIds.length) { setPhoto(st.tourIds[st.tourAt++]); schedule(T.read); return; }
    const next = (st.step + 1) % data.steps.length;
    if (next === 0) { const ms = data.models.map((m) => m.key); st.model = ms[(ms.indexOf(st.model) + 1) % ms.length]; }
    st.step = next; st.set = true; ensurePhoto(); setRadios(); draw();
    st.tourIds = M.tour(rowsNow()); st.tourAt = 0;
    schedule(T.stepPause);
  }
  function schedule(ms) { clearTimeout(st.timer); if (st.touched || st.held || reduced.matches) return; st.timer = setTimeout(readNext, ms); }
  function wake() {
    if (st.touched || st.held || reduced.matches) return;
    if (st.visible && !document.hidden) { if (!st.timer) schedule(T.first); } else { clearTimeout(st.timer); st.timer = 0; }
  }
  new IntersectionObserver((es) => {
    st.visible = es[es.length - 1].isIntersecting;
    // the first impression: the leaders are set after the rules
    if (st.visible && !st.printed) { st.printed = true; st.set = true; drawHero(); drawGalley(); }
    wake();
  }, { threshold: 0.2 }).observe(wrap);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-animation: the leaders finish setting at once
  reduced.addEventListener("change", () => {
    if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; statusEl.textContent = ""; for (const a of root.getAnimations({ subtree: true })) a.finish(); }
    else wake();
  });
  let lastW = 0;
  new ResizeObserver(() => { const w = root.clientWidth; if (w !== lastW) { lastW = w; drawHero(); drawGalley(); } }).observe(root);
  const repaint = () => { drawHero(); drawGalley(); };
  new MutationObserver(repaint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", repaint);

  // ---------------------------------------------------------------- first print: ViT-L/14, L1 to L4, the largest rise
  st.photo = rowsNow()[0].id;
  setRadios();
  draw();
  st.tourIds = M.tour(rowsNow()).slice(1);
  if (!reduced.matches) statusEl.textContent = M.STATUS.tour;
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".ms-checked").textContent = c.line;
  }).catch(() => {});
}
