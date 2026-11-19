// Chapter XI's live plate "How far each setting moves held-out loss": a printer's line gauge. One text
// and one held-out score at a time, each parameter's sweep is a ruled line on that text's own loss
// scale, with a mark at each value; all seven lines pass through the dashed baseline, because every
// sweep contains the baseline configuration. The lines are set in rank order by range, like the lines
// of a specimen, with ≈ between neighbors closer than twice the pooled seed SD, the rule at the foot.
// Switching the text, the score, or the seed resets the lines: marks slide along the scale and lines
// change places. Until the reader touches it, the plate steps through each text's seed means and its
// three seeds on its own. Every number and sentence comes from gpt-sweep-gauge-model.js, which
// tools/ga/gpt-sweep-gauge.check.mjs holds to the study's tables and the paper.
const KIND = "gpt-sweep-gauge";
const VER = new URL(import.meta.url).search;
const M = await import(`./${KIND}-model.js${VER}`);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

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
    if (root) root.innerHTML = `<p class="gg-error">The live plate could not load its data.</p>`;
    console.warn(err);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
// timings, in milliseconds
const T = { step: 4200, first: 1600, set: 70 };

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !data.params?.length || !data.rows?.length || !data.texts?.length || !data.loss) {
    root.innerHTML = `<p class="gg-error">The data for this plate is not available.</p>`;
    return;
  }
  const radio = (name, legend, opts) => `<fieldset class="gg-set gg-set-${name}"><legend>${legend}</legend>${opts.map((o) => `
      <label class="gg-opt"><input type="radio" name="gg-${name}-${id}" value="${o.v}"><span>${o.html}</span></label>`).join("")}</fieldset>`;

  root.innerHTML = `
<div class="gg">
  <div class="gg-controls">
    ${radio("text", "Text", data.texts.map((t) => ({ v: t.id, html: `<b>${esc(t.short)}</b><i>${t.tokens.toLocaleString("en-US")} tokens</i>` })))}
    ${radio("score", "Held-out score", data.scores.map((s) => ({ v: s.id, html: `<b>${esc(s.label)}</b>` })))}
    ${radio("seed", "Losses from", [{ v: "mean", html: "<b>Seed mean</b>" }, ...data.seeds.map((s) => ({ v: String(s), html: `<b>Seed ${s}</b>` }))])}
  </div>
  <p class="gg-view"></p>
  <div class="gg-gauge">
    <div class="gg-scale" aria-hidden="true"></div>
    <div class="gg-rghead" aria-hidden="true"><b>range</b><span class="gg-rgsub"></span></div>
    <div class="gg-lines" role="listbox" aria-orientation="vertical" aria-describedby="gg-help-${id}">
      <div class="gg-base" aria-hidden="true"><span class="gg-base-line"></span><span class="gg-base-tag"></span></div>
    </div>
    <div class="gg-noise" aria-hidden="true"><span class="gg-noise-bar"></span><span class="gg-noise-say"></span></div>
  </div>
  <p class="gg-ranking" aria-live="off"></p>
  <p class="gg-rsay"></p>
  <p class="gg-help" id="gg-help-${id}">${esc(M.HELP)}</p>
  <p class="gg-status"></p>
  <p class="gg-live vh" aria-live="polite"></p>
  <section class="gg-slip" aria-label="The sweep being read"></section>
  <div class="gg-notes">
    <p>${esc(M.notes(data))}</p>
    <p class="gg-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const lines = $(".gg-lines"), scaleEl = $(".gg-scale"), baseEl = $(".gg-base"), slipEl = $(".gg-slip"), statusEl = $(".gg-status");
  const inputs = (name) => [...root.querySelectorAll(`input[name="gg-${name}-${id}"]`)];

  // ---------------------------------------------------------------- state
  const st = { text: data.texts[0].id, score: "heldout", seed: "mean", sel: "n_embd", val: null, touched: false, visible: false, timer: 0, auto: 0, set: false, focus: false, pointer: false, intro: [] };
  const liveEl = $(".gg-live");
  // one short sentence for a screen reader after each change the reader makes
  const say = (text) => { liveEl.textContent = ""; requestAnimationFrame(() => { liveEl.textContent = text; }); };
  const view = () => ({ text: st.text, score: st.score, seed: st.seed });

  // one row per parameter, made once; the rows are moved, never rebuilt, so every change slides
  const rows = {};
  for (const p of data.params) {
    const el = document.createElement("div");
    el.className = "gg-row";
    el.dataset.p = p.id;
    el.setAttribute("role", "option");
    el.tabIndex = -1;
    el.innerHTML = `<span class="gg-rank"></span><span class="gg-name"><b>${esc(p.name)}</b></span>
      <span class="gg-track"><span class="gg-span"></span>${p.values.map((v, i) => `<span class="gg-mk" data-i="${i}"><span class="gg-fig">${esc(v)}</span><span class="gg-sd">${data.seeds.map(() => "<i></i>").join("")}</span></span>`).join("")}</span>
      <span class="gg-range"><b></b><i></i></span>`;
    lines.append(el);
    rows[p.id] = el;
  }
  const joins = data.params.slice(1).map(() => {
    const j = document.createElement("span");
    j.className = "gg-join";
    j.setAttribute("aria-hidden", "true");
    lines.append(j);
    return j;
  });

  // ---------------------------------------------------------------- drawing
  let sc = null;
  function layout() {
    const v = view();
    const narrow = root.querySelector(".gg").getBoundingClientRect().width < 560;
    sc = M.scale(data, v.score, v.text, narrow ? 4 : 8);
    const rk = M.ranking(data, v);
    const thr = M.threshold(data, v.score, v.text);
    const pct = (x) => M.xPct(sc, x);
    const width = Math.max(120, lines.querySelector(".gg-track").getBoundingClientRect().width);

    // the scale: a line gauge, fine ticks with figures on the coarse ones
    scaleEl.innerHTML = `<span class="gg-scale-in">${sc.ticks.map((t) => `<span class="gg-t${t.major ? " is-major" : ""}" style="left:${pct(t.x)}">${t.label ? `<i>${t.label}</i>` : ""}</span>`).join("")}</span>`;
    // the baseline: the one configuration every sweep contains
    const b = M.lossOf(data, v.score, v.text, data.baseline_row, v.seed);
    baseEl.style.setProperty("--x", pct(b));
    $(".gg-base-tag").textContent = M.baseTag(data, v);

    // the lines, in rank order; the line being read is set taller to show its seeds
    let y = 0, prevH = 0;
    const H = narrow ? 56 : 48, HS = narrow ? 100 : 92;
    const top = rk[0].range;
    rk.forEach((r, i) => {
      const el = rows[r.id], on = r.id === st.sel;
      const s = M.sweep(data, v, r.id);
      el.classList.toggle("is-on", on);
      el.tabIndex = on ? 0 : -1;
      el.setAttribute("aria-selected", on ? "true" : "false");
      el.style.setProperty("--y", `${y}px`);
      el.style.setProperty("--h", `${on ? HS : H}px`);
      el.querySelector(".gg-rank").textContent = r.rank;
      // the name is set in a weight that follows its range: the heaviest line moves the loss the most
      el.style.setProperty("--wght", M.weightOf(r.range, top).toFixed(0));
      const span = el.querySelector(".gg-span");
      span.style.left = pct(r.lo.loss);
      span.style.width = `${(100 * (sc.at(r.hi.loss) - sc.at(r.lo.loss))).toFixed(3)}%`;
      const lanes = M.laneLabels(s, sc.at, width);
      for (const x of s) {
        const mk = el.querySelector(`.gg-mk[data-i="${x.i}"]`);
        mk.style.left = pct(x.loss);
        mk.dataset.lane = lanes[x.i].lane;
        mk.style.setProperty("--dx", `${lanes[x.i].dx.toFixed(1)}px`);
        mk.classList.toggle("is-base", x.base);
        mk.classList.toggle("is-val", on && st.val === x.i);
        // the seeds, on their own short rule under the line being read
        const ds = mk.querySelectorAll(".gg-sd i");
        const lo = Math.min(...x.seeds), hi = Math.max(...x.seeds);
        const offs = M.seedOffsets(sc, x, width);
        mk.querySelector(".gg-sd").style.cssText = `--a:${Math.min(...offs).toFixed(1)}px;--b:${Math.max(...offs).toFixed(1)}px;--k:${x.i}`;
        offs.forEach((o, k) => { ds[k].style.left = `${o.toFixed(1)}px`; ds[k].classList.toggle("is-this", !M.isMean(v.seed) && Number(v.seed) === k); });
      }
      const rg = el.querySelector(".gg-range");
      rg.querySelector("b").textContent = M.rangeFigure(data, v, r.id);
      rg.querySelector("i").textContent = M.rangeSub(data, v, r.id);
      el.setAttribute("aria-label", M.rowLabel(data, v, r.id));
      const h = on ? HS : H;
      if (i > 0) {
        const j = joins[i - 1];
        j.innerHTML = r.join ? `<b>${r.join}</b>` : "";
        j.style.setProperty("--y", `${y}px`);
        const br = M.bracket(prevH, h);
        j.style.setProperty("--up", `${br.up}px`);
        j.style.setProperty("--dn", `${br.dn}px`);
        j.classList.toggle("is-approx", r.join === "≈");
      }
      prevH = h;
      y += h;
    });
    lines.style.height = `${y}px`;
    // keep the DOM in reading order, so a screen reader and Tab follow the ranks
    const want = rk.map((r) => rows[r.id]);
    want.forEach((el, i) => { if (lines.children[i + 1] !== el) lines.insertBefore(el, lines.children[i + 1] || null); });

    // the noise rule: how close two ranges must be to be joined
    $(".gg-noise-bar").style.width = `${(100 * thr / (sc.max - sc.min)).toFixed(3)}%`;
    $(".gg-noise-say").textContent = M.noiseLegend(data, v);
    $(".gg-noise").classList.toggle("is-seed", !M.isMean(v.seed));
    lines.setAttribute("aria-label", M.listLabel(data, v));

    $(".gg-rgsub").textContent = M.rangeHead(v);
    $(".gg-view").textContent = M.sayView(data, v);
    const sel = st.sel;
    // the ranking as the chapter writes it, each word in its line's weight, with a space on both sides of each sign
    $(".gg-ranking").innerHTML = rk.map((r) => `${r.join ? `<span class="gg-op">${r.join}</span> ` : r.rank > 1 ? `<span class="gg-op is-strict">·</span> ` : ""}<span class="gg-w${r.id === sel ? " is-on" : ""}" style="--wght:${M.weightOf(r.range, top).toFixed(0)}">${esc(r.p.short)}</span>`).join(" ");
    $(".gg-rsay").textContent = M.sayRanking(data, v);
    renderSlip();
  }

  function renderSlip() {
    const v = view();
    const p = M.paramOf(data, st.sel);
    const had = slipEl.contains(document.activeElement) ? document.activeElement.dataset.i : null;
    slipEl.innerHTML = `<p class="gg-slip-head"><b>${esc(p.name)}</b><span>${esc(M.slipHead(data, v))}</span></p>
      <div class="gg-tab">
        <div class="gg-tr gg-th" aria-hidden="true"><span>${esc(p.short)}</span><span>loss</span><span>loss for seeds ${data.seeds.join(", ")}</span><span>vs baseline</span></div>
        ${M.slipRows(data, v, st.sel).map((r) => `<button type="button" class="gg-tr${r.base ? " is-base" : ""}${st.val === r.i ? " is-val" : ""}" data-i="${r.i}" aria-pressed="${st.val === r.i}" aria-label="${esc(M.valueLabel(data, v, st.sel, r.i))}"><span>${esc(r.value)}${r.base ? " <em>baseline</em>" : ""}</span><span>${r.loss}</span><span>${r.seeds.map((sv, k) => `<u${!M.isMean(v.seed) && Number(v.seed) === k ? ' class="is-this"' : ""}>${sv}</u>`).join(" ")}</span><span>${r.vs}</span></button>`).join("")}
      </div>
      <p class="gg-say">${esc(st.val === null ? M.sayRow(data, v, st.sel) : M.sayValue(data, v, st.sel, st.val))}</p>`;
    if (had !== null && had !== undefined) slipEl.querySelector(`.gg-tr[data-i="${had}"]`)?.focus({ preventScroll: true });
  }
  slipEl.addEventListener("click", (e) => {
    const b = e.target.closest("button.gg-tr");
    if (!b) return;
    touch();
    const i = Number(b.dataset.i);
    st.val = st.val === i ? null : i;
    layout();
    say(M.announce(data, view(), st.sel, st.val));
  });

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    st.timer = 0;
    statusEl.textContent = "";
  }
  const sync = () => {
    inputs("text").forEach((x) => { x.checked = x.value === st.text; });
    inputs("score").forEach((x) => { x.checked = x.value === st.score; });
    inputs("seed").forEach((x) => { x.checked = x.value === String(st.seed); });
  };
  const sayView = () => say(`${M.listLabel(data, view())}: ${M.rankingText(data, view())}.`);
  // new data: every mark is already where the data puts it; the lines only fade up from a lighter print
  const reprint = () => { if (!reduced.matches) lines.animate([{ opacity: 0.25 }, { opacity: 1 }], { duration: 260, easing: "ease-out" }); };
  inputs("text").forEach((x) => x.addEventListener("change", () => { touch(); st.text = x.value; layout(); reprint(); sayView(); }));
  inputs("score").forEach((x) => x.addEventListener("change", () => { touch(); st.score = x.value; layout(); reprint(); sayView(); }));
  inputs("seed").forEach((x) => x.addEventListener("change", () => { touch(); st.seed = x.value === "mean" ? "mean" : Number(x.value); layout(); reprint(); sayView(); }));

  function pick(pid, val, focus) {
    st.sel = pid;
    st.val = val;
    layout();
    if (focus) rows[pid].focus({ preventScroll: true });
    say(M.announce(data, view(), pid, val));
  }
  lines.addEventListener("click", (e) => {
    const el = e.target.closest(".gg-row");
    if (!el) return;
    touch();
    // a tap on the track reads the nearest value
    const tr = el.querySelector(".gg-track").getBoundingClientRect();
    let val = null;
    if (e.clientX >= tr.left - 8 && e.clientX <= tr.right + 8 && sc) {
      const s = M.sweep(data, view(), el.dataset.p);
      const at = (x) => tr.left + sc.at(x.loss) * tr.width;
      const near = s.reduce((a, x) => (Math.abs(at(x) - e.clientX) < Math.abs(at(a) - e.clientX) ? x : a), s[0]);
      if (Math.abs(at(near) - e.clientX) < 28) val = near.i;
    }
    pick(el.dataset.p, val, false);
  });
  lines.addEventListener("keydown", (e) => {
    if (!e.target.closest(".gg-row")) return;
    const rk = M.ranking(data, view()), i = rk.findIndex((r) => r.id === st.sel), n = M.paramOf(data, st.sel).values.length;
    let pid = st.sel, val = st.val;
    if (e.key === "ArrowDown") pid = rk[Math.min(rk.length - 1, i + 1)].id;
    else if (e.key === "ArrowUp") pid = rk[Math.max(0, i - 1)].id;
    else if (e.key === "ArrowRight") val = val === null ? 0 : Math.min(n - 1, val + 1);
    else if (e.key === "ArrowLeft") val = val === null ? n - 1 : Math.max(0, val - 1);
    else if (e.key === "Home") val = 0;
    else if (e.key === "End") val = n - 1;
    else if (e.key === "Escape") val = null;
    else return;
    e.preventDefault();
    touch();
    if (pid !== st.sel) val = null;
    pick(pid, val, true);
  });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // the tour waits while a pointer is over the plate or focus is in it
  root.addEventListener("pointerenter", () => { st.pointer = true; wake(); });
  root.addEventListener("pointerleave", () => { st.pointer = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- alive: each text's seed means, then its three seeds
  const tour = [];
  for (const score of data.scores.map((s) => s.id)) for (const t of data.texts) for (const seed of ["mean", ...data.seeds]) tour.push({ text: t.id, score, seed });
  // ---------------------------------------------------------------- first print: Shakespeare, native, seed means
  st.auto = 0;
  Object.assign(st, tour[0]);
  st.sel = M.ranking(data, view())[0].id;
  sync();
  await document.fonts?.ready;
  layout();
  if (!reduced.matches) statusEl.textContent = "Stepping through each text's seed means and seeds on its own · tap any line or control to take over";

  function step() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden || st.focus || st.pointer) return;
    st.auto = (st.auto + 1) % tour.length;
    Object.assign(st, tour[st.auto]);
    // read the line that moved, or else the top line
    const rk = M.ranking(data, view());
    if (M.isMean(st.seed)) st.sel = rk[0].id;
    else {
      const base = M.ranking(data, { ...view(), seed: "mean" });
      const moved = rk.find((r) => base.find((x) => x.id === r.id).rank !== r.rank);
      st.sel = (moved || rk[0]).id;
    }
    st.val = null;
    sync();
    layout();
    reprint();
    schedule(T.step);
  }
  function schedule(ms) {
    clearTimeout(st.timer);
    if (st.touched || reduced.matches) return;
    st.timer = setTimeout(step, ms);
  }
  function wake() {
    if (st.touched || reduced.matches) return;
    if (st.visible && !document.hidden && !st.focus && !st.pointer) { if (!st.timer) schedule(T.step); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }
  new IntersectionObserver((es) => {
    st.visible = es[es.length - 1].isIntersecting;
    // the first impression: the lines are set one by one, top to bottom, as it comes into view
    if (st.visible && !st.set) {
      st.set = true;
      if (!reduced.matches) {
        const rk = M.ranking(data, view());
        const anims = rk.map((r, i) => rows[r.id].animate([{ opacity: 0 }, { opacity: 1 }], { duration: 380, delay: 120 + i * T.set, easing: "ease-out", fill: "backwards" }));
        st.intro = anims;
        // a page that is not being drawn (a hidden tab) may never play them: end them by the clock
        setTimeout(() => anims.forEach((a) => a.finish()), 120 + rk.length * T.set + 520);
      }
      if (!st.timer && !st.touched && !reduced.matches && !st.focus && !st.pointer) { st.timer = setTimeout(step, T.first + T.step); return; }
    }
    wake();
  }, { threshold: 0.25 }).observe(lines);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on mid-animation: the lines snap to where they are going, and the tour stops
  reduced.addEventListener("change", () => {
    if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; st.intro.forEach((a) => a.finish()); if (!st.touched) statusEl.textContent = ""; }
    else wake();
  });
  let lastW = 0;
  new ResizeObserver((es) => {
    const w = Math.round(es[es.length - 1].contentRect.width);
    if (w !== lastW) { lastW = w; layout(); }
  }).observe(root);


  // the latest check run, quietly, when it exists
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".gg-checked").textContent = c.line;
  }).catch(() => {});
}
