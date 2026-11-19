// Chapter XI's live plate "Where held-out and training loss part": leading. For each text, in its own
// panel and on its own loss scale, each of the 10,000-step run's 12 scoring steps is a slug standing at
// its passes over the training part: its foot is the training loss, its head the held-out loss, and a
// hairline inside marks each half nat of gap, as leading between two lines of type. The reader steps
// through the scoring steps (a slider, the arrow keys, or a tap) and reads each step on the slip; until
// touched, the plate steps through them on its own, one seed view after another. Every number and
// sentence comes from gpt-gap-leading-model.js, which tools/ga/gpt-gap-leading.check.mjs holds to the
// study's curves and the paper.
const KIND = "gpt-gap-leading";
const VER = new URL(import.meta.url).search;
const M = await import(`./${KIND}-model.js${VER}`);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const dark = matchMedia("(prefers-color-scheme: dark)");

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
    if (root) root.innerHTML = `<p class="gl-error">The live plate could not load its data.</p>`;
    console.warn(err);
  });
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const T = { step: 1300, hold: 2600, first: 1200 };

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !data.texts?.length || !data.steps?.length || data.texts.some((t) => t.points?.length !== data.steps.length)) {
    root.innerHTML = `<p class="gl-error">The data for this plate is not available.</p>`;
    return;
  }
  const n = data.steps.length;
  // the first step shown, set before the controls are drawn: the last one with reduced motion, else the first
  const first = reduced.matches ? n - 1 : 0;

  root.innerHTML = `
<div class="gl">
  <div class="gl-controls">
    <div class="gl-slide">
      <label for="gl-step-${id}">Scoring step</label>
      <div class="gl-slide-row"><input id="gl-step-${id}" type="range" min="0" max="${n - 1}" step="1" value="${first}" aria-valuetext="${M.stepText(data, first)}"><span class="gl-out" aria-hidden="true">${M.stepText(data, first)}</span></div>
    </div>
    <fieldset class="gl-set"><legend>Losses from</legend>${["mean", ...data.seeds].map((s) => `
      <label class="gl-opt"><input type="radio" name="gl-seed-${id}" value="${s}"><span>${s === "mean" ? "Seed mean" : `Seed ${s}`}</span></label>`).join("")}
    </fieldset>
  </div>
  <p class="gl-view"></p>
  <div class="gl-stage"><canvas tabindex="0" role="application" aria-roledescription="leading panels" aria-label="Held-out and training loss at each scoring step, one panel per text" aria-describedby="gl-help-${id}"></canvas></div>
  <div class="gl-key" aria-hidden="true">${["slug", "rule", "low"].map((k, i) => `
    <span><i class="gl-k-${k}"></i>${esc(M.KEY[i])}</span>`).join("")}
  </div>
  <p class="gl-help" id="gl-help-${id}">With the panels focused, left and right step through the scoring steps, and up and down move between the texts; Home and End go to the first and last step.</p>
  <p class="gl-status"></p>
  <p class="gl-live vh" aria-live="polite"></p>
  <section class="gl-slip" aria-label="The scoring step being read"></section>
  <div class="gl-notes">
    <p>${esc(M.notes(data))}</p>
    <p class="gl-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const canvas = $("canvas"), ctx = canvas.getContext && canvas.getContext("2d"), slipEl = $(".gl-slip"), statusEl = $(".gl-status"), range = $(`#gl-step-${id}`);
  const seedInputs = [...root.querySelectorAll(`input[name="gl-seed-${id}"]`)];
  const st = { i: first, seed: "mean", focus: "war_of_the_worlds", touched: false, visible: false, timer: 0, tour: 0, inside: false, pointer: false };
  if (!ctx) $(".gl-stage").innerHTML = `<p class="gl-error">This browser cannot draw the panels; the step being read is on the slip below.</p>`;
  const liveEl = $(".gl-live");
  const say = (text) => { liveEl.textContent = ""; requestAnimationFrame(() => { liveEl.textContent = text; }); };
  let G = null, C = {};

  function inks() {
    const box = root.querySelector(".gl"), probe = document.createElement("span");
    box.append(probe);
    const res = (c) => { probe.style.color = c; return getComputedStyle(probe).color; };
    const cs = getComputedStyle(box);
    C = { ink: res("var(--ink)"), ink2: res("var(--ink-2)"), ink3: res("var(--ink-3)"), rule: res("var(--rule)"), rule2: res("var(--rule-2)"), paper: res("var(--paper-2)"),
      accent: res("var(--accent-ink)"), tint: res("var(--gl-tint)"), slug: res("var(--gl-slug)"), fat: cs.getPropertyValue("--fat").trim() || "sans-serif", serif: cs.getPropertyValue("--serif").trim() || "serif", type: cs.getPropertyValue("--type").trim() || "monospace" };
    probe.remove();
  }
  function size() {
    if (!ctx) return;
    const w = Math.max(280, Math.floor($(".gl-stage").getBoundingClientRect().width));
    G = M.geometry(data, w);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(G.height * dpr);
    canvas.style.height = `${G.height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  // ---------------------------------------------------------------- drawing
  function draw() {
    if (!G || !ctx) return;
    ctx.clearRect(0, 0, G.width, G.height);
    const fs = G.small ? { title: 13, tick: 9, lab: 9.5 } : { title: 15, tick: 10, lab: 10.5 };
    for (const t of data.texts) {
      const pn = G.panels.find((p) => p.id === t.id), ys = M.yScale(data, t.id), y = (v) => M.yOf(G, data, t.id, v);
      const on = t.id === st.focus;
      // the panel's head: the text's name, in the display face
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillStyle = on ? C.accent : C.ink;
      ctx.font = `750 ${fs.title}px ${C.fat}`;
      ctx.fillText(t.title, G.left, pn.top + fs.title + 1);
      const tw = ctx.measureText(t.title).width;
      ctx.fillStyle = C.ink3;
      ctx.font = `400 ${fs.lab}px ${C.serif}`;
      ctx.fillText(M.panelNote(G), G.left + tw + 8, pn.top + fs.title + 1);
      // the scale: a ruled panel with the loss in figures at the left
      ctx.fillStyle = C.rule;
      for (const v of ys.ticks) ctx.fillRect(G.left, Math.round(y(v)), G.width - G.left - G.right, 1);
      ctx.fillStyle = C.ink2;
      ctx.font = `500 ${fs.tick}px ${C.type}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const v of ys.ticks) ctx.fillText(Number.isInteger(v) ? String(v) : v.toFixed(1), G.left - 6, y(v));
      ctx.fillStyle = C.ink;
      ctx.fillRect(G.left, pn.y0 + pn.h, G.width - G.left - G.right, 1);
      // the slugs
      const ps = M.points(data, t.id, st.seed), lo = M.lowest(data, t.id, st.seed);
      // the step being read: a guide down the panel
      {
        const x = Math.round(G.x(ps[st.i].passes));
        ctx.fillStyle = C.tint;
        for (let yy = pn.y0; yy < pn.y0 + pn.h; yy += 4) ctx.fillRect(x, yy, 1, 2);
      }
      for (const p of ps) {
        const x = G.x(p.passes), top = y(p.held), foot = y(p.train), w = G.sw, me = p.i === st.i;
        ctx.fillStyle = me ? C.tint : C.slug;
        ctx.fillRect(x - w / 2, top, w, foot - top);
        // the leading: a hairline for each half nat
        ctx.fillStyle = me ? C.accent : C.ink3;
        for (const r of M.rules(p.train, p.held)) ctx.fillRect(x - w / 2, Math.round(y(r)), w, 1);
        // the head (held-out) and the foot (training), heavier
        ctx.fillStyle = me ? C.accent : C.ink;
        ctx.fillRect(x - w / 2 - 1.5, top - 1, w + 3, 2.2);
        ctx.fillRect(x - w / 2 - 1.5, foot - 1.2, w + 3, 2.2);
        // in the seed means, each seed's own head and foot as short ticks beside the slug
        if (M.isMean(st.seed) && G.tick) {
          ctx.fillStyle = me ? C.accent : C.ink2;
          for (const v of [...p.seedsHeld, ...p.seedsTrain]) ctx.fillRect(x + w / 2 + 1, Math.round(y(v)), G.tick, 1);
        }
        if (p.i === lo.i) {
          ctx.beginPath();
          ctx.moveTo(x - 4, top - 8); ctx.lineTo(x + 4, top - 8); ctx.lineTo(x, top - 3); ctx.closePath();
          ctx.fillStyle = me ? C.accent : C.ink;
          ctx.fill();
        }
        if (me) {
          ctx.fillStyle = C.accent;
          ctx.font = `700 ${fs.tick}px ${C.type}`;
          ctx.textBaseline = "alphabetic";
          ctx.textAlign = x > G.width - 60 ? "right" : x < G.left + 40 ? "left" : "center";
          const ty = Math.max(pn.y0 + fs.tick, top - (p.i === lo.i ? 11 : 5));
          ctx.fillText(M.f3(p.gap), ctx.textAlign === "right" ? x + w / 2 + 2 : ctx.textAlign === "left" ? x - w / 2 - 2 : x, ty);
        }
      }
    }
    // the passes axis, shared
    const ay = G.panels.at(-1).y0 + G.ph;
    ctx.fillStyle = C.ink2;
    ctx.font = `500 ${fs.tick}px ${C.type}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let d = Math.floor(G.xs.lo); d <= Math.ceil(G.xs.hi); d++) {
      for (let m = 1; m < 10; m++) {
        const v = m * 10 ** d, x = G.x(v);
        if (x < G.left - 0.5 || x > G.width - G.right + 0.5) continue;
        ctx.fillStyle = m === 1 ? C.ink : C.ink3;
        ctx.fillRect(Math.round(x), ay, 1, m === 1 ? 6 : 3);
        if (m === 1) { ctx.fillStyle = C.ink2; ctx.fillText(v >= 1 ? n0(v) : String(v), x, ay + 8); }
      }
    }
    ctx.fillStyle = C.ink2;
    ctx.font = `400 ${fs.lab}px ${C.serif}`;
    ctx.fillText(M.AXIS, G.left + (G.width - G.left - G.right) / 2, ay + 8 + fs.tick + 5);
  }
  const n0 = (v) => v.toLocaleString("en-US");

  // ---------------------------------------------------------------- words
  function words() {
    $(".gl-out").textContent = M.stepText(data, st.i);
    range.setAttribute("aria-valuetext", M.stepText(data, st.i));
    $(".gl-view").textContent = M.sayView(data, st.seed);
    const rows = M.slipRows(data, st.seed, st.i).map((r) => `<div class="gl-tr${r.id === st.focus ? " is-on" : ""}" role="row"><span role="cell">${esc(r.title)}</span><span role="cell">${r.passes}</span><span role="cell">${r.held}</span><span role="cell">${r.train}</span><span role="cell"><b>${r.gap}</b></span></div>`).join("");
    slipEl.innerHTML = `<p class="gl-slip-head"><b>${esc(M.stepText(data, st.i))}</b><span>${M.isMean(st.seed) ? "seed means" : `seed ${st.seed}`}</span></p>
      <div class="gl-tab" role="table" aria-label="Every text at this scoring step"><div class="gl-tr gl-th" role="row"><span role="columnheader">Text</span><span role="columnheader">Passes</span><span role="columnheader">Held-out</span><span role="columnheader">Training</span><span role="columnheader">Gap</span></div>${rows}</div>
      <p class="gl-say">${esc(M.sayStep(data, st.focus, st.seed, st.i))}</p>
      <p class="gl-say gl-say-2">${esc(M.sayText(data, st.focus, st.seed))}</p>`;
  }
  function update() { range.value = String(st.i); seedInputs.forEach((x) => { x.checked = x.value === String(st.seed); }); words(); draw(); }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    st.timer = 0;
    statusEl.textContent = "Tap a slug to read its step.";
  }
  range.addEventListener("input", () => { touch(); st.i = Number(range.value); update(); say(M.announceStep(data, st.seed, st.i)); });
  seedInputs.forEach((x) => x.addEventListener("change", () => { touch(); st.seed = x.value === "mean" ? "mean" : Number(x.value); update(); say(M.announceStep(data, st.seed, st.i)); }));
  canvas.addEventListener("click", (e) => {
    touch();
    const r = canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const pn = G.panels.find((p) => py >= p.top && py <= p.y0 + p.h + 6);
    if (!pn) return;
    const ps = M.points(data, pn.id, st.seed);
    const near = ps.reduce((a, p) => (Math.abs(G.x(p.passes) - px) < Math.abs(G.x(a.passes) - px) ? p : a), ps[0]);
    st.focus = pn.id;
    if (Math.abs(G.x(near.passes) - px) < 24) st.i = near.i;
    update();
    say(M.sayStep(data, st.focus, st.seed, st.i));
  });
  canvas.addEventListener("keydown", (e) => {
    const k = data.texts.findIndex((t) => t.id === st.focus);
    if (e.key === "ArrowRight") st.i = Math.min(n - 1, st.i + 1);
    else if (e.key === "ArrowLeft") st.i = Math.max(0, st.i - 1);
    else if (e.key === "ArrowDown") st.focus = data.texts[Math.min(data.texts.length - 1, k + 1)].id;
    else if (e.key === "ArrowUp") st.focus = data.texts[Math.max(0, k - 1)].id;
    else if (e.key === "Home") st.i = 0;
    else if (e.key === "End") st.i = n - 1;
    else return;
    e.preventDefault();
    touch();
    update();
    say(e.key === "ArrowUp" || e.key === "ArrowDown" ? M.sayStep(data, st.focus, st.seed, st.i) : M.announceStep(data, st.seed, st.i));
  });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // the tour waits while a pointer is over the plate or focus is in it
  root.addEventListener("pointerenter", () => { st.pointer = true; wake(); });
  root.addEventListener("pointerleave", () => { st.pointer = false; wake(); });
  root.addEventListener("focusin", () => { st.inside = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.inside = false; wake(); } });

  // ---------------------------------------------------------------- alive: the steps in order, one seed view after another
  const views = ["mean", ...data.seeds];
  function next() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden || st.inside || st.pointer) return;
    if (st.i >= n - 1) {
      st.tour++;
      st.seed = views[st.tour % views.length];
      st.i = 0;
    } else st.i++;
    update();
    st.timer = setTimeout(next, st.i === n - 1 ? T.hold : T.step);
  }
  function wake() {
    if (st.touched || reduced.matches) return;
    if (st.visible && !document.hidden && !st.inside && !st.pointer) { if (!st.timer) st.timer = setTimeout(next, T.first); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }

  const repaint = () => { inks(); draw(); };
  new MutationObserver(repaint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", repaint);
  let lastW = 0;
  if (!ctx) { words(); return; }
  new ResizeObserver(() => {
    const w = Math.floor($(".gl-stage").getBoundingClientRect().width);
    if (w !== lastW) { lastW = w; size(); }
  }).observe($(".gl-stage"));

  // ---------------------------------------------------------------- first print: the last step, seed means; with motion, it starts from the first
  // the words first; the fonts only change how the panels are measured and drawn
  update();
  await document.fonts?.ready;
  inks();
  size();
  new IntersectionObserver((es) => { st.visible = es[es.length - 1].isIntersecting; wake(); }, { threshold: 0.2 }).observe(canvas);
  document.addEventListener("visibilitychange", wake);
  // reduced motion turned on: the tour stops on the step it shows (there is no motion between steps to finish)
  reduced.addEventListener("change", () => { if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; if (!st.touched) statusEl.textContent = ""; draw(); } else wake(); });
  if (!reduced.matches) statusEl.textContent = "Stepping through the scoring steps on its own · move the slider, tap a slug, or pick a seed to take over";

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".gl-checked").textContent = c.line;
  }).catch(() => {});
}
