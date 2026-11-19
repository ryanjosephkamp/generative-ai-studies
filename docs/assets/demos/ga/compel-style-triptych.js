// Chapter VI's second live plate "One robot prompt, three styles" (kind compel-style-triptych): the 4C
// sweep as a comparison specimen, three columns set side by side as a foundry sets one text in three
// faces. Each column is one style prompt: its name, the image at the chosen weight (cropped in the page
// from the study's contact sheet), the two CLIP similarities, and a ladder of every style weight from 0
// to 1. On each rung that was run, a bar leans left in the book's ink where CLIP rates the image closer
// to the robot prompt, and right in the chapter's ink where it rates it closer to the style prompt; a
// bracket joins the last rung run where the robot leads and the first where the style leads. Rungs not
// run are hatched, and the van Gogh column also carries the 4B sweep's weights as thin rungs. A change of
// weight, seed, or run shows its images, numbers, ladders, and sentence together, once that run's
// contact sheet has loaded; until then, the columns say they are loading. Left alone, the plate steps up
// the weights, then the other seed, then March's strings; a pointer or keyboard focus on it holds it
// still. Every number and sentence comes from compel-style-triptych-model.js, which
// tools/ga/compel-style-triptych.check.mjs holds to the study.
const KIND = "compel-style-triptych";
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
  mount(fig).catch(() => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="cst-msg">This live plate could not load its data.</p>`;
  });
}

const T = { step: 2200, end: 3000, first: 1200, say: 300 };
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const DPR = () => Math.min(2, window.devicePixelRatio || 1);
const loadImg = (url) => new Promise((ok, no) => { const im = new Image(); im.decoding = "async"; im.onload = () => ok(im); im.onerror = () => no(new Error(url)); im.src = url; });
const L = M.LABELS;

async function mount(fig) {
  const id = `${KIND}-${++uid}`;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const res = await fetch(src);
  if (!res.ok) throw new Error("no data");
  const data = await res.json();
  if (!data.styles || !data.styles.length) { root.innerHTML = `<p class="cst-msg">This live plate has no data to show.</p>`; return; }
  const media = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;
  const TAGS = M.tags(data), n = M.count(data), RUNGS = M.rungs(data);

  root.innerHTML = `
<div class="cst">
  <div class="cst-controls">
    <fieldset class="cst-weights"><legend>Weights (content, style)</legend>${Array.from({ length: n }, (_, i) => `
      <label class="cst-sort"><input type="radio" name="${id}-w" value="${i}"><span>${M.weightLabel(data, i)}</span></label>`).join("")}
    </fieldset>
    <fieldset class="cst-seeds"><legend>Seed</legend>${data.seeds.map((s) => `
      <label class="cst-sort"><input type="radio" name="${id}-s" value="${s}"><span>${s}</span></label>`).join("")}
    </fieldset>
    <fieldset class="cst-arms"><legend>Run</legend>${M.ARMS.map((a) => `
      <label class="cst-sort is-wide"><input type="radio" name="${id}-a" value="${a}"><span><b>${M.ARM_NAME[a]}</b><i>${M.ARM_SUB[a]}</i></span></label>`).join("")}
    </fieldset>
  </div>
  <div class="cst-spread">
    <div class="cst-gutter" aria-hidden="true"><p class="cst-gl">${L.rungs.join("<br>")}</p><svg class="cst-glad"></svg></div>${TAGS.map((t, k) => `
    <section class="cst-col" data-tag="${t}" aria-label="${esc(M.STYLE_NAME[t])}">
      <h4 class="cst-name">${esc(M.STYLE_NAME[t])}</h4>
      <p class="cst-prompt">“${esc(data.styles[k].prompt)}”</p>
      <div class="cst-plate"><canvas role="img"></canvas><p class="cst-wait" hidden></p></div>
      <p class="cst-read"><span class="cst-rc"><i>${L.readRobot}</i><b></b></span><span class="cst-rs"><i>${L.readStyle}</i><b></b></span></p>
      <svg class="cst-lad" aria-hidden="true"></svg>
      <table class="vh cst-rungs"><caption></caption><thead><tr><th scope="col">Style weight</th><th scope="col">Sweep</th><th scope="col">CLIP, robot</th><th scope="col">CLIP, style</th><th scope="col">Closer to</th></tr></thead><tbody></tbody></table>
    </section>`).join("")}
  </div>
  <p class="cst-key"><span><i class="k-robot"></i>${L.key[0]}</span><span><i class="k-style"></i>${L.key[1]}</span><span><i class="k-cross"></i>${L.key[2]}</span><span><i class="k-none"></i>${L.key[3]}</span><span><i class="k-4b"></i>${L.key[4]}</span></p>
  <p class="cst-say"></p>
  <p class="cst-live vh" aria-live="polite"></p>
  <p class="cst-status" aria-hidden="true"></p>
  <div class="cst-notes">${M.notes(data).map((p) => `<p>${esc(p)}</p>`).join("")}
    <p class="cst-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const sayEl = $(".cst-say"), liveEl = $(".cst-live"), statusEl = $(".cst-status");
  const inputs = { w: [...root.querySelectorAll(`input[name="${id}-w"]`)], s: [...root.querySelectorAll(`input[name="${id}-s"]`)], a: [...root.querySelectorAll(`input[name="${id}-a"]`)] };
  const cols = Object.fromEntries(TAGS.map((t) => [t, root.querySelector(`.cst-col[data-tag="${t}"]`)]));
  const st = { ch: M.first(data), touched: false, visible: false, hover: false, focus: false, timer: 0, tourAt: 0, sheets: {}, ready: {}, ticket: 0, sayT: 0 };
  st.tourAt = M.tour(data).findIndex((c) => c.arm === st.ch.arm && c.seed === st.ch.seed && c.i === st.ch.i);
  const showStatus = () => { statusEl.textContent = M.status({ touched: st.touched, reduced: reduced.matches }); };
  // a sheet loads once; a failed load is tried again on the next change
  function sheetOf(arm) {
    if (!st.sheets[arm]) st.sheets[arm] = loadImg(media(data.sheets[arm].file)).then((im) => { st.ready[arm] = true; return { im }; }, () => { delete st.sheets[arm]; return { im: null }; });
    return st.sheets[arm];
  }

  // ---------------------------------------------------------------- the gutter and the ladders
  const H = RUNGS[RUNGS.length - 1].y + RUNGS[RUNGS.length - 1].h;
  function drawGutter() {
    const g = $(".cst-glad"), w = 34;
    g.setAttribute("viewBox", `0 0 ${w} ${H}`);
    g.setAttribute("width", w);
    g.setAttribute("height", H);
    g.innerHTML = RUNGS.map((r) => (r.kind === "none" && r.w !== "0.9" ? "" : `<text x="${w - 4}" y="${r.y + r.h / 2 + 3.5}" text-anchor="end" class="${r.kind === "4c" ? "is-run" : ""}${r.kind === "none" ? " is-none" : ""}">${r.w === "0.9" ? "0.9–1" : r.w}</text>`)).join("");
  }
  function drawLadder(t, ch) {
    const svg = cols[t].querySelector(".cst-lad"), lad = M.ladderSVG(data, ch, t, svg.getBoundingClientRect().width || 200, id);
    svg.setAttribute("viewBox", `0 0 ${lad.w} ${lad.h}`);
    svg.setAttribute("width", lad.w);
    svg.setAttribute("height", lad.h);
    svg.innerHTML = lad.svg;
    const table = cols[t].querySelector(".cst-rungs");
    table.querySelector("caption").textContent = `${M.STYLE_NAME[t]}, ${M.ARM_NAME[ch.arm]}, seed ${ch.seed}: every style weight from 0 to 1`;
    table.querySelector("tbody").innerHTML = M.rungTable(data, ch, t).map((r) => `<tr><th scope="row">${r[0]}</th>${r.slice(1).map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
  }

  // ---------------------------------------------------------------- the images, read with their numbers
  // a change shows nothing of the old choice: until the new run's sheet has loaded, each column says it
  // is loading; then the images, numbers, ladders, and sentence all change together
  function blank(message) {
    for (const t of TAGS) {
      const col = cols[t], cv = col.querySelector("canvas"), wait = col.querySelector(".cst-wait");
      cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
      cv.setAttribute("aria-label", message);
      wait.hidden = false;
      wait.textContent = message;
      col.querySelector(".cst-rc b").textContent = "";
      col.querySelector(".cst-rs b").textContent = "";
      col.querySelector(".cst-lad").innerHTML = "";
      col.querySelector(".cst-rungs tbody").innerHTML = "";
    }
    sayEl.textContent = "";
  }
  async function render() {
    const ch = { ...st.ch }, ticket = ++st.ticket;
    for (const inp of inputs.w) inp.checked = Number(inp.value) === ch.i;
    for (const inp of inputs.s) inp.checked = Number(inp.value) === ch.seed;
    for (const inp of inputs.a) inp.checked = inp.value === ch.arm;
    // at once, before anything else runs: nothing of the old choice stays on screen while the new run loads
    if (!st.ready[ch.arm]) blank(L.loading);
    const { im: sheet } = await sheetOf(ch.arm);
    if (ticket !== st.ticket) return;
    for (const t of TAGS) {
      const col = cols[t], f = M.frameOf(data, ch, t), cv = col.querySelector("canvas"), wait = col.querySelector(".cst-wait");
      const w = Math.round(cv.getBoundingClientRect().width * DPR());
      if (w && cv.width !== w) { cv.width = w; cv.height = w; }
      const ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, cv.width, cv.height);
      if (!sheet) {
        wait.hidden = false;
        wait.textContent = L.missing;
        cv.setAttribute("aria-label", L.missing);
      } else {
        wait.hidden = true;
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        const [x, y, s] = f.crop;
        ctx.drawImage(sheet, x, y, s, s, 0, 0, cv.width, cv.height);
        cv.setAttribute("aria-label", `${M.STYLE_NAME[t]}, ${M.ARM_NAME[ch.arm]}, ${M.weightLabel(data, ch.i)}, seed ${ch.seed}: ${M.describe(ch, t)}.`);
      }
      col.querySelector(".cst-rc b").textContent = M.clipT(f.clip_content);
      col.querySelector(".cst-rs b").textContent = M.clipT(f.clip_style);
      const ahead = Number(f.clip_style) > Number(f.clip_content) && M.clipT(f.clip_style) !== M.clipT(f.clip_content);
      col.querySelector(".cst-read").dataset.ahead = ahead ? "style" : "robot";
      drawLadder(t, ch);
    }
    drawGutter();
    sayEl.textContent = M.say(data, ch);
    clearTimeout(st.sayT);
    if (st.touched) st.sayT = setTimeout(() => { liveEl.textContent = M.announce(data, ch); }, T.say);
  }
  function choose(next) { st.ch = next; render(); }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    st.timer = 0;
    showStatus();
  }
  inputs.w.forEach((inp) => inp.addEventListener("change", () => { touch(); choose({ ...st.ch, i: Number(inp.value) }); }));
  inputs.s.forEach((inp) => inp.addEventListener("change", () => { touch(); choose({ ...st.ch, seed: Number(inp.value) }); }));
  inputs.a.forEach((inp) => inp.addEventListener("change", () => { touch(); choose({ ...st.ch, arm: inp.value }); }));
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // the plate holds still while a pointer is over it or the keyboard focus is in it, and resumes only
  // when both have left
  root.addEventListener("pointerenter", () => { st.hover = true; });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; clearTimeout(st.timer); st.timer = 0; });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- alive
  const order = M.tour(data);
  function stepOn() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden) return;
    if (st.hover || st.focus) { schedule(T.step); return; }
    st.tourAt = (st.tourAt + 1) % order.length;
    const c = order[st.tourAt];
    choose(c);
    schedule(c.i === n - 1 ? T.end : T.step);
  }
  function schedule(ms) {
    clearTimeout(st.timer);
    if (st.touched || reduced.matches) return;
    st.timer = setTimeout(stepOn, ms);
  }
  function wake() {
    if (st.touched || reduced.matches || st.hover || st.focus) return;
    if (st.visible && !document.hidden) { if (!st.timer) schedule(T.first); }
    else { clearTimeout(st.timer); st.timer = 0; }
  }
  // the plate moves on its own while it is in reading view (the model's rule), so a plate taller than a
  // phone's screen moves once it fills that screen
  new IntersectionObserver((es) => {
    const e = es[es.length - 1];
    st.visible = e.isIntersecting && M.inReadingView(e.intersectionRect.height, e.boundingClientRect.height, e.rootBounds ? e.rootBounds.height : innerHeight);
    wake();
  }, { threshold: M.VIEW_STEPS }).observe(root);
  document.addEventListener("visibilitychange", wake);
  reduced.addEventListener("change", () => {
    if (reduced.matches) { clearTimeout(st.timer); st.timer = 0; root.getAnimations({ subtree: true }).forEach((a) => a.finish()); }
    else wake();
    showStatus();
  });
  // redraw when the spread's width changes (its height follows its content)
  let rz = 0, lastW = 0;
  new ResizeObserver((es) => { const w = Math.round(es[0].contentRect.width); if (w === lastW) return; lastW = w; cancelAnimationFrame(rz); rz = requestAnimationFrame(render); }).observe($(".cst-spread"));

  render();
  showStatus();

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".cst-checked").textContent = c.line;
  }).catch(() => {});
}
