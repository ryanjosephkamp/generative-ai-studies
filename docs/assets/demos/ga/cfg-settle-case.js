// Chapter V's second live plate "When each pair settles" (kind cfg-settle-case): the study's settled
// steps for all 12 prompt-seed pairs at all eight guidance values, set as a type case. Each guidance
// value is a column, each step count the run measured a row (the latest at the top, under a row for
// pairs that never settle by 30 steps), and each pair is a sort, marked with its prompt's figure, filed
// in the compartment of the step at which it settles. A rule marks each column's median. Changing the
// measure files every sort straight into its new compartment, where those that moved re-ink. The chosen pair's sorts are linked across the columns, and its line
// of measured similarities, step by step, is set below the case like a line in a composing stick: the
// sorts at or above the study's threshold are inked, and the settled run is bracketed. Left alone, the
// plate reads each pair in turn, then the next measure. Every number and sentence comes from
// cfg-settle-case-model.js, which tools/ga/cfg-settle-case.check.mjs holds to the study.
const KIND = "cfg-settle-case";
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
    if (root) root.innerHTML = `<p class="csc-error">This live plate could not load its data.</p>`;
  });
}

const T = { read: 2600, measure: 3400, first: 1200, ink: 360, say: 300 };
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const res = await fetch(src);
  if (!res.ok) throw new Error("no data");
  const data = await res.json();
  if (!data.pairs || !data.pairs.length) { root.innerHTML = `<p class="csc-error">This live plate has no pairs to show.</p>`; return; }
  const G = data.guidance.length, K = data.pairs.length;

  root.innerHTML = `
<div class="csc">
  <fieldset class="csc-measures"><legend>Close to the 50-step image by</legend>${M.MEASURES.map((m) => `
    <label class="csc-m"><input type="radio" name="csc-m-${id}" value="${m}"><span><b>${M.MEASURE_NAME[m]}</b><i>at least ${data.thresholds[m]}</i></span></label>`).join("")}
  </fieldset>
  <div class="csc-body">
    <div class="csc-casewrap">
      <div class="csc-case" tabindex="0" role="group" aria-roledescription="type case"></div>
      <table class="vh csc-casetable"><caption></caption><thead></thead><tbody></tbody></table>
      <svg class="csc-under" aria-hidden="true"></svg>
    </div>
    <div class="csc-side">
      <p class="csc-key"><span class="csc-keyhead">Each sort is a prompt-seed pair, marked with its prompt:</span>${M.SHORT.map((s, p) => `<span><i class="csc-sortk">${p + 1}</i>${esc(s)}</span>`).join("")}<span><i class="csc-medk"></i>the column's median (never counts as 50)</span><span><i class="csc-pathk"></i>${esc(M.LABELS.pathKey)}</span></p>
      <div class="csc-pairs" role="radiogroup" aria-label="Prompt-seed pair">${M.SHORT.map((s, p) => `
        <div class="csc-prow"><span class="csc-pname"><i>${p + 1}</i>${esc(s)}</span>${data.seeds.map((seed) => {
          const k = data.pairs.findIndex((x) => x.prompt === p && x.seed === seed);
          return `<button type="button" role="radio" class="csc-pb" data-k="${k}" aria-label="${esc(M.pairName(data, k))}">${seed}</button>`;
        }).join("")}</div>`).join("")}
      </div>
    </div>
  </div>
  <section class="csc-stickwrap" aria-label="The chosen pair, step by step">
    <p class="csc-stickhead"><b></b><span></span></p>
    <div class="csc-stick" aria-hidden="true"></div>
    <table class="vh csc-sticktable"><caption></caption><thead><tr><th scope="col">Steps</th><th scope="col">Similarity to the 50-step image</th><th scope="col">At the threshold or above</th><th scope="col">Settled run</th></tr></thead><tbody></tbody></table>
  </section>
  <p class="csc-say"></p>
  <p class="csc-live vh" aria-live="polite"></p>
  <p class="csc-status" aria-hidden="true"></p>
  <div class="csc-notes">
    <p>Every image here is PNDM with leading spacing, the reference arm, compared with the 50-step image of the same prompt, seed, and guidance. A pair <b>settles</b> at the smallest step count from which every later step count the run measured, up to 30, gives an image at the threshold or above: ${data.thresholds.clip_cos} for the two CLIP image cosines, and ${data.thresholds.ssim} for SSIM. A pair still below the threshold at 30 steps <b>never settles</b> by 30 steps; the study counts it as 50 in a median. Each step count is a separate run with its own timesteps, so settling describes how much the final image depends on the step count. The 50-step image is a reference, not a limit.</p>
    <p class="csc-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const caseEl = $(".csc-case"), under = $(".csc-under"), stickEl = $(".csc-stick"), sayEl = $(".csc-say"), liveEl = $(".csc-live"), statusEl = $(".csc-status");
  const mInputs = [...root.querySelectorAll(`input[name="csc-m-${id}"]`)];
  const pairBtns = [...root.querySelectorAll(".csc-pb")];
  const st = { ch: M.first(data), touched: false, visible: false, hover: false, focus: false, timer: 0, tourAt: 0, sorts: new Map(), sayT: 0 };
  const showStatus = () => { statusEl.textContent = M.status({ touched: st.touched, reduced: reduced.matches }); };

  // ---------------------------------------------------------------- the case
  // the frame of the case is built once; the sorts are kept, keyed by pair and guidance, so that a change
  // of measure moves each sort from its old compartment to its new one
  function frame() {
    const rows = M.caseOf(data, st.ch.m).rows;
    let h = `<div class="csc-row csc-head"><span class="csc-rl"><i>settles at</i><i>guidance →</i></span>${data.guidance.map((_, g) => `<button type="button" class="csc-gh" data-g="${g}" aria-label="Guidance ${M.guidanceLabel(data, g)}">${M.guidanceLabel(data, g)}</button>`).join("")}</div>`;
    rows.forEach((row, r) => {
      h += `<div class="csc-row${row.step === null ? " is-never" : ""}" data-r="${r}"><span class="csc-rl">${row.step === null ? `never<small>by ${data.steps[data.steps.length - 1]}</small>` : row.step}</span>${data.guidance.map((_, g) => `<span class="csc-cell" data-r="${r}" data-g="${g}"></span>`).join("")}</div>`;
    });
    h += `<div class="csc-row csc-foot"><span class="csc-rl">median</span>${data.guidance.map((_, g) => `<span class="csc-med" data-g="${g}"></span>`).join("")}</div>`;
    caseEl.innerHTML = h;
    for (let k = 0; k < K; k++) for (let g = 0; g < G; g++) {
      // a sort is a mark on the overview; the pair buttons and the column heads are the controls
      const el = document.createElement("span");
      el.setAttribute("aria-hidden", "true");
      el.className = "csc-sort";
      el.dataset.k = k;
      el.dataset.g = g;
      el.textContent = M.sortFigure(data, k);
      st.sorts.set(`${k}|${g}`, el);
    }
  }
  function file(animate) {
    // every sort goes straight to its new compartment; those that moved re-ink there (no sort ever stands
    // anywhere but in a measured compartment)
    const before = new Map();
    for (const [key, el] of st.sorts) before.set(key, el.parentElement);
    const cs = M.caseOf(data, st.ch.m);
    cs.cells.forEach((row, r) => row.forEach((ks, g) => {
      const cell = caseEl.querySelector(`.csc-cell[data-r="${r}"][data-g="${g}"]`);
      cell.replaceChildren(...ks.map((k) => st.sorts.get(`${k}|${g}`)));
      cell.classList.toggle("is-empty", ks.length === 0);
    }));
    caseEl.querySelectorAll(".csc-row[data-r]").forEach((rowEl, r) => rowEl.classList.toggle("is-empty", cs.cells[r].every((ks) => ks.length === 0)));
    cs.cols.forEach((c, g) => { const el = caseEl.querySelector(`.csc-med[data-g="${g}"]`); el.textContent = M.medianText(data, c.median); el.classList.toggle("is-never", c.median === data.reference_steps); });
    for (const [key, el] of st.sorts) {
      const [k, g] = key.split("|").map(Number);
      el.title = M.sortLabel(data, { m: st.ch.m, g, k });
      if (animate && !reduced.matches && before.get(key) && before.get(key) !== el.parentElement) el.animate([{ opacity: 0.15 }, { opacity: 1 }], { duration: T.ink, easing: "ease-out" });
    }
  }
  // the medians and the chosen pair's line across the columns, drawn under the sorts (the line only joins
  // the columns; a sort's figure always prints over it)
  function overlay() {
    const box = caseEl.getBoundingClientRect();
    under.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    under.setAttribute("width", box.width);
    under.setAttribute("height", box.height);
    const cs = M.caseOf(data, st.ch.m), rowEls = [...caseEl.querySelectorAll(".csc-row[data-r]")];
    let s = "";
    cs.cols.forEach((c, g) => {
      const cell = caseEl.querySelector(`.csc-cell[data-r="0"][data-g="${g}"]`).getBoundingClientRect();
      const pos = M.medianRow(data, c.median), i = Math.floor(pos), frac = pos - i;
      let y;
      if (frac === 0) { const a = rowEls[i - 1].getBoundingClientRect(), b = rowEls[i].getBoundingClientRect(); y = (a.bottom + b.top) / 2; }
      else { const r = rowEls[i].getBoundingClientRect(); y = r.top + r.height / 2; }
      s += `<line class="med" x1="${cell.left - box.left + 1}" x2="${cell.right - box.left - 1}" y1="${y - box.top}" y2="${y - box.top}"/>`;
    });
    // the medians and the chosen pair's line both lie under the sorts
    const pts = data.guidance.map((_, g) => { const r = st.sorts.get(`${st.ch.k}|${g}`).getBoundingClientRect(); return `${(r.left + r.width / 2 - box.left).toFixed(1)},${(r.top + r.height / 2 - box.top).toFixed(1)}`; });
    s += `<polyline class="path" points="${pts.join(" ")}"/>`;
    under.innerHTML = s;
  }

  // ---------------------------------------------------------------- the stick and the words
  function drawStick() {
    const ch = st.ch, cells = M.stick(data, ch), sl = M.settledOf(data, ch.m, ch.g, ch.k);
    $(".csc-stickhead b").textContent = `${M.pairName(data, ch.k)} · guidance ${M.guidanceLabel(data, ch.g)}`;
    $(".csc-stickhead span").textContent = `${M.MEASURE_NAME[ch.m]} with the 50-step image at each step count, inked at ${data.thresholds[ch.m]} or more; ${M.LABELS.stickNote}`;
    const t = $(".csc-sticktable");
    t.querySelector("caption").textContent = `${M.pairName(data, ch.k)}, guidance ${M.guidanceLabel(data, ch.g)}, ${M.MEASURE_NAME[ch.m]} with the 50-step image (threshold ${data.thresholds[ch.m]})`;
    t.querySelector("tbody").innerHTML = M.stickRows(data, ch).map((r) => `<tr><th scope="row">${r[0]}</th><td>${r[1]}</td><td>${r[2]}</td><td>${r[3]}</td></tr>`).join("");
    stickEl.innerHTML = cells.map((c) => `<span class="csc-s${c.over ? " is-over" : ""}${c.run ? " is-run" : ""}${c.start ? " is-start" : ""}"><i>${c.steps}</i><b>${c.text}</b></span>`).join("")
      + `<span class="csc-s is-ref"><i>${data.reference_steps}</i><b>ref.</b></span>`
      + `<span class="csc-verdict">${sl === null ? `never settles by ${data.steps[data.steps.length - 1]}` : `settles at ${sl}`}</span>`;
    stickEl.setAttribute("aria-label", cells.map((c) => `${c.steps} steps ${c.text}`).join(", "));
  }
  function select(ch, how = {}) {
    const mChanged = ch.m !== st.ch.m;
    st.ch = ch;
    for (const inp of mInputs) inp.checked = inp.value === ch.m;
    if (mChanged || how.first) file(!how.first);
    for (const [key, el] of st.sorts) {
      const [k, g] = key.split("|").map(Number);
      el.classList.toggle("is-pair", k === ch.k);
      el.classList.toggle("is-sel", k === ch.k && g === ch.g);
    }
    caseEl.querySelectorAll(".csc-gh").forEach((b) => { const on = Number(b.dataset.g) === ch.g; b.classList.toggle("is-on", on); b.setAttribute("aria-pressed", String(on)); });
    caseEl.querySelectorAll(".csc-cell").forEach((c) => c.classList.toggle("is-col", Number(c.dataset.g) === ch.g));
    pairBtns.forEach((b) => { const on = Number(b.dataset.k) === ch.k; b.classList.toggle("is-on", on); b.setAttribute("aria-checked", String(on)); b.tabIndex = on ? 0 : -1; });
    caseEl.setAttribute("aria-label", `${M.sortLabel(data, ch)}. Arrow keys: left and right change the guidance, up and down the pair.`);
    const ct = $(".csc-casetable");
    ct.querySelector("caption").textContent = `${M.LABELS.caseCaption}, by ${M.MEASURE_NAME[ch.m]} (threshold ${data.thresholds[ch.m]})`;
    ct.querySelector("thead").innerHTML = `<tr><th scope="col">Pair</th>${data.guidance.map((_, g) => `<th scope="col">Guidance ${M.guidanceLabel(data, g)}</th>`).join("")}</tr>`;
    ct.querySelector("tbody").innerHTML = M.caseRows(data, ch.m).map((r) => `<tr><th scope="row">${r[0]}</th>${r.slice(1).map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
    overlay();
    drawStick();
    sayEl.textContent = M.say(data, ch);
    clearTimeout(st.sayT);
    if (st.touched) st.sayT = setTimeout(() => { liveEl.textContent = M.announce(data, ch); }, T.say);
    showStatus();
  }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    st.timer = 0;
    showStatus();
  }
  mInputs.forEach((inp) => inp.addEventListener("change", () => { touch(); select({ ...st.ch, m: inp.value }); }));
  caseEl.addEventListener("click", (e) => {
    const gh = e.target.closest(".csc-gh");
    if (gh) { touch(); select({ ...st.ch, g: Number(gh.dataset.g) }); }
  });
  caseEl.addEventListener("keydown", (e) => {
    // the arrow keys move only when the case itself has the focus (a column head is a plain button)
    if (e.target !== caseEl || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    touch();
    select(M.move(data, st.ch, e.key));
  });
  pairBtns.forEach((b) => {
    b.addEventListener("click", () => { touch(); select({ ...st.ch, k: Number(b.dataset.k) }); });
    b.addEventListener("keydown", (e) => {
      // up and down keep the seed and change the prompt, and do nothing where there is no row that way
      if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.key)) return;
      e.preventDefault();
      touch();
      const k = M.pairMove(data, st.ch.k, e.key);
      if (k === st.ch.k) return;
      select({ ...st.ch, k });
      pairBtns.find((x) => Number(x.dataset.k) === k).focus();
    });
  });
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  root.addEventListener("pointerdown", (e) => { if (e.target.closest("button, input, label")) touch(); });
  // the plate holds still while a pointer is over it or the keyboard focus is in it, and resumes only
  // when both have left
  root.addEventListener("pointerenter", () => { st.hover = true; });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; clearTimeout(st.timer); st.timer = 0; });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- alive: each pair in turn, then the next measure
  const order = M.tour(data);
  function readNext() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden) return;
    if (st.hover || st.focus) { schedule(T.read); return; }
    st.tourAt = (st.tourAt + 1) % order.length;
    const ch = order[st.tourAt];
    const newMeasure = ch.m !== st.ch.m;
    select(ch);
    schedule(newMeasure ? T.measure : T.read);
  }
  function schedule(ms) {
    clearTimeout(st.timer);
    if (st.touched || reduced.matches) return;
    st.timer = setTimeout(readNext, ms);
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
  let rz = 0;
  new ResizeObserver(() => { cancelAnimationFrame(rz); rz = requestAnimationFrame(overlay); }).observe(caseEl);

  // ---------------------------------------------------------------- first print: OpenAI's cosine, guidance 7.5, the first pair
  frame();
  select(st.ch, { first: true });

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".csc-checked").textContent = c.line;
  }).catch(() => {});
}
