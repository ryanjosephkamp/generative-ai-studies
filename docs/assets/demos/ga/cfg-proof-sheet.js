// Chapter V's live plate "The follow-up's proof sheet" (kind cfg-proof-sheet): the follow-up run's kept
// images laid out as a printer's proof sheet, one row per guidance value (or, on the fox tab, per
// scheduler and spacing) and one frame per step count the run measured. Frames whose image the
// repository keeps are printed; the others are blank, hatched slips, measured but not kept. Under each
// flower row, a control strip prints how close each step count's image is to the row's 50-step image.
// The chosen frame is shown under the glass, the large frame at the side, with a pixel scale on its
// edges while the study's own 512-pixel file is on it, between the two images its numbers are measured
// against: the decoded starting latent and the 50-step reference. A step picker under the sheet reaches
// every measured step count, kept or not. The docket below prints the measured values. Until the reader
// touches it, the plate reads its kept frames on its own; a pointer or keyboard focus on it holds it
// still. Every number and sentence comes from cfg-proof-sheet-model.js, which
// tools/ga/cfg-proof-sheet.check.mjs holds to the study.
const KIND = "cfg-proof-sheet";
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
    if (root) root.innerHTML = `<p class="cps-error">This live plate could not load its data.</p>`;
  });
}

const T = { read: 2900, first: 1200, say: 260 };
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const L = M.LABELS;

async function mount(fig) {
  const id = `${KIND}-${++uid}`;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const res = await fetch(src);
  if (!res.ok) throw new Error("no data");
  const data = await res.json();
  if (!data.flower || !data.flower.rows.length) { root.innerHTML = `<p class="cps-error">This live plate has no frames to show.</p>`; return; }
  const media = (name) => new URL(`../media/${data.media_prefix}${name}`, new URL(src, location.href)).href;
  const sheetUrl = (tab) => new URL(`../media/${data[tab].sheet.file}`, new URL(src, location.href)).href;

  root.innerHTML = `
<div class="cps">
  <fieldset class="cps-tabs"><legend>Prompt</legend>${M.TABS.map((t) => `
    <label class="cps-tab"><input type="radio" name="${id}-tab" value="${t}"><span><b>${L.tabs[t][0]}</b><i>${L.tabs[t][1]}</i></span></label>`).join("")}
  </fieldset>
  <div class="cps-body">
    <section class="cps-sheetside" aria-label="The proof sheet">
      <p class="cps-prompt"></p>
      <div class="cps-sheet"></div>
      <table class="vh cps-striptable"><caption>Cosine by OpenAI's judge to the 50-step image, at every step count the run measured</caption><tbody></tbody></table>
      <fieldset class="cps-picker"><legend>${L.steps}</legend><div class="cps-picks"></div></fieldset>
      <p class="cps-legend"></p>
    </section>
    <section class="cps-glassside" aria-label="The chosen frame">
      <p class="cps-title"><b></b><span></span></p>
      <div class="cps-under">
        <div class="cps-glass">
          <svg class="cps-reticle" aria-hidden="true"></svg>
          <div class="cps-lens"><div class="cps-thumb" role="img"></div><img class="cps-full" alt=""><div class="cps-blank"><b>${L.notKept}</b><span>${L.notKeptSub}</span></div></div>
        </div>
        <p class="cps-what"></p>
        <div class="cps-insets">
          <button type="button" class="cps-inset" data-inset="noise"><span class="cps-insetimg"></span><span class="cps-insetcap"><b>${L.start[0]}</b> ${L.start[1]}</span></button>
          <button type="button" class="cps-inset" data-inset="ref"><span class="cps-insetimg"></span><span class="cps-insetcap"><b>${L.reference[0]}</b> ${L.reference[1]}</span></button>
        </div>
      </div>
    </section>
  </div>
  <section class="cps-docket" aria-label="Measured values of the chosen frame"></section>
  <p class="cps-say"></p>
  <p class="cps-live vh" aria-live="polite"></p>
  <p class="cps-status" aria-hidden="true"></p>
  <div class="cps-notes">${M.notes(data).map((p) => `<p>${esc(p)}</p>`).join("")}
    <p class="cps-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const sheetEl = $(".cps-sheet"), glass = $(".cps-glass"), lens = $(".cps-lens"), thumb = $(".cps-thumb"), full = $(".cps-full"), docketEl = $(".cps-docket");
  const sayEl = $(".cps-say"), liveEl = $(".cps-live"), statusEl = $(".cps-status"), picksEl = $(".cps-picks"), whatEl = $(".cps-what");
  const tabInputs = [...root.querySelectorAll(`input[name="${id}-tab"]`)];
  const insets = [...root.querySelectorAll(".cps-inset")];
  const st = { ch: M.first(data), touched: false, visible: false, hover: false, focus: false, timer: 0, tourAt: 0, want: "", sayT: 0, atlas: {} };
  const showStatus = () => { statusEl.textContent = M.status(data, { touched: st.touched, reduced: reduced.matches, tab: st.ch.tab }); };

  // ---------------------------------------------------------------- the sheet
  function tileStyle(tab, t) {
    const n = data[tab].sheet.frames;
    return `background-image:url("${sheetUrl(tab)}");background-size:${n * 100}% 100%;background-position:${n > 1 ? (100 * t) / (n - 1) : 0}% 0`;
  }
  function cols(tab) {
    // a kept frame takes a share of the width; a blank one is a narrow slip (the step picker reaches it)
    return M.frames(data, tab, 0).map((f) => (f.kept ? "minmax(0, 1fr)" : "var(--slip)")).join(" ");
  }
  function drawSheet() {
    const tab = st.ch.tab, rs = M.rows(data, tab);
    const fr0 = M.frames(data, tab, 0);
    sheetEl.dataset.tab = tab;
    sheetEl.style.setProperty("--cols", cols(tab));
    let h = `<div class="cps-row cps-head" aria-hidden="true"><span class="cps-rl"><i>${tab === "flower" ? "guidance ↓<br>steps →" : "steps →"}</i></span>${fr0.map((f) => `<span class="cps-sh${f.kept ? " is-kept" : ""}">${f.kept ? f.steps : ""}</span>`).join("")}</div>`;
    rs.forEach((row, r) => {
      const lab = M.rowLabel(data, tab, r);
      h += `<div class="cps-row" role="row" data-r="${r}"><span class="cps-rl" role="rowheader">${tab === "fox" ? `<b>${esc(lab.big)}</b><i>${esc(lab.small)}</i>` : `<b>${esc(lab.big)}</b><span class="vh"> guidance</span>`}</span>`;
      for (const f of M.frames(data, tab, r)) {
        const ch = { tab, r, c: f.c, extra: null };
        h += f.kept
          ? `<button type="button" role="gridcell" class="cps-f is-kept${f.ref ? " is-ref" : ""}${st.atlas[tab] === false ? " is-missing" : ""}" data-r="${r}" data-c="${f.c}" tabindex="-1" aria-label="${esc(M.frameLabel(data, ch))}${st.atlas[tab] === false ? ", reduced copy unavailable" : ""}" style='${tileStyle(tab, f.tile)}'>${f.ref ? `<span class="cps-refmark" aria-hidden="true">R</span>` : ""}</button>`
          : `<span class="cps-f is-blank" data-r="${r}" data-c="${f.c}" aria-hidden="true"></span>`;
      }
      h += `</div>`;
      if (tab === "flower") {
        h += `<div class="cps-row cps-strip" aria-hidden="true" style="--thr:${M.thresholdHeight(data)}"><span class="cps-rl"></span>${M.strip(data, r).map((s) => `<span class="cps-bar${s.ref ? " is-ref" : ""}" data-c="${s.c}">${s.ref ? "" : `<i style="--h:${s.h}"></i>`}</span>`).join("")}</div>`;
      } else {
        h += `<div class="cps-row cps-leads" aria-hidden="true"><span class="cps-rl"></span>${row.cells.map((c, i) => `<span class="cps-lead" data-c="${i}">${M.signed(Number(c.clip) - Number(data.noise.fox.clip), 2)}</span>`).join("")}</div>`;
      }
    });
    sheetEl.innerHTML = h;
    $(".cps-striptable").hidden = tab !== "flower";
    $(".cps-striptable tbody").innerHTML = tab === "flower" ? data.flower.rows.map((_, r) => `<tr><td>${esc(M.stripText(data, r))}</td></tr>`).join("") : "";
    sheetEl.setAttribute("role", "grid");
    sheetEl.setAttribute("aria-label", tab === "flower" ? "Guidance by step count. Use the arrow keys to move between frames." : "Scheduler and spacing by step count. Use the arrow keys to move between frames.");
    $(".cps-prompt").textContent = tab === "flower"
      ? `“${data.flower.prompt}” · seed ${data.seed} · PNDM, leading spacing`
      : `“${data.fox.prompt}” · seed ${data.seed} · guidance ${Number(data.fox.rows[0].guidance)}`;
    $(".cps-legend").innerHTML = tab === "flower"
      ? `<span><i class="cps-k-kept"></i>${L.legendKept}</span><span><i class="cps-k-blank"></i>${L.legendBlank}</span><span><i class="cps-k-bar"></i>cosine (OpenAI) to the 50-step image, 0.5 to 1; the line is ${esc(data.thresholds.cos)}</span><span><b>R</b> ${L.legendRef}</span>`
      : `<span>${L.legendFox}</span>`;
    for (const inp of tabInputs) inp.checked = inp.value === tab;
    insets[0].querySelector(".cps-insetimg").setAttribute("style", st.atlas[tab] === false ? "" : tileStyle(tab, data[tab].sheet.order.indexOf(data.noise.image)));
    insets.forEach((b) => b.classList.toggle("is-missing", st.atlas[tab] === false));
  }

  // ---------------------------------------------------------------- the step picker
  // the picker is rebuilt only when its row changes, so a radio keeps the focus while it is used
  let pickRow = "", pickItems = [];
  function drawPicker() {
    const items = M.picker(data, st.ch), key = `${st.ch.tab}|${st.ch.extra === "noise" ? "noise" : st.ch.r}`;
    if (key !== pickRow) {
      pickRow = key;
      pickItems = items;
      picksEl.innerHTML = items.map((p, k) => `<label class="cps-pick${p.kept ? " is-kept" : ""}"><input type="radio" name="${id}-pick" value="${k}"><span>${p.ref ? `${p.steps}<small>ref.</small>` : p.steps}<span class="vh">${p.steps === 1 ? " step" : " steps"}${p.kept ? "" : ", image not kept"}${p.ref ? ", the reference" : ""}</span></span></label>`).join("");
      picksEl.closest("fieldset").hidden = !items.length;
      picksEl.querySelectorAll("input").forEach((inp) => inp.addEventListener("change", () => { touch(); select(pickItems[Number(inp.value)].ch); }));
    }
    picksEl.querySelectorAll("input").forEach((inp, k) => { inp.checked = !!pickItems[k] && M.same(pickItems[k].ch, st.ch); });
  }

  // ---------------------------------------------------------------- the glass and the docket
  function drawDocket() {
    const ch = st.ch, d = M.docket(data, ch);
    docketEl.innerHTML = M.docketHTML(data, ch);
    docketEl.dataset.kind = d.kind;
  }
  function drawReticle() {
    const svg = $(".cps-reticle"), w = lens.offsetWidth, pad = 14;
    if (!w) return;
    const size = w + 2 * pad;
    svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
    let s = "";
    for (let i = 0; i <= 16; i++) {
      const x = pad + (w * i) / 16, long = i % 4 === 0;
      s += `<line x1="${x}" y1="${pad - (long ? 9 : 5)}" x2="${x}" y2="${pad - 1}"/><line x1="${pad - (long ? 9 : 5)}" y1="${x}" x2="${pad - 1}" y2="${x}"/>`;
    }
    s += `<text x="${pad + w}" y="${pad - 10.5}" text-anchor="end">${L.scale}</text>`;
    svg.innerHTML = s;
  }
  // the study's file goes on the glass when it has loaded; until then, and if it fails, the reduced copy
  // shows and the pixel scale does not
  function showFull(on) {
    full.classList.toggle("is-in", on);
    glass.classList.toggle("has-full", on);
    // one image name at a time: the study's file once it is on the glass, the reduced copy until then
    full.setAttribute("aria-hidden", String(!on));
    if (on) thumb.removeAttribute("role"); else if (thumb.getAttribute("style")) thumb.setAttribute("role", "img");
    thumb.setAttribute("aria-hidden", String(on || !thumb.getAttribute("style")));
  }
  function drawGlass() {
    const ch = st.ch, name = M.settingName(data, ch), img = M.imageOf(data, ch), t = M.tileOf(data, ch);
    $(".cps-title b").textContent = name.title;
    $(".cps-title span").textContent = name.sub + (img ? "" : ` · ${L.notKept.toLowerCase()}`);
    lens.classList.toggle("is-blank", !img);
    lens.classList.remove("is-gone");
    whatEl.textContent = img ? `By eye: ${M.describe(img)}.` : "";
    if (img) {
      if (st.atlas[ch.tab] === false) thumb.removeAttribute("style"); else thumb.setAttribute("style", tileStyle(ch.tab, t));
      thumb.setAttribute("aria-label", `${name.title}, a reduced copy: ${M.describe(img)}.`);
      const url = media(img);
      full.alt = `${name.title}, the study's image: ${M.describe(img)}.`;
      if (st.want !== url) {
        st.want = url;
        showFull(false);
        full.onload = () => { if (st.want === url) showFull(true); };
        full.onerror = () => { if (st.want === url) { showFull(false); if (st.atlas[ch.tab] === false) lens.classList.add("is-gone"); } };
        full.src = url;
      }
      if (full.complete && full.naturalWidth && full.src === url) showFull(true);
    } else {
      st.want = "";
      full.removeAttribute("src");
      thumb.removeAttribute("style");
      showFull(false);
      full.alt = "";
      thumb.removeAttribute("style");
      thumb.setAttribute("aria-label", L.notKept);
    }
    const refCell = M.cellAt(data, M.refOf(data, ch));
    insets[1].querySelector(".cps-insetimg").setAttribute("style", st.atlas[ch.tab] === false ? "" : tileStyle(ch.tab, data[ch.tab].sheet.order.indexOf(refCell.image)));
    insets[0].classList.toggle("is-on", ch.extra === "noise");
    insets[1].classList.toggle("is-on", M.isRef(data, ch));
    insets[0].setAttribute("aria-pressed", String(ch.extra === "noise"));
    insets[1].setAttribute("aria-pressed", String(M.isRef(data, ch)));
  }
  function select(ch, how = {}) {
    const tabChanged = ch.tab !== st.ch.tab;
    st.ch = ch;
    if (tabChanged || how.redraw) drawSheet();
    let tab0 = null;
    for (const el of sheetEl.querySelectorAll(".cps-f")) {
      const on = !ch.extra && Number(el.dataset.r) === ch.r && Number(el.dataset.c) === ch.c;
      el.classList.toggle("is-sel", on);
      if (el.tagName !== "BUTTON") continue; // a blank is a mark, not a control
      el.setAttribute("aria-selected", String(on));
      el.tabIndex = -1;
      if (on) tab0 = el;
      if (on && how.focus) el.focus({ preventScroll: true });
    }
    // the sheet keeps one way in: the chosen frame, or the row's nearest kept frame when the choice is a blank
    if (!tab0) {
      const r = ch.extra === "noise" ? 0 : ch.r, cells = data[ch.tab].rows[r].cells, c0 = ch.extra ? 0 : ch.c;
      let best = null;
      cells.forEach((c, i) => { if (c.image && (best === null || Math.abs(i - c0) < Math.abs(best - c0))) best = i; });
      tab0 = sheetEl.querySelector(`button.cps-f[data-r="${r}"][data-c="${best}"]`);
    }
    if (tab0) tab0.tabIndex = 0;
    sheetEl.querySelectorAll(".cps-row[data-r]").forEach((row) => row.classList.toggle("is-on", Number(row.dataset.r) === ch.r && !ch.extra));
    sheetEl.querySelectorAll(".cps-bar, .cps-lead").forEach((b) => b.classList.toggle("is-on", !ch.extra && Number(b.parentElement.previousElementSibling?.dataset.r) === ch.r && Number(b.dataset.c) === ch.c));
    drawPicker();
    drawGlass();
    drawDocket();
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
  tabInputs.forEach((inp) => inp.addEventListener("change", () => { touch(); select(M.firstOf(data, inp.value)); }));
  sheetEl.addEventListener("click", (e) => {
    const el = e.target.closest("button.cps-f");
    if (!el) return;
    touch();
    select({ tab: st.ch.tab, r: Number(el.dataset.r), c: Number(el.dataset.c), extra: null });
  });
  sheetEl.addEventListener("keydown", (e) => {
    const el = e.target.closest("button.cps-f");
    if (!el || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    touch();
    // move from the frame that has the focus
    select(M.move(data, { tab: st.ch.tab, r: Number(el.dataset.r), c: Number(el.dataset.c), extra: null }, e.key), { focus: true });
  });
  insets.forEach((b) => b.addEventListener("click", () => {
    touch();
    const ch = st.ch;
    if (b.dataset.inset === "noise") select({ ...ch, extra: "noise" });
    else select(M.refOf(data, ch.extra === "noise" ? { ...ch, extra: null } : ch));
  }));
  root.addEventListener("pointerdown", (e) => { if (e.target.closest("button, input, label")) touch(); });
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // the plate holds still while a pointer is over it or the keyboard focus is in it, and resumes only
  // when both have left
  root.addEventListener("pointerenter", () => { st.hover = true; });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; clearTimeout(st.timer); st.timer = 0; });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- alive: reading the kept frames
  function readNext() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden) return;
    if (st.hover || st.focus) { schedule(T.read); return; }
    const order = M.tour(data, st.ch.tab);
    st.tourAt = (st.tourAt + 1) % order.length;
    select(order[st.tourAt]);
    schedule(T.read);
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
  new ResizeObserver(drawReticle).observe(lens);

  // each sheet of reduced copies is loaded once and watched: if it fails, its frames and insets say so
  for (const tab of M.TABS) {
    const im = new Image();
    im.onload = () => { st.atlas[tab] = true; };
    im.onerror = () => { st.atlas[tab] = false; if (st.ch.tab === tab) { select(st.ch, { redraw: true }); } };
    im.src = sheetUrl(tab);
  }

  // ---------------------------------------------------------------- first print
  drawSheet();
  st.tourAt = M.tour(data, "flower").findIndex((c) => M.same(c, st.ch));
  select(st.ch);
  drawReticle();

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".cps-checked").textContent = c.line;
  }).catch(() => {});
}
