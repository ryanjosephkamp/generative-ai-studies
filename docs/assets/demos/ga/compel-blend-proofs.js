// Chapter VI's live plate "A bracketed prompt and a weighted blend" (kind compel-blend-proofs): the 4B
// sweep as two press proofs pulled side by side and registered, March's (one bracketed string per image,
// read by Compel as plain text, so its numbers were never weights) and the rerun's (the two prompts
// blended with the weights), at the weight set in display figures above them. Below the proofs runs the
// register: one rule for every weight the sweep ran, whose two inks show the mix (the style prompt's
// share in the chapter's ink, the content prompt's in the book's), and under it, on the same scale, the
// measured change from the plain image and the two CLIP similarities at all nine weights. Dragging on the
// register, or the arrow keys, moves the weight; it snaps to the weights the sweep ran, and the stretch
// above 0.8 is marked not run. Left alone, it steps up the weights at one seed and back down at the other;
// a pointer or keyboard focus on it holds it still. Each proof is cropped in the page from the study's
// contact sheet, and replaced by a 512-pixel copy of the rerun's own image where the repository keeps
// one, once that copy has loaded; its label always names the picture on it. Every number and sentence
// comes from compel-blend-proofs-model.js, which tools/ga/compel-blend-proofs.check.mjs holds to the study.
const KIND = "compel-blend-proofs";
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
    if (root) root.innerHTML = `<p class="cbp-error">This live plate could not load its data.</p>`;
  });
}

const T = { step: 1700, end: 2600, first: 1200, say: 300 };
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
  if (!data.seeds || !data.rerun) { root.innerHTML = `<p class="cbp-error">This live plate has no data to show.</p>`; return; }
  const media = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;
  const n = M.count(data);

  root.innerHTML = `
<div class="cbp">
  <div class="cbp-top">
    <div class="cbp-formula" aria-hidden="true">
      <span class="cbp-fig"><b class="cbp-wc"></b><i>${esc(data.prompts.content)}</i></span>
      <span class="cbp-plus">+</span>
      <span class="cbp-fig is-style"><b class="cbp-ws"></b><i>${esc(data.prompts.style)}</i></span>
    </div>
    <fieldset class="cbp-seeds"><legend>Seed</legend>${data.seeds.map((s) => `
      <label class="cbp-seed"><input type="radio" name="${id}-seed" value="${s}"><span>${s}</span></label>`).join("")}
    </fieldset>
  </div>
  <div class="cbp-proofs">${M.SIDES.map((side) => `
    <div class="cbp-proof" data-side="${side}" role="group" aria-label="${side === "march" ? "March's image" : "The rerun's image"}">
      <p class="cbp-ph"><b>${L[side][0]}</b><span>${L[side][1]}</span></p>
      <div class="cbp-plate"><canvas role="img"></canvas><span class="cbp-size"></span><p class="cbp-missing" hidden>${L.missing}</p></div>
      <dl class="cbp-read">
        <div><dt>${L.read[0]}</dt><dd class="cbp-mad"></dd></div>
        <div><dt>${L.read[1]}</dt><dd class="cbp-cc"></dd></div>
        <div class="is-style"><dt>${L.read[2]}</dt><dd class="cbp-cs"></dd></div>
      </dl>
      <p class="cbp-what"></p>
    </div>`).join("")}
    <span class="cbp-target" aria-hidden="true"></span>
  </div>
  <div class="cbp-register" role="slider" tabindex="0" aria-valuemin="0" aria-valuemax="${n - 1}" aria-label="Style weight, from the weights the sweep ran" aria-describedby="${id}-range">
    <svg class="cbp-svg" aria-hidden="true"></svg>
    <p class="vh" id="${id}-range">${esc(M.ariaRange(data))}</p>
  </div>
  <details class="cbp-table"><summary>${L.table}</summary><div class="cbp-tablewrap" tabindex="0" role="region" aria-label="${L.table}, scrolls sideways"></div></details>
  <p class="cbp-say"></p>
  <p class="cbp-live vh" aria-live="polite"></p>
  <p class="cbp-status" aria-hidden="true"></p>
  <div class="cbp-notes">${M.notes(data).map((p) => `<p>${esc(p)}</p>`).join("")}
    <p class="cbp-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const reg = $(".cbp-register"), svg = $(".cbp-svg"), sayEl = $(".cbp-say"), liveEl = $(".cbp-live"), statusEl = $(".cbp-status");
  const seedInputs = [...root.querySelectorAll(`input[name="${id}-seed"]`)];
  const proofs = Object.fromEntries(M.SIDES.map((side) => [side, root.querySelector(`.cbp-proof[data-side="${side}"]`)]));
  const st = { seed: data.seeds[0], i: 0, touched: false, visible: false, hover: false, focus: false, timer: 0, tourAt: 0, sheets: {}, full: new Map(), turn: 0, sayT: 0 };
  const showStatus = () => { statusEl.textContent = M.status({ touched: st.touched, reduced: reduced.matches }); };

  // each sheet loads once; a copy loads when its weight is chosen; a failed load resolves to null
  function sheetOf(side) {
    if (!st.sheets[side]) st.sheets[side] = loadImg(media(data.sheets[side].file)).catch(() => { delete st.sheets[side]; return null; });
    return st.sheets[side];
  }
  const copyOf = (name) => { if (!st.full.has(name)) st.full.set(name, loadImg(media(name)).catch(() => null)); return st.full.get(name); };

  // ---------------------------------------------------------------- the proofs: the picture, its label, and its numbers together
  async function drawProof(side) {
    const turn = st.turn, seed = st.seed, i = st.i, el = proofs[side], cv = el.querySelector("canvas");
    const paint = (painted, img, box) => {
      if (turn !== st.turn) return;
      const p = M.proof(data, side, seed, i, painted);
      el.querySelector(".cbp-mad").textContent = p.mad;
      el.querySelector(".cbp-cc").textContent = p.clipContent;
      el.querySelector(".cbp-cs").textContent = p.clipStyle;
      const size = el.querySelector(".cbp-size");
      size.textContent = p.sizeText;
      size.dataset.size = p.size;
      size.hidden = p.size === "none";
      size.title = p.sizeLabel;
      el.querySelector(".cbp-missing").hidden = p.size !== "none";
      el.querySelector(".cbp-what").textContent = p.size === "none" ? "" : `By eye: ${p.describe}.`;
      cv.setAttribute("aria-label", p.size === "none" ? L.missing : `${p.name}, ${M.weightLabel(data, i)}, seed ${seed}: ${p.describe}. ${p.sizeLabel}.`);
      const w = Math.round(cv.getBoundingClientRect().width * DPR());
      if (w && cv.width !== w) { cv.width = w; cv.height = w; }
      const ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, cv.width, cv.height);
      if (!img) return;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(img, box[0], box[1], box[2], box[3], 0, 0, cv.width, cv.height);
    };
    // the sheet and the copy load independently; the proof shows the copy once it has loaded, the crop
    // until then, and says the picture is unavailable only if neither loads
    const f = M.frameOf(data, side, seed, i);
    const copy = f.full ? copyOf(f.full) : Promise.resolve(null);
    const sheet = await sheetOf(side);
    let shown = false;
    if (sheet) { paint("sheet", sheet, f.crop); shown = true; }
    const img = await copy;
    if (img) { paint("copy", img, [0, 0, img.naturalWidth, img.naturalHeight]); shown = true; }
    if (!shown) paint("none", null);
  }

  // ---------------------------------------------------------------- the register
  let geo = M.registerLayout(600);
  function drawRegister() {
    const out = M.registerSVG(data, st.seed, st.i, reg.getBoundingClientRect().width || 600, id);
    geo = out.geo;
    svg.setAttribute("viewBox", `0 0 ${out.w} ${out.h}`);
    svg.setAttribute("width", out.w);
    svg.setAttribute("height", out.h);
    svg.innerHTML = out.svg;
    reg.setAttribute("aria-valuenow", String(st.i));
    reg.setAttribute("aria-valuetext", M.ariaValue(data, st.seed, st.i));
  }
  function drawTable() {
    const head = ["Weights", "Rerun: change", "Rerun: CLIP, robot", "Rerun: CLIP, van Gogh", "March: change", "March: CLIP, robot", "March: CLIP, van Gogh"];
    $(".cbp-tablewrap").innerHTML = `<table><caption>Seed ${st.seed}, every weight the sweep ran</caption><thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${M.table(data, st.seed).map((r, i) => `<tr${i === st.i ? ' class="is-on"' : ""}>${r.map((c, k) => (k ? `<td>${c}</td>` : `<th scope="row">${c}</th>`)).join("")}</tr>`).join("")}</tbody></table>`;
  }

  // ---------------------------------------------------------------- choosing
  function render() {
    st.turn++;
    const f = M.frameOf(data, "rerun", st.seed, st.i);
    $(".cbp-wc").textContent = f.content;
    $(".cbp-ws").textContent = f.style;
    for (const inp of seedInputs) inp.checked = Number(inp.value) === st.seed;
    drawRegister();
    drawTable();
    for (const side of M.SIDES) drawProof(side);
    sayEl.textContent = M.say(data, st.seed, st.i);
    clearTimeout(st.sayT);
    if (st.touched) { const seed = st.seed, i = st.i; st.sayT = setTimeout(() => { liveEl.textContent = M.announce(data, seed, i); }, T.say); }
  }
  function choose(seed, i) {
    if (seed === st.seed && i === st.i) return;
    st.seed = seed;
    st.i = i;
    render();
  }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer);
    st.timer = 0;
    showStatus();
  }
  seedInputs.forEach((inp) => inp.addEventListener("change", () => { touch(); choose(Number(inp.value), st.i); }));
  const xToI = (clientX) => {
    const b = svg.getBoundingClientRect();
    const x = ((clientX - b.left) / b.width) * geo.w;
    return M.snap(data, ((x - geo.l) / (geo.w - geo.l - geo.r)) * M.X_MAX);
  };
  // a mouse picks on press; a finger picks on a tap or a sideways drag, so a vertical scroll that starts
  // on the register scrolls the page and leaves the weight alone
  let press = null;
  reg.addEventListener("pointerdown", (e) => {
    if (press) return; // one pointer at a time
    press = { id: e.pointerId, x: e.clientX, y: e.clientY, drag: e.pointerType === "mouse" };
    if (press.drag) { touch(); reg.setPointerCapture(e.pointerId); reg.classList.add("is-drag"); choose(st.seed, xToI(e.clientX)); }
  });
  reg.addEventListener("pointermove", (e) => {
    if (!press || press.id !== e.pointerId) return;
    const dx = e.clientX - press.x, dy = e.clientY - press.y;
    if (!press.drag && Math.abs(dx) > 6 && Math.abs(dx) > Math.abs(dy)) { press.drag = true; touch(); reg.setPointerCapture(e.pointerId); reg.classList.add("is-drag"); }
    if (press.drag) choose(st.seed, xToI(e.clientX));
  });
  const end = (e) => {
    if (!press || press.id !== e.pointerId) return;
    if (!press.drag && e.type === "pointerup" && Math.hypot(e.clientX - press.x, e.clientY - press.y) < 8) { touch(); choose(st.seed, xToI(e.clientX)); }
    press = null;
    reg.classList.remove("is-drag");
    if (reg.hasPointerCapture(e.pointerId)) reg.releasePointerCapture(e.pointerId);
  };
  reg.addEventListener("pointerup", end);
  reg.addEventListener("pointercancel", end);
  reg.addEventListener("lostpointercapture", end);
  reg.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"].includes(e.key)) return;
    e.preventDefault();
    touch();
    choose(st.seed, M.move(data, st.i, e.key));
  });
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  root.addEventListener("pointerdown", (e) => { if (e.target.closest("input, label, summary")) touch(); });
  // the plate holds still while a pointer is over it or the keyboard focus is in it, and resumes only
  // when both have left
  root.addEventListener("pointerenter", () => { st.hover = true; });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; clearTimeout(st.timer); st.timer = 0; });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- alive: up the weights at one seed, down at the other
  const order = M.tour(data);
  function stepOn() {
    st.timer = 0;
    if (st.touched || reduced.matches || !st.visible || document.hidden) return;
    if (st.hover || st.focus) { schedule(T.step); return; }
    st.tourAt = (st.tourAt + 1) % order.length;
    const c = order[st.tourAt];
    choose(c.seed, c.i);
    schedule(c.i === 0 || c.i === n - 1 ? T.end : T.step);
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
  // redraw when the plate's width changes (its height follows its content)
  let rz = 0, lastW = 0;
  new ResizeObserver((es) => { const w = Math.round(es[0].contentRect.width); if (w === lastW) return; lastW = w; cancelAnimationFrame(rz); rz = requestAnimationFrame(render); }).observe(root);

  // ---------------------------------------------------------------- first print: seed 42 at (1.0, 0.0), or the middle with reduced motion
  if (reduced.matches) st.i = M.snap(data, 0.5);
  render();
  showStatus();

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".cbp-checked").textContent = c.line;
  }).catch(() => {});
}
