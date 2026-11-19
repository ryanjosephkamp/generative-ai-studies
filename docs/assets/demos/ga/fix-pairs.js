// Chapter VII's live plate "fix-pairs": the 55 distinct April MusicLDM clips, each set beside the clip
// the November rerun made at the same setting and seed with the fix, as a make-ready sheet: one stick
// per pair, from the April measurement (an open ring) to the rerun's (a solid dot), grouped by experiment.
// Every stick has length, so every clip moved; the large count says so. Choose the measure; tap a stick or
// use the arrow keys to read the pair. Left alone, a reading cursor steps from clip to clip and turns to
// the next measure after a full pass; a pointer or focus on the plate pauses it, and a touch stops it.
// Every number and sentence comes from fix-pairs-model.js, which tools/ga/fix-pairs.check.mjs holds to
// the study's files and the paper.
const KIND = "fix-pairs";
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
    if (root) root.innerHTML = `<p class="fp-error">The live plate could not load (${esc(String(err.message || err))}).</p>`;
  });
}
function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !Array.isArray(data.clips) || !data.clips.length) { root.innerHTML = `<p class="fp-error">This plate has no clips to show.</p>`; return; }
  const groups = M.ordered(data), order = groups.flatMap((g) => g.clips);
  const h = M.headline(data);

  root.innerHTML = `
<div class="fp">
  <div class="fp-count"><b>${h.files}</b><span>of ${h.n} rerun files differ from April's</span></div>
  <p class="fp-headline"></p>
  <p class="fp-limits"></p>
  <fieldset class="fp-measures"><legend>Measure</legend>${M.MEASURES.map((m) => `
    <label class="fp-key"><input type="radio" name="fp-m-${id}" value="${m.id}"><span>${esc(m.label)}</span></label>`).join("")}
  </fieldset>
  <ul class="fp-legend" aria-hidden="true">
    <li><svg viewBox="-6 -6 12 12" width="12" height="12"><circle class="fp-a" r="3.6"/></svg>${esc(M.aprilLegend)}</li>
    <li><svg viewBox="-6 -6 12 12" width="12" height="12"><circle class="fp-r" r="3.6"/></svg>${esc(dateWords(data.rerun_date))} rerun with the fix (${esc(data.rerun_gpu)})</li>
    <li><svg viewBox="-6 -6 12 12" width="12" height="12"><circle class="fp-a" r="3.6"/><circle class="fp-r is-in" r="1.6"/></svg>the two too close to draw apart</li>
  </ul>
  <div class="fp-stage"><svg class="fp-svg" tabindex="0" role="group" aria-roledescription="sheet of clip pairs"></svg></div>
  <div class="fp-step" role="group" aria-label="Read the clips one by one">
    <button type="button" class="fp-prev">◀ Previous clip</button><button type="button" class="fp-next">Next clip ▶</button>
  </div>
  <p class="fp-slip"></p>
  <p class="fp-live vh" aria-live="polite"></p>
  <p class="fp-say"></p>
  <p class="fp-status" aria-hidden="true"></p>
  <div class="fp-notes">
    <p>Each stick is one setting, and one seed except at the default setting: the open ring is the April clip, made without the L2 normalization of the CLAP text embedding, and the solid dot is the rerun's clip with it, on an NVIDIA A10. Both runs' clips were measured by the rerun's analysis script. Its centroid is magnitude-weighted over 64 ms Hann frames with a 32 ms hop, and it matches every centroid logged as the clips were made, to the log's rounding to 0.01 Hz. The share near full scale counts samples with |x| ≥ 0.99. The April clip at the default setting was unseeded; the rerun used seed 0. ${esc(M.sayGroups(data))}</p>
    <p>Nothing between the two runs was measured, so nothing is drawn between a ring and its dot except the stick that pairs them. The pictures and the numbers say what changed, not which clip sounds better: no clip was listened to.</p>
    <p class="fp-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const svg = $(".fp-svg"), stage = $(".fp-stage"), slip = $(".fp-slip"), liveEl = $(".fp-live"), statusEl = $(".fp-status");
  const mInputs = [...root.querySelectorAll(`input[name="fp-m-${id}"]`)];
  $(".fp-headline").textContent = M.sayHeadline(data);
  $(".fp-limits").textContent = M.sayLimits(data);
  const st = { m: M.MEASURES[0], sel: -1, touched: false, hover: false, focus: false, visible: false, timer: 0, W: 0 };

  function geom() {
    const W = Math.max(280, Math.round(stage.clientWidth)), narrow = W < 520;
    const left = narrow ? 42 : 52, right = 6, gap = narrow ? 7 : 12, top = 24, H = narrow ? 334 : 360, foot = narrow ? 48 : 34;
    const cols = order.length, gaps = groups.length - 1, colW = (W - left - right - gaps * gap) / cols;
    return { W, narrow, left, right, gap, top, H, foot, colW, plotB: H - foot };
  }
  function draw() {
    const g = geom(), m = st.m, D = M.domain(data, m);
    const Y = (v) => g.plotB - ((v - D.lo) / (D.hi - D.lo)) * (g.plotB - g.top);
    let s = "";
    for (let v = D.lo; v <= D.hi + 1e-9; v += D.step) {
      const y = Y(v);
      s += `<line class="fp-grid" x1="${g.left}" x2="${g.W - g.right}" y1="${y}" y2="${y}"/>`;
      s += `<text class="fp-axis" x="${g.left - 6}" y="${y + 3.5}" text-anchor="end">${esc(M.dec(v, m.places === 4 ? 2 : m.places === 1 && D.step >= 1 ? 0 : m.places === 1 ? 1 : 0))}${m.unit === "%" ? "%" : ""}</text>`;
    }
    s += `<text class="fp-unit" x="${g.left - 6}" y="10" text-anchor="start">${esc(m.id === "clip" ? "share of samples with |x| ≥ 0.99" : m.unit ? `${m.word}, ${m.unit}` : m.word)}</text>`;
    let x = g.left, k = 0;
    const names = [];
    // a mark narrower than its column (so neighbors never merge on a phone); where a pair's two marks would overlap (equal
    // values, or nearly), the rerun's dot is drawn small, inside or on the April ring, so both runs' symbols stay in sight
    const r = Math.max(1.1, Math.min(3.2, g.colW * 0.32)), sw = r < 2 ? 0.7 : 1.3;
    for (const gr of groups) {
      const x0 = x;
      for (const c of gr.clips) {
        const cx = x + g.colW / 2, ya = Y(M.value(c.april, m)), yr = Y(M.value(c.rerun, m)), sel = k === st.sel;
        if (sel) s += `<rect class="fp-sel" x="${x}" y="${g.top - 6}" width="${g.colW}" height="${g.plotB - g.top + 12}"/>`;
        s += `<line class="fp-stick${sel ? " is-sel" : ""}" x1="${cx}" x2="${cx}" y1="${ya}" y2="${yr}"/>`;
        const inside = Math.abs(ya - yr) < 2 * r + sw;
        s += `<circle class="fp-a${sel ? " is-sel" : ""}" cx="${cx}" cy="${ya}" r="${r}" style="stroke-width:${sw}"/><circle class="fp-r${inside ? " is-in" : ""}${sel ? " is-sel" : ""}" cx="${cx}" cy="${yr}" r="${inside ? r * 0.45 : r}"${inside ? "" : ` style="stroke-width:${sw * 0.6}"`}/>`;
        s += `<rect class="fp-hit" data-k="${k}" x="${x}" y="0" width="${g.colW}" height="${g.plotB + 6}"/>`;
        x += g.colW; k++;
      }
      s += `<path class="fp-bracket" d="M${x0 + 1},${g.plotB + 8}v4H${x - 1}v-4"/>`;
      names.push({ x0, x1: x, text: gr.label, first: gr === groups[0] });
      x += g.gap;
    }
    // each group's name: centered under its bracket where it fits, else from its own edge on the next line down that
    // no other name takes there, so no two names ever overlap
    const taken = [[], [], []], ADV = 7.1; // the names' advance per character (10.5 px type, 0.04 em tracking)
    const free = (row, a, b) => taken[row].every(([p, q]) => b + 8 <= p || a >= q + 8);
    let rows = 1;
    for (const nm of names) {
      const w = nm.text.length * ADV, mid = (nm.x0 + nm.x1) / 2;
      const edge = nm.first ? [nm.x0, nm.x0 + w, "start", nm.x0] : [nm.x1 - w, nm.x1, "end", nm.x1];
      const opts = [...(nm.x1 - nm.x0 >= w + 3 ? [[0, mid - w / 2, mid + w / 2, "middle", mid]] : []), [1, ...edge], [2, ...edge]];
      const o = opts.find(([row, a, b]) => free(row, a, b)) || opts[opts.length - 1];
      taken[o[0]].push([o[1], o[2]]);
      rows = Math.max(rows, o[0] + 1);
      s += `<text class="fp-group" x="${o[4]}" y="${g.plotB + 26 + 14 * o[0]}" text-anchor="${o[3]}">${esc(nm.text)}</text>`;
    }
    // the sheet is as tall as its lines of names
    const H = g.plotB + 26 + 14 * (Math.max(rows, 2) - 1) + 8;
    svg.setAttribute("viewBox", `0 0 ${g.W} ${H}`); svg.setAttribute("width", g.W); svg.setAttribute("height", H);
    svg.innerHTML = s;
  }
  function say(announce) {
    $(".fp-say").textContent = M.sayMeasure(data, st.m);
    slip.textContent = st.sel >= 0 ? M.sayClip(order[st.sel]) : "Tap a clip, use Previous and Next, or use the arrow keys to read both of its measurements.";
    svg.setAttribute("aria-label", `${M.sayMeasure(data, st.m)} Use the left and right arrow keys to read each clip.`);
    mInputs.forEach((x) => { x.checked = x.value === st.m.id; });
    if (announce === "measure") liveEl.textContent = M.sayMeasureShort(data, st.m);
    if (announce === "clip" && st.sel >= 0) liveEl.textContent = M.sayShort(order[st.sel], st.m);
  }
  function set(how = {}) { draw(); say(how.announce); }

  /** The cursor's line shows only while it can step on its own. */
  function status() { statusEl.textContent = !st.touched && !reduced.matches ? "Reading the clips one by one on its own · tap anything to take over" : ""; }
  function touch() { if (st.touched) return; st.touched = true; clearTimeout(st.timer); st.timer = 0; status(); }
  mInputs.forEach((x) => x.addEventListener("change", () => { touch(); st.m = M.measureOf(x.value); set({ announce: "measure" }); }));
  svg.addEventListener("click", (e) => { const hit = e.target.closest(".fp-hit"); if (!hit) return; touch(); st.sel = Number(hit.dataset.k); set({ announce: "clip" }); });
  svg.addEventListener("keydown", (e) => {
    const n = order.length;
    let next = st.sel;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = st.sel < 0 ? 0 : Math.min(n - 1, st.sel + 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = st.sel < 0 ? 0 : Math.max(0, st.sel - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = n - 1;
    else return;
    e.preventDefault(); touch();
    if (next === st.sel) return;
    st.sel = next; set({ announce: "clip" });
  });
  // large keys to step through the clips, for a finger the sticks are too narrow for
  const stepTo = (d) => { touch(); st.sel = st.sel < 0 ? (d > 0 ? 0 : order.length - 1) : Math.min(order.length - 1, Math.max(0, st.sel + d)); set({ announce: "clip" }); };
  $(".fp-prev").addEventListener("click", () => stepTo(-1));
  $(".fp-next").addEventListener("click", () => stepTo(1));
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // a pointer or focus on the plate pauses its own motion; leaving resumes it, unless the reader has taken over
  root.addEventListener("pointerenter", () => { st.hover = true; wake(); });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // alive: the cursor reads one clip after another; after a full pass, the next measure
  const auto = () => !st.touched && !st.hover && !st.focus && !reduced.matches && st.visible && !document.hidden;
  function step() {
    st.timer = 0;
    if (!auto()) return;
    if (st.sel >= order.length - 1) { st.sel = -1; const i = M.MEASURES.indexOf(st.m); st.m = M.MEASURES[(i + 1) % M.MEASURES.length]; }
    else st.sel++;
    set();
    st.timer = setTimeout(step, M.STEP_MS);
  }
  function wake() {
    if (auto()) { if (!st.timer) st.timer = setTimeout(step, M.STEP_MS); }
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
  // reduced motion turned on: the cursor stops and its line goes; turned off again: both come back
  reduced.addEventListener("change", () => { status(); wake(); });
  new ResizeObserver(() => { const w = Math.round(stage.clientWidth); if (w !== st.W) { st.W = w; draw(); } }).observe(stage);

  set();
  status();
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => { if (c && c.line) $(".fp-checked").textContent = c.line; }).catch(() => {});
}

function dateWords(iso) {
  const [y, m, d] = String(iso).split("-").map(Number);
  return `${["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][m - 1]} ${d}, ${y}`;
}
