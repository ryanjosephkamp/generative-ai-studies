// The batch-gauge plate's model (chapter I): Experiment 1's logged training losses placed by updates made
// or by images seen, the readouts under the finger, and the sentences. No DOM; the view and
// tools/ga/batch-gauge.check.mjs import the same functions.
//
// scripts/kamp_hw4_1.py logs each batch's loss as computed before that batch's update, so the loss of
// batch k (1 to n) was measured after k - 1 updates and (k - 1) x the batch size images. The logs count
// batches; the images axis is that count times the batch size, the same losses re-indexed. After the last
// update, the model has seen all the training images, and the run's test MSE was measured there.

export const MODES = ["images", "updates"];
export const WINDOW = 10;                      // the running mean: up to the last 10 logged losses
export const YS = { lo: 0.008, hi: 0.7 };     // the loss axis, log scale
export const T = { sweep: 13, hold: 2.6 };    // the auto sweep: seconds across, seconds held at the end

// ------------------------------------------------------------------------------------------ rounding
export function dec(x, places) {
  if (!Number.isFinite(x)) throw new Error(`not a number: ${x}`);
  const neg = x < 0;
  const [ip, fp] = Math.abs(x).toFixed(9).split(".");
  const digits = (ip + fp.slice(0, places)).split("").map(Number);
  if (fp.charCodeAt(places) - 48 >= 5) {
    let k = digits.length - 1;
    while (k >= 0) { if (digits[k] === 9) { digits[k] = 0; k--; } else { digits[k]++; break; } }
    if (k < 0) digits.unshift(1);
  }
  const n = digits.length - places;
  const out = digits.slice(0, n).join("").replace(/^0+(?=\d)/, "") + (places ? "." + digits.slice(n).join("") : "");
  return (neg && !/^[0.]+$/.test(out) ? "-" : "") + out;
}
export const thousands = (n) => Math.round(n).toLocaleString("en-US");
export const loss4 = (v) => dec(v, 4);

// ------------------------------------------------------------------------------------------ the logs
export const runs = (data) => data.runs;
export const runOf = (data, bs) => data.runs.find((r) => r.bs === bs);
const cache = new WeakMap();
/** The running mean of the last WINDOW losses through batch k (fewer at the start), for every k. */
export function means(run) {
  if (cache.has(run)) return cache.get(run);
  const L = run.losses, out = new Float64Array(L.length + 1);
  let s = 0;
  for (let k = 1; k <= L.length; k++) { s += L[k - 1]; if (k > WINDOW) s -= L[k - 1 - WINDOW]; out[k] = s / Math.min(k, WINDOW); }
  cache.set(run, out);
  return out;
}
/** Where batch k (1 to n) sits: the updates and images before its loss was measured. Every batch before
 * the last is full, so the images before batch k are (k - 1) times the batch size. */
export const updatesBefore = (run, k) => k - 1;
export const imagesBefore = (run, k) => (k - 1) * run.bs;
export const xOf = (run, k, mode) => (mode === "images" ? imagesBefore(run, k) : updatesBefore(run, k));
/** Where the run's end sits: after its last update, which follows a short final batch, all the training images. */
export const endX = (data, run, mode) => (mode === "images" ? data.n_train : run.updates);
/** The images in the run's short final batch. */
export const lastBatch = (data, run) => data.n_train - (run.losses.length - 1) * run.bs;
/** Every point the run recorded, in a count: the start of each logged batch, then the end of the epoch. */
export function recorded(data, run, mode) {
  const n = run.losses.length, out = [];
  for (let k = 1; k <= n; k++) out.push({ kind: "batch", k, x: xOf(run, k, mode) });
  out.push({ kind: "end", x: endX(data, run, mode) });
  return out;
}
export function domain(data, mode) {
  return mode === "images" ? [0, data.n_train] : [0, Math.max(...data.runs.map((r) => r.updates), data.again.updates)];
}
/** The finger's position, snapped: to whole updates, or to the finest batch's images (64), or the epoch's end. */
export function snap(data, mode, x) {
  const [a, b] = domain(data, mode);
  const step = mode === "images" ? Math.min(...data.runs.map((r) => r.bs)) : 1;
  const s2 = Math.round(x / step) * step;
  return Math.max(a, Math.min(b, b - x < Math.abs(x - s2) ? b : s2));
}
/** What one run shows at the finger: the last point it recorded at or before the finger, so every sentence
 * says what had already happened; past its end, nothing. */
export function at(data, run, mode, x) {
  const n = run.losses.length, end = endX(data, run, mode);
  if (x >= end) return x === end || mode === "images" ? { kind: "end" } : { kind: "over" };
  const k = Math.min(n, Math.floor(x / (mode === "images" ? run.bs : 1)) + 1);
  return { kind: "batch", k };
}
/** The running means shown at the finger, as text: four places, or more where two that differ would print alike. */
export function meanTexts(data, mode, x) {
  const all = [...data.runs, data.again], v = all.map((r) => { const a = at(data, r, mode, x); return a.kind === "batch" ? means(r)[a.k] : null; });
  const p = v.map(() => 4);
  for (let pass = 0; pass < 3; pass++) {
    let ch = false;
    for (let i = 0; i < v.length; i++) for (let j = i + 1; j < v.length; j++) {
      if (v[i] === null || v[j] === null || v[i] === v[j]) continue;
      const q = Math.max(p[i], p[j]);
      if (dec(v[i], q) === dec(v[j], q) && q < 7) { p[i] = p[j] = q + 1; ch = true; }
    }
    if (!ch) break;
  }
  return new Map(all.map((r, i) => [r, v[i] === null ? "" : dec(v[i], p[i])]));
}
const updatesWord = (n) => `${thousands(n)} ${n === 1 ? "update" : "updates"}`;
/** A count in the chosen unit, singular for one: "1 update", "235 updates", "64 images". */
export const countText = (mode, x) => (mode === "images" ? `${thousands(x)} ${x === 1 ? "image" : "images"}` : updatesWord(x));
/** One run's row in the readout, as text. */
export function row(data, run, mode, x) {
  const a = at(data, run, mode, x);
  if (a.kind === "batch") {
    const m = means(run)[a.k];
    return { ...a, updates: thousands(updatesBefore(run, a.k)), images: thousands(imagesBefore(run, a.k)), loss: loss4(run.losses[a.k - 1]), mean: meanTexts(data, mode, x).get(run), m, window: Math.min(a.k, WINDOW), batch: thousands(a.k) };
  }
  if (a.kind === "end") return { ...a, updates: thousands(run.updates), images: thousands(data.n_train), loss: "", mean: "", test: loss4(run.test_mse) };
  return { ...a, updates: "", images: "", loss: "", mean: "" };
}
/** The readout's six cells for one run: batch, updates before it, images before it, its loss, the running
 * mean of up to 10 losses, and the test MSE after the epoch (only at the end). */
export function cells(data, run, mode, x) {
  const w = row(data, run, mode, x);
  const c = w.kind === "batch" ? [w.batch, w.updates, w.images, w.loss, w.mean, ""] : w.kind === "end" ? ["end", w.updates, w.images, "", "", w.test] : ["ended", "", "", "", "", ""];
  return { kind: w.kind, cells: c };
}
export const valueText = (mode, x) => countText(mode, x);
/** On a phone, where the Batch column is hidden, a run's row says under its batch size when it is at its epoch's
 * end or already past it; the headings there read for every state (a batch's place, or the epoch's end). */
export const STATE = { end: "end of epoch", over: "epoch ended" };
export const PHONE_HEAD = { updates: "Updates made", images: "Images seen", loss: "Batch loss" };
/** The mean of the last 100 logged losses, which the paper prints. */
export function last100(run) {
  const L = run.losses.slice(-100);
  return L.reduce((p, q) => p + q, 0) / L.length;
}
/** The gauge's marks for one run, in the chosen count: in images, one at every 100th update (at the images
 * seen by then, all in full batches) and the end at all the training images; in updates, one at the first
 * whole update at or above each 10,000 images, and the end at the last update. Positions are never fractional updates. */
export function gauge(data, run, mode) {
  const n = run.losses.length, marks = [];
  if (mode === "images") { for (let u = 0; u < n; u += 100) marks.push({ x: u * run.bs, long: u % 500 === 0, label: `${u} updates` }); }
  else { for (let m = 10000; m < data.n_train; m += 10000) { const u = Math.ceil(m / run.bs); if (u < n) marks.push({ x: u, long: false, label: `${thousands(u * run.bs)} images` }); } }
  marks.push({ x: endX(data, run, mode), long: true, end: true, label: mode === "images" ? `${thousands(n)} updates` : `${thousands(data.n_train)} images` });
  return marks;
}

// ------------------------------------------------------------------------------------------ sentences
const list = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`);
/** The axis in words, said once over the plate. */
export function axisNote(data) {
  const lasts = data.runs.map((r) => lastBatch(data, r));
  return `The logs count batches. The images seen before a batch are the number of batches already completed times the batch size, since every batch before the last is full; the last batches hold ${list(lasts.map(String))} images, so each epoch ends at ${thousands(data.n_train)}. Both axes place the same measured losses.`;
}
export const MEAN_LABEL = "running mean of up to 10 losses";
export function say(data, mode, x) {
  const rs = data.runs.map((r) => ({ r, w: row(data, r, mode, x) }));
  const live = rs.filter((q) => q.w.kind === "batch");
  let first;
  if (mode === "updates") {
    const bits = rs.map(({ r, w }) => w.kind === "batch" ? `batch size ${r.bs} had seen ${w.images} images` : w.kind === "end" ? `batch size ${r.bs} had just finished its epoch (test MSE ${w.test})` : `batch size ${r.bs} had finished its epoch at ${thousands(r.updates)} updates`);
    first = `After ${updatesWord(x)}, ${list(bits)}.`;
  } else {
    const bits = rs.map(({ r, w }) => w.kind === "batch" ? `batch size ${r.bs} had made ${updatesWord(w.k - 1)}` : `batch size ${r.bs} had finished its epoch (test MSE ${w.test})`);
    first = `At ${thousands(x)} images, ${list(bits)}.`;
  }
  if (live.length < 2) return first;
  const ord = [...live].sort((p, q) => p.w.m - q.w.m), lo = ord[0], hi = ord[ord.length - 1];
  // each named mean carries its own count of losses while it has fewer than the full window
  const n = (q) => (q.w.window < WINDOW ? `, from ${q.w.window} ${q.w.window === 1 ? "loss" : "losses"}` : "");
  const what = lo.w.window === WINDOW && hi.w.window === WINDOW ? `the running mean of the last ${WINDOW} logged losses` : `the running mean of up to the last ${WINDOW} logged losses`;
  const second = `Among the Experiment 1 runs, ${what} is lowest at batch size ${lo.r.bs} (${lo.w.mean}${n(lo)}) and highest at ${hi.r.bs} (${hi.w.mean}${n(hi)}).`;
  return `${first} ${second}`;
}
/** The measured ends, said once under the plate. */
export function sayEnds(data) {
  const R = data.runs;
  return `After the epoch, the test MSE was ${list(R.map((r) => `${loss4(r.test_mse)} at batch size ${r.bs}`))} (the squares); batch size 64 run again in Experiment 2 reached ${loss4(data.again.test_mse)}, which the table shows at the end of the epoch.`;
}
/** Each run's running-mean line: its weight and dash, and the dash's name, which the key prints. */
export const LINE = { 64: { w: 2.2, dash: [], name: "solid" }, 128: { w: 1.7, dash: [7, 3.5], name: "dashed" }, 256: { w: 1.9, dash: [1.2, 3.4], name: "dotted" } };
/** The key under the chart: the lines named by weight and dash, not by color, since the ink reverses at night. */
export function key(data) {
  const bits = data.runs.map((r, i) => `${LINE[r.bs].name} for ${i ? "" : "batch size "}${r.bs}`);
  return `Dots: single batches. Heavy lines: running means of up to 10 losses, ${list(bits)} (the thin gray line: batch size 64 run again, Experiment 2). Squares: test MSE after the epoch, Experiment 1.`;
}

// ------------------------------------------------------------------------------------------ the chart's geometry
/** The plot's box on a canvas W pixels wide: the loss plot (l, r, t, b), the count's rule, and the gauge rows. */
export function geom(W) {
  const narrow = W < 520, ch = narrow ? 236 : 292, rowH = narrow ? 15 : 16;
  return { narrow, l: narrow ? 34 : 42, r: W - (narrow ? 50 : 70), t: 10, b: ch, axis: ch + 2, rowH, rows: ch + 30 };
}
/** One mapping for every mark: a count to a pixel x, and a loss to a pixel y on the log scale. */
export const pxOf = (data, G, mode, x) => { const [a, b] = domain(data, mode); return G.l + ((G.r - G.l) * (x - a)) / (b - a); };
export const pyOf = (G, v) => G.b - ((G.b - G.t) * (Math.log10(v) - Math.log10(YS.lo))) / (Math.log10(YS.hi) - Math.log10(YS.lo));
/** Whether a segment from (x0, y0) to (x1, y1) crosses a box (Liang–Barsky). */
function crosses(x0, y0, x1, y1, b) {
  let t0 = 0, t1 = 1;
  const dx = x1 - x0, dy = y1 - y0;
  for (const [p, q] of [[-dx, x0 - b.x0], [dx, b.x1 - x0], [-dy, y0 - b.y0], [dy, b.y1 - y0]]) {
    if (p === 0) { if (q < 0) return false; continue; }
    const r = q / p;
    if (p < 0) { if (r > t1) return false; if (r > t0) t0 = r; } else { if (r < t0) return false; if (r < t1) t1 = r; }
  }
  return true;
}
/** The box of a label w by h at a spot beside a 7-pixel square centered at (x, y). */
export function spotBox(spot, x, y, w, h) {
  const right = spot.endsWith("right");
  const x0 = right ? x + 6 : x - 6 - w, y0 = spot.startsWith("below") ? y + 4.5 : y - 4.5 - h;
  return { x0, x1: x0 + w, y0, y1: y0 + h };
}
export const SPOTS = ["below-right", "below-left", "above-right", "above-left"];
/** Where the label of a run that ends inside the plot goes: the first spot around its square whose box stays
 * in the plot and crosses none of the running-mean lines (each a list of [x, y] points), padded by 2 pixels. */
export function endSpot(G, x, y, w, h, lines) {
  for (const spot of SPOTS) {
    const b = spotBox(spot, x, y, w, h), q = { x0: b.x0 - 2, x1: b.x1 + 2, y0: b.y0 - 2, y1: b.y1 + 2 };
    if (b.x0 < G.l || b.x1 > G.r || b.y0 < G.t || b.y1 > G.b) continue;
    if (!lines.some((L) => L.some((pt, i) => i > 0 && crosses(L[i - 1][0], L[i - 1][1], pt[0], pt[1], q)))) return spot;
  }
  return null;
}

/** The finger's place when the count switches, kept in the batch-size-64 run's terms (64 images an update). */
export function carry(data, from, to, x) {
  if (from === to) return x;
  const bs = Math.min(...data.runs.map((r) => r.bs));
  if (to === "updates") return x >= data.n_train ? domain(data, "updates")[1] : snap(data, to, Math.floor(x / bs));
  return snap(data, to, Math.min(data.n_train, x * bs));
}
/** The short announcements: one per discrete change, with the running means and the test MSEs apart. */
export const modeLine = (mode) => (mode === "images" ? "Losses placed by images seen." : "Losses placed by updates made.");
export function short(data, mode, x) {
  const rows = [...data.runs.map((r) => ({ name: String(r.bs), w: row(data, r, mode, x) })), { name: "64 again", w: row(data, data.again, mode, x) }];
  const means = rows.filter((q) => q.w.kind === "batch").map((q) => `${q.name}: ${q.w.mean}`);
  const tests = rows.filter((q) => q.w.kind === "end").map((q) => `${q.name}: ${q.w.test}`);
  const ended = rows.filter((q) => q.w.kind === "over").map((q) => q.name);
  const parts = [`${countText(mode, x)}.`];
  if (means.length) parts.push(`Running means of up to ${WINDOW} losses: ${means.join("; ")}.`);
  if (tests.length) parts.push(`Test MSE after the epoch: ${tests.join("; ")}.`);
  if (ended.length) parts.push(`Already ended: ${ended.join(", ")}.`);
  return parts.join(" ");
}
/** The line under the gauge, saying what its three rows mark. */
export function gaugeNote(data, mode) {
  return mode === "images"
    ? "Under the images rule, each run's own updates: a tick at every 100th (a long one every 500th), placed at the images seen by then, and a bar where its epoch ends."
    : `Under the updates rule, each run's own images seen: a tick at the first whole update at or above each 10,000 images, and a bar at the last update, after the short final batch (${list(data.runs.map((r) => String(lastBatch(data, r))))} images).`;
}
export const FAIL = "The live plate could not load its data.";
export const STILL = "Motion is reduced, so the plate does not sweep on its own. Drag along it or use the arrow keys.";
/** Whether the data has what the plate draws. */
export const usable = (d) => !!(d && Array.isArray(d.runs) && d.runs.length && d.runs.every((r) => r.losses && r.losses.length) && d.again && d.again.losses && d.n_train > 0);

// ------------------------------------------------------------------------------------------ motion
/** While the plate sweeps on its own, the sentence under it changes at most once every SAY_BEAT seconds (and at
 * once at either end of the axis), so it can be read; it names its own position. Any other time, it follows the finger. */
export const SAY_BEAT = 3;
export const sayDue = (auto, since, atEnd) => !auto || atEnd || since >= SAY_BEAT;
/** The auto sweep: the fraction of the axis the finger is at, t seconds in (0 to 1, then held). */
export function sweep(t) {
  const L = T.sweep + T.hold, u = ((t % L) + L) % L;
  return Math.min(1, u / T.sweep);
}
export const sweepCount = (t) => Math.floor(Math.max(0, t) / (T.sweep + T.hold));

export function contrast(a, b) {
  const L = (h) => {
    const c = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const [x, y] = [L(a), L(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}
