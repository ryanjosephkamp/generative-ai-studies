// The error-strips plate's model (chapter II): the model's MSE on every one of the 10,000 test images for
// each filter, under the paper's three measures (raw MSE, divided by the filter's mean-image MSE, and
// divided by the target's global variance), by digit, with the order of the filters, the readouts, and
// the sentences. No DOM; the view and tools/ga/error-strips.check.mjs import the same functions.
//
// Dividing every image's error by one number per filter moves that filter's whole strip sideways on a
// log scale and changes nothing else, so the shapes stay and only the places and the order change. The
// whole-test values for the two divided measures are the study's own columns (model_over_mean_image and
// model_over_global_var); a digit's value divides its images' mean error by the same all-image baseline.

export const MEASURES = [
  { key: "raw", label: "Raw MSE", phrase: "by raw MSE", places: 4 },
  { key: "mean", label: "÷ mean-image MSE", phrase: "divided by each filter's mean-image MSE", places: 3 },
  { key: "gv", label: "÷ global variance", phrase: "divided by each target's global variance", places: 3 },
];
export const SPAN = 3;                     // decades across the strip, the same for every measure
export const TOUR = { hold: 5.5 };         // seconds on each measure while the plate runs on its own
export const N_DIGITS = 10;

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
export const measureOf = (key) => MEASURES.find((m) => m.key === key);
export const fmt = (v, key) => dec(v, measureOf(key).places);

// ------------------------------------------------------------------------------------------ values
/** The number each image's error is divided by, under a measure. */
export const divisor = (f, key) => (key === "raw" ? 1 : key === "mean" ? f.mean_image : f.global_var);
export const value = (data, f, i, key) => (f.e7[i] * data.scale) / divisor(f, key);
/** The filter's whole-test value under a measure, as the study's summary gives it. */
export const whole = (f, key) => (key === "raw" ? f.model : key === "mean" ? f.over_mean_image : f.over_global_var);
const cache = new WeakMap();
function prep(data) {
  if (cache.has(data)) return cache.get(data);
  const n = data.labels.length, byDigit = Array.from({ length: N_DIGITS }, () => []);
  data.labels.forEach((d, i) => byDigit[d].push(i));
  const sums = data.filters.map((f) => { const s = new Array(N_DIGITS).fill(0); data.labels.forEach((d, i) => { s[d] += f.e7[i]; }); return s; });
  const sorted = data.filters.map((f) => Array.from({ length: n }, (_, i) => i).sort((a, b) => f.e7[a] - f.e7[b] || a - b));
  const ext = data.filters.map((f, k) => [f.e7[sorted[k][0]], f.e7[sorted[k][n - 1]]]);
  const out = { n, byDigit, sums, sorted, ext };
  cache.set(data, out);
  return out;
}
export const count = (data, d) => prep(data).byDigit[d].length;
/** A digit's mean error for a filter under a measure (divided by the all-image baseline). */
export const digitValue = (data, fi, d, key) => (prep(data).sums[fi][d] * data.scale) / count(data, d) / divisor(data.filters[fi], key);
/** What a row shows: the whole test, or one digit. */
export const rowValue = (data, fi, digit, key) => (digit === null ? whole(data.filters[fi], key) : digitValue(data, fi, digit, key));
/** Every row's value as text: the measure's places, or more where two rows that differ would print alike. */
export function rowTexts(data, digit, key) {
  const v = data.filters.map((_, fi) => rowValue(data, fi, digit, key)), base = measureOf(key).places, p = v.map(() => base);
  for (let pass = 0; pass < 4; pass++) {
    let ch = false;
    for (let a = 0; a < v.length; a++) for (let b = a + 1; b < v.length; b++) {
      if (v[a] === v[b]) continue;
      const q = Math.max(p[a], p[b]);
      if (dec(v[a], q) === dec(v[b], q) && q < base + 3) { p[a] = p[b] = q + 1; ch = true; }
    }
    if (!ch) break;
  }
  return v.map((x, i) => dec(x, p[i]));
}
/** The filters in order, least error left first. */
export function order(data, digit, key) {
  const v = data.filters.map((_, fi) => rowValue(data, fi, digit, key));
  return v.map((x, fi) => fi).sort((a, b) => v[a] - v[b] || a - b);
}

// ------------------------------------------------------------------------------------------ the scale
/** The log scale for a measure: SPAN decades centered on all its values. */
export function domain(data, key) {
  const P = prep(data);
  let lo = Infinity, hi = -Infinity;
  data.filters.forEach((f, k) => { lo = Math.min(lo, (P.ext[k][0] * data.scale) / divisor(f, key)); hi = Math.max(hi, (P.ext[k][1] * data.scale) / divisor(f, key)); });
  const c = (Math.log10(lo) + Math.log10(hi)) / 2;
  return { lo: 10 ** (c - SPAN / 2), hi: 10 ** (c + SPAN / 2) };
}
/** Where a value sits across the strip, from 0 to 1: one mapping for every mark. */
export const at = (v, dom) => (Math.log10(v) - Math.log10(dom.lo)) / (Math.log10(dom.hi) - Math.log10(dom.lo));
export function ticks(dom) {
  const out = [];
  for (let e = Math.floor(Math.log10(dom.lo)); e <= Math.ceil(Math.log10(dom.hi)); e++)
    for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= dom.lo && v <= dom.hi) out.push({ v, major: m === 1, text: tickText(v) }); }
  return out;
}
export const tickText = (v) => (v >= 1 ? String(Math.round(v)) : String(Number(v.toPrecision(1))));

// ------------------------------------------------------------------------------------------ one image
/** The images the picker reads: with a digit picked, only that digit's (the inked ones), else all, in order of error. */
function pickable(data, fi, digit) {
  const P = prep(data);
  P.pick = P.pick || {};
  const key = `${fi}:${digit}`;
  if (!P.pick[key]) P.pick[key] = digit === null ? P.sorted[fi] : P.sorted[fi].filter((i) => data.labels[i] === digit);
  return P.pick[key];
}
/** The image whose value under a measure sits nearest a place on the strip (0 to 1), among the pickable ones. */
export function nearest(data, fi, u, key, digit = null) {
  const f = data.filters[fi], dom = domain(data, key), s = pickable(data, fi, digit);
  let a = 0, b = s.length - 1;
  while (b - a > 1) { const m = (a + b) >> 1; if (at(value(data, f, s[m], key), dom) < u) a = m; else b = m; }
  return Math.abs(at(value(data, f, s[a], key), dom) - u) <= Math.abs(at(value(data, f, s[b], key), dom) - u) ? s[a] : s[b];
}
/** The pickable image `by` places from i in a filter's order of error (the keyboard's move). */
export function step(data, fi, i, by, digit = null) {
  const s = pickable(data, fi, digit), k = s.indexOf(i);
  if (k < 0) return nearest(data, fi, 0.5, "raw", digit);
  return s[Math.max(0, Math.min(s.length - 1, k + by))];
}
/** How many of the filter's images have strictly less error than image i. */
export function below(data, fi, i) {
  const P = prep(data);
  P.less = P.less || [];
  if (!P.less[fi]) {
    const f = data.filters[fi], s = P.sorted[fi], less = new Int32Array(s.length);
    let first = 0;
    for (let q = 0; q < s.length; q++) { if (q && f.e7[s[q]] !== f.e7[s[q - 1]]) first = q; less[s[q]] = first; }
    P.less[fi] = less;
  }
  return P.less[fi][i];
}
export function imageLine(data, fi, i, key) {
  const f = data.filters[fi], m = measureOf(key);
  return `Test image ${thousands(i)}, ${article(data.labels[i])} ${data.labels[i]}: ${fmt(value(data, f, i, key), key)} for ${f.id}${key === "raw" ? "" : ` (${m.label})`}, more than ${thousands(below(data, fi, i))} of its ${thousands(data.labels.length)} images.`;
}
/** Where a row's two mean ticks sit (0 to 1): the mean over all 10,000 images, and the picked digit's. */
export function meanMarks(data, fi, digit, key) {
  const dom = domain(data, key);
  return { all: at(whole(data.filters[fi], key), dom), digit: digit === null ? null : at(digitValue(data, fi, digit, key), dom) };
}
/** The row layout, and which strip a point lies on: only the painted strip counts, not its name line. */
export function rows(n, narrow) {
  const nameH = narrow ? 17 : 18, stripH = narrow ? 20 : 24, gap = narrow ? 12 : 13, top = 4;
  return { nameH, stripH, gap, top, rowH: nameH + stripH + gap, axis: top + n * (nameH + stripH + gap) };
}
/** The place across the strip (0 to 1) under a canvas x, or null over the rank gutter or past the end. */
export const hitX = (x, G) => (x < G.l || x > G.r ? null : (x - G.l) / (G.r - G.l));
/** The two mean marks of a row, as drawn: the all-image mean a tall tick across the strip; the digit's mean a
 * diamond under the strip, so the two never cover each other, however close their values. */
export function markShapes(G, ys, xAll, xDigit) {
  const out = { all: { x: xAll - 1.5, y: ys - 3, w: 3, h: G.stripH + 6 } };
  if (xDigit !== null) out.digit = { cx: xDigit, cy: ys + G.stripH + 8, r: 4 };
  return out;
}
/** The picked image, if it still belongs to the picked digit; a picked image of another digit is dropped. */
export const keepHover = (data, hover, digit) => (hover && (digit === null || data.labels[hover.i] === digit) ? hover : null);
export function hitRow(y, G, n) {
  const r = Math.floor((y - G.top) / G.rowH);
  if (r < 0 || r >= n) return null;
  const ys = G.top + r * G.rowH + G.nameH;
  return y >= ys && y <= ys + G.stripH ? r : null;
}

// ------------------------------------------------------------------------------------------ sentences
const list = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`);
const plural = (d) => `${d}s`;
export const article = (d) => (d === 8 ? "an" : "a");
export function hardest(data, digit, key) { const o = order(data, digit, key); return o[o.length - 1]; }
/** What the errors are divided by, said with the errors as the subject. */
const DIVIDED = { mean: "its mean-image MSE", gv: "its target's global variance" };
/** What a row's value is under each measure. */
export const QUANTITY = { raw: "mean error", mean: "mean ratio", gv: "mean ratio" };
export function say(data, digit, key) {
  const o = order(data, digit, key), F = data.filters;
  const top = o[o.length - 1], next = o[o.length - 2], low = o[0];
  const v = (fi) => rowValue(data, fi, digit, key), txt = rowTexts(data, digit, key);
  // the images the values are over, and what a value is: a mean error by raw MSE, a ratio under a divided measure
  const among = digit === null ? `over all ${thousands(data.labels.length)} test images, ` : `among the ${thousands(count(data, digit))} test images of ${plural(digit)}, `;
  const result = `${F[top].id} has the highest ${QUANTITY[key]} (${txt[top]}) and ${F[low].id} the lowest (${txt[low]}).`;
  const first = key === "raw"
    ? `By raw MSE, ${among}${result}`
    : `Here, each filter's errors are divided by ${DIVIDED[key]}${digit === null ? "" : ` on all ${thousands(data.labels.length)} images`}. ${among[0].toUpperCase() + among.slice(1)}${result}`;
  const second = `${F[top].id}'s is ${dec(100 * (v(top) / v(next) - 1), 1)}% above the next, ${F[next].id}'s (${txt[next]}).`;
  // the highest under each measure, with measures that agree named together
  const BY = { raw: "by raw MSE", mean: "by the mean-image measure", gv: "by the global variance" };
  const groups = [];
  for (const mm of MEASURES) { const h = hardest(data, digit, mm.key), g = groups.find((x) => x.fi === h); if (g) g.by.push(BY[mm.key]); else groups.push({ fi: h, by: [BY[mm.key]] }); }
  const third = groups.length > 1 ? `Which filter is highest depends on the measure: ${groups.length === 2 ? groups.map((g) => `${F[g.fi].id} ${g.by.join(" and ")}`).join(", and ") : list(groups.map((g) => `${F[g.fi].id} ${g.by.join(" and ")}`))}.` : `All three measures put ${F[top].id} highest.`;
  return `${first} ${second} ${third}`;
}
/** The one short announcement when the reader picks a measure or a digit. */
export function short(data, digit, key) {
  const fi = hardest(data, digit, key), m = measureOf(key);
  return `${digit === null ? "All digits" : plural(digit)}, ${m.label}: highest ${QUANTITY[key]} ${data.filters[fi].id}, ${rowTexts(data, digit, key)[fi]}.`;
}
export const NOTE = "Each strip is the model's MSE on every test image for one filter, on a log scale; each pixel column is darker the more errors fall within it at this width. The tall tick across a strip is its mean over all 10,000 images; with a digit picked, the diamond under the strip is that digit's mean. Dividing by a filter's baseline keeps the shape of its strip, but moves it, and its values and rank can change; the scale's limits are set for each measure.";
/** What the ranks can and cannot say, as the chapter says it. */
export const LIMITS = "Each filter was trained once, so a gap as small as EMBOSS's 4.6% over CONTOUR by the mean-image measure, across all 10,000 test images, is within what seed noise could plausibly produce, and the global variance counts structure every target shares (the frame, the background, and the average digit), which flatters CONTOUR and EMBOSS.";
export const HINT = "Rest the pointer on a strip or touch it to read one image and see it on every filter.";
/** The scale's title under each measure. */
export const scaleTitle = (key) => (key === "raw" ? "MSE per image, log scale" : `MSE per image ${measureOf(key).label}, log scale`);
export const KEYS = "Image picker keys: Left and Right step through a filter's images in order of error (Shift for 10, Page Up and Page Down for 100), Up and Down change the filter, and Escape clears. With a digit picked, the picker reads only that digit's images, and picking another digit clears the image.";
export const FAIL = "The live plate could not load its data.";
export const STILL = "Motion is reduced, so the plate does not step through the measures on its own. Pick one above.";
export const usable = (d) => !!(d && Array.isArray(d.filters) && d.filters.length && Array.isArray(d.labels) && d.labels.length && d.filters.every((f) => f.e7 && f.e7.length === d.labels.length));
export const tourIndex = (t, n, start = 0) => (start + Math.floor(Math.max(0, t) / TOUR.hold)) % n;

export function contrast(a, b) {
  const L = (h) => {
    const c = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const [x, y] = [L(a), L(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}
