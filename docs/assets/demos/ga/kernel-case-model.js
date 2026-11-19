// The kernel-case plate's model (chapter II): the seven filters' kernels, where each of the study's three
// test digits sits in its committed figures, the model's MSE beside the three baselines on one log scale,
// and the sentences the plate shows. No DOM; the view and tools/ga/kernel-case.check.mjs import the same
// functions, so what the page shows is what was checked. Nothing here computes a new score.

export const BASELINES = [
  { key: "identity", name: "Copy of the input", mark: "diamond" },
  { key: "affine", name: "a×input+b", mark: "square" },
  { key: "mean_image", name: "Mean image", mark: "triangle" },
];
export const SCALE = { lo: 1e-3, hi: 1 };        // the ladder's log scale, 0.001 to 1
export const TICKS = [1, 0.1, 0.01, 0.001];
export const TOUR = { hold: 4.6 };               // seconds on each filter while the plate runs on its own

// ------------------------------------------------------------------------------------------ rounding
/** Half-up rounding of a number's 9-place decimal form, as the paper's dec() does, as a string. */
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
export const pct = (x, places = 1) => dec(100 * x, places);
export const mse = (v) => dec(v, 4);
export const name = (f) => f.id;                                  // as the chapter writes them: EDGE_ENHANCE
export const spaced = (f) => f.id.replace(/_/g, " ");             // as the figures print them
export const MINUS = "−";

// ------------------------------------------------------------------------------------------ kernels
/** The fitted a×input+b as the paper prints it: "0.845×input+0.020". */
export function affineText(f) {
  return `${dec(f.affine_a, 3)}×input${f.affine_b < 0 ? MINUS : "+"}${dec(Math.abs(f.affine_b), 3)}`;
}
/** A weight as set in the kernel: "8", "−1". */
export const weightText = (w) => (w < 0 ? MINUS + String(-w) : String(w));
/** The kernel's arithmetic after the weighted sum, in words a reader can check against the cells. */
export function kernelLine(f) {
  return `The weighted sum${f.scale !== 1 ? ` ÷ ${f.scale}` : ""}${f.offset ? ` + ${f.offset}` : ""}, rounded to a whole number and kept within 0 to 255.`;
}
export function borderLine(f) {
  return f.border === 1 ? "The outermost ring of pixels is copied from the input." : `The outer ${["", "", "two", "three"][f.border]} rings of pixels are copied from the input.`;
}
/** The small sort in the case: each weight as a square whose area is its share of the largest weight. */
export function glyphCells(f) {
  const max = Math.max(...f.weights.flat().map(Math.abs));
  const out = [];
  f.weights.forEach((row, i) => row.forEach((w, j) => out.push({ i, j, w, kind: w > 0 ? "pos" : w < 0 ? "neg" : "zero", side: Math.sqrt(Math.abs(w) / max) })));
  return out;
}
/** Pillow's kernel filter on a 28 × 28 image of bytes (row-major), with the weights as they sit on the
 * image: each interior pixel is the weighted sum of its neighborhood, divided by the scale, plus the
 * offset, rounded and kept within 0 to 255; the border is copied. */
export function applyKernel(f, img, n = 28) {
  const out = new Uint8Array(n * n), r = f.border;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    if (y < r || x < r || y >= n - r || x >= n - r) { out[y * n + x] = img[y * n + x]; continue; }
    let s = 0;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) s += f.weights[dy + r][dx + r] * img[(y + dy) * n + x + dx];
    const v = s / f.scale + f.offset;
    out[y * n + x] = v <= 0 ? 0 : v >= 255 ? 255 : Math.floor(v + 0.5);
  }
  return out;
}
/** The kernel's footprint around one pixel: the cells it reads, with their weights (none on the border). */
export function footprint(f, i, j, n = 28) {
  const r = f.border;
  if (i < r || j < r || i >= n - r || j >= n - r) return { copied: true, cells: [{ i, j, w: 1 }] };
  const cells = [];
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) cells.push({ i: i + dy, j: j + dx, w: f.weights[dy + r][dx + r] });
  return { copied: false, cells };
}

// ------------------------------------------------------------------------------------------ the figures
/** A tile's box: the input and targets from filter_examples.png, the model's output from examples_saved_models.png. */
export function tile(data, what, fi, k) {
  const E = data.figures.examples.tiles, Mo = data.figures.models.tiles;
  if (what === "input") return E[k][0];
  if (what === "target") return E[k][1 + fi];
  if (what === "target2") return Mo[fi][1 + 2 * k];
  if (what === "model") return Mo[fi][2 + 2 * k];
  throw new Error(what);
}
export const figureOf = (data, what) => (what === "model" || what === "target2" ? data.figures.models : data.figures.examples);
/** The pixel at the center of cell (i, j) of a 28 × 28 image drawn in a tile. */
export function cellCenter(t, i, j, n = 28) {
  return [Math.floor(t.x + ((j + 0.5) * t.w) / n), Math.floor(t.y + ((i + 0.5) * t.h) / n)];
}
/** The cell under a point given as fractions (0 to 1) of the tile's width and height. */
export const cellAt = (u, v, n = 28) => [Math.max(0, Math.min(n - 1, Math.floor(v * n))), Math.max(0, Math.min(n - 1, Math.floor(u * n)))];

// ------------------------------------------------------------------------------------------ the scores
/** Which baselines are a fair reference. For EMBOSS and CONTOUR, the chapter names the mean image: a copy
 * of the input ignores the offset those filters add, and a fitted a×input+b cannot draw the dark frame
 * the copied border leaves around the shifted interior. */
export const comparable = (f, key) => !f.offset || key === "mean_image";
export const valueOf = (f, key) => (key === "model" ? f.model : f[key]);
/** Why a baseline is not a fair reference here, in a few words for its rung. */
export function notComparable(f, key) {
  if (comparable(f, key) || key === "model") return "";
  return key === "identity" ? `not fair: ignores the +${f.offset}` : "not fair: cannot draw the frame";
}
/** A score's place on the ladder's log scale (0 at 0.001, 1 at 1). */
export const ladderAt = (v) => (Math.log10(v) - Math.log10(SCALE.lo)) / (Math.log10(SCALE.hi) - Math.log10(SCALE.lo));
/** The four rungs of the ladder, each with its place on the log scale. */
export function rungs(f) {
  return [{ key: "model", name: "Model", mark: "solid", v: f.model }, ...BASELINES.map((b) => ({ ...b, name: b.key === "affine" ? affineText(f) : b.name, v: f[b.key] }))]
    .map((r) => ({ ...r, text: mse(r.v), at: ladderAt(r.v), fair: r.key === "model" || comparable(f, r.key), note: notComparable(f, r.key) }));
}
/** Label positions on the ladder: in the rungs' order, at least `gap` apart, within [top, bottom]. */
export function dodge(ys, gap, top, bottom) {
  const order = ys.map((y, i) => [y, i]).sort((a, b) => a[0] - b[0]);
  const pos = order.map(([y]) => y);
  for (let k = 1; k < pos.length; k++) pos[k] = Math.max(pos[k], pos[k - 1] + gap);
  const over = pos[pos.length - 1] - bottom;
  if (over > 0) for (let k = pos.length - 1; k >= 0; k--) pos[k] = Math.min(pos[k], (k === pos.length - 1 ? bottom : pos[k + 1] - gap));
  for (let k = 0; k < pos.length; k++) pos[k] = Math.max(pos[k], k ? pos[k - 1] + gap : top);
  const out = new Array(ys.length);
  order.forEach(([, i], k) => { out[i] = pos[k]; });
  return out;
}
/** The ladder as drawn, for a box of height h: each rung's y (from its score alone, one mapping for
 * all) and its label's y, with room under a label that carries a note. Rungs and labels move together:
 * a new filter replaces the whole layout at once. */
export function ladderLayout(f, h, top = 14, bottom = 14) {
  const rs = rungs(f), y = (a) => top + (1 - a) * (h - top - bottom);
  const ys = rs.map((r) => y(r.at));
  const ly = dodge(ys, 30, top + 4, h - bottom - 10);
  const order = ly.map((v, i) => i).sort((a, b) => ly[a] - ly[b]);
  for (let q = 1; q < order.length; q++) { const prev = order[q - 1], need = rs[prev].note ? 44 : 30; ly[order[q]] = Math.max(ly[order[q]], ly[prev] + need); }
  return { rs, ys, ly, y };
}
const words = { identity: "a copy of the input", affine: null, mean_image: "the mean image" };
const baseWords = (f, key) => (key === "affine" ? `the fitted ${affineText(f)}` : words[key]);
const list = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`);
/** A baseline the model is above by less than this ratio gets its margin in the sentence. */
export const CLOSE = 1.1;
/** What the ladder shows, as sentences. */
export function say(data, f) {
  const M = mse(f.model), all = BASELINES.map((b) => b.key);
  const second = `Its error is ${dec(f.over.mean_image, 3)} of the mean image's.`;
  if (f.offset) {
    const others = all.filter((k) => k !== "mean_image");
    const rel = (k) => (f.model < f[k] ? "below" : "above");
    return `For ${name(f)}, the mean image is the fair comparison: a copy of the input ignores the ${f.offset} that ${name(f)} adds to each weighted sum before rounding and clipping, and a fitted a×input+b cannot draw the dark frame. The model's ${M} is ${rel("mean_image")} the mean image (${mse(f.mean_image)}); it is also ${others.map((k) => `${rel(k)} ${baseWords(f, k)} (${mse(f[k])})`).join(" and ")}. ${second}`;
  }
  const below = all.filter((k) => f.model < f[k]), above = all.filter((k) => f.model >= f[k]);
  const first = !above.length
    ? `The ${name(f)} model's ${M} is below all three baselines: ${list(below.map((k) => `${baseWords(f, k)} (${mse(f[k])})`))}.`
    : `The ${name(f)} model's ${M} is above ${list(above.map((k) => `${baseWords(f, k)} (${mse(f[k])}${f.over[k] < CLOSE ? `, by ${pct(f.over[k] - 1)}%` : ""})`))}, and below ${list(below.map((k) => `${baseWords(f, k)} (${mse(f[k])})`))}.`;
  return `${first} ${second}`;
}
/** The one short announcement when the reader picks a filter. */
export const short = (f) => `${name(f)}: model ${mse(f.model)}, mean image ${mse(f.mean_image)}.`;
/** One digit's row: its label, and the model's measured MSE on it. */
export function digitRow(data, f, k) {
  const e = data.examples[k];
  return { label: String(e.label), index: e.index, text: mse(f.per_image[k]), words: `Test image ${e.index}, a ${e.label}: the ${name(f)} model's MSE on it is ${mse(f.per_image[k])}.` };
}

// ------------------------------------------------------------------------------------------ the lens
/** The lens at row i, column j (from 0): the cells it outlines, and what it says. */
export function lens(f, i, j, n = 28) {
  const fp = footprint(f, i, j, n);
  if (fp.copied) return { copied: true, window: null, cells: fp.cells, text: `Row ${i + 1}, column ${j + 1} is on the border, which the filter does not change: the target copies the input pixel.` };
  const cells = fp.cells.filter((c) => c.w !== 0), r = f.border;
  const arith = `${f.scale !== 1 ? ` ÷ ${f.scale}` : ""}${f.offset ? ` + ${f.offset}` : ""}`;
  const signs = cells.some((c) => c.w < 0) && cells.some((c) => c.w > 0) ? " (solid outlines weighted up, dashed down)" : "";
  return {
    copied: false, window: { i0: i - r, j0: j - r, size: f.size }, cells,
    text: `Row ${i + 1}, column ${j + 1}: in the ${f.size} × ${f.size} kernel window, ${cells.length === f.size * f.size ? "all" : cells.length} of the ${f.size * f.size} input pixels carry a weight${signs}. The target pixel is their weighted sum${arith}, rounded to a whole number and kept within 0 to 255.`,
  };
}
/** The status line for a keyboard move of the lens. */
/** The short announcement for a keyboard move of the lens: where it is, and what the filter does there. */
export function lensShort(data, f, k, i, j) {
  const L = lens(f, i, j), at = `${data.examples[k].label}, row ${i + 1}, column ${j + 1}`;
  if (L.copied) return `${at}: a border pixel, copied from the input.`;
  const arith = `${f.scale !== 1 ? `, ÷ ${f.scale}` : ""}${f.offset ? `, + ${f.offset}` : ""}`;
  return `${at}: ${L.cells.length} of ${f.size * f.size} pixels weighted${arith}.`;
}
/** The accessible names of a tile and of the ladder. */
export function tileLabel(data, f, what, k) {
  const e = data.examples[k], nm = f.id.replace(/_/g, " ");
  return what === "input" ? `Test image ${e.index}, a ${e.label}, as the input.` : what === "target" ? `The ${nm} target for that digit.` : `The ${nm} model's output for that digit.`;
}
export const ladderLabel = (f) => `Test MSE on a log scale from 0.001 to 1: ${rungs(f).map((r) => `${r.name} ${r.text}${r.note ? `, ${r.note}` : ""}`).join("; ")}.`;
export const LENS_HINT = "Rest a finger or the pointer on a tile, or focus the digits and use the arrow keys, to see which input pixels the kernel reads.";
/** A sort's squares in the case: one per weight, area in proportion to its size, never under 2.2 px. */
export function sortRects(f, size) {
  const cell = size / f.size;
  return glyphCells(f).map((c) => {
    const cx = (c.j + 0.5) * cell, cy = (c.i + 0.5) * cell;
    if (c.kind === "zero") return { kind: "zero", cx, cy, r: Math.max(0.9, cell * 0.06) };
    const s = Math.max(2.2, c.side * cell * 0.86);
    return { kind: c.kind, x: cx - s / 2, y: cy - s / 2, s };
  });
}
/** The crop drawn into a tile's canvas: the tile's box in the figure, whole. */
export const drawRect = (t) => [t.x, t.y, t.w, t.h];

// ------------------------------------------------------------------------------------------ words around the plate
export const FAIL = "The live plate could not load its data.";
export const usable = (d) => !!(d && Array.isArray(d.filters) && d.filters.length === 7 && Array.isArray(d.examples) && d.examples.length && d.figures && d.figures.examples && d.figures.models);
export const STILL = "Motion is reduced, so the case does not step through the filters on its own. Pick one above.";
export const CREDIT = "Digits from the MNIST database of handwritten digits, by Yann LeCun, Corinna Cortes, and Christopher J. C. Burges.";
export function note(data) {
  return `Tiles are cropped from the study's own figures on their fixed gray scale: the input and the target from ${data.figures.examples.source.split("/").pop()}, the model's output from ${data.figures.models.source.split("/").pop()}. The per-digit MSE is the model's on that test image. The copy-of-the-input baseline is the input itself, in the first column; the study saved no mean images or fitted copies, so the plate draws none.`;
}
export const tourIndex = (t, n, start = 0) => (start + Math.floor(Math.max(0, t) / TOUR.hold)) % n;

// ------------------------------------------------------------------------------------------ inks
export function contrast(a, b) {
  const L = (h) => {
    const c = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const [x, y] = [L(a), L(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}
