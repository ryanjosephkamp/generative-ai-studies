// The bottleneck-scale plate's model (chapter III): no DOM, importable by Node. It holds the widths the
// slider can name, which of them the study ran, the rounding the paper uses, the scale drawing's
// geometry, the copy-test ladder's log axis, the tour, and every label and sentence the plate shows, each
// a function of the numbers in the plate's data file (built from the study's summary.csv). The view draws
// one width per frame, the one `frame()` names, so the drawing, its labels, and the scores always agree.

export const KIND = "bottleneck-scale";

/** The slider's stops: powers of two from 1 to 4,096 values, by their exponent 0 to 12. */
export const K_MAX = 12;
export const widthOf = (k) => 2 ** k;
export const kOf = (w) => Math.log2(w);

/** The copy tests, in the paper's table order: what the plate calls each one, and its input, as the
 *  study's copy_test_inputs() builds it (2,000 inputs per test). */
export const TESTS = {
  digits: { label: "Ordinary digits", name: "ordinary digits", input: "the first 2,000 test digits, as they are" },
  rot: { label: "Rotated 90°", name: "rotated digits", input: "the same digits, rotated 90° counterclockwise" },
  flip: { label: "Flipped left–right", name: "flipped digits", input: "the same digits, flipped left to right" },
  shift: { label: "Shifted 6 pixels", name: "shifted digits", input: "the same digits, shifted 6 pixels down and right" },
  rect: { label: "Random rectangles", name: "random rectangles", input: "2,000 images of three random white rectangles on black" },
  inv: { label: "Inverted (1 − x)", name: "inverted digits", input: "the same digits, inverted (black strokes on white)" },
};
/** The four dark-background inputs that are not digits as trained; with inverted digits, the five
 *  transformed inputs the paper's bound covers. */
export const DARK = ["rot", "flip", "shift", "rect"];
export const TRANSFORMED = ["rot", "flip", "shift", "rect", "inv"];
/** Which test the image in the drawing shows until the reader picks another. */
export const DEFAULT_TEST = "rect";
/** Three rectangles for the "random rectangles" bitmap, [row, column, height, width], inside the ranges
 *  the study draws its own from (corner 0 to 23, sides 3 to 8). An illustration, not a study input. */
export const RECTS = [[4, 3, 6, 8], [12, 18, 8, 5], [21, 8, 5, 7]];

// ------------------------------------------------------------------------------------------ rounding
/** As the paper's make_numbers.py: round to 10 places, then half up (away from zero) to `places`. */
export function dec(x, places) {
  const s = Math.abs(x).toFixed(10);
  const q = 10n ** BigInt(10 - places);
  const n = (BigInt(s.replace(".", "")) + q / 2n) / q;
  const t = n.toString().padStart(places + 1, "0");
  const out = places ? `${t.slice(0, -places)}.${t.slice(-places)}` : t;
  return (x < 0 && /[1-9]/.test(out) ? "−" : "") + out;
}
/** As make_numbers.py's ceil_pct: a percentage rounded up, for an upper bound. */
export function ceilPct(x, places) {
  const s = (100 * Math.abs(x)).toFixed(10);
  const q = 10n ** BigInt(10 - places);
  const n0 = BigInt(s.replace(".", "")), n = n0 / q + (n0 % q ? 1n : 0n);
  const t = n.toString().padStart(places + 1, "0");
  return places ? `${t.slice(0, -places)}.${t.slice(-places)}` : t;
}
/** Clean test error as the paper prints it (six places); copy errors at five, inverted at four. */
export const fmtClean = (x) => dec(x, 6);
export const fmtCopy = (x, id) => dec(x, id === "inv" ? 4 : 5);
export const comma = (n) => n.toLocaleString("en-US");
const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
export const word = (n) => WORDS[n] ?? comma(n);
const cap = (s) => s[0].toUpperCase() + s.slice(1);
export function list(xs) {
  if (xs.length < 2) return xs.join("");
  if (xs.length === 2) return `${xs[0]} and ${xs[1]}`;
  return `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`;
}

// ------------------------------------------------------------------------------------------ the runs
/** Whether the data file has what the plate needs. */
export const usable = (data) => !!data && Array.isArray(data.widths) && data.widths.length > 0 && !!data.reference && Array.isArray(data.tests) && data.tests.length > 0 && !!data.image;
/** The study's run at this width, or null when no UNet was trained with it. */
export const runAt = (data, w) => data.widths.find((r) => r.width === w) || null;
export const runKs = (data) => data.widths.map((r) => kOf(r.width));
/** The run width nearest a slider position (in powers of two); a tie goes to the wider one. */
export function snapK(data, x) {
  let best = null;
  for (const k of runKs(data)) if (best === null || Math.abs(k - x) < Math.abs(best - x) || (Math.abs(k - x) === Math.abs(best - x) && k > best)) best = k;
  return best;
}
/** The next run width up (d = 1) or down (d = -1) from slider position k, staying put at the ends. */
export function stepK(data, k, d) {
  const ks = runKs(data);
  if (d > 0) return ks.find((q) => q > k) ?? ks[ks.length - 1];
  return [...ks].reverse().find((q) => q < k) ?? ks[0];
}

// ------------------------------------------------------------------------------------------ the drawing
/** Cells per row of the drawn layer: the 4,096-value layer is a square, 64 maps of 8 x 8 tiled 8 by 8. */
export const ROW = 64;
/** The drawn layer for n values: full rows of ROW cells, then the rest. */
export function layerShape(n) {
  const rows = Math.ceil(n / ROW);
  return { n, cols: Math.min(n, ROW), rows, last: n - Math.max(0, rows - 1) * ROW };
}
/** Cell (column, row) of value i in the drawn layer. */
export const cellOf = (i) => [i % ROW, Math.floor(i / ROW)];
/** The dashed outlines of one image's worth of values in the drawn layer, as [column, row, width,
 *  height] in cells: whole side x side squares where the full rows hold them, or else one block of
 *  side x side values when the layer holds at least that many. */
export function imageOutlines(n, side) {
  const full = Math.floor(n / ROW), per = Math.floor(ROW / side), out = [];
  for (let b = 0; b < Math.floor(full / side); b++) for (let c = 0; c < per; c++) out.push([c * side, b * side, side, side]);
  if (!out.length && n >= side * side) out.push([0, 0, ROW, (side * side) / ROW]);
  return out;
}
/** The label inside each outline: a group of as many values as the image has pixels (a count, not a
 *  claim about what the layer stores). */
export const outlineLabel = (side) => `${comma(side * side)} values`;
/** "an 8-value layer", "a 16-value layer". */
export const article = (w) => (/^(8|11|18)(\D|$)/.test(comma(w)) ? "an" : "a");
const frac = (r) => (Number.isInteger(r) ? comma(r) : dec(r, 1));
/** The ratio of the layer to the image, for the headline: "4×" and "the image's 1,024 pixels", or "1/64" and "of ...". */
export function ratio(w, pixels) {
  if (w === pixels) return { big: "1×", rest: `the image's ${comma(pixels)} pixels`, times: 1 };
  if (w > pixels) return { big: `${frac(w / pixels)}×`, rest: `the image's ${comma(pixels)} pixels`, times: w / pixels };
  return { big: `1/${frac(pixels / w)}`, rest: `of the image's ${comma(pixels)} pixels`, times: w / pixels };
}
/** What the drawing's two lines under the layer say: how many values, then its form or "not run". */
export function layerLabel(data, w) {
  const run = runAt(data, w), count = `${comma(w)} ${w === 1 ? "value" : "values"}`;
  if (!run) return { count, form: "not run" };
  if (run.maps) return { count, form: `${run.maps.maps} maps of ${run.maps.side} × ${run.maps.side}` };
  return { count, form: run.linear ? "a linear bottleneck" : "" };
}
export const imageLabel = (data) => ({ count: `${comma(data.image.pixels)} pixels`, form: `${data.image.side} × ${data.image.side}` });
/** Everything one frame of the plate shows, from one slider position: the drawing's width and labels,
 *  the readout, and whether scores show. The view draws only from this. */
export function frame(data, k, test) {
  const w = widthOf(k), run = runAt(data, w);
  return { k, width: w, cells: layerShape(w).n, layer: layerLabel(data, w), outlines: imageOutlines(w, data.image.side).length, scores: !!run, test, drawing: drawingSay(data, w, test) };
}
/** The drawing in words, for a screen reader. */
export function drawingSay(data, w, test) {
  const im = imageLabel(data), ly = layerLabel(data, w), run = runAt(data, w);
  return `Drawn to scale: the ${im.form} input image of ${im.count}, showing ${TESTS[test].name}, beside the narrowest layer of ${ly.count}${run ? (ly.form ? `, ${ly.form}` : "") : ", not run"}. ${sizeSay(data, w, !run)}`;
}

// ------------------------------------------------------------------------------------------ the ladder
/** The ladder's log axis, in powers of ten, and where a value sits on it (0 to 1): one mapping for
 *  every mark, bar, gridline, and the autoencoder's line. */
export const AXIS = { lo: -3, hi: 0 };
export const xOf = (v) => (Math.log10(v) - AXIS.lo) / (AXIS.hi - AXIS.lo);
export function axisTicks() {
  const t = [];
  for (let e = AXIS.lo; e <= AXIS.hi; e++) {
    t.push({ v: 10 ** e, major: true, label: e >= 0 ? "1" : `0.${"0".repeat(-e - 1)}1` });
    if (e < AXIS.hi) for (const m of [2, 5]) t.push({ v: m * 10 ** e, major: false, label: null });
  }
  return t.map((q) => ({ ...q, x: xOf(q.v) }));
}
/** One rung: the test's label, the run's mean and range at this width (if run), and the autoencoder. */
export function rung(data, w, id) {
  const run = runAt(data, w), ae = data.reference.copy[id];
  const r = { id, label: TESTS[id].label, ae: fmtCopy(ae, id), aeX: xOf(ae), run: !!run };
  if (run) {
    const c = run.copy[id];
    Object.assign(r, { value: fmtCopy(c.mean, id), lo: fmtCopy(c.min, id), hi: fmtCopy(c.max, id), x: xOf(c.mean), x0: xOf(c.min), x1: xOf(c.max) });
  }
  return r;
}
export function rungLabel(data, w, id) {
  const r = rung(data, w, id), head = `${r.label} (${TESTS[id].input}): `;
  const at = `${comma(w)} ${w === 1 ? "value" : "values"}`;
  if (!r.run) return `${head}not run at ${at}; the autoencoder ${r.ae}`;
  return `${head}${r.value} at ${at} (range across seeds ${r.lo} to ${r.hi}); the autoencoder ${r.ae}`;
}
/** Where the rung's marks stand on the axis: the run's mean, its range across seeds, and the
 *  autoencoder. At a width the study did not run, the run's marks are not drawn at all. */
export function rungMarks(data, w, id) {
  const run = runAt(data, w), ae = { aeX: xOf(data.reference.copy[id]) };
  if (!run) return { visible: false, ...ae };
  const c = run.copy[id];
  return { visible: true, x: xOf(c.mean), x0: xOf(c.min), x1: xOf(c.max), ...ae };
}

// ------------------------------------------------------------------------------------------ the words
/** The plate's fixed labels, from the data. */
export function text(data) {
  return {
    slider: "Width of the narrowest layer, in values",
    runs: `The study ran ${list(data.widths.map((r) => comma(r.width)))} values; the slider snaps to them.`,
    layerHead: "Narrowest layer",
    cleanHead: `Clean test error (MSE, all ${comma(data.image.n_test)} test digits)`,
    aeLine: `Autoencoder (${word(data.reference.width)}-value code, one run):`,
    copyHead: `Copy tests: each model's output against its own input, ${comma(data.copy_n)} inputs per test, on a log scale`,
    copyInputs: `Five tests take the first ${comma(data.copy_n)} test digits, as they are or transformed; the rectangles test takes ${comma(data.copy_n)} images of three random white rectangles.`,
    legendRun: "this width, mean of three seeds; bar, the range across seeds",
    legendAe: "autoencoder, one run",
    legendLine: "autoencoder on ordinary digits",
    note: `Each cell of the drawing is one value at the size of one pixel, and dashed outlines mark groups of ${comma(data.image.pixels)} values, a count. The small pictures are a 4 set in type (or three rectangles) at ${data.image.side} × ${data.image.side}, to name each test; they are not the study's images.`,
  };
}
export function readout(data, w) {
  const run = runAt(data, w), ref = data.reference, rt = ratio(w, data.image.pixels);
  const out = {
    width: comma(w), unit: w === 1 ? "value" : "values", ratioBig: rt.big, ratioRest: rt.rest,
    status: run ? `Run with ${word(run.seeds.length)} seeds` : "Not run",
    ae: fmtClean(ref.clean), aeWidth: ref.width, run: !!run,
  };
  if (run) Object.assign(out, { clean: fmtClean(run.clean.mean), cleanLo: fmtClean(run.clean.min), cleanHi: fmtClean(run.clean.max), cleanRange: `range across seeds ${fmtClean(run.clean.min)} to ${fmtClean(run.clean.max)}` });
  else Object.assign(out, { clean: "not run", cleanRange: `No UNet was trained with ${comma(w)} ${w === 1 ? "value" : "values"}.` });
  return out;
}
/** The size of the layer against the image, in words. */
export function sizeSay(data, w, would) {
  const p = data.image.pixels, has = would ? "would have" : "has", run = runAt(data, w);
  const shape = run && run.maps ? ` (${run.maps.maps} maps of ${run.maps.side} × ${run.maps.side})` : "";
  let s;
  if (w === p) s = "exactly as many values as the image has pixels (by count)";
  else if (w > p) s = `${Number.isInteger(w / p) ? word(w / p) : dec(w / p, 1)} times as many values as the image has pixels (by count)`;
  else s = `1/${frac(p / w)} as many values as the image has pixels (by count)`;
  const same = w === data.reference.width ? ", the same width as the autoencoder's code" : "";
  return `At ${comma(w)} ${w === 1 ? "value" : "values"}${shape}, the narrowest layer ${has} ${s}${same}.`;
}
/** The paper's bound: the largest of |run − autoencoder| / autoencoder, the run's seed-mean copy error
 *  against the autoencoder's, over the five transformed inputs, from the unrounded values, as a
 *  percentage rounded up. */
export function copyBound(data, run) {
  const gaps = TRANSFORMED.map((id) => Math.abs(run.copy[id].mean / data.reference.copy[id] - 1));
  return ceilPct(Math.max(...gaps), 1);
}
/** The plate's sentences for a width. */
export function say(data, w) {
  const run = runAt(data, w), ref = data.reference;
  if (!run) return `${sizeSay(data, w, true)} No UNet was trained with ${article(w)} ${comma(w)}-value layer, so the study has no errors to show at this width; it ran ${list(data.widths.map((r) => comma(r.width)))} values.`;
  const s = [sizeSay(data, w, false)];
  const c = run.clean.mean, cs = `Without skips, the UNet's clean test error here is ${fmtClean(c)} (range across seeds ${fmtClean(run.clean.min)} to ${fmtClean(run.clean.max)})`;
  if (c < ref.clean) s.push(`${cs}; the autoencoder's ${fmtClean(ref.clean)} is ${dec(ref.clean / c, 1)} times as large.`);
  else s.push(`${cs}, ${dec((c / ref.clean - 1) * 100, 0)}% above the autoencoder's ${fmtClean(ref.clean)}.`);
  const bar = ref.copy.digits, below = DARK.filter((id) => run.copy[id].mean < bar), above = DARK.filter((id) => !below.includes(id));
  const names = (ids) => list(ids.map((id) => TESTS[id].name));
  if (below.length === DARK.length) {
    const vals = DARK.map((id) => run.copy[id].mean);
    const lo = DARK[vals.indexOf(Math.min(...vals))], hi = DARK[vals.indexOf(Math.max(...vals))];
    s.push(`It copies all ${word(DARK.length)} dark-background inputs (${names(DARK)}) with errors from ${fmtCopy(run.copy[lo].mean, lo)} to ${fmtCopy(run.copy[hi].mean, hi)}, every one below the autoencoder's ${fmtCopy(bar, "digits")} on ordinary digits.`);
  } else if (below.length) {
    s.push(`Of the ${word(DARK.length)} dark-background inputs, ${names(below)} come back with less error than the autoencoder's ${fmtCopy(bar, "digits")} on ordinary digits; ${names(above)} do not.`);
  } else {
    s.push(`None of the ${word(DARK.length)} dark-background inputs (${names(DARK)}) comes back with less error than the autoencoder's ${fmtCopy(bar, "digits")} on ordinary digits. On all ${word(TRANSFORMED.length)} transformed inputs, inverted digits included, its seed-mean copy errors are within ${copyBound(data, run)}% of the autoencoder's: the largest of |UNet − autoencoder| / autoencoder over those ${word(TRANSFORMED.length)} inputs, rounded up.`);
  }
  const ids = Object.keys(TESTS), worst = ids.reduce((a, b) => (run.copy[b].mean > run.copy[a].mean ? b : a));
  s.push(`Inverted digits, black strokes on white, come back ${worst === "inv" ? "worst: " : "with "}${fmtCopy(run.copy.inv.mean, "inv")}, against the autoencoder's ${fmtCopy(ref.copy.inv, "inv")}.`);
  return s.join(" ");
}
/** One short line for a screen reader after the reader changes the width or the test. */
export function short(data, w, test, what) {
  if (what === "test") return `Showing ${TESTS[test].name} in the drawing.`;
  const run = runAt(data, w);
  const at = `${comma(w)} ${w === 1 ? "value" : "values"}`;
  return run ? `${at}: clean test error ${fmtClean(run.clean.mean)}.` : `${at}: not run.`;
}
/** Whether the tour holds: while a pointer or the keyboard focus is on the plate, unless the reader has
 *  just pressed Play and not moved on to anything else. */
export const heldBy = (h) => (h.pointer || h.focus) && !h.play;
/** The line the slider reads to a screen reader. */
export const valueText = (data, w) => `${comma(w)} ${w === 1 ? "value" : "values"}, ${runAt(data, w) ? "run" : "not run"}`;

// ------------------------------------------------------------------------------------------ the tour
/** The tour: hold at each run width, then step one power of two at a time to the next, each step a
 *  whole width (the drawing and every label move together). */
export const TOUR = { hold: 4.6, step: 0.22, order: [12, 4, 1, 4] };
/** The slider position t seconds into the tour, and the run width it is holding at (null between). */
export function tourAt(t) {
  const o = TOUR.order, legs = o.map((k, i) => ({ from: k, to: o[(i + 1) % o.length], d: TOUR.hold + Math.abs(o[(i + 1) % o.length] - k) * TOUR.step }));
  const total = legs.reduce((a, l) => a + l.d, 0);
  let u = ((t % total) + total) % total;
  for (const l of legs) {
    if (u < l.d) {
      if (u < TOUR.hold) return { k: l.from, hold: l.from };
      const steps = Math.floor((u - TOUR.hold) / TOUR.step) + 1;
      return { k: l.from + Math.sign(l.to - l.from) * Math.min(steps, Math.abs(l.to - l.from)), hold: null };
    }
    u -= l.d;
  }
  return { k: o[0], hold: o[0] };
}
/** Where the tour's clock starts so that it begins by holding at run position k. */
export function tourClockAt(k) {
  const o = TOUR.order, at = o.indexOf(k);
  let t = 0;
  for (let i = 0; i < Math.max(0, at); i++) t += TOUR.hold + Math.abs(o[(i + 1) % o.length] - o[i]) * TOUR.step;
  return t;
}

// ------------------------------------------------------------------------------------------ colors
export function luminance(hex) {
  const v = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
}
export function contrast(a, b) {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}
