// The skip-pairs plate's model (chapter III): no DOM, importable by Node. It pairs the UNet with and without
// its skips seed by seed, for three measures, works out each pair's ratio, the ranges over seeds and the gap
// between them, maps values to the plot's height, and writes every label and sentence the plate shows as a
// function of those numbers (from the study's summary.csv, through the plate's data file).

export const KIND = "skip-pairs";

// ------------------------------------------------------------------------------------------ numbers
/** As the paper's make_numbers.py: round to 10 places, then half up (away from zero) to `places`. */
export function dec(x, places) {
  const s = Math.abs(x).toFixed(10);
  const q = 10n ** BigInt(10 - places);
  const n = (BigInt(s.replace(".", "")) + q / 2n) / q;
  const t = n.toString().padStart(places + 1, "0");
  const out = places ? `${t.slice(0, -places)}.${t.slice(-places)}` : t;
  return (x < 0 && /[1-9]/.test(out) ? "−" : "") + out;
}
/** A signed difference that never prints a sign on zero: "+0.0183", "−0.0162", "0.0000". */
export function signed(x, places) {
  const s = dec(x, places);
  return /[1-9]/.test(s) ? (s.startsWith("−") ? s : `+${s}`) : s.replace("−", "");
}
const WORDS = ["no", "one", "two", "three", "four", "five", "six"];
export const word = (n) => WORDS[n] ?? String(n);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

// ------------------------------------------------------------------------------------------ the measures
/** What each measure is called, which way is better, how the paper rounds it, and the plot's scale. */
export const MEASURES = {
  clean: { label: "Clean test MSE", name: "clean test error", lower: true, places: 6, log: true, lo: 0.0008, hi: 0.0021, ticks: [0.0008, 0.001, 0.0012, 0.0014, 0.0016, 0.0018, 0.002] },
  noisy: { label: "MSE on 30%-noise input", name: "error on 30%-noise input", lower: true, places: 6, log: true, lo: 0.00145, hi: 0.0024, ticks: [0.0015, 0.0017, 0.0019, 0.0021, 0.0023] },
  ssim: { label: "Standard SSIM", name: "standard SSIM", lower: false, places: 4, log: false, lo: 0.915, hi: 0.96, ticks: [0.92, 0.93, 0.94, 0.95, 0.96] },
};
export const measureIds = (data) => data.measures.map((m) => m.id);
export const fmt = (m, v) => dec(v, MEASURES[m].places);
/** Where a value sits on the plot's height, 0 at the bottom and 1 at the top: one mapping for every mark. */
export function yOf(m, v) {
  const M = MEASURES[m];
  return M.log ? (Math.log(v) - Math.log(M.lo)) / (Math.log(M.hi) - Math.log(M.lo)) : (v - M.lo) / (M.hi - M.lo);
}
/** Whether the data file has what the plate needs. */
export const usable = (data) => !!data && Array.isArray(data.seeds) && data.seeds.length > 1 && Array.isArray(data.measures) && data.measures.length > 0 && data.measures.every((m) => MEASURES[m.id]);
/** How tall a doubling is on a log scale (for the ×2 ruler), as a share of the plot's height. */
export const doubling = (m) => (MEASURES[m].log ? Math.log(2) / (Math.log(MEASURES[m].hi) - Math.log(MEASURES[m].lo)) : null);

// ------------------------------------------------------------------------------------------ the pairs
/** Each seed's pair for a measure: with skips, without, their ratio (without over with), and difference. */
export const pairs = (data, m) => data.seeds.map((s) => ({ seed: s.seed, skip: s.skip[m], noskip: s.noskip[m], ratio: s.noskip[m] / s.skip[m], diff: s.noskip[m] - s.skip[m] }));
/** The measure over the three seeds: the ratios' range, each variant's range, the gap between the ranges
 *  (positive when they don't overlap), how many seeds score better without skips, and the means. */
export function summary(data, m) {
  const P = pairs(data, m), lower = MEASURES[m].lower;
  const sk = P.map((p) => p.skip), ns = P.map((p) => p.noskip), r = P.map((p) => p.ratio);
  const skip = [Math.min(...sk), Math.max(...sk)], noskip = [Math.min(...ns), Math.max(...ns)];
  const gap = Math.max(skip[0], noskip[0]) - Math.min(skip[1], noskip[1]);
  const betterWithout = P.filter((p) => (lower ? p.noskip < p.skip : p.noskip > p.skip)).length;
  const meanSkip = mean(sk), meanNoskip = mean(ns);
  return { ratioLo: Math.min(...r), ratioHi: Math.max(...r), skip, noskip, gap, overlap: gap <= 0, betterWithout, meanSkip, meanNoskip, lowerPct: (1 - meanSkip / meanNoskip) * 100, n: P.length };
}

// ------------------------------------------------------------------------------------------ the words
export const COLUMNS = { skip: "With skips", noskip: "Without skips" };
/** The headline for one seed: the ratio for an error, the signed difference for SSIM. */
export function readout(data, m, seed) {
  const p = pairs(data, m).find((q) => q.seed === seed), S = summary(data, m), M = MEASURES[m];
  const out = { seed: `Seed ${seed}`, skip: fmt(m, p.skip), noskip: fmt(m, p.noskip), measure: M.label };
  if (M.lower) {
    Object.assign(out, { big: `×${dec(p.ratio, 2)}`, bigNote: "without skips, as a multiple of with", over: `×${dec(S.ratioLo, 2)} to ×${dec(S.ratioHi, 2)} over the ${word(S.n)} seeds` });
  } else {
    Object.assign(out, { big: signed(p.diff, 4), bigNote: "without skips, minus with", over: `higher without skips at ${word(S.betterWithout)} of the ${word(S.n)} seeds` });
  }
  out.ranges = `Ranges: ${fmt(m, S.skip[0])} to ${fmt(m, S.skip[1])} with skips, ${fmt(m, S.noskip[0])} to ${fmt(m, S.noskip[1])} without`;
  return out;
}
/** The plate's sentences for a measure and a seed. */
export function say(data, m, seed) {
  const p = pairs(data, m).find((q) => q.seed === seed), S = summary(data, m), M = MEASURES[m];
  const ranges = S.overlap
    ? `the two ranges overlap (${fmt(m, S.skip[0])} to ${fmt(m, S.skip[1])} with skips, ${fmt(m, S.noskip[0])} to ${fmt(m, S.noskip[1])} without)`
    : M.lower
      ? `the two ranges don't overlap: the worst seed with skips (${fmt(m, S.skip[1])}) is still below the best seed without (${fmt(m, S.noskip[0])}), a gap of ${dec(S.gap, 5)} (${fmt(m, S.noskip[0])} − ${fmt(m, S.skip[1])})`
      : `the two ranges don't overlap (a gap of ${dec(S.gap, 4)})`;
  if (M.lower) {
    const on = m === "noisy" ? ", on 30%-noise input" : "";
    const s = [`Seed ${seed}${on}: ${fmt(m, p.skip)} with skips and ${fmt(m, p.noskip)} without, so without its skips the UNet's ${M.name} is ${dec(p.ratio, 2)} times as large.`,
      `Over the ${word(S.n)} seeds, that factor runs from ${dec(S.ratioLo, 2)} to ${dec(S.ratioHi, 2)}, and ${ranges}.`];
    if (m === "noisy") s.push(`Across the ${word(S.n)} seeds, the mean error with skips (${fmt(m, S.meanSkip)}) is ${dec(S.lowerPct, 0)}% lower than the mean without them (${fmt(m, S.meanNoskip)}): 1 − ${fmt(m, S.meanSkip)} / ${fmt(m, S.meanNoskip)}.`);
    return s.join(" ");
  }
  const win = p.noskip > p.skip ? "the UNet without skips scores higher" : p.noskip < p.skip ? "the UNet with skips scores higher" : "the two score the same";
  const s = [`Seed ${seed}: by the ${M.name} (higher is better), ${fmt(m, p.skip)} with skips and ${fmt(m, p.noskip)} without, so ${win} at this seed.`,
    `Without skips, the UNet scores higher at ${word(S.betterWithout)} of the ${word(S.n)} seeds, and ${ranges}.`];
  if (S.betterWithout > 0) {
    const C = summary(data, "clean");
    s.push(`By clean test MSE, the skips roughly halve the error (across the ${word(C.n)} seeds, the mean without them is ${dec(C.meanNoskip / C.meanSkip, 2)} times the mean with them), but by the ${M.name}, they are not better at every seed.`);
  }
  return s.join(" ");
}
/** The one short line a screen reader hears after each change. */
export function short(data, m, seed) {
  const r = readout(data, m, seed);
  return `Seed ${seed}, ${MEASURES[m].name}: ${r.skip} with skips, ${r.noskip} without, ${r.big}.`;
}
/** The plot in words. */
export function plotSay(data, m) {
  const P = pairs(data, m), S = summary(data, m);
  return `${MEASURES[m].label} for each seed, with skips on the left and without on the right, joined by a line: ${P.map((p) => `seed ${p.seed} from ${fmt(m, p.skip)} to ${fmt(m, p.noskip)}`).join("; ")}. The ranges ${S.overlap ? "overlap" : "don't overlap"}.`;
}

// ------------------------------------------------------------------------------------------ the plot's labels
/** Everything the plot draws, in pixels, for a measure and a chosen seed at a given size: the scale, the
 *  band between (or over) the ranges, the brackets, the doubling mark where it fits, the lines and their
 *  seed labels (with a leader where a label had to move), and the words. The view draws only this. */
export function plotScene(data, m, seed, W, H) {
  const Mm = MEASURES[m], top = 52, bottom = 16, axis = 50, inner = H - top - bottom;
  const Y = (v) => top + (1 - yOf(m, v)) * inner;
  const xL = axis + (W - axis) * 0.2, xR = axis + (W - axis) * 0.66;
  const P = pairs(data, m), S = summary(data, m), p = P.find((q) => q.seed === seed);
  const ticks = Mm.ticks.map((v) => ({ v, y: Y(v), label: fmt(m, v).replace(/0+$/, "").replace(/\.$/, "") }));
  const lo = Math.min(S.skip[1], S.noskip[1]), hi = Math.max(S.skip[0], S.noskip[0]);
  const band = { kind: S.overlap ? "overlap" : "gap", x0: axis, x1: W - 4, y0: Math.min(Y(lo), Y(hi)), y1: Math.max(Y(lo), Y(hi)), text: S.overlap ? ["ranges", "overlap"] : ["gap", dec(S.gap, Mm.lower ? 5 : 4)] };
  const brackets = { skip: { x: xL - 14, y0: Y(S.skip[0]), y1: Y(S.skip[1]), side: 1 }, noskip: { x: xR + 14, y0: Y(S.noskip[0]), y1: Y(S.noskip[1]), side: -1 } };
  let twice = null;
  if (Mm.lower) twice = yOf(m, 2 * p.skip) <= 1 ? { y: Y(2 * p.skip), x0: xR - 26, x1: xR + 8, label: "×2" } : { off: true, x: W - 4, y: H - 4, label: "×2 is above this scale" };
  const ly = labelYs(data, m, 14 / inner);
  const lines = P.map((q, i) => {
    const y1 = Y(q.noskip), lab = top + (1 - ly[i]) * inner;
    return { seed: q.seed, on: q.seed === seed, x0: xL, y0: Y(q.skip), x1: xR, y1, lx: xR + 34, ly: lab, leader: Math.abs(lab - y1) > 2 };
  });
  return { W, H, top, axis, xL, xR, ticks, band, brackets, twice, lines,
    axisTitle: { x: 0, y: 14, text: `${Mm.label}${Mm.log ? ", log scale" : ""}` },
    heads: [{ x: xL, y: 38, text: COLUMNS.skip }, { x: xR, y: 38, text: COLUMNS.noskip }], aria: plotSay(data, m) };
}
/** Whether the tour holds: while a pointer or the keyboard focus is on the plate, unless the reader has
 *  just pressed Play and not moved on to anything else. */
export const heldBy = (h) => (h.pointer || h.focus) && !h.play;
/** Seed labels at the right ends, moved apart where they would collide: each label's y (0 to 1). */
export function labelYs(data, m, minGap) {
  const P = pairs(data, m).map((p, i) => ({ i, y: yOf(m, p.noskip) })).sort((a, b) => a.y - b.y);
  for (let k = 1; k < P.length; k++) if (P[k].y - P[k - 1].y < minGap) P[k].y = P[k - 1].y + minGap;
  const over = P[P.length - 1].y - 1;
  if (over > 0) for (const p of P) p.y -= over;
  const out = [];
  for (const p of P) out[p.i] = p.y;
  return out;
}

// ------------------------------------------------------------------------------------------ the tour
export const TOUR = { hold: 4.4 };
export const tourSeed = (data, t) => data.seeds[Math.floor(Math.max(0, t) / TOUR.hold) % data.seeds.length].seed;

// ------------------------------------------------------------------------------------------ colors
export function luminance(hex) {
  const v = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
}
export function contrast(a, b) {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}
