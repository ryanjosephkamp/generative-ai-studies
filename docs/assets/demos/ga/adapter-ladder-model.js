// The model behind Chapter X's live figures "The scale sweeps, seed by seed" (adapter-ladder) and its
// 4A slice (adapter-ladder-4a): the live version of the paper's Fig. 3. The IP-Adapter scale runs as
// a tint ladder from 0.0 to 1.0 in tenths, with a rung for every scale a sweep ran and an empty slot
// for every scale it did not. At each rung, each seed's measured change (from its own output at 1.0,
// or from the scale before) and its color-histogram overlap with the reference, as the study's measure
// files store them, and the seed mean the paper plots. This module shapes the data, rounds as the
// paper does (and no further than the files' stored places allow), and writes every sentence the
// figure shows, as functions of numbers. Pure functions, no DOM: adapter-ladder.js draws them, and
// tools/ga/adapter-ladder.check.mjs holds them to the study's files and the paper.

export const MINUS = "−";
/** The ladder's rungs: every tenth from 0.0 to 1.0, whether or not a sweep ran it. */
export const GRID = Array.from({ length: 11 }, (_, i) => i / 10);
/** The axes: change on the 0 to 255 scale (the largest measured is under 70), overlap from 0 to 1. */
export const CHANGE_MAX = 80;
export const OVERLAP_MAX = 1;
/** The measures the upper panel can show. */
export const TOPS = ["top", "prev"];
/** How far a stored value can be from the value measured: half a unit in its last stored place. */
export const HALF = { change: 0.005, overlap: 0.00005 };

// ---- numbers as the paper prints them ------------------------------------------------------------------

/** x rounded half up to n places, as paper/make_numbers.py's dec() does (after rounding to 10 places). */
export function dec(x, places) {
  const neg = x < 0;
  const [ip, fp] = Math.abs(x).toFixed(10).split(".");
  const unit = 10n ** BigInt(10 - places);
  const all = BigInt(ip + fp);
  let q = all / unit;
  if ((all % unit) * 2n >= unit) q += 1n;
  const str = q.toString().padStart(places + 1, "0");
  const out = places ? `${str.slice(0, -places)}.${str.slice(-places)}` : str;
  return q === 0n ? out : (neg ? MINUS : "") + out;
}
/**
 * make_numbers.py's safe(): x at n places, or null when a value within half a stored unit of x
 * would print differently (the file does not keep the digits that would settle it).
 */
export function settled(x, n, half) {
  if (x === 0) return dec(0, n);
  const a = dec(Math.max(x - half, 0), n), b = dec(x, n), c = dec(x + half, n);
  return a === b && b === c ? b : null;
}
/** A single stored value (make_numbers.py's s_): n places, or as stored where n places are not settled. */
export const single = (x, n, half, stored) => settled(x, n, half) ?? dec(x, stored);
/** A mean of stored values (make_numbers.py's m_): n places, or one fewer where n are not settled. */
export const meanText = (x, n, half) => settled(x, n, half) ?? settled(x, n - 1, half);
/** How the figure prints each measure: change at one place, overlap at two, as the paper does. */
export const fmtChange = (x, stored) => single(x, 1, HALF.change, stored);
export const fmtOverlap = (x, stored) => single(x, 2, HALF.overlap, stored);
export const fmtMeanChange = (x) => meanText(x, 1, HALF.change);
export const fmtMeanOverlap = (x) => meanText(x, 2, HALF.overlap);
export const scaleText = (s) => s.toFixed(1);
const list = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs.at(-1)}`);

// ---- the data, shaped ----------------------------------------------------------------------------------

export const sweepOf = (data, id) => data.sweeps.find((s) => s.id === id) || data.sweeps[0];
/** The index of a scale in the sweep's own list, or -1 where the sweep did not run it. */
export const indexOf = (sw, s) => sw.scales.findIndex((x) => Math.abs(x - s) < 1e-9);
/** The ladder: every tenth, each a rung the sweep ran or an empty slot. */
export const rungs = (sw) => GRID.map((s) => ({ scale: s, i: indexOf(sw, s), run: indexOf(sw, s) >= 0 }));
/** The run scale nearest a position on the ladder (the reader's finger snaps to measured points only). */
export function snap(sw, s) {
  let best = 0;
  sw.scales.forEach((x, i) => { if (Math.abs(x - s) < Math.abs(sw.scales[best] - s)) best = i; });
  return best;
}
/** The seeds' measured values at one run scale. */
export function at(sw, i) {
  return sw.seeds.map((seed) => ({ seed, top: sw.top[seed][i], prev: sw.prev[seed][i], hist: sw.hist[seed][i] }));
}
/** The seed mean of a measure at one run scale, computed here (null where no seed has the measure). */
export function meanAt(sw, key, i) {
  const xs = sw.seeds.map((s) => sw[key][s][i]).filter((x) => x !== null);
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}
export const means = (sw, key) => sw.scales.map((_, i) => meanAt(sw, key, i));
/** The seeds' marks: a circle, a square, and a triangle, in seed order. */
export const MARKS = ["circle", "square", "triangle"];
export const markOf = (sw, seed) => MARKS[sw.seeds.indexOf(seed)];
/** The scale before a run scale, in the sweep's own steps. */
export const before = (sw, i) => (i > 0 ? sw.scales[i - 1] : null);

/** The plate's own reading: rung by rung up the ladder, then the other measure, then the next sweep. */
export function nextState(data, st) {
  const sw = sweepOf(data, st.sweep);
  if (st.i < sw.scales.length - 1) return { ...st, i: st.i + 1 };
  if (st.top === "top") return { ...st, top: "prev", i: 0 };
  const k = data.sweeps.findIndex((s) => s.id === sw.id);
  return { sweep: data.sweeps[(k + 1) % data.sweeps.length].id, top: "top", i: 0 };
}

// ---- words ------------------------------------------------------------------------------------------------

export const topName = (key) => (key === "top" ? "change from the same seed's 1.0 output" : "change from the scale before");
export function sweepTitle(sw) {
  const prompt = sw.prompt ? `the prompt “${sw.prompt}”` : "an empty prompt";
  return `${sw.label}: ${sw.ref} as reference, ${prompt}, ${sw.seeds.length} seeds (${list(sw.seeds.map(String))})`;
}
const range = (xs, f) => {
  const lo = Math.min(...xs), hi = Math.max(...xs);
  return f(lo) === f(hi) ? f(lo) : `${f(lo)} to ${f(hi)}`;
};

/** The sentence about the chosen rung. */
export function sayRung(data, sw, i, top) {
  const s = scaleText(sw.scales[i]), n = sw.seeds.length;
  const stored = data.stored;
  const xs = at(sw, i);
  const hs = xs.map((x) => x.hist);
  const hPart = `their color histograms overlap ${sw.ref}'s by ${range(hs, (v) => fmtOverlap(v, stored.overlap))} (mean ${fmtMeanOverlap(meanAt(sw, "hist", i))})`;
  if (top === "prev") {
    if (i === 0) return `Scale ${s} is where the sweep starts, so there is no scale before it. At ${s}, the outputs' color histograms overlap ${sw.ref}'s by ${range(hs, (v) => fmtOverlap(v, stored.overlap))} (mean ${fmtMeanOverlap(meanAt(sw, "hist", i))}).`;
    const ps = xs.map((x) => x.prev);
    return `From ${scaleText(before(sw, i))} to ${s}, the ${n} seeds' outputs changed by ${range(ps, (v) => fmtChange(v, stored.change))} levels (mean ${fmtMeanChange(meanAt(sw, "prev", i))}), and at ${s}, ${hPart}.`;
  }
  if (i === sw.scales.length - 1) return `At ${s}, each output is its own seed's 1.0 output, so the change is 0 by definition; ${hPart}.`;
  const ts = xs.map((x) => x.top);
  return `At scale ${s}, the ${n} seeds' outputs differ from their own 1.0 outputs by ${range(ts, (v) => fmtChange(v, stored.change))} levels (mean ${fmtMeanChange(meanAt(sw, "top", i))}), and ${hPart}.`;
}

/** The sentence about the whole sweep, for the measure shown above the ladder. */
export function saySweep(data, sw, top) {
  const stored = data.stored;
  if (top === "top") {
    const t = means(sw, "top"), h = means(sw, "hist");
    return `Over the sweep, the seed mean of the change from 1.0 falls from ${fmtMeanChange(t[0])} at ${scaleText(sw.scales[0])} to 0 at 1.0, and the mean overlap moves from ${fmtMeanOverlap(h[0])} to ${fmtMeanOverlap(h.at(-1))}.`;
  }
  // each seed's own range of steps, smallest to largest
  const parts = sw.seeds.map((seed) => {
    const vs = sw.prev[seed].filter((v) => v !== null);
    return `seed ${seed}'s from ${fmtChange(Math.min(...vs), stored.change)} to ${fmtChange(Math.max(...vs), stored.change)} levels`;
  });
  return `Each seed's steps between neighboring scales run as follows: ${list(parts)}.`;
}

/** The readout's rows: each seed, then the mean (the paper's point). */
export function readout(data, sw, i) {
  const stored = data.stored;
  const rowsOut = at(sw, i).map((x) => ({
    label: `seed ${x.seed}`, mark: markOf(sw, x.seed),
    top: fmtChange(x.top, stored.change), prev: x.prev === null ? "none" : fmtChange(x.prev, stored.change), hist: fmtOverlap(x.hist, stored.overlap),
  }));
  const p = meanAt(sw, "prev", i);
  rowsOut.push({ label: `mean of ${sw.seeds.length}`, mark: "mean", top: fmtMeanChange(meanAt(sw, "top", i)), prev: p === null ? "none" : fmtMeanChange(p), hist: fmtMeanOverlap(meanAt(sw, "hist", i)) });
  return rowsOut;
}

/** The ladder's spoken value: short. */
export const sayValue = (sw, i) => `Scale ${scaleText(sw.scales[i])}`;

/** The axes' titles, and which of them are the paper's Fig. 3. */
export const axisTop = (top) => (top === "top"
  ? "Change from the same seed's output at 1.0: each seed's stored value, and a bar at the mean recomputed from them (the measure of the paper's Fig. 3, top)"
  : "Change from the scale before: each seed's stored value and their mean, a separate comparison that the paper's Fig. 3 does not plot");
export const axisBottom = (sw) => `Color-histogram overlap with ${sw.ref}, drawn upward from 0 at the foot of the panel as in the paper's Fig. 3 (bottom), so more overlap is higher: each seed's stored value, and a bar at the mean recomputed from them`;
/** The scales a sweep skipped, in words. */
export function notRunText(sw) {
  const skipped = GRID.filter((g) => indexOf(sw, g) < 0).map(scaleText);
  return skipped.length ? `${sw.label} did not run ${list(skipped)}; those slots are hatched and hold nothing.` : `${sw.label} ran every tenth from 0.0 to 1.0.`;
}
/** One short announcement for a discrete change. */
export function announce(data, sw, i, top) {
  const s = scaleText(sw.scales[i]), h = fmtMeanOverlap(meanAt(sw, "hist", i));
  if (top === "prev") {
    if (i === 0) return `Scale ${s}: no scale before it; overlap, mean ${h}.`;
    return `Scale ${s}: change from ${scaleText(before(sw, i))}, mean ${fmtMeanChange(meanAt(sw, "prev", i))} levels; overlap, mean ${h}.`;
  }
  return `Scale ${s}: change from 1.0, mean ${fmtMeanChange(meanAt(sw, "top", i))} levels; overlap, mean ${h}.`;
}

/** The fixed words the view prints (markup for the key's samples and the code name is the view's own). */
export function words(data) {
  return {
    unit: `Change: mean absolute difference of RGB values, 0 to 255, at 256 by 256 pixels. Overlap: of the 8 by 8 by 8 color histograms, 1 for identical color distributions (it ignores where the colors are).`,
    notes: `Every mark is one seed's measured value at a scale the sweep ran, as <code>hw13_experiments/measures/</code> stores it (changes to two places, overlaps to four). The bar across a rung is the seed mean, computed here: for the change from 1.0 and for the overlap, it is the point the paper's Fig. 3 plots (the paper's plot file rounds it to four places, so a few points there differ from the exact mean in the fourth place). The change per step is a separate comparison of the same outputs, each against the same seed's output at the scale before, which Fig. 3 does not plot. Hatched slots are scales a sweep did not run: nothing is drawn there, and the finger skips them. The ladder's tint is the scale itself, not a measurement. Values print at the paper's places (one for a change, two for an overlap). Where the stored digits cannot settle the rounding at those places, a single value prints as stored, and a seed mean prints at one place fewer, so a mean change can print as a whole number.`,
  };
}

/**
 * The figure's frame for a width: the upper panel, the ladder, the row of scale figures under it, the
 * lower panel, and the columns. Both panels read upward, as the paper's Fig. 3 does: the change stands
 * on the ladder's top edge, and the overlap stands on the lower panel's own foot, 0 at the bottom and 1
 * at the top. The scale figures sit on the stock under the rungs, never on the tints, so each keeps its
 * contrast in both printings (RUNG_INK).
 */
export const LABEL_ROW = 14;
export function ladderScale(W, phone) {
  const L = phone ? 30 : 36, R = W - 6, colW = (R - L) / GRID.length;
  const y0 = 10, Ht = phone ? 140 : 160, ladH = phone ? 26 : 30, Hb = phone ? 118 : 136;
  const y1 = y0 + Ht, lad0 = y1 + 7, lad1 = lad0 + ladH, labY = lad1 + 11, y2 = lad1 + LABEL_ROW + 6, y3 = y2 + Hb;
  return {
    W, phone, L, R, colW, y0, y1, lad0, lad1, labY, y2, y3, H: y3 + 8,
    cx: (k) => L + (k + 0.5) * colW,
    yTop: (v) => y1 - (v / CHANGE_MAX) * Ht,
    yBot: (v) => y3 - (v / OVERLAP_MAX) * Hb,
    r: phone ? 3.1 : 4,
  };
}
/** The scale figures under the rungs: a run scale in ink, a skipped one in the third ink, both on the plate's stock. */
export const RUNG_INK = { run: "--ink", none: "--ink-3" };
export const unavailable = "The data for this figure did not load, so it shows nothing.";
/** Is the data whole enough to draw? Every sweep has seeds, scales, and every seed's values at every scale. */
export function valid(data) {
  if (!(data && Array.isArray(data.sweeps) && data.sweeps.length && data.stored)) return false;
  return data.sweeps.every((sw) => sw && sw.id && Array.isArray(sw.seeds) && sw.seeds.length && Array.isArray(sw.scales) && sw.scales.length
    && sw.seeds.every((seed) => ["top", "prev", "hist"].every((k) => sw[k] && Array.isArray(sw[k][seed]) && sw[k][seed].length === sw.scales.length)));
}
