// The model behind Chapter XI's live plate "Where held-out and training loss part". For each text, the
// 10,000-step run was scored at 12 steps in each of three seeds (hw10_rerun/analysis/tables/curves.csv).
// At each scoring step, the plate sets the space between the training loss and the held-out loss as a
// slug of leading: its foot at the training loss, its head at the held-out loss, and a hairline inside
// for every half nat between them. This module computes the seed means, the gaps, the changes from one
// scoring step to the next, the lowest held-out loss, the scales and the places of the slugs, and every
// sentence the plate shows, as functions of numbers. Pure functions, no DOM: gpt-gap-leading.js draws
// them, and tools/ga/gpt-gap-leading.check.mjs holds them to the study's curves and the paper.

export const MINUS = "−";
/** One hairline inside a slug for each half nat of gap. */
export const RULE = 0.5;
/** Room kept clear at the top of each panel, in pixels. */
export const HEADROOM = 12;

// ---- numbers as the paper prints them -------------------------------------------------------------

/** x rounded half up to a number of decimals, after rounding to 10 places (paper/make_numbers.py's dec). */
export function halfUp(x, places) {
  const neg = x < 0;
  const [ip, fp] = Math.abs(x).toFixed(10).split(".");
  const unit = 10n ** BigInt(10 - places);
  const all = BigInt(ip + fp);
  let q = all / unit;
  if ((all % unit) * 2n >= unit) q += 1n;
  const str = q.toString().padStart(places + 1, "0");
  const out = places ? `${str.slice(0, -places)}.${str.slice(-places)}` : str;
  return (neg && /[1-9]/.test(out) ? MINUS : "") + out;
}
export const f3 = (x) => halfUp(x, 3);
export const n0 = (x) => x.toLocaleString("en-US");
/** Passes over the training part, to one decimal, as the chapter prints them. */
export const pass1 = (x) => halfUp(x, 1);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
export const isMean = (seed) => seed === "mean";
export const textOf = (data, id) => data.texts.find((t) => t.id === id);

// ---- the points -----------------------------------------------------------------------------------

/** A scoring step of a text, in the view: the seed means, or one seed's own losses. */
export function point(data, text, i, seed) {
  const p = textOf(data, text).points[i];
  const held = isMean(seed) ? mean(p.heldout) : p.heldout[seed];
  const train = isMean(seed) ? mean(p.train) : p.train[seed];
  return { i, step: p.step, passes: p.passes, held, train, gap: held - train, seedsHeld: p.heldout.slice(), seedsTrain: p.train.slice() };
}
export const points = (data, text, seed) => textOf(data, text).points.map((_, i) => point(data, text, i, seed));
/** The scoring step where held-out loss is lowest in the view (the earliest, on a tie). */
export function lowest(data, text, seed) {
  const ps = points(data, text, seed);
  return ps.reduce((a, b) => (b.held < a.held ? b : a));
}
/** The hairlines inside a slug: one at every half nat above the training loss, below the held-out loss. */
export function rules(train, held) {
  const out = [];
  for (let k = 1; train + k * RULE < held - 1e-12; k++) out.push(train + k * RULE);
  return out;
}

// ---- the page: panels, scales, and slugs -------------------------------------------------------------

/** A text's loss scale: every seed's held-out and training loss at every step, with a margin. */
export function yScale(data, text) {
  let lo = Infinity, hi = -Infinity;
  for (const p of textOf(data, text).points) for (const x of [...p.heldout, ...p.train]) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  const pad = 0.06 * (hi - lo);
  const min = Math.floor((lo - pad) * 2) / 2, max = Math.ceil((hi + pad) * 2) / 2;
  const step = max - min > 6 ? 2 : max - min > 2.5 ? 1 : 0.5;
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(+v.toFixed(2));
  return { min, max, ticks };
}
/** The shared passes scale, logarithmic, over every text's scoring steps. */
export function xScale(data) {
  const all = data.texts.flatMap((t) => t.points.map((p) => p.passes));
  const lo = Math.log10(Math.min(...all)), hi = Math.log10(Math.max(...all));
  const pad = 0.03 * (hi - lo);
  return { lo: lo - pad, hi: hi + pad };
}

/** The plate's geometry at a width (CSS pixels): three panels, one per text, over one passes axis. */
export function geometry(data, width) {
  const small = width < 520;
  const left = small ? 30 : 44, right = small ? 8 : 18;
  const title = small ? 22 : 24, ph = small ? 98 : 122, gap = small ? 12 : 16, axis = small ? 36 : 40;
  const xs = xScale(data);
  // the slug's width, and its seed ticks', from the closest two scoring steps at this width; the
  // ticks are left out where the last steps crowd
  const logs = data.texts.flatMap((t) => t.points.slice(1).map((p, i) => Math.log10(p.passes) - Math.log10(t.points[i].passes)));
  const room = ((width - left - right) / (xs.hi - xs.lo)) * Math.min(...logs);
  const sw = Math.max(4, Math.min(12, Math.floor(room * 0.62))), spare = Math.floor(room - sw - 1.5);
  const tick = spare >= 2 ? Math.min(4, spare) : 0;
  const panels = data.texts.map((t, k) => ({ id: t.id, top: k * (title + ph + gap), y0: k * (title + ph + gap) + title, h: ph }));
  const height = panels.at(-1).y0 + ph + axis;
  const x = (passes) => left + ((Math.log10(passes) - xs.lo) / (xs.hi - xs.lo)) * (width - left - right);
  return { width, height, small, left, right, title, ph, gap, axis, sw, tick, panels, x, xs };
}
/** The y of a loss in a text's panel. */
export function yOf(G, data, text, loss) {
  // the top 12 px of a panel stay clear for the mark of the lowest point and the figures
  const p = G.panels.find((q) => q.id === text), s = yScale(data, text);
  return p.y0 + p.h - ((loss - s.min) / (s.max - s.min)) * (p.h - HEADROOM);
}

// ---- the sentences ----------------------------------------------------------------------------------

const moved = (d, up, down) => (f3(Math.abs(d)) === "0.000" ? "changed by less than 0.001" : d > 0 ? `${up} ${f3(d)}` : `${down} ${f3(-d)}`);
const who = (seed) => (isMean(seed) ? "seed means" : `seed ${seed}`);

/** The line that keeps the rule in view. */
export function sayView(data, seed) {
  return `Each text has its own loss scale (nats per token, ${isMean(seed) ? "the means of three seeds" : `seed ${seed}'s own run`}): losses are compared within a text, never across texts. The passes axis is shared.`;
}

/** One scoring step of one text. */
export function sayStep(data, text, seed, i) {
  const t = textOf(data, text), p = point(data, text, i, seed);
  let s = `At ${n0(p.step)} steps (${pass1(p.passes)} passes over its training part), ${t.phrase} has a held-out loss of ${f3(p.held)} and a training loss of ${f3(p.train)}, a gap of ${f3(p.gap)} (${who(seed)}).`;
  if (i > 0) {
    const q = point(data, text, i - 1, seed), dg = p.gap - q.gap;
    s += ` Since ${n0(q.step)} steps, held-out loss ${moved(p.held - q.held, "rose", "fell")} and training loss ${moved(p.train - q.train, "rose", "fell")}, so the gap ${f3(Math.abs(dg)) === "0.000" ? "held within 0.001" : dg > 0 ? `grew ${f3(dg)}` : `narrowed ${f3(-dg)}`}.`;
  }
  return s;
}

/** Where a text's lowest recorded held-out loss is, and the gap there and at the last step. */
export function sayText(data, text, seed) {
  const t = textOf(data, text), lo = lowest(data, text, seed), ps = points(data, text, seed), last = ps.at(-1);
  if (lo.i === ps.length - 1) return `On ${t.phrase}, the lowest recorded held-out loss is at the last scoring step, ${n0(last.step)} steps (${pass1(last.passes)} passes), where the gap is ${f3(last.gap)} (${who(seed)}).`;
  const later = ps.length - 1 - lo.i, rises = ps.slice(lo.i + 1).filter((p, k) => p.held > ps[lo.i + k].held).length;
  const after = later === 1 ? (rises ? "it rises at the only later scoring step" : "it does not rise at the only later scoring step") : `it rises at ${rises} of the ${later} later scoring steps`;
  return `On ${t.phrase}, the lowest recorded held-out loss is at ${n0(lo.step)} steps (${pass1(lo.passes)} passes), where the gap is ${f3(lo.gap)}; after that, ${after}, and at ${n0(last.step)} steps (${pass1(last.passes)} passes), the gap is ${f3(last.gap)} (${who(seed)}).`;
}

// ---- the words around the panels, as the plate mounts them ------------------------------------------

/** The scoring step as the slider and its readout give it. */
export const stepText = (data, i) => `${n0(data.steps[i])} steps`;
/** The key's three entries. */
export const KEY = ["one scoring step: held-out loss at the head, training loss at the foot", "a hairline for each half nat between them", "the lowest recorded held-out loss"];
/** Each panel's note beside the text's name, and the axis's label. */
export const panelNote = (G) => (G.small ? "its own scale" : "its own loss scale, nats per token");
export const AXIS = "passes over the training part (log scale)";
/** The slip's table: one line per text at a scoring step. */
export function slipRows(data, seed, i) {
  return data.texts.map((t) => { const p = point(data, t.id, i, seed); return { id: t.id, title: t.title, passes: pass1(p.passes), held: f3(p.held), train: f3(p.train), gap: f3(p.gap) }; });
}
/** A list with the Oxford comma: "a, b, and c". */
const andList = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs.at(-1)}`);
/** The notes under the plate: how each number on it was measured. */
export function notes(data) {
  const pct = halfUp(100 * data.heldout_fraction, 0), T = data.baseline.block_size, B = data.baseline.batch_size;
  const scored = data.texts.map((t) => `${n0(t.heldout_scored)} of ${n0(t.heldout_part)} on ${t.phrase}`);
  const trainScored = [...new Set(data.texts.map((t) => t.train_scored))].length === 1 ? n0(data.texts[0].train_scored) : null;
  const trainNote = trainScored ? `${trainScored} tokens` : andList(data.texts.map((t) => `${n0(t.train_scored)} tokens on ${t.phrase}`));
  return `These are the rerun's ${n0(data.steps.at(-1))}-step runs, one per text and seed, scored at ${data.steps.length} steps; with a constant learning rate and the same batches, a shorter run is exactly the start of this one. Held-out loss is the native score: the held-out part, the last ${pct}% of a text's tokens, is tiled with whole ${T}-token windows, so the tokens scored are ${andList(scored)}. Training loss is scored the same way on parts of the first ${100 - Number(pct)}%: ${trainNote}. Passes over the training part are the tokens seen (${B} windows of ${T} tokens a step) divided by the training part's length (${andList(data.texts.map((t) => `${n0(t.train_part)} tokens on ${t.phrase}`))}). Only the measured steps are drawn: nothing is drawn between them. Each value is rounded on its own, so a gap can differ in its last digit from the difference of the two rounded losses beside it.`;
}

/** One short sentence for a screen reader, after each step the reader moves to. */
export function announceStep(data, seed, i) {
  const gaps = data.texts.map((t) => `${f3(point(data, t.id, i, seed).gap)} on ${t.phrase}`);
  return `${n0(data.steps[i])} steps, ${who(seed)}: a gap of ${gaps.slice(0, -1).join(", ")}, and ${gaps.at(-1)}.`;
}
