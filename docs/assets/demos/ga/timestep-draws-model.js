// The timestep-draws plate's model (chapter IV): no DOM, importable by Node. It holds the six evaluations'
// recorded draws (a timestep and an image loss each), counts how many of each evaluation's draws fell below
// a timestep, recomputes from the 6,000 draws what the study printed about them, lays out the timestep axis
// (with the first 100 timesteps drawn wider), and writes every sentence the plate shows from those numbers.

export const KIND = "timestep-draws";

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
/** A sum that does not depend on the order of its terms (Neumaier). */
export function fsum(xs) {
  let s = 0, c = 0;
  for (const x of xs) { const t = s + x; c += Math.abs(s) >= Math.abs(x) ? (s - t) + x : (x - t) + s; s = t; }
  return s + c;
}
export const mean = (xs) => fsum(xs) / xs.length;
export function variance(xs) { const m = mean(xs); return fsum(xs.map((x) => (x - m) ** 2)) / (xs.length - 1); }
const comma = (n) => n.toLocaleString("en-US");
const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
export const word = (n) => WORDS[n] ?? comma(n);
export const fmtLoss = (v) => dec(v, 6);
export function fmtPct(p) { const s = dec(p, 1); return s.startsWith("−") ? `${s}%` : s === "0.0" ? "0.0%" : `+${s}%`; }

// ------------------------------------------------------------------------------------------ the draws
/** Every draw of every evaluation: { seed, t, loss }. */
export const draws = (data) => data.seeds.flatMap((s) => s.t.map((t, i) => ({ seed: s.seed, t, loss: s.loss[i] })));
/** Whether the data file has what the plate needs. */
export const usable = (data) => !!data && Array.isArray(data.seeds) && data.seeds.length > 1 && data.seeds.every((s) => Array.isArray(s.t) && s.t.length > 0) && Array.isArray(data.edges) && !!data.study;
/** The six evaluations' reported losses, their mean, and each one's percentage above or below that mean,
 *  100 × (loss − mean) / mean. */
export function evaluations(data) {
  const m = mean(data.seeds.map((s) => s.reported));
  return data.seeds.map((s) => ({ seed: s.seed, reported: s.reported, p: (100 * (s.reported - m)) / m, n: s.t.length, mean: m }));
}
/** The evaluations from the lowest loss to the highest: the order of the plate's rows. */
export const byLoss = (data) => [...evaluations(data)].sort((a, b) => a.reported - b.reported || a.seed - b.seed);
/** How many of an evaluation's draws fell below timestep `cut`. */
export const countBelow = (data, seed, cut) => data.seeds.find((s) => s.seed === seed).t.filter((t) => t < cut).length;
/** The spread the study estimates instead of random timesteps: the same number of draws from each
 *  10-step bin (ten each, for 1,000 draws over 1,000 timesteps), at random within the bin. */
export const STRATUM = 10;
export const perBin = (data) => (data.seeds[0].t.length * STRATUM) / data.timesteps;
/** How many draws that spread puts below `cut`; exact only where `cut` falls on a bin edge. */
export function evenBelow(data, cut) {
  if (cut % STRATUM) throw new Error(`${cut} is not on a ${STRATUM}-step bin edge`);
  return (cut / STRATUM) * perBin(data);
}
/** The cutoffs the reader can pick: the study's bin edges up to 100 that are also 10-step bin edges, so
 *  the spread's count below each is exact. */
export const cutoffs = (data) => data.edges.filter((e) => e > 0 && e <= 100 && e % STRATUM === 0);
/** The mean loss of every draw (all six evaluations) below a timestep, and how many there were. */
export function regionBelow(data, cut) {
  const xs = draws(data).filter((d) => d.t < cut).map((d) => d.loss);
  return { n: xs.length, mean: mean(xs) };
}

// ------------------------------------------------------------------------------------------ the study's numbers, recomputed
/** The study's bins (eval_noise.py's edges): draws, mean loss, and SD of each, from the 6,000 draws. */
export function bins(data) {
  const all = draws(data), e = data.edges;
  return e.slice(0, -1).map((lo, i) => {
    const xs = all.filter((d) => d.t >= lo && d.t < e[i + 1]).map((d) => d.loss);
    return { lo, hi: e[i + 1] - 1, draws: xs.length, mean: mean(xs), sd: Math.sqrt(variance(xs)) };
  });
}
/** One evaluation's SD by the formula for independent random draws: the per-image SD over the root of
 *  the draws per evaluation (as eval_noise.py computes it). */
export function formula(data) {
  const xs = draws(data).map((d) => d.loss), n = data.seeds[0].t.length, sd = Math.sqrt(variance(xs)) / Math.sqrt(n);
  return { sd, rel: (sd / mean(xs)) * 100 };
}
/** One evaluation's SD with the timesteps spread evenly, as eval_noise.py estimates it: the root of the
 *  mean within-bin variance of the per-image loss (10-step bins) over the draws per evaluation. */
export function even(data) {
  const all = draws(data), byBin = new Map();
  for (const d of all) { const k = Math.floor(d.t / 10); if (!byBin.has(k)) byBin.set(k, []); byBin.get(k).push(d.loss); }
  const within = [...byBin.values()].filter((xs) => xs.length > 1).map(variance);
  const n = data.seeds[0].t.length, sd = Math.sqrt(mean(within) / n);
  return { sd, rel: (sd / mean(all.map((d) => d.loss))) * 100 };
}
/** The 10-step bins the estimate averages over (those with more than one recorded draw), and how many
 *  recorded draws each holds: the estimate weights every bin's variance equally, whatever its count. */
export function strata(data) {
  const byBin = new Map();
  for (const d of draws(data)) { const k = Math.floor(d.t / STRATUM); byBin.set(k, (byBin.get(k) || 0) + 1); }
  const keys = [...byBin.keys()].filter((k) => byBin.get(k) > 1).sort((a, b) => a - b);
  return { n: keys.length, counts: keys.map((k) => byBin.get(k)) };
}
/** The share of the per-image variance that lies between 10-step bins (a one-way decomposition). */
export function betweenPct(data) {
  const all = draws(data), m = mean(all.map((d) => d.loss)), byBin = new Map();
  for (const d of all) { const k = Math.floor(d.t / 10); if (!byBin.has(k)) byBin.set(k, []); byBin.get(k).push(d.loss); }
  const ssb = fsum([...byBin.values()].map((xs) => xs.length * (mean(xs) - m) ** 2));
  return (100 * ssb) / fsum(all.map((d) => (d.loss - m) ** 2));
}

// ------------------------------------------------------------------------------------------ the axes
/** The timestep axis: timesteps 0 to 99 take the left LEFT of the width, a gap marks the break, and 100
 *  to the last timestep share the rest. Returns where timestep t's column starts and ends (0 to 1). */
export const AXIS = { split: 100, left: 0.4, gap: 0.035 };
export function tSpan(data, t) {
  const T = data.timesteps, { split, left, gap } = AXIS;
  if (t < split) return [(left * t) / split, (left * (t + 1)) / split];
  const w = (1 - left - gap) / (T - split);
  return [left + gap + (t - split) * w, left + gap + (t - split + 1) * w];
}
export const tX = (data, t) => { const [a, b] = tSpan(data, t); return (a + b) / 2; };
/** How many times wider one of the first 100 timesteps is drawn than one of the rest. */
export const stretch = (data) => (AXIS.left / AXIS.split) / ((1 - AXIS.left - AXIS.gap) / (data.timesteps - AXIS.split));
/** The loss axis: log scale, in powers of ten. */
export const LOSS = { lo: -3.5, hi: 0 };
export const yOf = (v) => (Math.log10(v) - LOSS.lo) / (LOSS.hi - LOSS.lo);
export const lossTicks = () => [0.001, 0.01, 0.1, 1].map((v) => ({ v, y: yOf(v), label: String(v) }));
/** The timestep labels: a full set on a wide chart, a sparser one that fits a phone's width. */
export const tTicks = (data, narrow) => (narrow ? [0, 50, 100, 500, data.timesteps - 1] : [0, 25, 50, 100, 300, 500, 700, data.timesteps - 1]).map((t) => ({ t, x: tX(data, t), label: comma(t) }));
/** Where a mark for timestep t may be drawn, in pixels on a chart W wide: at most `size` wide, and
 *  never outside t's own column, so no mark crosses into a neighbor or past a cutoff. `u` (0 to 1)
 *  places it within the column. */
export function markSpan(data, t, W, size, u = 0.5) {
  const [a, b] = tSpan(data, t), x0 = a * W, x1 = b * W, w = Math.min(size, x1 - x0);
  return [x0 + (x1 - x0 - w) * u, w];
}
/** Where the counting region below a cutoff ends: the right edge of timestep cut − 1. */
export const cutX = (data, cut) => tSpan(data, cut - 1)[1];
/** Whether the tour holds: while a pointer or the keyboard focus is on the plate, unless the reader has
 *  just pressed Play and not moved on to anything else. */
export const heldBy = (h) => (h.pointer || h.focus) && !h.play;

// ------------------------------------------------------------------------------------------ the words
/** The plate's fixed labels, from the data. */
export function text(data) {
  const n = data.seeds[0].t.length, all = data.seeds.length * n, pb = perBin(data), r = data.reuse;
  const uses = Object.keys(r.uses).map(Number).sort((a, b) => a - b);
  const first = data.study.bins[0], last = data.study.bins[data.study.bins.length - 1];
  const sixMean = mean(data.seeds.map((q) => q.reported)), imgMean = mean(draws(data).map((d) => d.loss)), B = strata(data);
  return {
    cuts: "Count the draws below timestep",
    scatterHead: `What one draw costs: ${comma(all)} losses from repeated draws of ${r.images} stand-in images, by timestep`,
    steps: `Steps: the study's bin means, from ${first.mean} at timesteps ${first.lo}–${first.hi} to ${last.mean} at ${last.lo}–${last.hi}.`,
    lossAxis: "loss, log scale",
    stretch: `first 100, drawn ${dec(stretch(data), 1)}× wider`,
    rowsHead: `Where each evaluation's ${comma(n)} timesteps fell, from the lowest loss to the highest`,
    evenName: `${cap(word(pb))} from each bin`,
    evenNote: "not run",
    gaugeHead: "One evaluation's standard deviation, as a share of the mean loss",
    gaugeScale: `Each bar runs from 0 to ${GAUGE.max}% of the mean loss, with a tick for each ${GAUGE.tick}%.`,
    gaugeSix: `Measured: the standard deviation of the six recorded losses ÷ their mean (${dec(sixMean, 5)})`,
    gaugeFormula: `Random timesteps, by formula: the standard deviation of the ${comma(all)} per-image losses ÷ √${comma(n)}, then ÷ their mean (${dec(imgMean, 5)})`,
    gaugeEven: `${cap(word(pb))} from each ${STRATUM}-step bin, the study's estimate (not run): √(the ${B.n} within-bin variances, averaged equally, ÷ ${comma(n)}), then ÷ the same mean`,
    gaugeNote: `The formula pools all ${comma(all)} recorded losses and assumes independent draws. The estimate averages the variances within the ${B.n} ${STRATUM}-step bins equally, although the bins hold different numbers of recorded draws (${B.counts[0]} at timesteps 0–${STRATUM - 1}, ${B.counts[1]} at ${STRATUM}–${2 * STRATUM - 1}), to estimate the standard deviation of a mean of ${comma(n)} equally weighted draws, ${word(pb)} from each bin. Each recorded loss is the mean of its ${data.seeds[0].batches} batch means, so the last batch of ${n % 16 || 16} images counts as much as each batch of 16; that is the measured figure's convention.`,
    note: `The draws are the six recorded evaluations of the frozen model, each 1,000 draws from ${r.images} stand-in images (${uses.map((u) => `${r.uses[u]} used ${word(u)} times`).join(" and ")}), so what this shows holds for those images. The last row and the last bar are the study's estimate for ${word(pb)} timesteps from each ${STRATUM}-step bin (eval_noise.py, in summary.md), which was not run; the row shows the bins, not where in each bin the draws would fall.`,
  };
}
const cap = (s) => s[0].toUpperCase() + s.slice(1);
/** The gauge's bars run from 0 to GAUGE.max percent of the mean loss, with a tick every GAUGE.tick percent and the
 *  scale's figures printed under them at GAUGE.labels. */
export const GAUGE = { max: 8, tick: 1, labels: [0, 4, 8] };
/** The gauge's three rows, each printed the same way: the standard deviation, then its share of the mean, as the
 *  paper prints them (seed_sd and seed_rel for the six recorded losses; the study's own figures for the other two). */
export function gaugeRows(data) {
  const ev = evaluations(data), sd6 = Math.sqrt(variance(ev.map((e) => e.reported))), rel6 = (sd6 / ev[0].mean) * 100, E = even(data), st = data.study;
  return [
    { key: "six", rel: rel6, sd: dec(sd6, 5), pct: dec(rel6, 1) },
    { key: "formula", rel: formula(data).rel, sd: st.formula_sd, pct: st.formula_rel },
    { key: "even", rel: E.rel, sd: st.even_sd, pct: dec(E.rel, 1) },
  ];
}
/** One row's count and its label for a screen reader. */
export function rowLabel(data, seed, cut) {
  if (seed === null) return `${cap(word(perBin(data)))} from each bin (${STRATUM}-step bins), not run, so no recorded draws: exactly ${comma(evenBelow(data, cut))} of ${comma(data.seeds[0].t.length)} timesteps below ${cut}`;
  const e = evaluations(data).find((x) => x.seed === seed);
  return `Seed ${seed}: ${countBelow(data, seed, cut)} of ${comma(e.n)} draws below timestep ${cut}; loss ${fmtLoss(e.reported)}, ${fmtPct(e.p)} from the mean of the six`;
}
/** The plate's sentences for a row (a seed, or null for the spread the study estimates) and a cutoff. */
export function say(data, seed, cut) {
  const R = regionBelow(data, cut), n = data.seeds[0].t.length, ev = evenBelow(data, cut), pb = perBin(data);
  const cost = `where one draw's loss averages ${dec(R.mean, 4)} (all ${comma(R.n)} such draws of the six)`;
  if (seed === null) {
    const e = even(data), st = data.study, all = data.seeds.length * n, B = strata(data);
    return `Drawing ${word(pb)} timesteps from each ${STRATUM}-step bin, at random and with replacement within the bin, would put exactly ${comma(ev)} of the ${comma(n)} draws below ${cut}, every time. This was not run, so it has no recorded draws to highlight above. From the same ${comma(all)} per-image losses, the study estimates that one evaluation's standard deviation would fall from about ${st.formula_sd} (${st.formula_rel}% of the per-image mean) with random timesteps, by a formula that pools all ${comma(all)} losses, to about ${st.even_sd} (${dec(e.rel, 1)}%) with ${word(pb)} from each bin, by an estimate that averages the ${B.n} within-bin variances equally. ${st.between_pct}% of the per-image variance lies between ${STRATUM}-step timestep bins, and drawing a fixed number from each bin removes that part.`;
  }
  const me = evaluations(data).find((x) => x.seed === seed), c = countBelow(data, seed, cut);
  const { order, rising } = countsByLoss(data, cut);
  const [a, side] = [dec(Math.abs(me.p), 1), me.p < 0 ? "below" : "above"];
  const where = /[1-9]/.test(a) ? `${a}% ${side} the mean of the six` : "at the mean of the six";
  return `Seed ${seed} drew ${c} of its ${comma(me.n)} timesteps below ${cut}, ${cost}; ${word(pb)} from each ${STRATUM}-step bin would put exactly ${comma(ev)} there. Its loss came out ${where}. From the lowest loss to the highest, the six evaluations drew ${list(order.map(String))} timesteps below ${cut}${rising ? ": the counts rise in the same order as the losses" : ""}.`;
}
/** One short line for a screen reader after a change of cutoff (a chosen row reads its own label). */
export function short(data, seed, cut) {
  if (seed === null) return `Below ${cut}: ${word(perBin(data))} from each bin would put exactly ${comma(evenBelow(data, cut))}.`;
  return `Below ${cut}: seed ${seed} drew ${countBelow(data, seed, cut)}.`;
}
/** The scatter in words. */
export function scatterSay(data, seed) {
  const first = data.study.bins[0], last = data.study.bins[data.study.bins.length - 1], all = data.seeds.length * data.seeds[0].t.length;
  return `${comma(all)} per-image losses from repeated draws of ${data.reuse.images} stand-in images, against each draw's timestep, on a log scale. A draw at timesteps ${first.lo} to ${first.hi} costs ${first.mean} on average, one at ${last.lo} to ${last.hi} costs ${last.mean}.${seed === null ? "" : ` Seed ${seed}'s draws are marked.`}`;
}
/** The six counts below a cutoff, in the order of the six losses, and whether they rise with them. */
export function countsByLoss(data, cut) {
  const order = byLoss(data).map((x) => countBelow(data, x.seed, cut));
  return { order, rising: order.every((v, i) => i === 0 || v > order[i - 1]) };
}
export function list(xs) {
  if (xs.length < 2) return xs.join("");
  if (xs.length === 2) return `${xs[0]} and ${xs[1]}`;
  return `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`;
}

// ------------------------------------------------------------------------------------------ the tour
/** The tour steps through the rows, lowest loss first, then the even spread (null), holding each. */
export const TOUR = { hold: 4.2 };
/** The cutoff the plate opens on: the first 100 timesteps, the part of the axis drawn wider. */
export const DEFAULT_CUT = 100;
export function tourRow(data, t) {
  const rows = [...byLoss(data).map((e) => e.seed), null];
  const i = Math.floor(Math.max(0, t) / TOUR.hold) % rows.length;
  return rows[i];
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
