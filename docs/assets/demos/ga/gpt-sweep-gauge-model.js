// The model behind Chapter XI's live plate "How far each setting moves held-out loss". One text and
// one held-out score at a time, each of the seven parameters' sweeps is laid on that text's own loss
// scale, every sweep passing through the baseline configuration. From the rerun's committed losses
// (hw10_rerun/analysis/tables/runs.csv, three seeds per configuration), this module computes the
// seed means, each parameter's range (largest minus smallest loss over its values, the baseline
// counted), the ranking by range, the pooled seed SD and the ≈ joins it sets, and every sentence the
// plate shows, as functions of numbers. Pure functions, no DOM: gpt-sweep-gauge.js draws them, and
// tools/ga/gpt-sweep-gauge.check.mjs holds them to the study's tables and the paper.

export const MINUS = "−";
/** Expected range of k independent standard normal draws (d2), as hw10_rerun/analyze.py has it. */
export const D2 = { 2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326 };

// ---- numbers as the paper prints them -------------------------------------------------------------

/**
 * x rounded half up (ties away from zero) to a number of decimals, after rounding to 10 places to
 * remove float noise, as paper/make_numbers.py's dec does. A value that rounds to zero loses its sign.
 */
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
/** A loss, a range, or an SD in nats per token, to three decimals as the paper prints them. */
export const f3 = (x) => halfUp(x, 3);
/** A difference with its sign: "+0.166", "−0.137", "0.000". */
export const signed3 = (x) => {
  const s = f3(x);
  return /[1-9]/.test(s) && !s.startsWith(MINUS) ? `+${s}` : s;
};
export const list = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs.at(-1)}`);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const NUMWORD = ["no", "one", "two", "three", "four", "five", "six", "seven"];

// ---- the state the reader sets ---------------------------------------------------------------------

/** A view: text id, score id ("heldout" or "fixed"), and seed ("mean", or 0, 1, 2). */
export const textOf = (data, id) => data.texts.find((t) => t.id === id);
export const scoreOf = (data, id) => data.scores.find((s) => s.id === id);
export const paramOf = (data, id) => data.params.find((p) => p.id === id);
export const rowOf = (data, row) => data.rows.find((r) => r.row === row);
export const isMean = (seed) => seed === "mean";
export const seedWord = (seed) => (isMean(seed) ? "the seed means" : `seed ${seed}'s own losses`);

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
/** Sample SD (n - 1 in the denominator), as pandas and NumPy with ddof=1 compute it. */
const sd = (xs) => {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1));
};

/** One configuration's three seed losses on a text under a score (or training loss: score "train"). */
export const seedsOf = (data, score, text, row) => data.loss[score][text][row - 1];
/** One configuration's loss in the view: the seed mean, or one seed's own. */
export function lossOf(data, score, text, row, seed) {
  const xs = seedsOf(data, score, text, row);
  return isMean(seed) ? mean(xs) : xs[seed];
}

/** A parameter's sweep in the view: its values in order, each with its loss and its three seeds. */
export function sweep(data, v, pid) {
  const p = paramOf(data, pid);
  return p.rows.map((row, i) => ({
    i, row, value: p.values[i], base: row === data.baseline_row,
    loss: lossOf(data, v.score, v.text, row, v.seed),
    seeds: seedsOf(data, v.score, v.text, row).slice(),
    mean: mean(seedsOf(data, v.score, v.text, row)),
    train: mean(seedsOf(data, "train", v.text, row)),
  }));
}

/** Largest minus smallest loss over a parameter's values (the baseline counted), and where they are. */
export function rangeOf(data, v, pid) {
  const s = sweep(data, v, pid);
  let lo = s[0], hi = s[0];
  for (const x of s) {
    if (x.loss < lo.loss) lo = x;
    if (x.loss > hi.loss) hi = x;
  }
  return { range: hi.loss - lo.loss, lo, hi, n: s.length };
}

/** Each seed's own range for a parameter, and their least and greatest. */
export function seedRanges(data, v, pid) {
  const rs = data.seeds.map((s) => rangeOf(data, { ...v, seed: s }, pid).range);
  return { each: rs, min: Math.min(...rs), max: Math.max(...rs) };
}

/** Pooled seed SD of a text under a score: root mean square of the 25 configurations' seed SDs. */
export function pooledSD(data, score, text) {
  const sds = data.rows.map((r) => sd(seedsOf(data, score, text, r.row)));
  return Math.sqrt(mean(sds.map((x) => x * x)));
}
/** Neighbors whose ranges differ by less than this are joined by ≈ (twice the pooled seed SD). */
export const threshold = (data, score, text) => 2 * pooledSD(data, score, text);
/** The range a flat sweep of n values would show from seed noise alone (analyze.py's flat_sweep_range). */
export const flatRange = (data, score, text, n) => (D2[n] * pooledSD(data, score, text)) / Math.sqrt(data.seeds.length);

/**
 * The parameters ranked by range in the view, largest first (ties keep the design's order, as
 * NumPy's stable argsort does). Each entry: the parameter, its rank, its range, and the join to the
 * one above it: "≈" when the two ranges differ by less than twice the pooled seed SD, ">" otherwise,
 * and null in one seed's own losses, which are ranked strictly.
 */
export function ranking(data, v) {
  const thr = threshold(data, v.score, v.text);
  const rs = data.params.map((p, k) => ({ p, k, ...rangeOf(data, v, p.id) }));
  const order = rs.slice().sort((a, b) => b.range - a.range || a.k - b.k);
  return order.map((x, i) => {
    const above = order[i - 1];
    const join = i === 0 ? null : !isMean(v.seed) ? null : above.range - x.range < thr ? "≈" : ">";
    const flat = flatRange(data, v.score, v.text, x.n);
    return { id: x.p.id, p: x.p, rank: i + 1, range: x.range, lo: x.lo, hi: x.hi, join, nearFlat: x.range < 2 * flat };
  });
}
/** A parameter's rank on every text, in the same score and seed. */
export const ranksAcross = (data, v, pid) =>
  data.texts.map((t) => ({ text: t, rank: ranking(data, { ...v, text: t.id }).find((r) => r.id === pid).rank }));

/** The ranking as the paper writes it: "embedding ≈ learning rate > iterations > …". */
export function rankingText(data, v) {
  return ranking(data, v).map((r) => (r.join ? ` ${r.join} ` : r.rank > 1 ? " > " : "") + r.p.short).join("");
}

/**
 * The weight a parameter's name is set in (Bricolage Grotesque's weight axis, 260 to 800): in
 * proportion to its range over the largest range in the view. It repeats the range, which the rule
 * and the figures give exactly.
 */
export const weightOf = (range, top) => 260 + 540 * Math.max(0, Math.min(1, range / top));

// ---- the scale -------------------------------------------------------------------------------------

/**
 * The gauge's scale for a text and score: every loss a seed or a seed mean reaches on that text, with a
 * margin, so changing the seed never moves the scale; and its tick marks, fine and figured.
 */
export function scale(data, score, text, figures = 8) {
  let lo = Infinity, hi = -Infinity;
  for (const r of data.rows) for (const x of seedsOf(data, score, text, r.row)) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  const span = hi - lo;
  // the finest figured step that keeps the figures to the number given
  const step = [0.1, 0.25, 0.5, 1].find((s) => span / s <= figures) || 1;
  const fine = { 0.1: 0.02, 0.25: 0.05, 0.5: 0.1, 1: 0.1 }[step];
  const min = Math.floor((lo - 0.04 * span) / fine) * fine, max = Math.ceil((hi + 0.04 * span) / fine) * fine;
  const ticks = [];
  for (let k = Math.ceil(min / fine - 1e-9); k * fine <= max + 1e-9; k++) {
    const x = +(k * fine).toFixed(6);
    const major = Math.abs(x / step - Math.round(x / step)) < 1e-6;
    ticks.push({ x, major, label: major ? x.toFixed(step < 0.25 ? 1 : 2).replace(/0$/, "").replace(/\.$/, "") : "" });
  }
  return { min, max, at: (x) => (x - min) / (max - min), ticks, step };
}

// ---- the labels on a sweep ------------------------------------------------------------------------

/**
 * Where each value's figure goes along a row: in the lane above the line, else the lane below,
 * else hidden (shown on the slip), given the row's width in pixels and a figure's width per
 * character. The baseline's figure is placed first, so it is never the one hidden.
 */
export function laneLabels(s, at, width, charW = 6.6, gap = 6) {
  // a figure near an end of the scale is slid inward so it stays over the rule (dx, in pixels)
  const items = s.map((x) => {
    const w = x.value.length * charW + gap, x0 = at(x.loss) * width;
    const cx = Math.min(Math.max(x0, w / 2 - gap), width - w / 2 + gap);
    return { i: x.i, x: cx, dx: cx - x0, w, base: x.base };
  });
  const order = items.slice().sort((a, b) => (b.base - a.base) || a.x - b.x);
  const lanes = [[], []];
  const out = {};
  const clash = (lane, it) => lane.some((o) => Math.abs(o.x - it.x) < (o.w + it.w) / 2);
  for (const it of order) {
    const lane = !clash(lanes[0], it) ? 0 : !clash(lanes[1], it) ? 1 : -1;
    if (lane >= 0) lanes[lane].push(it);
    out[it.i] = { lane, dx: it.dx };
  }
  return out;
}

// ---- the sentences ----------------------------------------------------------------------------------

const scoreWord = (data, score) => scoreOf(data, score).long;
const lname = (p) => p.name.toLowerCase();

/** The line under the gauge: what the reader is looking at, and the rule it keeps. */
export function sayView(data, v) {
  const t = textOf(data, v.text);
  return `${cap(scoreWord(data, v.score))} on the held-out part of ${t.phrase}, in nats per token, from ${seedWord(v.seed)}. Losses are compared within a text, never across texts.`;
}

/** One sentence about the whole ranking in the view. */
export function sayRanking(data, v) {
  const t = textOf(data, v.text);
  const rk = ranking(data, v);
  const top = rk[0], last = rk.at(-1);
  if (isMean(v.seed)) {
    const joined = rk.filter((r) => r.join === "≈").length;
    return `On ${t.phrase}, varying ${lname(top.p)} changes ${scoreWord(data, v.score)} the most (range ${f3(top.range)}), and varying ${lname(last.p)} the least (${f3(last.range)}). ${cap(NUMWORD[joined])} of the six steps between neighbors ${joined === 1 ? "is" : "are"} smaller than twice the pooled seed SD, ${f3(threshold(data, v.score, v.text))}, and joined by ≈.`;
  }
  const base = ranking(data, { ...v, seed: "mean" });
  const moved = rk.filter((r) => base.find((b) => b.id === r.id).rank !== r.rank);
  if (!moved.length) return `In seed ${v.seed}'s own losses on ${t.phrase}, ranked by range with no ≈, all seven parameters keep the rank they have in the seed means.`;
  const parts = moved.map((r) => `${r.p.short} (${base.find((b) => b.id === r.id).rank} to ${r.rank})`);
  return `In seed ${v.seed}'s own losses on ${t.phrase}, ranked by range with no ≈, ${NUMWORD[7 - moved.length]} of the seven parameters keep their seed-mean rank, and ${NUMWORD[moved.length]} move: ${list(parts)}.`;
}

/** The slip's sentence for one parameter's sweep. */
export function sayRow(data, v, pid) {
  const t = textOf(data, v.text);
  const rk = ranking(data, v), r = rk.find((x) => x.id === pid), p = r.p;
  const across = ranksAcross(data, v, pid).filter((x) => x.text.id !== v.text);
  const where = `lowest at ${r.lo.value} (${f3(r.lo.loss)}) and highest at ${r.hi.value} (${f3(r.hi.loss)})`;
  let s = `${p.name} on ${t.phrase}: ${where}, a range of ${f3(r.range)}, rank ${r.rank} of 7.`;
  if (isMean(v.seed)) {
    const sr = seedRanges(data, v, pid);
    s += ` In each seed's own losses, the range runs from ${f3(sr.min)} to ${f3(sr.max)}.`;
    const n = p.rows.length;
    if (r.nearFlat) s += ` Its seed-mean range, ${f3(r.range)}, is under twice ${f3(flatRange(data, v.score, v.text, n))}, the range seed noise alone would give a flat sweep of ${n} values if each value's runs varied independently with the pooled SD, so it is marked near flat (†).`;
  }
  s += ` It ranks ${across.map((x) => `${x.rank} on ${x.text.phrase}`).join(" and ")}.`;
  return s;
}

/** A setting in words: "8 layers", "1 attention head", "an embedding size of 512". */
export function setting(pid, value) {
  const one = value === "1";
  return { max_iters: `${value} training iterations`, n_layer: `${value} ${one ? "layer" : "layers"}`, n_head: `${value} ${one ? "attention head" : "attention heads"}`,
    n_embd: `an embedding size of ${value}`, batch_size: `a batch size of ${value}`, block_size: `a context length of ${value}`, learning_rate: `a learning rate of ${value}` }[pid];
}

/** The slip's sentence for one value of a sweep. */
export function sayValue(data, v, pid, i) {
  const t = textOf(data, v.text);
  const s = sweep(data, v, pid), x = s[i], b = s.find((y) => y.base);
  const row = rowOf(data, x.row);
  const lead = x.base ? `At the baseline (${setting(pid, x.value)})` : `At ${setting(pid, x.value)}`;
  const loss = `the model's ${isMean(v.seed) ? "seed-mean " : ""}${scoreWord(data, v.score)} on ${t.phrase} is ${f3(x.loss)} nats per token${isMean(v.seed) ? "" : ` in seed ${v.seed}`}`;
  const vs = x.base ? "" : `, ${signed3(x.loss - b.loss)} against the baseline`;
  const seeds = `Loss for seeds ${list(data.seeds.map(String))}: ${list(x.seeds.map(f3))}.`;
  const native = mean(seedsOf(data, "heldout", v.text, x.row));
  const tr = `Its seed-mean training loss is ${f3(x.train)}, and native held-out minus training is ${signed3(native - x.train)}.`;
  return `${lead}, ${loss}${vs}. ${seeds} ${tr} The model has ${n0(row.param_count)} parameters and made ${halfUp(row.passes[data.texts.findIndex((tt) => tt.id === v.text)], 1)} passes over the training part.`;
}

// ---- the words around the gauge, as the plate mounts them ------------------------------------------

export const n0 = (x) => x.toLocaleString("en-US");
/** Every mark's place along the scale, as a CSS percentage: the one value-to-x mapping. */
export const xPct = (sc, x) => `${(100 * sc.at(x)).toFixed(3)}%`;
/** The noise rule's legend: the ≈ rule belongs to the seed means; one seed's ranks are strict. */
export function noiseLegend(data, v) {
  const thr = f3(threshold(data, v.score, v.text));
  return isMean(v.seed)
    ? `${thr}, twice the pooled seed SD: in the seed means, ranges closer than this are joined by ≈`
    : `${thr}, twice the pooled seed SD, for the seed means; one seed's own ranges are ranked by size alone, with no ≈`;
}
/** The range column's head, and each line's figures under its range. */
export const rangeHead = (v) => (isMean(v.seed) ? "seed span" : `seed ${v.seed}`);
export function rangeSub(data, v, pid) {
  if (!isMean(v.seed)) return "";
  const sr = seedRanges(data, v, pid);
  return `${f3(sr.min)}–${f3(sr.max)}`;
}
/** The figure in a line's range column: the range, with † when near flat (seed means only). */
export function rangeFigure(data, v, pid) {
  const r = ranking(data, v).find((x) => x.id === pid);
  return f3(r.range) + (isMean(v.seed) && r.nearFlat ? "†" : "");
}
/** The baseline's tag under the gauge. */
export const baseTag = (data, v) => `baseline ${f3(lossOf(data, v.score, v.text, data.baseline_row, v.seed))}`;
/** The name the list of lines carries for a screen reader. */
export const listLabel = (data, v) => `The seven parameters on ${textOf(data, v.text).phrase}, ranked by range, ${isMean(v.seed) ? "seed means" : `seed ${v.seed}'s own losses, with no ≈`}`;
/** Each line's name for a screen reader. */
export function rowLabel(data, v, pid) {
  const r = ranking(data, v).find((x) => x.id === pid);
  return `Rank ${r.rank}, ${r.p.name}: range ${f3(r.range)}, lowest at ${r.lo.value} (${f3(r.lo.loss)}), highest at ${r.hi.value} (${f3(r.hi.loss)})`;
}
/** The slip: its head, and one line per value (value, loss, the three seeds, and the change from the baseline). */
export function slipHead(data, v) {
  return `${textOf(data, v.text).title} · ${scoreWord(data, v.score)}, nats per token · ${isMean(v.seed) ? "seed mean" : `seed ${v.seed}`}`;
}
export function slipRows(data, v, pid) {
  const s = sweep(data, v, pid), b = s.find((x) => x.base);
  return s.map((x) => ({ i: x.i, value: x.value, base: x.base, loss: f3(x.loss), seeds: x.seeds.map(f3), vs: x.base ? "·" : signed3(x.loss - b.loss) }));
}
/** One short sentence for a screen reader, after each change the reader makes. */
export function announce(data, v, pid, val) {
  const p = paramOf(data, pid);
  if (val !== null && val !== undefined) {
    const r = slipRows(data, v, pid)[val];
    return `${cap(setting(pid, r.value))}: ${r.loss} nats per token${r.base ? ", the baseline" : `, ${r.vs} against the baseline`}.`;
  }
  const r = ranking(data, v).find((x) => x.id === pid);
  return `${p.name}: rank ${r.rank} of 7 on ${textOf(data, v.text).phrase}, range ${f3(r.range)}.`;
}
/** A value's button on the slip, for a screen reader. */
export function valueLabel(data, v, pid, i) {
  const r = slipRows(data, v, pid)[i];
  return `${cap(setting(pid, r.value))}${r.base ? ", the baseline" : ""}: ${r.loss} nats per token; loss for seeds ${list(data.seeds.map(String))}: ${list(r.seeds)}${r.base ? "" : `; ${r.vs} against the baseline`}`;
}
/** The reading instructions, there from the first focus. */
export const HELP = "With a line focused, up and down move between the lines, left and right between its values, Home and End to its first and last value, and Escape back to the whole line; each value is also a button on the slip.";
/** Where a value's three seed marks sit, in pixels from the value's own mark, on a track so wide. */
export const seedOffsets = (sc, x, width) => x.seeds.map((sv) => (sc.at(sv) - sc.at(x.loss)) * width);
/** The ≈ bracket between two lines: from the middle of the line above to the middle of the line below. */
export const bracket = (above, below) => ({ up: above / 2, dn: below / 2 });

/** The notes under the plate. */
export function notes(data) {
  const fx = scoreOf(data, "fixed").context;
  return `Each mark is one configuration's held-out loss on the chosen text: the mean of its three seeds, or one seed's own. A parameter's range is its largest minus its smallest loss over its values, the baseline counted, and the lines are set in order of range. The pooled seed SD is the root mean square of the 25 configurations' seed SDs on that text; in the seed means, neighbors whose ranges differ by less than twice it are joined by ≈ (the study's rule), and one seed's own losses are ranked strictly. † marks a seed-mean range under twice the range a flat sweep would be expected to show from seed noise alone. The seed span gives the smallest and largest of the three seeds' own ranges; a seed-mean range can fall below it, because the seeds do not always reach their highest and lowest losses at the same values, and averaging them narrows the range. The native score tiles the held-out part with windows of each model's own context length; the fixed-context score predicts the same tokens from exactly the previous ${fx} for every model.`;
}
