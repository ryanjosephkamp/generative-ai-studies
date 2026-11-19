// The loss-draw plate's model (chapter IV): no DOM, importable by Node. It turns the six recorded losses
// of the frozen model and the 45 later-epoch losses into percentages above or below their own group's
// mean, 100 × (loss − mean) / mean, keeps the order in which the six are drawn and what the sheet shows
// after each draw, lays the marks on their strips without overlap, and writes every label and sentence
// the plate shows as a function of those numbers.

export const KIND = "loss-draw";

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
export const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
export function sd(xs) {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
}
/** A loss as a percentage above (+) or below (−) a mean: 100 × (loss − mean) / mean. */
export const pctOf = (v, m) => (100 * (v - m)) / m;
/** A percentage with its sign, to one place: "+6.0%", "−11.9%", and "0.0%" with no sign. */
export function fmtPct(p) {
  const s = dec(p, 1);
  return s.startsWith("−") ? `${s}%` : /[1-9]/.test(s) ? `+${s}%` : "0.0%";
}
/** The size of a percentage and which side of the mean it is on: ["11.9%", "below"], or ["0.0%", "at"]. */
export function side(p) {
  const s = dec(Math.abs(p), 1);
  return [`${s}%`, /[1-9]/.test(s) ? (p < 0 ? "below" : "above") : "at"];
}
export const fmtLoss = (v) => dec(v, 6);
const comma = (n) => n.toLocaleString("en-US");
const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
export const word = (n) => WORDS[n] ?? comma(n);
const cap = (s) => s[0].toUpperCase() + s.slice(1);

// ------------------------------------------------------------------------------------------ the two groups
/** Whether the data file has what the plate needs. */
export const usable = (data) => !!data && !!data.frozen && Array.isArray(data.frozen.seeds) && data.frozen.seeds.length > 1 && Array.isArray(data.later) && data.later.length > 1;
/** The six frozen-model losses: each one's seed, loss, and percentage above or below the six's mean. */
export function frozen(data) {
  const xs = data.frozen.seeds.map((s) => s.loss), m = mean(xs), q = sd(xs);
  return { mean: m, sd: q, rel: (q / m) * 100, marks: data.frozen.seeds.map((s) => ({ seed: s.seed, loss: s.loss, p: pctOf(s.loss, m) })) };
}
/** The later epochs' losses: each one's run, epoch, loss, and percentage above or below their mean. */
export function later(data) {
  const xs = data.later.map((e) => e.loss), m = mean(xs), q = sd(xs), epochs = data.later.map((e) => e.epoch);
  return {
    mean: m, sd: q, rel: (q / m) * 100, n: xs.length, first: Math.min(...epochs), last: Math.max(...epochs),
    marks: data.later.map((e) => ({ run: e.run, epoch: e.epoch, loss: e.loss, p: pctOf(e.loss, m) })),
  };
}
/** The formula's figure: the SD of the per-image losses, divided by the square root of the draws in one
 *  evaluation and by the per-image losses' mean, in percent. It assumes the draws are independent. */
export function formulaRel(data) {
  const pi = data.frozen.per_image, draws = data.frozen.seeds[0].draws;
  return (pi.sd / Math.sqrt(draws) / pi.mean) * 100;
}
export const range = (marks) => [Math.min(...marks.map((m) => m.p)), Math.max(...marks.map((m) => m.p))];

// ------------------------------------------------------------------------------------------ the strips
/** The shared percent scale of both strips, and where a percentage sits on it (0 to 1): one mapping for
 *  every sort, bead, tick, bracket, and callout. */
export const AXIS = { lo: -15, hi: 15, major: 5 };
export const xOf = (p) => (p - AXIS.lo) / (AXIS.hi - AXIS.lo);
export function ticks() {
  const t = [];
  for (let p = AXIS.lo; p <= AXIS.hi; p++) t.push({ p, x: xOf(p), major: p % AXIS.major === 0, label: p % AXIS.major === 0 ? (p === 0 ? "mean" : `${p > 0 ? "+" : "−"}${Math.abs(p)}%`) : null });
  return t;
}
/** How close (in pixels, before the sheet's scale) two sorts or two beads may sit on one level. */
export const SORT_GAP = 16.5, BEAD_GAP = 9.6;
/** Stack marks at their exact positions (pixels) so none overlap: each takes the lowest level free
 *  within `gap` pixels of it. Returns each mark's level, in the order given. */
export function dodge(xs, gap) {
  const order = xs.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const placed = [], level = new Array(xs.length);
  for (const [x, i] of order) {
    let l = 0;
    while (placed.some((q) => q.l === l && Math.abs(q.x - x) < gap)) l++;
    placed.push({ x, l }); level[i] = l;
  }
  return level;
}

/** The sorts' layout on a sheet W pixels wide: their scale, size, levels, the upper strip's rule (yA), and each
 *  landed sort's box. One layout for the view's drawing and the callout's placement. */
export function sortLayout(ps, W) {
  const k = Math.min(1.3, Math.max(1, W / 520)), pad = 24, X = (p) => pad + xOf(p) * (W - 2 * pad);
  const w = Math.round(15 * k), h = Math.round(19 * k), lev = dodge(ps.map(X), SORT_GAP * k);
  const yA = 34 + (Math.max(...lev) + 1) * (h + 2) + 6;
  const y = (i) => yA - 2 - h - lev[i] * (h + 2);
  return { k, pad, X, w, h, lev, yA, y, box: (i) => ({ x0: X(ps[i]) - w / 2, x1: X(ps[i]) + w / 2, y0: y(i), y1: y(i) + h }) };
}
/** The callout's type: 12-pixel tabular figures, about CALLOUT.ch pixels a character, its glyph box CALLOUT.cap above
 *  the baseline and CALLOUT.drop below it. */
export const CALLOUT = { ch: 7.4, cap: 12, drop: 4 };
/** Where the latest draw's callout goes, over the landed sorts' boxes: its leader rises from the top of the stack
 *  under the sort's center x, and its label sits above every landed sort its text would cover, so it never
 *  prints over a neighbor. The label is centered on x unless that would run off a sheet W wide. */
export function calloutPlace(boxes, x, text, W) {
  const w = text.length * CALLOUT.ch, anchor = x < 60 ? "start" : x > W - 60 ? "end" : "middle";
  const tx = anchor === "start" ? x - 4 : anchor === "end" ? x + 4 : x;
  const x0 = anchor === "start" ? tx : anchor === "end" ? tx - w : tx - w / 2, x1 = x0 + w;
  const stack = Math.min(...boxes.filter((b) => b.x0 <= x && b.x1 >= x).map((b) => b.y0)) - 3;
  const base = Math.min(stack - 10, ...boxes.filter((b) => b.x0 < x1 + 2 && b.x1 > x0 - 2).map((b) => b.y0 - 5));
  return { anchor, tx, base, lead: [stack, base + 4], box: { x0, x1, y0: base - CALLOUT.cap, y1: base + CALLOUT.drop } };
}

// ------------------------------------------------------------------------------------------ the draw
/** A small seeded generator (mulberry32), so a ?seed= in the address gives the same order again. */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
/** The order in which the six are drawn: a shuffle of their indices. */
export function shuffle(n, rand) {
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
/** What the sheet shows after some draws, while some sorts may still be falling: the latest sort carries
 *  the callout once it has landed, and the six's SD bracket shows once all six are down and landed. With
 *  reduced motion, nothing falls, so `falling` is always empty. */
export function sheetState(drawn, falling, n) {
  const last = drawn.length ? drawn[drawn.length - 1] : null;
  return { callout: last !== null && !falling.includes(last) ? last : null, bracket: drawn.length === n && falling.length === 0, out: [...drawn] };
}
/** The two SD brackets: each spans its group's mean ± one SD, in percent of that mean. */
export function brackets(data) {
  const F = frozen(data), L = later(data);
  return { six: { lo: -F.rel, hi: F.rel, label: `SD ${dec(F.rel, 1)}%` }, later: { lo: -L.rel, hi: L.rel, label: `SD ${dec(L.rel, 1)}%` } };
}
/** The epoch reader is a slider over the later epochs in order of value: where a key moves it from
 *  `rank` (0 to n − 1), or null for a key it does not use. */
export function sliderKey(rank, key, n) {
  const to = { ArrowRight: rank + 1, ArrowUp: rank + 1, ArrowLeft: rank - 1, ArrowDown: rank - 1, PageUp: rank + 5, PageDown: rank - 5, Home: 0, End: n - 1 }[key];
  return to === undefined ? null : Math.max(0, Math.min(n - 1, to));
}
/** The later epochs in order of value, lowest first: the slider's order. */
export const byValue = (data) => later(data).marks.map((m, i) => i).sort((a, b) => later(data).marks[a].p - later(data).marks[b].p || a - b);
/** Whether the tour holds: while a pointer or the keyboard focus is on the plate, unless the reader has
 *  just pressed Play and not moved on to anything else. */
export const heldBy = (h) => (h.pointer || h.focus) && !h.play;
/** The tour: a draw every `every` seconds, a hold when all six are down, then a fresh start. */
export const TOUR = { first: 1.0, every: 2.4, hold: 6.5 };
/** How many of the six the tour has drawn t seconds into a round, and the round's length. */
export function tourCount(t, n) {
  const length = TOUR.first + (n - 1) * TOUR.every + TOUR.hold;
  const u = ((t % length) + length) % length;
  return { count: u < TOUR.first ? 0 : Math.min(n, 1 + Math.floor((u - TOUR.first) / TOUR.every)), round: Math.floor(t / length), length };
}

// ------------------------------------------------------------------------------------------ the words
/** The plate's fixed labels, from the data. */
export function text(data) {
  const F = frozen(data), L = later(data), n = F.marks.length;
  return {
    headA: `Frozen ${data.base_epoch}-epoch model`,
    subA: `${cap(word(n))} recorded evaluations on stand-in images, each in percent above or below the ${word(n)}'s mean (${dec(F.mean, 5)})`,
    headB: `Epochs ${L.first} to ${L.last}`,
    subB: `${L.n} recorded training losses, each in percent above or below their mean (${fmtLoss(L.mean)})`,
    formula: "Within each strip: percent = 100 × (loss − mean) / mean.",
    hint: "Hover or tap a bead to read its epoch, or focus the strips and use the arrow keys (Home and End jump to the lowest and highest).",
    note: `The ${word(n)} were computed on the run's generated butterflies standing in for the training photos, so their level differs from the training loss and each strip is set around its own mean.`,
  };
}
/** The big readout for the latest draw. */
export function readout(data, drawn) {
  const F = frozen(data);
  if (!drawn.length) return { big: "—", seed: null, line: `None of the ${word(F.marks.length)} drawn yet. Their mean is ${dec(F.mean, 5)}.` };
  const m = F.marks[drawn[drawn.length - 1]];
  return { big: fmtPct(m.p), seed: m.seed, line: `Seed ${m.seed}: ${fmtLoss(m.loss)}, against the ${word(F.marks.length)}'s mean of ${dec(F.mean, 5)}` };
}
/** The count beside the tray. */
export const countLine = (drawn, n) => (drawn.length === n ? `All ${word(n)} drawn` : drawn.length ? `${cap(word(drawn.length))} of the ${word(n)} drawn` : `None of the ${word(n)} drawn`);
/** The draw button: what it shows, and its full name for a screen reader (which starts with what it shows). */
export function drawButton(drawn, n) {
  if (drawn.length === n) return { label: "Draw again", name: `Draw again: start over and draw the first of the ${word(n)}` };
  const left = n - drawn.length;
  return { label: "Draw the loss", name: left === 1 ? "Draw the loss: lay down the last recorded value in the tray" : `Draw the loss: lay down one of the ${word(left)} recorded values still in the tray` };
}
/** "11.9% below the mean", "the mean". */
function spot(p) {
  const [a, s] = side(p);
  return s === "at" ? "the mean" : `${a} ${s} the mean`;
}
/** The plate's sentences, for the draws so far (indices into the six, in the order drawn). */
export function say(data, drawn) {
  const F = frozen(data), L = later(data), n = F.marks.length;
  if (!drawn.length) {
    return `The frozen ${data.base_epoch}-epoch model was evaluated ${word(n)} times with its weights unchanged; between the ${word(n)}, only the random draws differ (which stand-in image comes when, its flip, its timestep, and its noise). Press Draw the loss to lay down one of the ${word(n)} recorded values.`;
  }
  const last = F.marks[drawn[drawn.length - 1]];
  const head = `Seed ${last.seed} gave ${fmtLoss(last.loss)}, ${spot(last.p)} of the ${word(n)}, from the same weights as every other draw.`;
  if (drawn.length < n) {
    if (drawn.length === 1) return `${head} The other ${word(n - 1)} are still in the tray.`;
    const [lo, hi] = range(drawn.map((i) => F.marks[i]));
    return `${head} ${cap(word(drawn.length))} are down, from ${spot(lo)} to ${spot(hi)}.`;
  }
  const [lo, hi] = range(F.marks), [elo, ehi] = range(L.marks), r = data.frozen.reuse;
  const uses = Object.entries(r.uses).sort((a, b) => +a[0] - +b[0]).map(([k, v]) => `${v} of them ${word(+k)} times`);
  return [
    `All ${word(n)} are down. With its weights unchanged, the frozen model's loss ran from ${spot(lo)} to ${spot(hi)}, an SD of ${dec(F.rel, 1)}% of the mean.`,
    `The ${L.n} losses of epochs ${L.first} to ${L.last}, recorded while the weights were training, ran from ${spot(elo)} to ${spot(ehi)}, an SD of ${dec(L.rel, 1)}% of their mean, so the two spreads are similar.`,
    `The ${word(n)} were computed on stand-in images, so their spread carries over to the training loss only if the loss depends on the timestep in a similar way on the real photos.`,
    `A formula gives ${dec(formulaRel(data), 1)}%: the SD of the ${comma(data.frozen.per_image.n)} per-image losses, divided by the square root of the ${comma(data.frozen.seeds[0].draws)} draws in one evaluation and by their mean loss, assuming independent draws (each evaluation used the ${r.images} stand-in images, ${uses.join(" and ")}).`,
  ].join(" ");
}
/** One short line for a screen reader after each deliberate change. */
export function short(data, drawn, what) {
  const F = frozen(data), n = F.marks.length;
  if (what === "reset" || !drawn.length) return `Start over: none of the ${word(n)} drawn.`;
  const m = F.marks[drawn[drawn.length - 1]], [a, s] = side(m.p);
  return `Seed ${m.seed}: ${s === "at" ? "at" : `${a} ${s}`} the ${word(n)}'s mean.${drawn.length === n ? ` All ${word(n)} are down.` : ""}`;
}
/** One later epoch, read out. */
export function epochLine(data, i) {
  const L = later(data), m = L.marks[i], [a, s] = side(m.p);
  const where = s === "at" ? "less than 0.05% from" : `${a} ${s}`;
  return `Run ${m.run}, epoch ${m.epoch}: ${fmtLoss(m.loss)}, ${where} the mean of the ${L.n} (${fmtLoss(L.mean)})`;
}
/** The strips in words. */
export function sheetSay(data, drawn) {
  const F = frozen(data), L = later(data), [lo, hi] = range(L.marks);
  return `Two strips on one scale of percent above or below each group's mean, from ${AXIS.lo}% to +${AXIS.hi}%. Above: ${drawn.length ? drawn.map((i) => `seed ${F.marks[i].seed} at ${fmtPct(F.marks[i].p)}`).join(", ") : `none of the ${word(F.marks.length)} frozen-model losses drawn yet`}. Below: the ${L.n} later-epoch losses, from ${fmtPct(lo)} to ${fmtPct(hi)}, SD ${dec(L.rel, 1)}% of their mean.`;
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
