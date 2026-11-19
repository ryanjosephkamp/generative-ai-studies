// The model behind Chapter V's second live plate "When each pair settles" (kind cfg-settle-case): the
// study's settled step for every prompt-seed pair at every guidance value, by each of its three
// measures, sorted into a type case; the medians; one pair's line of measured similarities; and every
// sentence the plate shows. No DOM; tools/ga/cfg-settle-case.check.mjs imports this file as served.
//
// A choice is { m, g, k }: m the measure ("clip_cos", "laion_cos", or "ssim"), g the index of the
// guidance value, k the index of the pair (prompts in study order, each with its seeds in order).

export const MEASURES = ["clip_cos", "laion_cos", "ssim"];
export const MEASURE_NAME = { clip_cos: "OpenAI cosine", laion_cos: "LAION cosine", ssim: "SSIM" };
export const MEASURE_LONG = { clip_cos: "the CLIP image cosine by OpenAI's judge", laion_cos: "the CLIP image cosine by LAION's judge", ssim: "SSIM" };
// short names for the four prompts, in the study's order (the check holds each to its prompt's text)
export const SHORT = ["flower painting", "fox in snow", "lighthouse", "teapot"];
export const SHORT_KEY = ["flower", "fox", "lighthouse", "teapot"];

/** Half up at `places` on the digits as written. */
export function half(x, places) {
  const s = typeof x === "string" ? x.trim() : String(Number(Number(x).toFixed(10)));
  const m = s.match(/^(-?)(\d+)(?:\.(\d+))?$/);
  if (!m) return String(x);
  const all = BigInt(m[2] + (m[3] || "").padEnd(places + 1, "0").slice(0, places + 1));
  let q = all / 10n;
  if (all % 10n >= 5n) q += 1n;
  let t = q.toString().padStart(places + 1, "0");
  t = places ? `${t.slice(0, -places)}.${t.slice(-places)}` : t;
  return m[1] === "-" && /[1-9]/.test(t) ? `−${t}` : t;
}
const g1 = (g) => String(Number(g));
export const guidanceLabel = (data, g) => g1(data.guidance[g]);
export const pairName = (data, k) => { const p = data.pairs[k]; return `${SHORT[p.prompt]}, seed ${p.seed}`; };
/** The figure printed on a pair's sort: its prompt's number, 1 to 4. */
export const sortFigure = (data, k) => String(data.pairs[k].prompt + 1);

// ---------------------------------------------------------------- settling, as the study defines it
/** The smallest step count from which every later step count run (to the last below the reference)
 *  stays at or above the threshold; null when even the last one is below it (never, by that step). */
export function settledStep(steps, values, thr) {
  let settled = null;
  for (let i = steps.length - 1; i >= 0; i--) {
    if (Number(values[i]) >= Number(thr)) settled = steps[i];
    else break;
  }
  return settled;
}
export function settledOf(data, m, g, k) {
  return settledStep(data.steps, data.pairs[k].by_guidance[g].values[m], data.thresholds[m]);
}
/** "Never" counts as the reference step count (50) in a median, as the study counts it. */
export const asNumber = (data, s) => (s === null ? data.reference_steps : s);
export function median(xs) { const a = [...xs].sort((x, y) => x - y), n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; }
export function column(data, m, g) {
  const s = data.pairs.map((_, k) => settledOf(data, m, g, k));
  return { settled: s, median: median(s.map((x) => asNumber(data, x))), never: s.filter((x) => x === null).length };
}
/** The case: one row per step count run (latest at the top) under a row for "never", and in each
 *  compartment, the pairs that settle there. */
export function caseOf(data, m) {
  const rows = [{ key: "never", step: null }, ...[...data.steps].reverse().map((n) => ({ key: String(n), step: n }))];
  const cols = data.guidance.map((_, g) => column(data, m, g));
  const cells = rows.map((row) => cols.map((c) => c.settled.map((s, k) => (s === row.step ? k : -1)).filter((k) => k >= 0)));
  return { rows, cols, cells };
}
/** Where a column's median falls on the case: the row it names, or between two rows. "Never" is the
 *  top row; a median of 50 sits on it. Returns a position in row units from the top (row centers at i + 0.5). */
export function medianRow(data, med) {
  const rows = [data.reference_steps, ...[...data.steps].reverse()];
  for (let i = 0; i < rows.length; i++) {
    if (med === rows[i]) return i + 0.5;
    if (i + 1 < rows.length && med < rows[i] && med > rows[i + 1]) return i + 1; // between two rows: on the line
  }
  return rows.length - 0.5;
}
export const medianText = (data, med) => (med === data.reference_steps ? "never" : half(med, 0) === String(med) ? String(med) : half(med, 1));

// ---------------------------------------------------------------- one pair's line
/** The chosen pair's similarity at every step count run, rounded as the paper rounds, with which are
 *  at or above the threshold and where its settled run begins. */
export function stick(data, ch) {
  const v = data.pairs[ch.k].by_guidance[ch.g].values[ch.m], thr = data.thresholds[ch.m];
  const s = settledOf(data, ch.m, ch.g, ch.k);
  return data.steps.map((n, i) => ({ steps: n, text: half(v[i], 3), over: Number(v[i]) >= Number(thr), run: s !== null && n >= s, start: s === n }));
}

// ---------------------------------------------------------------- sentences (words apart from numbers)
const stepsWord = (n) => `${n} step${n === 1 ? "" : "s"}`;
/** The pair as a sentence names it: "the fox in snow at seed 7". */
export const pairPhrase = (data, k) => { const p = data.pairs[k]; return `the ${SHORT[p.prompt]} at seed ${p.seed}`; };
export function say(data, ch) {
  const s = settledOf(data, ch.m, ch.g, ch.k), col = column(data, ch.m, ch.g), thr = data.thresholds[ch.m];
  const steps = data.steps, last = steps[steps.length - 1], prev = steps[steps.length - 2], who = pairPhrase(data, ch.k), gl = guidanceLabel(data, ch.g), m = MEASURE_NAME[ch.m];
  const mine = s === null
    ? `At guidance ${gl}, ${who} never settles by ${last} steps: its ${last}-step image's ${m} with the 50-step image is below ${thr}.`
    : s === last
      ? `At guidance ${gl}, ${who} settles only at ${last} steps: its ${prev}-step image's ${m} with the 50-step image is below ${thr}, and its ${last}-step image, the last count run before 50, is ${thr} or more.`
      : `At guidance ${gl}, ${who} settles at ${stepsWord(s)}: from ${stepsWord(s)} on, every step count the study ran up to ${last} gives an image whose ${m} with the 50-step image is ${thr} or more.`;
  const n = data.pairs.length;
  const med = col.median === data.reference_steps ? `is ${data.reference_steps} when pairs that never settle count as ${data.reference_steps}` : `is ${medianText(data, col.median)}`;
  const nev = col.never === 0 ? `every pair settles by ${last} steps` : `${col.never} of the ${n} never settle${col.never === 1 ? "s" : ""} by ${last} steps`;
  return `${mine} Across the ${n} pairs at this guidance, the median settled step ${med}, and ${nev}.`;
}
/** The chosen pair's line as table rows: step count, similarity, whether it is at the threshold or
 *  above, and whether the settled run starts there. */
export function stickRows(data, ch) {
  return stick(data, ch).map((c) => [String(c.steps), c.text, c.over ? "yes" : "no", c.start ? "settled from here" : c.run ? "settled" : ""]);
}
/** The case for the chosen measure as table rows: each pair's settled step at each guidance value. */
export function caseRows(data, m) {
  return data.pairs.map((_, k) => [pairName(data, k), ...data.guidance.map((_, g) => { const s = settledOf(data, m, g, k); return s === null ? `never by ${data.steps[data.steps.length - 1]}` : String(s); })]);
}
export const LABELS = {
  stickNote: "only the step counts the study ran; the others are untested",
  caseCaption: "The step at which each pair settles, by guidance value",
  pathKey: "the chosen pair, column to column",
};
/** One short line for a screen reader once a choice settles. */
export function announce(data, ch) {
  const s = settledOf(data, ch.m, ch.g, ch.k), last = data.steps[data.steps.length - 1];
  return `${pairName(data, ch.k)}, guidance ${guidanceLabel(data, ch.g)}: ${s === null ? `never settles by ${last} steps` : `settles at ${stepsWord(s)}`} by ${MEASURE_NAME[ch.m]}.`;
}
export function status(st) {
  if (st.touched) return "Choose a pair with the pair buttons, a guidance value with the column heads, or a measure; the arrow keys also move on the case.";
  if (st.reduced) return "";
  return "Reading each pair in turn on its own · choose a pair, a guidance value, or a measure to take over";
}
export function sortLabel(data, ch) {
  const s = settledOf(data, ch.m, ch.g, ch.k);
  return `${pairName(data, ch.k)}, guidance ${guidanceLabel(data, ch.g)}: ${s === null ? `never settles by ${data.steps[data.steps.length - 1]} steps` : `settles at ${stepsWord(s)}`} by ${MEASURE_NAME[ch.m]}`;
}

// ---------------------------------------------------------------- moving
/** Left and right change the guidance; up and down change the pair; Home and End the first and last guidance. */
export function move(data, ch, key) {
  const G = data.guidance.length, K = data.pairs.length;
  if (key === "ArrowLeft") return { ...ch, g: Math.max(0, ch.g - 1) };
  if (key === "ArrowRight") return { ...ch, g: Math.min(G - 1, ch.g + 1) };
  if (key === "ArrowUp") return { ...ch, k: Math.max(0, ch.k - 1) };
  if (key === "ArrowDown") return { ...ch, k: Math.min(K - 1, ch.k + 1) };
  if (key === "Home") return { ...ch, g: 0 };
  if (key === "End") return { ...ch, g: G - 1 };
  return ch;
}
/** The pair buttons stand as a grid, one row per prompt and one column per seed. Left and right move to
 *  the previous or next pair in reading order (stopping at the first and last); up and down move to the
 *  same seed one prompt up or down, and do nothing on the top or bottom row. */
export function pairMove(data, k, key) {
  const p = data.pairs[k], K = data.pairs.length;
  const at = (prompt, seed) => data.pairs.findIndex((x) => x.prompt === prompt && x.seed === seed);
  if (key === "ArrowLeft") return Math.max(0, k - 1);
  if (key === "ArrowRight") return Math.min(K - 1, k + 1);
  if (key === "ArrowUp" || key === "ArrowDown") {
    const j = at(p.prompt + (key === "ArrowUp" ? -1 : 1), p.seed);
    return j < 0 ? k : j;
  }
  return k;
}
export function first(data) { return { m: "clip_cos", g: data.guidance.findIndex((g) => Number(g) === 7.5), k: 0 }; }
/** On its own: every pair in turn at guidance 7.5, then the next measure. */
export function tour(data) {
  const g = data.guidance.findIndex((x) => Number(x) === 7.5), out = [];
  for (const m of MEASURES) for (let k = 0; k < data.pairs.length; k++) out.push({ m, g, k });
  return out;
}

// ---------------------------------------------------------------- reading view: when the plate moves on its own
/** The plate is in reading view, and moves on its own, while the part of it on screen (`seen`, in
 *  pixels) is at least a quarter of its height or at least 40% of the screen's height, whichever is
 *  less: a plate taller than a phone's screen counts once it fills most of that screen. */
export function inReadingView(seen, height, screen) {
  return seen > 0 && seen >= Math.min(0.25 * height, 0.4 * screen);
}
/** The shares of the plate on screen at which the page's observer reports, every 1%, so a tall plate's
 *  crossing into or out of reading view is seen within a few dozen pixels. */
export const VIEW_STEPS = Array.from({ length: 101 }, (_, i) => i / 100);
