// The lr-drawdown plate's model (chapter I): Experiment 3's learning-rate schedules, computed from their
// settings in scripts/kamp_hw4_3.py, and the sentences and readouts the plate shows. No DOM; the view and
// tools/ga/lr-drawdown.check.mjs import the same functions, so what the page shows is what was checked.
//
// Batches are numbered 1 to N (N = 938, one epoch at batch size 64). The scheduler steps after every batch,
// so batch b trains at the rate after b - 1 steps: lr0 times factor(b - 1). This is the "rate used on each
// batch" that paper/make_numbers.py sums. The running sum through batch b, in batches at the starting rate,
// is the sum of factor(i) for i from 0 to b - 1.

export const ORDER = ["none", "step", "exponential", "cosine", "linear"];
export const SCHEDULES = ["step", "exponential", "cosine", "linear"];
export const NAME = { none: "Constant", step: "Step", exponential: "Exponential", cosine: "Cosine", linear: "Linear" };
export const LOWER = { none: "the constant rate", step: "step decay", exponential: "exponential decay", cosine: "cosine decay", linear: "linear decay" };

// ------------------------------------------------------------------------------------------ rounding
/** Half-up rounding of a number's 9-place decimal form, as the paper's dec() does, as a string. */
export function dec(x, places) {
  if (!Number.isFinite(x)) throw new Error(`not a number: ${x}`);
  const neg = x < 0;
  let s = Math.abs(x).toFixed(9);
  let [ip, fp] = s.split(".");
  if (places >= 9) return (neg ? "-" : "") + ip + "." + fp + "0".repeat(places - 9);
  const keep = fp.slice(0, places), next = fp.charCodeAt(places) - 48;
  let digits = (ip + keep).split("").map(Number);
  if (next >= 5) {
    let k = digits.length - 1;
    while (k >= 0) { if (digits[k] === 9) { digits[k] = 0; k--; } else { digits[k]++; break; } }
    if (k < 0) digits.unshift(1);
  }
  const n = digits.length - places;
  const out = digits.slice(0, n).join("").replace(/^0+(?=\d)/, "") + (places ? "." + digits.slice(n).join("") : "");
  const isZero = /^[0.]+$/.test(out);
  return (neg && !isZero ? "-" : "") + out;
}
export const pct = (x, places = 1) => dec(100 * x, places);
export const thousands = (n) => Math.round(n).toLocaleString("en-US");
const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
/** A rate in scientific form with three significant figures, rounded half up: "2.50 × 10⁻⁵". */
export function sci(x) {
  if (x === 0) return "0";
  let e = Math.floor(Math.log10(Math.abs(x)));
  let m = dec(x / 10 ** e, 2);
  if (Math.abs(parseFloat(m)) >= 10) { e += 1; m = dec(x / 10 ** e, 2); }
  if (Math.abs(parseFloat(m)) < 1) { e -= 1; m = dec(x / 10 ** e, 2); }
  return `${m} × 10${String(e).split("").map((c) => SUP[c]).join("")}`;
}
/** The same value as plain text for a screen reader: "2.50 times 10 to the minus 5". */
export function sciWords(x) {
  const s = sci(x);
  if (s === "0") return "0";
  const [m, p] = s.split(" × 10");
  const e = p.split("").map((c) => Object.keys(SUP).find((k) => SUP[k] === c)).join("");
  return `${m} times 10 to the ${e.startsWith("-") ? "minus " + e.slice(1) : e}`;
}

// ------------------------------------------------------------------------------------------ the schedules
/** The rate multiplier the schedule gives after i scheduler steps (the rate batch i + 1 trains at). */
export function factor(s, i, N) {
  switch (s.id) {
    case "none": return 1;
    case "step": return s.gamma ** Math.floor(i / s.every);
    case "exponential": return s.gamma ** i;
    case "cosine": return s.eta_min + (1 - s.eta_min) * (1 + Math.cos((Math.PI * i) / N)) / 2;
    case "linear": return s.start + ((s.end - s.start) * Math.min(i, N)) / N;
    default: throw new Error(`unknown schedule ${s.id}`);
  }
}

const cache = new WeakMap();
/** Every batch's multiplier (f[b - 1] for batch b) and the running sums (cum[b] through batch b). */
export function series(data, s) {
  let m = cache.get(data);
  if (!m) { m = {}; cache.set(data, m); }
  if (m[s.id]) return m[s.id];
  const N = data.batches, f = new Float64Array(N), cum = new Float64Array(N + 1);
  for (let i = 0; i < N; i++) { f[i] = factor(s, i, N); cum[i + 1] = cum[i] + f[i]; }
  return (m[s.id] = { f, cum, total: cum[N] });
}
export const byId = (data, id) => data.schedules.find((s) => s.id === id);
export const clampBatch = (data, b) => Math.max(1, Math.min(data.batches, Math.round(b)));

/** The batch by which the schedule has summed `share` of its whole-epoch sum (as make_numbers.py finds it). */
export function shareBatch(data, s, share) {
  const { cum, total } = series(data, s);
  for (let b = 1; b <= data.batches; b++) if (cum[b] >= share * total) return b;
  return data.batches;
}
/** The first batch after which `a` has summed more than `b` and stays ahead to the end, or null. */
export function overtakes(data, a, b) {
  const A = series(data, a).cum, B = series(data, b).cum;
  let at = null;
  for (let k = 1; k <= data.batches; k++) {
    if (A[k] > B[k]) { if (at === null) at = k; } else at = null;
  }
  return at;
}

// ------------------------------------------------------------------------------------------ readouts
/** One schedule at one batch: the rate it trains at, as a multiple of the start, and the sum so far. */
export function read(data, s, b) {
  const { f, cum, total } = series(data, s);
  return {
    rate: data.lr0 * f[b - 1], times: f[b - 1], sum: cum[b], total, share: total / data.batches,
    rateText: sci(data.lr0 * f[b - 1]), timesText: dec(f[b - 1], 3), sumText: dec(cum[b], 1),
    shareText: pct(total / data.batches, s.id === "none" ? 0 : 1),
  };
}
/** The setting each schedule was run with, in words. */
export function setting(data, s) {
  switch (s.id) {
    case "none": return `${sci(data.lr0)} throughout`;
    case "step": return `halve every ${s.every} batches`;
    case "exponential": return `× ${dec(s.gamma, 2)} after every batch`;
    case "cosine": return `cosine to ${dec(s.eta_min, 0)} after batch ${data.batches}`;
    case "linear": return `linear to ${dec(s.end, 1)}× after batch ${data.batches}`;
    default: return "";
  }
}

/** The same setting, shortened for a phone's width. */
export function settingShort(data, s) {
  switch (s.id) {
    case "none": return "flat";
    case "step": return `½ every ${s.every}`;
    case "exponential": return `× ${dec(s.gamma, 2)} a batch`;
    case "cosine": return `to ${dec(s.eta_min, 0)} after batch ${data.batches}`;
    case "linear": return `to ${dec(s.end, 1)}× after batch ${data.batches}`;
    default: return "";
  }
}

/** The running sums at batch b as text: one decimal, or more where two that differ would print alike. */
/** Whether exponential decay, at batch b, is still short of 90% of its whole-epoch sum but would print as 90% at one
 * decimal: the batch where the plate prints its sums at more places. */
export function nearNinety(data, b) {
  const { cum, total } = series(data, byId(data, "exponential")), x = cum[b] / total;
  return x < 0.9 && parseFloat(pct(x, 1)) >= 90;
}
/** One precision for the row of sums at batch b, which the readout, the sentence, and the announcement share: the
 * fewest places, up to 3, at which every pair that differs prints differently; and where exponential decay is
 * near 90%, at least 2, and as many as the printed sum needs to stay below 90% of the printed total. */
export function rowPlaces(data, b) {
  const ids = data.schedules.map((s) => s.id), v = Object.fromEntries(data.schedules.map((s) => [s.id, series(data, s).cum[b]]));
  const clash = (p) => ids.some((a) => ids.some((c) => a < c && v[a] !== v[c] && dec(v[a], p) === dec(v[c], p)));
  const { total } = series(data, byId(data, "exponential")), wide = nearNinety(data, b);
  const under = (p) => parseFloat(dec(v.exponential, p)) < 0.9 * parseFloat(dec(total, p));
  let p = wide ? 2 : 1;
  while ((p < 3 && clash(p)) || (wide && p < 6 && !under(p))) p++;
  return p;
}
export function sumTexts(data, b) {
  // a value that still prints like a different one is marked ≈ (equal only at this precision)
  const ids = data.schedules.map((s) => s.id), v = Object.fromEntries(data.schedules.map((s) => [s.id, series(data, s).cum[b]]));
  const p = rowPlaces(data, b);
  return Object.fromEntries(ids.map((id) => {
    const t = dec(v[id], p), near = ids.some((c) => c !== id && v[c] !== v[id] && dec(v[c], p) === t && Math.abs(v[id] - Math.round(v[id] * 10 ** p) / 10 ** p) > Math.abs(v[c] - Math.round(v[c] * 10 ** p) / 10 ** p));
    return [id, near ? `≈${t}` : t];
  }));
}
/** The slider's value, and the one short announcement after a deliberate move. */
export const valueText = (data, b) => `Batch ${b} of ${thousands(data.batches)}`;
export function short(data, b) {
  const t = sumTexts(data, b);
  return `Batch ${b}. Summed so far: step ${t.step}, exponential ${t.exponential}, cosine ${t.cosine}, linear ${t.linear}, constant ${t.none}.`;
}
export const shortRun = (data, s) => { const m = measured(data, s); return `${NAME[s.id]} run: test MSE ${m.mse}, ${m.inside ? "inside" : "outside"} the replicate range.`; };
/** Each strip's whole-epoch share, for the text beside the drawing. */
export const shareLine = (data, s) => (s.id === "none" ? "whole epoch: the constant rate's own sum" : `whole epoch: ${read(data, s, data.batches).shareText}% of the constant rate's sum`);
/** The captions of the run's own figure. */
export function cropCaption(panel, s) {
  if (panel === "loss") return "Its test loss, measured every 100 batches";
  return s && s.id === "cosine"
    ? "The rate it logged after each update, on a log scale: the panel's batch 0 is the rate after the first update, and the log scale cannot show the final zero"
    : "The rate it logged after each update, on a log scale: the panel's batch 0 is the rate after the first update";
}
export const credit = (s) => `From the study's own figure for this run, ${s.figure.source.split("/").pop()}.`;
/** The panel's image and its words: the run's own figure, its alt text, and the messages while it loads. */
export const panelImage = (s) => s.figure.file;
export const alt = (s, panel) => (panel === "loss" ? `The ${LOWER[s.id]} run's own plot of its test loss, measured every 100 batches.` : `The ${LOWER[s.id]} run's own plot of the learning rate it logged after every update, on a log scale.`);
export const LOADING = "Loading the run's figure…";
export const LOAD_FAILED = "The run's figure could not load.";
/** Where the strip's marks sit at batch b, for a strip of width PW between heights TOP (rate 1) and BOT (rate 0):
 * the finger's line, the point on the running-sum rule, and the share the rule ends at. */
export function marks(data, s, b, PW, TOP, BOT) {
  const { cum, total } = series(data, s), N = data.batches;
  return { x: stripX(b, N, PW), ruleY: stripY(cum[b] / N, TOP, BOT), endX: stripX(N, N, PW), endY: stripY(total / N, TOP, BOT), share: `${read(data, s, N).shareText}%` };
}
/** Where a crop of the run's figure sits in its window, as CSS percentages of the window. */
export function cropStyle(F, box) {
  return { width: (100 * F.w) / box.w, left: (-100 * box.x) / box.w, top: (-100 * box.y) / box.h, aspect: `${box.w} / ${box.h}` };
}
/** The strips' drawing: batch k's left edge (k = 0 to N) across a width, and a rate multiple's height. */
export const stripX = (k, N, width) => (width * k) / N;
export const stripY = (v, top, bottom) => bottom - (bottom - top) * v;
export const FAIL = "The live plate could not load its data.";
export const usable = (d) => !!(d && Array.isArray(d.schedules) && d.schedules.length === 5 && d.batches > 0 && d.lr0 > 0 && Array.isArray(d.replicates) && d.replicates.length);
/** The line under the strips: the unit of every sum, and what the ≈ before a sum means. */
export const unitLine = (data) => `Sums are in batches at the starting rate, ${sci(data.lr0)}. A sum marked ≈ prints like another row's but is not equal to it.`;
export const STILL = "Motion is reduced, so the plate does not sweep on its own. Drag across the strips or use the arrow keys on the batch scale.";

// ------------------------------------------------------------------------------------------ the measured runs
export function replicates(data) {
  const v = data.replicates.map((r) => r.test_mse);
  return { n: v.length, mean: v.reduce((a, b) => a + b, 0) / v.length, lo: Math.min(...v), hi: Math.max(...v) };
}
/** One run's measured values, and where its test MSE sits against the seven replicates. */
export function measured(data, s) {
  const R = replicates(data), m = s.measured;
  const rel = m.test_mse / R.mean - 1, inside = R.lo <= m.test_mse && m.test_mse <= R.hi;
  const isRep = data.replicates.some((r) => r.run === s.run);
  // where the run's test MSE and the replicate mean print alike at four places, the sentence prints both at five
  const p = dec(m.test_mse, 4) === dec(R.mean, 4) && m.test_mse !== R.mean ? 5 : 4;
  return {
    mse: dec(m.test_mse, 4), train: dec(m.train_last100, 4), seconds: dec(m.seconds, 0),
    rel, relText: pct(Math.abs(rel)), side: rel >= 0 ? "above" : "below", inside, isRep,
    repMean: dec(R.mean, 4), repLo: dec(R.lo, 4), repHi: dec(R.hi, 4), repN: R.n,
    places: p, mseSay: dec(m.test_mse, p), repMeanSay: dec(R.mean, p),
  };
}
/** The sentence under the measured run. */
export function sayMeasured(data, s) {
  const m = measured(data, s);
  const where = m.inside ? `inside the replicate range, ${m.repLo} to ${m.repHi}` : `outside the replicate range, ${m.repLo} to ${m.repHi}`;
  const who = s.id === "none" ? "The constant-rate run, one of the seven replicates," : `The ${LOWER[s.id]} run`;
  return `${who} reached a test MSE of ${m.mseSay} after the epoch, ${m.relText}% ${m.side} the replicate mean of ${m.repMeanSay} and ${where}. Its training loss over the last 100 batches was ${m.train}.`;
}

// ------------------------------------------------------------------------------------------ the sentence at a batch
export function facts(data) {
  const S = Object.fromEntries(data.schedules.map((s) => [s.id, s]));
  return {
    exp90: shareBatch(data, S.exponential, 0.9),
    linPassesCos: overtakes(data, S.linear, S.cosine),
  };
}
/** Before exponential decay reaches 90% of its whole-epoch sum: how much of that sum it has spent, with the
 * sum named (about 99.99 batches at the starting rate, so a share and a sum print nearly alike). Where one
 * decimal would round the share up to 90%, the sentence gives the sum and the total instead, at the row's
 * precision (rowPlaces), the same the readout and the sentence before it use. */
export function earlyLine(data, b) {
  const e = read(data, byId(data, "exponential"), b), x = e.sum / e.total;
  if (!nearNinety(data, b)) return `Exponential decay has already summed ${pct(x, 1)}% of its whole-epoch sum of ${dec(e.total, 2)}.`;
  const p = rowPlaces(data, b);
  return `Exponential decay has already summed ${dec(e.sum, p)} of its whole-epoch sum of ${dec(e.total, p)}, just under 90%.`;
}
/** What the drawdown shows at batch b, as one or two sentences. */
export function say(data, b) {
  const S = Object.fromEntries(data.schedules.map((s) => [s.id, s]));
  const F = facts(data), N = data.batches;
  const r = Object.fromEntries(data.schedules.map((s) => [s.id, read(data, s, b)]));
  const e = r.exponential;
  if (b === N) {
    return `Over the whole epoch, the schedules sum to ${r.step.shareText}% of the constant rate's ${thousands(N)} for step decay, ${r.exponential.shareText}% for exponential, ${r.cosine.shareText}% for cosine, and ${r.linear.shareText}% for linear.`;
  }
  const t = sumTexts(data, b);
  const first = `By batch ${b}, the constant rate has summed ${t.none} batches at the starting rate; step decay has summed ${t.step}, exponential ${t.exponential}, cosine ${t.cosine}, and linear ${t.linear}.`;
  if (b < F.exp90) return `${first} ${earlyLine(data, b)}`;
  if (F.linPassesCos !== null && b < F.linPassesCos) return `${first} Exponential decay spent 90% of its whole-epoch sum by batch ${F.exp90}, and cosine decay is still ahead of linear.`;
  if (F.linPassesCos !== null) return `${first} Linear decay passed cosine at batch ${F.linPassesCos} and stays ahead to the end.`;
  return first;
}
/** The short line at the batch readout. */
export const batchLine = (data, b) => `of ${thousands(data.batches)}`;

// ------------------------------------------------------------------------------------------ motion
/** While the plate sweeps on its own, the sentence under it changes at most once every SAY_BEAT seconds (and at
 * once at either end), so it can be read; it names its own batch. Any other time, it follows the finger. */
export const SAY_BEAT = 3;
export const sayDue = (auto, since, b, N) => !auto || b === 1 || b === N || since >= SAY_BEAT;
/** The auto sweep: down the epoch in `T.down` seconds, a hold, back in `T.back`, a hold, and again. */
export const T = { down: 15, holdEnd: 3.2, back: 3.5, holdStart: 1.6 };
export function sweep(t, N) {
  const L = T.down + T.holdEnd + T.back + T.holdStart, u = ((t % L) + L) % L;
  const ease = (x) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);
  if (u < T.down) return 1 + Math.round((N - 1) * (u / T.down));
  if (u < T.down + T.holdEnd) return N;
  if (u < T.down + T.holdEnd + T.back) return 1 + Math.round((N - 1) * (1 - ease((u - T.down - T.holdEnd) / T.back)));
  return 1;
}

// ------------------------------------------------------------------------------------------ inks
/** WCAG contrast between two #rrggbb colors. */
export function contrast(a, b) {
  const L = (h) => {
    const c = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const [x, y] = [L(a), L(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}
