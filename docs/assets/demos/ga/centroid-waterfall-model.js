// The pure model of chapter VII's live plate "centroid-waterfall" (no DOM; Node imports it too).
// The data file holds every sweep clip's spectral centroid as the study's CSV writes it (hundredths
// of a hertz). Means, spreads, and ranges are computed here in exact integer hundredths and rounded
// half up as the paper rounds; the variance shares and the pooled spread follow the study's own
// formulas (hw15_consolidation.py, hw15_analysis_utils.one_way_effect_sizes) in floating point. The
// sentences the plate shows are functions of those numbers, so the check can hold every one of them
// to the study.

export const KIND = "centroid-waterfall";
/** The shape each seed's mark takes, in the order the study ran the seeds. */
export const SEED_SHAPES = ["circle", "diamond", "triangle"];
/** The axis: every sweep clip's centroid lies between 0 and this many hertz. */
export const AXIS_MAX = 5000;
export const AXIS_STEP = 1000;
/** On its own, the plate shows one sweep and pipeline for this long, then moves to the next. */
export const TOUR_MS = 5600;
/** The order the plate tours in on its own: guidance first (the clearest contrast), then the prompts. */
export const TOUR_SWEEPS = ["guidance", "prompt", "steps", "length"];
/** The label weights of a numeric sweep's five rows: a waterfall, light to heavy as the setting grows. */
export const WEIGHTS = [260, 390, 520, 650, 780];
export const PROMPT_WEIGHT = 560;
/** ...and their sizes, in pixels: each line of a waterfall is set a little larger than the last. */
export const SIZES = [15, 16.5, 18, 19.5, 21];
export const PROMPT_SIZE = 17;

// ---------------------------------------------------------------- exact numbers

/** "1914.34" or "1695.7" as an integer number of hundredths; throws on anything else. */
export function centi(s) {
  const m = /^(-?)(\d+)(?:\.(\d{1,2}))?$/.exec(String(s));
  if (!m) throw new Error(`not a centroid with at most two decimals: ${s}`);
  const v = Number(m[2]) * 100 + Number((m[3] || "").padEnd(2, "0"));
  return m[1] ? -v : v;
}

const group = (digits) => digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");

/** num / den rounded half up (away from zero) to `places` decimals, with thousands commas. Integers in, exact. */
export function ratio(num, den, places, opts = {}) {
  if (den <= 0 || !Number.isInteger(num) || !Number.isInteger(den)) throw new Error("ratio needs integers");
  const neg = num < 0, a = BigInt(Math.abs(num)) * 10n ** BigInt(places), d = BigInt(den);
  const q = (2n * a + d) / (2n * d);
  let s = q.toString().padStart(places + 1, "0");
  s = places ? `${group(s.slice(0, -places))}.${s.slice(-places)}` : group(s);
  // a value that rounds to zero prints without a sign
  if (q === 0n) return s;
  return neg ? "−" + s : (opts.sign ? "+" : "") + s;
}

/** A float rounded half up as the paper's dec() does: first to 10 places (float noise off), then to `places`. */
export function dec(x, places, opts = {}) {
  if (!Number.isFinite(x)) throw new Error("dec needs a number");
  const s = Math.abs(x).toFixed(10);
  const [w, f] = s.split(".");
  const n = BigInt(w + f), drop = 10n ** BigInt(10 - places);
  const q = (2n * n + drop) / (2n * drop);
  let t = q.toString().padStart(places + 1, "0");
  t = places ? `${group(t.slice(0, -places))}.${t.slice(-places)}` : group(t);
  if (x < 0 && q !== 0n) return "−" + t;
  return (opts.sign && q !== 0n ? "+" : "") + t;
}

const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
/** A p-value as the paper prints it: below 0.001 as a power of ten, below 0.1 to two significant figures, else two decimals. */
export function pval(p) {
  const x = Number(p);
  if (!(x >= 0 && x <= 1)) throw new Error(`not a p-value: ${p}`);
  if (x < 0.001) {
    const [mant, ex] = x.toExponential(1).split("e");
    return `${mant}×10${String(Number(ex)).split("").map((c) => SUP[c]).join("")}`;
  }
  if (x < 0.1) {
    // two significant figures, half up on the decimal digits the file holds
    const places = 1 - Math.floor(Math.log10(x));
    return halfUpString(String(x), places);
  }
  return halfUpString(String(x), 2);
}
function halfUpString(s, places) {
  if (/e/i.test(s)) s = Number(s).toFixed(20).replace(/0+$/, "");
  const [w, f = ""] = s.split(".");
  const digits = BigInt(w + f.padEnd(places + 1, "0").slice(0, places + 1));
  const q = (digits + 5n) / 10n;
  const t = q.toString().padStart(places + 1, "0");
  return places ? `${t.slice(0, -places)}.${t.slice(-places)}` : t;
}

// ---------------------------------------------------------------- the data, shaped

export function pipelineOf(data, id) { return data.pipelines.find((p) => p.id === id); }
export function sweepOf(data, key) { return data.sweeps.find((s) => s.key === key); }

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
/** "2026-04-10" as "April 10, 2026". */
export function usDate(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  return `${MONTHS[m - 1]} ${d}, ${y}`;
}
/** The short form on a control: "Apr. 10, 2026". */
export function shortDate(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  const mon = MONTHS[m - 1];
  return `${mon.length > 5 ? mon.slice(0, 3) + "." : mon} ${d}, ${y}`;
}
export function gpuText(p) { return p.gpu ? `an ${p.gpu}` : "a Colab GPU whose type was not logged"; }
export function gpuShort(p) { return p.gpu ? p.gpu.replace(/^NVIDIA /, "") : "GPU not logged"; }

/** Which setting of a sweep is the pipeline's default, or -1 when none of the five is. */
export function defaultIndex(sweep, pipe) {
  if (sweep.key === "prompt") return sweep.settings.findIndex((s) => s.v === "techno_baseline");
  const want = Number(pipe.defaults[sweep.key]);
  return sweep.settings.findIndex((s) => Number(s.v) === want);
}

/** A row's name as the plate sets it: "10 steps", "guidance 1.0", "jazz piano", "2.5 s". */
export function settingName(sweep, i) {
  const s = sweep.settings[i];
  if (sweep.key === "steps") return `${s.label} steps`;
  if (sweep.key === "guidance") return `guidance ${s.label}`;
  if (sweep.key === "length") return `${s.label} s`;
  return s.label;
}
/** A row's label in the waterfall: the setting's value, set large, and its unit, set small. */
export function settingLabel(sweep, i) {
  const s = sweep.settings[i];
  if (sweep.key === "steps") return { value: s.label, unit: "steps" };
  if (sweep.key === "length") return { value: s.label, unit: "s" };
  return { value: s.label, unit: "" };
}
/** The waterfall's head: what its lines vary. */
export function sweepHead(sweep) {
  return { steps: "Denoising steps", guidance: "Guidance scale", prompt: "Prompt", length: "Requested length" }[sweep.key];
}
/** Guidance 1.0 runs no unconditional pass in any of the three pipelines. */
export function isGuidanceOff(sweep, i) { return sweep.key === "guidance" && Number(sweep.settings[i].v) === 1; }

/** Everything the plate draws and says for one sweep and one pipeline. */
export function view(data, sweepKey, pipeId) {
  const sweep = sweepOf(data, sweepKey), pipe = pipelineOf(data, pipeId);
  const cell = sweep.cells[pipeId];
  const k = sweep.settings.length, nSeeds = data.seeds.length;
  const C = cell.c.map((row) => row.map(centi));
  const sums = C.map((row) => row.reduce((a, b) => a + b, 0));
  const def = defaultIndex(sweep, pipe);
  const rows = sweep.settings.map((s, i) => {
    const vals = C[i], lo = Math.min(...vals), hi = Math.max(...vals);
    return {
      i, name: settingName(sweep, i), label: settingLabel(sweep, i), off: isGuidanceOff(sweep, i), isDefault: i === def,
      weight: sweep.key === "prompt" ? PROMPT_WEIGHT : WEIGHTS[Math.round((i * (WEIGHTS.length - 1)) / Math.max(1, k - 1))],
      size: sweep.key === "prompt" ? PROMPT_SIZE : SIZES[Math.round((i * (SIZES.length - 1)) / Math.max(1, k - 1))],
      prompt: s.prompt || null,
      seeds: data.seeds.map((seed, j) => ({ seed, centi: vals[j], hz: vals[j] / 100, text: ratio(vals[j], 100, 0) })),
      meanCenti: sums[i] / nSeeds, mean: sums[i] / (100 * nSeeds), meanText: ratio(sums[i], 100 * nSeeds, 1),
      lo: lo / 100, hi: hi / 100, spreadCenti: hi - lo, spreadText: ratio(hi - lo, 100, 0),
    };
  });
  const mx = Math.max(...sums), mn = Math.min(...sums);
  const st = stats(C);
  const spreads = rows.map((r) => r.spreadCenti);
  // each seed's change from the first setting to the last (numeric sweeps), one decimal when all are under 100 Hz
  let change = null;
  if (sweep.key !== "prompt") {
    const d = data.seeds.map((_, j) => C[k - 1][j] - C[0][j]);
    const places = Math.max(...d.map(Math.abs)) < 100 * 100 ? 1 : 0;
    change = d.map((x) => ratio(x, 100, places, { sign: true }));
  }
  return {
    sweep, pipe, rows, def, k, nSeeds, n: k * nSeeds,
    meanLo: mn / (100 * nSeeds), meanHi: mx / (100 * nSeeds),
    rangeText: ratio(mx - mn, 100 * nSeeds, 1),
    spreadLoText: ratio(Math.min(...spreads), 100, 0), spreadHiText: ratio(Math.max(...spreads), 100, 0),
    stats: st,
    sdwText: dec(st.sdw, 1), etaPct: dec(100 * st.eta, 0), seedPct: dec(100 * st.seed, 0), restPct: dec(100 * st.rest, 0),
    pAnova: pval(cell.tests.anova_p_holm), pFriedman: pval(cell.tests.friedman_p_exact_holm),
    anovaBelow: Number(cell.tests.anova_p_holm) < 0.05, friedmanBelow: Number(cell.tests.friedman_p_exact_holm) < 0.05,
    change,
  };
}

/**
 * The study's effect sizes on a settings-by-seeds table (rows: settings; columns: seeds), in hertz:
 * eta squared (the settings' share of the total sum of squares), the seeds' share, the rest, the pooled
 * within-setting standard deviation, and omega squared, as hw15_consolidation.py computes them.
 */
export function stats(C) {
  const k = C.length, s = C[0].length, n = k * s;
  const v = C.map((r) => r.map((x) => x / 100));
  const grand = v.flat().reduce((a, b) => a + b, 0) / n;
  const ssTot = v.flat().reduce((a, x) => a + (x - grand) ** 2, 0);
  const setMeans = v.map((r) => r.reduce((a, b) => a + b, 0) / s);
  const seedMeans = v[0].map((_, j) => v.reduce((a, r) => a + r[j], 0) / k);
  const ssB = setMeans.reduce((a, m) => a + s * (m - grand) ** 2, 0);
  const ssSeed = seedMeans.reduce((a, m) => a + k * (m - grand) ** 2, 0);
  const msW = (ssTot - ssB) / (n - k);
  const eta = ssB / ssTot, seed = ssSeed / ssTot;
  return { eta, seed, rest: 1 - eta - seed, sdw: Math.sqrt(msW), omega: (ssB - (k - 1) * msW) / (ssTot + msW),
           range: Math.max(...setMeans) - Math.min(...setMeans) };
}

/** The tour: every sweep with every pipeline, in TOUR_SWEEPS order. */
export function tour(data) {
  const out = [];
  for (const key of TOUR_SWEEPS) for (const p of data.pipelines) out.push({ sweep: key, pipe: p.id });
  return out;
}

/** The scales a reader can pick: fitted to the 15 clips on view, or the whole range of every sweep. */
export const SCALES = [{ id: "fit", label: "Fit these 15 clips" }, { id: "whole", label: "0 to 5,000 Hz" }];
const STEPS = [25, 50, 100, 200, 250, 500, 1000];
/**
 * The axis for a view: { lo, hi, step } in hertz. "whole" is 0 to AXIS_MAX for every view, so pipelines can
 * be compared; "fit" spans the view's own clips with a margin, in round steps, so the seeds' spread and
 * the setting's effect are drawn as large as the plate allows (both at one scale, so their ratio holds).
 */
export function domain(v, mode) {
  if (mode === "whole") return { lo: 0, hi: AXIS_MAX, step: AXIS_STEP };
  const all = v.rows.flatMap((r) => r.seeds.map((s) => s.hz));
  const mn = Math.min(...all), mx = Math.max(...all), pad = Math.max(40, 0.08 * (mx - mn));
  for (const step of STEPS) {
    const lo = Math.max(0, Math.floor((mn - pad) / step) * step), hi = Math.ceil((mx + pad) / step) * step;
    if ((hi - lo) / step <= 6) return { lo, hi, step };
  }
  return { lo: 0, hi: AXIS_MAX, step: AXIS_STEP };
}
/** Where a value sits on an axis, 0 to 1. */
export const at = (hz, d = { lo: 0, hi: AXIS_MAX }) => (hz - d.lo) / (d.hi - d.lo);

/**
 * Marks that would overlap on the rule are lifted above or dropped below it. Takes x positions in
 * pixels and the mark size; returns a vertical offset (in marks) for each: 0 on the rule, -1 above, +1 below.
 */
export function lanes(xs, size) {
  const order = xs.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0]);
  const out = new Array(xs.length).fill(0);
  let last = [-Infinity, -Infinity, -Infinity]; // the last x placed on lanes 0, -1, +1
  const laneKeys = [0, -1, 1];
  for (const [x, i] of order) {
    let pick = laneKeys.find((L, li) => x - last[li] >= size);
    if (pick === undefined) pick = laneKeys[last.indexOf(Math.min(...last))];
    out[i] = pick;
    last[laneKeys.indexOf(pick)] = x;
  }
  return out;
}

// ---------------------------------------------------------------- sentences

/** The pipeline's control label and its full description. */
export function pipeLabel(p) { return { name: p.name, sub: `${shortDate(p.date)} · ${gpuShort(p)}` }; }
export function sayPipeline(p) {
  const d = p.defaults;
  return `${p.name} (${p.checkpoint}) ran on ${usDate(p.date)}, on ${gpuText(p)}. Its defaults: ${d.steps} steps, ${d.length} s, guidance ${d.guidance}.`;
}

/** What the plate shows, in one sentence. */
export function sayWhat(v) {
  const sw = v.sweep.key === "prompt" ? "five prompts" : v.sweep.key === "steps" ? "five step counts" : v.sweep.key === "guidance" ? "five guidance scales" : "five requested lengths";
  const held = v.sweep.key === "prompt" ? "" : ", the techno prompt";
  return `${v.pipe.name} at ${sw}${held}, with seeds ${listOf(v.rows[0].seeds.map((s) => s.seed))} at each: ${v.n} clips, one mark per clip.`;
}

/** The comparison the plate is for: the means' range against the seeds' spread at one setting. */
export function sayCompare(v) {
  const span = v.spreadLoText === v.spreadHiText ? `is ${v.spreadLoText} Hz at every setting` : `ranges from ${v.spreadLoText} Hz to ${v.spreadHiText} Hz across the five settings`;
  return `The five means span ${v.rangeText} Hz. The three seeds' span at a single setting ${span}; the standard deviation between seeds, pooled over the five settings, is ${v.sdwText} Hz.`;
}

/** What a sweep changes, in a word or two: "the step count", "the guidance scale", "the prompt", "the length". */
export function settingWord(sweep) {
  return `the ${sweep.key === "prompt" ? "prompt" : sweep.key === "steps" ? "step count" : sweep.key === "guidance" ? "guidance scale" : "length"}`;
}

/** The shares of the centroid's variation. */
export function sayShares(v) {
  const what = settingWord(v.sweep).slice(4);
  return `Of the centroid's variation across these ${v.n} clips, the ${what} accounts for ${v.etaPct}%, the seeds for ${v.seedPct}%, and neither for ${v.restPct}%.`;
}

/** The study's own tests, Holm-adjusted over its 12 centroid tests. */
export function sayTests(v, nTests) {
  const both = v.anovaBelow && v.friedmanBelow, none = !v.anovaBelow && !v.friedmanBelow;
  const tail = both ? "both below 0.05" : none ? "neither below 0.05" : v.anovaBelow ? "only the ANOVA's below 0.05" : "only Friedman's below 0.05";
  return `The study's tests, Holm-adjusted over its ${nTests} centroid tests: ANOVA p ${v.pAnova}, exact Friedman p ${v.pFriedman} (${tail}).`;
}

/** Each seed's change from the first setting to the last (numeric sweeps only). */
export function sayChange(v) {
  if (!v.change) return "The prompts have no order, so their means are not joined by a line.";
  const first = v.sweep.settings[0].label, last = v.sweep.settings[v.k - 1].label;
  const unit = v.sweep.key === "steps" ? " steps" : v.sweep.key === "length" ? " s" : "";
  const parts = v.rows[0].seeds.map((s, j) => `${v.change[j]} Hz with seed ${s.seed}`);
  return `From ${first} to ${last}${unit}, the centroid changed by ${listOf(parts)}.`;
}

/** The note on the default: which row it is, or that the sweep left it out. */
export function sayDefault(v) {
  const d = v.pipe.defaults;
  if (v.def >= 0) return `The row marked “default” is ${v.pipe.name}'s default; every other row changes only this one setting from it.`;
  return `${v.pipe.name}'s default guidance, ${d.guidance}, was not one of the five settings.`;
}

/** One row, read: its three seeds, their mean, and their spread. */
export function sayRow(v, i) {
  const r = v.rows[i];
  const name = r.off ? `${cap(r.name)} (guidance off)` : cap(r.name);
  const seeds = listOf(r.seeds.map((s) => `seed ${s.seed} at ${s.text} Hz`));
  const def = r.isDefault ? ` This is ${v.pipe.name}'s default.` : "";
  // the full prompt, unless the row's name already is the whole prompt (“Music”)
  const prompt = r.prompt && `“${r.prompt}”` !== r.name ? ` The prompt: “${r.prompt}”.` : "";
  return `${name}: ${seeds}. Their mean is ${r.meanText} Hz, and they span ${r.spreadText} Hz.${def}${prompt}`;
}

/** One short sentence for a screen reader when the reader changes the view. */
export function sayViewShort(v) {
  return `${v.pipe.name}, ${v.sweep.label.toLowerCase()} sweep: the five means span ${v.rangeText} Hz; the setting accounts for ${v.etaPct}% of the variation, the seeds for ${v.seedPct}%.`;
}
/** The sentence for a screen reader when the reader moves to a setting: the three seeds' values, their mean, and their span. */
export function sayRowShort(v, i) {
  const r = v.rows[i];
  return `${cap(r.name)}${r.off ? ", guidance off" : ""}: ${listOf(r.seeds.map((s) => `seed ${s.seed} at ${s.text} Hz`))}; mean ${r.meanText} Hz, span ${r.spreadText} Hz.`;
}
/** The sentence for a screen reader when the reader changes the scale. */
export function sayScale(id, v) {
  const d = domain(v, id);
  return id === "whole" ? `Scale: 0 to ${ratio(AXIS_MAX, 1, 0)} Hz, the same for every sweep and pipeline.` : `Scale: fitted to these 15 clips, ${ratio(d.lo, 1, 0)} to ${ratio(d.hi, 1, 0)} Hz.`;
}

/** The legend's words for each mark. */
export function sayMarks(seeds) {
  return seeds.map((s, j) => ({ seed: s, shape: SEED_SHAPES[j], text: `seed ${s}` }));
}

export function listOf(xs) {
  if (xs.length <= 1) return xs.join("");
  if (xs.length === 2) return `${xs[0]} and ${xs[1]}`;
  return `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`;
}
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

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
