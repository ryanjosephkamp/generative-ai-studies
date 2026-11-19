// The pure model of chapter VII's live plate "fix-pairs" (no DOM; Node imports it too). Each of the 55
// distinct April MusicLDM clips is paired with the rerun's clip at the same setting and seed (made with
// the fix), and both are measured as the rerun's analysis measured them: the spectral centroid, the
// loudness, the share of samples within 1% of full scale, and the RMS. Every number shown is one of those
// measurements, or a count or median of them; the sentences are functions of these numbers.

export const KIND = "fix-pairs";
export const MEASURES = [
  { id: "centroid", label: "Centroid", col: "centroid_hz", unit: "Hz", scale: 1, places: 0, word: "centroid" },
  { id: "lufs", label: "Loudness", col: "lufs", unit: "LUFS", scale: 1, places: 1, word: "loudness" },
  { id: "clip", label: "Near full scale", col: "frac_ge_099", unit: "%", scale: 100, places: 1, word: "share of samples within 1% of full scale" },
  { id: "rms", label: "RMS", col: "rms", unit: "", scale: 1, places: 4, word: "RMS" },
];
// each group is named for what its clips share or vary: Exp 1's one clip is at the default setting, and Exp 7's
// clips share one step count and guidance (named from its clips, in ordered())
export const GROUPS = [
  { exp: "exp1_baselines", label: "Default" }, { exp: "exp2_step_count", label: "Steps" }, { exp: "exp3_guidance_scale", label: "Guidance" },
  { exp: "exp4_prompt_variation", label: "Prompt" }, { exp: "exp5_duration", label: "Length" }, { exp: "exp7_cross_pipeline", label: "" },
];
/** The legend's words for the two runs: April's by month (the paper dates the original MusicLDM rows to April 2026),
 *  the rerun's from env.json, with its GPU. */
export const aprilLegend = "April 2026, without the fix";
/** On its own, a reading cursor steps from clip to clip, and after a full pass the plate turns to the next measure. */
export const STEP_MS = 1300;
const PROMPT = { techno_baseline: "techno", jazz_piano: "jazz piano", ambient_synth: "ambient synthesizer", rock_guitar: "rock guitar", simple_music: "“Music”" };

// ---------------------------------------------------------------- numbers, rounded as the paper rounds
const group = (digits) => digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
/** Half up after removing float noise (to 10 places), with thousands commas; a value that rounds to zero has no sign. */
export function dec(x, places) {
  const s = Math.abs(Number(x)).toFixed(10);
  const [w, f] = s.split(".");
  const n = BigInt(w + f), drop = 10n ** BigInt(10 - places);
  const q = (2n * n + drop) / (2n * drop);
  let t = q.toString().padStart(places + 1, "0");
  t = places ? `${group(t.slice(0, -places))}.${t.slice(-places)}` : group(t);
  return Number(x) < 0 && q !== 0n ? "−" + t : t;
}
export const measureOf = (id) => MEASURES.find((m) => m.id === id);
/** A clip's value of a measure, in the plate's unit (the share as a percentage). */
export const value = (side, m) => Number(side[m.col]) * m.scale;
/** A value as the plate prints it, with its unit. */
export function fmt(x, m) {
  const t = dec(x, m.places);
  return m.unit === "%" ? `${t}%` : m.unit ? `${t} ${m.unit}` : t;
}
const median = (xs) => { const s = [...xs].sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };

// ---------------------------------------------------------------- the clips, in the plate's order
/** The clips grouped by experiment, in the file's order within each group. */
export function ordered(data) {
  return GROUPS.map((g) => { const clips = data.clips.filter((c) => c.experiment === g.exp); return { ...g, label: g.label || sharedSetting(clips), clips }; }).filter((g) => g.clips.length);
}
/** The step count and guidance a group's clips all share, in words ("200 steps, guidance 7.5"). */
export function sharedSetting(clips) {
  const s = [...new Set(clips.map((c) => `${Number(c.steps)} steps, guidance ${Number(c.guidance).toFixed(1)}`))];
  return s.length === 1 ? s[0] : "";
}
/** A clip's setting and seed in words. */
export function clipName(c) {
  const seed = c.seed_note ? `seed ${c.seed} in the rerun (unseeded in April)` : `seed ${c.seed}`;
  const n = (s) => String(Number(s));
  if (c.experiment === "exp1_baselines") return `the default setting, ${seed}`;
  if (c.experiment === "exp2_step_count") return `${n(c.steps)} steps, ${seed}`;
  if (c.experiment === "exp3_guidance_scale") return `guidance ${Number(c.guidance).toFixed(1)}, ${seed}`;
  if (c.experiment === "exp4_prompt_variation") return `the ${PROMPT[c.prompt]} prompt, ${seed}`;
  if (c.experiment === "exp5_duration") return `${n(c.length)} s, ${seed}`;
  return `the ${PROMPT[c.prompt]} prompt at ${n(c.steps)} steps and guidance ${Number(c.guidance).toFixed(1)}, ${seed}`;
}

/** Counts and medians for one measure over the 55 pairs. */
export function summary(data, m) {
  const a = data.clips.map((c) => value(c.april, m)), r = data.clips.map((c) => value(c.rerun, m));
  const moved = data.clips.filter((c) => c.april[m.col] !== c.rerun[m.col]).length;
  return { n: data.clips.length, moved, up: a.filter((x, i) => r[i] > x).length, down: a.filter((x, i) => r[i] < x).length,
           medA: median(a), medR: median(r), minA: Math.min(...a), maxA: Math.max(...a), minR: Math.min(...r), maxR: Math.max(...r),
           nonzeroA: a.filter((x) => x > 0).length, nonzeroR: r.filter((x) => x > 0).length };
}
/** Every pair's file differs (SHA-256), and its RMS change relative to April, smallest and largest. */
export function headline(data) {
  const ch = data.clips.map((c) => Math.abs(Number(c.rerun.rms) - Number(c.april.rms)) / Number(c.april.rms));
  return { n: data.clips.length, files: data.clips.filter((c) => c.april.sha !== c.rerun.sha).length, minRms: Math.min(...ch), maxRms: Math.max(...ch) };
}

/** The axis for a measure: round steps spanning both runs' values (from 0 for the share and the RMS). */
export function domain(data, m) {
  const xs = data.clips.flatMap((c) => [value(c.april, m), value(c.rerun, m)]);
  let lo = Math.min(...xs), hi = Math.max(...xs);
  if (m.id === "clip" || m.id === "rms") lo = 0;
  const steps = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000];
  for (const st of steps) {
    const a = Math.floor(lo / st) * st, b = Math.ceil(hi / st) * st;
    if ((b - a) / st <= 6) return { lo: a, hi: b === a ? a + st : b, step: st };
  }
  return { lo, hi, step: (hi - lo) / 5 };
}

// ---------------------------------------------------------------- sentences

export function sayHeadline(data) {
  const h = headline(data);
  return `All ${h.n} rerun files differ from their April counterparts (by SHA-256 hash), and every clip's RMS differs from April's by ${dec(100 * h.minRms, 1)}% to ${dec(100 * h.maxRms, 1)}% (the absolute difference between the two RMS levels, divided by the April RMS).`;
}
/** The machine alone: the study's clip at the defaults, made on the new GPU without the fix, against April's. */
export function machineOnly(data) {
  const u = data.unfixed_check, a = data.clips.find((c) => c.label === u.pair);
  return { ...u, change: Math.abs(Number(u.rms) - Number(a.april.rms)) / Number(a.april.rms) };
}
export function sayLimits(data) {
  const u = machineOnly(data);
  return `The two runs differ in GPU and library versions as well as the fix. At the one setting the study made both ways (${u.steps} steps, seed ${u.seed}), the new GPU and libraries without the fix moved the clip's RMS by ${dec(100 * u.change, 3)}%. Why the April clips clipped at high guidance was not examined.`;
}
export function sayMeasure(data, m) {
  const s = summary(data, m);
  if (m.id === "clip") {
    const hit = data.clips.filter((c) => Number(c.april.frac_ge_099) > 0);
    const gs = [...new Set(hit.map((c) => Number(c.guidance)))].sort((a, b) => a - b).map((x) => x.toFixed(1));
    const g7 = data.clips.filter((c) => c.experiment === "exp7_cross_pipeline"), e7 = hit.filter((c) => c.experiment === "exp7_cross_pipeline").length;
    const f09 = data.clips.filter((c) => Number(c.rerun.frac_ge_09) > 0).length;
    const nums = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"];
    const at7 = sharedSetting(g7).replace(", guidance", " and guidance");
    return `In April, ${s.nonzeroA} of the ${s.n} clips had samples within 1% of full scale, all at guidance ${gs.join(" or ")}${e7 ? `, including ${nums[e7] || e7} of the ${nums[g7.length] || g7.length} clips at ${at7}` : ""}, up to ${fmt(s.maxA, m)} of a clip's samples. After the fix, ${s.nonzeroR === 0 ? "none did" : `${s.nonzeroR} did`}, and ${f09 === 0 ? "no clip came within 10% of full scale" : `${f09} came within 10% of full scale`}.`;
  }
  const dir = m.id === "lufs" ? ["louder", "quieter"] : ["higher", "lower"];
  return `${m.label}: all ${s.moved === s.n ? s.n : `but ${s.n - s.moved}`} changed; ${s.down} went ${dir[1]} and ${s.up} ${dir[0]}. The median was ${fmt(s.medA, m)} in April and ${fmt(s.medR, m)} after the fix.`;
}
/** The groups in words, from their clips: the four sweeps, the default setting, and the setting Exp 7's prompts share. */
export function sayGroups(data) {
  const d = data.clips.find((c) => c.experiment === "exp1_baselines"), g7 = data.clips.filter((c) => c.experiment === "exp7_cross_pipeline");
  const nums = ["no", "one", "two", "three", "four", "five"];
  return `The groups are the study's sweeps of steps, guidance, prompt, and length; the default setting (${Number(d.steps)} steps, guidance ${Number(d.guidance).toFixed(1)}, ${Number(d.length)} s, the ${PROMPT[d.prompt]} prompt); and ${nums[g7.length] || g7.length} prompts at ${sharedSetting(g7).replace(", guidance", " and guidance")}.`;
}
/** One clip's pair, every measure. */
export function sayClip(c) {
  const side = (x) => list(MEASURES.map((m) => `${m.word === "share of samples within 1% of full scale" ? "near full scale" : m.word} ${fmt(value(x, m), m)}`));
  return `${cap(clipName(c))}. April: ${side(c.april)}. After the fix: ${side(c.rerun)}.`;
}
/** One short sentence for a screen reader when the reader moves to a clip or changes the measure. */
export function sayShort(c, m) { return `${cap(clipName(c))}: ${m.word}, ${fmt(value(c.april, m), m)} in April, ${fmt(value(c.rerun, m), m)} after the fix.`; }
export function sayMeasureShort(data, m) { const s = summary(data, m); return `${m.label}: median ${fmt(s.medA, m)} in April, ${fmt(s.medR, m)} after the fix.`; }

function list(xs) { return xs.length <= 1 ? xs.join("") : xs.length === 2 ? `${xs[0]} and ${xs[1]}` : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`; }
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
