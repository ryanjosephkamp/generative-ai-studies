// The model behind Chapter IX's live plate "The margin change, split between the true caption and the false captions". Between two
// levels, a photo's margin changes by the true caption's change minus the best false caption's change.
// The true caption is the same in both arms; in the fixed arm, the false captions are the same at both
// levels, so the margin changes by the true caption's change alone; in the far arm, they are drawn from
// each level, so their fall is added on. Every photo's change is laid out as one line of a galley: a
// solid rule for the true caption's change, then leader dots for the far arm's false captions' fall,
// ending at the far arm's change. This module computes those parts, their means and the far arm's
// share as the paper does, rounds as the paper does, and writes every sentence the plate shows, as
// functions of numbers. Pure functions, no DOM: clip-margin-split.js draws them, and
// tools/ga/clip-margin-split.check.mjs holds them to the study's files and the paper.

export const MINUS = "−";
export const START = { model: "laion-l14", step: 0 };

// ---- numbers as the paper prints them --------------------------------------------------------------

/** x rounded half up, as paper/make_numbers.py's dec() does (after rounding to 10 places). */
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
/** A value (make_numbers.py's v): "24.76", "−0.42". */
export const v2 = (x) => dec(x, 2);
/** A signed change (make_numbers.py's sg): "+8.46", "−6.57", "+0.00". */
export const sg2 = (x) => { const s = dec(x, 2); return s.startsWith(MINUS) ? s : `+${s}`; };
/** A photo's change: signed like sg2, but a change that rounds to 0.00 keeps its own sign ("−0.00"). */
export const chg2 = (x) => { if (x === 0) return "0.00"; const s = dec(Math.abs(x), 2); return `${x < 0 ? MINUS : "+"}${s}`; };
/** Does a change round to 0.00 without being 0? Then it is written as plate 4 writes one, not as ±0.00. */
export const tiny = (x) => x !== 0 && dec(Math.abs(x), 2) === "0.00";
/** A photo's change in a sentence: "+1.23", or "a fall of less than 0.01" where it rounds to 0.00. */
export const chgWords = (x) => (x === 0 ? "no change" : tiny(x) ? `a ${x < 0 ? "fall" : "rise"} of less than 0.01` : chg2(x));
/**
 * A photo's change in the docket's narrow column: "+1.23", or "−<0.01" where it rounds to 0.00 (a fall of
 * less than 0.01, as the sentence beside the docket says; the column has no room for the words on a phone).
 */
export const chgCell = (x) => (tiny(x) ? `${x < 0 ? MINUS : "+"}<0.01` : chg2(x));
/** "the margin changes by +1.23", or "the margin falls by less than 0.01" where the change rounds to 0.00. */
const marginWords = (x) => (x === 0 ? "the margin does not change" : tiny(x) ? `the margin ${x < 0 ? "falls" : "rises"} by less than 0.01` : `the margin changes by ${chg2(x)}`);
/** A share in whole percent (make_numbers.py's pct). */
export const pct0 = (x) => dec(100 * x, 0);

// ---- the data, shaped ----------------------------------------------------------------------------------

export function shape(data) {
  const li = Object.fromEntries(data.levels.map((L, i) => [L, i]));
  const byId = Object.fromEntries(data.photos.map((p) => [p.id, p]));
  return { data, li, byId };
}
export const modelOf = (S, key) => S.data.models.find((m) => m.key === key);
export const stepOf = (S, i) => { const [a, b] = S.data.steps[i]; return { i, from: a, to: b, a: S.li[a], b: S.li[b] }; };

/**
 * One photo's split for a step, or null where it lacks a caption at either level: t, the true caption's
 * change (both arms); dFix and dFar, the best false caption's change in each arm; and the margin's
 * change in each arm, mFix = t − dFix and mFar = t − dFar. f = −dFar is the far arm's false captions'
 * fall, the part the far arm adds to the true caption's change.
 */
export function split(S, p, model, i) {
  const st = stepOf(S, i);
  const ta = p.true[model][st.a], tb = p.true[model][st.b];
  if (ta === null || tb === null) return null;
  const t = tb - ta, dFix = p.fixed[model][st.b] - p.fixed[model][st.a], dFar = p.far[model][st.b] - p.far[model][st.a];
  return { id: p.id, t, dFix, dFar, f: -dFar, mFix: t - dFix, mFar: t - dFar };
}
/** The step's photos, from the true caption's largest rise down (the galley's order). */
export function rows(S, model, i) {
  const out = [];
  for (const p of S.data.photos) { const s = split(S, p, model, i); if (s) out.push(s); }
  return out.sort((x, y) => y.t - x.t || (x.id < y.id ? -1 : 1));
}
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
/**
 * The step's means, and the far arm's share as paper/make_numbers.py computes it: the mean fall of the
 * best false caption over the mean rise of the margin (−mean dFar / mean mFar).
 */
export function means(rs) {
  const t = mean(rs.map((r) => r.t)), dFix = mean(rs.map((r) => r.dFix)), dFar = mean(rs.map((r) => r.dFar));
  const mFix = mean(rs.map((r) => r.mFix)), mFar = mean(rs.map((r) => r.mFar));
  return { n: rs.length, t, dFix, dFar, f: -dFar, mFix, mFar, share: -dFar / mFar };
}
/** The study's paired contrast of a measure in an arm for this step, or null (the whole climb has none). */
export function contrastOf(S, model, arm, metric, i) {
  const st = stepOf(S, i);
  return S.data.contrasts.find((c) => c.model === model && c.arm === arm && c.metric === metric && c.from === st.from && c.to === st.to) || null;
}

/** The galley's axis: whole logits around every part of every photo's change at every model and step. */
export function axis(S) {
  let lo = 0, hi = 0;
  for (const m of S.data.models) for (let i = 0; i < S.data.steps.length; i++) for (const r of rows(S, m.key, i)) {
    lo = Math.min(lo, r.t, r.mFar, r.mFix); hi = Math.max(hi, r.t, r.mFar, r.mFix);
  }
  return { lo: Math.floor(lo), hi: Math.ceil(hi) };
}
/** The leader dots from the end of the true caption's rule to the far arm's change, at a pitch in logits. */
export function leaders(from, to, pitch) {
  const n = Math.floor(Math.abs(to - from) / pitch);
  const s = Math.sign(to - from);
  return Array.from({ length: n }, (_, k) => from + s * (k + 0.5) * pitch);
}

// ---- reading order ------------------------------------------------------------------------------------

export function move(ids, id, key) {
  const i = ids.indexOf(id);
  if (i < 0) return ids[0];
  if (key === "ArrowDown" || key === "ArrowRight") return ids[Math.min(ids.length - 1, i + 1)];
  if (key === "ArrowUp" || key === "ArrowLeft") return ids[Math.max(0, i - 1)];
  if (key === "Home") return ids[0];
  if (key === "End") return ids[ids.length - 1];
  return id;
}
/** Where a photo's line sits in the galley, for the Previous and Next buttons: "12 of 95". */
export function position(rs, id) {
  const k = rs.findIndex((r) => r.id === id);
  return { k, n: rs.length, first: k <= 0, last: k === rs.length - 1, text: k < 0 ? "" : `line ${k + 1} of ${rs.length}` };
}
/** The status line: while the plate reads on its own, and once the reader has it (a touch only taps: a drag scrolls the page). */
export const STATUS = { tour: "Reading a few lines of each step on its own · tap a line to take over", touched: "Tap a line, or step with Previous and Next or the arrow keys, to read another photo." };
/** The two buttons under the galley, for a reader on a phone, where the lines are 3 pixels apart. */
export const STEP_BUTTONS = { prev: "Previous photo", next: "Next photo" };
/** The plate's own reading: the photo with the largest share of false-caption fall, the median line, and the largest rise. */
export function tour(rs) {
  const ids = rs.map((r) => r.id);
  const byF = [...rs].sort((x, y) => y.f - x.f || (x.id < y.id ? -1 : 1));
  const out = [];
  for (const id of [ids[0], byF[0].id, ids[Math.floor(ids.length / 2)], byF.at(-1).id, ids.at(-1)]) if (!out.includes(id)) out.push(id);
  return out;
}

// ---- words ----------------------------------------------------------------------------------------------

const span = (st) => `${st.from} to ${st.to}`;

/** The sentence under the galley: the means, and how each arm's false captions shape the margin change. */
export function sayStep(S, model, i) {
  const st = stepOf(S, i), m = modelOf(S, model), M = means(rows(S, model, i));
  const head = `${m.label}, ${span(st)}, ${M.n} photos: the true caption's logit changes by ${sg2(M.t)} on average, the same in both arms. `
    + `With the fixed arm's false captions, the same at both levels, the margin changes by ${sg2(M.mFix)}. `;
  if (M.dFar < 0) {
    return head + `With the far arm's false captions, drawn from each level, the best false caption's logit also falls by ${v2(-M.dFar)}, so the margin changes by ${sg2(M.mFar)}`
      + (M.mFar > 0 ? `, and ${pct0(M.share)}% of that rise comes from the false captions.` : ".");
  }
  return head + `With the far arm's false captions, drawn from each level, the best false caption's logit rises by ${v2(M.dFar)}, so the margin changes by ${sg2(M.mFar)}, ${v2(M.dFar)} less than with the fixed arm's false captions.`;
}

/** The sentence about the photo being read. */
export function sayPhoto(S, id, model, i) {
  const p = S.byId[id], st = stepOf(S, i), r = split(S, p, model, i);
  if (!r) return `${id} has no L3 caption, so it is not one of this step's photos.`;
  const amt = (x) => (dec(Math.abs(x), 2) === "0.00" ? "less than 0.01" : v2(Math.abs(x)));
  const fall = r.dFar < 0 ? `falls by ${amt(r.dFar)}` : r.dFar > 0 ? `rises by ${amt(r.dFar)}` : "does not change";
  return `${id}, from “${p.captions[st.a]}” to “${p.captions[st.b]}”: the true caption's logit goes from ${v2(p.true[model][st.a])} to ${v2(p.true[model][st.b])} (${chgWords(r.t)}). `
    + `In the far arm, the best false caption's logit ${fall} (${v2(p.far[model][st.a])} to ${v2(p.far[model][st.b])}), so ${marginWords(r.mFar)}, against ${chgWords(r.mFix)} in the fixed arm.`;
}

/** Which way a photo's leader dots run from the end of its rule: right where the far arm's best false caption fell, left where it rose. */
export const leaderWay = (r) => (r.dFar < 0 ? "right" : r.dFar > 0 ? "left" : "none");

/**
 * The docket's rows: each part's mean change, the study's interval for the adjacent steps (marked
 * tested where the row is in the study's tested family), and the photo's own change.
 */
export function docket(S, model, i, id) {
  const M = means(rows(S, model, i)), r = id ? split(S, S.byId[id], model, i) : null;
  const ci = (arm, metric) => { const c = contrastOf(S, model, arm, metric, i); return c ? `${v2(c.lo)} to ${v2(c.hi)}` : null; };
  const tested = (arm, metric) => { const c = contrastOf(S, model, arm, metric, i); return !!(c && c.primary); };
  return [
    { key: "t", label: "true caption", mean: sg2(M.t), ci: ci("far", "true_logit"), tested: tested("far", "true_logit"), photo: r ? chgCell(r.t) : null },
    { key: "dFix", label: "best false, fixed arm (the same captions)", mean: sg2(M.dFix), ci: ci("fixed", "best_distractor_logit"), tested: tested("fixed", "best_distractor_logit"), photo: r ? chgCell(r.dFix) : null },
    { key: "dFar", label: "best false, far arm", mean: sg2(M.dFar), ci: ci("far", "best_distractor_logit"), tested: tested("far", "best_distractor_logit"), photo: r ? chgCell(r.dFar) : null },
    { key: "mFix", label: "margin, fixed arm", mean: sg2(M.mFix), ci: ci("fixed", "logit_margin"), tested: tested("fixed", "logit_margin"), photo: r ? chgCell(r.mFix) : null },
    { key: "mFar", label: "margin, far arm", mean: sg2(M.mFar), ci: ci("far", "logit_margin"), tested: tested("far", "logit_margin"), photo: r ? chgCell(r.mFar) : null },
  ];
}
/** The note under the docket, for the rows it shows. */
export function docketNote(S, model, i) {
  const rs = docket(S, model, i, null);
  if (!rs.some((r) => r.ci)) return "The study reports intervals for the adjacent steps only; it gives the climb from L1 to L4 as means, so it has no interval here.";
  const t = rs.filter((r) => r.tested), c = t.length ? contrastOf(S, model, "fixed", "logit_margin", i) : null;
  const holm = c && /^< ([\d.]+) after Holm$/.exec(c.p_report);
  const base = "Intervals: the study's 95% percentile bootstrap intervals over photos, stratified by category and conditional on these photos and caption pool.";
  return t.length
    ? `${base} The row marked * is in the study's tested family${holm ? ` (Holm-adjusted p < ${holm[1]})` : ""}; the other rows are descriptive.`
    : `${base} None of these rows is in the study's tested family (the LAION models' fixed-arm margin steps), so all are descriptive.`;
}
/** The label under the far arm's mean leaders, in either direction, as its parts. */
export const braceParts = (M) => (M.dFar < 0
  ? [`far arm's false captions ${sg2(M.f)}`, ...(M.mFar > 0 ? [`${pct0(M.share)}% of its rise`] : [])]
  : [`far arm's false captions ${sg2(M.f)}`, `its margin changes ${v2(M.dFar)} less`]);
/** The label on one line. */
export const sayBrace = (M) => braceParts(M).join(" · ");
/**
 * The label's lines for a drawing so wide: one line where it fits, else one part to a line. A width is
 * estimated at BRACE_EM of the 12 px italic per character (wider than the face sets it), so a label the
 * estimate passes fits on the page.
 */
export const BRACE_PX = 12, BRACE_EM = 0.5;
export const braceWidth = (text) => text.length * BRACE_PX * BRACE_EM;
export function braceLines(M, width) {
  const one = sayBrace(M);
  return braceWidth(one) <= width ? [one] : braceParts(M);
}
/**
 * The hero's frame for a width: the two arms' rows, the bar's height, the brace label's first baseline and
 * line pitch (room for two lines), and the axis, under the label.
 */
export function heroFrame(W) {
  const phone = W < 520, H = phone ? 164 : 168, h = phone ? 13 : 16, rowY = [32, 82];
  const braceY = rowY[1] + h / 2 + 22, pitch = 14;
  return { phone, H, h, rowY, braceY, pitch, axisY: H - 24, L: 10, R: W - 10 };
}
/**
 * A far-arm part, the mean line's or one photo's (anything with f): how many leader dots fit at a pitch
 * (in logits), and, when the part is nonzero but shorter than one pitch, a small mark pointing its way
 * so it never disappears.
 */
export function heroMark(M, pitch) {
  const n = Math.floor(Math.abs(M.f) / pitch);
  return { dots: n, arrow: n === 0 && M.f !== 0 ? (M.f > 0 ? "right" : "left") : null };
}

/** One short announcement for a discrete change. */
export function announcePhoto(S, id, model, i) {
  const r = split(S, S.byId[id], model, i), st = stepOf(S, i);
  if (!r) return `${id}: no L3 caption.`;
  return `${id}, ${st.from} to ${st.to}: true caption ${chgWords(r.t)}, far arm's margin ${chgWords(r.mFar)}.`;
}
export function announceStep(S, model, i, replaced) {
  const st = stepOf(S, i), Mn = means(rows(S, model, i));
  return `${modelOf(S, model).label}, ${st.from} to ${st.to}: margin ${sg2(Mn.mFix)} with the fixed arm's false captions, ${sg2(Mn.mFar)} with the far arm's false captions.`
    + (replaced ? ` ${sayReplaced(replaced.from, replaced.to)}` : "");
}

/** The fixed words the view prints: the axis name, the key, the docket's heads and notes, the sample, and the notes. */
export function words(data) {
  const nAll = data.photos.length, nL3 = data.photos.filter((p) => p.captions[2] !== null).length;
  return {
    axis: "Change between the two levels, in logits; one line per photo, from the true caption's largest rise down",
    keyRule: "the true caption's change, the same in both arms (with the fixed arm's unchanging false captions, the margin's whole change)",
    keyDots: "the far arm's false captions: from the end of the rule to the far arm's margin change, running right where the far arm's best false caption fell and left where it rose",
    keyTick: "the far arm's margin change",
    sample: `L1 to L4 and L1 to L2 pair all ${nAll} photos; the two steps through L3 pair the ${nL3} photos with an L3 caption (${nAll - nL3} have none).`,
    heads: ["Change", "mean", "95% interval", "this photo"],
    notes: `Each logit is the study's mean over a photo's ${data.draws} draws, and the best false caption's logit is the average of each draw's highest false-caption logit: the true caption against ${data.k - 1} false captions, from other categories' ${data.fixed_level} captions in the fixed arm (the same at every level) and from other categories' captions at the true caption's own level in the far arm. The true caption is the same caption, with the same logit, in both arms, so the two arms' margins differ only by their false captions. The intervals are the study's bootstrap intervals over photos for the adjacent steps; the study tests only the LAION models' fixed-arm margin steps (with Holm's adjustment), so every other interval here is descriptive, and the climb from L1 to L4 is reported as means only. The axis is shared by the three models, but compare the arms within a model: the paper finds OpenAI's margins smaller than LAION's at the same logit scale, a difference in embedding spaces. Computed here: each photo's changes (one logit minus the other), the means, and the far arm's share, the mean fall of its best false caption over the mean rise of its margin, as the paper computes it. Each value is rounded on its own.`,
  };
}
/** When a step change drops the photo being read (it has no L3 caption), what the plate reads instead. */
export const sayReplaced = (oldId, newId) => `${oldId} has no L3 caption, so this step reads ${newId}, the photo with the largest rise in the true caption's logit, instead.`;
/** The plate cannot show anything without its data. */
export const unavailable = "The data for this plate did not load, so it shows nothing.";
/** Is the data whole enough to draw? */
export function valid(data) {
  if (!(data && Array.isArray(data.photos) && data.photos.length && Array.isArray(data.models) && data.models.length && Array.isArray(data.steps) && data.steps.length
    && Array.isArray(data.levels) && data.levels.length && Array.isArray(data.contrasts))) return false;
  if (!data.models.some((m) => m.key === START.model) || START.step >= data.steps.length) return false;
  // every step pairs at least one photo, and every level the steps name exists
  try {
    const S = shape(data);
    return data.steps.every((st, i) => st.every((L) => L in S.li) && data.models.every((m) => rows(S, m.key, i).length > 0));
  } catch { return false; }
}
