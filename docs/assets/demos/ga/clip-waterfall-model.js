// The model behind Chapter IX's live plate "Four true captions, set at CLIP's score". For one photo
// it sets the photo's four true captions as a weight waterfall: each caption's type weight comes from
// its fixed-arm logit margin (the true caption's logit minus the best of nine false captions, the same
// nine at every level), and the four margins sit on one gauge. For one step between levels it lays
// every photo's paired change out as a swarm of squares on one axis, beside the study's mean paired
// change and its 95% interval. It rounds as the paper does and writes every sentence the plate shows,
// as functions of numbers. Pure functions, no DOM: clip-waterfall.js draws them, and
// tools/ga/clip-waterfall.check.mjs holds them to the study's files and the paper.

export const MINUS = "−";
/** The type weights the waterfall uses: Bricolage Grotesque's whole wght axis. */
export const W_MIN = 200;
export const W_MAX = 800;
/** Where the plate starts: the chapter's own model and the main step. */
export const START = { model: "laion-l14", step: 0, subset: "all" };

// ---- numbers as the paper prints them --------------------------------------------------------------

/**
 * x rounded half up to a number of places, as paper/make_numbers.py's dec() does: it first rounds to
 * 10 places (removing float noise), then rounds the decimal digits half up.
 */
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
/** A value as the paper prints one (make_numbers.py's v): "14.78", "−0.76". */
export const v2 = (x) => dec(x, 2);
/** A signed change as the paper prints one (make_numbers.py's sg): "+1.49", "−0.03", "+0.00". */
export const sg2 = (x) => {
  const s = dec(x, 2);
  return s.startsWith(MINUS) ? s : `+${s}`;
};
export const n0 = (x) => x.toLocaleString("en-US");

// ---- the data, shaped --------------------------------------------------------------------------------

export function shape(data) {
  const levelIx = Object.fromEntries(data.levels.map((l, i) => [l.id, i]));
  const byId = Object.fromEntries(data.photos.map((p) => [p.id, p]));
  const named = data.photos.filter((p) => p.named).length;
  return { data, levelIx, byId, named };
}
export const modelOf = (S, key) => S.data.models.find((m) => m.key === key);
export const stepOf = (S, i) => {
  const [a, b] = S.data.steps[i];
  return { i, from: a, to: b, a: S.levelIx[a], b: S.levelIx[b] };
};
/** Does this step touch L3, the level only some photos have (and the one the named captions are at)? */
export const touchesL3 = (S, i) => S.data.steps[i].includes("L3");

/** The photo's margin at a level for a model, or null where it has no caption at that level. */
export const margin = (p, model, li) => p.margins[model][li];

/**
 * The step's photos, as the study pairs them: every photo with a caption at both levels, and, for the
 * subset "unnamed", without the photos whose L3 caption names a place, product, or object. Each with
 * its paired change (the higher level's margin minus the lower's), computed here.
 */
export function stepValues(S, model, i, subset) {
  const st = stepOf(S, i);
  const out = [];
  for (const p of S.data.photos) {
    const a = margin(p, model, st.a), b = margin(p, model, st.b);
    if (a === null || b === null) continue;
    if (subset === "unnamed" && p.named) continue;
    out.push({ id: p.id, a, b, d: b - a, named: p.named });
  }
  return out;
}
/** How many of the step's photos rose, fell, and stayed (counted here). */
export function counts(vals) {
  return { n: vals.length, rose: vals.filter((x) => x.d > 0).length, fell: vals.filter((x) => x.d < 0).length };
}
/** The study's own row for this contrast (study/results/tables/contrasts.csv). */
export function contrastOf(S, model, i, subset) {
  const st = stepOf(S, i);
  return S.data.contrasts.find((c) => c.model === model && c.from === st.from && c.to === st.to && c.subset === subset) || null;
}
/** The mean of the paired changes, computed here (the check holds it to the study's mean). */
export const meanOf = (vals) => vals.reduce((s, x) => s + x.d, 0) / vals.length;

// ---- scales ----------------------------------------------------------------------------------------------

/** Every margin the plate can show, for the scales. */
export function allMargins(S) {
  const out = [];
  for (const p of S.data.photos) for (const m of S.data.models) for (const x of p.margins[m.key]) if (x !== null) out.push(x);
  return out;
}
/**
 * The gauge runs from the whole logit below the lowest margin to the whole logit above the highest,
 * so every photo's four marks fit at every model; the type weight runs from 200 at a margin of 0 (a tie
 * with the best false caption) to 800 at the gauge's top.
 */
export function gaugeRange(S) {
  const xs = allMargins(S);
  return { lo: Math.min(0, Math.floor(Math.min(...xs))), hi: Math.ceil(Math.max(...xs)) };
}
export function weightOf(m, top) {
  const t = Math.max(0, Math.min(1, m / top));
  return W_MIN + (W_MAX - W_MIN) * t;
}
/** The weight key: five steps from 0 to the top of the gauge, each with its margin. */
export function weightKey(top) {
  return [0, 0.25, 0.5, 0.75, 1].map((f) => ({ m: f * top, w: weightOf(f * top, top) }));
}
/** The swarm's axis: whole logits around every paired change at every model and step. */
export function changeRange(S) {
  let lo = 0, hi = 0;
  for (const m of S.data.models) for (let i = 0; i < S.data.steps.length; i++) {
    for (const x of stepValues(S, m.key, i, "all")) { lo = Math.min(lo, x.d); hi = Math.max(hi, x.d); }
  }
  return { lo: Math.floor(lo) - (Math.floor(lo) % 2 ? 1 : 0), hi: Math.ceil(hi) + (Math.ceil(hi) % 2 ? 1 : 0) };
}

/**
 * The swarm: each photo is a square at its exact change on the axis, stacked up from the axis in the
 * lowest row where it overlaps no square already placed. Squares are placed from the smallest change
 * up, so the layout is the same on every run. Returns {id: row}.
 */
export function swarm(vals, xOf, size, gap) {
  const rows = [];
  const out = {};
  const sorted = [...vals].sort((p, q) => p.d - q.d || (p.id < q.id ? -1 : 1));
  for (const x of sorted) {
    const px = xOf(x.d);
    let r = 0;
    for (;;) {
      const row = rows[r] || (rows[r] = []);
      if (!row.some((q) => Math.abs(q - px) < size + gap)) { row.push(px); break; }
      r++;
    }
    out[x.id] = r;
  }
  return out;
}

/**
 * The gauge's frame for a width: the step's label on a row of its own at the top, then as many numeral
 * rows as any photo at any model needs at this width, then the rule. Numerals are 15 px tall at most;
 * rows are 19 px apart. Returns the height, the rule's y, each row's baseline, and the label's baseline.
 */
export const GAUGE = { pad: 14, labelY: 12, labelGap: 8, rowStep: 19, numH: 15, below: 22 };
export function gaugeFrame(S, W) {
  const phone = W < 520, G = gaugeRange(S), L = GAUGE.pad, R = W - GAUGE.pad;
  const x = (m) => L + ((m - G.lo) / (G.hi - G.lo)) * (R - L);
  let rowsMax = 0;
  for (const p of S.data.photos) for (const m of S.data.models) {
    const rows = gaugeRows(p.margins[m.key].map((v) => (v === null ? null : x(v))), phone ? 13 : 15);
    rowsMax = Math.max(rowsMax, ...rows.filter((r) => r !== null));
  }
  const firstTop = GAUGE.labelY + GAUGE.labelGap;            // the highest numeral's top
  const topRowY = firstTop + GAUGE.numH;                       // its baseline
  const base = topRowY + rowsMax * GAUGE.rowStep + 10;         // the rule, 10 px under the lowest numeral row
  return { phone, L, R, x, base, H: base + GAUGE.below, rowsMax, rowY: (r) => base - 10 - r * GAUGE.rowStep, labelY: GAUGE.labelY };
}
/** Gauge labels for the four levels: each numeral above its mark, raised a row where two would touch. */
export function gaugeRows(xs, minGap) {
  const order = xs.map((x, i) => ({ x, i })).filter((o) => o.x !== null).sort((p, q) => p.x - q.x);
  const lastX = [];
  const row = new Array(xs.length).fill(null);
  for (const o of order) {
    let r = 0;
    while (lastX[r] !== undefined && o.x - lastX[r] < minGap) r++;
    lastX[r] = o.x;
    row[o.i] = r;
  }
  return row;
}

// ---- reading order, and the plate's own reading --------------------------------------------------------

/** The step's photos from the largest rise to the largest fall: the order the arrow keys follow. */
export function order(vals) {
  return [...vals].sort((p, q) => q.d - p.d || (p.id < q.id ? -1 : 1)).map((x) => x.id);
}
/** The next photo for a key, along that order; the same photo at either end. */
export function move(ids, id, key) {
  const i = ids.indexOf(id);
  if (i < 0) return ids[0];
  if (key === "ArrowRight" || key === "ArrowUp") return ids[Math.max(0, i - 1)];
  if (key === "ArrowLeft" || key === "ArrowDown") return ids[Math.min(ids.length - 1, i + 1)];
  if (key === "Home") return ids[0];
  if (key === "End") return ids[ids.length - 1];
  return id;
}
/** The plate's own reading of a step: the largest rise, then photos spread across the order, ending at the largest fall. */
export const TOUR_AT = [0, 0.15, 0.35, 0.5, 0.65, 0.85, 1];
export function tour(vals) {
  const ids = order(vals);
  const out = [];
  for (const f of TOUR_AT) {
    const id = ids[Math.round(f * (ids.length - 1))];
    if (!out.includes(id)) out.push(id);
  }
  return out;
}

// ---- words ------------------------------------------------------------------------------------------------

const stepName = (st) => `${st.from} to ${st.to}`;
/** "p < 0.01 after Holm", as contrasts.csv reports it, read as "Holm-adjusted p < 0.01". */
export const holmText = (pReport) => { const m = /^< ([\d.]+) after Holm$/.exec(pReport); return m ? `Holm-adjusted p < ${m[1]}` : null; };
/** Does this change round to 0.00 without being 0? Then its sign would be lost in two places. */
export const tiny = (d) => d !== 0 && dec(Math.abs(d), 2) === "0.00";
/** A photo's change in a few characters: "+4.16 logits", or "a fall of less than 0.01 logits". */
export function changeText(d) {
  if (d === 0) return "no change";
  if (tiny(d)) return `a ${d < 0 ? "fall" : "rise"} of less than 0.01 logits`;
  return `${sg2(d)} logits`;
}

/** The swarm's heading: which photos are in it. */
export function swarmTitle(S, model, i, subset) {
  const st = stepOf(S, i), n = stepValues(S, model, i, subset).length;
  const who = `${n} photos with ${st.from} and ${st.to} captions${subset === "unnamed" ? `, without the ${S.named} whose L3 caption names a particular thing` : ""}`;
  return { title: `${who[0].toUpperCase()}${who.slice(1)}`, sub: `${modelOf(S, model).label}: each photo's change from ${st.from} to ${st.to}, one square per photo` };
}

/** The sentence under the swarm: the count (here) and the study's mean change with its interval. */
export function sayStep(S, model, i, subset) {
  const st = stepOf(S, i), m = modelOf(S, model);
  const vals = stepValues(S, model, i, subset), c = counts(vals), row = contrastOf(S, model, i, subset);
  const fell = c.fell ? ` and fell in ${c.fell}` : "";
  if (subset === "unnamed") {
    const all = contrastOf(S, model, i, "all");
    return `${m.label}, ${stepName(st)}, without the ${S.named} named L3 captions: the margin rose in ${c.rose} of ${c.n} photos${fell}. `
      + `The study's mean paired change is ${sg2(row.mean)} logits (95% interval ${v2(row.lo)} to ${v2(row.hi)}), against ${sg2(all.mean)} for all ${all.n} photos with an L3 caption; this comparison is descriptive, outside the study's tested family.`;
  }
  const test = row.primary ? `, ${holmText(row.p_report)}` : m.tested ? "" : "; this checkpoint is reported, not tested";
  return `${m.label}, ${stepName(st)}: the margin rose in ${c.rose} of ${c.n} photos${fell}. `
    + `The study's mean paired change is ${sg2(row.mean)} logits (95% interval ${v2(row.lo)} to ${v2(row.hi)})${test}.`;
}

/** The sentence about the photo being read. */
export function sayPhoto(S, id, model, i, subset) {
  const p = S.byId[id], st = stepOf(S, i);
  const a = margin(p, model, st.a), b = margin(p, model, st.b);
  if (a === null || b === null) return `${p.id} has no L3 caption, so it is not one of this step's photos.`;
  if (subset === "unnamed" && p.named) return `${p.id}'s L3 caption names a particular thing, so it is left out of this count. Its margin went from ${v2(a)} at ${st.from} to ${v2(b)} at ${st.to}.`;
  const d = b - a;
  if (d === 0) return `${p.id}: its margin stayed at ${v2(a)} from ${st.from} to ${st.to}.`;
  const way = d > 0 ? "rose" : "fell";
  if (tiny(d)) return `${p.id}: its margin ${way} by less than 0.01 logits, from ${v2(a)} at ${st.from} to ${v2(b)} at ${st.to}.`;
  return `${p.id}: its margin ${way} from ${v2(a)} at ${st.from} to ${v2(b)} at ${st.to}, a change of ${sg2(d)} logits.`;
}
/** The gauge's label for the step. */
export function gaugeLabel(S, p, model, i) {
  const st = stepOf(S, i), a = margin(p, model, st.a), b = margin(p, model, st.b);
  return a === null || b === null ? `${st.from} → ${st.to}: no L3 caption` : `${st.from} → ${st.to}: ${changeText(b - a)}`;
}

/**
 * The first print's ink-in, as a small machine the view drives with the page's clock: start() sets the
 * captions at the lightest weight ("is-dry"), two frames later eases them to CLIP's weights
 * ("is-inking"), and ends the easing after `ms`. stop() cancels whatever is still pending and clears both
 * classes, so a change made at any moment (even before the first frame) sets its weights at once and no
 * queued step can turn the easing back on. `cls` is a class list; `clock` has frame, cancelFrame, timer,
 * and clearTimer.
 */
export const INK_MS = 900;
export function inkIn(cls, clock, ms = INK_MS) {
  let frame = 0, timer = 0;
  const stop = () => {
    if (frame) clock.cancelFrame(frame);
    if (timer) clock.clearTimer(timer);
    frame = 0; timer = 0;
    cls.remove("is-dry", "is-inking");
  };
  const start = () => {
    stop();
    cls.add("is-dry");
    frame = clock.frame(() => {
      frame = clock.frame(() => {
        frame = 0;
        cls.add("is-inking");
        cls.remove("is-dry");
        timer = clock.timer(() => { timer = 0; cls.remove("is-inking"); }, ms);
      });
    });
  };
  return { start, stop };
}

/** Why the subset key is off at a step that uses no L3 caption, printed under the key. */
export function namedWhy(S, i) {
  const st = stepOf(S, i);
  return touchesL3(S, i) ? "" : `${st.from} to ${st.to} uses no L3 caption, so this step has none to leave out.`;
}

/** The weight key's words. */
export function sayKey(top) {
  return `Type weight rises in step with the margin, from the lightest at 0 logits (on average, a tie with the best false caption) to the heaviest at ${top}. A negative margin, where the true caption scored below the best false caption on average, is set at the lightest weight too, and its figure keeps its minus sign.`;
}

/** A caption line's spoken name. */
export function captionLabel(S, p, li, model) {
  const L = S.data.levels[li], m = margin(p, model, li);
  if (m === null) return `${L.id} ${L.name}: no ${L.name} caption for this photo.`;
  return `${L.id} ${L.name}: "${p.captions[li]}", margin ${v2(m)} logits.`;
}

/** One short announcement for a discrete change. */
export function announcePhoto(S, id, model, i, subset) {
  const p = S.byId[id], st = stepOf(S, i), a = margin(p, model, st.a), b = margin(p, model, st.b);
  if (a === null || b === null) return `${id}: no L3 caption.`;
  if (subset === "unnamed" && p.named) return `${id}: left out, its L3 caption names a particular thing.`;
  return `${id}: ${changeText(b - a)}, ${st.from} to ${st.to}.`;
}
export function announceStep(S, model, i, subset) {
  const st = stepOf(S, i), c = counts(stepValues(S, model, i, subset));
  return `${modelOf(S, model).label}, ${st.from} to ${st.to}${subset === "unnamed" ? ", named L3s left out" : ""}: rose in ${c.rose} of ${c.n} photos.`;
}

/** The plate's fixed words: axis names, the subset button, and the notes. */
export function words(S) {
  return {
    axis: `Margin in logits: the true caption's logit minus the best false caption's, mean over ${S.data.draws} draws of ${S.data.k - 1} false captions`,
    named: `Leave out the ${S.named} named L3 captions`,
    swarmAxis: `Paired change in the margin, logits (the higher level's minus the lower's)`,
    notes: [
      `The margin is the study's fixed arm, plain captions: each photo's true caption among ${S.data.k - 1} false captions drawn from other categories (their ${S.data.false_level} captions), the same false captions at every level, over ${S.data.draws} draws. A change across levels is therefore a change in the true caption's own score. Only ${S.data.photos.filter((p) => p.captions[2] !== null).length} of the ${S.data.photos.length} photos have an L3 caption, so the two steps that touch L3 are over those photos. In those two steps, open squares mark the ${S.named} photos whose L3 caption names a particular place, product, or object; leaving them out removes them from the swarm and the count, and that comparison is descriptive, outside the study's tested family.`,
      `Every margin and the study's mean changes and intervals (bootstrap over photos) are the study's own. Computed here: the type weights, each photo's change (one margin minus the other), the swarm's layout, and the counts of photos that rose and fell. Each value is rounded on its own, so a change can differ in its last digit from the difference of its two rounded margins. All three models share one weight scale, but compare levels within a model: the paper finds OpenAI's margins smaller than LAION's at the same logit scale, a difference in embedding spaces, not in confidence. The outlined square on a photo is about what CLIP sees: its processor scales the short side to 224 pixels and crops the center square, so the outline is the photo's central square, not a pixel-exact crop. The photos are from Unsplash, under the Unsplash License.`,
    ],
  };
}

/** The status line: while the plate reads on its own, and once the reader has it. */
export const STATUS = { tour: "Reading a few photos of each step on its own · tap a square to take over", touched: "Tap or drag along the squares, or use the arrow keys, to set another photo's captions." };
export const unavailable = "The data for this plate did not load, so it shows nothing.";
/** Is the data whole enough to draw? */
export function valid(data) {
  if (!(data && Array.isArray(data.photos) && data.photos.length && Array.isArray(data.models) && data.models.length && Array.isArray(data.levels) && data.levels.length === 4
    && Array.isArray(data.steps) && data.steps.length && Array.isArray(data.contrasts))) return false;
  if (!data.models.some((m) => m.key === START.model)) return false;
  try {
    const S = shape(data);
    return data.steps.every((_, i) => data.models.every((m) => stepValues(S, m.key, i, "all").length > 0 && contrastOf(S, m.key, i, "all")))
      && data.photos.every((p) => data.models.every((m) => Array.isArray(p.margins[m.key]) && p.margins[m.key].length === 4));
  } catch { return false; }
}
