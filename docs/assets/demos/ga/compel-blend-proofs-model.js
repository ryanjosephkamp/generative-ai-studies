// The model behind Chapter VI's live plate "Two proofs of one blend" (kind compel-blend-proofs): the
// nine weights the 4B sweep ran, the two proofs at each (March's bracketed strings and the rerun's
// blend), their measured numbers, the register of all nine weights, and every sentence the plate shows.
// No DOM; tools/ga/compel-blend-proofs.check.mjs imports this file as served and holds it to the study.
//
// A choice is { seed, i }: the seed (42 or 123) and the index of the style weight (0 for 0.0 up to 8 for
// 0.8). Nothing is drawn between weights: a position on the register snaps to the nearest weight run.

export const SIDES = ["march", "rerun"];
export const SIDE_NAME = { march: "March", rerun: "Rerun" };
export const X_MAX = 1; // the register runs from style weight 0 to 1; above 0.8 was not run
export const MAD_MAX = 50; // the change-from-plain panel runs from 0 to 50
export const CLIP_MAX = 0.4; // the CLIP panel runs from 0 to 0.4
// the plate's fixed wording, in one place (the check holds each to the study's prompts and code)
export const LABELS = {
  title: "A bracketed prompt and a weighted blend",
  march: ["March", "one string, read as plain text: the numbers were never weights"],
  rerun: ["Rerun", "the two prompts encoded separately and blended with the weights"],
  read: ["Change from the plain image", "CLIP, robot", "CLIP, van Gogh"],
  sheetSize: "contact-sheet size", copySize: "512 px copy", missing: "The contact sheet could not be loaded.",
  notRun: "not run", axis: "style weight →", table: "All nine weights as a table",
};
// what each image shows, by eye, keyed by the study's label (the check requires one for every image)
const RERUN_42 = ["a white humanoid robot eating spaghetti at a table", "the white robot eating spaghetti, much the same", "the robot, with more of its mechanical parts showing",
  "a grayer robot at the table, partly skeletal", "a gray, skeletal robot behind a plate", "a skeletal bust with a skull-like head", "a sepia portrait of a bearded man",
  "a van Gogh-like landscape: figures on a road under a yellow sun", "a van Gogh-like landscape: figures on a road under a yellow sun"];
const RERUN_123 = ["a white robot eating spaghetti from a plate", "the robot, with more of its mechanical parts showing", "a robot with a skull-like face and exposed ribs",
  "a skeletal robot eating spaghetti", "a skeleton with a skull at the table", "a skeleton at the table, beside a plate of spaghetti",
  "a van Gogh-like landscape with a tree and red-roofed houses", "a van Gogh-like olive tree beside a house", "a van Gogh-like olive tree beside a house"];
const MARCH = { 42: "a beige robot eating spaghetti, painted in a van Gogh-like style", 123: "a silver robot eating spaghetti from a blue-rimmed plate, painted in a van Gogh-like style" };
export function describe(data, side, seed, i) {
  if (side === "march") return MARCH[seed] || "";
  return (seed === 42 ? RERUN_42 : seed === 123 ? RERUN_123 : [])[i] || "";
}

// ---------------------------------------------------------------- rounding, as paper/make_numbers.py does
/** Half up at `places` on the digits as written (make_numbers.py's decs for CSV strings). */
export function half(x, places) {
  const s = typeof x === "string" ? x.trim() : String(Number(Number(x).toFixed(10)));
  const m = s.match(/^(-?)(\d+)(?:\.(\d+))?$/);
  if (!m) return String(x);
  const neg = m[1] === "-", ip = m[2], fp = m[3] || "";
  const all = BigInt(ip + fp.padEnd(places + 1, "0").slice(0, places + 1));
  let q = all / 10n;
  if (all % 10n >= 5n) q += 1n;
  let t = q.toString().padStart(places + 1, "0");
  t = places ? `${t.slice(0, -places)}.${t.slice(-places)}` : t;
  return neg && /[1-9]/.test(t) ? `−${t}` : t;
}
export const madT = (x) => half(x, 2);
export const clipT = (x) => half(x, 3);

// ---------------------------------------------------------------- the weights
export const count = (data) => data.rerun[String(data.seeds[0])].length;
export const styleAt = (data, i) => Number(data.rerun[String(data.seeds[0])][i].style);
export const weightLabel = (data, i) => { const f = data.rerun[String(data.seeds[0])][i]; return `(${f.content}, ${f.style})`; };
export const frameOf = (data, side, seed, i) => data[side][String(seed)][i];
/** The weights the sweep did not run, on the register's scale: above the last style weight up to 1. */
export const notRun = (data) => ({ from: styleAt(data, count(data) - 1), to: X_MAX });
/** The index of the weight nearest a style weight x on the register (snapping, never between). */
export function snap(data, x) {
  let best = 0;
  for (let i = 1; i < count(data); i++) if (Math.abs(styleAt(data, i) - x) < Math.abs(styleAt(data, best) - x)) best = i;
  return best;
}
export function move(data, i, key) {
  const n = count(data);
  if (key === "ArrowRight" || key === "ArrowUp") return Math.min(n - 1, i + 1);
  if (key === "ArrowLeft" || key === "ArrowDown") return Math.max(0, i - 1);
  if (key === "Home") return 0;
  if (key === "End") return n - 1;
  if (key === "PageUp") return Math.min(n - 1, i + 3);
  if (key === "PageDown") return Math.max(0, i - 3);
  return i;
}

// ---------------------------------------------------------------- one proof
/** What one proof shows at a choice: its numbers, and where its picture comes from. `painted` says which
 *  picture is on the proof now: the contact sheet's crop ("sheet"), the rerun's 512-pixel copy ("copy"), or
 *  nothing ("none", when the sheet could not be loaded); the size label follows what is painted. */
export function proof(data, side, seed, i, painted = "sheet") {
  const f = frameOf(data, side, seed, i);
  const sheet = data.sheets[side];
  const size = painted === "copy" && f.full ? "copy" : painted === "none" ? "none" : "sheet";
  return {
    side, name: SIDE_NAME[side], mad: madT(f.mad), clipContent: clipT(f.clip_content), clipStyle: clipT(f.clip_style),
    full: f.full, crop: f.crop, sheet: sheet.file, size,
    sizeText: size === "copy" ? LABELS.copySize : size === "sheet" ? LABELS.sheetSize : "",
    sizeLabel: size === "copy" ? `A 512-pixel copy of ${f.full_source}, the rerun's 1,024-pixel image (each pixel the rounded mean of a 2 × 2 block)`
      : size === "sheet" ? `A ${Math.round(f.crop[2])}-pixel crop of ${sheet.source}, ${data.inset} pixels inside the frame's border` : LABELS.missing,
    describe: describe(data, side, seed, i),
  };
}

// ---------------------------------------------------------------- the register: all nine weights
/** The register's frame at a width: margins and the bands, in pixels. */
export function registerLayout(width) {
  const w = Math.max(300, Math.round(width)), narrow = w < 520;
  const mad = [100, narrow ? 178 : 190], clip = [mad[1] + 42, mad[1] + 42 + (narrow ? 112 : 120)];
  return { w, narrow, l: narrow ? 34 : 46, r: narrow ? 70 : 96, bar: [26, 46], mad, clip, h: clip[1] + 22 };
}
/** A style weight's x on the register, and a value's y in its panel. */
export const regX = (geo, x) => geo.l + (x / X_MAX) * (geo.w - geo.l - geo.r);
export function regY(geo, panel, y) { const [t, b] = geo[panel], max = panel === "mad" ? MAD_MAX : CLIP_MAX; return b - (y / max) * (b - t); }
export const TICKS = { mad: [0, 25, 50], clip: [0, 0.2, 0.4] }; // the panels' printed values
/** The register at a width, drawn as SVG markup: the mixing rule and its knob, the stretch not run, the
 *  detents and their figures, both panels with their axes and series, and the chosen weight's rule. */
export function registerSVG(data, seed, i, width, id) {
  const geo = registerLayout(width), { w, h } = geo, n = count(data), ser = series(data, seed), nr = notRun(data), xi = styleAt(data, i);
  const X = (x) => regX(geo, x), Y = (panel, y) => regY(geo, panel, y), [bt, bb] = geo.bar;
  const esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  let s = `<defs><pattern id="${id}-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" class="hatch"/></pattern><pattern id="${id}-hatch-on" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" class="hatch-on"/></pattern></defs>`;
  // the mixing rule: left of the knob, the style weight's share; right of it, the content weight's
  s += `<rect class="mix-s" x="${X(0)}" y="${bt}" width="${X(xi) - X(0)}" height="${bb - bt}"/>`;
  s += `<rect class="mix-c" x="${X(xi)}" y="${bt}" width="${X(1) - X(xi)}" height="${bb - bt}"/>`;
  // the stretch not run, from the last weight run to 1, through every band and over the rule
  s += `<rect class="notrun" x="${X(nr.from)}" y="${geo.mad[0]}" width="${X(nr.to) - X(nr.from)}" height="${geo.clip[1] - geo.mad[0]}" fill="url(#${id}-hatch)"/>`;
  s += `<rect class="notrun-bar" x="${X(nr.from)}" y="${bt}" width="${X(nr.to) - X(nr.from)}" height="${bb - bt}" fill="url(#${id}-hatch-on)"/>`;
  s += `<rect class="mix-frame" x="${X(0)}" y="${bt}" width="${X(1) - X(0)}" height="${bb - bt}"/>`;
  // its left edge, broken where the weights' figures print under the rule, so it never runs through the last one run
  s += `<line class="nr-edge" x1="${X(nr.from)}" x2="${X(nr.from)}" y1="${bt - 4}" y2="${bb + 6}"/><line class="nr-edge" x1="${X(nr.from)}" x2="${X(nr.from)}" y1="${bb + 22}" y2="${geo.clip[1]}"/>`;
  s += `<text class="nr-lab" x="${(X(nr.from) + X(nr.to)) / 2}" y="${bt - 7}" text-anchor="middle">${LABELS.notRun}</text>`;
  s += `<text class="end-lab" x="${X(0)}" y="${bt - 7}">${LABELS.axis}</text>`;
  for (let k = 0; k < n; k++) {
    const x = X(styleAt(data, k));
    const show = !geo.narrow || k === i || (k % 2 === 0 && Math.abs(k - i) !== 1);
    s += `<line class="detent${k === i ? " is-on" : ""}" x1="${x}" y1="${bb}" x2="${x}" y2="${bb + 6}"/>`;
    if (show) s += `<text class="detent-lab${k === i ? " is-on" : ""}" x="${x}" y="${bb + 17}" text-anchor="middle">${styleAt(data, k).toFixed(1)}</text>`;
  }
  let titles = "";
  const panel = (key, title, fmt) => {
    const [t, b] = geo[key];
    titles += `<text class="p-title" x="${X(0)}" y="${t - 9}">${title}</text>`;
    let p = "";
    for (const v of TICKS[key]) p += `<line class="grid" x1="${X(0)}" y1="${Y(key, v)}" x2="${X(nr.from)}" y2="${Y(key, v)}"/><text class="tick" data-panel="${key}" x="${X(0) - 6}" y="${Y(key, v) + 3}" text-anchor="end">${fmt(v)}</text>`;
    return p + `<line class="axis" x1="${X(0)}" y1="${b}" x2="${X(1)}" y2="${b}"/>`;
  };
  s += panel("mad", LABELS.read[0], (v) => String(v));
  s += panel("clip", "CLIP similarity", (v) => v.toFixed(1));
  const labels = { mad: [], clip: [] };
  for (const se of ser) {
    const key = se.panel, cls = `${se.side} ${se.measure === "van Gogh" ? "is-style" : se.measure === "robot" ? "is-content" : "is-mad"}`;
    s += `<polyline class="ln ${cls}" points="${se.pts.map((p) => `${X(p.x).toFixed(2)},${Y(key, p.y).toFixed(2)}`).join(" ")}"/>`;
    for (const p of se.pts) {
      const cx = X(p.x), cy = Y(key, p.y);
      s += se.side === "rerun" ? `<rect class="pt ${cls}" x="${cx - 3}" y="${cy - 3}" width="6" height="6"/>` : `<circle class="pt ${cls}" cx="${cx}" cy="${cy}" r="3"/>`;
    }
    const last = se.pts[se.pts.length - 1];
    labels[key].push({ y: Y(key, last.y), text: `${SIDE_NAME[se.side]}${key === "clip" ? `, ${se.measure}` : ""}`, cls });
  }
  for (const key of ["mad", "clip"]) for (const l of nudge(labels[key], 11)) s += `<text class="end ${l.cls}" x="${X(styleAt(data, n - 1)) + 8}" y="${l.at + 3.5}">${esc(l.text)}</text>`;
  const xc = X(xi);
  s += `<line class="now" x1="${xc}" y1="${bt - 3}" x2="${xc}" y2="${bb + 6}"/><line class="now" x1="${xc}" y1="${bb + 22}" x2="${xc}" y2="${geo.clip[1]}"/>`;
  s += `<rect class="knob" x="${xc - 4}" y="${bt - 5}" width="8" height="${bb - bt + 10}"/>`;
  return { svg: s + titles, w, h, geo };
}
/** The register's series for one seed: x is the style weight, y the measured value. */
export function series(data, seed) {
  const out = [];
  for (const side of SIDES) {
    const fs = data[side][String(seed)];
    out.push({ side, panel: "mad", measure: "change from the plain image", pts: fs.map((f) => ({ x: Number(f.style), y: Number(f.mad) })) });
    out.push({ side, panel: "clip", measure: "robot", pts: fs.map((f) => ({ x: Number(f.style), y: Number(f.clip_content) })) });
    out.push({ side, panel: "clip", measure: "van Gogh", pts: fs.map((f) => ({ x: Number(f.style), y: Number(f.clip_style) })) });
  }
  return out;
}
/** Labels at the right end of each line, in screen units (y grows down): each keeps its line's height
 *  unless that would put it within `gap` of the label above, in which case it moves down to clear it. */
export function nudge(items, gap) {
  const s = [...items].sort((a, b) => a.y - b.y).map((it) => ({ ...it, at: it.y }));
  for (let k = 1; k < s.length; k++) s[k].at = Math.max(s[k].at, s[k - 1].at + gap);
  return s;
}

// ---------------------------------------------------------------- sentences (words apart from numbers)
function rate(c, v) {
  const a = Number(c), b = Number(v);
  if (clipT(c) === clipT(v)) return `rates it as close to the robot prompt as to the van Gogh prompt (${clipT(c)})`;
  return a > b ? `rates it closer to the robot prompt (${clipT(c)}) than to the van Gogh prompt (${clipT(v)})`
    : `rates it closer to the van Gogh prompt (${clipT(v)}) than to the robot prompt (${clipT(c)})`;
}
/** The range of a side's change from its plain image across all nine weights at one seed. */
export function madRange(data, side, seed) {
  const xs = data[side][String(seed)].map((f) => Number(f.mad));
  const lo = data[side][String(seed)][xs.indexOf(Math.min(...xs))].mad, hi = data[side][String(seed)][xs.indexOf(Math.max(...xs))].mad;
  return { lo: madT(lo), hi: madT(hi) };
}
export function say(data, seed, i) {
  const r = proof(data, "rerun", seed, i), m = proof(data, "march", seed, i), f = frameOf(data, "rerun", seed, i);
  const w = weightLabel(data, i), mr = madRange(data, "march", seed);
  const rerunS = Number(f.mad) === 0
    ? `the rerun's image is its plain-prompt image (a change of ${r.mad}), and CLIP ${rate(f.clip_content, f.clip_style)}`
    : `the rerun's image differs from its plain-prompt image by ${r.mad}, and CLIP ${rate(f.clip_content, f.clip_style)}`;
  const mf = frameOf(data, "march", seed, i);
  return `At ${w}, seed ${seed}, ${rerunS}. March's image at the same nominal weights differs from its plain-prompt image by ${m.mad}, and CLIP ${rate(mf.clip_content, mf.clip_style)}; across all nine of March's strings at this seed, the change stays between ${mr.lo} and ${mr.hi}.`;
}
/** One short line for a screen reader once a choice settles. */
export function announce(data, seed, i) {
  const r = proof(data, "rerun", seed, i), m = proof(data, "march", seed, i);
  return `${weightLabel(data, i)}, seed ${seed}: change from the plain image, rerun ${r.mad}, March ${m.mad}.`;
}
/** The notes under the plate. */
export function notes(data) {
  const ex = data.march[String(data.seeds[0])][0].prompt_raw;
  return [
    `Both proofs use the content prompt “${data.prompts.content}” and the style prompt “${data.prompts.style}” at the same seed. In March, each image came from one string such as ${ex}: the two prompts in square brackets, then .and() with the two numbers. Compel reads .and() and .blend() only after a list in parentheses, so it read the whole string as one plain prompt; the numbers were text and never acted as weights, so March's weights are nominal. In the rerun, the two prompts were encoded separately and blended with the weights.`,
    `The change from the plain image is the mean absolute difference from the same seed's plain-prompt image (March's own for March), over pixels and color channels on the 0 to 255 scale. The CLIP similarity is the cosine between the image's and each prompt's CLIP embeddings.`,
    `Each proof is cropped from the study's contact sheet (${data.sheets.march.source} or ${data.sheets.rerun.source}), ${data.inset} pixels inside each frame's border. Where the repository keeps the rerun's 1,024-pixel image (five of the nine weights), the proof shows a ${data.copy_size}-pixel copy of it once the copy has loaded, each pixel the rounded mean of a 2 × 2 block, and labels it so. Lines on the register only join the weights the sweep ran; above ${notRun(data).from}, nothing was run.`,
  ];
}
/** The table of all nine weights at one seed: one row per weight, the six measured values. */
export function table(data, seed) {
  return Array.from({ length: count(data) }, (_, i) => {
    const r = proof(data, "rerun", seed, i), m = proof(data, "march", seed, i);
    return [weightLabel(data, i), r.mad, r.clipContent, r.clipStyle, m.mad, m.clipContent, m.clipStyle];
  });
}
export function status(st) {
  if (st.touched) return "Drag along the register, or use the arrow keys, to change the weight.";
  if (st.reduced) return "";
  return "Stepping through the weights on its own · drag the register to take over";
}
export function ariaValue(data, seed, i) {
  return `Weights ${weightLabel(data, i)}, content then style, seed ${seed}`;
}
export function ariaRange(data) { return `The sweep ran style weights from 0.0 to ${notRun(data).from} in steps of 0.1; above ${notRun(data).from}, nothing was run.`; }
/** The order the plate moves in on its own: up the weights at one seed, back down at the other. */
export function tour(data) {
  const n = count(data), out = [];
  for (let i = 0; i < n; i++) out.push({ seed: data.seeds[0], i });
  for (let i = n - 1; i >= 0; i--) out.push({ seed: data.seeds[1], i });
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
