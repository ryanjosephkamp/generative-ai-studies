// The model behind Chapter VI's second live plate "One robot prompt, three styles" (kind compel-style-triptych):
// the 4C sweep's three style prompts side by side, each with a ladder of every style weight from 0 to 1
// showing, at the weights that were run, which prompt CLIP rates the image closer to; where the style
// overtakes the robot; and every sentence the plate shows. No DOM; tools/ga/compel-style-triptych.check.mjs
// imports this file as served and holds it to the study.
//
// A choice is { arm, seed, i }: arm "rerun" (the weights applied) or "march" (the bracketed strings),
// the seed, and i the index of the 4C weight (0, 1, 2 for style weights 0.2, 0.5, 0.8).

export const ARMS = ["rerun", "march"];
export const ARM_NAME = { rerun: "Rerun", march: "March" };
export const ARM_SUB = { rerun: "the two prompts blended with the weights", march: "one bracketed string, read as plain text: the numbers were never weights" };
// display names for the three style prompts (the check holds each to its prompt's words)
export const STYLE_NAME = { vangogh: "Van Gogh", pencil: "Pencil", watercolor: "Watercolor" };
export const STYLE_SHORT = { vangogh: "van Gogh", pencil: "pencil", watercolor: "watercolor" };
export const DIFF_MAX = 0.32; // a rung's bar reaches the edge of its half of the ladder at a difference of 0.32
export const INSET = 8; // the ladder keeps 8 px clear at each edge
// the plate's fixed wording, in one place (the check holds each to what the study did)
export const LABELS = {
  title: "One robot prompt, three styles",
  key: ["closer to the robot prompt", "closer to its style prompt", "the last rung run where the robot leads, and the first where the style leads", "not run", "van Gogh only: the 4B sweep's weights"],
  loading: "Loading these images…", missing: "The contact sheet could not be loaded.", readRobot: "robot", readStyle: "style",
  rungs: ["style", "weight"], // the ladders' axis, printed over the rung figures
};
// what each image shows, by eye, keyed by arm, style, and seed, at the three 4C weights (style 0.2, 0.5, 0.8)
export const DESCRIBE = {
  rerun: {
    vangogh: { 42: ["a white robot eating spaghetti, with more of its mechanical parts showing", "a skeletal bust with a skull-like head", "a van Gogh-like landscape: figures on a road under a yellow sun"],
      123: ["a robot with a skull-like face and exposed ribs", "a skeleton at the table, beside a plate of spaghetti", "a van Gogh-like olive tree beside a house"] },
    pencil: { 42: ["a white robot eating spaghetti, beside a glass", "a gray, skeletal robot bust", "a soft gray portrait of a young woman"],
      123: ["a robot with exposed ribs eating spaghetti", "a gray skeletal figure with a raised hand", "a pencil-like sketch of a young woman's face"] },
    watercolor: { 42: ["a white robot eating spaghetti", "a gray robot bust with a skull-like face", "a watercolor pattern of pink and red flowers"],
      123: ["a robot with exposed ribs eating spaghetti", "a skeleton eating spaghetti at a table", "a watercolor of houseplants by a window"] },
  },
  march: {
    vangogh: { 42: Array(3).fill("a beige robot eating spaghetti, painted in a van Gogh-like style"), 123: Array(3).fill("a silver robot eating spaghetti from a blue-rimmed plate, painted in a van Gogh-like style") },
    pencil: { 42: Array(3).fill("a gray, softly shaded robot eating spaghetti"), 123: Array(3).fill("a gray robot with exposed parts eating spaghetti, in a sketch-like look") },
    watercolor: { 42: Array(3).fill("a white robot eating spaghetti, with watercolor-like washes"), 123: Array(3).fill("a white robot eating spaghetti from a plate, with watercolor-like washes") },
  },
};
export const describe = (ch, tag) => ((DESCRIBE[ch.arm] || {})[tag] || {})[ch.seed]?.[ch.i] || "";
export const WEIGHTS = ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]; // the ladder's rungs: every style weight in steps of 0.1
export const RUNG_H = { "4c": 30, "4b": 14, none: 9 }; // rung heights in pixels: a 4C weight, a 4B-only weight, a weight not run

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
export const clipT = (x) => half(x, 3);
export const tags = (data) => data.styles.map((s) => s.tag);
export const frameOf = (data, ch, tag) => data[ch.arm][tag][String(ch.seed)][ch.i];
export const weightLabel = (data, i) => { const f = data.rerun[tags(data)[0]][String(data.seeds[0])][i]; return `(${f.content}, ${f.style})`; };
export const count = (data) => data.rerun[tags(data)[0]][String(data.seeds[0])].length;

// ---------------------------------------------------------------- the ladder
/** One column's rungs, from style weight 0.0 to 1.0: for each, whether it was run in 4C, run only in the
 *  4B sweep (the van Gogh prompt), or not run, and where it was run, the two similarities and who is ahead. */
export function ladder(data, arm, tag, seed) {
  const c4 = data[arm][tag][String(seed)];
  const b4 = tag === "vangogh" ? data.vangogh_4b[arm][String(seed)] : [];
  return WEIGHTS.map((w) => {
    const f = c4.find((x) => half(x.style, 1) === w), b = b4.find((x) => half(x.style, 1) === w);
    const r = f || b;
    if (!r) return { w, kind: "none" };
    const c = Number(r.clip_content), s = Number(r.clip_style), d = s - c;
    return { w, kind: f ? "4c" : "4b", content: clipT(r.clip_content), style: clipT(r.clip_style), diff: d,
      ahead: clipT(r.clip_content) === clipT(r.clip_style) ? "even" : d > 0 ? "style" : "robot", i: f ? c4.indexOf(f) : null };
  });
}
/** Where the style first overtakes the robot prompt, between two measured rungs (never between them);
 *  null when it never does. `gap` lists the rungs in between that were not run. */
export function crossing(data, arm, tag, seed) {
  const rs = ladder(data, arm, tag, seed);
  const measured = rs.filter((r) => r.kind !== "none");
  for (let k = 1; k < measured.length; k++) {
    if (measured[k - 1].ahead === "robot" && measured[k].ahead === "style") {
      const a = rs.indexOf(measured[k - 1]), b = rs.indexOf(measured[k]);
      return { from: measured[k - 1].w, to: measured[k].w, gap: rs.slice(a + 1, b).map((r) => r.w) };
    }
  }
  return null;
}
/** A rung's bar: its length as a share of the half-width, and its side. */
export const bar = (r) => (r.kind === "none" ? null : { len: Math.min(1, Math.abs(r.diff) / DIFF_MAX), side: r.diff > 0 ? "style" : "robot" });
/** The rungs' tops and heights in pixels, from the top of the ladder. */
export function rungs(data) {
  // a rung's height follows what it holds in any column: a 4C weight, a weight the van Gogh column has from 4B, or none
  const v = ladder(data, "rerun", "vangogh", data.seeds[0]);
  let y = 0;
  return WEIGHTS.map((w, k) => {
    const kind = v[k].kind, h = RUNG_H[kind];
    const out = { w, kind, y, h };
    y += h;
    return out;
  });
}

/** One ladder, drawn: the rungs, each run rung's bar and its difference, the axis, and the bracket, as
 *  SVG markup at a width. `id` makes the hatch pattern's id unique on the page. */
export function ladderSVG(data, ch, tag, width, id) {
  const w = Math.max(60, Math.round(width)), RUNGS = rungs(data), H = RUNGS[RUNGS.length - 1].y + RUNGS[RUNGS.length - 1].h;
  const rs = ladder(data, ch.arm, tag, ch.seed), x = crossing(data, ch.arm, tag, ch.seed);
  const mid = w / 2, halfW = w / 2 - INSET, wide = w >= 150;
  const pid = `${id}-${tag}-hatch`;
  let s = `<defs><pattern id="${pid}" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="4" class="hatch"/></pattern></defs>`;
  RUNGS.forEach((g, k) => {
    const r = rs[k], y = g.y, h = g.h;
    if (r.kind === "none") { s += `<rect class="none" x="1" y="${y + 1}" width="${w - 2}" height="${h - 2}" fill="url(#${pid})"/>`; return; }
    const b = bar(r), bh = r.kind === "4c" ? 12 : 4, by = y + (h - bh) / 2, len = b.len * halfW;
    if (r.kind === "4c" && r.i === ch.i) s += `<rect class="on" x="0" y="${y + 1}" width="${w}" height="${h - 2}"/>`;
    s += `<line class="rung" x1="0" x2="${w}" y1="${y + h - 0.5}" y2="${y + h - 0.5}"/>`;
    const x0 = b.side === "robot" ? mid - len : mid;
    s += `<rect class="bar ${b.side}${r.kind === "4b" ? " is-4b" : ""}" data-w="${r.w}" x="${x0.toFixed(2)}" y="${by}" width="${Math.max(1, len).toFixed(2)}" height="${bh}"/>`;
    if (r.kind === "4c" && wide) {
      // the difference, outside the bar where it fits within the column, else inside its end
      const text = half(Math.abs(r.diff), 3), room = halfW - len, inside = room < 34;
      const tx = b.side === "robot" ? (inside ? mid - len + 4 : mid - len - 4) : (inside ? mid + len - 4 : mid + len + 4);
      const anchor = (b.side === "robot") === inside ? "start" : "end";
      s += `<text class="num${inside ? " in" : ""}" data-w="${r.w}" x="${tx.toFixed(2)}" y="${by + bh - 2}" text-anchor="${anchor}">${text}</text>`;
    }
  });
  s += `<line class="axis" x1="${mid}" x2="${mid}" y1="0" y2="${H}"/>`;
  if (x) {
    const a = RUNGS.find((g) => g.w === x.from), b = RUNGS.find((g) => g.w === x.to);
    const y0 = a.y + a.h / 2, y1 = b.y + b.h / 2, xx = w - 3;
    s += `<path class="cross" data-from="${x.from}" data-to="${x.to}" d="M ${xx - 6} ${y0} H ${xx} V ${y1} H ${xx - 6}"/>`;
  }
  return { svg: s, w, h: H };
}
/** Every rung of one column as a table row, for a screen reader: weight, source, and the two similarities. */
export function rungTable(data, ch, tag) {
  return ladder(data, ch.arm, tag, ch.seed).map((r) => (r.kind === "none" ? [r.w, "not run", "", "", ""] : [r.w, r.kind === "4c" ? "4C" : "4B", r.content, r.style, r.ahead === "style" ? "style" : r.ahead === "robot" ? "robot" : "even"]));
}
/** The notes under the plate. */
export function notes(data) {
  const ex = data.march.pencil[String(data.seeds[0])][1].prompt_raw;
  return [
    `Each column pairs the content prompt “${data.content}” with one style prompt. The rerun encoded the two separately and blended them with the weights. March wrote each image's prompt as one string such as ${ex}, which Compel read as plain text, so the numbers never acted as weights and March's weights are nominal.`,
    `A rung's bar is the image's CLIP similarity to its own style prompt minus its similarity to the robot prompt (each the cosine between their CLIP embeddings): right of the axis when the style leads, left when the robot leads, and reaching the edge of its half of the ladder at a difference of ${DIFF_MAX}. 4C ran three weights; the van Gogh column's other rungs come from the 4B sweep, with the same prompts and seeds (the rerun's 4B and 4C images at 4C's three weights are pixel-identical, by report.json).`,
    `The images are crops of the study's contact sheets (${data.sheets.rerun.source} and ${data.sheets.march.source}), ${data.inset} pixels inside each frame's border.`,
  ];
}

// ---------------------------------------------------------------- sentences (words apart from numbers)
function list3(xs) { return xs.length === 1 ? xs[0] : xs.length === 2 ? `${xs[0]} and ${xs[1]}` : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`; }
export function say(data, ch) {
  const T = tags(data), w = weightLabel(data, ch.i);
  const parts = T.map((t) => { const f = frameOf(data, ch, t); return { t, c: clipT(f.clip_content), s: clipT(f.clip_style), ahead: clipT(f.clip_content) === clipT(f.clip_style) ? "even" : Number(f.clip_style) > Number(f.clip_content) ? "style" : "robot" }; });
  const robot = parts.filter((p) => p.ahead === "robot"), style = parts.filter((p) => p.ahead === "style");
  const nums = parts.map((p) => `${STYLE_SHORT[p.t]} ${p.c} against ${p.s}`).join("; ");
  let lead;
  if (robot.length === 3) lead = "CLIP rates all three images closer to the robot prompt than to their own style prompt";
  else if (style.length === 3) lead = "CLIP rates all three images closer to their own style prompt than to the robot prompt";
  else lead = `CLIP rates the ${list3(robot.map((p) => STYLE_SHORT[p.t]))} image${robot.length === 1 ? "" : "s"} closer to the robot prompt and the ${list3(style.map((p) => STYLE_SHORT[p.t]))} image${style.length === 1 ? "" : "s"} closer to ${style.length === 1 ? "its" : "their"} own style prompt`;
  const first = `${ARM_NAME[ch.arm]}, ${w}, seed ${ch.seed}: ${lead} (robot against style: ${nums}).`;
  const xs = T.map((t) => ({ t, x: crossing(data, ch.arm, t, ch.seed) }));
  const none = xs.filter((x) => !x.x);
  let second;
  if (none.length === 3) second = `At this seed, the robot prompt leads at every weight run, in all three styles.`;
  else {
    const said = xs.filter((x) => x.x).map((x) => `${STYLE_SHORT[x.t]}, style weights ${x.x.from} and ${x.x.to}${x.x.gap.length ? ` (${list3(x.x.gap)} not run)` : ""}`);
    second = `At this seed, the last weight run where the robot prompt leads and the first where the style leads are: ${said.join("; ")}${none.length ? `; and for ${list3(none.map((x) => STYLE_SHORT[x.t]))}, the robot prompt leads at every weight run` : ""}.`;
  }
  return `${first} ${second}`;
}
/** One short line for a screen reader after each change. */
export function announce(data, ch) {
  const T = tags(data), n = T.filter((t) => { const f = frameOf(data, ch, t); return Number(f.clip_style) > Number(f.clip_content) && clipT(f.clip_style) !== clipT(f.clip_content); }).length;
  return `${ARM_NAME[ch.arm]}, ${weightLabel(data, ch.i)}, seed ${ch.seed}: the style prompt is ahead in ${n === 0 ? "none of the three styles" : n === 3 ? "all three styles" : `${n} of the three styles`}.`;
}
export function status(st) {
  if (st.touched) return "Choose a weight, a seed, or a run.";
  if (st.reduced) return "";
  return "Stepping through the weights on its own · choose anything to take over";
}
export function first(data) { return { arm: "rerun", seed: data.seeds[0], i: 1 }; }
/** On its own: up the weights, then the other seed, then the other arm. */
export function tour(data) {
  const out = [];
  for (const arm of ARMS) for (const seed of data.seeds) for (let i = 0; i < count(data); i++) out.push({ arm, seed, i });
  return out;
}
export function move(data, ch, key) {
  const n = count(data);
  if (key === "ArrowDown" || key === "ArrowRight") return { ...ch, i: Math.min(n - 1, ch.i + 1) };
  if (key === "ArrowUp" || key === "ArrowLeft") return { ...ch, i: Math.max(0, ch.i - 1) };
  if (key === "Home") return { ...ch, i: 0 };
  if (key === "End") return { ...ch, i: n - 1 };
  return ch;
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
