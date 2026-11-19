// The model behind Chapter X's live plate "Which attention layers carry the painting": Experiment 3's
// settings as maps of SDXL's upsampling blocks, with the adapter's scale on each attention layer, and
// each image's measured change from the adapter-off image and its color-histogram overlap with the
// painting, per seed. The maps follow the paper's methods: the first two upsampling blocks hold three
// attention layers each, the third holds none, and an entry for a block without attention layers is
// dropped, which leaves every adapter layer at 0 (the adapter-off control). This module shapes the
// settings, names them as the paper's Table II does, rounds as the paper does, and writes every
// sentence the plate shows, as functions of numbers. Pure functions, no DOM: adapter-layer-map.js
// draws them, and tools/ga/adapter-layer-map.check.mjs holds them to the study's files and the paper.

export const MINUS = "−";
/** SDXL's upsampling blocks and their attention layers, as the paper's methods give them. */
export const BLOCKS = [{ id: "block_0", layers: 3 }, { id: "block_1", layers: 3 }, { id: "block_2", layers: 0 }];
/** The three groups of Experiment 3 that have an adapter-off image to compare with, and what each varies. */
export const GROUPS = [
  { id: "3a", label: "3A", what: "which layers of up block 0", does: "turns on different sets of the three attention layers in up block 0, each at 1.0" },
  { id: "3b", label: "3B", what: "which block's middle layer", does: "turns on the middle attention layer of up block 0 or of up block 1, at 1.0; its third run names up block 2, which has no attention layers, and is the adapter-off control" },
  { id: "3c", label: "3C", what: "the middle layer's scale", does: "sets the middle attention layer of up block 0 to different scales, with every other layer at 0" },
];
/** The shared control: 3B's setting for up block 2, read as the adapter off. */
export const OFF_NAME = "Adapter off (3B's control)";
/**
 * The control's name on the chart: under the axis, at 0, where the adapter-off pair stands (each is 0 from
 * itself), so it never runs under another map.
 */
export const OFF_LABEL = "↑ adapter off (3B's control), at 0";
/** The scatter's axes: change on the 0 to 255 scale, overlap with the painting. */
export const X_MAX = 50;
export const Y_MIN = 0.1, Y_MAX = 0.5;
export const HALF = { change: 0.005, overlap: 0.00005 };

// ---- numbers as the paper prints them ------------------------------------------------------------------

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
/** make_numbers.py's safe(): n places, or null where the stored digits cannot settle them. */
export function settled(x, n, half) {
  if (x === 0) return dec(0, n);
  const a = dec(Math.max(x - half, 0), n), b = dec(x, n), c = dec(x + half, n);
  return a === b && b === c ? b : null;
}
/** The change as Table II prints it: as stored, two places; 0 for the adapter-off image itself. */
export const fmtChange = (x) => (x === 0 ? "0" : dec(x, 2));
/** The overlap as Table II prints it (make_numbers.py's s_): two places, or as stored where not settled. */
export const fmtOverlap = (x) => settled(x, 2, HALF.overlap) ?? dec(x, 4);
/** A scale as the maps print it: "0.25", "0.5", "1.0", "1.5". */
export const scaleWord = (s) => (s === 1 ? "1.0" : String(Number(s.toFixed(2))));
const list = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs.at(-1)}`);

// ---- the settings ----------------------------------------------------------------------------------------

/** The scale the adapter actually applies at every attention layer: entries for blocks without layers are dropped. */
export function effective(setting) {
  return BLOCKS.map((b) => {
    const named = setting.config[b.id];
    return Array.from({ length: b.layers }, (_, k) => (named ? named[k] : 0));
  });
}
/** The layers on: [{block, layer (1-based), scale}]. */
export function onLayers(setting) {
  const out = [];
  effective(setting).forEach((ls, bi) => ls.forEach((s, k) => { if (s) out.push({ block: bi, layer: k + 1, scale: s }); }));
  return out;
}
/** The setting's name, as the paper's Table II names it. */
export function nameOf(setting) {
  const on = onLayers(setting);
  if (!on.length) return "Adapter off";
  if (on.length === 1) {
    const l = on[0];
    if (l.block !== 0) return `Layer ${l.layer} of up block ${l.block}`;
    if (l.scale !== 1) return `Layer ${l.layer} at ${scaleWord(l.scale)}`;
    return `Layer ${l.layer} only`;
  }
  if (on.every((l) => l.block === 0 && l.scale === 1)) return on.length === 3 ? "All three layers" : `Layers ${list(on.map((l) => String(l.layer)))}`;
  return on.map((l) => `layer ${l.layer} of up block ${l.block} at ${scaleWord(l.scale)}`).join(", ");
}
/**
 * The setting's name on the plate (the row of maps, the docket, the sentences): Table II's name, except
 * that in 3C's row, which sets the middle layer's scale, every setting is named by its scale, the 1.0 one
 * too ("Layer 2 at 1.0", where Table II says "Layer 2 only").
 */
export function labelOf(setting) {
  const on = onLayers(setting);
  if (setting.sub === "3c" && on.length === 1 && on[0].block === 0) return `Layer ${on[0].layer} at ${scaleWord(on[0].scale)}`;
  return nameOf(setting);
}
/** The name with the default marked: "Layer 2 at 1.0 (the default)". */
export const labelWithDefault = (setting) => `${setting.off ? OFF_NAME : labelOf(setting)}${isDefault(setting) ? " (the default)" : ""}`;
export const settingOf = (data, id) => data.settings.find((s) => s.id === id);
export const offOf = (data) => data.settings.find((s) => s.off);
/** The default: the middle layer of up block 0 at 1.0. */
export const isDefault = (s) => { const on = onLayers(s); return on.length === 1 && on[0].block === 0 && on[0].layer === 2 && on[0].scale === 1; };
/** Settings that made the same images as this one: the same file at every seed both ran. */
export function sameAs(data, s) {
  const m = (x) => new Map(x.images.map((i) => [i.seed, i.md5]));
  const a = m(s);
  return data.settings.filter((o) => {
    if (o === s) return false;
    const b = m(o), common = [...a.keys()].filter((k) => b.has(k));
    return common.length > 0 && common.every((k) => a.get(k) === b.get(k));
  });
}
/** A group's settings, in the order the picker sets them: 3A by layers, 3B by block, 3C by scale. */
export function groupSettings(data, g) {
  const ss = data.settings.filter((s) => s.sub === g);
  const key = (s) => {
    const e = effective(s), cfgBlock = Object.keys(s.config)[0];
    if (g === "3a") { const on = e[0].map((x) => (x ? 1 : 0)); return on.reduce((a, b) => a + b, 0) * 10 + (on[0] ? 0 : on[1] ? 1 : 2); }
    if (g === "3b") return Number(cfgBlock.split("_")[1]);
    return e[0][1];
  };
  return ss.sort((a, b) => key(a) - key(b));
}
/** 3A's layer patterns the study did not run (every pattern of the three layers but none). */
export function notRun3A(data) {
  const run = new Set(groupSettings(data, "3a").map((s) => effective(s)[0].map((x) => (x ? 1 : 0)).join("")));
  const out = [];
  for (let m = 1; m < 8; m++) {
    const p = [4, 2, 1].map((b) => (m & b ? 1 : 0)).join("");
    if (!run.has(p)) out.push(p);
  }
  return out;
}
/** The plate's own reading: through the three groups, each setting in turn. */
export function readingOrder(data) {
  return GROUPS.flatMap((g) => groupSettings(data, g.id).map((s) => ({ group: g.id, id: s.id })));
}

// ---- words ------------------------------------------------------------------------------------------------

/** The sentence about the chosen setting. */
export function saySetting(data, s) {
  const on = onLayers(s);
  const imgs = s.images.filter((i) => i.change !== null), extra = s.images.filter((i) => i.change === null);
  const xs = imgs.map((i) => `${fmtChange(i.change)} and ${fmtOverlap(i.overlap)} at seed ${i.seed}`);
  if (s.off) {
    const cfg = Object.keys(s.config)[0];
    return `The adapter-off images, the control every experiment here is compared with: 3B's setting named up ${cfg.replace("_", " ")}, which has no attention layers, so by SDXL's block layout and Diffusers' code the entry was dropped and every adapter layer is at 0 (an inference: the Colab Diffusers version was not logged). Their colors overlap the painting's by ${list(s.images.map((i) => `${fmtOverlap(i.overlap)} at seed ${i.seed}`))}.`;
  }
  const where = on.map((l) => `layer ${l.layer} of up block ${l.block}${l.scale !== 1 ? ` at ${scaleWord(l.scale)}` : ""}`);
  const head = `${labelWithDefault(s)}: the adapter acts on ${list(where)}, and every other layer is at 0. `
    + `Change from the adapter-off image, then overlap with the painting: ${xs.join("; ")}.`;
  const tail = extra.length ? ` At ${list(extra.map((i) => `seed ${i.seed}`))}, which has no adapter-off image, the overlap is ${list(extra.map((i) => fmtOverlap(i.overlap)))}.` : "";
  return head + tail;
}
/** The sentence for the group: how far its settings with the middle layer of up block 0 sit from those without. */
export function sayGroup(data, g) {
  const ss = groupSettings(data, g).filter((s) => !s.off);
  const withMid = ss.filter((s) => effective(s)[0][1] === 1), without = ss.filter((s) => effective(s)[0][1] === 0);
  const ch = (xs) => xs.flatMap((s) => s.images.filter((i) => i.change !== null).map((i) => i.change));
  const rng = (v, f) => `${f(Math.min(...v))} to ${f(Math.max(...v))}`;
  const grp = GROUPS.find((x) => x.id === g);
  if (g === "3c") {
    // the change from the adapter-off image at the measured scales, one sentence per seed
    const seeds = ss[0].images.filter((i) => i.change !== null).map((i) => i.seed);
    const scales = ss.map((s) => scaleWord(effective(s)[0][1]));
    const parts = seeds.map((seed) => {
      const v = ss.map((s) => s.images.find((i) => i.seed === seed).change);
      const rises = v.every((x, k) => !k || x > v[k - 1]);
      return `At seed ${seed}, the change from the adapter-off image ${rises ? "rises at each measured scale" : "goes"}, from ${fmtChange(v[0])} at ${scales[0]} to ${fmtChange(v.at(-1))} at ${scales.at(-1)}.`;
    });
    return `${grp.label} ${grp.does}: ${list(scales)}. ${parts.join(" ")}`;
  }
  if (!withMid.length || !without.length) return `${grp.label} ${grp.does}.`;
  const seeds = list([...new Set(ss.flatMap((s) => s.images.filter((i) => i.change !== null).map((i) => String(i.seed))))]);
  return `${grp.label} ${grp.does}. With the middle layer of up block 0 on at 1.0, the change from the adapter-off image is ${rng(ch(withMid), fmtChange)}; with the adapter on but without that layer, ${rng(ch(without), fmtChange)}; and the adapter-off images are 0 from themselves (seeds ${seeds}).`;
}
export const sayNotRun = (p) => `Layers [${p.split("").join(", ")}] of up block 0: not run.`;

/** One short announcement for a discrete choice. */
export function announce(data, s) {
  const name = s.off ? OFF_NAME : labelOf(s);
  const xs = s.images.filter((i) => i.change !== null);
  return `${name}: change from the adapter-off image ${list(xs.map((i) => `${fmtChange(i.change)} at seed ${i.seed}`))}; overlap ${list(s.images.map((i) => `${fmtOverlap(i.overlap)} at seed ${i.seed}`))}.`;
}

/** The fixed words the view prints: the axis name, the key, and the notes. */
export function words(data) {
  return {
    axis: "Overlap with the painting, up; change from the adapter-off image, across",
    key: ["seed 42", "seed 123", "an attention layer, inked to its scale", "a doubled edge: a scale above 1 (the cell is full at 1)", "up block 2: no attention layers"],
    hint: "Where maps overlap, tapping the same place again steps to the next one.",
    notes: `All images: the prompt “${data.prompt}”, the painting as reference, Experiments 3A to 3C. Change is the mean absolute difference of RGB values (0 to 255, at 256 by 256 pixels) from the adapter-off image of the same seed, as <code>image_comparisons.csv</code> stores it; overlap is the 8 by 8 by 8 color-histogram overlap with the painting, 1 for identical color distributions. Only seeds 42 and 123 have an adapter-off image, so 3A's seed 456 has an overlap but no place on the chart. The adapter-off images come from 3B's setting for up block 2 and serve as the control for all three experiments; that they have the adapter off is the paper's inference from SDXL's block layout and Diffusers' code (the first two upsampling blocks hold three attention layers each and the third none, every layer a setting does not name is at 0, and an entry for a block without attention layers is dropped), since the Colab Diffusers version was not logged. Three settings made the same images at the seeds they share (3A's layer 2 only, 3B's up block 0, and 3C's 1.0). 3D and 3E are left out: their runs with the cat prompt and the painting repeat the default's image files at seeds 42 and 123; 3D's other prompts have no adapter-off image with the same prompt; and the study stores no paired change for 3E's runs with the photo as reference.`,
  };
}

/** The chart's frame and its two scales, for a width. */
export function chartScale(W, phone) {
  // the change figures under the axis at bot + 16, and the control's name in its own row under them
  const H = phone ? 316 : 336, L = phone ? 34 : 40, R = W - 14, top = 14, bot = H - 46, offY = bot + 34;
  return { H, L, R, top, bot, offY, x: (v) => L + (v / X_MAX) * (R - L), y: (v) => bot - ((v - Y_MIN) / (Y_MAX - Y_MIN)) * (bot - top) };
}
/** How much of a cell a scale inks (full at 1), and whether its edge is doubled (a scale above 1). */
export const fillOf = (scale) => Math.min(1, Math.max(0, scale));
export const doubled = (scale) => scale > 1;
/**
 * A tap on the chart: the image whose measured point is nearest. Points within `near` pixels of the
 * nearest count as one place, and a second tap there moves to the next of them, so every image can be
 * reached.
 */
export function pickNearest(points, px, py, lastKey, near = 8) {
  if (!points.length) return null;
  const d = points.map((p) => ({ p, d: Math.hypot(p.cx - px, p.cy - py) })).sort((a, b) => a.d - b.d || (a.p.key < b.p.key ? -1 : 1));
  const group = d.filter((x) => x.d - d[0].d <= near).map((x) => x.p);
  const k = group.findIndex((p) => p.key === lastKey);
  return k >= 0 ? group[(k + 1) % group.length] : group[0];
}
/** A group change, announced with the setting it leaves chosen. */
export function announceGroup(data, g, s) {
  const grp = GROUPS.find((x) => x.id === g);
  return `${grp.label} ${grp.does}. ${announce(data, s)}`;
}
export const unavailable = "The data for this plate did not load, so it shows nothing.";
export function valid(data) {
  if (!(data && Array.isArray(data.settings) && data.settings.length && data.settings.some((s) => s.off) && data.stored)) return false;
  try {
    // every group has a setting besides the control, 3A has the default, and every setting has images
    return GROUPS.every((g) => groupSettings(data, g.id).some((s) => !s.off)) && groupSettings(data, "3a").some((s) => isDefault(s))
      && data.settings.every((s) => Array.isArray(s.images) && s.images.length && s.config);
  } catch { return false; }
}
