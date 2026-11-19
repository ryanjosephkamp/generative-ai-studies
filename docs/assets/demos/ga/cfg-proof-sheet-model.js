// The model behind Chapter V's live plate "The proof sheet" (kind cfg-proof-sheet): the sheet's rows
// and frames, which setting is chosen, the numbers on the docket, and every sentence the plate shows.
// No DOM; tools/ga/cfg-proof-sheet.check.mjs imports this file as served and holds it to the study.
//
// A choice is { tab, r, c, extra }: tab "flower" or "fox"; r the row; c the frame within the row (an
// index into the row's measured step counts); extra null, "noise" (the decoded starting latent), or, on
// the fox tab, "ref" (the reference arm's 50-step image). On the flower tab, each row's own 50-step
// image is its reference, its last frame.

export const TABS = ["flower", "fox"];
export const ARM_NAME = { "pndm-leading": "PNDM, leading", "pndm-trailing": "PNDM, trailing", "ddim-leading": "DDIM, leading", "ddim-trailing": "DDIM, trailing" };
export const SCHED = { "pndm-leading": "PNDM", "pndm-trailing": "PNDM", "ddim-leading": "DDIM", "ddim-trailing": "DDIM" };
export const SPACING = { "pndm-leading": "leading", "pndm-trailing": "trailing", "ddim-leading": "leading", "ddim-trailing": "trailing" };
export const JUDGE = { clip: "OpenAI", laion: "LAION" };
export const SCORE_MAX = 40; // the CLIP-score scales run from 0 to 40 points
// the plate's fixed wording, in one place (the check holds each to what the study did)
export const LABELS = {
  tabs: { flower: ["Flower painting", "guidance by steps"], fox: ["Fox in snow", "scheduler by spacing"] },
  notKept: "Image not kept", notKeptSub: "its measured values are below",
  start: ["Decoded", "starting latent"], reference: ["Reference", "the 50-step image"],
  prompt: ["Against the prompt", "CLIP score, points"], toRef: ["Against the 50-step image", "same prompt, seed, and guidance"],
  noiseNone: "The decoded starting latent is not compared with the 50-step image.", refNone: "This frame is the reference.",
  legendKept: "image kept", legendBlank: "measured, image not kept", legendRef: "the 50-step reference",
  legendFox: "Under each frame: its CLIP score minus the decoded starting latent's, by OpenAI's judge, in points.",
  steps: "Step count", scale: "512 px",
};
// what each image shows, by eye (the study's images as kept; the check requires one for every image shown)
export const DESCRIBE = {
  "pndm-leading_p0_s42_g00.0_n003.png": "a dense, multicolored texture with no clear subject",
  "pndm-leading_p0_s42_g00.0_n010.png": "a person in a knit sweater and a belt, holding a bag; no flowers",
  "pndm-leading_p0_s42_g00.0_n030.png": "a person in a knit sweater with clasped hands; no flowers",
  "pndm-leading_p0_s42_g00.0_n050.png": "a person in a knit sweater with clasped hands; no flowers",
  "pndm-leading_p0_s42_g02.0_n003.png": "small dabs of color on dark branches, like a flowering tree",
  "pndm-leading_p0_s42_g02.0_n010.png": "red and white flowers on a blue-green ground, in thick paint",
  "pndm-leading_p0_s42_g02.0_n030.png": "red and white flowers on a blue-green ground, in thick paint",
  "pndm-leading_p0_s42_g02.0_n050.png": "red and white flowers on a blue-green ground, in thick paint",
  "pndm-leading_p0_s42_g07.5_n003.png": "a spray of colored dots on green stems",
  "pndm-leading_p0_s42_g07.5_n010.png": "many red and orange flowers on a blue-green canvas",
  "pndm-leading_p0_s42_g07.5_n030.png": "a few orange and yellow flowers on a teal canvas",
  "pndm-leading_p0_s42_g07.5_n050.png": "a few orange and yellow flowers on a teal canvas, in the 30-step image's layout",
  "pndm-leading_p0_s42_g30.0_n003.png": "a busy, high-contrast patchwork of color",
  "pndm-leading_p0_s42_g30.0_n010.png": "a cluttered, high-contrast flower painting",
  "pndm-leading_p0_s42_g30.0_n030.png": "red and yellow flowers on a bright blue canvas",
  "pndm-leading_p0_s42_g30.0_n050.png": "one large orange flower on a bright blue canvas",
  "pndm-leading_p1_s42_g07.5_n001.png": "colored speckle like the decoded starting latent; no subject",
  "pndm-leading_p1_s42_g07.5_n002.png": "colored speckle like the decoded starting latent; no subject",
  "pndm-leading_p1_s42_g07.5_n003.png": "a snowy forest with a small, dark fox-like shape",
  "pndm-trailing_p1_s42_g07.5_n001.png": "a blurred orange shape on a pale ground",
  "pndm-trailing_p1_s42_g07.5_n002.png": "a fox-like face in garish blue, red, and orange",
  "pndm-trailing_p1_s42_g07.5_n003.png": "a fox-like face in garish colors, a little sharper",
  "ddim-leading_p1_s42_g07.5_n001.png": "colored speckle like the decoded starting latent; no subject",
  "ddim-leading_p1_s42_g07.5_n002.png": "small red dots on a gray-green ground",
  "ddim-leading_p1_s42_g07.5_n003.png": "a blurred orange fox in a snowy forest",
  "ddim-trailing_p1_s42_g07.5_n001.png": "a blurred orange shape on a pale ground",
  "ddim-trailing_p1_s42_g07.5_n002.png": "a soft-focus fox in snow",
  "ddim-trailing_p1_s42_g07.5_n003.png": "a red fox in snow, sharper",
  "pndm-leading_p1_s42_g07.5_n050.png": "a red fox sitting in snow",
  "noise_s42.png": "colored speckle with no subject",
};
export const describe = (img) => DESCRIBE[img] || "";
export const COS_MIN = 0.5; // the control strip under each flower row draws the cosine from 0.5 to 1

// ---------------------------------------------------------------- rounding, as paper/make_numbers.py does
/** Half up at `places`, after rounding to 10 places (make_numbers.py's dec). */
export function half(x, places) {
  const v = Number(x);
  if (!Number.isFinite(v)) return "";
  const s = String(Number(v.toFixed(10)));
  const m = s.match(/^(-?)(\d+)(?:\.(\d+))?(?:e([+-]\d+))?$/);
  let neg = m[1] === "-", ip = m[2], fp = m[3] || "";
  if (m[4]) { // tiny values in exponent form (|v| < 1e-6)
    const e = Number(m[4]);
    const digits = ip + fp, point = ip.length + e;
    if (point <= 0) { ip = "0"; fp = "0".repeat(-point) + digits; } else { ip = digits.slice(0, point) || "0"; fp = digits.slice(point); }
  }
  const all = BigInt(ip + fp.padEnd(places + 1, "0").slice(0, places + 1));
  let q = all / 10n;
  if (all % 10n >= 5n) q += 1n;
  let t = q.toString().padStart(places + 1, "0");
  t = places ? `${t.slice(0, -places)}.${t.slice(-places)}` : t;
  if (neg && /[1-9]/.test(t)) return `−${t}`;
  return t;
}
/** A signed value: "+12.26", "−0.01", or "0.00" when it rounds to zero. */
export function signed(x, places) {
  const t = half(x, places);
  if (t.startsWith("−") || !/[1-9]/.test(t)) return t;
  return `+${t}`;
}
const g1 = (g) => String(Number(g)); // "7.5" for "7.5", "0" for "0.0"

// ---------------------------------------------------------------- the sheet
export function rows(data, tab) { return data[tab].rows; }
export function cellAt(data, ch) {
  if (ch.extra === "noise") return null;
  if (ch.extra === "ref") return data.fox.reference;
  return data[ch.tab].rows[ch.r].cells[ch.c];
}
export function rowLabel(data, tab, r) {
  const row = data[tab].rows[r];
  return tab === "flower" ? { big: g1(row.guidance), small: "guidance" } : { big: SCHED[row.arm], small: SPACING[row.arm] };
}
/** The frames of a row in order, with whether each has a kept image ("blank" frames were measured, not kept). */
export function frames(data, tab, r) {
  return data[tab].rows[r].cells.map((c, i) => ({ c: i, steps: c.steps, kept: !!c.image, tile: c.image ? c.tile : null, ref: tab === "flower" && i === data[tab].rows[r].cells.length - 1 }));
}
/** The step counts the sheet heads with a number: those with kept images. */
export function keptSteps(data, tab) {
  return [...new Set(data[tab].rows.flatMap((row) => row.cells.filter((c) => c.image).map((c) => c.steps)))].sort((a, b) => a - b);
}
/** The control strip under a flower row: the cosine (OpenAI) to the 50-step image at each step count, as a height in 0..1. */
export function strip(data, r) {
  return data.flower.rows[r].cells.map((c, i) => ({ c: i, steps: c.steps, ref: c.clip_cos === null,
    h: c.clip_cos === null ? null : Math.max(0, Math.min(1, (Number(c.clip_cos) - COS_MIN) / (1 - COS_MIN))) }));
}
export const thresholdHeight = (data) => (Number(data.thresholds.cos) - COS_MIN) / (1 - COS_MIN);

// ---------------------------------------------------------------- what is chosen
export function first(data) {
  // guidance 7.5 at 10 steps: the assignment's setting
  const r = data.flower.rows.findIndex((row) => row.guidance === "7.5");
  return { tab: "flower", r, c: data.flower.rows[r].cells.findIndex((c) => c.steps === 10), extra: null };
}
export function firstOf(data, tab) {
  if (tab === "flower") return first(data);
  return { tab: "fox", r: 0, c: 1, extra: null }; // PNDM, leading, 2 steps: the default that fails
}
/** The image the glass shows (a file name), or null when the setting's image was not kept. */
export function imageOf(data, ch) {
  if (ch.extra === "noise") return data.noise.image;
  const c = cellAt(data, ch);
  return c.image;
}
export function tileOf(data, ch) {
  const order = data[ch.tab].sheet.order;
  const img = imageOf(data, ch);
  return img ? order.indexOf(img) : -1;
}
/** The reference the chosen frame is compared with: its row's 50-step frame (flower) or the fox reference. */
export function refOf(data, ch) {
  if (ch.tab === "flower") { const n = data.flower.rows[ch.r].cells.length - 1; return { tab: "flower", r: ch.r, c: n, extra: null }; }
  return { tab: "fox", r: ch.r, c: ch.c, extra: "ref" };
}
export function isRef(data, ch) {
  if (ch.extra === "ref") return true;
  return ch.tab === "flower" && !ch.extra && ch.c === data.flower.rows[ch.r].cells.length - 1;
}

// ---------------------------------------------------------------- names
export function settingName(data, ch) {
  if (ch.extra === "noise") return { title: "The decoded starting latent", sub: `Seed ${data.seed}, before any denoising step` };
  const c = cellAt(data, ch);
  const steps = `${c.steps} step${c.steps === 1 ? "" : "s"}`;
  if (ch.tab === "flower") {
    const row = data.flower.rows[ch.r];
    return { title: `Guidance ${g1(row.guidance)} · ${steps}`, sub: `${ARM_NAME[row.arm]} spacing · seed ${data.seed}` };
  }
  const arm = ch.extra === "ref" ? "pndm-leading" : data.fox.rows[ch.r].arm;
  return { title: `${ARM_NAME[arm]} · ${steps}`, sub: `Guidance ${g1(data.fox.rows[0].guidance)} · seed ${data.seed}` };
}
export function frameLabel(data, ch) {
  const n = settingName(data, ch);
  const c = cellAt(data, ch);
  const kept = !c || c.image ? "" : ", image not kept";
  const ref = isRef(data, ch) ? ", the 50-step reference" : "";
  const lead = ch.tab === "fox" && c ? `; ${signed(Number(c.clip) - Number(data.noise.fox.clip), 2)} points from the decoded starting latent by OpenAI's judge` : "";
  return `${n.title}${ref}${kept}${lead}`;
}
/** The control strip under a flower row, in words, for a screen reader. */
export function stripText(data, r) {
  const row = data.flower.rows[r];
  return `Guidance ${g1(row.guidance)}, cosine by OpenAI's judge to the 50-step image: ${row.cells.map((c) => `${c.steps} step${c.steps === 1 ? "" : "s"} ${c.clip_cos === null ? "the reference" : half(c.clip_cos, 3)}`).join(", ")}.`;
}
/** The step counts the chosen row measured, for the step picker (on the fox sheet, then the reference). */
export function picker(data, ch) {
  const r = ch.extra === "noise" ? null : ch.r;
  if (r === null) return [];
  const out = data[ch.tab].rows[r].cells.map((c, i) => ({ ch: { tab: ch.tab, r, c: i, extra: null }, steps: c.steps, kept: !!c.image }));
  if (ch.tab === "fox") out.push({ ch: { tab: "fox", r, c: 0, extra: "ref" }, steps: data.fox.reference.steps, kept: true, ref: true });
  return out;
}
/** The status line, from the plate's state. */
export function status(data, st) {
  if (st.touched) return "Tap a frame or a step count, or use the arrow keys on the sheet, to read another.";
  if (st.reduced) return "";
  return sayTour(data, st.tab);
}

// ---------------------------------------------------------------- the docket
/** Every number the docket prints for a choice, rounded as the paper rounds. */
export function docket(data, ch) {
  const tab = ch.tab, noise = data.noise[tab];
  if (ch.extra === "noise") {
    return { kind: "noise", judges: ["clip", "laion"].map((j) => ({ j, name: JUDGE[j], score: half(noise[j], 2), noise: half(noise[j], 2), lead: null, medLead: null, at: Number(noise[j]) / SCORE_MAX, noiseAt: Number(noise[j]) / SCORE_MAX })), sims: null };
  }
  const c = cellAt(data, ch);
  const judges = ["clip", "laion"].map((j) => ({
    j, name: JUDGE[j], score: half(c[j], 2), noise: half(noise[j], 2), lead: signed(Number(c[j]) - Number(noise[j]), 2),
    medLead: signed(c.median[`${j}_lead`], 2), at: Number(c[j]) / SCORE_MAX, noiseAt: Number(noise[j]) / SCORE_MAX,
  }));
  const ref = isRef(data, ch);
  const sims = ref ? null : [
    { m: "clip_cos", name: "Cosine, OpenAI", thr: data.thresholds.cos },
    { m: "laion_cos", name: "Cosine, LAION", thr: data.thresholds.cos },
    { m: "ssim", name: "SSIM", thr: data.thresholds.ssim },
  ].map((s) => ({ ...s, value: half(c[s.m], 3), median: half(c.median[s.m], 3), at: Number(c[s.m]), medAt: c.median[s.m], thrAt: Number(s.thr), over: Number(c[s.m]) >= Number(s.thr) }));
  return { kind: c.image ? (ref ? "ref" : "kept") : "blank", judges, sims, nPairs: c.n_pairs };
}

// ---------------------------------------------------------------- sentences (words apart from numbers)
const pts = (x) => `${x.replace(/^[+−]/, "")} point${x.replace(/^[+−]/, "") === "1.00" ? "" : "s"}`;
function leadWords(lead, who) {
  // a difference that rounds to 0.00 is not equality: say how close it is
  if (!/[1-9]/.test(lead)) return `the same as the decoded starting latent to two decimal places by ${who} judge`;
  return lead.startsWith("−") ? `${pts(lead)} below the decoded starting latent by ${who} judge` : `${pts(lead)} above the decoded starting latent by ${who} judge`;
}
/** The sentence under the docket. */
export function say(data, ch) {
  const d = docket(data, ch);
  if (d.kind === "noise") {
    const p = ch.tab === "flower" ? "the flower prompt" : "the fox prompt";
    return `This is the decoded starting latent: seed ${data.seed}'s starting latent, decoded as an image without any denoising step; every run on this sheet starts from that latent. Against ${p}, it scores ${d.judges[0].score} by OpenAI's judge and ${d.judges[1].score} by LAION's, the baseline the frames' scores are measured from.`;
  }
  const c = cellAt(data, ch), [o, l] = d.judges;
  const scoreS = `It scores ${leadWords(o.lead, "OpenAI's")} (median of the ${d.nPairs} prompt-seed pairs at this setting: ${o.medLead}) and ${leadWords(l.lead, "LAION's")}.`;
  const g0 = ch.tab === "flower" && Number(data.flower.rows[ch.r].guidance) === 0 ? " At guidance 0, this loop uses the empty-prompt prediction alone, so the prompt has no effect." : "";
  if (d.kind === "ref") return `This is the 50-step image of PNDM with leading spacing, the reference ${ch.tab === "flower" ? "the other frames in its row are" : "every scheduler and spacing frame on this sheet is"} compared with. ${scoreS}${g0}`;
  const [cos, , ss] = d.sims;
  const simS = `To the 50-step image, its cosine (OpenAI) is ${cos.value}, ${cos.over ? "at or above" : "below"} the study's ${cos.thr} bound, and its SSIM is ${ss.value}, ${ss.over ? "at or above" : "below"} ${ss.thr}.`;
  const blank = d.kind === "blank" ? `Image not kept: the run measured this setting, but the repository keeps only ${data.n_kept} of the run's ${data.n_images.toLocaleString("en-US")} image files. ` : "";
  return `${blank}${scoreS} ${simS}${g0}`;
}
/** The notes under the plate. */
export function notes(data) {
  const c = shownCounts(data);
  return [
    `The run made ${data.n_runs.toLocaleString("en-US")} images and decoded ${data.n_noise} starting latents; the repository keeps ${data.n_kept} of those ${data.n_images.toLocaleString("en-US")} files. This plate shows ${c.flower} flower images, ${c.fox} fox images, and the one decoded starting latent the two tabs share, which has no prompt. Each tab is one prompt-seed pair of the ${data.n_pairs}, an example only. Each scheduler frame is a separate run with its own timesteps, not a moment in another frame's run.`,
    `A CLIP score is 100 times the cosine between the image's and the prompt's embeddings, by OpenAI's judge (whose text encoder conditions Stable Diffusion 1.5) and by LAION's (trained separately); the decoded starting latent's score is the baseline. To compare a frame with the 50-step image of the same prompt, seed, and guidance (PNDM with leading spacing), the plate gives the cosine between their CLIP image embeddings, by each judge, and their SSIM in grayscale at full size. The study's settling measures use two separate bounds: a cosine of ${data.thresholds.cos}, and an SSIM of ${data.thresholds.ssim}. Medians are over the ${data.n_pairs} prompt-seed pairs at the same setting.`,
    `The small frames on the sheet are ${data.flower.sheet.tile}-pixel reductions of the study's ${data.flower.sheet.tile * data.flower.sheet.block}-pixel images: each pixel is the mean of a ${data.flower.sheet.block} × ${data.flower.sheet.block} block, rounded to the nearest level. The glass shows the study's own files.`,
  ];
}
/** How many of the plate's images are the flower's, the fox's, and the shared decoded latent. */
export function shownCounts(data) {
  const flower = new Set(), fox = new Set([data.fox.reference.image]);
  for (const row of data.flower.rows) for (const c of row.cells) if (c.image) flower.add(c.image);
  for (const row of data.fox.rows) for (const c of row.cells) if (c.image) fox.add(c.image);
  return { flower: flower.size, fox: fox.size, latent: 1 };
}
/** The docket, drawn: two blocks of measuring rules, as HTML markup for the chosen frame. */
export function docketHTML(data, ch) {
  const d = docket(data, ch), esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const at = (x) => Math.max(0, Math.min(1, x));
  const mark = (cls, x) => `<i class="${cls}" style="left:${(100 * at(x)).toFixed(3)}%"></i>`;
  const span = (cls, x0, x1) => `<i class="${cls}" style="left:${(100 * Math.min(at(x0), at(x1))).toFixed(3)}%;width:${(100 * Math.abs(at(x1) - at(x0))).toFixed(3)}%"></i>`;
  const scale = (marks, labels) => `<span class="cps-scale" aria-hidden="true">${[0, 0.25, 0.5, 0.75, 1].map((t) => `<i class="tk" style="left:${t * 100}%"></i>`).join("")}${marks.join("")}${labels.map((l) => `<span class="lb" style="left:${l[0] * 100}%">${l[1]}</span>`).join("")}</span>`;
  let h = `<div class="cps-block"><h4>${LABELS.prompt[0]} <span>${LABELS.prompt[1]}</span></h4>`;
  for (const j of d.judges) {
    const items = [mark("nz", j.noiseAt), ...(d.kind === "noise" ? [] : [span("ld", j.noiseAt, j.at), mark("me", j.at)])];
    h += `<div class="cps-line" data-j="${j.j}"><span class="cps-ln">${esc(j.name)}</span><span class="cps-lv">${esc(j.score)}</span>
      <span class="cps-lsc">${scale(items, [[0, "0"], [0.5, String(SCORE_MAX / 2)], [1, String(SCORE_MAX)]])}</span>
      <span class="cps-lx">${d.kind === "noise" ? "the baseline" : `<b>${esc(j.lead)}</b> from the decoded starting latent’s\u00a0${esc(j.noise)}<br><i>median of ${d.nPairs} pairs ${esc(j.medLead)}</i>`}</span></div>`;
  }
  h += `</div><div class="cps-block"><h4>${LABELS.toRef[0]} <span>${LABELS.toRef[1]}</span></h4>`;
  if (d.kind === "noise") h += `<p class="cps-none">${LABELS.noiseNone}</p>`;
  else if (!d.sims) h += `<p class="cps-none">${LABELS.refNone}</p>`;
  else for (const sm of d.sims) {
    const items = [mark("th", sm.thrAt), mark("md", sm.medAt), mark("me", sm.at)];
    h += `<div class="cps-line" data-m="${sm.m}"><span class="cps-ln">${esc(sm.name)}</span><span class="cps-lv">${esc(sm.value)}</span>
      <span class="cps-lsc">${scale(items, [[0, "0"], [0.5, "0.5"], [1, "1"]])}</span>
      <span class="cps-lx">bound ${esc(sm.thr)}<br><i>median of ${d.nPairs} pairs ${esc(sm.median)}</i></span></div>`;
  }
  h += `</div><p class="cps-key" aria-hidden="true"><span><i class="cps-k-me"></i>this frame</span><span><i class="cps-k-nz"></i>the decoded starting latent</span><span><i class="cps-k-md"></i>median of the ${data.n_pairs} pairs</span><span><i class="cps-k-th"></i>the study's bound</span></p>`;
  return h;
}
/** Every file the glass can show: the frames with kept images, the fox reference, and the decoded starting latent. */
export function shownImages(data) {
  const set = new Set([data.noise.image, data.fox.reference.image]);
  for (const tab of TABS) for (const row of data[tab].rows) for (const c of row.cells) if (c.image) set.add(c.image);
  return [...set].sort();
}
/** One short line for a screen reader after each change. */
export function announce(data, ch) {
  const n = settingName(data, ch), d = docket(data, ch);
  if (d.kind === "noise") return `The decoded starting latent: ${d.judges[0].score} by OpenAI's judge.`;
  const o = d.judges[0];
  const head = `${n.title}${d.kind === "blank" ? ", image not kept" : d.kind === "ref" ? ", the 50-step reference" : ""}`;
  return d.sims ? `${head}: ${o.score} by OpenAI's judge, ${o.lead} from the decoded starting latent; cosine ${d.sims[0].value} to the 50-step image.` : `${head}: ${o.score} by OpenAI's judge, ${o.lead} from the decoded starting latent.`;
}
/** The status line while the sheet reads itself. */
export function sayTour(data, tab) { return tab === "flower" ? "Reading the kept frames on its own · tap a frame to take over" : "Reading the fox frames on its own · tap a frame to take over"; }

// ---------------------------------------------------------------- moving
/** Arrow keys over the sheet: left and right through every measured step count, up and down to the
 *  nearest step count in the next row (kept frames first), Home and End to the row's ends. */
export function move(data, ch, key) {
  // the grid's keys move among the frames with kept images (the step picker reaches the others)
  if (ch.extra) return ch;
  const rs = data[ch.tab].rows, row = rs[ch.r].cells;
  const kept = (cells) => cells.map((c, i) => (c.image ? i : -1)).filter((i) => i >= 0);
  const k = kept(row);
  if (key === "ArrowLeft") { const prev = k.filter((i) => i < ch.c); return prev.length ? { ...ch, c: prev[prev.length - 1] } : ch; }
  if (key === "ArrowRight") { const next = k.filter((i) => i > ch.c); return next.length ? { ...ch, c: next[0] } : ch; }
  if (key === "Home") return k.length ? { ...ch, c: k[0] } : ch;
  if (key === "End") return k.length ? { ...ch, c: k[k.length - 1] } : ch;
  if (key === "ArrowUp" || key === "ArrowDown") {
    const r = ch.r + (key === "ArrowUp" ? -1 : 1);
    if (r < 0 || r >= rs.length) return ch;
    const steps = row[ch.c].steps, next = rs[r].cells, kk = kept(next);
    if (!kk.length) return ch;
    let best = kk[0];
    for (const i of kk) if (Math.abs(next[i].steps - steps) < Math.abs(next[best].steps - steps)) best = i;
    return { ...ch, r, c: best };
  }
  return ch;
}
/** One step count more or fewer in the chosen row, including frames whose image was not kept. */
export function step(data, ch, dir) {
  if (ch.extra === "noise") return ch;
  if (ch.extra === "ref") return dir < 0 ? { ...ch, extra: null, c: data.fox.rows[ch.r].cells.length - 1 } : ch;
  const n = data[ch.tab].rows[ch.r].cells.length;
  const c = ch.c + dir;
  if (ch.tab === "fox" && c >= n) return { ...ch, extra: "ref" };
  return { ...ch, c: Math.max(0, Math.min(n - 1, c)) };
}
/** The order the plate reads its kept frames in, on its own: guidance 7.5 first, along each row. */
export function tour(data, tab) {
  const out = [];
  const rs = data[tab].rows;
  const order = tab === "flower" ? [rs.findIndex((r) => r.guidance === "7.5"), ...rs.map((_, i) => i).filter((i) => rs[i].guidance !== "7.5")] : rs.map((_, i) => i);
  for (const r of order) rs[r].cells.forEach((c, i) => { if (c.image) out.push({ tab, r, c: i, extra: null }); });
  if (tab === "fox") out.push({ tab, r: 0, c: 0, extra: "ref" });
  return out;
}
export const same = (a, b) => a.tab === b.tab && a.r === b.r && a.c === b.c && (a.extra || null) === (b.extra || null);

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
