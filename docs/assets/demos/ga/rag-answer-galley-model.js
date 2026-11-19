// The model behind Chapter XII's live figure "Every rerun answer in the top_k sweep" (the paper's
// Fig. 2), set as galleys of type. Each rerun answer at the 768-token budget is one line, as long as
// the answer against that budget (the measure): an answer that ended on its own stops short of the
// margin with a full stop, and one the budget stopped runs to the margin and is cut there. There is
// one galley per top_k, each holding its 27 answers (three documents, three queries, three replicates,
// each replicate with its own logged sampling seed), set by document or by length. From the rerun's committed records
// (hw11_experiments/rerun_20261112/units.csv), this module orders the lines, places them, computes
// the medians and counts, and writes every sentence the plate shows, as functions of numbers. Pure
// functions, no DOM: rag-answer-galley.js draws them, and tools/ga/rag-answer-galley.check.mjs
// holds them to the study's files and the paper.

export const MINUS = "−";

// ---- numbers as the paper prints them -------------------------------------------------------------

/** x rounded half up to a number of decimals, after rounding to 10 places (paper/make_numbers.py's dec). */
export function halfUp(x, places) {
  const neg = x < 0;
  const [ip, fp] = Math.abs(x).toFixed(10).split(".");
  const unit = 10n ** BigInt(10 - places);
  const all = BigInt(ip + fp);
  let q = all / unit;
  if ((all % unit) * 2n >= unit) q += 1n;
  const str = q.toString().padStart(places + 1, "0");
  const out = places ? `${str.slice(0, -places)}.${str.slice(-places)}` : str;
  return (neg && /[1-9]/.test(out) ? MINUS : "") + out;
}
export const n0 = (x) => x.toLocaleString("en-US");
/** A median: whole tokens, or a half when an even count splits two answers. */
export const tok = (x) => (Number.isInteger(x) ? n0(x) : halfUp(x, 1));
/** A signed correlation to two decimals, as the paper prints it: "+0.09". */
export const signed2 = (x) => { const s = halfUp(x, 2); return s.startsWith(MINUS) ? s : `+${s}`; };
const NUMWORD = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const times = (n) => (n === 1 ? "once" : n === 2 ? "twice" : `${NUMWORD[n] ?? n} times`);

// ---- the answers ----------------------------------------------------------------------------------

export const median = (xs) => {
  const s = xs.slice().sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
/** The answers at one top_k, in the order they were run: document, query, seed. */
export const atK = (data, k) => data.answers.filter((a) => a.k === k);
/** Does an answer match the mark: a document (or "all") and a query (or "all")? */
export const marked = (a, mark) => (mark.doc === "all" || a.doc === mark.doc) && (mark.q === "all" || a.q === mark.q);
export const isMarking = (mark) => mark.doc !== "all" || mark.q !== "all";

/**
 * A galley's lines, top to bottom: by document (then query, then replicate), or set by length, longest
 * first (equal lengths keep their order by document). Neither is the order the rerun ran them in.
 */
export function arrange(data, k, mode) {
  const g = atK(data, k);
  if (mode === "doc") return g;
  return g.map((a, i) => ({ a, i })).sort((x, y) => y.a.tokens - x.a.tokens || x.i - y.i).map((x) => x.a);
}

/** One galley's figures: the median, how the answers stopped, and how many ran past the March budget. */
export function galley(data, k, mark = { doc: "all", q: "all" }) {
  const g = atK(data, k), m = g.filter((a) => marked(a, mark));
  return {
    k, n: g.length, median: median(g.map((a) => a.tokens)),
    eos: g.filter((a) => a.stop === "eos").length, cap: g.filter((a) => a.stop === "cap").length,
    past: g.filter((a) => a.tokens > data.march_budget).length,
    marked: m.length, markedMedian: m.length ? median(m.map((a) => a.tokens)) : null,
  };
}
export const galleys = (data, mark) => data.ks.map((k) => galley(data, k, mark));

/** How the medians move from one top_k to the next: rises, falls, and ties. */
export function steps(meds) {
  let up = 0, down = 0, flat = 0;
  for (let i = 1; i < meds.length; i++) meds[i] > meds[i - 1] ? up++ : meds[i] < meds[i - 1] ? down++ : flat++;
  return { up, down, flat };
}

// ---- the page: where each galley and line is drawn --------------------------------------------------

/**
 * The plate's geometry at a width (CSS pixels): four galleys a row, two rows; each galley has a head,
 * 27 lines in three paragraphs (one per document) when set as run, and a foot with its scale.
 */
export function geometry(width, n = 27, cols = 4) {
  const small = width < 520;
  const gx = small ? 12 : 22, gy = small ? 14 : 22;
  const gw = (width - (cols - 1) * gx) / cols;
  const head = small ? 56 : 48, foot = small ? 20 : 22;
  // the head's type and rows, from the galley's top: the small labels, the median's figure (right), the
  // top_k numeral (left), and an inked median, all clear of the median's caret (8 px above the slip); on a
  // phone, the inked median takes a row of its own under the numeral, since the galley is too narrow to set
  // it beside a two-digit numeral
  const hd = small ? { num: 17, lab: 8.5, fig: 10, labY: 9.5, medY: 22.5, numY: 33, inkedY: 45 }
    : { num: 23, lab: 9.5, fig: 12, labY: 10.5, medY: 25.5, numY: 39, inkedY: 37 };
  const pitch = small ? 4.4 : 6, thick = small ? 2 : 3, para = small ? 5 : 8;
  const selThick = thick + (small ? 1.4 : 1.6);   // the line being read is set heavier
  const body = n * pitch + 2 * para;
  const out = small ? 6 : 8;   // room past the margin for the cut mark
  const measure = gw - out;
  const gh = head + body + foot;
  const rows = Math.ceil(8 / cols);
  return { width, cols, rows, gx, gy, gw, head, hd, foot, pitch, thick, selThick, para, body, measure, gh, height: rows * gh + (rows - 1) * gy, small };
}
/** The top-left corner of galley i. */
export const galleyAt = (G, i) => ({ x: (i % G.cols) * (G.gw + G.gx), y: Math.floor(i / G.cols) * (G.gh + G.gy) });
/**
 * The y of line `slot` (0 to 26) in a galley, from the galley's top: by document, the three documents
 * are paragraphs with a little lead between them; set by length, the same height holds one paragraph.
 */
export function lineY(G, slot, mode, n = 27) {
  const top = G.head + G.pitch / 2;
  if (mode === "doc") return top + slot * G.pitch + Math.floor(slot / (n / 3)) * G.para;
  return top + (slot * (G.body - G.pitch)) / (n - 1);
}
/** The length of a line, in pixels, for an answer of so many tokens against the budget. */
export const lineLength = (G, tokens, cap) => (G.measure * tokens) / cap;
/**
 * The one token-to-x mapping, from the galley's left edge: every line starts at tokenX(0) and ends at
 * tokenX(its tokens); the medians, the March budget's rule, the margin, and the foot's figures all use it.
 */
export const tokenX = (G, tokens, cap) => 1 + lineLength(G, tokens, cap);
/**
 * Where a line is drawn, in pixels from the galley's left edge: it starts at tokenX(0) and ends at
 * tokenX(its tokens), with no minimum width; an answer that ended on its own has its full stop centered
 * on that end, and one the budget stopped is cut at the margin, tokenX(budget).
 */
export function stroke(G, a, cap) {
  const x0 = tokenX(G, 0, cap), x1 = tokenX(G, a.tokens, cap);
  return { x0, x1, dot: a.stop === "eos" ? x1 : null, cut: a.stop === "cap" ? tokenX(G, cap, cap) : null };
}
/** The answers the reader can move to: every one, or with a mark, only the inked ones. */
export const pickable = (a, mark) => !isMarking(mark) || marked(a, mark);
/**
 * The answer a key moves the reading to, staying among the pickable answers: up and down in the
 * galley's current order, Home and End to its ends, and left and right to the same document, query,
 * and replicate at the next top_k.
 */
export function navigate(data, sel, key, mode, mark) {
  const a = data.answers[sel], ki = data.ks.indexOf(a.k);
  const list = arrange(data, a.k, mode).filter((b) => pickable(b, mark)), at = list.indexOf(a);
  const same = (k) => data.answers.findIndex((b) => b.k === k && b.doc === a.doc && b.q === a.q && b.rep === a.rep);
  let j = sel;
  if (key === "ArrowRight") j = same(data.ks[Math.min(data.ks.length - 1, ki + 1)]);
  else if (key === "ArrowLeft") j = same(data.ks[Math.max(0, ki - 1)]);
  else if (key === "ArrowDown") j = data.answers.indexOf(list[Math.min(list.length - 1, at + 1)]);
  else if (key === "ArrowUp") j = data.answers.indexOf(list[Math.max(0, at - 1)]);
  else if (key === "Home") j = data.answers.indexOf(list[0]);
  else if (key === "End") j = data.answers.indexOf(list.at(-1));
  return j >= 0 && pickable(data.answers[j], mark) ? j : sel;
}
/**
 * What the plate does on its own: across top_k, the answers for one document and query with the same
 * replicate number. A replicate number is only an index: each top_k's answer has its own seed.
 */
export const TOUR = "Comparing on its own the answers for the same document and query, and the replicate with the same number (each has its own seed), across top_k · tap a line or a control to take over";
/** The reading instructions, there from the first focus. */
export const HELP = "With the galleys focused, up and down move through a galley, Home and End go to its first and last line, and left and right go to the same document and query, and the replicate with the same number (each has its own seed), at the next top_k. With a document or query inked, the reading stays among the inked answers.";
/** The slip's head for an answer. */
export const slipHead = (data, a) => `query ${a.q}: “${data.queries[a.q - 1].text}” · replicate ${a.rep}, seed ${a.seed} · top_k ${a.k}`;

/** After a new mark, the answer read stays if it is inked; else the first inked answer at its top_k. */
export function keepInked(data, sel, mark) {
  const a = data.answers[sel];
  if (!a || marked(a, mark)) return sel;
  const j = data.answers.findIndex((b) => b.k === a.k && marked(b, mark));
  return j < 0 ? sel : j;
}

// ---- the sentences ------------------------------------------------------------------------------------

const docOf = (data, a) => data.docs[a.doc];
const queryOf = (data, a) => data.queries[a.q - 1];

/** The reading of one answer. */
export function sayAnswer(data, a) {
  const d = docOf(data, a), q = queryOf(data, a);
  const how = a.stop === "eos" ? "ended on its own" : `stopped at the ${n0(data.cap)}-token budget`;
  const kept = a.retrieved === 1 ? "The prompt held the one retrieved chunk"
    : a.used === a.retrieved ? `The prompt held all ${a.retrieved} retrieved chunks`
    : `The prompt held ${a.used} of the ${a.retrieved} retrieved chunks, as many as fit with room for the whole answer`;
  const score = a.used === 1 ? `its retrieval score is ${halfUp(a.score, 3)}` : `their mean retrieval score is ${halfUp(a.score, 3)}`;
  return `${d.label}, query ${a.q} (${q.name}), replicate ${a.rep} (seed ${a.seed}), at top_k ${a.k}: ${n0(a.tokens)} tokens (${n0(a.words)} words), ${how}. ${kept} (${n0(a.prompt)} prompt tokens; ${score}), and generating the answer took ${halfUp(a.seconds, 1)} s.`;
}

/** The reading of one galley. */
export function sayGalley(data, k, mark) {
  const g = galley(data, k, mark);
  const how = g.cap === 0 ? `All ${g.n} answers ended on their own` : `${g.eos} of the ${g.n} answers ended on their own and ${g.cap} stopped at the budget`;
  let s = `At top_k ${k}, the median answer is ${tok(g.median)} tokens. ${how}; ${g.past} ran past the March runs' ${data.march_budget}-token budget.`;
  if (k >= 15) s += ` Packing kept only the chunks that fit with room for the whole answer (${packed(data, k)} here).`;
  return s;
}
/** How many chunks the prompts at a top_k held, as "12 or 13" or "15". */
export function packed(data, k) {
  const u = [...new Set(atK(data, k).map((a) => a.used))].sort((a, b) => a - b);
  return u.length === 1 ? String(u[0]) : u.length === 2 ? `${u[0]} or ${u[1]}` : `${u[0]} to ${u.at(-1)}`;
}

/** The sentence under the galleys: the whole sweep. */
export function saySweep(data) {
  const gs = galleys(data, { doc: "all", q: "all" }), meds = gs.map((g) => g.median);
  const st = steps(meds), eos = gs.reduce((a, g) => a + g.eos, 0), n = data.answers.length;
  const lo = Math.min(...meds), hi = Math.max(...meds);
  const at = (v) => data.ks.filter((k, i) => meds[i] === v).join(" and ");
  return `${eos} of the ${n} answers ended on their own. The median runs from ${tok(lo)} tokens (top_k ${at(lo)}) to ${tok(hi)} (top_k ${at(hi)}), and from one top_k to the next, it rises ${times(st.up)} and falls ${times(st.down)}. The study's pooled test did not detect a length trend: Spearman's ρ of length with top_k is ${signed2(data.trend.rho)} (p = ${halfUp(data.trend.p, 2)}, n = ${data.trend.n}). It pools the three documents and queries, so it cannot show a trend that differs by document or query. And at top_k 15 and 20, the prompts held only ${packed(data, 15)} chunks, so neither setting gave the prompt 15 or 20 chunks.`;
}

/** The answers a mark inks, in words: "answers to query 3 (transparency obligations) on the KYC paper". */
export function whoMarked(data, mark) {
  const q = mark.q !== "all" ? `answers to query ${mark.q} (${data.queries[mark.q - 1].name})` : null;
  const d = mark.doc !== "all" ? data.docs[mark.doc].phrase : null;
  return q && d ? `${q} on ${d}` : q || `answers about ${d}`;
}
/** One short sentence for a screen reader, after each answer the reader moves to. */
export function announce(data, a) {
  return `${data.docs[a.doc].label}, query ${a.q}, replicate ${a.rep}, top_k ${a.k}: ${n0(a.tokens)} tokens, ${a.stop === "eos" ? "ended on its own" : "stopped at the budget"}.`;
}
/** The notes under the plate. */
export function notes(data) {
  return `Lengths are counted in the generator's own tokens, without the end-of-text token. An answer ended on its own when the generator produced that token, and stopped at the budget when it reached ${n0(data.cap)} tokens first. The rerun gave each setting three replicates, each sampled with its own logged seed, and put chunks into the prompt in rank order only while the whole answer budget still fit in the ${n0(data.window)}-token window, so the prompts at top_k 15 and 20 held ${packed(data, 15)} chunks. The lines are set by document and query, or by length; neither is the order the rerun ran them in. No answer was read or scored: a length says nothing about whether an answer is right. The plate reports each answer's length and how it stopped, and shows no answer text.`;
}

/** The sentence for a mark: which answers are inked, and their medians. */
export function sayMark(data, mark) {
  if (!isMarking(mark)) return `The unfiltered chart shows all ${data.answers.length} answers' lengths and stops. Mark a document or a query to ink only its answers and draw their median.`;
  const who = whoMarked(data, mark);
  const gs = galleys(data, mark), meds = gs.map((g) => g.markedMedian), st = steps(meds), n = gs.reduce((a, g) => a + g.marked, 0);
  const lo = Math.min(...meds), hi = Math.max(...meds);
  return `Inked: the ${n} ${who}, ${gs[0].marked} in each galley. Their median runs from ${tok(lo)} to ${tok(hi)} tokens, rising ${times(st.up)} and falling ${times(st.down)} from one top_k to the next${st.flat ? ` (${times(st.flat)} level)` : ""}. With ${gs[0].marked} answers a galley, that is a description, not a test.`;
}
