// The model behind Chapter XII's live plate "Many short candidates, a few long ones". From the March H100
// run's chunk-size sweep (each document's sweep_results CSV) and each document's character count
// (hw11_text_stats), this module gives each document and chunk size its number of chunks and the
// scores of the two chunks retrieved (per query, or their means over the three queries, as the
// paper's Table II averages them), lays out the type cases and the plot, and writes every sentence the
// plate shows, as functions of numbers. Pure functions, no DOM: rag-chunk-case.js draws them, and
// tools/ga/rag-chunk-case.check.mjs holds them to the study's files and the paper.

export const MINUS = "−";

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
export const f3 = (x) => halfUp(x, 3);
export const n0 = (x) => x.toLocaleString("en-US");
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const list = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs.at(-1)}`);

// ---- the cells ----------------------------------------------------------------------------------

export const cellOf = (data, doc, size) => data.cells.find((c) => c.doc === doc && c.size === size);
/**
 * A cell's scores for a query (1 to 3), or their means over the three queries ("all"): the first and
 * second retrieved chunks' scores, their mean, and the characters of context they make (rounded to a
 * whole character in the mean, as the paper rounds it).
 */
export function scoreOf(data, cell, q) {
  if (q !== "all") return { ...cell.q[q - 1] };
  return { mean: mean(cell.q.map((x) => x.mean)), top1: mean(cell.q.map((x) => x.top1)), top2: mean(cell.q.map((x) => x.top2)), ctx: Math.round(mean(cell.q.map((x) => x.ctx))) };
}
/** How many of the nine document and query pairs score highest at the shortest chunks. */
export function highestAtShortest(data) {
  let n = 0;
  data.docs.forEach((_, d) => {
    for (let q = 1; q <= data.queries.length; q++) {
      const v = data.sizes.map((s) => cellOf(data, d, s).q[q - 1].mean);
      if (v.indexOf(Math.max(...v)) === 0) n++;
    }
  });
  return n;
}

// ---- the page --------------------------------------------------------------------------------------

/** A case's compartments for n chunks in a square of a side: as near square a grid as fits them. */
export function grid(n, side) {
  const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols), cell = side / cols;
  return { cols, rows, cell, gap: cell > 8 ? 1.2 : cell > 4 ? 0.8 : cell > 2 ? 0.5 : 0.3 };
}

/** Every score the plot can show: each query's and the means, at every document and size. */
function scoreRange(data) {
  const v = data.cells.flatMap((c) => [...c.q.map((x) => x.mean), scoreOf(data, c, "all").mean]);
  return { lo: Math.floor((Math.min(...v) - 0.006) * 50) / 50, hi: Math.ceil((Math.max(...v) + 0.006) * 50) / 50 };
}

/** The plate's geometry at a width (CSS pixels): three cases in a row, and the plot under them. */
export function geometry(data, width) {
  const small = width < 520;
  const gx = small ? 10 : 22, colW = (width - 2 * gx) / 3;
  const maxSide = Math.min(colW - 9, small ? 104 : 196);
  const top = Math.max(...data.docs.map((d) => d.chars));
  const caseTop = small ? 26 : 32;
  const cases = data.docs.map((d, k) => {
    const col = k * (colW + gx), side = maxSide * Math.sqrt(d.chars / top);
    return { col, colW, side, x: col + 4.5, y: caseTop + 4.5 + (maxSide - side) };
  });
  const countY = caseTop + maxSide + 7 + (small ? 22 : 30);
  const y0 = countY + (small ? 34 : 42), ph = small ? 130 : 170;
  const plot = { x0: small ? 44 : 56, x1: width - (small ? 40 : 56), y0, y1: y0 + ph };
  const ns = data.cells.map((c) => c.n);
  plot.lx = { lo: Math.log10(Math.min(...ns)) - 0.1, hi: Math.log10(Math.max(...ns)) + 0.1 };
  plot.ly = scoreRange(data);
  plot.xticks = [100, 300, 1000, 3000].filter((v) => Math.log10(v) >= plot.lx.lo && Math.log10(v) <= plot.lx.hi);
  plot.yticks = [];
  for (let v = Math.ceil(plot.ly.lo * 20) / 20; v <= plot.ly.hi + 1e-9; v += 0.05) plot.yticks.push(+v.toFixed(2));
  return { width, small, cases, caseTop, maxSide, countY, plot, height: plot.y1 + (small ? 36 : 42) };
}
export const plotX = (G, n) => G.plot.x0 + ((Math.log10(n) - G.plot.lx.lo) / (G.plot.lx.hi - G.plot.lx.lo)) * (G.plot.x1 - G.plot.x0);
export const plotY = (G, v) => G.plot.y1 - ((v - G.plot.ly.lo) / (G.plot.ly.hi - G.plot.ly.lo)) * (G.plot.y1 - G.plot.y0);

// ---- the sentences ----------------------------------------------------------------------------------

const forQ = (data, q) => (q === "all" ? "the means of the three queries" : `query ${q}, ${data.queries[q - 1].name}`);

/** The sentence over the plate: every document at the chosen size. */
export function saySize(data, size, q) {
  const cs = data.docs.map((_, d) => cellOf(data, d, size));
  const counts = cs.map((c, d) => (d === 0 ? `${data.docs[d].phrase} into ${n0(c.n)} chunks` : `${data.docs[d].phrase} into ${n0(c.n)}`));
  return `With a ${n0(size)}-character maximum, the splitter cuts ${list(counts)}, and the two chunks retrieved score ${list(cs.map((c) => f3(scoreOf(data, c, q).mean)))} on average (${forQ(data, q)}).`;
}

/** The slip's sentence: one document at the chosen size, against the longest chunks. */
export function sayDoc(data, doc, size, q) {
  const d = data.docs[doc], long = data.sizes.at(-1), short = data.sizes[0];
  const c = cellOf(data, doc, size), cl = cellOf(data, doc, long), cs = cellOf(data, doc, short);
  const v = scoreOf(data, c, q), vl = scoreOf(data, cl, q), vs = scoreOf(data, cs, q);
  if (size === long) {
    return `With a ${n0(long)}-character maximum, ${d.phrase} has its fewest chunks of the ${["no", "one", "two", "three", "four", "five", "six", "seven", "eight"][data.sizes.length]} sizes, ${n0(c.n)}, and the two retrieved score ${f3(v.mean)} on average; with a ${n0(short)}-character maximum, it has ${n0(cs.n)}, and they score ${f3(vs.mean)} (${forQ(data, q)}).`;
  }
  const dv = v.mean - vl.mean;
  const move = f3(Math.abs(dv)) === "0.000" ? "about the same" : `${f3(Math.abs(dv))} ${dv > 0 ? "higher" : "lower"}`;
  return `With a ${n0(size)}-character maximum, ${d.phrase} has ${halfUp(c.n / cl.n, 1)} times as many chunks as with a ${n0(long)}-character maximum (${n0(c.n)} against ${n0(cl.n)}), and the two retrieved score ${move} (${f3(v.mean)} against ${f3(vl.mean)}; ${forQ(data, q)}). They hand the generator ${n0(v.ctx)} characters of context instead of ${n0(vl.ctx)}.`;
}

/** The slip's table for a document: every size's chunk count, the two retrieved scores, their mean, and the context. */
export function slipRows(data, doc, q) {
  return data.sizes.map((s) => { const c = cellOf(data, doc, s), v = scoreOf(data, c, q); return { size: n0(s), n: n0(c.n), top1: f3(v.top1), top2: f3(v.top2), mean: f3(v.mean), ctx: n0(v.ctx) }; });
}

/**
 * The plot's labels, placed so none touches another or a point's mark: first the chosen size's score
 * beside each of its three points, then the size beside each point of the document being read, each
 * dropped if it would touch a label already placed or another point. A figure's width is estimated from
 * the mono face's advance (CHAR_EM of its size per character), and the drawing sizes its backing patch
 * to the same box.
 */
export const CHAR_EM = 0.64;
/**
 * A label keeps a hairline back to its point unless it sits directly beside it (right, left, above, or
 * below, the first four places tried) and no other point's center is nearer the label's center than its own.
 */
export function needsLead(pts, p, b, spot) {
  if (spot >= 4) return true;
  const cx = b.x + b.w / 2, cy = b.y + b.h / 2, own = Math.hypot(p.x - cx, p.y - cy);
  return pts.some((o) => o !== p && Math.hypot(o.x - cx, o.y - cy) < own);
}
export function plotLabels(data, G, size, q, doc) {
  const fs = G.small ? 9 : 10;
  const pts = data.cells.map((c) => ({ c, x: plotX(G, c.n), y: plotY(G, scoreOf(data, c, q).mean), r: c.size === size ? (G.small ? 5 : 6.5) : (G.small ? 3.4 : 4.2) }));
  const boxes = [], out = [];
  const touches = (b) => boxes.some((o) => b.x < o.x + o.w && o.x < b.x + b.w && b.y < o.y + o.h && o.y < b.y + b.h)
    || pts.some((p) => b.x < p.x + p.r && p.x - p.r < b.x + b.w && b.y < p.y + p.r && p.y - p.r < b.y + b.h);
  const place = (p, text, chosen) => {
    const f = chosen ? fs : fs - 1, w = text.length * f * CHAR_EM + 4, h = f + 4;
    // beside the point, then on either side of it, above, below, and for a chosen score, further up or down
    const spots = [[p.r + 3, 0], [-(p.r + 3) - w, 0], [-w / 2, -(p.r + 3) - h / 2], [-w / 2, p.r + 3 + h / 2]];
    if (chosen) for (let k = 1; k <= 8; k++) spots.push([p.r + 3, -k * (h + 1)], [p.r + 3, k * (h + 1)], [-(p.r + 3) - w, -k * (h + 1)], [-(p.r + 3) - w, k * (h + 1)], [p.r + 3 + w / 2, -k * (h + 1)], [p.r + 3 + w / 2, k * (h + 1)]);
    for (const [k, [dx, dy]] of spots.entries()) {
      const b = { x: p.x + dx, y: p.y + dy - h / 2, w, h };
      if (b.x < G.plot.x0 + 1 || b.x + b.w > G.width || b.y < G.plot.y0 - 6 || b.y + b.h > G.plot.y1) continue;
      const own = pts.indexOf(p);
      pts.splice(own, 1);   // a label may sit beside its own point
      const clash = touches(b);
      pts.splice(own, 0, p);
      if (clash) continue;
      boxes.push(b);
      out.push({ text, chosen, font: f, x: b.x + 2, y: b.y + h / 2, box: b, doc: p.c.doc, size: p.c.size, lead: needsLead(pts, p, b, k) });
      return true;
    }
    return false;
  };
  for (const p of pts.filter((p) => p.c.size === size)) place(p, f3(scoreOf(data, p.c, q).mean), true);
  for (const p of pts.filter((p) => p.c.doc === doc && p.c.size !== size)) place(p, n0(p.c.size), false);
  return out;
}

/** The rule the plot shows, counted. */
export function sayRule(data) {
  const n = highestAtShortest(data), all = data.docs.length * data.queries.length;
  return `The shortest chunks, with a ${n0(data.sizes[0])}-character maximum, give the highest mean score of the top 2 in ${n} of the ${all} document and query pairs.`;
}

/** One short sentence for a screen reader, after each change the reader makes. */
export function announceSize(data, size, q) {
  const cs = data.docs.map((_, d) => cellOf(data, d, size));
  return `${n0(size)}-character maximum: ${list(cs.map((c) => n0(c.n)))} chunks; the two retrieved score ${list(cs.map((c) => f3(scoreOf(data, c, q).mean)))} (${forQ(data, q)}).`;
}
/** The notes under the plate. */
export function notes(data) {
  const e = Math.floor(Math.log10(data.cpu_diff)), m = halfUp(data.cpu_diff / 10 ** e, 1);
  const sup = (k) => String(k).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
  return `Each case is one document, its area in proportion to the document's characters. It is a square grid with at least as many slots as the document has chunks at that size: the filled slots count the chunks, and the slots left over stay blank. The splitter's chunk size is a maximum, with ${data.overlap} characters of target overlap. A score is the cosine similarity between the query's embedding and a chunk's: it says how close the two are in the embedding model's space, not whether the chunk answers the question. The scores are the March H100 run's, at top_k ${data.top_k}; the CPU run's agree with them to within ${m} × 10${sup(e)}. Only the ${["no", "one", "two", "three", "four", "five", "six", "seven", "eight"][data.sizes.length]} sizes the study ran are drawn. Each value is rounded on its own, so a difference can differ in its last digit from the difference of the two rounded scores beside it.`;
}
/** The key's words for the marks: a document's mark is solid where it is the document read on the slip. */
export const KEY = { read: "solid: the document read on the slip", chosen: "the chunk size chosen" };
/** The reading instructions, there from the first focus. */
export const HELP = "With the cases focused, left and right change the chunk size, and up and down the document read on the slip.";
