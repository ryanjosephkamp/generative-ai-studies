// The pure model of chapter VIII's live plate "header-proof" (no DOM; Node imports it too). Bark made
// one clip at 24 kHz; the course scripts saved the same samples with a 16 kHz header. The page decodes
// both files itself (16-bit PCM, no resampling), finds the samples identical, and computes one
// spectrogram of them: a 512-sample Hann window every 128 samples. The header decides only the axes:
// each window lasts 21.3 ms at 24 kHz and 32 ms at 16 kHz, and each bin is 46.9 Hz or 31.25 Hz wide. It
// also scores what Whisper heard against the words to be spoken with the study's text rule, and the
// check holds those scores to the study's. The sentences the plate shows are functions of these numbers.

export const KIND = "header-proof";
export const NFFT = 512;
export const HOP = 128;
/** Both prints show 0 to 4 kHz, as the speaker plate above does. */
export const FMAX = 4000;
export const TIERS = [-12, -24, -36, -48];
export const TINTS = [1, 0.7, 0.4, 0.15];
/** On its own, a silent rule reads through the samples, one pass in this many milliseconds, then rests. */
export const READ_MS = 9000;
export const REST_MS = 1600;

// ---------------------------------------------------------------- the files

/** A RIFF WAVE file of 16-bit mono PCM as { sr, n, samples, data } (data: the raw sample bytes). */
export function parseWav(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const tag = (o) => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a WAVE file");
  let o = 12, fmt = null, data = null, fmtAt = 0;
  while (o + 8 <= b.length) {
    const id = tag(o), size = dv.getUint32(o + 4, true);
    if (id === "fmt ") fmtAt = o, fmt = { format: dv.getUint16(o + 8, true), channels: dv.getUint16(o + 10, true), sr: dv.getUint32(o + 12, true), bits: dv.getUint16(o + 22, true) };
    if (id === "data") data = { at: o + 8, size };
    o += 8 + size + (size % 2);
  }
  if (!fmt || !data) throw new Error("WAVE file without fmt or data");
  if (fmt.format !== 1 || fmt.bits !== 16 || fmt.channels !== 1) throw new Error("expected 16-bit mono PCM");
  const n = Math.floor(data.size / 2), samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = dv.getInt16(data.at + 2 * i, true) / 32768;
  return { sr: fmt.sr, byteRate: dv.getUint32(fmtAt + 16, true), channels: fmt.channels, bits: fmt.bits, n, samples, data: b.subarray(data.at, data.at + data.size), header: b.subarray(0, data.at) };
}
/** Whether two decoded files hold the same samples, byte for byte. */
export function sameSamples(a, b) {
  if (a.data.length !== b.data.length) return false;
  for (let i = 0; i < a.data.length; i++) if (a.data[i] !== b.data[i]) return false;
  return true;
}

// ---------------------------------------------------------------- one spectrogram of the samples

export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}
export function hann(n) { return Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)); }

/**
 * Magnitude spectrogram of the samples, centered frames with zero padding, up to `bins` bins:
 * mag[f * bins + k]. It depends on the samples only, not on any rate.
 */
export function spectrogram(x, bins) {
  const pad = NFFT / 2, frames = 1 + Math.floor((x.length + 2 * pad - NFFT) / HOP);
  const w = hann(NFFT), mag = new Float32Array(frames * bins);
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < NFFT; i++) { const j = f * HOP + i - pad; re[i] = j >= 0 && j < x.length ? x[j] * w[i] : 0; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < bins; k++) mag[f * bins + k] = Math.hypot(re[k], im[k]);
  }
  return { frames, bins, mag };
}
/** A direct DFT of one frame's bin, the slow reference the check holds the FFT to. */
export function dftBin(x, f, k) {
  const pad = NFFT / 2, w = hann(NFFT);
  let r = 0, i = 0;
  for (let t = 0; t < NFFT; t++) {
    const j = f * HOP + t - pad, v = j >= 0 && j < x.length ? x[j] * w[t] : 0;
    r += v * Math.cos((-2 * Math.PI * k * t) / NFFT); i += v * Math.sin((-2 * Math.PI * k * t) / NFFT);
  }
  return Math.hypot(r, i);
}
/** The axes a header gives that one spectrogram: seconds per frame, hertz per bin, and the bins below FMAX. */
export function axes(sr) { return { hop: HOP / sr, df: sr / NFFT, bins: Math.floor((FMAX * NFFT) / sr) + 1, win: NFFT / sr }; }
/** Each cell's tint, 0 to 4, by its level below the loudest cell. */
export function tiers(mag) {
  let peak = 0;
  for (let i = 0; i < mag.length; i++) if (mag[i] > peak) peak = mag[i];
  const out = new Uint8Array(mag.length);
  for (let i = 0; i < mag.length; i++) {
    const db = 20 * Math.log10(Math.max(mag[i], 1e-12) / peak);
    for (let j = 0; j < TIERS.length; j++) if (db >= TIERS[j]) { out[i] = j + 1; break; }
  }
  return out;
}
export function envelope(x, cols) {
  const out = new Float32Array(cols), per = x.length / cols;
  for (let c = 0; c < cols; c++) {
    let m = 0;
    for (let i = Math.floor(c * per), e = Math.min(x.length, Math.floor((c + 1) * per)); i < e; i++) { const v = Math.abs(x[i]); if (v > m) m = v; }
    out[c] = m;
  }
  return out;
}

// ---------------------------------------------------------------- the header's arithmetic

/** Played at the header's rate, the samples run at rate / made speed, and every pitch shifts by 12 log2 of that. */
export function shift(madeRate, headerRate) {
  const speed = headerRate / madeRate;
  return { speed, stretch: 1 / speed, semitones: 12 * Math.log2(madeRate / headerRate) };
}

// ---------------------------------------------------------------- the study's text rule and word error rate

/** Bracketed stage directions such as "[laughs]" removed, as the study scored the words to be spoken. */
export const stripCues = (t) => t.replace(/\[[^\]]*\]/g, " ");
/** The study's rule: lowercase, delete apostrophes, other non-alphanumerics to spaces, collapse spaces. */
export function norm(t) {
  return String(t).toLowerCase().replace(/’/g, "'").replace(/'/g, "").replace(/[^a-z0-9\s]/g, " ").replace(/\s+/g, " ").trim();
}
/**
 * Word-level alignment of a transcript to the reference by edit distance (substitutions, deletions, and
 * insertions each cost 1): { errors, refWords, wer, ops }, where each op is { op: "ok" | "sub" | "del" | "ins", ref, hyp }.
 */
export function align(ref, hyp) {
  const r = norm(ref).split(" ").filter(Boolean), h = norm(hyp).split(" ").filter(Boolean);
  const D = Array.from({ length: r.length + 1 }, (_, i) => Array.from({ length: h.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= r.length; i++) for (let j = 1; j <= h.length; j++) {
    D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1));
  }
  const ops = [];
  let i = r.length, j = h.length;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1)) { ops.push({ op: r[i - 1] === h[j - 1] ? "ok" : "sub", ref: r[i - 1], hyp: h[j - 1] }); i--; j--; }
    else if (i > 0 && D[i][j] === D[i - 1][j] + 1) { ops.push({ op: "del", ref: r[i - 1], hyp: null }); i--; }
    else { ops.push({ op: "ins", ref: null, hyp: h[j - 1] }); j--; }
  }
  ops.reverse();
  const errors = D[r.length][h.length];
  return { errors, refWords: r.length, wer: errors / r.length, ops };
}

/**
 * The transcript as heard, word by word in its own spelling, with the alignment's marks on it: each
 * display word is { text, err, want }, where `want` is the reference word a substitution replaced, and a
 * missing reference word is { text: null, err: true, want }. The words' normalized forms, in order, are
 * exactly the transcript's normalized words.
 */
export function marked(ref, hyp) {
  const al = align(ref, hyp);
  const shown = String(hyp).trim().split(/\s+/).filter(Boolean).map((text) => ({ text, words: norm(text).split(" ").filter(Boolean), err: false, want: [] }));
  const owner = [];
  shown.forEach((d, i) => d.words.forEach(() => owner.push(i)));
  const out = [];
  let h = 0, last = -1;
  const flush = (upto) => { while (last < upto) { last++; if (shown[last]) out.push(shown[last]); } };
  for (const o of al.ops) {
    if (o.op === "del") { flush(h > 0 ? owner[h - 1] : -1); out.push({ text: null, err: true, want: [o.ref], words: [] }); continue; }
    const d = shown[owner[h]];
    if (o.op === "sub") { d.err = true; d.want.push(o.ref); }
    if (o.op === "ins") d.err = true;
    h++;
    flush(owner[h - 1]);
  }
  flush(shown.length - 1);
  return { ...al, words: out.map((d) => ({ text: d.text, err: d.err, want: d.want.length ? d.want.join(" ") : null })) };
}

// ---------------------------------------------------------------- numbers, rounded as the paper rounds

const group = (digits) => digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
export function dec(x, places) {
  const s = Math.abs(Number(x)).toFixed(10);
  const [w, f] = s.split(".");
  const n = BigInt(w + f), drop = 10n ** BigInt(10 - places);
  const q = (2n * n + drop) / (2n * drop);
  let t = q.toString().padStart(places + 1, "0");
  t = places ? `${group(t.slice(0, -places))}.${t.slice(-places)}` : group(t);
  return Number(x) < 0 && q !== 0n ? "−" + t : t;
}
const khz = (r) => `${Number(r) / 1000} kHz`;

// ---------------------------------------------------------------- sentences

/** A file's name by its rate: the same export routine wrote both, one at Bark's native rate and one at the course script's. */
export function sayHeader(v) {
  return v.rate === v.model_rate ? `${khz(v.rate)}, Bark's native rate` : `${khz(v.rate)}, the course script's export rate`;
}
/**
 * The shift, worded by what the page has found: "same" (the samples match, byte for byte), "pending" (not yet
 * decoded), "differ" (they don't match), or "unknown" (they couldn't be decoded). Only "same" calls them the
 * same samples; otherwise the shift is stated as what the two rates imply.
 */
export function sayShift(data, found = "pending") {
  const [a, b] = data.versions, s = shift(Number(a.rate), Number(b.rate));
  if (found === "same") return `Played with the ${khz(b.rate)} header, the same samples run at ${dec(s.speed, 3)} of their speed: ${dec(a.duration, 3)} s becomes ${dec(b.duration, 3)} s, and every pitch falls ${dec(s.semitones, 2)} semitones.`;
  const rates = `Samples made at ${khz(a.rate)} and played at ${khz(b.rate)} run at ${dec(s.speed, 3)} of their speed, so ${dec(a.duration, 3)} s of audio would take ${dec(b.duration, 3)} s, and every pitch would fall ${dec(s.semitones, 2)} semitones.`;
  return `${rates} ${found === "differ" ? "These two files' samples differ, though, so they are not one clip played two ways." : found === "unknown" ? "The files could not be decoded here, so whether they hold the same samples wasn't checked." : "Whether these two files hold the same samples is checked once both are decoded."}`;
}
/** The byte offsets at which two headers differ (the same length assumed; a different length differs everywhere past the shorter). */
export function headerDiff(wa, wb) {
  const out = [], n = Math.max(wa.header.length, wb.header.length);
  for (let i = 0; i < n; i++) if (wa.header[i] !== wb.header[i]) out.push(i);
  return out;
}
const n0 = (x) => Number(x).toLocaleString("en-US");
export function saySame(a, b, wa, wb) {
  if (!sameSamples(wa, wb)) return `Decoded here, the two files' samples differ.`;
  return `Decoded here, the two files hold the same ${n0(wa.n)} samples, byte for byte. Their headers differ in two fields: the sample rate (${n0(wa.sr)} and ${n0(wb.sr)} Hz) and the byte rate (${n0(wa.byteRate)} and ${n0(wb.byteRate)} bytes per second).`;
}
/** The plate's picture, in words, for a screen reader. */
export function sayCanvas(data) {
  const [a, b] = data.versions, s = shift(Number(a.rate), Number(b.rate));
  return `When the two files' samples match, one spectrogram of them, printed twice: above, on the ${khz(a.rate)} header's time scale (${dec(a.duration, 3)} s); below, on the ${khz(b.rate)} header's (${dec(b.duration, 3)} s), ${dec(s.stretch, 1)} times as long and with every frequency at ${dec(s.speed, 3)} of its value. Slanted lines join each second above to the same samples below.`;
}
export function sayHeard(v) {
  return `Whisper heard: “${v.heard}” Word error rate against the words to be spoken: ${dec(v.wer_spoken, 3)}.`;
}
/** Exact half-up rounding of the fraction i / r to `places` decimals. */
export function fracText(i, r, places) {
  const s = BigInt(i) * 10n ** BigInt(places), d = BigInt(r), q = (2n * s + d) / (2n * d);
  const t = q.toString().padStart(places + 1, "0");
  return `${Number(t.slice(0, -places)).toLocaleString("en-US")}.${t.slice(-places)}`;
}
/** The sample playing at time t at rate r: 0 to n − 1 (the end of the file is the last sample, not a sample past it). */
export function sampleAt(t, r, n) { return Math.max(0, Math.min(n - 1, Math.floor(t * r))); }
/** The silent rule's sample after `ms` of running: a pass of READ_MS over samples 0 to n − 1, a rest of REST_MS on the last. */
export function readIndex(ms, n) {
  const p = (ms % (READ_MS + REST_MS)) / READ_MS;
  return Math.min(n - 1, Math.floor(Math.min(1, p) * n));
}
/** The silent rule's caption: one sample, counted from 1, and when it starts under each header. */
export function sayRead(i, n, ra, rb) {
  return `Sample ${(i + 1).toLocaleString("en-US")} of ${n.toLocaleString("en-US")} starts ${fracText(i, ra, 4)} s in with the ${khz(ra)} header and ${fracText(i, rb, 4)} s in with the ${khz(rb)} header.`;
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
