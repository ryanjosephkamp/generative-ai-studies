// The pure model of chapter VIII's live plate "voice-sheet" (no DOM; Node imports it too): each of the
// study's three sentences set in three voices, SpeechT5, MMS-TTS, and Bark, the way a specimen sheet sets
// one line in three faces. It decodes the committed clips (16-bit PCM, no resampling), computes each
// one's spectrogram from its samples (a 32 ms Hann window every 8 ms, at the clip's own rate), sorts the
// cells into four tints by level below that clip's loudest cell, and scores what Whisper heard against
// the sentence with the study's text rule. The sentences the plate shows are functions of these numbers.

export const KIND = "voice-sheet";
/** A 32 ms window every 8 ms, at each clip's own rate (512 and 128 samples at 16 kHz, 768 and 192 at 24 kHz). */
export const WIN_S = 0.032;
export const HOP_S = 0.008;
export const FMAX = 4000;
export const TIERS = [-12, -24, -36, -48];
export const TINTS = [1, 0.7, 0.4, 0.15];
/** On its own, a silent rule runs along the shared time axis at the clips' own speed, then the next sentence. */
export const HOLD_MS = 2200;

// ---------------------------------------------------------------- the files

/** A RIFF WAVE file of 16-bit mono PCM as { sr, n, samples, data } (data: the raw sample bytes). */
export function parseWav(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const tag = (o) => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a WAVE file");
  let o = 12, fmt = null, data = null;
  while (o + 8 <= b.length) {
    const id = tag(o), size = dv.getUint32(o + 4, true);
    if (id === "fmt ") fmt = { format: dv.getUint16(o + 8, true), channels: dv.getUint16(o + 10, true), sr: dv.getUint32(o + 12, true), bits: dv.getUint16(o + 22, true) };
    if (id === "data") data = { at: o + 8, size };
    o += 8 + size + (size % 2);
  }
  if (!fmt || !data) throw new Error("WAVE file without fmt or data");
  if (fmt.format !== 1 || fmt.bits !== 16 || fmt.channels !== 1) throw new Error("expected 16-bit mono PCM");
  const n = Math.floor(data.size / 2), samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = dv.getInt16(data.at + 2 * i, true) / 32768;
  return { sr: fmt.sr, channels: fmt.channels, bits: fmt.bits, n, samples, data: b.subarray(data.at, data.at + data.size) };
}
// ---------------------------------------------------------------- the spectrogram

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

/** The frame sizes at a clip's rate: a window of WIN_S seconds padded to a power of two for the FFT. */
export function frameOf(sr) {
  const win = Math.round(WIN_S * sr), hop = Math.round(HOP_S * sr);
  let nfft = 1;
  while (nfft < win) nfft *= 2;
  return { win, hop, nfft, df: sr / nfft, bins: Math.floor((FMAX * nfft) / sr) + 1 };
}
/** Magnitude spectrogram, centered frames with zero padding: mag[f * bins + k], bin k at k * df Hz, frame f at f * hop / sr s. */
export function spectrogram(x, sr) {
  const { win, hop, nfft, df, bins } = frameOf(sr), pad = Math.floor(win / 2);
  const frames = 1 + Math.floor((x.length + 2 * pad - win) / hop);
  const w = hann(win), mag = new Float32Array(frames * bins);
  const re = new Float64Array(nfft), im = new Float64Array(nfft);
  for (let f = 0; f < frames; f++) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < win; i++) { const j = f * hop + i - pad; re[i] = j >= 0 && j < x.length ? x[j] * w[i] : 0; }
    fft(re, im);
    for (let k = 0; k < bins; k++) mag[f * bins + k] = Math.hypot(re[k], im[k]);
  }
  return { frames, bins, mag, hop: hop / sr, df };
}
/** A direct DFT of one frame's bin at a clip's rate, the slow reference the check holds the FFT to. */
export function dftBin(x, sr, f, k) {
  const { win, hop, nfft } = frameOf(sr), pad = Math.floor(win / 2), w = hann(win);
  let r = 0, i = 0;
  for (let t = 0; t < win; t++) {
    const j = f * hop + t - pad, v = j >= 0 && j < x.length ? x[j] * w[t] : 0;
    r += v * Math.cos((-2 * Math.PI * k * t) / nfft); i += v * Math.sin((-2 * Math.PI * k * t) / nfft);
  }
  return Math.hypot(r, i);
}
/** Each cell's tint, 0 to 4, by its level below this clip's own loudest cell. */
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

// ---------------------------------------------------------------- the sheet

export function sentenceOf(data, id) { return data.sentences.find((s) => s.id === id); }
/** The longest clip on the sheet: the shared time axis runs to it. */
export function axisEnd(data) { return Math.max(...data.sentences.flatMap((s) => s.lanes.map((l) => Number(l.duration)))); }
/** Each system's word errors over the three sentences, and the words it was meant to say. */
export function totals(data) {
  return data.sentences[0].lanes.map((l0) => {
    const ls = data.sentences.map((s) => s.lanes.find((l) => l.system === l0.system));
    return { system: l0.system, name: l0.name, errors: ls.reduce((a, l) => a + Number(l.word_errors), 0), words: ls.reduce((a, l) => a + Number(l.ref_words), 0) };
  });
}

// ---------------------------------------------------------------- sentences

/** "1 word error", "2 word errors": the edits (substitutions, missing words, and extra words) a transcript needs. */
export const errWords = (n) => `${n} word error${Number(n) === 1 ? "" : "s"}`;
export function sayLane(lane) {
  return `${lane.name}: ${dec(lane.duration, 3)} s of audio, made in ${dec(lane.time, 2)} s on the CPU. Whisper heard “${lane.heard}”: ${errWords(lane.word_errors)} for ${lane.ref_words} reference words (WER ${dec(lane.wer, 3)}).`;
}
/** The silent cursor's time after `ms` of running: whole hundredths of a second, so its label and its test agree. */
export const cursorTime = (ms, end) => Math.min(end, Math.floor(ms / 10) / 100);
/** One short sentence for a screen reader when the reader picks a sentence. */
export function saySentenceShort(sentence) {
  const parts = sentence.lanes.map((l) => `${l.name} ${errWords(l.word_errors)}`);
  return `“${sentence.text}”: ${parts.slice(0, -1).join(", ")}, and ${parts[parts.length - 1]}, each for ${sentence.lanes[0].ref_words} reference words.`;
}
export function sayTotals(data) {
  const t = totals(data);
  const parts = t.map((x, i) => `${x.errors}${i === 0 ? ` word error${x.errors === 1 ? "" : "s"}` : ""} for ${x.name}`);
  return `Across the same ${t[0].words} reference words per system, Whisper's transcripts had ${parts.slice(0, -1).join(", ")}, and ${parts[parts.length - 1]}. One clip per sentence can't rank the systems.`;
}
/** The silent rule's caption: which clips have ended by time t. */
export function sayRace(sentence, t) {
  const done = sentence.lanes.filter((l) => Number(l.duration) <= t), running = sentence.lanes.filter((l) => Number(l.duration) > t);
  const list = (xs) => (xs.length <= 1 ? xs.join("") : xs.length === 2 ? `${xs[0]} and ${xs[1]}` : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`);
  const head = `Silent cursor at ${dec(t, 2)} s:`;
  if (!done.length) return `${head} all three clips run past it (to ${list(running.map((l) => `${dec(l.duration, 3)} s`))}).`;
  if (!running.length) return `${head} all three clips have ended; the longest ran ${dec(Math.max(...sentence.lanes.map((l) => Number(l.duration))), 3)} s.`;
  return `${head} ${list(done.map((l) => `${l.name}'s clip has ended (${dec(l.duration, 3)} s)`))}; ${list(running.map((l) => `${l.name}'s clip runs to ${dec(l.duration, 3)} s`))}.`;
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
