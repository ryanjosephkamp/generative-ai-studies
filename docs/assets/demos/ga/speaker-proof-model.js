// The pure model of chapter VIII's live plate "speaker-proof" (no DOM; Node imports it too). It reads
// the study's WAV files the way the page does (16-bit PCM, decoded here rather than by the browser, so
// no resampling), computes each clip's length and RMS and its spectrogram from the samples, sorts the
// spectrogram into four tints by level, and writes the sentences the plate shows as functions of the
// study's values. The check imports this same file.

export const KIND = "speaker-proof";
/** The spectrogram: a 512-sample (32 ms) Hann window every 128 samples (8 ms), as the study's own figure. */
export const NFFT = 512;
export const HOP = 128;
/** The proof shows 0 to 4 kHz, as the study's figure does. */
export const FMAX = 4000;
/** The four tints of the proof, in dB below the pair's loudest cell: 100% ink, 70%, 40%, and 15%. */
export const TIERS = [-12, -24, -36, -48];
export const TINTS = [1, 0.7, 0.4, 0.15];
/** On its own, the plate pulls each proof one tint at a time (a progressive proof), then holds it. */
export const TIER_MS = 900;
export const HOLD_MS = 4200;

// ---------------------------------------------------------------- the file

/** A RIFF WAVE file of 16-bit PCM as { sr, channels, n, samples } with samples in [-1, 1) (x / 32768). */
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
  return { sr: fmt.sr, channels: fmt.channels, bits: fmt.bits, n, samples, dataBytes: data.size };
}

/** Root mean square, accumulated in double precision. */
export function rms(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / x.length);
}

// ---------------------------------------------------------------- the spectrogram

/** In-place radix-2 FFT of (re, im), length a power of two. */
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

/** The periodic Hann window (librosa's default). */
export function hann(n) { return Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)); }

/**
 * Magnitude spectrogram of the samples, centered frames with zero padding (librosa's stft defaults):
 * { frames, bins, mag } where mag[f * bins + k] is bin k (k * sr / NFFT Hz) of frame f (f * HOP / sr s),
 * keeping only the bins up to FMAX.
 */
export function spectrogram(x, sr) {
  const pad = NFFT / 2, n = x.length + 2 * pad;
  const frames = 1 + Math.floor((n - NFFT) / HOP);
  const bins = Math.floor((FMAX * NFFT) / sr) + 1;
  const w = hann(NFFT), mag = new Float32Array(frames * bins);
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < NFFT; i++) {
      const j = f * HOP + i - pad;
      re[i] = j >= 0 && j < x.length ? x[j] * w[i] : 0;
      im[i] = 0;
    }
    fft(re, im);
    for (let k = 0; k < bins; k++) mag[f * bins + k] = Math.hypot(re[k], im[k]);
  }
  return { frames, bins, mag, hop: HOP / sr, df: sr / NFFT };
}

/** A direct DFT of one frame's bin, the slow reference the check holds the FFT to. */
export function dftBin(x, f, k) {
  const pad = NFFT / 2, w = hann(NFFT);
  let r = 0, i = 0;
  for (let t = 0; t < NFFT; t++) {
    const j = f * HOP + t - pad, v = j >= 0 && j < x.length ? x[j] * w[t] : 0;
    r += v * Math.cos((-2 * Math.PI * k * t) / NFFT);
    i += v * Math.sin((-2 * Math.PI * k * t) / NFFT);
  }
  return Math.hypot(r, i);
}

/**
 * Sorts every cell of a pair's spectrograms into a tint, 0 to 4 (0: below the last tier, left blank), by
 * its level in dB below the loudest cell of the two, so the quieter clip prints lighter.
 */
export function tiers(specs) {
  let peak = 0;
  for (const s of specs) for (let i = 0; i < s.mag.length; i++) if (s.mag[i] > peak) peak = s.mag[i];
  return specs.map((s) => {
    const out = new Uint8Array(s.mag.length);
    for (let i = 0; i < s.mag.length; i++) {
      const db = 20 * Math.log10(Math.max(s.mag[i], 1e-12) / peak);
      let t = 0;
      for (let j = 0; j < TIERS.length; j++) if (db >= TIERS[j]) { t = j + 1; break; }
      out[i] = t;
    }
    return { peakDb: 20 * Math.log10(Math.max(...s.mag) / peak), t: out };
  });
}

/** The waveform's envelope in `cols` columns: the largest |x| in each. */
export function envelope(x, cols) {
  const out = new Float32Array(cols), per = x.length / cols;
  for (let c = 0; c < cols; c++) {
    let m = 0;
    const a = Math.floor(c * per), b = Math.min(x.length, Math.floor((c + 1) * per));
    for (let i = a; i < b; i++) { const v = Math.abs(x[i]); if (v > m) m = v; }
    out[c] = m;
  }
  return out;
}

// ---------------------------------------------------------------- numbers, rounded as the paper rounds

const group = (digits) => digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
/** A float rounded half up as the paper's dec() does: first to 10 places (float noise off), then to `places`. */
export function dec(x, places) {
  const s = Math.abs(Number(x)).toFixed(10);
  const [w, f] = s.split(".");
  const n = BigInt(w + f), drop = 10n ** BigInt(10 - places);
  const q = (2n * n + drop) / (2n * drop);
  let t = q.toString().padStart(places + 1, "0");
  t = places ? `${group(t.slice(0, -places))}.${t.slice(-places)}` : group(t);
  return Number(x) < 0 && q !== 0n ? "−" + t : t;
}
export const pct = (x) => dec(100 * Number(x), 0);

export function sentenceOf(data, id) { return data.sentences.find((s) => s.id === id); }
export function clipOf(sentence, cond) { return sentence.clips.find((c) => c.cond === cond); }
export const COND_NAME = { xvector: "x-vector", zero: "zero vector" };

/** The comparison the study measured for one sentence: how much longer and louder the x-vector clip is. */
export function pair(sentence) {
  const x = clipOf(sentence, "xvector"), z = clipOf(sentence, "zero");
  const longer = Number(x.duration) / Number(z.duration) - 1, louder = Number(x.rms) / Number(z.rms);
  return { x, z, longer, louder, longerText: pct(longer), louderText: dec(louder, 1) };
}

/** The table's figures for one clip, rounded as the paper's Table VI rounds them. */
export function figures(c) {
  return {
    duration: dec(c.duration, 3), rms: dec(c.rms, 4), voiced: `${pct(c.voiced)}%`,
    // the pitch tracker's median on a zero-vector clip is not a pitch (the paper leaves it out)
    f0: c.cond === "zero" || c.f0 === "" ? "" : dec(c.f0, 0), flatness: dec(c.flatness, 3), time: dec(c.time, 2),
  };
}

/** What the page computed from the decoded file, against the study's log. */
export function fromFile(c, wav) {
  const duration = wav.n / wav.sr, r = rms(wav.samples);
  return { duration, rms: r, durationText: dec(duration, 3), rmsText: dec(r, 4),
           durationMatch: Math.abs(duration - Number(c.duration)) < 1e-9, rmsMatch: Math.abs(r - Number(c.rms)) < 5e-7 };
}

// ---------------------------------------------------------------- sentences

export function sayPair(sentence) {
  const p = pair(sentence);
  return `With the x-vector, “${sentence.text}” runs ${p.longerText}% longer (${dec(p.x.duration, 3)} s against ${dec(p.z.duration, 3)} s) and has ${p.louderText} times the RMS (${dec(p.x.rms, 4)} against ${dec(p.z.rms, 4)}).`;
}
/** The zero-vector clips' voiced shares, in the plate's sentence order: "0%, 43%, and 4% (hello, llamas, banking)". */
export function zeroVoicing(data) {
  const v = data.sentences.map((s) => `${pct(clipOf(s, "zero").voiced)}%`), names = { hello_dog: "hello", llamas: "llamas", banking_request: "banking" };
  return `${v.slice(0, -1).join(", ")}, and ${v[v.length - 1]} (${data.sentences.map((s) => names[s.id] || s.id).join(", ")})`;
}
/** One short sentence for a screen reader when the reader picks a sentence. */
export function sayPairShort(sentence) {
  const p = pair(sentence);
  return `“${sentence.text}”: the x-vector clip runs ${p.longerText}% longer and has ${p.louderText} times the RMS.`;
}
export function sayVoicing(sentence) {
  const p = pair(sentence);
  return `The pitch tracker found a pitch in ${pct(p.x.voiced)}% of the x-vector clip's frames and ${pct(p.z.voiced)}% of the zero-vector clip's; the spectral flatness is ${dec(p.x.flatness, 3)} against ${dec(p.z.flatness, 3)} (white noise is near 1).`;
}
/** The line under the proof: what the page decoded from one clip's file, and whether it matches the study's log. */
export function sayFile(c, wav) {
  const f = fromFile(c, wav);
  const ok = f.durationMatch && f.rmsMatch;
  return `${c.cond === "xvector" ? "The x-vector" : "The zero-vector"} file holds ${wav.n.toLocaleString("en-US")} samples at ${(wav.sr / 1000).toLocaleString("en-US")} kHz (${f.durationText} s) with an RMS of ${f.rmsText}${ok ? ", as the study logged" : `; the study logged ${dec(c.duration, 3)} s and ${dec(c.rms, 4)}`}.`;
}
/** The progressive proof's caption while it prints, tier by tier. */
export function sayTier(k) {
  if (k >= TIERS.length) return "The full proof: four tints, down to 48 dB below the loudest cell of the pair.";
  const t = Math.round(TINTS[k] * 100);
  return k === 0 ? `Printing the ${t}% tint: everything within ${-TIERS[0]} dB of the pair's loudest cell.`
    : `Adding the ${t}% tint: ${-TIERS[k - 1]} to ${-TIERS[k]} dB below the loudest cell.`;
}
export function sayPlaying(cond, t, dur) {
  return `Playing the ${COND_NAME[cond]} clip: ${dec(t, 2)} of ${dec(dur, 3)} s.`;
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
