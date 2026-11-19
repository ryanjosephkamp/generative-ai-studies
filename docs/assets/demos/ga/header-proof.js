// Chapter VIII's live plate "header-proof": one Bark clip, saved twice with the same samples, once with
// the 24 kHz header Bark made it at and once with the 16 kHz header the course scripts wrote. The page
// decodes both files, finds the samples identical, and computes one spectrogram of them; the plate
// prints it twice on one time axis, each print set by its own header: the 16 kHz print is the 24 kHz
// print stretched to 1.5 times the length and pressed to two-thirds of the height. Slanted register
// lines join each second of the first print to where the same samples fall in the second. Left alone,
// a silent rule reads through the samples, its two ends showing where each header puts the same sample;
// a tap on a Play key plays that file as it is (sound starts only then), and a rule in the chapter's ink
// follows it in both prints. Numbers and sentences come from header-proof-model.js, which
// tools/ga/header-proof.check.mjs holds to the study's files and the paper.
const KIND = "header-proof";
const VER = new URL(import.meta.url).search;
const M = await import(`./${KIND}-model.js${VER}`);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const dark = matchMedia("(prefers-color-scheme: dark)");

{
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = new URL(`./${KIND}.css${VER}`, import.meta.url).href;
  document.head.append(link);
}

for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((err) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="hp-error">The live plate could not load (${esc(String(err.message || err))}).</p>`;
  });
}

function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

async function mount(fig) {
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !Array.isArray(data.versions) || data.versions.length !== 2) { root.innerHTML = `<p class="hp-error">This plate has no clips to show.</p>`; return; }
  const media = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;
  const [A, B] = data.versions;   // A: the 24 kHz header (as made); B: the 16 kHz header
  const ref = M.stripCues(data.prompt);

  root.innerHTML = `
<div class="hp">
  <p class="hp-prompt"><span class="hp-label">Bark's prompt, seed ${esc(data.seed)}</span> “${esc(data.prompt)}”</p>
  <div class="hp-proof">
    ${[A, B].map((v, i) => `
    <div class="hp-head" data-i="${i}">
      <button type="button" class="hp-play" data-i="${i}" aria-label="Play the file with the ${Number(v.rate) / 1000} kHz header"><span class="hp-icon" aria-hidden="true"></span><span class="hp-lab">Play</span></button>
      <p><b>${esc(M.sayHeader(v))}</b> <span>${M.dec(v.duration, 3)} s</span></p>
    </div>${i === 0 ? `<div class="hp-stage"><canvas class="hp-canvas" role="img" aria-label="${esc(M.sayCanvas(data))}"></canvas></div>` : ""}`).join("")}
  </div>
  <p class="hp-msg" hidden></p>
  <div class="hp-pstat" aria-hidden="true"></div>
  <label class="hp-seek"><span>Read one sample</span><input type="range" min="0" max="0" step="1" value="0" disabled></label>
  <p class="hp-read"></p>
  <div class="hp-say"><p class="hp-shift"></p><p class="hp-same"></p></div>
  <div class="hp-heard">
    ${[A, B].map((v, i) => `<div class="hp-slip" data-i="${i}"><p class="hp-slip-head">${esc(M.sayHeader(v))}</p><p class="hp-words"></p><p class="hp-wer"></p></div>`).join("")}
  </div>
  <div class="hp-table-wrap" role="region" aria-label="Every header pair the study scored" tabindex="0">
    <table class="hp-table">
      <thead><tr><th rowspan="2">Clip, seed 42</th><th colspan="2">24 kHz header</th><th colspan="2">16 kHz header</th></tr><tr><th>Length, s</th><th>WER</th><th>Length, s</th><th>WER</th></tr></thead>
      <tbody>${data.pairs.map((p) => `<tr class="${p.clip === "plain" ? "is-on" : ""}"><td class="hp-tclip">${esc({ plain: "plain prompt", expr: "expressive prompt", no_preset: "no voice preset", preset5: "voice preset 5" }[p.clip])}${p.clip === "plain" ? " (drawn above)" : ""}</td><td data-label="24 kHz header, length, s">${M.dec(p.duration_sec_24000hz, 3)}</td><td data-label="24 kHz header, WER">${M.dec(p.wer_spoken_words_24000hz, 3)}</td><td data-label="16 kHz header, length, s">${M.dec(p.duration_sec_16000hz, 3)}</td><td data-label="16 kHz header, WER">${M.dec(p.wer_spoken_words_16000hz, 3)}</td></tr>`).join("")}</tbody>
    </table>
  </div>
  <p class="hp-live" aria-live="polite"></p>
  <p class="hp-status" aria-hidden="true"></p>
  <div class="hp-notes">
    <p>Both files are the study's (16-bit mono, committed in 7c_export_audit/), played as they are, so the 16 kHz file plays slower and lower. The page decodes them itself and compares their samples; when they match, it computes one spectrogram of them, a 512-sample Hann window every 128 samples, printed in four tints by level below the loudest cell (12, 24, 36, and 48 dB down). With matching samples, the header sets only the axes: a window lasts 21.3 ms with the 24 kHz header and 32 ms with the 16 kHz one, so the same cells land later and lower.</p>
    <p>The transcripts are Whisper-small's, as the study logged them; the page computes the word marks and error rates with the study's text rule against the words to be spoken. The study published no word marks; the error rates match its scores (analysis/results/exp7c_pairs.csv). The table lists all four pairs the study saved both ways; only the plain prompt's pair is committed as audio. The clip is Bark's output (suno/bark-small) and falls under the model's own terms. No one listened in the study; the four pairs show no clear effect of the header on recognition.</p>
    <p class="hp-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const canvas = $(".hp-canvas"), stage = $(".hp-stage"), ctx = canvas.getContext ? canvas.getContext("2d") : null;
  const msgEl = $(".hp-msg");
  function note(text) { msgEl.textContent = text; msgEl.hidden = !text; }
  const readEl = $(".hp-read"), statusEl = $(".hp-status"), liveEl = $(".hp-live"), pstat = $(".hp-pstat"), seek = $(".hp-seek input");
  /** The playback line, kept apart from the decoding line: loading, playing, stopped, or a failure. */
  const play_ = (text) => { pstat.textContent = text; };
  const playBtns = [...root.querySelectorAll(".hp-play")];

  // ---------------------------------------------------------------- the two files: decoded after the keys are live
  // Until the files are decoded (or if they can't be, or differ, or the canvas can't be drawn on), the keys
  // still play the files, and a plain line says why there is no proof yet.
  let wavs = null, ok = false, n = 0, ra = Number(A.rate), rb = Number(B.rate), axA = M.axes(ra), axB = M.axes(rb), spec = null, tint = null, peak = 1;

  // ---------------------------------------------------------------- the words
  $(".hp-shift").textContent = M.sayShift(data, "pending");
  $(".hp-same").textContent = "";
  [A, B].forEach((v, i) => {
    const al = M.marked(ref, v.heard);
    const slip = root.querySelector(`.hp-slip[data-i="${i}"]`);
    slip.querySelector(".hp-words").innerHTML = `<span class="vh">Whisper heard: </span>` + al.words.map((w) =>
      w.text === null ? `<span class="is-err is-del"><span class="vh">missing: </span><sup>${esc(w.want)}</sup>⁁</span>`
        : !w.err ? `<span>${esc(w.text)}</span>`
        : `<span class="is-err"><s>${esc(w.text)}</s>${w.want ? `<sup><span class="vh">, for </span>${esc(w.want)}</sup>` : ""}</span>`).join(" ");
    slip.querySelector(".hp-wer").textContent = `${al.errors} of ${al.refWords} words wrong: word error rate ${M.dec(al.wer, 3)} (the study: ${M.dec(v.wer_spoken, 3)}).`;
  });

  // ---------------------------------------------------------------- inks, read from the page at draw time
  const probe = document.createElement("span");
  probe.style.display = "none";
  root.append(probe);
  function rgb(v) { probe.style.color = `var(${v})`; const m = getComputedStyle(probe).color.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [0, 0, 0]; }
  const css = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

  const st = { touched: false, visible: false, hover: false, focus: false, read: null, elapsed: 0, last: 0, raf: 0, playing: -1, attempt: 0, audio: [], pics: null, ink: null };

  // the two prints' pictures: one pixel per cell, in tints of the ink
  function pictures(ink) {
    return [axA, axB].map((ax) => {
      const c = document.createElement("canvas");
      c.width = spec.frames; c.height = ax.bins;
      const g = c.getContext("2d"), img = g.createImageData(spec.frames, ax.bins);
      for (let f = 0; f < spec.frames; f++) for (let k = 0; k < ax.bins; k++) {
        const t = tint[f * spec.bins + k];
        if (!t) continue;
        const p = 4 * ((ax.bins - 1 - k) * spec.frames + f);
        img.data[p] = ink[0]; img.data[p + 1] = ink[1]; img.data[p + 2] = ink[2]; img.data[p + 3] = Math.round(255 * M.TINTS[t - 1]);
      }
      g.putImageData(img, 0, 0);
      return c;
    });
  }

  // ---------------------------------------------------------------- drawing
  function geom() {
    const W = Math.max(280, Math.round(stage.clientWidth)), narrow = W < 520;
    const wave = narrow ? 20 : 24, spec_ = narrow ? 96 : 120, band = narrow ? 56 : 62;
    const x0 = 2, x1 = W - (narrow ? 38 : 46);
    const aTop = wave + 4, aBot = aTop + spec_, bTop = aBot + band, bBot = bTop + spec_;
    return { W, H: bBot + 4 + wave, wave, spec: spec_, band, x0, x1, narrow, aTop, aBot, bTop, bBot };
  }
  function draw() {
    if (!ok) return;
    const g = geom(), C = { ink: rgb("--ink"), ink2: rgb("--ink-2"), ink3: rgb("--ink-3"), rule: rgb("--rule-2"), accent: rgb("--accent-ink") };
    if (!st.pics || st.ink !== C.ink.join()) { st.pics = pictures(C.ink); st.ink = C.ink.join(); }
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(g.W * dpr); canvas.height = Math.round(g.H * dpr);
    canvas.style.width = `${g.W}px`; canvas.style.height = `${g.H}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, g.W, g.H);
    const T = n / rb;                                   // the longer: the 16 kHz header's length
    const X = (t) => g.x0 + (t / T) * (g.x1 - g.x0);
    const font = getComputedStyle(root).getPropertyValue("--type") || "monospace";
    // the kilohertz grid in both prints
    ctx.setLineDash([1, 3]); ctx.strokeStyle = css(C.rule, 0.55); ctx.lineWidth = 1;
    for (const [top, bot] of [[g.aTop, g.aBot], [g.bTop, g.bBot]]) for (let khz = 1; khz <= 4; khz++) {
      const y = Math.round(bot - (khz * 1000 / M.FMAX) * (bot - top)) + 0.5;
      ctx.beginPath(); ctx.moveTo(g.x0, y); ctx.lineTo(g.x1, y); ctx.stroke();
    }
    ctx.setLineDash([]);
    // the two prints of the one spectrogram
    ctx.imageSmoothingEnabled = false;
    [[axA, g.aTop, g.aBot, st.pics[0]], [axB, g.bTop, g.bBot, st.pics[1]]].forEach(([ax, top, bot, pic]) => {
      const pitch = (bot - top) * ax.df / M.FMAX, dur = n / (ax === axA ? ra : rb);
      ctx.save();
      ctx.beginPath(); ctx.rect(g.x0, top, X(dur) - g.x0, bot - top); ctx.clip();
      ctx.drawImage(pic, X(-ax.hop / 2), bot - (ax.bins - 1) * pitch - pitch / 2, X(spec.frames * ax.hop) - X(0), ax.bins * pitch);
      ctx.restore();
      ctx.fillStyle = css(C.ink);
      ctx.fillRect(g.x0, bot, X(dur) - g.x0, 1.2);                // the print's foot: 0 Hz
      ctx.fillRect(Math.round(X(dur)) - 0.5, top, 1.2, bot - top);  // where it ends
    });
    // the waveforms, outside each print
    const cols = Math.max(60, Math.round((g.x1 - g.x0) / 2));
    [[ra, g.wave / 2, -1], [rb, g.bBot + 4 + g.wave / 2, 1]].forEach(([sr, yMid]) => {
      const dur = n / sr, m = Math.max(2, Math.round(cols * dur / T)), env = M.envelope(wavs[0].samples, m), dx = (X(dur) - g.x0) / m;
      ctx.fillStyle = css(C.ink2);
      for (let i = 0; i < m; i++) { const h = Math.max(0.6, (env[i] / peak) * (g.wave / 2 - 1)); ctx.fillRect(g.x0 + i * dx, yMid - h, Math.max(0.8, dx - 0.6), 2 * h); }
    });
    // the register: each second of the first print joined to the same samples in the second
    ctx.font = `400 10.5px ${font}`; ctx.textBaseline = "middle";
    const yA = g.aBot + 13, yB = g.bTop - 13;
    for (let s = 0; s <= n / ra + 1e-9; s += 1) {
      const xa = X(s), xb = X(s * ra / rb);
      ctx.strokeStyle = css(C.ink3, 0.8); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(xa, g.aBot + 3); ctx.lineTo(xa, yA - 6); ctx.lineTo(xb, yB + 6); ctx.lineTo(xb, g.bTop - 3); ctx.stroke();
    }
    // each print's own seconds, set on a halo of the stock so the register lines pass behind them
    const stepA = g.narrow ? 2 : 1, stepB = g.narrow ? 4 : 2, stock = rgb("--paper-2");
    ctx.lineJoin = "round"; ctx.lineWidth = 4; ctx.strokeStyle = css(stock); ctx.fillStyle = css(C.ink2);
    const label = (txt, x, y, first) => { ctx.textAlign = first ? "left" : "center"; ctx.strokeText(txt, x, y); ctx.fillText(txt, x, y); };
    for (let s = 0; s <= n / ra + 1e-9; s += stepA) label(s === 0 ? "0 s" : String(s), X(s) + (s === 0 ? 3 : 0), yA, s === 0);
    for (let s = 0; s <= n / rb + 1e-9; s += stepB) label(s === 0 ? "0 s" : String(s), X(s) + (s === 0 ? 3 : 0), yB, s === 0);
    // the kilohertz labels
    ctx.textAlign = "left"; ctx.fillStyle = css(C.ink2);
    for (const [top, bot] of [[g.aTop, g.aBot], [g.bTop, g.bBot]]) { ctx.fillText("4 kHz", g.x1 + 6, top); ctx.fillText("2 kHz", g.x1 + 6, (top + bot) / 2); ctx.fillText("0", g.x1 + 6, bot); }
    // one sample, in both prints: the silent reading rule, or the playing file's rule in the chapter's ink
    let i = null, ink = C.ink2;
    if (st.playing >= 0) { const a = st.audio[st.playing]; i = M.sampleAt(a ? a.currentTime : 0, st.playing === 0 ? ra : rb, n); ink = C.accent; }
    else if (st.read !== null) i = st.read;
    if (i !== null) {
      const xa = X(i / ra), xb = X(i / rb);
      ctx.strokeStyle = css(ink); ctx.lineWidth = st.playing >= 0 ? 2 : 1.4;
      if (st.playing < 0) ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(xa, 0); ctx.lineTo(xa, g.aBot + 3); ctx.lineTo(xb, g.bTop - 3); ctx.lineTo(xb, g.H); ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // ---------------------------------------------------------------- the silent reading rule
  // the clock counts only while the rule runs, so time off screen or paused never moves it on
  function readLoop(now) {
    if (!auto()) { st.raf = 0; st.last = 0; return; }
    if (st.last) st.elapsed += now - st.last;
    st.last = now;
    st.read = M.readIndex(st.elapsed, n);
    showRead(st.read);
    draw();
    st.raf = requestAnimationFrame(readLoop);
  }
  /** The reading line and the slider's thumb show the same sample (null: no reading, the thumb at the first sample). */
  function showRead(i) {
    const said = M.sayRead(i ?? 0, n, ra, rb);
    seek.value = String(i ?? 0);
    seek.setAttribute("aria-valuetext", said);
    readEl.textContent = i === null ? "" : said;
  }
  function auto() { return ok && !st.touched && !st.hover && !st.focus && !reduced.matches && st.visible && !document.hidden; }
  function wake() { status(); if (auto() && !st.raf) { st.last = 0; st.raf = requestAnimationFrame(readLoop); } }
  /** The motion line shows only while the rule can run on its own. */
  function status() { statusEl.textContent = ok && !st.touched && !reduced.matches ? "Reading through the samples, silently · tap anything to take over; sound plays only when you tap Play" : ""; }

  // ---------------------------------------------------------------- sound: only on the reader's tap
  // each attempt to play has its own number: a stop or a new tap retires the old one, so a late answer
  // from an old attempt (a rejected play, an end, an error) never touches the new one
  const keyName = (k) => `the file with the ${Number([A, B][k].rate) / 1000} kHz header`;
  function stop(why) {
    const was = st.playing;
    st.attempt++;
    st.audio.forEach((a) => { if (a) { a.onended = a.onerror = null; a.pause(); a.currentTime = 0; } });
    st.playing = -1;
    playBtns.forEach((b, k) => { b.classList.remove("is-playing"); b.setAttribute("aria-label", `Play ${keyName(k)}`); b.querySelector(".hp-lab").textContent = "Play"; });
    if (was >= 0) {
      if (ok) showRead(st.read); else readEl.textContent = "";
      const said = why === "manual" ? `Stopped ${keyName(was)}.` : why === "away" ? `Stopped ${keyName(was)}: the plate left the screen.` : "";
      if (said) { liveEl.textContent = said; play_(said); }
    }
    draw();
  }
  function play(k) {
    if (st.playing === k) { stop("manual"); return; }
    stop();
    const token = st.attempt, v = [A, B][k];
    let a = st.audio[k];
    if (!a) { a = st.audio[k] = new Audio(media(v.media)); a.preload = "auto"; }
    st.playing = k;
    // the key shows it is playing by its label, its stop square, and its fill (no pressed state: the label already says it)
    playBtns[k].classList.add("is-playing");
    playBtns[k].setAttribute("aria-label", `Stop ${keyName(k)}`);
    playBtns[k].querySelector(".hp-lab").textContent = "Stop";
    a.currentTime = 0;
    const failed = () => { if (token !== st.attempt) return; stop(); play_("This file could not play in this browser."); liveEl.textContent = "This file could not play in this browser."; };
    a.onended = () => { if (token !== st.attempt) return; stop(); const said = `${keyName(k).replace(/^the/, "The")} finished.`; liveEl.textContent = said; play_(said); };
    a.onerror = failed;
    // "Playing" is said only once this attempt has started; until then, it is loading
    Promise.resolve(a.play()).then(() => { if (token !== st.attempt) return; const said = `Playing ${keyName(k)}, ${M.dec(v.duration, 3)} s.`; liveEl.textContent = said; play_(said); }).catch(failed);
    const tick = () => {
      if (token !== st.attempt) return;
      if (ok) showRead(M.sampleAt(a.currentTime, k === 0 ? ra : rb, n));
      draw();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    liveEl.textContent = `Loading ${keyName(k)}…`;
    play_(`Loading ${keyName(k)}…`);
  }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    st.read = null;
    cancelAnimationFrame(st.raf); st.raf = 0;
    status();
    if (ok) showRead(null); else readEl.textContent = "";
    draw();
  }
  playBtns.forEach((b, k) => b.addEventListener("click", () => { touch(); play(k); }));
  // the reading rule by hand: the arrow keys step 0.1 s of the 24 kHz file (2,400 samples), Shift ten times that,
  // Home and End the first and last samples; the control speaks the sample and both start times
  function seekTo(i) {
    if (!ok) return;
    touch();
    st.read = Math.max(0, Math.min(n - 1, Math.round(i)));
    showRead(st.read);
    draw();
  }
  seek.addEventListener("input", () => seekTo(Number(seek.value)));
  seek.addEventListener("keydown", (e) => {
    const big = e.shiftKey ? 10 : 1, step = { ArrowRight: 2400, ArrowUp: 2400, ArrowLeft: -2400, ArrowDown: -2400 }[e.key];
    if (step) { e.preventDefault(); seekTo((st.read ?? 0) + step * big); }
    else if (e.key === "Home") { e.preventDefault(); seekTo(0); }
    else if (e.key === "End") { e.preventDefault(); seekTo(n - 1); }
  });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // a pointer or focus on the plate pauses its own motion; leaving resumes it, unless the reader has taken over
  root.addEventListener("pointerenter", () => { st.hover = true; wake(); });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // the plate moves on its own while it is in reading view (the model's rule), so a plate taller than a
  // phone's screen moves once it fills that screen; the proof holds the Play keys and the drawing, so its
  // leaving the screen either way stops the sound
  const proofEl = $(".hp-proof"), seen = new IntersectionObserver((es) => {
    for (const e of es) {
      if (e.target === root) st.visible = e.isIntersecting && M.inReadingView(e.intersectionRect.height, e.boundingClientRect.height, e.rootBounds ? e.rootBounds.height : innerHeight);
      else if (!e.isIntersecting && st.playing >= 0) stop("away");
    }
    wake();
  }, { threshold: M.VIEW_STEPS });
  seen.observe(root);
  seen.observe(proofEl);
  document.addEventListener("visibilitychange", () => { if (document.hidden && st.playing >= 0) stop("away"); wake(); });
  reduced.addEventListener("change", () => { if (reduced.matches && st.playing < 0 && !st.touched) { st.read = null; readEl.textContent = ""; draw(); } else if (!reduced.matches && !st.touched && ok && st.read === null) st.read = 0; wake(); });
  new MutationObserver(() => draw()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", () => draw());
  let lastW = 0;
  new ResizeObserver(() => { const w = Math.round(stage.clientWidth); if (w !== lastW) { lastW = w; draw(); } }).observe(stage);

  // ---------------------------------------------------------------- now decode, and print only if the samples agree
  note("Decoding the two files…");
  try { wavs = await Promise.all([A, B].map(async (v) => M.parseWav(new Uint8Array(await (await fetch(media(v.media))).arrayBuffer())))); } catch (e) { wavs = null; }
  const same = !!wavs && M.sameSamples(wavs[0], wavs[1]);
  ok = !!(wavs && ctx && same);
  if (wavs) {
    n = wavs[0].n; ra = wavs[0].sr; rb = wavs[1].sr; axA = M.axes(ra); axB = M.axes(rb);
    $(".hp-same").textContent = M.saySame(A, B, wavs[0], wavs[1]);
  }
  // every sentence follows what the comparison found
  $(".hp-shift").textContent = M.sayShift(data, !wavs ? "unknown" : same ? "same" : "differ");
  if (ok) {
    spec = M.spectrogram(wavs[0].samples, Math.max(axA.bins, axB.bins));
    tint = M.tiers(spec.mag);
    peak = wavs[0].samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    st.read = reduced.matches || st.touched ? null : 0;
    seek.max = String(n - 1); seek.disabled = false; seek.setAttribute("aria-valuetext", M.sayRead(0, n, ra, rb));
    note("");
  } else {
    stage.hidden = true;
    msgEl.dataset.hold = "1";
    note(!wavs ? "The two files could not be decoded in this browser, so the proof isn't drawn." : !same ? "The two files' samples differ, so they aren't printed as one spectrogram." : "This browser can't draw the proof here; both files still play.");
  }
  draw();
  wake();

  // the latest check run, quietly, when it exists
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".hp-checked").textContent = c.line;
  }).catch(() => {});
}
