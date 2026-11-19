// Chapter VIII's live plate "cue-proof": Bark's clip of a prompt with two stage directions, "[laughs]"
// and "[gasps]". The prompt is set as a script, the stage directions in italic between brackets; the clip
// is printed as a proof (its spectrogram, computed here from the decoded file, in the four tints of the
// proof's tint bar, with its waveform along the foot), and what Whisper heard is set beneath it, marked
// as a proofreader marks a galley, under either scoring: against the prompt as written, where the stage
// directions count as words Bark should have said, or against the words to be spoken. Left alone, the
// plate turns between the two scorings; a tap on Play plays the clip (sound starts only then), followed
// by a rule in the chapter's ink. Numbers and sentences come from cue-proof-model.js, which
// tools/ga/cue-proof.check.mjs holds to the study's files and the paper.
const KIND = "cue-proof";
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

let uid = 0;
for (const fig of document.querySelectorAll(`figure.plate-live[data-demo="${KIND}"]`)) {
  mount(fig).catch((err) => {
    const root = fig.querySelector(".demo-root");
    if (root) root.innerHTML = `<p class="cp-error">The live plate could not load (${esc(String(err.message || err))}).</p>`;
  });
}

function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !data.media || !data.prompt) { root.innerHTML = `<p class="cp-error">This plate has no clip to show.</p>`; return; }
  const media = new URL(`../media/${data.media}`, new URL(src, location.href)).href;

  root.innerHTML = `
<div class="cp">
  <div class="cp-scriptbox">
    <p class="cp-label">Bark's prompt, with two stage directions</p>
    <p class="cp-script">${M.script(data.prompt).map((p) => (p.cue ? `<span class="cp-cue">${esc(p.text)}</span>` : esc(p.text))).join(" ")}</p>
  </div>
  <div class="cp-head">
    <button type="button" class="cp-play" aria-label="Play Bark's clip of the prompt with stage directions"><span class="cp-icon" aria-hidden="true"></span><span class="cp-lab">Play</span></button>
    <p><b>Bark's clip</b> <span class="cp-clip"></span></p>
  </div>
  <p class="cp-judge">Whether Bark laughed or gasped was never checked. Listen, and judge for yourself.</p>
  <p class="cp-msg" hidden></p>
  <div class="cp-pstat" aria-hidden="true"></div>
  <div class="cp-stage"><canvas class="cp-canvas" role="img"></canvas></div>
  <fieldset class="cp-scorings"><legend>Score what Whisper heard</legend>${M.SCORINGS.map((s) => `
    <label class="cp-key"><input type="radio" name="cp-score-${id}" value="${s.id}"><span>${esc(s.label)}</span></label>`).join("")}
  </fieldset>
  <div class="cp-galley">
    <p class="cp-heard" aria-live="off"></p>
    <p class="cp-score"></p>
  </div>
  <p class="cp-styles"></p>
  <p class="cp-live" aria-live="polite"></p>
  <p class="cp-status" aria-hidden="true"></p>
  <div class="cp-notes">
    <p>The clip is the study's file (24 kHz, 16-bit), played as it is; it is Bark's output (suno/bark-small) and falls under the model's own terms. The page decodes it and computes its spectrogram, a 32 ms Hann window every 8 ms, from 0 Hz at the foot to 4 kHz at the top, printed in four tints by level below the clip's loudest cell (12, 24, 36, and 48 dB down). Nothing on the plate marks where in the clip a word or a stage direction falls: the study didn't measure that.</p>
    <p>What Whisper heard is the study's (Whisper-small, exp7_bark.csv). The page computes the word marks and both error rates with the study's text rule, which lowercases, deletes apostrophes, and turns other punctuation into spaces, so “[laughs]” as written counts as the word “laughs”. The study published no word marks; both error rates match its scores (analysis/results/exp7.csv).</p>
    <p class="cp-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const canvas = $(".cp-canvas"), stage = $(".cp-stage"), ctx = canvas.getContext ? canvas.getContext("2d") : null;
  const msgEl = $(".cp-msg");
  function note(text) { msgEl.textContent = text; msgEl.hidden = !text; }
  const scoreInputs = [...root.querySelectorAll(`input[name="cp-score-${id}"]`)];
  const btn = $(".cp-play"), statusEl = $(".cp-status"), liveEl = $(".cp-live"), pstat = $(".cp-pstat");
  /** The playback line, kept apart from the decoding line: loading, playing, stopped, or a failure. */
  const play_ = (text) => { pstat.textContent = text; };
  $(".cp-clip").textContent = M.sayClip(data);
  $(".cp-styles").textContent = M.sayStyles(data);

  // the words, the scoring keys, and Play work at once; the drawing follows once the file is decoded (a file
  // that can't be fetched or decoded, or a canvas that can't be drawn on, leaves a plain line instead)
  let wav = null, ok = false, spec = null, tint = null, peak = 1;
  const st = { scoring: "written", touched: false, visible: false, hover: false, focus: false, timer: 0, audio: null, playing: false, attempt: 0, pic: null, ink: "" };

  const probe = document.createElement("span");
  probe.style.display = "none";
  root.append(probe);
  function rgb(v) { probe.style.color = `var(${v})`; const m = getComputedStyle(probe).color.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [0, 0, 0]; }
  const css = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

  function picture(ink) {
    if (st.pic && st.ink === ink.join()) return st.pic;
    const cv = document.createElement("canvas");
    cv.width = spec.frames; cv.height = spec.bins;
    const g = cv.getContext("2d"), img = g.createImageData(spec.frames, spec.bins);
    for (let f = 0; f < spec.frames; f++) for (let k = 0; k < spec.bins; k++) {
      const t = tint[f * spec.bins + k];
      if (!t) continue;
      const p = 4 * ((spec.bins - 1 - k) * spec.frames + f);
      img.data[p] = ink[0]; img.data[p + 1] = ink[1]; img.data[p + 2] = ink[2]; img.data[p + 3] = Math.round(255 * M.TINTS[t - 1]);
    }
    g.putImageData(img, 0, 0);
    st.pic = cv; st.ink = ink.join();
    return cv;
  }

  function draw() {
    if (!ok) return;
    const C = { ink: rgb("--ink"), ink2: rgb("--ink-2"), rule: rgb("--rule-2"), accent: rgb("--accent-ink") };
    const W = Math.max(280, Math.round(stage.clientWidth)), narrow = W < 520;
    const P = narrow ? 130 : 170, wave = narrow ? 26 : 32, H = P + 6 + wave + 18;
    const x0 = 1, x1 = W - (narrow ? 36 : 44), T = wav.n / wav.sr, X = (t) => x0 + (t / T) * (x1 - x0);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = css(C.rule, 0.5); ctx.lineWidth = 1; ctx.setLineDash([1, 3]);
    for (const f of [1000, 2000, 3000, 4000]) { const y = Math.round(P - (f / M.FMAX) * P) + 0.5; ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke(); }
    ctx.setLineDash([]);
    const pitch = P * spec.df / M.FMAX;
    ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, x1 - x0, P); ctx.clip();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(picture(C.ink), X(-spec.hop / 2), P - (spec.bins - 1) * pitch - pitch / 2, X(spec.frames * spec.hop) - X(0), spec.bins * pitch);
    ctx.restore();
    ctx.fillStyle = css(C.ink); ctx.fillRect(x0, P - 0.6, x1 - x0, 1.2);
    // the waveform along the foot
    const cols = Math.max(80, Math.round((x1 - x0) / 2)), env = M.envelope(wav.samples, cols), dx = (x1 - x0) / cols, ym = P + 6 + wave / 2;
    ctx.fillStyle = css(C.ink2);
    for (let i = 0; i < cols; i++) { const h = Math.max(0.6, (env[i] / peak) * (wave / 2 - 1)); ctx.fillRect(x0 + i * dx, ym - h, Math.max(0.8, dx - 0.6), 2 * h); }
    // seconds, and the kilohertz marks
    const font = getComputedStyle(root).getPropertyValue("--type") || "monospace";
    ctx.font = `400 10.5px ${font}`; ctx.textBaseline = "middle";
    const step = narrow ? 2 : 1;
    for (let t = 0; t <= T + 1e-9; t += step) { ctx.fillStyle = css(C.ink); ctx.fillRect(Math.round(X(t)) - 0.5, P + 6 + wave, 1, 4); ctx.fillStyle = css(C.ink2); ctx.textAlign = t === 0 ? "left" : "center"; ctx.fillText(t === 0 ? "0 s" : String(t), t === 0 ? X(t) + 2 : X(t), H - 6); }
    ctx.textAlign = "left";
    ctx.fillText("4 kHz", x1 + 5, 6); ctx.fillText("2 kHz", x1 + 5, P / 2); ctx.fillText("0", x1 + 5, P - 4);
    if (st.playing && st.audio) { const x = X(Math.min(st.audio.currentTime, T)); ctx.fillStyle = css(C.accent); ctx.fillRect(x - 1, 0, 2, H - 14); }
  }

  function say() {
    const m = M.score(data, st.scoring);
    $(".cp-heard").innerHTML = `<span class="cp-tag">Whisper heard</span> ` + m.words.map((w) =>
      w.text === null ? `<span class="is-err is-del"><span class="vh">missing: </span><sup>${esc(w.want)}</sup>⁁</span>`
        : !w.err ? `<span>${esc(w.text)}</span>`
        : `<span class="is-err"><s>${esc(w.text)}</s>${w.want ? `<sup><span class="vh">, for </span>${esc(w.want)}</sup>` : ""}</span>`).join(" ");
    $(".cp-score").textContent = M.sayScore(data, st.scoring);
    scoreInputs.forEach((x) => { x.checked = x.value === st.scoring; });
    canvas.setAttribute("aria-label", `Spectrogram of Bark's clip, computed in the page from the file. ${M.sayClip(data)}`);
  }

  // each attempt to play has its own number: a stop or a new tap retires the old one, so a late answer from
  // an old attempt (a rejected play, an end, an error) never touches the new one
  const KEY = "Bark's clip of the prompt with stage directions";
  function stop(why) {
    const was = st.playing;
    st.attempt++;
    if (st.audio) { st.audio.onended = st.audio.onerror = null; st.audio.pause(); st.audio.currentTime = 0; }
    st.playing = false;
    btn.classList.remove("is-playing"); btn.setAttribute("aria-label", `Play ${KEY}`); btn.querySelector(".cp-lab").textContent = "Play";
    const said = !was ? "" : why === "manual" ? "Stopped Bark's clip." : why === "away" ? "Stopped Bark's clip: the plate left the screen." : "";
    if (said) { liveEl.textContent = said; play_(said); }
    draw();
  }
  function play() {
    if (st.playing) { stop("manual"); return; }
    stop();
    const token = st.attempt;
    if (!st.audio) { st.audio = new Audio(media); st.audio.preload = "auto"; }
    const a = st.audio;
    st.playing = true;
    // the key shows it is playing by its label, its stop square, and its fill (no pressed state: the label already says it)
    btn.classList.add("is-playing"); btn.setAttribute("aria-label", `Stop ${KEY}`); btn.querySelector(".cp-lab").textContent = "Stop";
    a.currentTime = 0;
    const failed = () => { if (token !== st.attempt) return; stop(); play_("This clip could not play in this browser."); liveEl.textContent = "This clip could not play in this browser."; };
    a.onended = () => { if (token !== st.attempt) return; stop(); liveEl.textContent = "Bark's clip finished."; play_("Bark's clip finished."); };
    a.onerror = failed;
    // "Playing" is said only once this attempt has started; until then, it is loading
    Promise.resolve(a.play()).then(() => { if (token !== st.attempt) return; const said = `Playing Bark's clip, ${M.dec(data.duration, 3)} s.`; liveEl.textContent = said; play_(said); }).catch(failed);
    const tick = () => { if (token !== st.attempt) return; draw(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    liveEl.textContent = "Loading Bark's clip…";
    play_("Loading Bark's clip…");
  }

  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer); st.timer = 0;
    status();
  }
  /** The motion line shows only while the plate can turn on its own. */
  function status() { statusEl.textContent = !st.touched && !reduced.matches ? "Turning between the two scorings on its own · tap anything to take over; sound plays only when you tap Play" : ""; }
  scoreInputs.forEach((x) => x.addEventListener("change", () => { touch(); st.scoring = x.value; say(); liveEl.textContent = M.sayScoreShort(data, st.scoring); }));
  btn.addEventListener("click", () => { touch(); play(); });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // a pointer or focus on the plate pauses its own motion; leaving resumes it, unless the reader has taken over
  root.addEventListener("pointerenter", () => { st.hover = true; wake(); });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // alive: the one transcript, scored one way and then the other
  const auto = () => !st.touched && !st.hover && !st.focus && !reduced.matches && st.visible && !document.hidden;
  function turn() {
    st.timer = 0;
    if (!auto()) return;
    st.scoring = st.scoring === "written" ? "spoken" : "written";
    say();
    st.timer = setTimeout(turn, M.TURN_MS);
  }
  function wake() { if (auto()) { if (!st.timer) st.timer = setTimeout(turn, M.TURN_MS); } else { clearTimeout(st.timer); st.timer = 0; } }
  // the observed region is the whole plate, Play key included: it moves on its own while it is in reading
  // view (the model's rule), so a plate taller than a phone's screen moves once it fills that screen, and
  // its leaving the screen in any direction stops the sound
  new IntersectionObserver((es) => {
    const e = es[es.length - 1];
    st.visible = e.isIntersecting && M.inReadingView(e.intersectionRect.height, e.boundingClientRect.height, e.rootBounds ? e.rootBounds.height : innerHeight);
    if (!e.isIntersecting && st.playing) stop("away");
    wake();
  }, { threshold: M.VIEW_STEPS }).observe(root);
  document.addEventListener("visibilitychange", () => { if (document.hidden && st.playing) stop("away"); wake(); });
  reduced.addEventListener("change", () => { status(); wake(); });
  new MutationObserver(() => draw()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", () => draw());
  let lastW = 0;
  new ResizeObserver(() => { const w = Math.round(stage.clientWidth); if (w !== lastW) { lastW = w; draw(); } }).observe(stage);

  say();
  status();

  // ---------------------------------------------------------------- the drawing, once the file is decoded
  note("Decoding the clip…");
  try { wav = M.parseWav(new Uint8Array(await (await fetch(media)).arrayBuffer())); } catch (e) { wav = null; }
  ok = !!(wav && ctx);
  if (ok) {
    spec = M.spectrogram(wav.samples, wav.sr); tint = M.tiers(spec.mag);
    peak = wav.samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    note("");
  } else {
    stage.hidden = true;
    msgEl.dataset.hold = "1";
    note(wav ? "This browser can't draw the clip here; it still plays." : "The clip could not be decoded in this browser, so its spectrogram isn't drawn.");
  }
  draw();

  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".cp-checked").textContent = c.line;
  }).catch(() => {});
}
