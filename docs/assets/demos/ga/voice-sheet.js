// Chapter VIII's live plate "voice-sheet": one sentence set in three voices, as a specimen sheet sets
// one line in three faces. Each system has a lane: its clip's spectrogram, computed here from the
// decoded file and printed in the proof's four tints, on one time axis shared by the whole sheet, so the
// lanes' lengths compare; under it, what Whisper heard, with each error marked as a proofreader marks
// it. MMS-TTS is under a non-commercial license, so its lane shows only an open frame of its logged
// length and its logged transcript. Left alone, a silent rule runs along the axis at the clips' own
// speed and the sheet moves to the next sentence; a tap on a Play key plays that clip (sound starts only
// then), followed by a rule in the chapter's ink. Numbers and sentences come from voice-sheet-model.js,
// which tools/ga/voice-sheet.check.mjs holds to the study's files and the paper.
const KIND = "voice-sheet";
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
    if (root) root.innerHTML = `<p class="vs-error">The live plate could not load (${esc(String(err.message || err))}).</p>`;
  });
}

function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !Array.isArray(data.sentences) || !data.sentences.length) { root.innerHTML = `<p class="vs-error">This plate has no clips to show.</p>`; return; }
  const media = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;
  const T = M.axisEnd(data);
  const systems = data.sentences[0].lanes.map((l) => ({ system: l.system, name: l.name, model: l.model }));

  root.innerHTML = `
<div class="vs">
  <fieldset class="vs-sents"><legend>Sentence</legend>${data.sentences.map((s) => `
    <label class="vs-key"><input type="radio" name="vs-sent-${id}" value="${s.id}"><span>“${esc(s.text)}”</span></label>`).join("")}
  </fieldset>
  <div class="vs-sheet">${systems.map((s, i) => `
    <section class="vs-lane" data-sys="${s.system}" aria-label="${esc(s.name)}">
      <div class="vs-head">
        <p><b>${esc(s.name)}</b> <i>${esc(s.model)}</i></p>
        ${data.no_audio.includes(s.system) ? `<span class="vs-nokey">not played here: non-commercial license</span>` : `<button type="button" class="vs-play" data-i="${i}" aria-label="Play ${esc(s.name)}'s clip" disabled><span class="vs-icon" aria-hidden="true"></span><span class="vs-lab">Play</span></button>`}
      </div>
      <div class="vs-stage"><canvas class="vs-print" data-i="${i}" role="img"></canvas></div>
      <p class="vs-nodraw" hidden></p>
      <p class="vs-heard"></p>
      <p class="vs-meta"></p>
    </section>`).join("")}
  </div>
  <p class="vs-msg" hidden></p>
  <div class="vs-pstat" aria-hidden="true"></div>
  <label class="vs-seek"><span>Move the cursor along the time axis</span><input type="range" min="0" max="${Math.round(M.axisEnd(data) * 100)}" step="1" value="0"></label>
  <p class="vs-race"></p>
  <p class="vs-totals"></p>
  <p class="vs-live" aria-live="polite"></p>
  <p class="vs-status" aria-hidden="true"></p>
  <div class="vs-notes">
    <p>The SpeechT5 and Bark clips are the study's files, played as they are; Bark's clip of “Hello, my dog is cute.” is the voice-preset clip from Exp 7, which the comparison reused. The page decodes each one and computes its spectrogram, a 32 ms Hann window every 8 ms at the clip's own rate, from 0 Hz at the foot of the lane to 4 kHz at its top, printed in four tints by level below that clip's own loudest cell (12, 24, 36, and 48 dB down). All lanes share one time axis, so their lengths compare. MMS-TTS's three clips stay in the study's repository, shared under CC BY-NC 4.0 to match the model's non-commercial license (facebook/mms-tts-eng), and are not played on this page; their lanes plot only the logged length, and give their logged time, transcript, and word errors as data.</p>
    <p>What Whisper heard is the study's (Whisper-small); the word marks and counts are computed here with the study's text rule and match its scores (analysis/results/exp8.csv). A word error is a replaced word, a missing word, or an extra word, so a transcript can have more words than the sentence. Round-trip WER is what Whisper transcribed, not how natural a voice sounds, and each system made one clip per sentence. Times are generation times on the CPU. Each clip falls under its model's own terms.</p>
    <p class="vs-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const canvases = [...root.querySelectorAll(".vs-print")], stages = [...root.querySelectorAll(".vs-stage")];
  const sentInputs = [...root.querySelectorAll(`input[name="vs-sent-${id}"]`)];
  // the Play keys, in the template's order, and the lane each one plays
  const playBtns = [...root.querySelectorAll(".vs-play")], AUD = systems.map((s, i) => i).filter((i) => !data.no_audio.includes(systems[i].system));
  const raceEl = $(".vs-race"), statusEl = $(".vs-status"), liveEl = $(".vs-live"), pstat = $(".vs-pstat"), seek = $(".vs-seek input");
  const nodraw = [...root.querySelectorAll(".vs-nodraw")];
  /** The playback line, kept apart from the loading line: loading, playing, stopped, or a failure. */
  const play_ = (text) => { pstat.textContent = text; };
  $(".vs-totals").textContent = M.sayTotals(data);
  const msgEl = $(".vs-msg");
  function note(text) { msgEl.textContent = text; msgEl.hidden = !text; }

  // ---------------------------------------------------------------- the clips, decoded here
  const cache = new Map();
  function load(lane) {
    if (!lane.media) return Promise.resolve(null);
    // a clip that can't be fetched or decoded is left out of the drawing, with a plain line saying so
    if (!cache.has(lane.media)) cache.set(lane.media, (async () => {
      try {
        const wav = M.parseWav(new Uint8Array(await (await fetch(media(lane.media))).arrayBuffer()));
        const spec = M.spectrogram(wav.samples, wav.sr);
        return { wav, spec, tint: M.tiers(spec.mag), pics: null, ink: "" };
      } catch (e) {
        return { failed: true };
      }
    })());
    return cache.get(lane.media);
  }

  const probe = document.createElement("span");
  probe.style.display = "none";
  root.append(probe);
  function rgb(v) { probe.style.color = `var(${v})`; const m = getComputedStyle(probe).color.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [0, 0, 0]; }
  const css = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

  const st = { sent: data.sentences[0], pending: null, attempt: 0, raceMs: 0, raceLast: 0, clips: [], touched: false, visible: false, hover: false, focus: false, race: null, raceT0: 0, raf: 0, timer: 0, playing: -1, audio: new Map() };

  function picture(c, ink) {
    const key = ink.join();
    if (c.pic && c.ink === key) return c.pic;
    const cv = document.createElement("canvas");
    cv.width = c.spec.frames; cv.height = c.spec.bins;
    const g = cv.getContext("2d"), img = g.createImageData(c.spec.frames, c.spec.bins);
    for (let f = 0; f < c.spec.frames; f++) for (let k = 0; k < c.spec.bins; k++) {
      const t = c.tint[f * c.spec.bins + k];
      if (!t) continue;
      const p = 4 * ((c.spec.bins - 1 - k) * c.spec.frames + f);
      img.data[p] = ink[0]; img.data[p + 1] = ink[1]; img.data[p + 2] = ink[2]; img.data[p + 3] = Math.round(255 * M.TINTS[t - 1]);
    }
    g.putImageData(img, 0, 0);
    c.pic = cv; c.ink = key;
    return cv;
  }

  // ---------------------------------------------------------------- drawing: one canvas per lane, one time axis
  function draw() {
    const C = { ink: rgb("--ink"), ink2: rgb("--ink-2"), ink3: rgb("--ink-3"), rule: rgb("--rule-2"), accent: rgb("--accent-ink") };
    const font = getComputedStyle(root).getPropertyValue("--type") || "monospace";
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvases.forEach((cv, i) => {
      const lane = st.sent.lanes[i], clip = st.clips[i], last = i === canvases.length - 1;
      const W = Math.max(280, Math.round(stages[i].clientWidth)), narrow = W < 520;
      const P = narrow ? 50 : 60, H = P + (last ? 20 : 4);
      const x0 = 1, x1 = W - (narrow ? 36 : 44), X = (t) => x0 + (t / T) * (x1 - x0);
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      cv.style.width = `${W}px`; cv.style.height = `${H}px`;
      const ctx = cv.getContext ? cv.getContext("2d") : null;
      // no drawing here: the lane says its logged length in words where the picture would be
      if (!ctx) { stages[i].hidden = true; if (nodraw[i]) { nodraw[i].hidden = false; nodraw[i].textContent = `Not drawn in this browser: this clip is ${M.dec(lane.duration, 3)} s long.`; } return; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      // the kilohertz grid, and the seconds
      ctx.strokeStyle = css(C.rule, 0.5); ctx.lineWidth = 1; ctx.setLineDash([1, 3]);
      for (const f of [1000, 2000, 3000]) { const y = Math.round(P - (f / M.FMAX) * P) + 0.5; ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke(); }
      for (let t = 1; t <= T; t += 1) { const x = Math.round(X(t)) + 0.5; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, P); ctx.stroke(); }
      ctx.setLineDash([]);
      const dur = Number(lane.duration);
      if (clip && !clip.failed) {
        const pic = picture(clip, C.ink), pitch = P * clip.spec.df / M.FMAX;
        ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, X(dur) - x0, P); ctx.clip();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(pic, X(-clip.spec.hop / 2), P - (clip.spec.bins - 1) * pitch - pitch / 2, X(clip.spec.frames * clip.spec.hop) - X(0), clip.spec.bins * pitch);
        ctx.restore();
      } else {
        // no audio here: an open frame of the logged length, hatched
        ctx.save(); ctx.beginPath(); ctx.rect(x0 + 0.5, 0.5, X(dur) - x0 - 1, P - 1); ctx.clip();
        ctx.strokeStyle = css(C.ink3, 0.45); ctx.lineWidth = 1;
        for (let x = -P; x < X(dur) + P; x += 7) { ctx.beginPath(); ctx.moveTo(x, P); ctx.lineTo(x + P, 0); ctx.stroke(); }
        ctx.restore();
        ctx.strokeStyle = css(C.ink2); ctx.setLineDash([4, 3]); ctx.strokeRect(x0 + 0.5, 0.5, X(dur) - x0 - 1, P - 1); ctx.setLineDash([]);
      }
      ctx.fillStyle = css(C.ink);
      ctx.fillRect(x0, P - 0.6, X(dur) - x0, 1.2);
      ctx.fillRect(Math.round(X(dur)) - 0.5, 0, 1.2, P);
      // the length, at the lane's end, and the kilohertz marks at the right
      ctx.font = `400 10.5px ${font}`; ctx.textBaseline = "middle"; ctx.fillStyle = css(C.ink2); ctx.textAlign = "left";
      ctx.fillText("4 kHz", x1 + 5, 6); ctx.fillText("0", x1 + 5, P - 4);
      if (last) {
        ctx.textAlign = "center";
        for (let t = 0; t <= T + 1e-9; t += 1) { ctx.fillRect(Math.round(X(t)) - 0.5, P, 1, 4); ctx.textAlign = t === 0 ? "left" : "center"; ctx.fillText(t === 0 ? "0 s" : String(t), t === 0 ? X(t) + 2 : X(t), P + 12); }
      }
      // the silent rule, or the playing clip's rule in the chapter's ink
      let t = null, ink = C.ink2, dash = true;
      if (st.playing >= 0) { if (st.playing === i) { const a = st.audio.get(i); t = a ? a.currentTime : 0; ink = C.accent; dash = false; } }
      else if (st.race !== null) t = st.race;
      if (t !== null) {
        ctx.strokeStyle = css(ink); ctx.lineWidth = dash ? 1.3 : 2;
        if (dash) ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(X(Math.min(t, T)), 0); ctx.lineTo(X(Math.min(t, T)), P); ctx.stroke(); ctx.setLineDash([]);
      }
    });
  }

  // ---------------------------------------------------------------- the words
  function say() {
    const ref = st.sent.text;
    root.querySelectorAll(".vs-lane").forEach((el, i) => {
      const lane = st.sent.lanes[i], m = M.marked(ref, lane.heard);
      el.querySelector(".vs-heard").innerHTML = `<span class="vs-tag">Whisper heard</span> ` + m.words.map((w) =>
        w.text === null ? `<span class="is-err is-del"><span class="vh">missing: </span><sup>${esc(w.want)}</sup>⁁</span>`
          : !w.err ? `<span>${esc(w.text)}</span>`
          : w.want ? `<span class="is-err"><s>${esc(w.text)}</s><sup><span class="vh">, for </span>${esc(w.want)}</sup></span>`
          : `<span class="is-err is-ins"><s>${esc(w.text)}</s><sup><span class="vh">, an </span>extra<span class="vh"> word</span></sup></span>`).join(" ");
      el.querySelector(".vs-meta").textContent = `${M.dec(lane.duration, 3)} s · made in ${M.dec(lane.time, 2)} s · ${M.errWords(m.errors)} for ${m.refWords} reference words, WER ${M.dec(m.wer, 3)}`;
      // the picture's name says what is drawn: the spectrogram, or only the logged length, and why
      const clip = st.clips[i], drawn = lane.media && clip && !clip.failed && !stages[i].hidden;
      canvases[i].setAttribute("aria-label", M.sayLane(lane) + (drawn ? " Spectrogram computed in the page from the file."
        : stages[i].hidden ? " Not drawn in this browser." : !lane.media ? " Not played here: an open frame of the logged length." : clip && clip.failed ? " The clip could not be decoded: an open frame of the logged length." : " Not drawn in this browser."));
    });
  }

  // a new sentence is committed whole: its lanes, words, and Play keys change together once its clips are
  // decoded; until then the keys wait and a line says what is loading
  async function setSentence(sid, how = {}) {
    stop();
    const s = M.sentenceOf(data, sid);
    st.pending = s;
    sentInputs.forEach((x) => { x.checked = x.value === sid; });
    playBtns.forEach((b) => { b.disabled = true; });
    if (s !== st.sent || !st.clips.length) note(`Loading “${s.text}”…`);
    const clips = await Promise.all(s.lanes.map(load));
    if (st.pending !== s) return;
    st.pending = null;
    st.sent = s;
    st.clips = clips;
    // the cursor belongs to the sentence: it starts again at 0 with the new lanes, and no old reading stays on screen
    st.raceMs = 0; st.raceLast = 0; st.race = null; showRace(null);
    const bad = clips.filter((c) => c && c.failed).length, canDraw = canvases.every((cv) => cv.getContext && cv.getContext("2d"));
    note(!canDraw ? "This browser can't draw the lanes; each lane's logged length is in its line below."
      : bad ? `${bad === 1 ? "One clip" : `${bad} clips`} could not be decoded in this browser; ${bad === 1 ? "its lane shows" : "their lanes show"} only the logged length.` : "");
    playBtns.forEach((b) => { b.disabled = false; });
    draw(); say();
    if (how.announce) liveEl.textContent = M.saySentenceShort(s);
  }

  // ---------------------------------------------------------------- sound: only on the reader's tap
  // each attempt to play has its own number: a stop, a new tap, or a new sentence retires the old one, so a
  // late answer from an old attempt (a rejected play, an end, an error) never touches the new one
  function stop(why) {
    const was = st.playing;
    st.attempt++;
    st.audio.forEach((a) => { a.onended = a.onerror = null; a.pause(); a.currentTime = 0; });
    st.playing = -1;
    playBtns.forEach((b, k) => { b.classList.remove("is-playing"); b.setAttribute("aria-label", `Play ${systems[AUD[k]].name}'s clip`); b.querySelector(".vs-lab").textContent = "Play"; });
    const said = was < 0 ? "" : why === "manual" ? `Stopped ${systems[was].name}'s clip.` : why === "away" ? `Stopped ${systems[was].name}'s clip: the plate left the screen.` : "";
    if (said) { liveEl.textContent = said; play_(said); }
    // a silent stop (a new sentence, or another key) leaves no line about the old clip
    else if (was >= 0) play_("");
    // the silent cursor's line comes back with the cursor
    showRace(st.race);
    if (st.clips.length) draw();
  }
  function play(i) {
    if (st.pending) return;
    if (st.playing === i) { stop("manual"); return; }
    stop();
    const lane = st.sent.lanes[i];
    if (!lane.media) return;
    const token = st.attempt, a = new Audio(media(lane.media));
    a.preload = "auto";
    st.audio.set(i, a);
    st.playing = i;
    // while a clip plays, its rule replaces the silent cursor, and the cursor's line goes with it
    showRace(st.race);
    const btn = playBtns[AUD.indexOf(i)];
    // the key shows it is playing by its label, its stop square, and its fill (no pressed state: the label already says it)
    btn.classList.add("is-playing"); btn.setAttribute("aria-label", `Stop ${lane.name}'s clip`); btn.querySelector(".vs-lab").textContent = "Stop";
    const failed = () => { if (token !== st.attempt) return; stop(); play_("This clip could not play in this browser."); liveEl.textContent = "This clip could not play in this browser."; };
    a.onended = () => { if (token !== st.attempt) return; stop(); liveEl.textContent = `${lane.name}'s clip finished.`; play_(`${lane.name}'s clip finished.`); };
    a.onerror = failed;
    // "Playing" is said only once this attempt has started; until then, it is loading
    Promise.resolve(a.play()).then(() => { if (token !== st.attempt) return; const said = `Playing ${lane.name}'s clip of “${st.sent.text}”, ${M.dec(lane.duration, 3)} s.`; liveEl.textContent = said; play_(said); }).catch(failed);
    const tick = () => { if (token !== st.attempt) return; draw(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    liveEl.textContent = `Loading ${lane.name}'s clip…`;
    play_(`Loading ${lane.name}'s clip…`);
  }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    st.race = null;
    cancelAnimationFrame(st.raf); st.raf = 0; clearTimeout(st.timer); st.timer = 0;
    showRace(null);
    status();
    draw();
  }
  /** The cursor's line and the slider's thumb show the same time (null: no cursor, the thumb at 0 s); while a clip plays, no cursor
   *  is drawn, so its line is empty. */
  function showRace(t) {
    if (!st.sent) { raceEl.textContent = ""; return; }
    seek.value = String(Math.round((t ?? 0) * 100));
    seek.setAttribute("aria-valuetext", M.sayRace(st.sent, t ?? 0));
    raceEl.textContent = t === null || st.playing >= 0 ? "" : M.sayRace(st.sent, t);
  }
  /** The motion line shows only while the cursor can run on its own. */
  function status() { statusEl.textContent = !st.touched && !reduced.matches ? "Running each sentence along the time axis, silently · tap anything to take over; sound plays only when you tap Play" : ""; }
  sentInputs.forEach((x) => x.addEventListener("change", () => { touch(); setSentence(x.value, { announce: true }); }));
  playBtns.forEach((b, k) => b.addEventListener("click", () => { touch(); play(AUD[k]); }));
  // the cursor by hand: the arrow keys step 0.1 s (Shift, 1 s), Home and End the axis's ends; the control speaks which
  // clips have ended, with or without motion
  const T100 = Math.round(T * 100);
  function seekTo(h) {
    touch();
    const v = Math.max(0, Math.min(T100, Math.round(h)));
    seek.value = String(v);
    st.race = v / 100;
    showRace(st.race);
    draw();
  }
  seek.addEventListener("input", () => seekTo(Number(seek.value)));
  seek.addEventListener("keydown", (e) => {
    const big = e.shiftKey ? 10 : 1, step = { ArrowRight: 10, ArrowUp: 10, ArrowLeft: -10, ArrowDown: -10 }[e.key];
    if (step) { e.preventDefault(); seekTo(Number(seek.value) + step * big); }
    else if (e.key === "Home") { e.preventDefault(); seekTo(0); }
    else if (e.key === "End") { e.preventDefault(); seekTo(T100); }
  });
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // a pointer or focus on the plate pauses its own motion; leaving resumes it, unless the reader has taken over
  root.addEventListener("pointerenter", () => { st.hover = true; wake(); });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- alive: the silent rule, sentence after sentence
  // the cursor's clock counts only while it runs, so time off screen or paused never moves it on
  function auto() { return !st.touched && !st.hover && !st.focus && !reduced.matches && st.visible && !document.hidden && !st.pending; }
  function raceLoop(now) {
    st.raf = 0;
    if (!auto()) { st.raceLast = 0; return; }
    if (st.raceLast) st.raceMs += now - st.raceLast;
    st.raceLast = now;
    const end = Math.max(...st.sent.lanes.map((l) => Number(l.duration)));
    st.race = M.cursorTime(st.raceMs, end);
    showRace(st.race);
    draw();
    if (st.race < end) { st.raf = requestAnimationFrame(raceLoop); return; }
    st.timer = setTimeout(() => {
      st.timer = 0;
      if (!auto()) return;
      const i = data.sentences.indexOf(st.sent);
      setSentence(data.sentences[(i + 1) % data.sentences.length].id).then(() => { st.race = 0; wake(); });
    }, M.HOLD_MS);
  }
  function wake() { if (auto() && !st.raf && !st.timer) { st.raceLast = 0; st.raf = requestAnimationFrame(raceLoop); } }

  await setSentence(data.sentences[0].id);
  // the plate moves on its own while it is in reading view (the model's rule), so a plate taller than a
  // phone's screen moves once it fills that screen; the sheet holds the Play keys and the lanes, so its
  // leaving the screen stops the sound
  const sheetEl = $(".vs-sheet"), seen = new IntersectionObserver((es) => {
    for (const e of es) {
      if (e.target === root) st.visible = e.isIntersecting && M.inReadingView(e.intersectionRect.height, e.boundingClientRect.height, e.rootBounds ? e.rootBounds.height : innerHeight);
      else if (!e.isIntersecting && st.playing >= 0) stop("away");
    }
    wake();
  }, { threshold: M.VIEW_STEPS });
  seen.observe(root);
  seen.observe(sheetEl);
  document.addEventListener("visibilitychange", () => { if (document.hidden && st.playing >= 0) stop("away"); wake(); });
  reduced.addEventListener("change", () => { status(); if (reduced.matches) { st.race = null; showRace(null); draw(); } else wake(); });
  new MutationObserver(() => draw()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", () => draw());
  let lastW = 0;
  new ResizeObserver(() => { const w = Math.round(stages[0].clientWidth); if (w !== lastW) { lastW = w; draw(); } }).observe(stages[0]);
  status();
  for (const s of data.sentences) for (const l of s.lanes) load(l);

  // the latest check run, quietly, when it exists
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".vs-checked").textContent = c.line;
  }).catch(() => {});
}
