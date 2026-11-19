// Chapter VIII's live plate "speaker-proof": SpeechT5 saying one sentence twice, with the CMU ARCTIC
// x-vector and with a zero vector, pulled as one proof on one time axis. The x-vector clip prints
// above the center rule and the zero-vector clip below it, mirrored, so both spectrograms start at
// 0 Hz on the rule and climb outward to 4 kHz; each clip's waveform runs along the outer edge. The
// spectrogram is computed here from the decoded samples and printed in the four tints of the proof's
// tint bar, by level below the pair's loudest cell, so the quieter clip prints lighter. Left alone,
// each sentence is pulled as a progressive proof, one tint at a time; a tap on a clip's key plays that
// clip (sound starts only then), and a rule in the chapter's ink follows it. The study's own figures
// for the six clips sit in a table beside it. Numbers and sentences come from speaker-proof-model.js,
// which tools/ga/speaker-proof.check.mjs holds to the study's files and the paper.
const KIND = "speaker-proof";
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
    if (root) root.innerHTML = `<p class="sp-error">The live plate could not load (${esc(String(err.message || err))}).</p>`;
  });
}

function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

async function mount(fig) {
  const id = ++uid;
  const root = fig.querySelector(".demo-root");
  const src = fig.dataset.src;
  const data = await (await fetch(src)).json();
  if (!data || !Array.isArray(data.sentences) || !data.sentences.length) { root.innerHTML = `<p class="sp-error">This plate has no clips to show.</p>`; return; }
  const media = (name) => new URL(`../media/${name}`, new URL(src, location.href)).href;

  root.innerHTML = `
<div class="sp">
  <fieldset class="sp-sents"><legend>Sentence</legend>${data.sentences.map((s) => `
    <label class="sp-key"><input type="radio" name="sp-sent-${id}" value="${s.id}"><span>“${esc(s.text)}”</span></label>`).join("")}
  </fieldset>
  <div class="sp-proof">
    <div class="sp-head is-x">
      <button type="button" class="sp-play" data-cond="xvector" aria-label="Play the x-vector clip" disabled><span class="sp-icon" aria-hidden="true"></span><span class="sp-lab">Play</span></button>
      <p><b>x-vector</b> <span class="sp-meta" data-cond="xvector"></span></p>
    </div>
    <div class="sp-stage"><canvas class="sp-canvas" role="img"></canvas></div>
    <div class="sp-head is-z">
      <button type="button" class="sp-play" data-cond="zero" aria-label="Play the zero-vector clip" disabled><span class="sp-icon" aria-hidden="true"></span><span class="sp-lab">Play</span></button>
      <p><b>zero vector</b> <span class="sp-meta" data-cond="zero"></span></p>
    </div>
  </div>
  <p class="sp-msg" hidden></p>
  <div class="sp-pstat" aria-hidden="true"></div>
  <p class="sp-tier" aria-hidden="true"></p>
  <div class="sp-ladder" aria-hidden="true">${M.TINTS.map((t, i) => `<span><i style="--t:${t}"></i>${i === 0 ? `within ${-M.TIERS[0]} dB` : `${-M.TIERS[i - 1]} to ${-M.TIERS[i]} dB`}</span>`).join("")}<span class="sp-ladder-note">below the pair's loudest cell</span></div>
  <p class="sp-live" aria-live="polite"></p>
  <div class="sp-say"><p class="sp-pair"></p><p class="sp-voicing"></p></div>
  <div class="sp-table-wrap" role="region" aria-label="The study's measurements of the six clips" tabindex="0">
    <table class="sp-table">
      <thead><tr><th>Sentence</th><th>Speaker</th><th>Length, s</th><th>RMS</th><th>Voiced</th><th>Median F0, Hz</th><th>Flatness</th></tr></thead>
      <tbody>${data.sentences.map((s) => s.clips.map((c, j) => {
        const f = M.figures(c);
        return `<tr data-sent="${s.id}" class="${j === 0 ? "is-first" : ""}"><td class="sp-tsent">${j === 0 ? `“${esc(s.text)}”` : `<span class="vh">“${esc(s.text)}”</span>`}</td><td class="sp-tcond">${M.COND_NAME[c.cond]}</td><td data-label="Length, s">${f.duration}</td><td data-label="RMS">${f.rms}</td><td data-label="Voiced">${f.voiced}</td><td data-label="Median F0, Hz">${f.f0 || "–"}</td><td data-label="Flatness">${f.flatness}</td></tr>`;
      }).join("")).join("")}</tbody>
    </table>
  </div>
  <p class="sp-files"></p>
  <p class="sp-status" aria-hidden="true"></p>
  <div class="sp-notes">
    <p>The six WAV files are the ones the study committed (16 kHz, 16-bit), played as they are. The page decodes each file itself and draws it: the waveform's peaks along the outer edge, and a spectrogram from a 512-sample (32 ms) Hann window every 128 samples (8 ms), as the study's own figure uses, from 0 Hz at the center rule to 4 kHz at the edge. Each cell is printed in one of four tints by its level below the loudest cell of the two clips; cells more than 48 dB down are left blank.</p>
    <p>The table and the sentences are the study's measures of these files (exp5_speecht5_tts.csv and analysis/results/exp5.csv): the pitch tracker is pYIN from 40 to 1,000 Hz, run on its own 2,048-sample frames, separate from the 32 ms windows drawn here. On the zero-vector clips, it calls ${M.zeroVoicing(data)} of frames voiced, and its medians fall at or near the bottom of its range (40 Hz on banking) with no pitch labels to check them against, so the paper leaves those medians out, and so does the table. No one listened to the clips in the study; whether the zero-vector speech can be understood was not measured. The clips are SpeechT5's output (microsoft/speecht5_tts with its HiFi-GAN vocoder) and fall under the model's own terms.</p>
    <p class="sp-checked"></p>
  </div>
</div>`;

  const $ = (s) => root.querySelector(s);
  const canvas = $(".sp-canvas"), stage = $(".sp-stage"), ctx = canvas.getContext ? canvas.getContext("2d") : null;
  const msgEl = $(".sp-msg");
  /** A plain line in place of the proof when something can't be drawn or played here. */
  function note(text) { msgEl.textContent = text; msgEl.hidden = !text; }
  const pstat = $(".sp-pstat");
  /** The playback line, kept apart from the drawing's line: loading, playing, stopped, or a failure. */
  const play_ = (text) => { pstat.textContent = text; };
  if (!ctx) stage.hidden = true;
  const tierEl = $(".sp-tier"), statusEl = $(".sp-status"), liveEl = $(".sp-live");
  const sentInputs = [...root.querySelectorAll(`input[name="sp-sent-${id}"]`)];
  // the two Play keys, in the order the template sets them
  const CONDS = ["xvector", "zero"], playBtns = [...root.querySelectorAll(".sp-play")];
  const keyName = (cond) => `the ${M.COND_NAME[cond].replace(" ", "-")} clip`;

  // ---------------------------------------------------------------- the files, decoded here
  const decoded = new Map();
  async function load(c) {
    if (!decoded.has(c.media)) {
      // a file that can't be fetched or decoded resolves to null, and the proof says so
      decoded.set(c.media, (async () => {
        try {
          const buf = await (await fetch(media(c.media))).arrayBuffer();
          const wav = M.parseWav(new Uint8Array(buf));
          return { wav, spec: M.spectrogram(wav.samples, wav.sr) };
        } catch (e) {
          return null;
        }
      })());
    }
    return decoded.get(c.media);
  }
  async function pairOf(s) {
    const [x, z] = await Promise.all([load(M.clipOf(s, "xvector")), load(M.clipOf(s, "zero"))]);
    if (!x || !z) return null;
    const t = M.tiers([x.spec, z.spec]);
    return { x, z, tx: t[0].t, tz: t[1].t };
  }

  const st = { sent: data.sentences[0], pending: null, attempt: 0, pair: null, tier: 4, touched: false, visible: false, hover: false, focus: false, timer: 0, playing: null, audio: new Map(), raf: 0, colors: null };
  // the motion's predicate, set before any listener can ask for it
  st.auto = () => !st.touched && !st.hover && !st.focus && !reduced.matches && st.visible && !document.hidden;

  // ---------------------------------------------------------------- inks, read from the page at draw time
  const probe = document.createElement("span");
  probe.style.display = "none";
  root.append(probe);
  function rgb(v) { probe.style.color = `var(${v})`; const m = getComputedStyle(probe).color.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [0, 0, 0]; }
  function inks() { return { ink: rgb("--ink"), ink2: rgb("--ink-2"), ink3: rgb("--ink-3"), rule: rgb("--rule-2"), paper: rgb("--paper-2"), accent: rgb("--accent-ink") }; }
  const css = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

  // ---------------------------------------------------------------- drawing
  function geom() {
    const W = Math.max(280, Math.round(stage.clientWidth));
    const narrow = W < 520;
    const wave = narrow ? 24 : 30, spec = narrow ? 118 : 150, gap = 26;
    const x0 = 2, x1 = W - (narrow ? 38 : 46);
    return { W, H: 2 * (wave + 6 + spec) + gap, wave, spec, gap, x0, x1, narrow, mid: wave + 6 + spec + gap / 2 };
  }
  // one offscreen picture per clip: one pixel per cell, in tints of the ink
  function cellImage(spec, t, maxTier, ink) {
    const c = document.createElement("canvas");
    c.width = spec.frames; c.height = spec.bins;
    const g = c.getContext("2d"), img = g.createImageData(spec.frames, spec.bins);
    for (let f = 0; f < spec.frames; f++) for (let k = 0; k < spec.bins; k++) {
      const tier = t[f * spec.bins + k];
      if (!tier || tier > maxTier) continue;
      const p = 4 * ((spec.bins - 1 - k) * spec.frames + f);   // row 0 is the top: the highest bin
      img.data[p] = ink[0]; img.data[p + 1] = ink[1]; img.data[p + 2] = ink[2];
      img.data[p + 3] = Math.round(255 * M.TINTS[tier - 1]);
    }
    g.putImageData(img, 0, 0);
    return c;
  }
  function draw() {
    if (!ctx) return;
    const g = geom(), C = (st.colors = inks());
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(g.W * dpr); canvas.height = Math.round(g.H * dpr);
    canvas.style.width = `${g.W}px`; canvas.style.height = `${g.H}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, g.W, g.H);
    const P = st.pair;
    if (!P || !ctx) return;
    const x = M.clipOf(st.sent, "xvector"), z = M.clipOf(st.sent, "zero");
    const T = Math.max(P.x.wav.n / P.x.wav.sr, P.z.wav.n / P.z.wav.sr);
    const X = (t) => g.x0 + (t / T) * (g.x1 - g.x0);
    const top = { specTop: g.wave + 6, specBot: g.wave + 6 + g.spec };
    const bot = { specTop: g.mid + g.gap / 2, specBot: g.mid + g.gap / 2 + g.spec };
    // the frequency grid: every kilohertz, faint
    ctx.lineWidth = 1;
    for (let khz = 1; khz <= 4; khz++) {
      const f = (khz * 1000) / M.FMAX;
      for (const y of [top.specBot - f * g.spec, bot.specTop + f * g.spec]) {
        ctx.strokeStyle = css(C.rule, 0.55);
        ctx.setLineDash([1, 3]);
        ctx.beginPath(); ctx.moveTo(g.x0, Math.round(y) + 0.5); ctx.lineTo(g.x1, Math.round(y) + 0.5); ctx.stroke();
      }
    }
    ctx.setLineDash([]);
    // the two prints: x-vector above the rule, zero vector below it, mirrored
    ctx.imageSmoothingEnabled = false;
    for (const [spec, t, box, flip, wav] of [[P.x.spec, P.tx, top, false, P.x.wav], [P.z.spec, P.tz, bot, true, P.z.wav]]) {
      const pic = cellImage(spec, t, st.tier, C.ink);
      const dur = wav.n / wav.sr, w = X(spec.frames * spec.hop) - X(0);
      // the spectrogram's last frame is centered at the clip's end; the print stops at the clip's length
      ctx.save();
      ctx.beginPath(); ctx.rect(g.x0, box.specTop, X(dur) - g.x0, g.spec); ctx.clip();
      // bin k sits at k * df Hz: the picture's rows run from 4 kHz (row 0) down to 0 Hz, half a row past each edge
      const pitch = g.spec / (spec.bins - 1), xl = X(-spec.hop / 2);
      if (flip) {
        ctx.translate(0, box.specTop + g.spec);
        ctx.scale(1, -1);
        ctx.drawImage(pic, xl, -pitch / 2, w, g.spec + pitch);
      } else {
        ctx.drawImage(pic, xl, box.specTop - pitch / 2, w, g.spec + pitch);
      }
      ctx.restore();
    }
    // the waveforms along the outer edges, at one scale for both clips
    const cols = Math.max(40, Math.round((g.x1 - g.x0) / 2));
    const peak = Math.max(...[P.x.wav, P.z.wav].map((w) => w.samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0)));
    for (const [wav, yMid, half] of [[P.x.wav, g.wave / 2 + 1, g.wave / 2 - 1], [P.z.wav, g.H - g.wave / 2 - 1, g.wave / 2 - 1]]) {
      const dur = wav.n / wav.sr, n = Math.max(2, Math.round(cols * dur / T));
      const env = M.envelope(wav.samples, n), x0 = g.x0, dx = (X(dur) - g.x0) / n;
      ctx.fillStyle = css(C.ink2);
      for (let i = 0; i < n; i++) {
        const h = Math.max(0.6, (env[i] / peak) * half);
        ctx.fillRect(x0 + i * dx, yMid - h, Math.max(0.8, dx - 0.6), 2 * h);
      }
    }
    // the center rule: 0 Hz for both prints, and the time axis
    ctx.fillStyle = css(C.ink);
    ctx.fillRect(g.x0, g.mid - 0.75, g.x1 - g.x0, 1.5);
    const stepT = [0.1, 0.2, 0.25, 0.5, 1].find((s) => (s / T) * (g.x1 - g.x0) >= (g.narrow ? 46 : 58)) || 1;
    ctx.font = `400 10.5px ${getComputedStyle(root).getPropertyValue("--type") || "monospace"}`;
    ctx.textBaseline = "middle";
    for (let t = 0; t <= T + 1e-9; t += stepT) {
      const xx = X(t);
      ctx.fillStyle = css(C.ink);
      ctx.fillRect(Math.round(xx) - 0.5, g.mid - 4, 1, 8);
      ctx.fillStyle = css(C.ink2);
      ctx.textAlign = t === 0 ? "left" : "center";
      const lab = `${Number(t.toFixed(2))}${t === 0 ? " s" : ""}`;
      ctx.fillText(lab, t === 0 ? xx + 4 : xx, g.mid + 9);
    }
    // where each clip ends
    for (const [wav, y0, y1, c] of [[P.x.wav, 0, g.mid - 1, x], [P.z.wav, g.mid + 1, g.H, z]]) {
      const xe = X(wav.n / wav.sr);
      ctx.fillStyle = css(C.ink);
      ctx.fillRect(Math.round(xe) - 0.5, y0, 1.2, y1 - y0);
    }
    // the frequency labels, at the right
    ctx.fillStyle = css(C.ink2);
    ctx.textAlign = "left";
    const lx = g.x1 + 6;
    for (const [y, lab] of [[top.specTop, "4 kHz"], [top.specBot - g.spec / 2, "2 kHz"], [bot.specTop + g.spec / 2, "2 kHz"], [bot.specBot, "4 kHz"], [g.mid, "0 Hz"]]) ctx.fillText(lab, lx, y);
    // the rule in the chapter's ink that follows the clip being played
    if (st.playing) {
      const a = st.audio.get(st.playing), t = a ? a.currentTime : 0, xx = X(Math.min(t, T));
      const [y0, y1] = st.playing === "xvector" ? [0, g.mid - 1] : [g.mid + 1, g.H];
      ctx.fillStyle = css(C.accent);
      ctx.fillRect(xx - 1, y0, 2, y1 - y0);
    }
  }

  // ---------------------------------------------------------------- the words
  function say() {
    const s = st.sent;
    for (const c of s.clips) {
      const f = M.figures(c);
      root.querySelector(`.sp-meta[data-cond="${c.cond}"]`).textContent = `${f.duration} s · RMS ${f.rms}`;
    }
    $(".sp-pair").textContent = M.sayPair(s);
    $(".sp-voicing").textContent = M.sayVoicing(s);
    root.querySelectorAll(".sp-table tbody tr").forEach((tr) => tr.classList.toggle("is-on", tr.dataset.sent === s.id));
    const P = st.pair;
    $(".sp-files").textContent = P ? `Decoded here: ${M.sayFile(M.clipOf(s, "xvector"), P.x.wav)} ${M.sayFile(M.clipOf(s, "zero"), P.z.wav)}` : "";
    // the picture's name says what is drawn; with nothing drawn, the stage is hidden and the line above says why
    canvas.setAttribute("aria-label", P && ctx ? `Spectrograms of “${s.text}”, the x-vector clip above the center line and the zero-vector clip below it, computed in the page from the files. ${M.sayPair(s)}` : `No spectrograms drawn for “${s.text}”.`);
    tierEl.textContent = M.sayTier(st.tier >= 4 ? 4 : st.tier - 1);
  }

  // a new sentence is committed whole: its words, its proof, and its Play keys change together, once its
  // files are decoded; until then the keys wait and a line says what is loading
  async function setSentence(sid, how = {}) {
    const s = M.sentenceOf(data, sid);
    stop();
    st.pending = s;
    sentInputs.forEach((x) => { x.checked = x.value === sid; });
    playBtns.forEach((b) => { b.disabled = true; });
    if (s !== st.sent || !st.pair) note(`Loading “${s.text}”…`);
    const P = await pairOf(s);
    if (st.pending !== s) return;
    st.pending = null;
    st.sent = s;
    st.pair = P;
    // a pull one tint at a time only while the plate may move on its own (reduced motion or a touch since: the full proof)
    st.tier = P && how.tier && !reduced.matches && !st.touched ? how.tier : 4;
    stage.hidden = !(P && ctx);
    note(!ctx ? "This browser can't draw the proof here; the clips still play, and the study's figures are below." : P ? "" : "These clips could not be decoded in this browser, so the proof isn't drawn; the study's figures are below.");
    playBtns.forEach((b) => { b.disabled = false; });
    draw(); say();
    if (how.announce) liveEl.textContent = M.sayPairShort(s);
  }

  // ---------------------------------------------------------------- sound: only on the reader's tap
  // each attempt to play has its own number: a stop, a new tap, or a new sentence retires the old one, so
  // a late answer from an old attempt (a rejected play, an end, an error) never touches the new one
  function stop(why) {
    const was = st.playing;
    st.attempt++;
    for (const a of st.audio.values()) { a.onended = a.onerror = null; a.pause(); a.currentTime = 0; }
    st.playing = null;
    cancelAnimationFrame(st.raf);
    playBtns.forEach((b, i) => { b.classList.remove("is-playing"); b.setAttribute("aria-label", `Play ${keyName(CONDS[i])}`); b.querySelector(".sp-lab").textContent = "Play"; });
    const said = !was ? "" : why === "manual" ? `Stopped the ${M.COND_NAME[was].replace(" ", "-")} clip.` : why === "away" ? `Stopped the ${M.COND_NAME[was].replace(" ", "-")} clip: the plate left the screen.` : "";
    if (said) { liveEl.textContent = said; play_(said); }
    // a silent stop (a new sentence, or another key) leaves no line about the old clip
    else if (was) play_("");
    if (st.pair) draw();
  }
  function play(cond) {
    if (st.pending) return;
    if (st.playing === cond) { stop("manual"); return; }
    stop();
    const token = st.attempt, c = M.clipOf(st.sent, cond);
    let a = st.audio.get(cond + st.sent.id);
    if (!a) { a = new Audio(media(c.media)); a.preload = "auto"; st.audio.set(cond + st.sent.id, a); }
    st.audio.set(cond, a);
    st.playing = cond;
    st.tier = 4;
    const btn = playBtns[CONDS.indexOf(cond)];
    // the key shows it is playing by its label, its stop square, and its fill (no pressed state: the label already says it)
    btn.classList.add("is-playing");
    btn.setAttribute("aria-label", `Stop ${keyName(cond)}`);
    btn.querySelector(".sp-lab").textContent = "Stop";
    a.currentTime = 0;
    const failed = () => { if (token !== st.attempt) return; stop(); play_("This clip could not play in this browser."); liveEl.textContent = "This clip could not play in this browser."; };
    a.onended = () => { if (token !== st.attempt) return; stop(); const said = `The ${M.COND_NAME[cond].replace(" ", "-")} clip finished.`; liveEl.textContent = said; play_(said); };
    a.onerror = failed;
    // "Playing" is said only once this attempt has started; until then, it is loading
    Promise.resolve(a.play()).then(() => { if (token !== st.attempt) return; const said = `Playing the ${M.COND_NAME[cond].replace(" ", "-")} clip of “${st.sent.text}”, ${M.figures(c).duration} s.`; liveEl.textContent = said; play_(said); }).catch(failed);
    const tick = () => {
      if (token !== st.attempt) return;
      draw();
      st.raf = requestAnimationFrame(tick);
    };
    st.raf = requestAnimationFrame(tick);
    liveEl.textContent = `Loading the ${M.COND_NAME[cond].replace(" ", "-")} clip…`;
    play_(`Loading the ${M.COND_NAME[cond].replace(" ", "-")} clip…`);
  }

  // ---------------------------------------------------------------- the reader's hand
  function touch() {
    if (st.touched) return;
    st.touched = true;
    clearTimeout(st.timer); st.timer = 0;
    status();
    if (st.tier < 4) { st.tier = 4; draw(); say(); }
  }
  /** The motion line shows only while the plate can move on its own. */
  function status() { statusEl.textContent = !st.touched && !reduced.matches ? "Pulling each proof one tint at a time · tap anything to take over; sound plays only when you tap Play" : ""; }
  sentInputs.forEach((x) => x.addEventListener("change", () => { touch(); setSentence(x.value, { announce: true }); }));
  playBtns.forEach((b, i) => b.addEventListener("click", () => { touch(); play(CONDS[i]); }));
  root.addEventListener("pointerdown", touch);
  root.addEventListener("keydown", (e) => { if (e.key !== "Tab" && e.key !== "Shift") touch(); });
  // a pointer or focus on the plate pauses its own motion; leaving resumes it, unless the reader has taken over
  root.addEventListener("pointerenter", () => { st.hover = true; wake(); });
  root.addEventListener("pointerleave", () => { st.hover = false; wake(); });
  root.addEventListener("focusin", () => { st.focus = true; wake(); });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { st.focus = false; wake(); } });

  // ---------------------------------------------------------------- first proof: "Hello, my dog is cute."
  await setSentence(data.sentences[0].id, { tier: 4 });
  status();

  // ---------------------------------------------------------------- alive: progressive proofs, one sentence after another
  function step() {
    st.timer = 0;
    if (!st.auto()) return;
    if (st.tier < 4) {
      st.tier++;
      draw(); say();
      st.timer = setTimeout(step, st.tier < 4 ? M.TIER_MS : M.HOLD_MS);
      return;
    }
    const i = data.sentences.indexOf(st.sent);
    setSentence(data.sentences[(i + 1) % data.sentences.length].id, { tier: 1 }).then(() => {
      if (st.auto()) st.timer = setTimeout(step, M.TIER_MS);
    });
  }
  function wake() {
    if (st.auto()) { if (!st.timer) st.timer = setTimeout(step, st.tier < 4 ? M.TIER_MS : M.HOLD_MS); }
    // reduced motion turned on mid-proof: the full proof at once
    else { clearTimeout(st.timer); st.timer = 0; if (st.tier < 4 && reduced.matches) { st.tier = 4; draw(); say(); } }
  }
  // the plate moves on its own while it is in reading view (the model's rule), so a plate taller than a
  // phone's screen moves once it fills that screen; the proof itself, which holds the Play keys and the
  // drawing, starts its first pull as it comes into view and stops the sound when it leaves the screen
  let first = true;
  const proofEl = $(".sp-proof"), seen = new IntersectionObserver((es) => {
    for (const e of es) {
      if (e.target === root) { st.visible = e.isIntersecting && M.inReadingView(e.intersectionRect.height, e.boundingClientRect.height, e.rootBounds ? e.rootBounds.height : innerHeight); continue; }
      // the first pull: as the proof comes into view, it prints one tint at a time
      if (e.isIntersecting && first) { first = false; if (!st.touched && !reduced.matches && st.pair) { st.tier = 1; draw(); say(); } }
      if (!e.isIntersecting && st.playing) stop("away");
    }
    wake();
  }, { threshold: M.VIEW_STEPS });
  seen.observe(root);
  seen.observe(proofEl);
  document.addEventListener("visibilitychange", () => { if (document.hidden && st.playing) stop("away"); wake(); });
  reduced.addEventListener("change", () => { status(); wake(); });
  // a new printing (day or night) redraws in the new inks
  new MutationObserver(() => draw()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  dark.addEventListener("change", () => draw());
  let lastW = 0;
  new ResizeObserver(() => { const w = Math.round(stage.clientWidth); if (w !== lastW) { lastW = w; draw(); } }).observe(stage);

  for (const s of data.sentences) for (const c of s.clips) load(c);

  // the latest check run, quietly, when it exists
  fetch(src.replace(/\.json$/, ".checks.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c && c.line) $(".sp-checked").textContent = c.line;
  }).catch(() => {});
}
