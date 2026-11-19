// The book's page script: the day and night printing, the page turn's direction, the thumb index's flags (and,
// on a touch screen, scrubbing through them), the chapter's proof strip, tables that scroll sideways, and lifting
// a plate off the page to look closer (pinch, scroll, drag, the zoom buttons, or the keyboard to zoom and pan;
// Escape or the close button to put it back).
(function () {
  var root = document.documentElement;
  // The page turn (theme.css) runs forward, or back when the page you came from comes later in the book. A page's
  // place is its folder's place in the book's order (the title page first); a page outside the book has none.
  var TURN = "course-book-from";
  var place = function (url) {
    var link = document.querySelector('link[rel="index"]'), meta = document.querySelector('meta[name="book-order"]');
    if (!link || !meta || !url) return -1;
    var u = new URL(url, location.href), base = new URL(link.href).pathname.replace(/index\.html$/, "");
    if (u.origin !== location.origin || u.pathname.indexOf(base) !== 0) return -1;
    var rest = u.pathname.slice(base.length);
    if (rest === "" || rest === "index.html") return 0;
    var m = rest.match(/^([^/]+)\/(?:index\.html)?$/);
    return m ? meta.content.split(" ").indexOf(m[1]) : -1;
  };
  window.addEventListener("pagereveal", function (e) {
    if (!e.viewTransition) return;
    var from = null;
    try { from = navigation.activation.from.url; } catch (x) {}
    if (!from) {
      // without the Navigation API: the address the last page stored as it left, if it left a moment ago
      try { var kept = JSON.parse(sessionStorage.getItem(TURN) || "null"); if (kept && Date.now() - kept.at < 5000) from = kept.url; } catch (x) {}
    }
    var a = place(from), b = place(location.href);
    // a page outside this book (another course book, say) doesn't turn a leaf of this one
    if (a < 0 || b < 0 || (from && new URL(from, location.href).origin !== location.origin)) { e.viewTransition.skipTransition(); return; }
    if (b < a && e.viewTransition.types) e.viewTransition.types.add("back");
  });
  var leaving = function () { try { sessionStorage.setItem(TURN, JSON.stringify({ url: location.href, at: Date.now() })); } catch (x) {} };
  window.addEventListener("pageswap", leaving);
  window.addEventListener("pagehide", leaving);
  var KEY = "course-book-theme";
  function stored() { try { return localStorage.getItem(KEY); } catch (e) { return null; } }
  function store(v) { try { if (v) localStorage.setItem(KEY, v); else localStorage.removeItem(KEY); } catch (e) {} }
  function apply(v) { if (v) root.setAttribute("data-theme", v); else root.removeAttribute("data-theme"); }
  apply(stored());
  // A numeral that inks in along its weight axis (a theme's "ink-in" animation) ends on a value that
  // differs by a hair from its last frame, so the browser repaints it at the final weight.
  document.addEventListener("animationend", function (e) {
    if (e.animationName === "ink-in") e.target.classList.add("is-inked");
  });
  document.addEventListener("DOMContentLoaded", function () {
    var mode = document.querySelector(".mode");
    if (mode) {
      var label = function () {
        var v = stored() || "auto";
        mode.textContent = v === "dark" ? "☾" : v === "light" ? "☀" : "◐";
        mode.setAttribute("aria-label", "Printing: " + (v === "auto" ? "follows the system" : v === "dark" ? "night" : "day") + ". Change it.");
      };
      label();
      mode.addEventListener("click", function () {
        var v = stored() || "auto";
        var next = v === "auto" ? "light" : v === "light" ? "dark" : null;
        store(next); apply(next); label();
      });
    }

    // The thumb index: a flag names the chapter under the pointer or the keyboard's focus
    var edge = document.querySelector("nav.edge");
    if (edge) {
      var flag = document.createElement("span");
      flag.className = "edge-flag"; flag.setAttribute("aria-hidden", "true"); flag.hidden = true;
      edge.appendChild(flag);
      // the flag's words: the chapter's numeral in its own ink (the night ink on the dark day flag, the day ink on
      // the light night flag), then its short name
      var word = function (a) {
        var parts = (a.dataset.flag || "").split(" · ");
        flag.textContent = "";
        if (parts.length > 1) {
          var no = document.createElement("span");
          no.className = "flag-no"; no.textContent = parts[0];
          var dark = getComputedStyle(root).colorScheme === "dark";
          no.style.setProperty("--flag-ink", (dark ? a.style.getPropertyValue("--c") : a.style.getPropertyValue("--c-night")) || "inherit");
          flag.appendChild(no);
          flag.appendChild(document.createTextNode(parts.slice(1).join(" · ")));
        } else flag.textContent = parts[0];
      };
      var show = function (a) {
        if (!a || !a.dataset.flag) return;
        var r = a.getBoundingClientRect();
        word(a); flag.hidden = false;
        flag.style.top = (r.top + r.height / 2) + "px";
      };
      // the pointer's tab wins while it is there; when it leaves, the focused tab's flag comes back. The pointer can
      // rest on the flag itself, and Escape puts the flag away until the next tab.
      var hovered = null, focused = null;
      var update = function () { var a = hovered || focused; if (a) show(a); else flag.hidden = true; };
      edge.addEventListener("mouseover", function (e) { if (flag.contains(e.target)) return; hovered = e.target.closest("a"); update(); });
      document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !flag.hidden) flag.hidden = true; });
      edge.addEventListener("mouseleave", function () { hovered = null; update(); });
      // a new keyboard focus wins over a pointer parked on another tab
      edge.addEventListener("focusin", function (e) { focused = e.target.closest("a"); hovered = null; update(); });
      edge.addEventListener("focusout", function () { focused = null; update(); });

      // A thumb on the edge: press to see a tab's name beside the thumb, slide along the edge to run through the
      // tabs, and let go to turn to the one named. Slide away from the edge first to stay on this page.
      var tabs = Array.prototype.slice.call(edge.querySelectorAll("a")), scrub = null;
      var under = function (y) {
        for (var i = 0; i < tabs.length; i++) if (y < tabs[i].getBoundingClientRect().bottom) return tabs[i];
        return tabs[tabs.length - 1];
      };
      var pick = function (a, y) {
        if (a !== scrub.on) {
          if (scrub.on) { scrub.on.classList.remove("is-on"); if (navigator.vibrate) { try { navigator.vibrate(3); } catch (x) {} } }
          scrub.on = a; a.classList.add("is-on");
        }
        if (scrub.off) flag.textContent = "Let go to stay here"; else word(a);
        flag.hidden = false;
        flag.style.top = Math.max(84, Math.min(innerHeight - 40, y - 56)) + "px";
      };
      var end = function (go) {
        if (!scrub) return;
        var a = scrub.on, off = scrub.off;
        scrub = null;
        if (a) a.classList.remove("is-on");
        flag.classList.remove("is-scrub", "is-off");
        flag.hidden = true;
        if (go && a && !off && a.getAttribute("aria-current") !== "page") location.href = a.href;
      };
      var mine = function (e) { return scrub && e.pointerId === scrub.id; };
      edge.addEventListener("pointerdown", function (e) {
        // only where the strip is a touch strip (it doesn't scroll the page there); elsewhere a tap is a plain link
        if (e.pointerType === "mouse" || !e.isPrimary || scrub || !matchMedia("(pointer: coarse)").matches) return;
        e.preventDefault();
        try { edge.setPointerCapture(e.pointerId); } catch (x) {}
        scrub = { id: e.pointerId, on: null, off: false };
        flag.classList.add("is-scrub");
        pick(under(e.clientY), e.clientY);
      });
      var track = function (e) {
        scrub.off = e.clientX < innerWidth - 120;
        flag.classList.toggle("is-off", scrub.off);
        pick(under(e.clientY), e.clientY);
      };
      edge.addEventListener("pointermove", function (e) { if (mine(e)) track(e); });
      // the thumb's own release decides: where it lifts, not where it last moved
      edge.addEventListener("pointerup", function (e) { if (!mine(e)) return; track(e); end(true); });
      edge.addEventListener("pointercancel", function (e) { if (mine(e)) end(false); });
      edge.addEventListener("lostpointercapture", function (e) { if (mine(e)) end(false); });
      window.addEventListener("blur", function () { end(false); });
      edge.addEventListener("contextmenu", function (e) { e.preventDefault(); });
      edge.addEventListener("click", function (e) { if (e.pointerType && e.pointerType !== "mouse" && matchMedia("(pointer: coarse)").matches) e.preventDefault(); });
    }

    // The chapter's proof: the study's outputs, one after another, held a little longer on the last. It runs only
    // while a third of it (or a third of the screen) is in view and the page is visible, never when the reader asks
    // for less motion (the frame the chapter chose stays), and its play button and steps let the reader stop it or
    // pick a frame. The latest request wins: a frame still loading when the reader pauses or picks another is not
    // shown, and a frame that fails to load is never shown.
    document.querySelectorAll("figure.proof").forEach(function (fig) {
      var items = Array.prototype.slice.call(fig.querySelectorAll(".proof-item"));
      var controls = fig.querySelector(".proof-controls");
      if (items.length < 2 || !controls) return;
      var label = fig.querySelector(".proof-label"), play = controls.querySelector(".proof-play");
      var steps = Array.prototype.slice.call(controls.querySelectorAll(".proof-steps button"));
      var calm = matchMedia("(prefers-reduced-motion: reduce)");
      var i = Math.max(0, items.findIndex(function (el) { return el.classList.contains("is-shown"); }));
      // i is the frame on show; at is where autoplay has got to (past any frame that failed to load)
      // i is the frame on show; at is where autoplay has got to (past any frame that failed to load). ask numbers each
      // request to show a frame, so only the latest is shown; run numbers each autoplay run, so a run that was paused,
      // went off screen, or was hidden neither shows its frame nor schedules another
      var playing = !calm.matches, seen = false, timer = null, ask = 0, run = 0, at = 0;
      controls.hidden = false;
      var load = function (el) {
        if (el.tagName !== "IMG") return Promise.resolve(true);
        if (el.dataset.src) { el.src = el.dataset.src; el.removeAttribute("data-src"); }
        if (!el.decode) return Promise.resolve(true);
        return el.decode().then(function () { return true; }, function () { return false; });
      };
      var fetchAll = function () { items.forEach(function (el) { if (el.dataset.src) load(el); }); };
      var mark = function () {
        play.classList.toggle("is-paused", !playing);
        play.setAttribute("aria-label", playing ? "Pause the strip" : "Play the strip");
        steps.forEach(function (b, j) { b.setAttribute("aria-pressed", j === i ? "true" : "false"); });
      };
      var show = function (k, inRun) {
        var mineAsk = ++ask;
        return load(items[k]).then(function (ok) {
          if (!ok || mineAsk !== ask || (inRun !== undefined && inRun !== run)) return false;
          items[i].classList.remove("is-shown"); items[i].setAttribute("aria-hidden", "true");
          i = k;
          items[i].classList.add("is-shown"); items[i].removeAttribute("aria-hidden");
          if (label) label.textContent = items[i].dataset.label || "";
          mark();
          return true;
        });
      };
      var live = function () { return playing && seen && !document.hidden; };
      var next = function (r) {
        timer = setTimeout(function () {
          if (r !== run || !live()) return;
          at = (at + 1) % items.length;
          show(at, r).then(function () { if (r === run && live()) next(r); });
        }, at === items.length - 1 ? 4200 : 2600);
      };
      // start a new run when the strip can play, and end the old one
      var restart = function () { run++; clearTimeout(timer); timer = null; if (live()) next(run); };
      var stop = function () { playing = false; run++; clearTimeout(timer); timer = null; mark(); };
      play.addEventListener("click", function () {
        if (playing) { stop(); return; }
        playing = true; mark(); fetchAll();
        run++; clearTimeout(timer);
        var r = run;
        at = (i + 1) % items.length;
        show(at, r).then(function () { if (r === run && live()) next(r); });
      });
      steps.forEach(function (b, j) { b.addEventListener("click", function () { stop(); at = j; show(j); }); });
      document.addEventListener("visibilitychange", restart);
      var prefer = function () { if (calm.matches) stop(); };
      if (calm.addEventListener) calm.addEventListener("change", prefer); else if (calm.addListener) calm.addListener(prefer);
      if ("IntersectionObserver" in window) {
        var steps20 = [];
        for (var t = 0; t <= 20; t++) steps20.push(t / 20);
        new IntersectionObserver(function (es) {
          var e = es[es.length - 1];
          var need = Math.min(e.boundingClientRect.height, innerHeight) / 3;
          var now = e.isIntersecting && e.intersectionRect.height >= need;
          if (now === seen) return;
          seen = now;
          if (seen && playing) fetchAll();
          restart();
        }, { threshold: steps20 }).observe(fig);
      } else { seen = true; restart(); }
      at = i;
      mark();
    });

    // A table that scrolls sideways is a keyboard stop, and says so; one that fits is not
    var tables = function () {
      document.querySelectorAll(".table-scroll").forEach(function (t) {
        var label = t.getAttribute("data-label") || "";
        if (t.scrollWidth > t.clientWidth + 1) { t.tabIndex = 0; t.setAttribute("aria-label", label + ", scrolls sideways"); }
        else { t.removeAttribute("tabindex"); t.setAttribute("aria-label", label); }
      });
    };
    tables();
    window.addEventListener("resize", tables);
    window.addEventListener("load", tables);

    // Lifting a plate
    var box = document.querySelector(".lifted");
    if (!box) return;
    var sheet = box.querySelector(".sheet"), img = sheet.querySelector("img"), title = box.querySelector(".title");
    var foot = box.querySelector(".lift-cap"), close = box.querySelector(".close"), opener = null;
    var stage = box.querySelector(".stage"), tools = Array.from(box.querySelectorAll(".bar button"));
    var s = 1, x = 0, y = 0, pts = new Map(), last = null;
    function apply() { sheet.style.transform = "translate(" + x + "px," + y + "px) scale(" + s + ")"; }
    // the picture never leaves the stage: at least 48 px of the image itself (not its mount) stays in view,
    // so every edge can be reached at any zoom
    function set() {
      apply();
      if (box.hidden) return;
      var r = img.getBoundingClientRect(), st = stage.getBoundingClientRect(), m = 48, dx = 0, dy = 0;
      if (r.right < st.left + m) dx = st.left + m - r.right; else if (r.left > st.right - m) dx = st.right - m - r.left;
      if (r.bottom < st.top + m) dy = st.top + m - r.bottom; else if (r.top > st.bottom - m) dy = st.bottom - m - r.top;
      if (dx || dy) { x += dx; y += dy; apply(); }
    }
    function reset() { s = 1; x = 0; y = 0; set(); }
    // at scale 1 the plate fits the stage that is actually there (between the bar and the caption)
    function fitStage() {
      var cs = getComputedStyle(sheet), pad = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
      img.style.maxHeight = Math.max(80, stage.clientHeight - pad - 16) + "px";
    }
    // a caption too long for its space is a keyboard stop of its own, scrolled by its own keys
    function captionStop() {
      if (foot.scrollHeight > foot.clientHeight + 1) foot.tabIndex = 0; else foot.removeAttribute("tabindex");
    }
    function stops() { return foot.hasAttribute("tabindex") ? tools.concat([foot]) : tools; }
    // zoom by k about a point (the stage's center by default), between fitting the screen and six times that
    function zoom(k, cx, cy) {
      if (cx == null) { var st = stage.getBoundingClientRect(); cx = st.left + st.width / 2; cy = st.top + st.height / 2; }
      var r = sheet.getBoundingClientRect(), ns = Math.min(6, Math.max(1, s * k)), f = ns / s;
      x = cx - (cx - r.left) * f - (r.left - x); y = cy - (cy - r.top) * f - (r.top - y); s = ns;
      if (s === 1) { x = 0; y = 0; }
      set();
    }
    // a plate never opens smaller than it sits on the page: start at that size, centered, its top in view
    function atPageSize(pageWidth) {
      var iw = img.getBoundingClientRect().width;
      if (!iw || iw >= pageWidth - 1) return;
      s = Math.min(6, pageWidth / iw); x = 0; y = 0; set();
      var st = stage.getBoundingClientRect(), r = sheet.getBoundingClientRect();
      x = st.left + st.width / 2 - (r.left + r.width / 2);
      y = r.height > st.height ? st.top + 8 - r.top : st.top + st.height / 2 - (r.top + r.height / 2);
      set();
    }
    function open(fig) {
      // the print on show: a plate drawn for each printing has two, and the page shows one
      var src = Array.prototype.slice.call(fig.querySelectorAll("button.lift img")).filter(function (im) { return im.getClientRects().length; })[0] || fig.querySelector("img");
      sheet.classList.toggle("is-night", src.classList.contains("fig-night"));
      // the picture keeps its own description; the caption is printed under it
      img.src = src.currentSrc || src.src; img.alt = src.alt;
      title.textContent = fig.querySelector("figcaption b").textContent;
      box.setAttribute("aria-label", title.textContent.replace(/\.$/, ""));
      foot.textContent = fig.querySelector("figcaption .cap").textContent;
      foot.scrollTop = 0;
      opener = fig.querySelector("button.lift");
      var pageWidth = src.getBoundingClientRect().width;
      box.hidden = false; fitStage(); captionStop(); reset(); close.focus();
      document.body.style.overflow = "hidden";
      var fit = function () { atPageSize(pageWidth); };
      if (img.complete && img.naturalWidth) fit(); else img.addEventListener("load", fit, { once: true });
    }
    function shut() { box.hidden = true; document.body.style.overflow = ""; if (opener) opener.focus(); }
    document.querySelectorAll(".plate > button.lift").forEach(function (b) {
      b.addEventListener("click", function () { open(b.closest(".plate")); });
    });
    close.addEventListener("click", shut);
    window.addEventListener("resize", function () { if (!box.hidden) { fitStage(); captionStop(); reset(); } });
    box.querySelector(".zoom-in").addEventListener("click", function () { zoom(1.25); });
    box.querySelector(".zoom-out").addEventListener("click", function () { zoom(0.8); });
    box.addEventListener("keydown", function (e) {
      if (e.key === "Escape") { shut(); return; }
      if (e.key === "Tab") {
        // focus stays in the lifted plate: its buttons, and its caption when the caption scrolls
        e.preventDefault();
        var all = stops(), i = all.indexOf(document.activeElement);
        all[(i + (e.shiftKey ? -1 : 1) + all.length) % all.length].focus();
        return;
      }
      if (document.activeElement === foot && /^(Arrow(Up|Down)|Page(Up|Down)|Home|End|\s)$/.test(e.key)) return;
      var step = 60;
      if (e.key === "+" || e.key === "=") zoom(1.25);
      else if (e.key === "-" || e.key === "_") zoom(0.8);
      else if (e.key === "0") reset();
      else if (e.key === "ArrowLeft") { x += step; set(); }
      else if (e.key === "ArrowRight") { x -= step; set(); }
      else if (e.key === "ArrowUp") { y += step; set(); }
      else if (e.key === "ArrowDown") { y -= step; set(); }
      else return;
      e.preventDefault();
    });
    box.querySelector(".stage").addEventListener("click", function (e) { if (e.target === e.currentTarget && s === 1) shut(); });
    box.addEventListener("wheel", function (e) {
      if (foot.contains(e.target)) return;  // the caption scrolls itself
      e.preventDefault();
      zoom(Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY);
    }, { passive: false });
    sheet.addEventListener("pointerdown", function (e) { sheet.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); last = null; });
    sheet.addEventListener("pointermove", function (e) {
      if (!pts.has(e.pointerId)) return;
      var prev = pts.get(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 1) { if (s > 1 || sheet.getBoundingClientRect().height > stage.clientHeight) { x += e.clientX - prev[0]; y += e.clientY - prev[1]; set(); } return; }
      var p = Array.from(pts.values()), d = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]);
      var cx = (p[0][0] + p[1][0]) / 2, cy = (p[0][1] + p[1][1]) / 2;
      if (last) {
        var ns = Math.min(6, Math.max(1, s * d / last.d)), f = ns / s, r = sheet.getBoundingClientRect();
        x = cx - (cx - r.left) * f - (r.left - x) + (cx - last.cx); y = cy - (cy - r.top) * f - (r.top - y) + (cy - last.cy); s = ns;
        if (s === 1) { x = 0; y = 0; }
        set();
      }
      last = { d: d, cx: cx, cy: cy };
    });
    var up = function (e) { pts.delete(e.pointerId); last = null; };
    sheet.addEventListener("pointerup", up); sheet.addEventListener("pointercancel", up);
    sheet.addEventListener("dblclick", reset);
  });
})();
