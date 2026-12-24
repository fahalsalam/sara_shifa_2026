/* SARA landing page: draws the real signs (from samples recorded on this computer)
   and shows live numbers from the local server. Uses hand.js for drawing. */
const $ = (id) => document.getElementById(id);
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const CAMERA_ASPECT = 4 / 3;     // landmarks are fractions of a 4:3 webcam frame
const MORPH_MS = 420;
const CYCLE_MS = 2800;
const PAUSE_AFTER_PICK_MS = 9000;

const hero = {
  signs: [],          // [{label, output, color, words, shape}]
  index: 0,
  from: null, to: null, samples: null, pose: null,
  morphStart: 0, color: "#2E7DAF",
  timer: null,
};

/* ---------- geometry ---------- */
// Scale a pose (normalised landmarks) to fit a box inside a canvas.
function fitPose(pose, w, h, boxW, boxH, centerY) {
  const pts = pose.map(([x, y]) => [x * CAMERA_ASPECT, y]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const spanX = Math.max(...xs) - Math.min(...xs), spanY = Math.max(...ys) - Math.min(...ys);
  const s = Math.min(boxW / Math.max(spanX, 0.2), boxH / Math.max(spanY, 0.2));
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  return pts.map(([x, y]) => [w / 2 + (x - cx) * s, centerY + (y - cy) * s]);
}

function sizeCanvas(c) {
  const r = c.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return [w, h];
}

/* ---------- hero animation ---------- */
function currentPose(now) {
  if (!hero.to) return null;
  const t = reducedMotion ? 1 : Math.min(1, (now - hero.morphStart) / MORPH_MS);
  let target = hero.to;
  // drift gently between real recorded samples so the hand feels alive
  if (!reducedMotion && hero.samples?.length > 1 && t >= 1) {
    const k = (now - hero.morphStart - MORPH_MS) / 1000;
    const i = Math.floor(k) % hero.samples.length, j = (i + 1) % hero.samples.length;
    target = lerpPose(hero.to, lerpPose(hero.samples[i], hero.samples[j], ease(k % 1)), 0.3);
  }
  return hero.from && t < 1 ? lerpPose(hero.from, target, ease(t)) : target;
}

function drawHero(now) {
  const c = $("handCanvas");
  const [w, h] = sizeCanvas(c);
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const pose = currentPose(now);
  hero.pose = pose;
  if (pose) {
    const P = fitPose(pose, w, h, w * 0.6, h * 0.42, h * 0.37);
    const glow = ctx.createRadialGradient(w / 2, h * 0.36, 0, w / 2, h * 0.36, w * 0.55);
    glow.addColorStop(0, hero.color + "66");
    glow.addColorStop(1, hero.color + "00");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);
    drawSolidHand(ctx, P);
  }
  requestAnimationFrame(drawHero);
}

function sayLine(sign) {
  // Show up to three trigger words, preferring one in Malayalam script.
  const words = sign.words || [];
  const latin = words.filter((w) => /^[\x00-\x7F]+$/.test(w));
  const other = words.filter((w) => !/^[\x00-\x7F]+$/.test(w));
  const pick = [...latin.slice(0, 2), ...other.slice(0, 1)];
  if (!pick.length) return "";
  const quoted = pick.map((w) => `“${w}”`);
  return "Say " + (quoted.length > 1 ? quoted.slice(0, -1).join(", ") + " or " + quoted.at(-1) : quoted[0]);
}

function showSign(i) {
  const sign = hero.signs[i];
  if (!sign) return;
  hero.index = i;
  hero.from = hero.pose;
  hero.to = sign.shape ? sign.shape.mean : null;
  hero.samples = sign.shape ? sign.shape.samples : null;
  hero.morphStart = performance.now();
  hero.color = sign.color;
  $("stageWord").textContent = sign.output;
  $("stageSay").textContent = sayLine(sign);
  $("stageEmpty").hidden = !!sign.shape;
  $("stageEmpty").textContent = sign.shape ? "" :
    `No examples of ${sign.name} have been recorded yet, so there's no hand to draw.`;
  document.querySelectorAll(".sign-btn").forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
}

function scheduleNext(delay = CYCLE_MS) {
  clearTimeout(hero.timer);
  if (reducedMotion) return;     // no automatic changes; visitors pick signs themselves
  hero.timer = setTimeout(() => {
    showSign((hero.index + 1) % hero.signs.length);
    scheduleNext();
  }, delay);
}

function buildPicker() {
  const picker = $("signPicker");
  picker.innerHTML = "";
  hero.signs.forEach((sign, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sign-btn";
    b.style.setProperty("--c", sign.color);
    b.style.setProperty("--i", i);
    b.setAttribute("aria-pressed", "false");
    b.innerHTML = `<canvas aria-hidden="true"></canvas><span class="bar" aria-hidden="true"></span><span></span>`;
    b.lastElementChild.textContent = sign.output;
    b.addEventListener("click", () => { showSign(i); scheduleNext(PAUSE_AFTER_PICK_MS); });
    picker.appendChild(b);
  });
  drawThumbnails();
}

function drawThumbnails() {
  document.querySelectorAll(".sign-btn canvas").forEach((c, i) => {
    const sign = hero.signs[i];
    const [w, h] = sizeCanvas(c);
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (!sign?.shape) {
      ctx.fillStyle = "#C9D2DE";
      ctx.beginPath(); ctx.arc(w / 2, h / 2, w * 0.18, 0, Math.PI * 2); ctx.fill();
      return;
    }
    drawSolidHand(ctx, fitPose(sign.shape.mean, w, h, w * 0.7, h * 0.82, h / 2));
  });
}

/* ---------- live numbers from this computer ---------- */
function fmtDate(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  return d.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

// Count a number up once, when it is first shown.
function countTo(el, value, decimals = 0, suffix = "") {
  const fmt = (v) => v.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) + suffix;
  if (reducedMotion) { el.textContent = fmt(value); return; }
  const t0 = performance.now(), dur = 1100;
  const step = (now) => {
    const t = Math.min(1, (now - t0) / dur);
    el.textContent = fmt(value * (1 - Math.pow(1 - t, 3)));
    if (t < 1) requestAnimationFrame(step); else el.textContent = fmt(value);
  };
  requestAnimationFrame(step);
}

function showStats(state, model) {
  const total = Object.values(state.counts || {}).reduce((a, b) => a + b, 0);
  countTo($("statExamples"), total);
  countTo($("statSigns"), state.gestures.length);
  const ev = model?.available ? model.metadata?.evaluation : null;
  if (ev && typeof ev.accuracy === "number") {
    countTo($("statAccuracy"), ev.accuracy * 100, 1, "%");
    $("statAccuracyLabel").textContent = `Correct on ${ev.n_test} unseen examples`;
    if ((model.metadata.sessions?.length ?? 0) < 2) {
      $("statsNote").textContent += " All examples come from one recording session, so expect lower accuracy with a new person or room.";
    }
  } else {
    $("statAccuracy").textContent = "–";
    $("statAccuracyLabel").textContent = "No model trained yet";
  }
}

function showLiveNumbers(state, model) {
  showStats(state, model);
  const counts = state.counts || {};
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const signs = state.gestures.length;
  const ready = state.gestures.filter((g) => (counts[g.label] || 0) >= state.minimum).length;
  $("liveRecord").innerHTML = total
    ? `On this computer: <b>${total.toLocaleString()}</b> examples across ${ready} of ${signs} signs.`
    : `No examples recorded on this computer yet.`;

  const ev = model?.available ? model.metadata?.evaluation : null;
  if (ev && typeof ev.accuracy === "number") {
    const pct = (ev.accuracy * 100).toFixed(1);
    const sessions = model.metadata.sessions?.length ?? state.model?.sessions?.length ?? 0;
    const caveat = sessions < 2
      ? "All examples come from one recording session, so expect lower accuracy with a new person or room."
      : "";
    $("liveTrain").innerHTML =
      `Last trained ${fmtDate(state.model.trained_at)}: <b>${pct}%</b> correct on ${ev.n_test} examples it hadn't seen.` +
      (caveat ? `<small>${caveat}</small>` : "");
  } else {
    $("liveTrain").textContent = "No model has been trained on this computer yet.";
  }

  const known = state.model?.available ? model.metadata?.labels?.length ?? null : null;
  $("liveUse").innerHTML = `${signs} signs set up, with English and Malayalam words for each.`;
  if (known !== null && known < signs) {
    $("liveUse").innerHTML += `<small>The model knows ${known} of them; train again to include the rest.</small>`;
  }
}

/* ---------- start ---------- */
async function init() {
  try {
    const [state, info, model] = await Promise.all([
      fetch("/api/state").then((r) => r.json()),
      fetch("/api/speech/info").then((r) => r.json()),
      fetch("/api/model").then((r) => r.json()).catch(() => null),
    ]);
    const vocab = Object.fromEntries((info.vocabulary || []).map((v) => [v.label, v.words]));
    hero.signs = state.gestures.map((g) => ({
      ...g, words: vocab[g.label] || [], shape: info.shapes?.[g.label] || null,
    }));
    buildPicker();
    showSign(0);
    scheduleNext();
    showLiveNumbers(state, model);
  } catch {
    $("stageWord").textContent = "SARA";
    $("stageEmpty").hidden = false;
    $("stageEmpty").textContent = "Start the SARA server (python web_app.py) to see the signs drawn here.";
  }
  requestAnimationFrame(drawHero);
}

let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawThumbnails, 150); });
// Pause the automatic cycle while the tab is hidden.
document.addEventListener("visibilitychange", () => (document.hidden ? clearTimeout(hero.timer) : scheduleNext()));

/* ---------- scroll motion ---------- */
function setupScrollMotion() {
  const root = document.documentElement;
  const nav = $("navWrap"), bar = $("progress");
  const stage = document.querySelector(".hero-photo");
  const band = document.querySelector(".band");
  const links = [...document.querySelectorAll(".nav-links a")];
  const sections = links.map((a) => document.querySelector(a.getAttribute("href")));

  // Sticky header, progress bar, hero parallax and current-section link, once per frame.
  let ticking = false;
  const onScroll = () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      const y = window.scrollY;
      const max = root.scrollHeight - innerHeight;
      nav.classList.toggle("scrolled", y > 8);
      bar.style.setProperty("--p", max > 0 ? (y / max).toFixed(4) : 0);
      if (!reducedMotion && y < innerHeight * 1.2) stage.style.setProperty("--py", `${(y * 0.08).toFixed(1)}px`);
      if (!reducedMotion && band) {
        // the band photo drifts a little as it crosses the screen
        const r = band.getBoundingClientRect();
        if (r.bottom > 0 && r.top < innerHeight) {
          const t = (r.top + r.height / 2 - innerHeight / 2) / innerHeight;   // -1 … 1
          band.style.setProperty("--band-y", `${(t * -40).toFixed(1)}px`);
        }
      }
      let current = -1;
      sections.forEach((sec, i) => { if (sec && sec.getBoundingClientRect().top < innerHeight * 0.4) current = i; });
      links.forEach((a, i) => a.classList.toggle("current", i === current));
      ticking = false;
    });
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  if (reducedMotion || !("IntersectionObserver" in window)) return;

  // Things that rise into view; items in the same group are staggered.
  const groups = [
    ".stats-head > *", ".stat-grid > div",
    ".section-head > *", ".feature-grid li", ".product", ".ticks li",
    ".band-inner > *", ".steps li", ".how-media > *",
    ".facts li", ".faq-list details", ".cta-copy > *",
  ];
  document.querySelectorAll(".product-media.photo, .teach-photo, .cta-photo")
    .forEach((el) => el.classList.add("reveal-media"));
  // Stagger by position among siblings, so each group starts from zero.
  groups.forEach((sel) => document.querySelectorAll(sel).forEach((el) => {
    el.classList.add("reveal");
    const i = [...el.parentElement.children].indexOf(el);
    el.style.setProperty("--i", Math.min(i, 5));
  }));
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      e.target.classList.add("in");
      io.unobserve(e.target);
    });
  }, { rootMargin: "0px 0px -12% 0px", threshold: 0.12 });
  document.querySelectorAll(".reveal, .reveal-media").forEach((el) => io.observe(el));
  root.classList.add("motion");
}

setupScrollMotion();
init();
