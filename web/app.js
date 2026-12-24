/* SARA web UI
   The browser captures webcam frames and sends them to the local Python
   server (web_app.py), which runs MediaPipe + the Random Forest model. */

const $ = (id) => document.getElementById(id);
const UNKNOWN = "UNKNOWN";
const SEND_WIDTH = 480;            // frames are downscaled before sending (faster)
const CAPTURE_EVERY_MS = 150;      // matches CAPTURE_COOLDOWN_SEC on the server

// Finger groups of the 21 MediaPipe landmarks, coloured like the brand mark.
const FINGERS = [
  { pts: [0, 1, 2, 3, 4],     color: "#E4572E" },   // thumb
  { pts: [5, 6, 7, 8],        color: "#E9A23B" },   // index
  { pts: [9, 10, 11, 12],     color: "#3E9B5B" },   // middle
  { pts: [13, 14, 15, 16],    color: "#2E7DAF" },   // ring
  { pts: [17, 18, 19, 20],    color: "#8E4A9E" },   // pinky
];
const PALM = [[0, 5], [5, 9], [9, 13], [13, 17], [0, 17]];

const app = {
  view: "recognize",
  gestures: [],
  counts: {},
  recommended: 100,
  minimum: 20,
  selected: null,
  capturing: false,
  lastCaptureAt: 0,
  stream: null,
  loopRunning: false,
  fps: 0,
  lastFrameAt: 0,
  lastSpoken: null,
  transcript: [],
  hasModel: false,
};

const video = $("video");
const overlay = $("overlay");
const octx = overlay.getContext("2d");
const sendCanvas = document.createElement("canvas");
const sctx = sendCanvas.getContext("2d");

/* ---------------- helpers ---------------- */
const gestureBy = (label) => app.gestures.find((g) => g.label === label);
const pct = (v) => `${Math.round(v * 100)}%`;
const pct1 = (v) => `${(v * 100).toFixed(1)}%`;     // model scores: one decimal, never rounded up to look better
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok && res.headers.get("content-type")?.includes("json") === false) {
    throw new Error(`Server returned ${res.status}`);
  }
  return res.json();
}

function setStatus(text, kind) {
  $("statusText").textContent = text;
  $("statusDot").className = "status-dot" + (kind ? " " + kind : "");
}

/* ---------------- init ---------------- */
async function loadState() {
  const s = await api("/api/state");
  app.gestures = s.gestures;
  app.counts = s.counts;
  app.recommended = s.recommended;
  app.minimum = s.minimum;
  app.maxGestures = s.max_gestures ?? 30;
  app.hasModel = s.model.available;
  if (!app.selected) app.selected = s.gestures[0]?.label;
  if (!$("threshold").dataset.touched) {
    $("threshold").value = s.threshold;
    $("thresholdOut").textContent = pct(s.threshold);
  }
  $("modelHint").textContent = s.model.available
    ? `Model trained ${new Date(s.model.trained_at).toLocaleString()} on ${s.model.n_samples} samples.`
    : s.model.message;
  renderProbList();
  renderGestureList();
  updateCollectBadge();
  return s;
}

/* ---------------- views ---------------- */
function showView(view) {
  app.view = view;
  document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", t.dataset.view === view));
  const camera = view === "recognize" || view === "collect";
  $("cameraLayout").hidden = !camera;
  $("recognizePanel").hidden = view !== "recognize";
  $("collectPanel").hidden = view !== "collect";
  $("caption").hidden = view !== "recognize";
  $("collectBadge").hidden = view !== "collect";
  $("trainView").hidden = view !== "train";
  $("datasetView").hidden = view !== "dataset";
  $("speakView").hidden = view !== "speak";
  stopCapturing();
  if (view === "speak") enterSpeakView(); else leaveSpeakView();

  if (camera) {
    resetCaption();
    if (app.stream) startLoop();
    api("/api/reset", { method: "POST" }).catch(() => {});
  }
  if (view === "train") renderTrainView();
  if (view === "dataset") renderDataset();
  if (view === "recognize" || view === "collect") loadState().catch(() => {});
}

document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => showView(t.dataset.view)));

/* ---------------- camera ---------------- */
async function startCamera() {
  $("cameraError").textContent = "";
  try {
    app.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (err) {
    const msg = err.name === "NotAllowedError"
      ? "Camera access was blocked. Allow it in the browser's address bar (and in System Settings → Privacy & Security → Camera on macOS), then try again."
      : err.name === "NotFoundError"
        ? "No camera was found. Connect one and try again."
        : err.name === "NotReadableError"
          ? "The camera is busy. Close other apps using it (Zoom, Teams, the terminal app) and try again."
          : `Could not start the camera: ${err.message}`;
    $("cameraError").textContent = msg;
    setStatus("Camera blocked", "error");
    return;
  }
  video.srcObject = app.stream;
  await video.play();
  $("stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  $("cameraOff").hidden = true;
  setStatus("Camera on", "live");
  startLoop();
}
$("startCamera").addEventListener("click", startCamera);

function startLoop() {
  if (app.loopRunning) return;
  app.loopRunning = true;
  loop();
}

async function loop() {
  while (app.loopRunning && app.stream && (app.view === "recognize" || app.view === "collect")) {
    await processFrame();
  }
  app.loopRunning = false;
  octx.clearRect(0, 0, overlay.width, overlay.height);
}

async function processFrame() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) { await new Promise((r) => setTimeout(r, 50)); return; }

  sendCanvas.width = SEND_WIDTH;
  sendCanvas.height = Math.round((SEND_WIDTH * vh) / vw);
  sctx.drawImage(video, 0, 0, sendCanvas.width, sendCanvas.height);
  const blob = await new Promise((r) => sendCanvas.toBlob(r, "image/jpeg", 0.75));

  const form = new FormData();
  form.append("frame", blob, "frame.jpg");
  form.append("mode", app.view);
  if (app.view === "recognize") form.append("threshold", $("threshold").value);
  if (app.view === "collect") {
    form.append("label", app.selected);
    form.append("session", $("sessionName").value.trim());
    const now = performance.now();
    if (app.capturing && now - app.lastCaptureAt >= CAPTURE_EVERY_MS) {
      form.append("capture", "1");
      app.lastCaptureAt = now;
    }
  }

  let data;
  try {
    data = await api("/api/frame", { method: "POST", body: form });
  } catch (err) {
    setStatus("Server not reachable", "error");
    await new Promise((r) => setTimeout(r, 1000));
    return;
  }
  setStatus("Camera on", "live");

  const now = performance.now();
  if (app.lastFrameAt) app.fps = 0.85 * app.fps + 0.15 * (1000 / (now - app.lastFrameAt));
  app.lastFrameAt = now;
  $("fpsText").textContent = `${app.fps.toFixed(0)} fps`;

  drawLandmarks(data.landmarks);
  if (app.view === "recognize") updateRecognition(data);
  if (app.view === "collect") updateCollection(data);
}

function drawLandmarks(lms) {
  const rect = overlay.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (overlay.width !== Math.round(rect.width * dpr)) {
    overlay.width = Math.round(rect.width * dpr);
    overlay.height = Math.round(rect.height * dpr);
  }
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (!lms) return;
  // landmarks come from the mirrored frame, matching the mirrored <video>
  const P = lms.map(([x, y]) => [x * overlay.width, y * overlay.height]);
  const w = Math.max(2, overlay.width / 260);
  octx.lineCap = "round";
  octx.lineWidth = w;
  octx.strokeStyle = "rgba(255,255,255,0.75)";
  octx.beginPath();
  PALM.forEach(([a, b]) => { octx.moveTo(...P[a]); octx.lineTo(...P[b]); });
  octx.stroke();
  FINGERS.forEach((f) => {
    octx.strokeStyle = f.color;
    octx.lineWidth = w * 1.6;
    octx.beginPath();
    f.pts.forEach((i, k) => (k ? octx.lineTo(...P[i]) : octx.moveTo(...P[i])));
    octx.stroke();
  });
  P.forEach(([x, y], i) => {
    octx.beginPath();
    octx.arc(x, y, i === 0 ? w * 2.6 : w * 1.9, 0, Math.PI * 2);
    octx.fillStyle = "#fff";
    octx.fill();
  });
}

/* ---------------- recognize ---------------- */
function resetCaption(text = "Show your hand") {
  const cap = $("caption");
  cap.className = "caption idle";
  $("captionWord").textContent = text;
  $("captionMeterFill").style.width = "0";
  $("captionMeta").textContent = "";
}

function updateRecognition(data) {
  const p = data.prediction || {};
  if (p.error) {
    resetCaption("Train a model first");
    $("modelHint").textContent = p.error;
    renderProbList();
    return;
  }
  if (!data.hand || !p.label) {
    app.lastSpoken = null;
    resetCaption(app.hasModel ? "Show your hand" : "Train a model first");
    renderProbList();
    return;
  }
  app.hasModel = true;
  const cap = $("caption");
  const g = gestureBy(p.label);
  if (p.label === UNKNOWN) {
    app.lastSpoken = null;
    cap.className = "caption unsure";
    $("captionWord").textContent = "Not sure";
    $("captionMeterFill").style.width = "0";
    $("captionMeta").textContent = `Best guess: ${gestureBy(p.raw_label)?.name ?? p.raw_label} (${pct(p.raw_confidence)})`;
  } else {
    cap.className = "caption";
    $("captionWord").textContent = p.output;
    $("captionMeterFill").style.width = pct(p.confidence);
    $("captionMeterFill").style.setProperty("--c", g?.color ?? "#fff");
    $("captionMeta").textContent = `${g?.name ?? p.label} · ${pct(p.confidence)} sure`;
    addToTranscript(p.output);
  }
  renderProbList(p.probabilities, p.raw_label);
}

function renderProbList(probs = null, top = null) {
  const list = $("probList");
  const sig = app.gestures.map((g) => `${g.label}|${g.name}|${g.output}`).join(";");
  if (list.dataset.sig !== sig) {
    list.dataset.sig = sig;
    list.innerHTML = app.gestures.map((g) => `
      <li class="prob-row" data-label="${esc(g.label)}" style="--c:${g.color}">
        <span class="name"><b>${esc(g.output)}</b>${esc(g.name)}</span>
        <span class="pct">–</span>
        <span class="prob-bar"><span></span></span>
      </li>`).join("");
  }
  [...list.children].forEach((li) => {
    const v = probs ? probs[li.dataset.label] ?? 0 : 0;
    li.querySelector(".pct").textContent = probs ? pct(v) : "–";
    li.querySelector(".prob-bar span").style.width = `${v * 100}%`;
    li.classList.toggle("top", li.dataset.label === top);
  });
}

function addToTranscript(word) {
  // Add a word only when the steady gesture changes (avoids HELLO HELLO HELLO…).
  // lastSpoken is cleared when the hand leaves or the model is unsure,
  // so repeating a sign after a pause adds it again.
  if (app.lastSpoken === word) return;
  app.lastSpoken = word;
  app.transcript.push(word);
  if (app.transcript.length > 40) app.transcript.shift();
  $("transcript").textContent = app.transcript.join(" ");
  if ($("speakToggle").checked) speakWord(word);
}

/* ---------------- read aloud (text-to-speech) ----------------
   Browser quirks handled here:
   - Safari/Chrome only allow speech after a speak() made directly from a click,
     so turning the toggle on speaks a short confirmation (this "unlocks" audio).
   - Chrome can drop an utterance spoken right after cancel(), so we wait a moment.
   - Chrome can garbage-collect an utterance mid-speech, so we keep a reference. */
const tts = {
  supported: "speechSynthesis" in window && "SpeechSynthesisUtterance" in window,
  voice: null,
  current: null,          // keeps the active utterance alive
  timer: null,
};

function pickVoice() {
  const voices = speechSynthesis.getVoices();
  tts.voice =
    voices.find((v) => v.lang === "en-IN") ||
    voices.find((v) => v.lang?.startsWith("en") && v.localService) ||
    voices.find((v) => v.lang?.startsWith("en")) ||
    voices[0] || null;
}

// Chrome blocks speech until the person has clicked or pressed a key on the
// page at least once. It doesn't report an error: the word just "ends"
// without ever starting. We detect both cases and show a "Turn on sound" button.
const hasUserActivation = () => navigator.userActivation ? navigator.userActivation.hasBeenActive : true;

function showSoundBlocked() {
  $("enableSound").hidden = false;
  setSpeakStatus("Your browser needs one click on the page before it can speak.");
}

function say(text, { onStart, onError } = {}) {
  const u = new SpeechSynthesisUtterance(text);
  if (tts.voice) u.voice = tts.voice;
  u.lang = tts.voice?.lang || "en-US";
  u.rate = 0.95;
  let started = false;
  u.onstart = () => { started = true; setSpeakStatus(""); $("enableSound").hidden = true; onStart?.(); };
  u.onend = () => {
    if (tts.current === u) tts.current = null;
    if (!started && text.trim()) showSoundBlocked();      // silently blocked
  };
  u.onerror = (e) => {
    if (e.error === "interrupted" || e.error === "canceled") return;   // normal when a new word arrives
    setSpeakStatus(e.error === "not-allowed"
      ? "The browser blocked speech. Turn Read aloud off and on again."
      : `Speech failed (${e.error}). Check your Mac's volume and output device.`);
    onError?.(e);
  };
  tts.current = u;
  speechSynthesis.resume();          // Chrome sometimes leaves the queue paused
  speechSynthesis.speak(u);
}

function speakWord(word) {
  if (!tts.supported) return;
  if (!hasUserActivation()) { showSoundBlocked(); return; }
  const text = word.charAt(0) + word.slice(1).toLowerCase();    // "HELLO" -> "Hello"
  clearTimeout(tts.timer);
  if (speechSynthesis.speaking || speechSynthesis.pending) {
    speechSynthesis.cancel();
    tts.timer = setTimeout(() => say(text), 80);   // speaking right after cancel() is unreliable
  } else {
    say(text);
  }
}

function setSpeakStatus(text) {
  $("speakStatus").textContent = text;
  $("speakStatus").hidden = !text;
}

function initSpeech() {
  const toggle = $("speakToggle");
  if (!tts.supported) {
    toggle.disabled = true;
    setSpeakStatus("This browser can't read text aloud. Try Chrome, Edge or Safari.");
    return;
  }
  pickVoice();
  speechSynthesis.addEventListener?.("voiceschanged", pickVoice);

  toggle.checked = localStorage.getItem("sara.readAloud") === "1";
  toggle.addEventListener("change", () => {
    localStorage.setItem("sara.readAloud", toggle.checked ? "1" : "0");
    speechSynthesis.cancel();
    if (toggle.checked) {
      // Spoken inside the click, which unlocks speech for later words.
      say("Read aloud on");
    }
  });
  $("enableSound").addEventListener("click", () => {
    toggle.checked = true;
    localStorage.setItem("sara.readAloud", "1");
    speechSynthesis.cancel();
    say("Sound on");                  // spoken inside the click: unlocks speech
  });

  // Setting remembered as "on" but no click yet (e.g. after a reload, since the
  // camera now starts by itself): ask for the click up front.
  if (toggle.checked && !hasUserActivation()) showSoundBlocked();

  // Any click/key on the page also unlocks speech; tidy up the prompt then.
  const unlocked = () => {
    if (!$("enableSound").hidden && toggle.checked) {
      $("enableSound").hidden = true;
      setSpeakStatus("");
    }
  };
  document.addEventListener("pointerdown", unlocked, { once: true });
  document.addEventListener("keydown", unlocked, { once: true });
}
initSpeech();
$("clearTranscript").addEventListener("click", () => {
  app.transcript = [];
  app.lastSpoken = null;
  $("transcript").innerHTML = '<span class="placeholder">Recognized words appear here, one per steady gesture.</span>';
});
$("threshold").addEventListener("input", (e) => {
  e.target.dataset.touched = "1";
  $("thresholdOut").textContent = pct(+e.target.value);
});

/* ---------------- collect ---------------- */
const EDIT_ICON = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11.2 2.3l2.5 2.5L5.5 13H3v-2.5z"/><path d="M9.8 3.7l2.5 2.5"/></svg>`;

function renderGestureList() {
  if (!gestureBy(app.selected)) app.selected = app.gestures[0]?.label;
  $("lastKey").textContent = Math.min(9, app.gestures.length);
  $("gestureList").innerHTML = app.gestures.map((g) => {
    const n = app.counts[g.label] ?? 0;
    const done = n >= app.recommended;
    return `
      <li><button class="gesture" role="radio" aria-checked="${g.label === app.selected}"
          data-label="${esc(g.label)}" style="--c:${g.color}">
        <span class="key">${esc(g.key)}</span>
        <span class="label"><b>${esc(g.name)}</b><span>${esc(g.output)}</span></span>
        <span class="count ${done ? "done" : ""}">${n} / ${app.recommended}</span>
        <span class="progress"><span style="width:${Math.min(100, (n / app.recommended) * 100)}%"></span></span>
      </button>
      <button class="gesture-edit" data-edit="${esc(g.label)}" title="Edit ${esc(g.name)}" aria-label="Edit ${esc(g.name)}">${EDIT_ICON}</button></li>`;
  }).join("");
  $("gestureList").querySelectorAll(".gesture").forEach((b) =>
    b.addEventListener("click", () => selectGesture(b.dataset.label)));
  $("gestureList").querySelector('[aria-checked="true"]')?.scrollIntoView({ block: "nearest" });
  $("gestureList").querySelectorAll(".gesture-edit").forEach((b) =>
    b.addEventListener("click", () => openSignDialog(b.dataset.edit)));

  const waiting = app.gestures.filter((g) => !g.trained);
  $("signListHint").textContent = !app.hasModel || !waiting.length ? ""
    : `${waiting.map((g) => g.name).join(", ")} ${waiting.length === 1 ? "is" : "are"} not in the trained model yet. Record at least ${app.minimum} examples, then train.`;
  $("addSignBtn").disabled = app.gestures.length >= app.maxGestures;
}

/* ---- add / edit / delete a sign ---- */
const signDlg = { label: null };

function openSignDialog(label = null) {
  const g = label ? gestureBy(label) : null;
  signDlg.label = g ? g.label : null;
  $("signDialogTitle").textContent = g ? `Edit ${g.name}` : "Add a sign";
  $("signDialogLede").textContent = g
    ? "Changing the name or words keeps the recorded examples. The spoken word updates after you train again."
    : "Name the hand pose and choose what SARA says when it sees it. You record examples after saving.";
  $("signName").value = g?.name ?? "";
  $("signOutput").value = g?.output ?? "";
  $("signWords").value = (g?.words ?? []).join(", ");
  $("signSave").textContent = g ? "Save changes" : "Add sign";
  $("signError").hidden = true;
  const del = $("signDelete");
  del.hidden = !g || app.gestures.length <= 1;
  del.classList.remove("armed");
  del.textContent = "Delete sign";
  $("signDialog").showModal();
  $("signName").focus();
}

function signError(msg) {
  $("signError").textContent = msg;
  $("signError").hidden = false;
}

async function afterSignChange(selectLabel) {
  await loadState();
  if (selectLabel) app.selected = selectLabel;
  renderGestureList();
  renderProbList();
  updateCollectBadge();
  speak.info = null;                    // Speak tab reloads its vocabulary next time
}

$("addSignBtn").addEventListener("click", () => openSignDialog());
$("signCancel").addEventListener("click", () => $("signDialog").close());
// Typing a name suggests the spoken word until the user edits that box.
$("signName").addEventListener("input", () => {
  if (!signDlg.label && !$("signOutput").dataset.touched) $("signOutput").value = $("signName").value.toUpperCase();
});
$("signOutput").addEventListener("input", () => { $("signOutput").dataset.touched = "1"; });
$("signDialog").addEventListener("close", () => { delete $("signOutput").dataset.touched; });

$("signForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = { name: $("signName").value, output: $("signOutput").value, words: $("signWords").value };
  const editing = signDlg.label;
  $("signSave").disabled = true;
  try {
    const r = await api(editing ? `/api/gestures/${encodeURIComponent(editing)}` : "/api/gestures", {
      method: editing ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) { signError(r.message); return; }
    $("signDialog").close();
    await afterSignChange(r.label);
    setCaptureMsg(editing ? "Sign updated." : `${gestureBy(r.label)?.name ?? "Sign"} added. Hold to record examples.`, "ok");
  } catch {
    signError("SARA's server did not answer. Check that it is still running.");
  } finally {
    $("signSave").disabled = false;
  }
});

// Delete takes two clicks: the first shows what will be removed.
$("signDelete").addEventListener("click", async () => {
  const del = $("signDelete");
  const g = gestureBy(signDlg.label);
  if (!g) return;
  if (!del.classList.contains("armed")) {
    const n = app.counts[g.label] ?? 0;
    del.classList.add("armed");
    del.textContent = n ? `Delete sign and ${n} example${n === 1 ? "" : "s"}` : "Delete this sign";
    return;
  }
  try {
    const r = await api(`/api/gestures/${encodeURIComponent(g.label)}`, { method: "DELETE" });
    if (!r.ok) { signError(r.message); return; }
    $("signDialog").close();
    await afterSignChange();
    setCaptureMsg(r.needs_retrain
      ? `${g.name} deleted. Train again so the model forgets it.`
      : `${g.name} deleted.`, r.needs_retrain ? "warn" : "ok");
  } catch {
    signError("SARA's server did not answer. Check that it is still running.");
  }
});

function selectGesture(label) {
  app.selected = label;
  renderGestureList();
  updateCollectBadge();
  setCaptureMsg("");
}

function updateCollectBadge() {
  const g = gestureBy(app.selected);
  if (!g) return;
  $("badgeText").textContent = `Recording: ${g.name}`;
  $("badgeSwatch").style.setProperty("--c", g.color);
  $("captureBtn").style.setProperty("--c", g.color);
  $("flash").style.setProperty("--flash", g.color);
}

function setCaptureMsg(text, kind = "") {
  const el = $("captureMsg");
  el.textContent = text;
  el.className = "capture-msg " + kind;
}

function updateCollection(data) {
  const c = data.capture;
  if (!c || c.skipped) {
    if (app.capturing && !data.hand) setCaptureMsg("No hand in view, so nothing was saved.", "warn");
    return;
  }
  if (c.saved) {
    app.counts = data.counts;
    const g = gestureBy(c.label);
    setCaptureMsg(`Saved ${g.name} #${c.count}`, "ok");
    renderGestureList();
    const f = $("flash");
    f.classList.add("on");
    requestAnimationFrame(() => requestAnimationFrame(() => f.classList.remove("on")));
  } else if (c.message) {
    setCaptureMsg(c.message, "warn");
  }
}

function startCapturing() {
  if (app.view !== "collect") return;
  if (!app.stream) { setCaptureMsg("Turn on the camera first.", "warn"); return; }
  app.capturing = true;
  $("captureBtn").classList.add("active");
  $("captureBtn").textContent = "Recording…";
}
function stopCapturing() {
  app.capturing = false;
  $("captureBtn").classList.remove("active");
  $("captureBtn").textContent = "Hold to record";
}

const capBtn = $("captureBtn");
capBtn.addEventListener("pointerdown", (e) => { capBtn.setPointerCapture(e.pointerId); startCapturing(); });
capBtn.addEventListener("pointerup", stopCapturing);
capBtn.addEventListener("pointercancel", stopCapturing);

document.addEventListener("keydown", (e) => {
  if (app.view !== "collect" || e.target.matches?.("input[type=text]")) return;
  if (e.code === "Space") { e.preventDefault(); if (!e.repeat) startCapturing(); return; }
  const g = app.gestures.find((x) => x.key === e.key);
  if (g) selectGesture(g.label);
});
document.addEventListener("keyup", (e) => { if (e.code === "Space") stopCapturing(); });
window.addEventListener("blur", stopCapturing);

/* ---------------- train ---------------- */
async function renderTrainView() {
  let s;
  try { s = await loadState(); } catch { $("readiness").innerHTML = serverDown(); return; }
  const short = app.gestures.filter((g) => (s.counts[g.label] ?? 0) < s.minimum);
  const ready = app.gestures.length - short.length;
  const readyTotal = app.gestures.filter((g) => !short.includes(g)).reduce((a, g) => a + (s.counts[g.label] ?? 0), 0);
  const shortList = `<ul>${short.map((g) => `<li>${esc(g.name)}: ${s.counts[g.label] ?? 0} of ${s.minimum}</li>`).join("")}</ul>`;
  $("trainBtn").disabled = ready < 2;
  $("readiness").innerHTML = ready < 2
    ? `<div class="notice warn"><b>Not enough samples yet.</b> Training needs at least two signs with ${s.minimum} samples each; ${s.recommended}+ is better.${shortList}</div>`
    : short.length
      ? `<div class="notice warn"><b>Ready to train ${ready} of ${app.gestures.length} signs.</b> ${readyTotal} samples. These signs will be left out until they have ${s.minimum} samples:${shortList}</div>`
      : `<div class="notice ok"><b>Ready to train.</b> ${readyTotal} samples across ${app.gestures.length} signs.</div>`;

  if (!$("trainResult").dataset.filled) {
    const m = await api("/api/model");
    if (m.available) renderTrainResult(m.metadata, null, true);
  }
}

// The real training takes about a second. The loader stays up for at least
// TRAIN_MIN_MS so people can see that work is happening; the steps it names are
// the ones train.py really performs.
const TRAIN_MIN_MS = 5000;
const TRAIN_STEPS = [
  "Reading your recorded samples",
  "Setting aside a fifth of them for testing",
  "Growing 200 decision trees",
  "Testing on the samples it has not seen",
  "Saving the model",
];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function showTrainLoader() {
  const el = $("trainLoader");
  $("trainSteps").innerHTML = TRAIN_STEPS.map((t) => `<li>${esc(t)}</li>`).join("");
  const items = [...$("trainSteps").children];
  const bar = $("trainBar");
  bar.style.transition = "none"; bar.style.width = "0%";
  el.hidden = false;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    bar.style.transition = `width ${TRAIN_MIN_MS}ms linear`; bar.style.width = "100%";
  }));
  let i = 0;
  const mark = () => items.forEach((li, n) => { li.className = n < i ? "done" : n === i ? "now" : ""; });
  mark();
  const timer = setInterval(() => { if (i < items.length - 1) { i += 1; mark(); } }, TRAIN_MIN_MS / items.length);
  return () => { clearInterval(timer); el.hidden = true; };
}

$("trainBtn").addEventListener("click", async () => {
  const btn = $("trainBtn");
  btn.disabled = true;
  btn.textContent = "Training…";
  $("trainResult").hidden = true;
  const hideLoader = showTrainLoader();
  let html = null, r = null;
  try {
    [r] = await Promise.all([api("/api/train", { method: "POST" }), wait(TRAIN_MIN_MS)]);
    if (!r.ok) html = `<div class="notice bad"><b>Training could not run.</b><ul>${r.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul></div>`;
  } catch {
    html = serverDown();
  }
  hideLoader();
  $("trainResult").hidden = false;
  if (html) $("trainResult").innerHTML = html;
  else renderTrainResult(r.metadata, r.log, false);
  btn.textContent = "Train model";
  btn.disabled = false;
  loadState().catch(() => {});
});

function renderTrainResult(meta, log, previous) {
  const ev = meta.evaluation;
  const labels = meta.labels;
  const max = Math.max(...ev.confusion_matrix.flat(), 1);
  const loso = ev.leave_one_session_out;
  const colorOf = (l) => gestureBy(l)?.color ?? "#888";
  const nameOf = (l) => gestureBy(l)?.name ?? l;

  const perClass = ev.per_class ? `
    <div class="card"><h3>Per gesture</h3>
      <table><thead><tr><th>Gesture</th><th>Precision</th><th>Recall</th><th>F1</th><th>Test samples</th></tr></thead>
      <tbody>${labels.map((l) => { const r = ev.per_class[l]; return `
        <tr><td><span class="dot" style="--c:${colorOf(l)}"></span>${esc(nameOf(l))}</td>
        <td>${r.precision.toFixed(3)}</td><td>${r.recall.toFixed(3)}</td><td>${r["f1-score"].toFixed(3)}</td><td>${r.support}</td></tr>`; }).join("")}
      </tbody></table></div>` : "";

  const cm = `
    <div class="card"><h3>Confusion matrix</h3>
      <div class="cm" style="grid-template-columns: minmax(110px, max-content) repeat(${labels.length}, 1fr)">
        <div></div>${labels.map((l) => `<div class="hdr" title="${esc(nameOf(l))}"><span class="dot" style="--c:${colorOf(l)}"></span></div>`).join("")}
        ${ev.confusion_matrix.map((row, i) => `
          <div class="hdr side"><span><span class="dot" style="--c:${colorOf(labels[i])}"></span>${esc(nameOf(labels[i]))}</span></div>
          ${row.map((v, j) => {
            const a = v / max;
            const bg = i === j ? `rgba(62,155,91,${0.12 + a * 0.75})` : v ? `rgba(194,65,45,${0.15 + a * 0.7})` : "#EEF2F6";
            return `<div style="background:${bg};color:${a > 0.55 ? "#fff" : "inherit"}">${v}</div>`;
          }).join("")}`).join("")}
      </div>
      <p class="axis-note">Rows: the gesture you made. Columns: what the model answered. Green diagonal = correct.</p>
    </div>`;

  const losoBlock = loso ? `
    <div class="card"><h3>Tested on unseen sessions</h3>
      <p class="hint" style="margin-top:0">Each row: trained on all other sessions, tested on this one. This is the more realistic number.</p>
      <table><thead><tr><th>Session</th><th>Samples</th><th>Accuracy</th></tr></thead><tbody>
      ${loso.map((r) => `<tr><td>${esc(r.session)}</td><td>${r.n_test}</td><td>${r.accuracy == null ? esc(r.note) : pct1(r.accuracy)}</td></tr>`).join("")}
      </tbody></table></div>`
    : `<div class="card"><h3>Tested on unseen sessions</h3><p class="hint" style="margin-top:0">Only one recording session so far. Record another session, ideally with a different person, to see how well the model handles people it has never seen.</p></div>`;

  $("trainResult").dataset.filled = "1";
  $("trainResult").innerHTML = `
    <div class="notice ${previous ? "ok" : "ok"}">
      <b>${previous ? "Current model" : "Model trained and saved."}</b>
      Trained ${new Date(meta.trained_at).toLocaleString()} on ${meta.n_samples} samples. Scores below are from ${ev.n_test} held-out samples.
    </div>
    <div class="metrics">
      <div class="metric"><div class="v">${pct1(ev.accuracy)}</div><div class="k">Accuracy</div></div>
      <div class="metric"><div class="v">${pct1(ev.precision_macro)}</div><div class="k">Precision (avg)</div></div>
      <div class="metric"><div class="v">${pct1(ev.recall_macro)}</div><div class="k">Recall (avg)</div></div>
      <div class="metric"><div class="v">${pct1(ev.f1_macro)}</div><div class="k">F1-score (avg)</div></div>
    </div>
    <div class="notice warn">These scores come from a random split of your samples. Samples from one recording session look almost identical, so real-world accuracy is usually lower. Check it on the Recognize tab, and with other people.</div>
    <div class="two-col">${perClass}${cm}</div>
    ${losoBlock}
    ${log ? `<details class="card"><summary>Full training log</summary><pre class="log">${esc(log)}</pre></details>` : ""}`;
}

/* ---------------- dataset ---------------- */
async function renderDataset() {
  let d;
  try { d = await api("/api/dataset"); await loadState(); } catch { $("datasetBody").innerHTML = serverDown(); return; }
  if (!d.available || d.total === 0) {
    $("datasetBody").innerHTML = `${app.clearNotice || ""}<div class="card empty"><h3>No samples yet</h3>
      <p>Go to Collect, pick a gesture and hold Space to record.</p>
      <div class="row-gap" style="justify-content:center">
        <button class="btn btn-primary" onclick="showView('collect')">Start collecting</button>
        ${d.backups ? `<button class="btn btn-quiet" onclick="undoClear()">Undo last clear</button>` : ""}
      </div></div>`;
    app.clearNotice = "";
    return;
  }
  const maxN = Math.max(app.recommended, ...Object.values(d.counts));
  const sessions = Object.entries(d.sessions);
  $("datasetBody").innerHTML = `
    ${app.clearNotice || ""}
    ${d.problems.length
      ? `<div class="notice warn"><b>Not ready to train.</b><ul>${d.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul></div>`
      : app.gestures.some((g) => (d.counts[g.label] ?? 0) < app.minimum)
        ? `<div class="notice warn"><b>Ready to train.</b> Signs with fewer than ${app.minimum} samples will be left out.</div>`
        : `<div class="notice ok"><b>Ready to train.</b> Every sign has at least ${app.minimum} samples.</div>`}
    <div class="card">
      <h3>${d.total} samples</h3>
      ${app.gestures.map((g) => { const n = d.counts[g.label] ?? 0; return `
        <div class="count-row" style="--c:${g.color}">
          <span>${esc(g.name)}</span>
          <span class="bar"><span style="width:${(n / maxN) * 100}%"></span></span>
          <span class="num">${n}</span>
        </div>`; }).join("")}
      <p class="min-line">Minimum to train: ${app.minimum} per gesture. Recommended: ${app.recommended}–200.</p>
    </div>
    <div class="two-col">
      <div class="card"><h3>Sessions</h3>
        <table><thead><tr><th>Session</th>${app.gestures.map((g) => `<th title="${esc(g.name)}"><span class="dot" style="--c:${g.color};margin:0"></span></th>`).join("")}<th>Total</th></tr></thead>
        <tbody>${sessions.map(([s, c]) => `<tr><td>${esc(s)}</td>${app.gestures.map((g) => `<td>${c[g.label] ?? 0}</td>`).join("")}<td>${Object.values(c).reduce((a, b) => a + b, 0)}</td></tr>`).join("")}</tbody></table>
      </div>
      <div class="card"><h3>Invalid records</h3>
        ${d.invalid_count
          ? `<p class="hint" style="margin-top:0">${d.invalid_count} row(s) are skipped during training.</p>
             <table><tbody>${d.invalid.map((r) => `<tr><td>Line ${r.line}</td><td style="text-align:left">${esc(r.reason)}</td></tr>`).join("")}</tbody></table>`
          : `<p class="hint" style="margin-top:0">None. Every row in the file is usable.</p>`}
      </div>
    </div>
    ${clearCardHtml(d)}`;
  app.clearNotice = "";
  wireClearCard(d);
}
$("refreshDataset").addEventListener("click", renderDataset);

/* ---------------- clear dataset ---------------- */
function clearCardHtml(d) {
  const sessions = Object.entries(d.sessions);
  const gestureOpts = app.gestures.filter((g) => d.counts[g.label])
    .map((g) => `<option value="label:${esc(g.label)}">Only ${esc(g.name)} (${d.counts[g.label]})</option>`).join("");
  const sessionOpts = sessions
    .map(([s, c]) => `<option value="session:${esc(s)}">Only session “${esc(s)}” (${Object.values(c).reduce((a, b) => a + b, 0)})</option>`).join("");
  return `
    <div class="card danger-card">
      <h3>Clear data</h3>
      <p class="hint" style="margin-top:0">Remove recorded samples to start again, or to redo one gesture or session.
        A backup copy is saved first, so you can undo.</p>
      <div class="clear-row">
        <select id="clearWhat" class="select select-lg" aria-label="What to clear">
          <option value="all:">All samples (${d.total})</option>
          ${gestureOpts ? `<optgroup label="One gesture">${gestureOpts}</optgroup>` : ""}
          ${sessionOpts ? `<optgroup label="One session">${sessionOpts}</optgroup>` : ""}
        </select>
        <label class="toggle"><input type="checkbox" id="clearModel"> Also delete the trained model</label>
        <button class="btn btn-danger" id="clearBtn">Clear…</button>
        ${d.backups ? `<button class="btn btn-quiet" id="undoBtn">Undo last clear</button>` : ""}
      </div>
    </div>`;
}

function wireClearCard(d) {
  $("clearBtn")?.addEventListener("click", () => {
    const [scope, value] = $("clearWhat").value.split(/:(.*)/s);
    const n = scope === "all" ? d.total
      : scope === "label" ? d.counts[value]
      : Object.values(d.sessions[value] || {}).reduce((a, b) => a + b, 0);
    const what = scope === "all" ? "all samples"
      : scope === "label" ? `all ${gestureBy(value)?.name ?? value} samples`
      : `all samples from session “${value}”`;
    const alsoModel = $("clearModel").checked;
    $("confirmText").textContent =
      `This removes ${what} (${n}) from data/dataset.csv${alsoModel ? " and deletes the trained model" : ""}. ` +
      "A backup is saved first, so you can undo it." +
      (alsoModel ? " Undo brings back the samples only; train again to get a model." : "");
    $("confirmOk").textContent = `Clear ${n} sample${n === 1 ? "" : "s"}`;
    $("confirmOk").onclick = () => doClear(scope, value, alsoModel);
    $("confirmDialog").showModal();
  });
  $("undoBtn")?.addEventListener("click", undoClear);
}

async function doClear(scope, value, deleteModel) {
  $("confirmDialog").close();
  const r = await api("/api/dataset/clear", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scope, value, delete_model: deleteModel }),
  });
  app.clearNotice = r.ok
    ? `<div class="notice ok"><b>Cleared ${r.removed} sample${r.removed === 1 ? "" : "s"}.</b>
         ${r.remaining} left.${r.model_removed ? " The trained model was deleted too." : ""}
         <button class="btn btn-quiet" style="margin-left:10px" onclick="undoClear()">Undo</button></div>`
    : `<div class="notice bad"><b>Nothing was cleared.</b> ${esc(r.message)}</div>`;
  await renderDataset();
  loadState().catch(() => {});
}

async function undoClear() {
  const r = await api("/api/dataset/undo", { method: "POST" });
  app.clearNotice = r.ok
    ? `<div class="notice ok"><b>Restored.</b> The dataset has ${r.total} samples again.</div>`
    : `<div class="notice bad"><b>Could not undo.</b> ${esc(r.message)}</div>`;
  await renderDataset();
  loadState().catch(() => {});
}
window.undoClear = undoClear;

function serverDown() {
  return `<div class="notice bad"><b>Can't reach the SARA server.</b> Start it with <code>python web_app.py</code>, then refresh this page.</div>`;
}

/* ================= SPEAK: speech → sign =================
   Record the microphone, send the clip to the local server (Whisper), then
   play each word as an animated hand sign drawn from your recorded samples. */
const speak = {
  info: null,
  ready: false,
  recorder: null,
  chunks: [],
  recording: false,
  recStart: 0,
  recTimer: null,
  tokens: [],
  playIndex: -1,
  playTimer: null,
  pose: null,          // pose currently drawn (21 x [x, y])
  from: null, to: null, morphStart: 0,
  color: "#C9D2E0",
  samples: null, sampleIdx: 0, sampleStart: 0,
  raf: null,
  mediaStream: null,
};
const MORPH_MS = 380;
const SIGN_MS = 2200;
const REPEAT_GAP_MS = 350;     // short break so a repeated word ("hello hello") visibly signs twice
const LETTER_MS = 550;
const NOSIGN_MS = 1100;
const MAX_RECORD_MS = 15000;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

async function enterSpeakView() {
  startSignAnimation();
  try {
    await loadState();                              // gesture list may have changed (config.py)
    speak.info = await api("/api/speech/info");     // refreshes hand shapes from the dataset
  } catch {
    setSpeechStatus("Can't reach the SARA server. Start it with python web_app.py.");
    return;
  }
  renderSpeakSetup();
  if (speak.info.status.state === "ready") { setMicReady(); return; }
  setMicBusy("Preparing speech model…");
  setSpeechStatus("First time only: downloading the speech model (~480 MB). This can take a few minutes.");
  try {
    const r = await api("/api/speech/load", { method: "POST" });
    if (!r.ok) throw new Error(r.message);
    setSpeechStatus("");
    setMicReady();
  } catch (e) {
    setMicBusy("Speech model unavailable");
    setSpeechStatus(e.message || "Could not load the speech model.");
  }
}

function leaveSpeakView() {
  stopPlayback();
  if (speak.recording) stopRecording(true);
  cancelAnimationFrame(speak.raf);
  speak.raf = null;
}

function renderSpeakSetup() {
  const sel = $("speechLang");
  if (!sel.options.length) {
    sel.innerHTML = Object.entries(speak.info.languages)
      .map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("");
    sel.value = localStorage.getItem("sara.speechLang") || "auto";
    sel.addEventListener("change", () => localStorage.setItem("sara.speechLang", sel.value));
  }
  $("vocabList").innerHTML = speak.info.vocabulary.map((v) => {
    const g = gestureBy(v.label);
    return `<li><b><span class="dot" style="--c:${g?.color ?? "#888"}"></span>${esc(v.output)}</b>
      <span>${v.words.map(esc).join(", ")}</span></li>`;
  }).join("");
  const missing = app.gestures.filter((g) => !speak.info.shapes[g.label]).map((g) => g.name);
  if (missing.length) {
    setSpeechStatus(`No recorded samples for ${missing.join(", ")}, so those signs can't be drawn yet. Record them on the Collect tab.`);
  }
}

function setSpeechStatus(text) {
  $("speechStatus").textContent = text;
  $("speechStatus").hidden = !text;
}
function setMicReady() {
  speak.ready = true;
  const b = $("micBtn");
  b.disabled = false;
  b.classList.remove("busy", "recording");
  $("micLabel").textContent = "Hold to speak";
}
function setMicBusy(text) {
  const b = $("micBtn");
  b.disabled = true;
  b.classList.add("busy");
  b.classList.remove("recording");
  $("micLabel").textContent = text;
}

/* ---- recording ---- */
function pickAudioType() {
  const types = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return types.find((t) => window.MediaRecorder?.isTypeSupported?.(t)) || "";
}

async function startRecording() {
  if (!speak.ready || speak.recording || app.view !== "speak") return;
  if (!window.MediaRecorder) { setSpeechStatus("This browser can't record audio. Use Chrome, Edge or Safari."); return; }
  try {
    if (!speak.mediaStream || !speak.mediaStream.active) {
      speak.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      });
    }
  } catch (err) {
    setSpeechStatus(err.name === "NotAllowedError"
      ? "Microphone access was blocked. Allow it in the address bar (and in System Settings → Privacy & Security → Microphone), then try again."
      : `Could not start the microphone: ${err.message}`);
    return;
  }
  stopPlayback();
  setSpeechStatus("");
  const type = pickAudioType();
  speak.chunks = [];
  speak.recorder = new MediaRecorder(speak.mediaStream, type ? { mimeType: type } : undefined);
  speak.recorder.ondataavailable = (e) => e.data.size && speak.chunks.push(e.data);
  speak.recorder.onstop = onRecordingDone;
  speak.recorder.start();
  speak.recording = true;
  speak.recStart = performance.now();
  $("micBtn").classList.add("recording");
  const tick = () => {
    const s = (performance.now() - speak.recStart) / 1000;
    $("micLabel").textContent = `Listening… ${s.toFixed(1)}s`;
    if (s * 1000 >= MAX_RECORD_MS) stopRecording();
  };
  tick();
  speak.recTimer = setInterval(tick, 100);
}

function stopRecording(discard = false) {
  if (!speak.recording) return;
  speak.recording = false;
  speak.discard = discard;
  clearInterval(speak.recTimer);
  speak.recorder?.state !== "inactive" && speak.recorder.stop();
}

async function onRecordingDone() {
  if (speak.discard) { setMicReady(); return; }
  const ms = performance.now() - speak.recStart;
  const blob = new Blob(speak.chunks, { type: speak.recorder.mimeType || "audio/webm" });
  if (ms < 400 || blob.size < 1000) {
    setMicReady();
    setSpeechStatus("That was too short. Hold the button while you speak.");
    return;
  }
  setMicBusy("Understanding…");
  const form = new FormData();
  form.append("audio", blob, "speech" + (blob.type.includes("mp4") ? ".m4a" : blob.type.includes("ogg") ? ".ogg" : ".webm"));
  form.append("language", $("speechLang").value);
  try {
    const r = await api("/api/speech", { method: "POST", body: form });
    if (r.error) throw new Error(r.error);
    showHeard(r.text, r.language, r.language_probability);
    if (!r.text) setSpeechStatus("No speech was heard. Try again, a little closer to the microphone.");
    playTokens(r.tokens);
  } catch (e) {
    setSpeechStatus(e.message || "Speech recognition failed.");
  }
  setMicReady();
}

function showHeard(text, lang, prob) {
  const names = { en: "English", ml: "Malayalam" };
  $("heardText").innerHTML = text
    ? `${esc(text)}${lang ? `<span class="lang">${esc(names[lang] || lang)}${prob != null ? ` · ${pct(prob)} sure of the language` : ""}</span>` : ""}`
    : '<span class="placeholder">Nothing recognized.</span>';
}

const micBtn = $("micBtn");
micBtn.addEventListener("pointerdown", (e) => { micBtn.setPointerCapture(e.pointerId); startRecording(); });
micBtn.addEventListener("pointerup", () => stopRecording());
micBtn.addEventListener("pointercancel", () => stopRecording());
document.addEventListener("keydown", (e) => {
  if (app.view !== "speak" || e.target.matches?.("input, select, textarea")) return;
  if (e.code === "Space") { e.preventDefault(); if (!e.repeat) startRecording(); }
});
document.addEventListener("keyup", (e) => { if (app.view === "speak" && e.code === "Space") stopRecording(); });
window.addEventListener("blur", () => stopRecording());

$("typeForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("typeText").value.trim();
  if (!text) return;
  const r = await api("/api/text_to_sign", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }),
  });
  showHeard(r.text, null, null);
  playTokens(r.tokens);
});
$("replaySigns").addEventListener("click", () => playTokens(speak.tokens));

/* ---- playback ---- */
function renderStrip() {
  $("signStrip").innerHTML = speak.tokens.map((t, i) => {
    if (t.type === "sign") {
      const g = gestureBy(t.label);
      return `<li><button class="chip" data-i="${i}"><span class="dot" style="--c:${g?.color ?? "#888"}"></span>${esc(t.output)} <small>${esc(t.word)}</small></button></li>`;
    }
    if (t.type === "spell") return `<li><button class="chip" data-i="${i}">${esc(t.word)} <small>spelled</small></button></li>`;
    return `<li><span class="chip none">${esc(t.word)} <small>no sign</small></span></li>`;
  }).join("");
  $("signStrip").querySelectorAll("button.chip").forEach((b) =>
    b.addEventListener("click", () => playTokens(speak.tokens, +b.dataset.i, true)));
}

function playTokens(tokens, start = 0, single = false) {
  stopPlayback();
  speak.tokens = tokens || [];
  renderStrip();
  $("replaySigns").disabled = !speak.tokens.length;
  if (!speak.tokens.length) { showIdle("No words to sign"); return; }
  playStep(start, single);
}

function stopPlayback() {
  clearTimeout(speak.playTimer);
  speak.playIndex = -1;
  document.querySelectorAll(".chip.playing").forEach((c) => c.classList.remove("playing"));
}

function playStep(i, single) {
  document.querySelectorAll(".chip.playing").forEach((c) => c.classList.remove("playing"));
  if (i >= speak.tokens.length) {
    // Finished: keep the last sign on screen until the next sentence.
    const last = speak.playIndex;
    speak.playIndex = -1;
    if (last >= 0) {
      $("signStrip").querySelector(`[data-i="${last}"]`)?.classList.add("playing");
      const lastTok = speak.tokens[last];
      if (lastTok?.type === "sign" && speak.info?.shapes?.[lastTok.label]) {
        const g = gestureBy(lastTok.label);
        $("signNote").textContent = `${g?.name ?? lastTok.label} · you said “${lastTok.word}” · click a word below to see it again`;
      }
    }
    return;
  }
  const prev = speak.tokens[speak.playIndex];
  speak.playIndex = i;
  const t = speak.tokens[i];
  $("signStrip").querySelector(`[data-i="${i}"]`)?.classList.add("playing");
  const next = () => { speak.playTimer = setTimeout(() => playStep(single ? speak.tokens.length : i + 1, single), 0); };

  if (t.type === "sign") {
    const g = gestureBy(t.label);
    const shape = speak.info?.shapes?.[t.label];
    const show = () => {
      setSignCaption(t.output, `${g?.name ?? t.label} · you said “${t.word}”`);
      if (shape) {
        morphTo(shape, g?.color);
      } else {
        morphTo(null);
        showSignEmpty(t.label);
      }
      speak.playTimer = setTimeout(next, SIGN_MS);
    };
    // Same sign twice in a row: lower the hand briefly so it reads as two signs.
    if (prev && prev.type === "sign" && prev.label === t.label && speak.pose) {
      morphTo(null);
      $("signWord").style.opacity = "0.35";
      speak.playTimer = setTimeout(() => { $("signWord").style.opacity = ""; show(); }, REPEAT_GAP_MS);
    } else {
      show();
    }
  } else if (t.type === "spell") {
    morphTo(null);
    let k = 0;
    const letter = () => {
      if (k >= t.letters.length) { next(); return; }
      setSignCaption(t.letters.slice(0, k + 1).join(""), `“${t.word}” has no sign here, so it is spelled (finger-spelling signs are not added yet)`, true);
      k += 1;
      speak.playTimer = setTimeout(letter, LETTER_MS);
    };
    letter();
  } else {
    morphTo(null);
    setSignCaption(t.word, "No sign for this word yet");
    speak.playTimer = setTimeout(next, NOSIGN_MS);
  }
}

// A sign with no recorded samples can't be drawn: say so and offer a shortcut to record it.
function showSignEmpty(label) {
  const g = gestureBy(label);
  const name = g?.name ?? label;
  $("signEmptyText").textContent =
    `There's no hand picture for “${name}” yet, because no samples of it have been recorded. ` +
    `Record it on the Collect tab${g ? ` (key ${g.key})` : ""} and it will appear here.`;
  $("signEmptyBtn").textContent = `Record ${name}`;
  $("signEmptyBtn").onclick = () => { if (g) app.selected = label; showView("collect"); };
  $("signEmpty").hidden = false;
}

function setSignCaption(word, note, letters = false) {
  $("signEmpty").hidden = true;
  const w = $("signWord");
  w.textContent = word;
  w.className = "sign-word" + (letters ? " letters" : "");
  $("signNote").textContent = note || "";
}
function showIdle(text = "Speak or type to see the signs") {
  morphTo(null);
  $("signEmpty").hidden = true;
  $("signWord").textContent = text;
  $("signWord").className = "sign-word idle";
  $("signNote").textContent = "";
  document.querySelectorAll(".chip.playing").forEach((c) => c.classList.remove("playing"));
}

/* ---- hand drawing ---- */

function morphTo(shape, color) {
  const target = shape ? shape.mean : null;
  speak.from = speak.pose;
  speak.to = target;
  speak.samples = shape ? shape.samples : null;
  speak.sampleIdx = 0;
  speak.morphStart = performance.now();
  speak.sampleStart = speak.morphStart + MORPH_MS;
  if (color) speak.color = color;
}

function startSignAnimation() {
  if (speak.raf) return;
  const frame = (now) => {
    drawSign(now);
    speak.raf = requestAnimationFrame(frame);
  };
  speak.raf = requestAnimationFrame(frame);
}

function currentPose(now) {
  if (!speak.to) return null;
  const tMorph = reducedMotion ? 1 : Math.min(1, (now - speak.morphStart) / MORPH_MS);
  let target = speak.to;
  // gentle "alive" movement: drift between real recorded samples of this sign
  if (!reducedMotion && speak.samples?.length > 1 && now > speak.sampleStart) {
    const period = 900;
    const k = (now - speak.sampleStart) / period;
    const i = Math.floor(k) % speak.samples.length;
    const j = (i + 1) % speak.samples.length;
    const blend = lerpPose(speak.samples[i], speak.samples[j], ease(k % 1));
    target = lerpPose(speak.to, blend, 0.35);
  }
  if (!speak.from || tMorph >= 1) return target;
  return lerpPose(speak.from, target, ease(tMorph));
}

function drawSign(now) {
  const c = $("signCanvas");
  const rect = c.getBoundingClientRect();
  if (!rect.width) return;
  const dpr = window.devicePixelRatio || 1;
  if (c.width !== Math.round(rect.width * dpr)) { c.width = Math.round(rect.width * dpr); c.height = Math.round(rect.height * dpr); }
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const pose = currentPose(now);
  speak.pose = pose;
  if (!pose) return;

  // Landmark x is a fraction of the frame WIDTH and y of the frame HEIGHT, so on a
  // wide camera the stored shape is squeezed sideways. Undo that with the camera's
  // aspect ratio (live video if on, else 4:3, what Chrome gives this web app).
  const aspect = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 4 / 3;
  const pts = pose.map(([x, y]) => [x * aspect, y]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const spanX = Math.max(...xs) - Math.min(...xs), spanY = Math.max(...ys) - Math.min(...ys);
  // fit the hand into the area above the caption
  const s = Math.min((c.width * 0.6) / Math.max(spanX, 0.2), (c.height * 0.58) / Math.max(spanY, 0.2));
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const ox = c.width / 2, oy = c.height * 0.4;
  const P = pts.map(([x, y]) => [ox + (x - cx) * s, oy + (y - cy) * s]);

  // soft glow in the sign's colour
  const glow = ctx.createRadialGradient(ox, oy, 0, ox, oy, Math.min(c.width, c.height) * 0.45);
  glow.addColorStop(0, speak.color + "55");
  glow.addColorStop(1, speak.color + "00");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, c.width, c.height);

  drawSolidHand(ctx, P);
}

/* ---------------- session name ---------------- */
const SESSION_KEY = "sara.sessionName";
const sessionInput = $("sessionName");
sessionInput.value = localStorage.getItem(SESSION_KEY) || "";

function updateSessionWarning() {
  const empty = !sessionInput.value.trim();
  $("sessionWarning").hidden = !empty;
  sessionInput.classList.toggle("needs-value", empty);
}
sessionInput.addEventListener("input", () => {
  localStorage.setItem(SESSION_KEY, sessionInput.value.trim());
  updateSessionWarning();
});
updateSessionWarning();

/* ---------------- camera auto-start ---------------- */
// If the browser already has camera permission for this page (e.g. after a
// reload), turn the camera back on without another click.
async function autoStartCamera() {
  try {
    const perm = await navigator.permissions?.query({ name: "camera" });
    if (perm?.state === "granted") await startCamera();
  } catch {
    // Some browsers (older Safari) can't query camera permission: keep the button.
  }
}

/* ---------------- start ---------------- */
// /app#speak (from the landing page) opens that tab directly.
const VIEWS = ["recognize", "speak", "collect", "train", "dataset"];
showView(VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "recognize");
loadState().catch(() => setStatus("Server not reachable", "error"));
autoStartCamera();
