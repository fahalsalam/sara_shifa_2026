/* SARA hand drawing, shared by the app (app.js) and the landing page (landing.js).
   Draws a solid illustrated hand from 21 MediaPipe landmark points. */

function lerpPose(a, b, t) { return a.map((p, i) => [p[0] + (b[i][0] - p[0]) * t, p[1] + (b[i][1] - p[1]) * t]); }
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

/* ---- solid illustrated hand ----
   Built only from the 21 landmark points: a rounded palm (convex hull of the
   wrist and knuckles) plus tapered, rounded finger segments, an outline and nails.
   Draw order: whole-hand outline → palm → fingers (pinky first, thumb last). */
const SKIN = { fill: "#D9A07A", shade: "#C48862", line: "#6E3F2A", nail: "#F3D9C6" };

function convexHull(points) {
  const p = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const q of p) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), q) <= 0) lower.pop(); lower.push(q); }
  for (const q of p.slice().reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), q) <= 0) upper.pop(); upper.push(q); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function drawSolidHand(ctx, P) {
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  // Palm width as seen by the camera shrinks when the hand turns sideways; keep a
  // floor based on palm length (which doesn't shrink) so fingers stay hand-sized.
  const palmW = Math.max(dist(P[5], P[17]), dist(P[0], P[9]) * 0.8, 1);

  // Wrist: widen landmark 0 sideways (perpendicular to wrist → middle knuckle).
  const dx = P[9][0] - P[0][0], dy = P[9][1] - P[0][1], len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len, ny = dx / len, half = palmW * 0.42;
  const wristA = [P[0][0] + nx * half, P[0][1] + ny * half];
  const wristB = [P[0][0] - nx * half, P[0][1] - ny * half];
  const palm = convexHull([wristA, wristB, P[1], P[5], P[9], P[13], P[17]]);
  const palmRound = palmW * 0.22;            // rounds the palm corners

  // finger base widths, relative to palm width
  const widths = { thumb: 0.30, index: 0.25, middle: 0.26, ring: 0.24, pinky: 0.20 };
  const fingers = [
    { name: "pinky", pts: [17, 18, 19, 20] },
    { name: "ring", pts: [13, 14, 15, 16] },
    { name: "middle", pts: [9, 10, 11, 12] },
    { name: "index", pts: [5, 6, 7, 8] },
    { name: "thumb", pts: [1, 2, 3, 4] },
  ];
  const segWidth = (f, k) => palmW * widths[f.name] * (1 - 0.09 * k);   // taper towards the tip
  const outline = Math.max(2, palmW * 0.035);

  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const palmPath = () => {
    ctx.beginPath();
    palm.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q)));
    ctx.closePath();
  };
  const strokeFinger = (f, extra, color, alpha = 1) => {
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    for (let k = 0; k < f.pts.length - 1; k++) {
      ctx.lineWidth = segWidth(f, k) + extra;
      ctx.beginPath();
      ctx.moveTo(...P[f.pts[k]]);
      ctx.lineTo(...P[f.pts[k + 1]]);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  };

  // 1. soft shadow + crisp outline of the whole hand silhouette
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.35)";
  ctx.shadowBlur = palmW * 0.25;
  ctx.shadowOffsetY = palmW * 0.06;
  ctx.fillStyle = SKIN.line; ctx.strokeStyle = SKIN.line; ctx.lineWidth = palmRound + outline * 2;
  palmPath(); ctx.fill(); ctx.stroke();
  ctx.restore();
  fingers.forEach((f) => strokeFinger(f, outline * 2, SKIN.line));

  // 2. palm fill, with a gentle shade towards the wrist
  const grad = ctx.createLinearGradient(P[9][0], P[9][1], P[0][0], P[0][1]);
  grad.addColorStop(0, SKIN.fill);
  grad.addColorStop(1, SKIN.shade);
  ctx.fillStyle = grad; ctx.strokeStyle = grad; ctx.lineWidth = palmRound;
  palmPath(); ctx.fill(); ctx.stroke();

  // 3. fingers: a soft edge line (so curled fingers read over the palm), then skin
  fingers.forEach((f) => {
    strokeFinger(f, outline * 1.6, SKIN.line, 0.55);
    strokeFinger(f, 0, SKIN.fill);
    // knuckle creases at the two middle joints
    ctx.strokeStyle = SKIN.shade; ctx.lineWidth = Math.max(1, outline * 0.7);
    [1, 2].forEach((k) => {
      const a = P[f.pts[k - 1]], b = P[f.pts[k]], c = P[f.pts[k + 1]];
      const ux = c[0] - a[0], uy = c[1] - a[1], ul = Math.hypot(ux, uy) || 1;
      const px = -uy / ul, py = ux / ul, r = segWidth(f, k) * 0.28;
      ctx.beginPath();
      ctx.moveTo(b[0] + px * r, b[1] + py * r);
      ctx.lineTo(b[0] - px * r, b[1] - py * r);
      ctx.stroke();
    });
    // fingernail near the tip
    const tip = P[f.pts[3]], prev = P[f.pts[2]];
    const ang = Math.atan2(tip[1] - prev[1], tip[0] - prev[0]);
    const nw = segWidth(f, 3) * 0.55, nl = segWidth(f, 3) * 0.62;
    ctx.save();
    ctx.translate(tip[0] - Math.cos(ang) * nl * 0.25, tip[1] - Math.sin(ang) * nl * 0.25);
    ctx.rotate(ang);
    ctx.fillStyle = SKIN.nail;
    ctx.beginPath();
    ctx.ellipse(0, 0, nl / 2, nw / 2, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  });
}
