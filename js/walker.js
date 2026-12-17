// "Learning to walk": a drawn quadruped that gets better as you scroll, next to a real
// training curve. Scroll position picks a training step; the reward at that step sets how
// well the robot walks (falls over -> stumbles -> walks).

// Reward vs environment steps, from the barkour_default run (MuJoCo MJX + Brax PPO).
(() => {
const RUN = [
  [0, -5.92], [3538944, -0.99], [7077888, 5.58], [10616832, 13.7], [14155776, 17.42],
  [17694720, 20.15], [21233664, 21.06], [24772608, 22.48], [28311552, 23.24], [31850496, 22.98],
];
const MAX_STEPS = RUN[RUN.length - 1][0];
const R_MIN = -8;
const R_MAX = 26;

const scrub = document.querySelector('[data-scrub="walk"]');
const canvas = scrub.querySelector(".walker");
const stageLabel = scrub.querySelector(".walker__stage");
const svg = scrub.querySelector(".curve");
const ctx = canvas.getContext("2d");

// ---------- Training curve ----------
const plotX = (steps) => 40 + (steps / MAX_STEPS) * 360;
const plotY = (reward) => 220 - ((reward - R_MIN) / (R_MAX - R_MIN)) * 200;

// Smooth the 10 logged points with a Catmull-Rom spline, sampled densely.
const curve = [];
for (let i = 0; i < RUN.length - 1; i++) {
  const p0 = RUN[Math.max(i - 1, 0)];
  const p1 = RUN[i];
  const p2 = RUN[i + 1];
  const p3 = RUN[Math.min(i + 2, RUN.length - 1)];
  for (let k = 0; k < 24; k++) {
    const t = k / 24;
    const t2 = t * t;
    const t3 = t2 * t;
    const blend = (a, b, c, d) =>
      0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
    curve.push([blend(p0[0], p1[0], p2[0], p3[0]), blend(p0[1], p1[1], p2[1], p3[1])]);
  }
}
curve.push(RUN[RUN.length - 1]);

function pathUpTo(count) {
  let d = "";
  for (let i = 0; i < count; i++) {
    const [s, r] = curve[i];
    d += (i === 0 ? "M" : "L") + plotX(s).toFixed(1) + " " + plotY(r).toFixed(1);
  }
  return d;
}
svg.querySelector(".curve__ghost").setAttribute("d", pathUpTo(curve.length));
const line = svg.querySelector(".curve__line");
const cursor = svg.querySelector(".curve__cursor");
const dot = svg.querySelector(".curve__dot");

// ---------- Scroll -> training progress ----------
let progress = 0;
let skill = 0;

function readScroll() {
  const box = scrub.getBoundingClientRect();
  const travel = box.height - window.innerHeight;
  let p = 0;
  if (travel > 0) {
    p = -box.top / travel;
  }
  progress = Math.min(Math.max(p, 0), 1);

  const index = Math.round(progress * (curve.length - 1));
  const [steps, reward] = curve[index];
  skill = Math.min(Math.max((reward - R_MIN) / (R_MAX - R_MIN), 0), 1);
  // Stretch so the end of training reads as a clean walk.
  skill = Math.min(skill / 0.9, 1);

  line.setAttribute("d", pathUpTo(index + 1));
  cursor.setAttribute("x1", plotX(steps));
  cursor.setAttribute("x2", plotX(steps));
  dot.setAttribute("cx", plotX(steps));
  dot.setAttribute("cy", plotY(reward));

  let stage = "walks";
  if (skill < 0.3) {
    stage = "falls over";
  } else if (skill < 0.62) {
    stage = "stumbles";
  }
  stageLabel.textContent = "Step " + (steps / 1e6).toFixed(1) + "M \u00b7 " + stage;
}
window.addEventListener("scroll", readScroll, { passive: true });
window.addEventListener("resize", readScroll);
readScroll();

// ---------- The robot ----------
const W = 640;
const H = 360;
const GROUND = 300;
const BODY_LEN = 170;
const BODY_H = 30;
const THIGH = 60;
const SHIN = 62;
const LEG_HIPS = [-70, 70]; // rear, front (x offset from body centre)

function fitCanvas() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = W * ratio;
  canvas.height = H * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
}
fitCanvas();

// Each leg keeps its own phase; a good walker keeps them locked in a trot.
const legs = [
  { hip: 0, near: true, offset: 0 },
  { hip: 1, near: true, offset: Math.PI },
  { hip: 0, near: false, offset: Math.PI },
  { hip: 1, near: false, offset: 0 },
].map((leg) => ({ ...leg, drift: Math.random() * 6 }));

let clock = 0;
let gait = 0;
let groundShift = 0;

function noise(t, seed) {
  return Math.sin(t * 2.3 + seed) * 0.5 + Math.sin(t * 5.1 + seed * 1.7) * 0.3 + Math.sin(t * 11.7 + seed * 2.9) * 0.2;
}

function solveKnee(hx, hy, fx, fy) {
  const dx = fx - hx;
  const dy = fy - hy;
  const reach = Math.min(Math.hypot(dx, dy), THIGH + SHIN - 0.5);
  const toFoot = Math.atan2(dy, dx);
  const bend = Math.acos((THIGH * THIGH + reach * reach - SHIN * SHIN) / (2 * THIGH * reach));
  // Knees point backwards, like a Go1.
  return [hx + THIGH * Math.cos(toFoot + bend), hy + THIGH * Math.sin(toFoot + bend)];
}

function drawGround() {
  ctx.strokeStyle = "rgba(237,237,237,0.35)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, GROUND);
  ctx.lineTo(W, GROUND);
  ctx.stroke();
  ctx.strokeStyle = "rgba(237,237,237,0.16)";
  for (let x = -groundShift % 40; x < W; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, GROUND + 6);
    ctx.lineTo(x - 10, GROUND + 18);
    ctx.stroke();
  }
}

function drawRobot(t) {
  const wobble = 1 - skill;
  const pitch = noise(t, 1) * 0.22 * wobble;
  const bodyX = W / 2 + noise(t, 4) * 10 * wobble;
  const bodyY = GROUND - 118 + noise(t, 7) * 12 * wobble + 10 * wobble;
  const stride = 14 + 30 * skill;
  const lift = 6 + 18 * skill;

  ctx.save();
  ctx.translate(bodyX, bodyY);
  ctx.rotate(pitch);

  const hipY = BODY_H / 2;
  // Far legs first, so the near ones draw on top.
  for (const leg of [...legs].sort((a, b) => Number(a.near) - Number(b.near))) {
    // A poor walker's legs drift out of step with each other.
    const phase = gait + leg.offset + leg.drift * wobble * 1.3 + noise(t, leg.drift) * 1.6 * wobble;
    const hx = LEG_HIPS[leg.hip];
    // Feet are placed in world space, then brought into the tilted body frame.
    const footWorldX = bodyX + hx + Math.sin(phase) * stride;
    const footWorldY = GROUND - Math.max(0, Math.cos(phase)) * lift;
    const cos = Math.cos(-pitch);
    const sin = Math.sin(-pitch);
    const rx = footWorldX - bodyX;
    const ry = footWorldY - bodyY;
    const fx = rx * cos - ry * sin;
    const fy = rx * sin + ry * cos;
    const [kx, ky] = solveKnee(hx, hipY, fx, fy);

    ctx.strokeStyle = leg.near ? "#ededed" : "rgba(237,237,237,0.35)";
    ctx.lineWidth = leg.near ? 5 : 4;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(hx, hipY);
    ctx.lineTo(kx, ky);
    ctx.lineTo(fx, fy);
    ctx.stroke();
    if (leg.near) {
      ctx.fillStyle = "#0a0a0a";
      ctx.beginPath();
      ctx.arc(kx, ky, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // Body and head.
  ctx.fillStyle = "#151515";
  ctx.strokeStyle = "#ededed";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(-BODY_LEN / 2, -BODY_H / 2, BODY_LEN, BODY_H, 6);
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.roundRect(BODY_LEN / 2 - 4, -BODY_H / 2 - 4, 26, BODY_H - 6, 5);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "rgba(237,237,237,0.4)";
  ctx.fillRect(-BODY_LEN / 2 + 18, -3, 40, 2);
  ctx.restore();
}

// A clumsy early policy falls over every few seconds: walk, tip forward, lie still, reset.
function fallAngle(t) {
  if (skill >= 0.3) {
    return 0;
  }
  const cycle = 3.2;
  const local = t % cycle;
  if (local < 1.3) {
    return 0;
  }
  if (local < 1.9) {
    const k = (local - 1.3) / 0.6;
    return 1.25 * k * k;
  }
  if (local < 2.9) {
    return 1.25;
  }
  return 1.25 * (1 - (local - 2.9) / 0.3);
}

let last = performance.now();
let running = false;

function frame(now) {
  if (!running) {
    return;
  }
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  clock += dt;

  const angle = fallAngle(clock);
  const walking = angle === 0;
  if (walking) {
    gait += dt * (4 + 9 * skill);
    groundShift += dt * 110 * skill;
  }

  ctx.clearRect(0, 0, W, H);
  drawGround();
  ctx.save();
  // Tip over the front feet.
  const pivotX = W / 2 + 100;
  ctx.translate(pivotX, GROUND);
  ctx.rotate(angle);
  ctx.translate(-pivotX, -GROUND);
  drawRobot(clock);
  ctx.restore();

  requestAnimationFrame(frame);
}

// Only animate while the robot is on screen.
new IntersectionObserver(([entry]) => {
  running = entry.isIntersecting;
  if (running) {
    last = performance.now();
    requestAnimationFrame(frame);
  }
}).observe(canvas);

if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
  skill = 1;
  drawGround();
  drawRobot(0);
}
})();
