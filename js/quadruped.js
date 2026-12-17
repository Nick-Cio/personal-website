// Quadruped project: two scroll-driven scenes drawn on canvas.
//  1. "Learning to walk": a small neural network drives a robot. Early on the robot collapses;
//     each collapse sends a reward signal back and the network's weights visibly update.
//     Scrolling moves training forward, so the falls get rarer until it walks.
//  2. "Learning to climb": the same walker (now frozen) plus a small residual network. As the
//     robot nears a block, the residual network lights up and helps it step onto the block.

(() => {
  const W = 1200;
  const H = 560;
  const INK = "237,237,237";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- shared helpers ----------
  const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => t * t * (3 - 2 * t);

  function tintOf(el) {
    const raw = getComputedStyle(el).getPropertyValue("--tint").trim();
    if (raw) {
      return raw;
    }
    return "150,172,196";
  }

  function setupCanvas(canvas) {
    const ctx = canvas.getContext("2d");
    const ratio = window.devicePixelRatio || 1;
    canvas.width = W * ratio;
    canvas.height = H * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return ctx;
  }

  // How far through a pinned scroll section we are, 0..1.
  function scrollProgress(section) {
    const box = section.getBoundingClientRect();
    const travel = box.height - window.innerHeight;
    if (travel <= 0) {
      return 0;
    }
    return clamp(-box.top / travel, 0, 1);
  }

  function noise(t, seed) {
    return Math.sin(t * 2.3 + seed) * 0.5 + Math.sin(t * 5.1 + seed * 1.7) * 0.3 + Math.sin(t * 11.7 + seed * 2.9) * 0.2;
  }

  // ---------- neural network drawing ----------
  // A network is a list of layers; each layer is a list of {x, y} nodes. weights[g][i][j]
  // joins node i of layer g to node j of layer g+1.
  function makeNet(sizes, x0, x1, cy, gap, radius) {
    const layers = sizes.map((n, l) => {
      const x = lerp(x0, x1, l / (sizes.length - 1));
      return Array.from({ length: n }, (_, i) => ({ x, y: cy + (i - (n - 1) / 2) * gap }));
    });
    const weights = [];
    const flash = [];
    for (let g = 0; g < sizes.length - 1; g++) {
      weights.push(Array.from({ length: sizes[g] }, () => Array.from({ length: sizes[g + 1] }, () => Math.random() * 2 - 1)));
      flash.push(0);
    }
    return { layers, weights, flash, radius };
  }

  // glow: 0..1 how "lit" the network is; colour: rgb string for highlights.
  function drawNet(ctx, net, t, opts) {
    const { glow = 1, colour = INK, forward = true, frozen = false } = opts;
    const { layers, weights, flash, radius } = net;

    for (let g = 0; g < weights.length; g++) {
      for (let i = 0; i < layers[g].length; i++) {
        for (let j = 0; j < layers[g + 1].length; j++) {
          const a = layers[g][i];
          const b = layers[g + 1][j];
          const w = weights[g][i][j];
          const base = (0.08 + 0.32 * Math.abs(w)) * (0.35 + 0.65 * glow);
          ctx.strokeStyle = `rgba(${INK},${base})`;
          ctx.lineWidth = 0.6 + 1.8 * Math.abs(w);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
          // A weight update washes over this layer of connections.
          if (flash[g] > 0.01) {
            ctx.strokeStyle = `rgba(${colour},${flash[g] * (0.35 + 0.65 * Math.abs(w))})`;
            ctx.lineWidth = 1 + 2.4 * Math.abs(w);
            ctx.stroke();
          }
          // Signals travelling forward through the network.
          if (forward && glow > 0.05) {
            const k = (t * 0.9 + (i * 0.37 + j * 0.21 + g * 0.5)) % 1;
            ctx.fillStyle = `rgba(${frozen ? INK : colour},${0.55 * glow})`;
            ctx.beginPath();
            ctx.arc(lerp(a.x, b.x, k), lerp(a.y, b.y, k), 1.6, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }
    for (let l = 0; l < layers.length; l++) {
      for (let i = 0; i < layers[l].length; i++) {
        const node = layers[l][i];
        const pulse = forward ? 0.5 + 0.5 * Math.sin(t * 5 - l * 1.1 + i) : 0;
        ctx.fillStyle = "#0c0c0c";
        ctx.strokeStyle = `rgba(${INK},${0.5 + 0.4 * glow})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = `rgba(${colour},${glow * (0.25 + 0.55 * pulse)})`;
        ctx.beginPath();
        ctx.arc(node.x, node.y, radius * 0.55, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function label(ctx, text, x, y, alpha = 0.55, align = "left") {
    ctx.font = '12px "Space Mono", monospace';
    ctx.textAlign = align;
    ctx.fillStyle = `rgba(${INK},${alpha})`;
    ctx.fillText(text.toUpperCase(), x, y);
  }

  // A curved dashed wire with dashes moving along it.
  function wire(ctx, from, to, t, alpha, colour = INK, bend = 0) {
    ctx.save();
    ctx.setLineDash([5, 7]);
    ctx.lineDashOffset = -t * 30;
    ctx.strokeStyle = `rgba(${colour},${alpha})`;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(from[0], from[1]);
    const mx = (from[0] + to[0]) / 2;
    ctx.bezierCurveTo(mx, from[1] + bend, mx, to[1] + bend, to[0], to[1]);
    ctx.stroke();
    ctx.restore();
  }

  // ---------- robot drawing ----------
  const BODY_LEN = 170;
  const BODY_H = 30;
  const THIGH = 60;
  const SHIN = 62;
  const HIP_X = 70;

  // pose: cx, cy (body centre), pitch, feet: [{side:-1|1, near, x, y}] in screen coordinates.
  function drawRobot(ctx, pose) {
    const { cx, cy, pitch, feet } = pose;
    const cos = Math.cos(pitch);
    const sin = Math.sin(pitch);
    const toScreen = (x, y) => [cx + x * cos - y * sin, cy + x * sin + y * cos];

    const ordered = [...feet].sort((a, b) => Number(a.near) - Number(b.near));
    for (const foot of ordered) {
      const [hx, hy] = toScreen(foot.side * HIP_X, BODY_H / 2);
      const dx = foot.x - hx;
      const dy = foot.y - hy;
      const reach = clamp(Math.hypot(dx, dy), 20, THIGH + SHIN - 0.5);
      const toFoot = Math.atan2(dy, dx);
      const bend = Math.acos(clamp((THIGH * THIGH + reach * reach - SHIN * SHIN) / (2 * THIGH * reach), -1, 1));
      // Knees point backwards, like a Go1.
      const kx = hx + THIGH * Math.cos(toFoot + bend);
      const ky = hy + THIGH * Math.sin(toFoot + bend);
      const fx = hx + reach * Math.cos(toFoot);
      const fy = hy + reach * Math.sin(toFoot);

      ctx.strokeStyle = foot.near ? `rgb(${INK})` : `rgba(${INK},0.32)`;
      ctx.lineWidth = foot.near ? 5 : 4;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(hx, hy);
      ctx.lineTo(kx, ky);
      ctx.lineTo(fx, fy);
      ctx.stroke();
      if (foot.near) {
        ctx.fillStyle = "#0a0a0a";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(kx, ky, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(pitch);
    ctx.fillStyle = "#151515";
    ctx.strokeStyle = `rgb(${INK})`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(-BODY_LEN / 2, -BODY_H / 2, BODY_LEN, BODY_H, 6);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.roundRect(BODY_LEN / 2 - 4, -BODY_H / 2 - 4, 26, BODY_H - 6, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = `rgba(${INK},0.4)`;
    ctx.fillRect(-BODY_LEN / 2 + 18, -3, 40, 2);
    ctx.restore();
  }

  // Four legs in a trot: diagonal pairs move together.
  const LEGS = [
    { side: -1, near: true, offset: 0, seed: 1.3 },
    { side: 1, near: true, offset: Math.PI, seed: 4.1 },
    { side: -1, near: false, offset: Math.PI, seed: 2.7 },
    { side: 1, near: false, offset: 0, seed: 5.9 },
  ];

  // ======================= Scene 1: learning to walk =======================
  function sceneWalk(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);

    // Real training curve: reward vs steps from one of my walking runs (MJX + Brax PPO).
    const RUN = [
      [0, -5.92], [3.54, -0.99], [7.08, 5.58], [10.62, 13.7], [14.16, 17.42],
      [17.69, 20.15], [21.23, 21.06], [24.77, 22.48], [28.31, 23.24], [31.85, 22.98],
    ];
    const rewardAt = (s) => {
      for (let i = 0; i < RUN.length - 1; i++) {
        if (s <= RUN[i + 1][0]) {
          const k = (s - RUN[i][0]) / (RUN[i + 1][0] - RUN[i][0]);
          return lerp(RUN[i][1], RUN[i + 1][1], smooth(k));
        }
      }
      return RUN[RUN.length - 1][1];
    };

    const net = makeNet([2, 3, 3, 3, 2], 90, 470, 200, 64, 12);
    const GROUND = 430;
    const STAND = 118;
    const CX = 850;

    let progress = 0;
    let skill = 0;
    let clock = 0;
    let gait = 0;
    let groundShift = 0;
    // Episode state: walk -> collapse -> learn -> stand -> walk ...
    let state = "walk";
    let stateTime = 0;
    let walkFor = 1.2;
    let collapse = 0;
    let learnedLayers = new Set();

    function nextWalkLength() {
      return lerp(0.9, 5.5, clamp(skill / 0.8, 0, 1)) * (0.8 + Math.random() * 0.4);
    }

    function update(dt) {
      progress = scrollProgress(section);
      const steps = progress * 31.85;
      skill = clamp((rewardAt(steps) + 6) / 29, 0, 1);
      clock += dt;
      stateTime += dt;
      for (let g = 0; g < net.flash.length; g++) {
        net.flash[g] = Math.max(0, net.flash[g] - dt * 1.6);
      }

      if (state === "walk") {
        gait += dt * (5 + 7 * skill);
        groundShift += dt * 120 * (0.3 + 0.7 * skill);
        // A good enough walker stops falling.
        if (skill < 0.82 && stateTime > walkFor) {
          state = "collapse";
          stateTime = 0;
        }
        // Even while walking well, small updates keep happening.
        if (skill >= 0.82 && stateTime > 2.4) {
          stateTime = 0;
          for (let g = 0; g < net.flash.length; g++) {
            net.flash[g] = Math.max(net.flash[g], 0.35);
          }
        }
      } else if (state === "collapse") {
        collapse = smooth(clamp(stateTime / 0.55, 0, 1));
        if (stateTime > 0.55) {
          state = "learn";
          stateTime = 0;
          learnedLayers = new Set();
        }
      } else if (state === "learn") {
        // Reward travels back (0 -> 0.3 s), then the update sweeps right to left.
        const sweep = (stateTime - 0.3) / 0.9;
        const groups = net.weights.length;
        for (let g = groups - 1; g >= 0; g--) {
          const reached = sweep * groups >= groups - 1 - g;
          if (reached && !learnedLayers.has(g)) {
            learnedLayers.add(g);
            net.flash[g] = 1;
            const rate = 0.55 * (1 - skill) + 0.1;
            for (const row of net.weights[g]) {
              for (let j = 0; j < row.length; j++) {
                row[j] = clamp(row[j] + (Math.random() * 2 - 1) * rate, -1, 1);
              }
            }
          }
        }
        if (stateTime > 1.35) {
          state = "stand";
          stateTime = 0;
        }
      } else if (state === "stand") {
        collapse = 1 - smooth(clamp(stateTime / 0.45, 0, 1));
        if (stateTime > 0.45) {
          collapse = 0;
          state = "walk";
          stateTime = 0;
          walkFor = nextWalkLength();
        }
      }
    }

    function robotPose() {
      const wobble = 1 - skill;
      let cy = GROUND - STAND + noise(clock, 7) * 10 * wobble + 6 * wobble;
      let pitch = noise(clock, 1) * 0.16 * wobble;
      const stride = 12 + 30 * skill;
      const lift = 6 + 18 * skill;

      // Collapsing: the body sinks, the legs fold and splay out.
      cy = lerp(cy, GROUND - 52, collapse);
      pitch = lerp(pitch, 0.07 * Math.sign(noise(3, 2)), collapse);

      const feet = LEGS.map((leg) => {
        const phase = gait + leg.offset + noise(clock * 0.7, leg.seed) * 2.2 * wobble;
        let x = CX + leg.side * HIP_X + Math.sin(phase) * stride;
        let y = GROUND - Math.max(0, Math.cos(phase)) * lift;
        x = lerp(x, CX + leg.side * (HIP_X + 28), collapse);
        y = lerp(y, GROUND, collapse);
        return { side: leg.side, near: leg.near, x, y };
      });
      return { cx: CX, cy, pitch, feet };
    }

    function drawGround() {
      ctx.strokeStyle = `rgba(${INK},0.35)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(620, GROUND);
      ctx.lineTo(W - 20, GROUND);
      ctx.stroke();
      ctx.strokeStyle = `rgba(${INK},0.14)`;
      for (let x = 640 - (groundShift % 40); x < W - 20; x += 40) {
        if (x < 630) {
          continue;
        }
        ctx.beginPath();
        ctx.moveTo(x, GROUND + 6);
        ctx.lineTo(x - 10, GROUND + 18);
        ctx.stroke();
      }
    }

    function drawCurve() {
      const x0 = 90;
      const x1 = 470;
      const y0 = 520;
      const y1 = 410;
      const px = (s) => lerp(x0, x1, s / 31.85);
      const py = (r) => lerp(y0, y1, (r + 8) / 34);
      ctx.strokeStyle = `rgba(${INK},0.25)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y1 - 6);
      ctx.lineTo(x0, y0);
      ctx.lineTo(x1, y0);
      ctx.stroke();
      const draw = (upTo, alpha, width) => {
        ctx.strokeStyle = `rgba(${INK},${alpha})`;
        ctx.lineWidth = width;
        ctx.beginPath();
        for (let k = 0; k <= 120; k++) {
          const s = (k / 120) * upTo;
          const fn = k === 0 ? "moveTo" : "lineTo";
          ctx[fn](px(s), py(rewardAt(s)));
        }
        ctx.stroke();
      };
      draw(31.85, 0.1, 1.5);
      const now = progress * 31.85;
      draw(now, 0.9, 2);
      ctx.fillStyle = `rgb(${tint})`;
      ctx.beginPath();
      ctx.arc(px(now), py(rewardAt(now)), 4.5, 0, Math.PI * 2);
      ctx.fill();
      label(ctx, "reward", x0, y1 - 14, 0.45);
    }

    function render() {
      ctx.clearRect(0, 0, W, H);
      const outputs = net.layers[net.layers.length - 1];
      const pose = robotPose();

      // Action: network -> robot.
      const walking = state === "walk";
      wire(ctx, [outputs[0].x + 14, (outputs[0].y + outputs[1].y) / 2], [pose.cx - 60, pose.cy - 10], clock, walking ? 0.5 : 0.15, INK, -30);
      label(ctx, "action", 560, 150, 0.4);

      // Reward: robot -> network, shown when it falls.
      if (state === "learn") {
        const k = clamp(stateTime / 0.3, 0, 1);
        const from = [pose.cx - 40, GROUND - 8];
        const to = [outputs[1].x + 14, outputs[1].y + 10];
        wire(ctx, from, to, -clock, 0.7, tint, 60);
        const x = lerp(from[0], to[0], k);
        const y = lerp(from[1], to[1], k) + Math.sin(k * Math.PI) * 45;
        ctx.fillStyle = `rgb(${tint})`;
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, Math.PI * 2);
        ctx.fill();
        label(ctx, "fell \u2192 update weights", 560, 330, 0.75);
      }

      drawNet(ctx, net, clock, { glow: 1, colour: tint, forward: walking });
      label(ctx, "policy network", 90, 80, 0.5);
      drawCurve();
      drawGround();
      drawRobot(ctx, pose);
    }

    return { update, render, canvas };
  }

  // ======================= Scene 2: learning to climb =======================
  function sceneClimb(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);

    const walker = makeNet([2, 3, 3, 3, 2], 90, 430, 160, 52, 11);
    const residual = makeNet([2, 3, 2], 180, 340, 410, 40, 9);
    const PLUS = { x: 520, y: 260 };
    const GROUND = 450;
    const STAND = 118;
    const CX = 780;
    const LEDGE_X = 0; // world x of the block's face
    const LEDGE_H = 46;
    const START = -560;
    const END = 260;

    let X = START;
    let clock = 0;
    let gate = 0;

    const terrain = (x) => (x >= LEDGE_X ? LEDGE_H : 0);
    // Hips rise smoothly as they pass over the edge.
    const hipLift = (x) => LEDGE_H * smooth(clamp((x - LEDGE_X + 20) / 70, 0, 1));
    const screenX = (worldX) => CX + (worldX - X);

    function update(dt) {
      clock += dt;
      const target = lerp(START, END, scrollProgress(section));
      X += (target - X) * Math.min(1, dt * 5);

      // The residual switches on as the front of the robot nears the block,
      // and fades once the robot is up.
      const toLedge = LEDGE_X - (X + HIP_X);
      const on = clamp(1 - (toLedge - 30) / 220, 0, 1);
      const off = clamp(1 - (X - HIP_X - (LEDGE_X + 50)) / 140, 0, 1);
      gate = smooth(Math.min(on, off));
    }

    function robotPose() {
      const rearY = GROUND - STAND - hipLift(X - HIP_X);
      const frontY = GROUND - STAND - hipLift(X + HIP_X);
      const cy = (rearY + frontY) / 2;
      const pitch = Math.atan2(frontY - rearY, 2 * HIP_X);
      const stride = 34;
      const feet = LEGS.map((leg) => {
        const phase = (X / 95) * Math.PI * 2 + leg.offset;
        const worldX = X + leg.side * HIP_X + Math.sin(phase) * stride;
        const lift = (16 + 26 * gate) * Math.max(0, Math.cos(phase));
        const y = GROUND - terrain(worldX) - lift;
        return { side: leg.side, near: leg.near, x: screenX(worldX), y };
      });
      return { cx: CX, cy, pitch, feet };
    }

    function drawTerrain() {
      const face = screenX(LEDGE_X);
      ctx.strokeStyle = `rgba(${INK},0.4)`;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(600, GROUND);
      ctx.lineTo(Math.max(600, face), GROUND);
      if (face < W - 20) {
        ctx.lineTo(face, GROUND - LEDGE_H);
        ctx.lineTo(W - 20, GROUND - LEDGE_H);
      }
      ctx.stroke();
      if (face < W - 20) {
        ctx.fillStyle = `rgba(${INK},0.05)`;
        ctx.fillRect(face, GROUND - LEDGE_H, W - 20 - face, LEDGE_H);
        ctx.strokeStyle = `rgba(${INK},0.12)`;
        for (let x = face + 10; x < W - 20; x += 14) {
          ctx.beginPath();
          ctx.moveTo(x, GROUND);
          ctx.lineTo(x + 10, GROUND - LEDGE_H);
          ctx.stroke();
        }
      }
      ctx.strokeStyle = `rgba(${INK},0.14)`;
      ctx.lineWidth = 1;
      for (let wx = Math.ceil((X - 300) / 40) * 40; wx < X + 500; wx += 40) {
        const sx = screenX(wx);
        if (sx < 610 || sx > W - 30) {
          continue;
        }
        const gy = GROUND - terrain(wx);
        ctx.beginPath();
        ctx.moveTo(sx, gy + 6);
        ctx.lineTo(sx - 10, gy + 18);
        ctx.stroke();
      }
    }

    // The height scan: rays from the robot's head down to the terrain ahead.
    function drawScan(pose) {
      const headX = pose.cx + Math.cos(pose.pitch) * (BODY_LEN / 2 + 10);
      const headY = pose.cy + Math.sin(pose.pitch) * (BODY_LEN / 2 + 10) - 6;
      ctx.save();
      ctx.setLineDash([2, 5]);
      for (let k = 0; k < 6; k++) {
        const wx = X + 110 + k * 26;
        const tx = screenX(wx);
        const ty = GROUND - terrain(wx);
        ctx.strokeStyle = `rgba(${tint},${0.15 + 0.55 * gate})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(headX, headY);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        ctx.fillStyle = `rgba(${tint},${0.3 + 0.6 * gate})`;
        ctx.fillRect(tx - 2, ty - 2, 4, 4);
      }
      ctx.restore();
      return [headX, headY];
    }

    function render() {
      ctx.clearRect(0, 0, W, H);
      const pose = robotPose();

      // Walker outputs and residual outputs meet at a "+" before reaching the robot.
      const wOut = walker.layers[walker.layers.length - 1];
      const rOut = residual.layers[residual.layers.length - 1];
      const rIn = residual.layers[0];
      for (const node of wOut) {
        wire(ctx, [node.x + 12, node.y], [PLUS.x - 16, PLUS.y], clock, 0.35);
      }
      for (const node of rOut) {
        wire(ctx, [node.x + 10, node.y], [PLUS.x - 16, PLUS.y], clock, 0.1 + 0.7 * gate, tint);
      }
      wire(ctx, [PLUS.x + 16, PLUS.y], [pose.cx - 60, pose.cy - 8], clock, 0.5, INK, -20);

      // Height scan feeds the residual network.
      const head = drawScan(pose);
      wire(ctx, [head[0] - 10, GROUND + 40], [rIn[1].x - 16, rIn[1].y + 20], -clock, 0.1 + 0.6 * gate, tint, 70);
      label(ctx, "height scan", 600, 520, 0.3 + 0.5 * gate);

      drawNet(ctx, walker, clock, { glow: 0.55, colour: INK, forward: true, frozen: true });
      label(ctx, "walking policy \u00b7 frozen", 90, 70, 0.5);

      // Residual network: dim and still until the robot is near the block.
      if (gate > 0.02) {
        ctx.save();
        ctx.shadowColor = `rgba(${tint},${0.8 * gate})`;
        ctx.shadowBlur = 24 * gate;
        drawNet(ctx, residual, clock, { glow: gate, colour: tint, forward: true });
        ctx.restore();
      }
      drawNet(ctx, residual, clock, { glow: Math.max(gate, 0.12), colour: tint, forward: gate > 0.05 });
      label(ctx, gate > 0.5 ? "residual \u00b7 on" : "residual", 180, 480, 0.35 + 0.6 * gate);
      ctx.strokeStyle = `rgba(${tint},${0.15 + 0.7 * gate})`;
      ctx.setLineDash([3, 5]);
      ctx.strokeRect(150, 350, 220, 115);
      ctx.setLineDash([]);

      // The "+" where the two networks combine.
      ctx.fillStyle = "#0c0c0c";
      ctx.strokeStyle = `rgba(${INK},0.7)`;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(PLUS.x, PLUS.y, 16, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = `rgb(${INK})`;
      ctx.font = '18px "Space Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("+", PLUS.x, PLUS.y + 6);

      drawTerrain();
      drawRobot(ctx, pose);
    }

    return { update, render, canvas };
  }

  // ---------- run both scenes, only while on screen ----------
  const scenes = [];
  const walkSection = document.querySelector('[data-scene="walk"]');
  const climbSection = document.querySelector('[data-scene="climb"]');
  if (walkSection) {
    scenes.push(sceneWalk(walkSection));
  }
  if (climbSection) {
    scenes.push(sceneClimb(climbSection));
  }

  const visible = new Set();
  const watcher = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      const scene = scenes.find((s) => s.canvas === entry.target);
      if (entry.isIntersecting) {
        visible.add(scene);
      } else {
        visible.delete(scene);
      }
    }
  });
  for (const scene of scenes) {
    watcher.observe(scene.canvas);
    scene.update(0);
    scene.render();
  }

  let last = performance.now();
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    if (!reduceMotion) {
      for (const scene of visible) {
        scene.update(dt);
        scene.render();
      }
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
