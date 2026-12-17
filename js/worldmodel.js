// World-model project: four pinned canvas scenes.
//  1. "Learning the world": an ensemble of 5 networks learns to predict where the agent ends
//     up next from (state, action). Scrolling = training: the 5 guesses tighten on the truth.
//  2. "Imagining with MPC": the planner samples K action sequences, imagines each H steps
//     ahead with the world model, keeps the best and refines N rounds, then takes one step.
//     K, H and N are live toggles under the canvas.
//  3. "When the world changes": drag goes up. The frozen model now overshoots; a small
//     residual head on top learns the correction.
//  4. "Imagining too deep": the same actions, real vs imagined. Small errors compound with
//     depth, next to the real return-vs-depth curves from the paper.

(() => {
  const {
    W, INK, clamp, lerp, smooth, tintOf, setupCanvas, scrollProgress,
    makeNet, drawNet, label, wire, runScenes,
  } = window.SiteDraw;

  // ---------- tiny physics: point agents with drag ----------
  const DT = 0.1;
  const NOMINAL_DRAG = 4;
  const SHIFTED_DRAG = 8;
  const WALL = 0.94;

  function makeBody(x, y, accel = 4) {
    return { x, y, vx: 0, vy: 0, accel };
  }

  function copyBody(b) {
    return { x: b.x, y: b.y, vx: b.vx, vy: b.vy, accel: b.accel };
  }

  // Advance one body by dt with action a = [ax, ay] (|a| <= 1).
  function step(b, a, drag, dt) {
    const keep = Math.exp(-drag * dt);
    b.vx = b.vx * keep + a[0] * b.accel * dt;
    b.vy = b.vy * keep + a[1] * b.accel * dt;
    b.x += b.vx * dt;
    b.y += b.vy * dt;
    if (Math.abs(b.x) > WALL) {
      b.x = Math.sign(b.x) * WALL;
      b.vx *= -0.3;
    }
    if (Math.abs(b.y) > WALL) {
      b.y = Math.sign(b.y) * WALL;
      b.vy *= -0.3;
    }
  }

  function towards(from, to) {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const d = Math.hypot(dx, dy) || 1;
    return [dx / d, dy / d];
  }

  function randn() {
    const u = 1 - Math.random();
    const v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function randomDirs(n) {
    return Array.from({ length: n }, () => {
      const t = Math.random() * Math.PI * 2;
      const r = 0.55 + 0.45 * Math.random();
      return [Math.cos(t) * r, Math.sin(t) * r];
    });
  }

  // ---------- arena ----------
  function makeArena(cx, cy, half) {
    const toPx = (p) => [cx + p.x * half, cy + p.y * half];
    function draw(ctx, hatch = 0, tint = INK) {
      ctx.strokeStyle = `rgba(${INK},0.07)`;
      ctx.lineWidth = 1;
      for (let k = -1; k <= 1; k += 0.5) {
        ctx.beginPath();
        ctx.moveTo(cx + k * half, cy - half);
        ctx.lineTo(cx + k * half, cy + half);
        ctx.moveTo(cx - half, cy + k * half);
        ctx.lineTo(cx + half, cy + k * half);
        ctx.stroke();
      }
      if (hatch > 0.01) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(cx - half, cy - half, half * 2, half * 2);
        ctx.clip();
        ctx.strokeStyle = `rgba(${tint},${0.16 * hatch})`;
        for (let x = -half * 2; x < half * 2; x += 14) {
          ctx.beginPath();
          ctx.moveTo(cx - half + x, cy + half);
          ctx.lineTo(cx - half + x + half * 2, cy - half);
          ctx.stroke();
        }
        ctx.restore();
      }
      ctx.strokeStyle = `rgba(${INK},0.22)`;
      ctx.strokeRect(cx - half, cy - half, half * 2, half * 2);
      ctx.strokeStyle = `rgba(${INK},0.6)`;
      ctx.lineWidth = 1.5;
      const c = 14;
      for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        const x = cx + sx * (half + 6);
        const y = cy + sy * (half + 6);
        ctx.beginPath();
        ctx.moveTo(x - sx * c, y);
        ctx.lineTo(x, y);
        ctx.lineTo(x, y - sy * c);
        ctx.stroke();
      }
    }
    return { toPx, draw, cx, cy, half };
  }

  function drawEvader(ctx, at) {
    ctx.fillStyle = `rgb(${INK})`;
    ctx.beginPath();
    ctx.arc(at[0], at[1], 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = `rgba(${INK},0.35)`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(at[0], at[1], 12, 0, Math.PI * 2);
    ctx.stroke();
  }

  function drawPursuer(ctx, at) {
    ctx.fillStyle = "#2a2a2a";
    ctx.strokeStyle = `rgba(${INK},0.55)`;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(at[0], at[1], 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  function drawTrail(ctx, trail, toPx) {
    for (let i = 1; i < trail.length; i++) {
      const a = toPx(trail[i - 1]);
      const b = toPx(trail[i]);
      ctx.strokeStyle = `rgba(${INK},${0.25 * (i / trail.length)})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
  }

  // Five overlapping copies of a network: the ensemble.
  function makeEnsemble(sizes, x0, x1, cy, gap, radius) {
    return Array.from({ length: 5 }, () => makeNet(sizes, x0, x1, cy, gap, radius));
  }

  // Drawn as a deck of cards: four outlines behind, the front network fully drawn.
  function drawEnsemble(ctx, members, t, opts) {
    const front = members[0];
    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    for (const layer of front.layers) {
      for (const n of layer) {
        x0 = Math.min(x0, n.x);
        x1 = Math.max(x1, n.x);
        y0 = Math.min(y0, n.y);
        y1 = Math.max(y1, n.y);
      }
    }
    const pad = front.radius + 16;
    for (let k = members.length - 1; k >= 0; k--) {
      const lit = members[k].flash[0];
      ctx.fillStyle = "#0c0c0c";
      ctx.strokeStyle = `rgba(${INK},${k === 0 ? 0.22 : 0.1 + 0.25 * lit})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(x0 - pad + k * 10, y0 - pad - k * 10, x1 - x0 + pad * 2, y1 - y0 + pad * 2, 6);
      ctx.fill();
      ctx.stroke();
    }
    drawNet(ctx, front, t, opts);
  }

  function flashNet(net, amount, jitter) {
    for (let g = 0; g < net.flash.length; g++) {
      net.flash[g] = amount;
      for (const row of net.weights[g]) {
        for (let j = 0; j < row.length; j++) {
          row[j] = clamp(row[j] + (Math.random() * 2 - 1) * jitter, -1, 1);
        }
      }
    }
  }

  function fadeNet(net, dt) {
    for (let g = 0; g < net.flash.length; g++) {
      net.flash[g] = Math.max(0, net.flash[g] - dt * 1.8);
    }
  }

  function packet(ctx, from, to, k, colour) {
    const x = lerp(from[0], to[0], k);
    const y = lerp(from[1], to[1], k) - Math.sin(k * Math.PI) * 60;
    ctx.fillStyle = `rgb(${colour})`;
    ctx.fillRect(x - 4, y - 4, 8, 8);
  }

  // ======== Scene 1: the ensemble learns to predict the next state ========
  function sceneTrain(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    const arena = makeArena(925, 280, 215);
    const toPx = arena.toPx;
    const members = makeEnsemble([2, 4, 4, 1], 140, 420, 220, 54, 11);

    const evader = makeBody(0, 0);
    const pursuers = [makeBody(-0.8, -0.8, 2.2), makeBody(0.8, -0.8, 2.6), makeBody(0.8, 0.8, 3)];
    const trail = [];
    let heading = Math.random() * Math.PI * 2;
    let action = [1, 0];
    let clock = 0;
    let progress = 0;

    const CYCLE = 1.1;
    const LOOK = 6; // steps ahead the model predicts
    const FLIGHT = 0.35;
    let cycleTime = CYCLE;
    let snapshot = null;
    let truth = null;
    let guesses = [];

    // How far off the guesses are: large before training, small after.
    function errorNow() {
      return lerp(0.42, 0.025, smooth(clamp(progress / 0.9, 0, 1)));
    }

    function startCycle() {
      // Wander, turning away from the walls.
      heading += (Math.random() - 0.5) * 1.6;
      if (Math.hypot(evader.x, evader.y) > 0.55) {
        heading = lerp(heading, Math.atan2(-evader.y, -evader.x), 0.6);
      }
      action = [Math.cos(heading) * 0.95, Math.sin(heading) * 0.95];
      snapshot = copyBody(evader);
      truth = copyBody(evader);
      for (let i = 0; i < LOOK; i++) {
        step(truth, action, NOMINAL_DRAG, DT);
      }
      const err = errorNow();
      guesses = randomDirs(5).map(([dx, dy]) => ({ x: truth.x + dx * err, y: truth.y + dy * err }));
      cycleTime = 0;
    }

    function update(dt) {
      progress = scrollProgress(section);
      clock += dt;
      for (const m of members) {
        fadeNet(m, dt);
      }
      cycleTime += dt;
      if (cycleTime >= CYCLE) {
        startCycle();
      }
      if (cycleTime <= LOOK * DT) {
        step(evader, action, NOMINAL_DRAG, dt);
      } else {
        step(evader, [0, 0], NOMINAL_DRAG, dt);
      }
      for (const p of pursuers) {
        step(p, towards(p, evader), NOMINAL_DRAG, dt);
        if (Math.hypot(p.x - evader.x, p.y - evader.y) < 0.12) {
          p.x = -Math.sign(evader.x || 1) * 0.85;
          p.y = -Math.sign(evader.y || 1) * 0.85;
          p.vx = 0;
          p.vy = 0;
        }
      }
      trail.push({ x: evader.x, y: evader.y });
      if (trail.length > 40) {
        trail.shift();
      }
      // The transition reaches the network: weights update.
      const arrive = LOOK * DT + FLIGHT;
      if (cycleTime - dt < arrive && cycleTime >= arrive) {
        for (const m of members) {
          flashNet(m, 1, 0.35 * (1 - progress) + 0.05);
        }
      }
    }

    function guessCentre() {
      let x = 0;
      let y = 0;
      for (const g of guesses) {
        const p = toPx(g);
        x += p[0] / guesses.length;
        y += p[1] / guesses.length;
      }
      return [x, y];
    }

    function drawGuesses() {
      const from = toPx(snapshot);
      for (const g of guesses) {
        const at = toPx(g);
        ctx.strokeStyle = `rgba(${tint},0.22)`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(from[0], from[1]);
        ctx.lineTo(at[0], at[1]);
        ctx.stroke();
        ring(ctx, at, 7, `rgba(${tint},0.9)`);
      }
      if (cycleTime >= LOOK * DT) {
        const at = toPx(truth);
        ctx.strokeStyle = `rgba(${tint},0.75)`;
        ctx.lineWidth = 1.2;
        for (const g of guesses) {
          const gp = toPx(g);
          ctx.beginPath();
          ctx.moveTo(gp[0], gp[1]);
          ctx.lineTo(at[0], at[1]);
          ctx.stroke();
        }
        cross(ctx, at);
      }
    }

    // A meter of how far the guesses land from the truth; it shrinks as training goes on.
    function drawErrorMeter() {
      const x0 = 110;
      const x1 = 430;
      const y = 440;
      const frac = (errorNow() - 0.02) / 0.4;
      label(ctx, "prediction error", x0, y - 16, 0.5);
      ctx.fillStyle = `rgba(${INK},0.08)`;
      ctx.fillRect(x0, y, x1 - x0, 8);
      ctx.fillStyle = `rgb(${tint})`;
      ctx.fillRect(x0, y, (x1 - x0) * clamp(frac, 0.02, 1), 8);
      label(ctx, "training \u2192", x1, y + 30, 0.35, "right");
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      const output = members[0].layers[members[0].layers.length - 1][0];
      const inputs = members[0].layers[0];
      wire(ctx, [output.x + 14, output.y], guessCentre(), clock, 0.35, tint, -40);
      drawEnsemble(ctx, members, clock, { glow: 1, colour: tint, forward: true });
      label(ctx, "world model \u00b7 ensemble of 5", 110, 362, 0.5);
      label(ctx, "state", inputs[0].x - 20, inputs[0].y + 4, 0.45, "right");
      label(ctx, "action", inputs[1].x - 20, inputs[1].y + 4, 0.45, "right");
      label(ctx, "next state", output.x, output.y + 32, 0.45, "center");
      drawErrorMeter();
      const flying = cycleTime > LOOK * DT && cycleTime < LOOK * DT + FLIGHT;
      if (flying) {
        packet(ctx, toPx(truth), [inputs[1].x - 14, inputs[1].y + 40], (cycleTime - LOOK * DT) / FLIGHT, tint);
      }

      arena.draw(ctx, 0, tint);
      drawTrail(ctx, trail, toPx);
      for (const p of pursuers) {
        drawPursuer(ctx, toPx(p));
      }
      drawGuesses();
      drawEvader(ctx, toPx(evader));
    }

    startCycle();
    return { update, render, canvas };
  }

  function ring(ctx, at, r, colour) {
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = colour;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(at[0], at[1], r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  function cross(ctx, at) {
    ctx.strokeStyle = `rgb(${INK})`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(at[0] - 6, at[1] - 6);
    ctx.lineTo(at[0] + 6, at[1] + 6);
    ctx.moveTo(at[0] + 6, at[1] - 6);
    ctx.lineTo(at[0] - 6, at[1] + 6);
    ctx.stroke();
  }

  // ======== Scene 3: the world changes; a residual head fixes the model ========
  // Each try, the agent uses the model to decide how long to push so it stops on the target.
  // After drag goes up, the frozen model's plan falls short, until the residual head has learned
  // the correction.
  function sceneShift(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    const arena = makeArena(925, 280, 215);
    const toPx = arena.toPx;
    const members = makeEnsemble([2, 4, 4, 1], 140, 400, 170, 46, 10);
    const residual = makeNet([2, 3, 1], 210, 330, 440, 34, 8);
    const PLUS = { x: 520, y: 300 };
    const SUB = 0.05;
    const PLAN_TIME = 0.6;
    const HOLD = 1.3;
    const FLIGHT = 0.4;

    let progress = 0;
    let clock = 0;
    let episode = null;

    const shifted = () => smooth(clamp((progress - 0.18) / 0.12, 0, 1));
    const learned = () => smooth(clamp((progress - 0.45) / 0.4, 0, 1));
    const realDrag = () => lerp(NOMINAL_DRAG, SHIFTED_DRAG, shifted());
    // The residual head closes the gap between the frozen model and the real world.
    const modelDrag = () => lerp(NOMINAL_DRAG, realDrag(), learned());

    function rollout(start, dir, pushSteps, drag) {
      const b = makeBody(start.x, start.y);
      const pts = [{ x: b.x, y: b.y }];
      for (let i = 0; i < pushSteps; i++) {
        step(b, dir, drag, SUB);
        pts.push({ x: b.x, y: b.y });
      }
      for (let i = 0; i < 40 && Math.hypot(b.vx, b.vy) > 0.02; i++) {
        step(b, [0, 0], drag, SUB);
        pts.push({ x: b.x, y: b.y });
      }
      return pts;
    }

    function newEpisode() {
      const start = { x: -0.62, y: (Math.random() - 0.5) * 0.9 };
      const a = (Math.random() - 0.5) * 0.8;
      const target = {
        x: clamp(start.x + Math.cos(a) * 1.15, -0.8, 0.8),
        y: clamp(start.y + Math.sin(a) * 1.15, -0.8, 0.8),
      };
      const dir = towards(start, target);
      const dist = Math.hypot(target.x - start.x, target.y - start.y);
      // Pick the push length the model says lands on the target.
      const md = modelDrag();
      let best = 1;
      let bestErr = Infinity;
      for (let n = 1; n < 80; n++) {
        const pts = rollout(start, dir, n, md);
        const end = pts[pts.length - 1];
        const err = Math.abs(Math.hypot(end.x - start.x, end.y - start.y) - dist);
        if (err < bestErr) {
          bestErr = err;
          best = n;
        }
      }
      episode = {
        start,
        target,
        predicted: rollout(start, dir, best, md),
        real: rollout(start, dir, best, realDrag()),
        time: 0,
        learning: progress > 0.45,
      };
    }

    function moveTime() {
      return (episode.real.length - 1) * SUB;
    }

    function update(dt) {
      progress = scrollProgress(section);
      clock += dt;
      for (const m of members) {
        fadeNet(m, dt);
      }
      fadeNet(residual, dt);
      if (!episode) {
        newEpisode();
      }
      episode.time += dt;
      const landed = PLAN_TIME + moveTime();
      if (episode.learning && episode.time - dt < landed + FLIGHT && episode.time >= landed + FLIGHT) {
        flashNet(residual, 1, 0.3);
      }
      if (episode.time > landed + HOLD) {
        newEpisode();
      }
    }

    function path(points, upTo) {
      ctx.beginPath();
      for (let i = 0; i <= upTo; i++) {
        const p = toPx(points[i]);
        if (i === 0) {
          ctx.moveTo(p[0], p[1]);
        } else {
          ctx.lineTo(p[0], p[1]);
        }
      }
      ctx.stroke();
    }

    function drawTarget(at) {
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(at[0] - 9, at[1] - 9, 18, 18);
      ctx.beginPath();
      ctx.moveTo(at[0] - 15, at[1]);
      ctx.lineTo(at[0] + 15, at[1]);
      ctx.moveTo(at[0], at[1] - 15);
      ctx.lineTo(at[0], at[1] + 15);
      ctx.stroke();
      label(ctx, "target", at[0], at[1] - 22, 0.6, "center");
    }

    function drawEpisode() {
      const e = episode;
      const target = toPx(e.target);
      drawTarget(target);
      const start = toPx(e.start);
      ctx.strokeStyle = `rgba(${INK},0.5)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(start[0], start[1], 5, 0, Math.PI * 2);
      ctx.stroke();

      // The model's plan: where it thinks the push ends.
      const drawn = clamp(e.time / PLAN_TIME, 0, 1);
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = `rgba(${tint},0.9)`;
      ctx.lineWidth = 1.5;
      path(e.predicted, Math.floor(drawn * (e.predicted.length - 1)));
      ctx.restore();
      if (drawn >= 1) {
        ring(ctx, toPx(e.predicted[e.predicted.length - 1]), 10, `rgba(${tint},0.9)`);
      }

      // What really happens.
      const moving = clamp((e.time - PLAN_TIME) / SUB, 0, e.real.length - 1);
      const idx = Math.floor(moving);
      if (e.time > PLAN_TIME) {
        ctx.strokeStyle = `rgb(${INK})`;
        ctx.lineWidth = 2.2;
        path(e.real, idx);
      }
      const at = toPx(e.real[idx]);
      drawEvader(ctx, at);

      const landed = idx >= e.real.length - 1;
      if (landed) {
        const end = e.real[e.real.length - 1];
        const miss = Math.hypot(end.x - e.target.x, end.y - e.target.y);
        if (miss > 0.07) {
          ctx.strokeStyle = `rgba(${tint},0.95)`;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(at[0], at[1]);
          ctx.lineTo(target[0], target[1]);
          ctx.stroke();
          label(ctx, "falls short", (at[0] + target[0]) / 2, (at[1] + target[1]) / 2 + 26, 0.95, "center");
        } else {
          label(ctx, "on target", target[0], target[1] + 34, 0.9, "center");
        }
        if (e.learning && e.time < PLAN_TIME + moveTime() + FLIGHT) {
          const rIn = residual.layers[0];
          packet(ctx, at, [rIn[0].x - 12, rIn[0].y + 18], (e.time - PLAN_TIME - moveTime()) / FLIGHT, tint);
        }
      }
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      const output = members[0].layers[members[0].layers.length - 1][0];
      const rOut = residual.layers[residual.layers.length - 1][0];
      const on = clamp((progress - 0.38) / 0.1, 0, 1);
      const plan = episode.predicted[episode.predicted.length - 1];

      wire(ctx, [output.x + 12, output.y], [PLUS.x - 16, PLUS.y], clock, 0.3);
      wire(ctx, [rOut.x + 10, rOut.y], [PLUS.x - 16, PLUS.y], clock, 0.08 + 0.7 * on, tint);
      wire(ctx, [PLUS.x + 16, PLUS.y], toPx(plan), clock, 0.4, tint, -30);
      drawEnsemble(ctx, members, clock, { glow: 0.5, colour: INK, forward: true, frozen: true });
      label(ctx, "world model \u00b7 frozen", 110, 300, 0.5);

      if (on > 0.02) {
        ctx.save();
        ctx.shadowColor = `rgba(${tint},${0.8 * on})`;
        ctx.shadowBlur = 22 * on;
        drawNet(ctx, residual, clock, { glow: on, colour: tint, forward: true });
        ctx.restore();
      }
      drawNet(ctx, residual, clock, { glow: Math.max(on, 0.1), colour: tint, forward: on > 0.05 });
      ctx.save();
      ctx.setLineDash([3, 5]);
      ctx.strokeStyle = `rgba(${tint},${0.12 + 0.7 * on})`;
      ctx.strokeRect(170, 385, 200, 110);
      ctx.restore();
      label(ctx, on > 0.5 ? "residual head \u00b7 learning" : "residual head", 170, 515, 0.3 + 0.6 * on);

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

      const s = shifted();
      arena.draw(ctx, s, tint);
      if (s > 0.05) {
        label(ctx, "the world changes: drag \u00d72", arena.cx - arena.half, arena.cy - arena.half - 18, 0.8 * s);
      }
      drawEpisode();
      // Legend.
      const lx = arena.cx - arena.half;
      const ly = arena.cy + arena.half + 30;
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = `rgb(${tint})`;
      ctx.beginPath();
      ctx.moveTo(lx, ly - 4);
      ctx.lineTo(lx + 24, ly - 4);
      ctx.stroke();
      ctx.restore();
      label(ctx, "model's plan", lx + 32, ly, 0.55);
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(lx + 170, ly - 4);
      ctx.lineTo(lx + 194, ly - 4);
      ctx.stroke();
      label(ctx, "what really happens", lx + 202, ly, 0.55);
    }

    newEpisode();
    return { update, render, canvas };
  }

  // ======== Scene 2: imagining trajectories with MPC (CEM) ========
  function sceneMPC(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    const arena = makeArena(890, 280, 230);
    const toPx = arena.toPx;
    const wm = makeEnsemble([2, 4, 4, 1], 140, 380, 170, 40, 9);
    const knobs = { K: 32, H: 12, N: 3 };

    let evader;
    let pursuers;
    let trail;
    function reset() {
      evader = makeBody(-0.1, 0.1);
      // Pursuers start close, so the planner has something to run from.
      const a0 = Math.random() * Math.PI * 2;
      pursuers = [0, 1, 2].map((i) => {
        const a = a0 + (i * Math.PI * 2) / 3;
        return makeBody(-0.1 + Math.cos(a) * 0.55, 0.1 + Math.sin(a) * 0.55, 2.8 + 0.4 * i);
      });
      trail = [];
    }
    reset();

    let mean = [];
    let sigma = 0.8;
    let samples = [];
    let round = 0;
    let phase = "plan";
    let phaseTime = 0;
    let clock = 0;
    let caughtFlash = 0;

    function freshMean() {
      mean = Array.from({ length: knobs.H }, () => [0, 0]);
      sigma = 0.8;
    }
    freshMean();

    // Imagine one action sequence with the world model.
    function imagine(seq) {
      const e = copyBody(evader);
      const ps = pursuers.map(copyBody);
      const path = [{ x: e.x, y: e.y }];
      let score = 0;
      for (const a of seq) {
        step(e, a, NOMINAL_DRAG, DT);
        for (const p of ps) {
          step(p, towards(p, e), NOMINAL_DRAG, DT);
        }
        let near = Infinity;
        for (const p of ps) {
          near = Math.min(near, Math.hypot(p.x - e.x, p.y - e.y));
        }
        score += Math.min(near, 1);
        if (near < 0.14) {
          score -= 3;
        }
        if (Math.abs(e.x) > 0.8 || Math.abs(e.y) > 0.8) {
          score -= 0.6;
        }
        path.push({ x: e.x, y: e.y });
      }
      return { path, score };
    }

    function sampleRound() {
      samples = [];
      for (let k = 0; k < knobs.K; k++) {
        const bx = randn();
        const by = randn();
        const seq = mean.map(([mx, my]) => {
          let ax = mx + sigma * (bx + 0.35 * randn());
          let ay = my + sigma * (by + 0.35 * randn());
          const n = Math.hypot(ax, ay);
          if (n > 1) {
            ax /= n;
            ay /= n;
          }
          return [ax, ay];
        });
        const { path, score } = imagine(seq);
        samples.push({ seq, path, score, elite: false });
      }
      const ranked = [...samples].sort((a, b) => b.score - a.score);
      const eliteCount = Math.max(2, Math.round(knobs.K * 0.15));
      for (let i = 0; i < eliteCount; i++) {
        ranked[i].elite = true;
      }
    }

    function refit() {
      const elites = samples.filter((s) => s.elite);
      mean = mean.map((_, t) => {
        let x = 0;
        let y = 0;
        for (const e of elites) {
          x += e.seq[t][0] / elites.length;
          y += e.seq[t][1] / elites.length;
        }
        return [x, y];
      });
      sigma = Math.max(0.12, sigma * 0.55);
    }

    function roundLength() {
      return clamp(1.6 / knobs.N, 0.4, 0.9);
    }

    const ACT = 0.45;

    function update(dt) {
      clock += dt;
      phaseTime += dt;
      caughtFlash = Math.max(0, caughtFlash - dt);
      for (const m of wm) {
        fadeNet(m, dt);
      }
      if (phase === "plan") {
        if (samples.length === 0) {
          sampleRound();
        }
        if (phaseTime >= roundLength()) {
          refit();
          for (const m of wm) {
            m.flash.fill(0.5);
          }
          round += 1;
          phaseTime = 0;
          if (round >= knobs.N) {
            phase = "act";
          } else {
            sampleRound();
          }
        }
      } else {
        // Execute the first planned action in the real world.
        step(evader, mean[0], NOMINAL_DRAG, dt);
        for (const p of pursuers) {
          step(p, towards(p, evader), NOMINAL_DRAG, dt);
          if (Math.hypot(p.x - evader.x, p.y - evader.y) < 0.11) {
            caughtFlash = 0.8;
            reset();
            freshMean();
          }
        }
        trail.push({ x: evader.x, y: evader.y });
        if (trail.length > 60) {
          trail.shift();
        }
        if (phaseTime >= ACT) {
          // Warm start: shift the plan one step.
          mean = mean.slice(1).concat([mean[mean.length - 1]]);
          sigma = 0.8;
          round = 0;
          phase = "plan";
          phaseTime = 0;
          sampleRound();
        }
      }
    }

    function drawPaths() {
      if (phase !== "plan") {
        return;
      }
      const grow = smooth(clamp(phaseTime / (roundLength() * 0.55), 0, 1));
      const showElite = phaseTime > roundLength() * 0.55;
      const steps = Math.max(1, Math.round(grow * knobs.H));
      const ordered = [...samples].sort((a, b) => Number(a.elite) - Number(b.elite));
      for (const s of ordered) {
        const lit = showElite && s.elite;
        ctx.strokeStyle = lit ? `rgba(${tint},0.95)` : `rgba(${INK},${showElite ? 0.08 : 0.2})`;
        ctx.lineWidth = lit ? 2 : 1;
        ctx.beginPath();
        for (let i = 0; i <= steps; i++) {
          const p = toPx(s.path[i]);
          if (i === 0) {
            ctx.moveTo(p[0], p[1]);
          } else {
            ctx.lineTo(p[0], p[1]);
          }
        }
        ctx.stroke();
        const tip = toPx(s.path[steps]);
        ctx.fillStyle = lit ? `rgb(${tint})` : `rgba(${INK},0.25)`;
        ctx.fillRect(tip[0] - 1.5, tip[1] - 1.5, 3, 3);
      }
    }

    // The planner's distribution over the first move, narrowing each round.
    function drawDistribution() {
      const x0 = 110;
      const x1 = 430;
      const base = 440;
      const centre = (x0 + x1) / 2;
      const span = (x1 - x0) / 2;
      const angleOf = (a) => Math.atan2(a[1], a[0]);
      const meanAngle = angleOf(mean[0] || [1, 0]);
      const rel = (a) => {
        let d = angleOf(a) - meanAngle;
        while (d > Math.PI) d -= Math.PI * 2;
        while (d < -Math.PI) d += Math.PI * 2;
        return d;
      };
      const width = clamp(sigma, 0.12, 1) * span * 0.55;
      ctx.strokeStyle = `rgba(${INK},0.25)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, base);
      ctx.lineTo(x1, base);
      ctx.stroke();
      ctx.strokeStyle = `rgba(${tint},0.9)`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let x = x0; x <= x1; x += 3) {
        const z = (x - centre) / width;
        const y = base - 90 * Math.exp(-0.5 * z * z) * (0.35 / clamp(sigma, 0.35, 1));
        if (x === x0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      if (phase === "plan") {
        const showElite = phaseTime > roundLength() * 0.55;
        for (const s of samples) {
          const x = centre + clamp(rel(s.seq[0]) / Math.PI, -1, 1) * span;
          const lit = showElite && s.elite;
          ctx.strokeStyle = lit ? `rgb(${tint})` : `rgba(${INK},0.3)`;
          ctx.lineWidth = lit ? 2 : 1;
          ctx.beginPath();
          ctx.moveTo(x, base + 4);
          ctx.lineTo(x, base + (lit ? 18 : 10));
          ctx.stroke();
        }
      }
      label(ctx, "plan distribution", x0, 300, 0.45);
      // Round indicator: one dot per refinement round.
      for (let i = 0; i < knobs.N; i++) {
        const done = i < round || phase === "act";
        const now = i === round && phase === "plan";
        ctx.fillStyle = now ? `rgb(${tint})` : done ? `rgba(${INK},0.6)` : `rgba(${INK},0.12)`;
        ctx.fillRect(x0 + i * 16, 488, 10, 10);
      }
      label(ctx, "rounds", x0 + Math.max(knobs.N, 1) * 16 + 8, 497, 0.4);
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      const outputs = wm[0].layers[wm[0].layers.length - 1];
      wire(ctx, [outputs[0].x + 12, outputs[0].y], toPx(evader), clock, phase === "plan" ? 0.45 : 0.12, tint, -30);
      drawEnsemble(ctx, wm, clock, { glow: 0.7, colour: tint, forward: phase === "plan" });
      drawDistribution();

      arena.draw(ctx, 0, tint);
      drawTrail(ctx, trail, toPx);
      drawPaths();
      for (const p of pursuers) {
        drawPursuer(ctx, toPx(p));
      }
      drawEvader(ctx, toPx(evader));
      if (caughtFlash > 0) {
        label(ctx, "caught \u00b7 reset", arena.cx, arena.cy - arena.half - 18, caughtFlash, "center");
      }
    }

    // ----- K / H / N toggles -----
    const budget = section.querySelector("[data-budget]");
    function showBudget() {
      if (budget) {
        budget.textContent = (knobs.K * knobs.H * knobs.N).toLocaleString("en-US");
      }
    }
    for (const group of section.querySelectorAll("[data-knob]")) {
      const key = group.dataset.knob;
      for (const button of group.querySelectorAll("button")) {
        button.addEventListener("click", () => {
          knobs[key] = Number(button.textContent);
          for (const b of group.querySelectorAll("button")) {
            b.classList.toggle("is-on", b === button);
          }
          freshMean();
          round = 0;
          phase = "plan";
          phaseTime = 0;
          samples = [];
          showBudget();
        });
      }
    }
    showBudget();

    return { update, render, canvas };
  }

  // ======== Scene 4: imagining too deep ========
  // Return vs imagination depth H (K32, N3, 300 paired episodes per point), from the paper.
  const DEPTHS = [4, 6, 8, 10, 12, 14, 16, 24, 32];
  const CURVES = [
    { name: "healthy model", best: 12, strong: true, ys: [-28.53, -16.46, -12.74, -11.69, -10.18, -13.09, -14.48, -19.18, -26.25] },
    { name: "drag \u00d72.5", best: 6, strong: true, ys: [-26.08, -19.52, -20.81, -21.45, -25.65, -29.38, -33.63, -44.43, -52.46] },
  ];

  function sceneDepth(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    let progress = 0;
    let clock = 0;
    const MAX_H = 32;

    // One fixed action sequence: a slow S-curve.
    const actions = Array.from({ length: MAX_H }, (_, t) => {
      const a = 0.9 * Math.sin(t / 5.5) - 0.15;
      return [Math.cos(a), Math.sin(a)];
    });
    // The real path, and five imagined ones whose small per-step errors compound.
    function roll(bias, gain, drag) {
      const b = makeBody(0, 0);
      const pts = [{ x: 0, y: 0 }];
      for (const [ax, ay] of actions) {
        const c = Math.cos(bias);
        const s = Math.sin(bias);
        const turned = [(ax * c - ay * s) * gain, (ax * s + ay * c) * gain];
        b.vx = b.vx * Math.exp(-drag * DT) + turned[0] * 4 * DT;
        b.vy = b.vy * Math.exp(-drag * DT) + turned[1] * 4 * DT;
        // Imagined steps rotate the velocity a little too: error feeds on error.
        const vc = Math.cos(bias * 0.6);
        const vs = Math.sin(bias * 0.6);
        const vx = b.vx * vc - b.vy * vs;
        const vy = b.vx * vs + b.vy * vc;
        b.vx = vx;
        b.vy = vy;
        b.x += b.vx * DT;
        b.y += b.vy * DT;
        pts.push({ x: b.x, y: b.y });
      }
      return pts;
    }
    // Reality has drag x2.5; the model still imagines the old world.
    const real = roll(0, 1, NOMINAL_DRAG * 2.5);
    const imagined = [
      roll(0.05, 1.06, NOMINAL_DRAG * 0.95),
      roll(-0.04, 0.95, NOMINAL_DRAG * 1.05),
      roll(0.025, 1.1, NOMINAL_DRAG),
      roll(-0.06, 1.02, NOMINAL_DRAG * 0.92),
      roll(0.07, 0.97, NOMINAL_DRAG * 1.06),
    ];

    // Fit the real path into the left panel.
    const P = { x0: 70, x1: 560, y0: 80, y1: 470 };
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const path of [real, ...imagined]) {
      for (const p of path) {
        minX = Math.min(minX, p.x);
        maxX = Math.max(maxX, p.x);
        minY = Math.min(minY, p.y);
        maxY = Math.max(maxY, p.y);
      }
    }
    const scale = Math.min((P.x1 - P.x0) / (maxX - minX), (P.y1 - P.y0) / (maxY - minY));
    const offX = P.x0 + ((P.x1 - P.x0) - (maxX - minX) * scale) / 2;
    const offY = P.y0 + ((P.y1 - P.y0) - (maxY - minY) * scale) / 2;
    const toPx = (p) => [offX + (p.x - minX) * scale, offY + (p.y - minY) * scale];

    function depthNow() {
      return Math.pow(2, lerp(0, 5, progress));
    }

    function update(dt) {
      progress = scrollProgress(section);
      clock += dt;
    }

    function polyline(path, upTo) {
      ctx.beginPath();
      const whole = Math.floor(upTo);
      for (let i = 0; i <= whole; i++) {
        const p = toPx(path[i]);
        if (i === 0) {
          ctx.moveTo(p[0], p[1]);
        } else {
          ctx.lineTo(p[0], p[1]);
        }
      }
      if (whole < path.length - 1) {
        const a = path[whole];
        const b = path[whole + 1];
        const f = upTo - whole;
        const p = toPx({ x: lerp(a.x, b.x, f), y: lerp(a.y, b.y, f) });
        ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
    }

    function pointAt(path, upTo) {
      const whole = Math.min(Math.floor(upTo), path.length - 1);
      const next = Math.min(whole + 1, path.length - 1);
      const f = upTo - whole;
      return toPx({ x: lerp(path[whole].x, path[next].x, f), y: lerp(path[whole].y, path[next].y, f) });
    }

    function drawPaths(h) {
      // Uncertainty band: the spread of the five imagined paths, step by step.
      ctx.fillStyle = `rgba(${tint},0.08)`;
      for (let i = 1; i <= Math.floor(h); i++) {
        const pts = imagined.map((path) => toPx(path[i]));
        let cx = 0;
        let cy = 0;
        for (const p of pts) {
          cx += p[0] / pts.length;
          cy += p[1] / pts.length;
        }
        let r = 0;
        for (const p of pts) {
          r = Math.max(r, Math.hypot(p[0] - cx, p[1] - cy));
        }
        ctx.beginPath();
        ctx.arc(cx, cy, r + 3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.lineDashOffset = -clock * 20;
      ctx.strokeStyle = `rgba(${tint},0.85)`;
      ctx.lineWidth = 1.4;
      for (const path of imagined) {
        polyline(path, h);
      }
      ctx.restore();
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 2.2;
      polyline(real, h);

      // Gap at the tip between reality and the imagined mean.
      const tip = pointAt(real, h);
      let mx = 0;
      let my = 0;
      for (const path of imagined) {
        const p = pointAt(path, h);
        mx += p[0] / imagined.length;
        my += p[1] / imagined.length;
      }
      ctx.strokeStyle = `rgba(${tint},0.9)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tip[0], tip[1]);
      ctx.lineTo(mx, my);
      ctx.stroke();
      if (Math.hypot(mx - tip[0], my - tip[1]) > 30) {
        label(ctx, "error", (tip[0] + mx) / 2 + 10, (tip[1] + my) / 2, 0.9);
      }
      ctx.fillStyle = `rgb(${INK})`;
      ctx.beginPath();
      ctx.arc(tip[0], tip[1], 5, 0, Math.PI * 2);
      ctx.fill();
      const start = toPx(real[0]);
      ctx.strokeStyle = `rgba(${INK},0.6)`;
      ctx.beginPath();
      ctx.arc(start[0], start[1], 6, 0, Math.PI * 2);
      ctx.stroke();

      label(ctx, `imagining ${Math.round(h)} step${Math.round(h) === 1 ? "" : "s"} ahead`, P.x0, 60, 0.7);
      // Legend.
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(P.x0, 505);
      ctx.lineTo(P.x0 + 24, 505);
      ctx.stroke();
      label(ctx, "real \u00b7 drag \u00d72.5", P.x0 + 32, 509, 0.55);
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = `rgb(${tint})`;
      ctx.beginPath();
      ctx.moveTo(P.x0 + 220, 505);
      ctx.lineTo(P.x0 + 244, 505);
      ctx.stroke();
      ctx.restore();
      label(ctx, "imagined by the model", P.x0 + 252, 509, 0.55);
    }

    function drawCurve(h) {
      const x0 = 680;
      const x1 = 1140;
      const y0 = 470;
      const y1 = 90;
      const px = (d) => lerp(x0, x1, Math.log2(d / 4) / 3);
      const py = (r) => lerp(y0, y1, (r + 56) / 50);
      ctx.strokeStyle = `rgba(${INK},0.25)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y1);
      ctx.lineTo(x0, y0);
      ctx.lineTo(x1, y0);
      ctx.stroke();
      for (const d of DEPTHS) {
        ctx.fillStyle = `rgba(${INK},0.4)`;
        ctx.font = '11px "Space Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(String(d), px(d), y0 + 18);
      }
      label(ctx, "imagination depth H", (x0 + x1) / 2, y0 + 42, 0.45, "center");
      label(ctx, "return", x0, y1 - 14, 0.45);

      const shown = clamp(h, 4, 32);
      for (const c of CURVES) {
        const colour = c.name.startsWith("healthy") ? INK : tint;
        const alpha = c.strong ? 0.95 : 0.3;
        // Faint full curve, bright part revealed up to the current depth.
        for (const [upTo, a] of [[32, 0.08], [shown, alpha]]) {
          ctx.strokeStyle = `rgba(${colour},${a})`;
          ctx.lineWidth = c.strong ? 2 : 1.3;
          ctx.beginPath();
          let started = false;
          for (let i = 0; i < DEPTHS.length; i++) {
            const d = DEPTHS[i];
            if (d > upTo) {
              const prev = DEPTHS[i - 1];
              const f = Math.log2(upTo / prev) / Math.log2(d / prev);
              ctx.lineTo(px(upTo), py(lerp(c.ys[i - 1], c.ys[i], f)));
              break;
            }
            if (!started) {
              ctx.moveTo(px(d), py(c.ys[i]));
              started = true;
            } else {
              ctx.lineTo(px(d), py(c.ys[i]));
            }
          }
          ctx.stroke();
        }
        // Star the best depth once the reveal passes it.
        if (shown >= c.best) {
          const i = DEPTHS.indexOf(c.best);
          star(px(c.best), py(c.ys[i]), c.strong ? 7 : 5, `rgba(${colour},${c.strong ? 1 : 0.5})`);
        }
      }
      label(ctx, "healthy model", px(32) - 4, py(CURVES[0].ys[8]) - 12, 0.7, "right");
      label(ctx, "drag \u00d72.5", px(32) - 4, py(CURVES[1].ys[8]) + 22, 0.8, "right");
      // Cursor at the current depth.
      ctx.save();
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = `rgba(${INK},0.35)`;
      ctx.beginPath();
      ctx.moveTo(px(shown), y1);
      ctx.lineTo(px(shown), y0);
      ctx.stroke();
      ctx.restore();
      label(ctx, "\u2605 best depth", x1, y1 - 14, 0.5, "right");
    }

    function star(x, y, r, colour) {
      ctx.fillStyle = colour;
      ctx.beginPath();
      for (let i = 0; i < 10; i++) {
        const rr = i % 2 === 0 ? r : r * 0.45;
        const a = -Math.PI / 2 + (i * Math.PI) / 5;
        ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a));
      }
      ctx.closePath();
      ctx.fill();
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      const h = depthNow();
      drawPaths(h);
      drawCurve(h);
    }

    return { update, render, canvas };
  }

  // ---------- run ----------
  const scenes = [];
  const pick = (name) => document.querySelector(`[data-scene="${name}"]`);
  if (pick("wm-train")) {
    scenes.push(sceneTrain(pick("wm-train")));
  }
  if (pick("wm-mpc")) {
    scenes.push(sceneMPC(pick("wm-mpc")));
  }
  if (pick("wm-shift")) {
    scenes.push(sceneShift(pick("wm-shift")));
  }
  if (pick("wm-depth")) {
    scenes.push(sceneDepth(pick("wm-depth")));
  }
  runScenes(scenes);
})();
