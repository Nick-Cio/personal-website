// fMCTS project: four pinned canvas scenes, each with a checkpoint bar along the top.
//  1. "Planning by tree search": a robot on a small grid picks L / F / R. MCTS grows a search
//     tree (real UCT, run live on the toy grid), commits to the most-visited branch, drives
//     one cell, and searches again.
//  2. "Planning while driving": obstacles pop up ahead. MCTS replans back-to-back, but each
//     plan only knows what it saw when it started thinking. Scrolling shrinks the warning
//     distance until the plan arrives too late.
//  3. "Learn one step, chain it": a small network learns MCTS's next-step distribution; its
//     flow carries a noise ball onto those next states, then repeats from each endpoint.
//     K multi-step paths, no tree.
//  4. "On the car": the flow's particles split into modes around a box; the best mode is
//     ranked and followed. Next to it, the paper's photo of the real X-Maxx doing it.
// All drawn toys. Only scene 1's tree is a real (tiny) MCTS; scene 2's lag mechanism mirrors
// Nick's latency study; nothing here is a measured result.

(() => {
  const {
    W, H, INK, clamp, lerp, smooth, tintOf, setupCanvas, scrollProgress,
    makeNet, drawNet, label, wire, runScenes,
  } = window.SiteDraw;

  // ---------- small helpers ----------
  function mulberry32(seed) {
    let a = seed;
    return function rand() {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gauss(rand) {
    const u = 1 - rand();
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // Where p sits inside [a, b], as 0..1.
  function span(p, a, b) {
    return clamp((p - a) / (b - a), 0, 1);
  }

  function hatchRect(ctx, x, y, w, h, colour, alpha, gap = 6) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    ctx.strokeStyle = `rgba(${colour},${alpha})`;
    ctx.lineWidth = 1;
    for (let k = -h; k < w + h; k += gap) {
      ctx.beginPath();
      ctx.moveTo(x + k, y + h);
      ctx.lineTo(x + k + h, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  function setupCanvasSized(canvas, w, h) {
    const ctx = canvas.getContext("2d");
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return ctx;
  }

  // ---------- checkpoint bar ----------
  // marks: [{at, text, bad}] in scroll order. A segment takes the state of the checkpoint
  // that starts it: tint while things work, hatched grey once something has broken.
  const BAR_Y = 40;
  const SHOW_CANVAS_BAR = false;

  function drawBar(ctx, p, marks, tint, width = W) {
    // The shared checkpoint bar (js/scrubbar.js, data-checkpoints in index.html) replaces this
    // in-canvas one; kept so it can be restored.
    if (!SHOW_CANVAS_BAR) {
      return;
    }
    const x0 = 40;
    const x1 = width - 40;
    ctx.fillStyle = `rgba(${INK},0.08)`;
    ctx.fillRect(x0, BAR_Y - 2, x1 - x0, 4);
    for (let i = 0; i < marks.length; i++) {
      const a = marks[i].at;
      let b = 1;
      if (i + 1 < marks.length) {
        b = marks[i + 1].at;
      }
      const to = Math.min(p, b);
      if (to <= a) {
        continue;
      }
      const xa = lerp(x0, x1, a);
      const xb = lerp(x0, x1, to);
      if (marks[i].bad) {
        ctx.fillStyle = `rgba(${INK},0.12)`;
        ctx.fillRect(xa, BAR_Y - 4, xb - xa, 8);
        hatchRect(ctx, xa, BAR_Y - 4, xb - xa, 8, INK, 0.75, 4);
      } else {
        ctx.fillStyle = `rgba(${tint},0.85)`;
        ctx.fillRect(xa, BAR_Y - 2, xb - xa, 4);
      }
    }
    ctx.font = '11px "Space Mono", monospace';
    ctx.textAlign = "left";
    for (let i = 0; i < marks.length; i++) {
      const m = marks[i];
      const x = lerp(x0, x1, m.at);
      const reached = p >= m.at - 1e-4;
      const next = marks[i + 1];
      const current = reached && (!next || p < next.at);
      let colour = `rgba(${INK},0.25)`;
      if (current && m.bad) {
        colour = `rgba(${INK},0.95)`;
      } else if (current) {
        colour = `rgba(${tint},1)`;
      } else if (reached) {
        colour = `rgba(${INK},0.55)`;
      }
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x, BAR_Y - 8);
      ctx.lineTo(x, BAR_Y + 8);
      ctx.stroke();
      ctx.fillStyle = colour;
      let text = m.text.toUpperCase();
      if (m.bad) {
        text = "\u2715 " + text;
      }
      ctx.fillText(text, x + 6, BAR_Y - 10);
    }
    // Where we are now.
    const hx = lerp(x0, x1, p);
    ctx.fillStyle = `rgb(${INK})`;
    ctx.beginPath();
    ctx.arc(hx, BAR_Y, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // =====================================================================
  // Scene 1: MCTS on a tiny grid. Actions L / F / R; every step moves up one row.
  // =====================================================================
  const COLS = 7;
  const ROWS = 6;
  const GOAL = 2;
  const START = [3, 0];
  const BLOCKS = new Set(["3,1", "1,2", "4,2", "2,3", "5,3", "3,4"]);
  const UCT_C = 0.9;
  const FIRST_SIMS = 80;
  const SIMS = 50;

  function blocked(c, r) {
    return c < 0 || c >= COLS || BLOCKS.has(c + "," + r);
  }

  function endReward(c) {
    return Math.max(0, 1 - 0.3 * Math.abs(c - GOAL));
  }

  function treeNode(c, r, parent, a) {
    const dead = blocked(c, r);
    return { c, r, parent, a, kids: [null, null, null], n: 0, w: 0, dead, end: dead || r === ROWS - 1 };
  }

  // Plain UCT. Returns the root and the path + rollout of the last simulation.
  function runMCTS(c, r, sims, seed) {
    const rand = mulberry32(seed);
    const root = treeNode(c, r, null, -1);
    let last = null;
    for (let i = 0; i < sims; i++) {
      let n = root;
      const path = [root];
      while (!n.end) {
        const empty = [0, 1, 2].filter((a) => !n.kids[a]);
        if (empty.length) {
          const a = empty[Math.floor(rand() * empty.length)];
          const kid = treeNode(n.c + a - 1, n.r + 1, n, a);
          n.kids[a] = kid;
          path.push(kid);
          n = kid;
          break;
        }
        let best = 0;
        let bestU = -Infinity;
        for (let a = 0; a < 3; a++) {
          const k = n.kids[a];
          const u = k.w / k.n + UCT_C * Math.sqrt(Math.log(n.n) / k.n);
          if (u > bestU) {
            bestU = u;
            best = a;
          }
        }
        n = n.kids[best];
        path.push(n);
      }
      // Random rollout to the top row.
      let value = 0;
      const roll = [];
      if (!n.dead) {
        let rc = n.c;
        let rr = n.r;
        let crashed = false;
        while (rr < ROWS - 1) {
          rc += Math.floor(rand() * 3) - 1;
          rr += 1;
          roll.push([rc, rr]);
          if (blocked(rc, rr)) {
            crashed = true;
            break;
          }
        }
        if (!crashed) {
          value = endReward(rc);
        }
      }
      for (const m of path) {
        m.n += 1;
        m.w += value;
      }
      last = { path, roll };
    }
    return { root, last };
  }

  function bestChild(n) {
    let best = null;
    for (const k of n.kids) {
      if (k && (!best || k.n > best.n)) {
        best = k;
      }
    }
    return best;
  }

  function sceneTree(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section.closest(".project"));

    // The drive: at each step, search from the current cell and take the most-visited action.
    const states = [START.slice()];
    for (let k = 0; k < ROWS - 1; k++) {
      const [c, r] = states[k];
      const sims = k === 0 ? FIRST_SIMS : SIMS;
      const pick = bestChild(runMCTS(c, r, sims, 11 + k).root);
      states.push([pick.c, pick.r]);
    }

    const MARKS = [
      { at: 0, text: "search" },
      { at: 0.42, text: "commit" },
      { at: 0.5, text: "drive + re-search" },
      { at: 0.95, text: "goal" },
    ];
    const MOVE0 = 0.5;
    const SLOT = (0.95 - MOVE0) / (ROWS - 1);

    // Grid geometry.
    const CELL = 62;
    const GX = 80;
    const GY = 512;
    const cellX = (c) => GX + (c + 0.5) * CELL;
    const cellY = (r) => GY - (r + 0.5) * CELL;

    // Tree geometry.
    const TX0 = 560;
    const TX1 = 1150;
    const TY0 = 116;
    const TGAP = 76;

    let progress = 0;
    let t = 0;

    // What the scene shows at this scroll point.
    function frameState(p) {
      if (p < MOVE0) {
        const sims = Math.round(lerp(1, FIRST_SIMS, smooth(span(p, 0.02, 0.4))));
        return { step: 0, sims, searching: p < 0.4, move: 0, committed: p >= 0.42 };
      }
      const k = Math.min(Math.floor((p - MOVE0) / SLOT), ROWS - 2);
      const local = clamp((p - MOVE0 - k * SLOT) / SLOT, 0, 1);
      if (k === 0) {
        return { step: 0, sims: FIRST_SIMS, searching: false, move: smooth(span(local, 0.15, 0.9)), committed: true };
      }
      const sims = Math.round(lerp(1, SIMS, smooth(span(local, 0, 0.5))));
      return {
        step: k, sims, searching: local < 0.5, move: smooth(span(local, 0.58, 0.95)), committed: local >= 0.5,
      };
    }

    function layoutTree(root) {
      const nodes = [];
      let leaves = 0;
      function count(n) {
        const kids = n.kids.filter(Boolean);
        if (!kids.length) {
          n.slot = leaves + 0.5;
          leaves += 1;
        } else {
          for (const k of kids) {
            count(k);
          }
          n.slot = (kids[0].slot + kids[kids.length - 1].slot) / 2;
        }
        nodes.push(n);
      }
      count(root);
      for (const n of nodes) {
        n.px = lerp(TX0, TX1, n.slot / Math.max(leaves, 1));
        n.py = TY0 + (n.r - root.r) * TGAP;
      }
      root.px = (TX0 + TX1) / 2;
      return nodes;
    }

    function drawGrid(fs, plan, sim) {
      label(ctx, "world", GX, GY - ROWS * CELL - 14, 0.5);
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const x = GX + c * CELL;
          const y = GY - (r + 1) * CELL;
          ctx.strokeStyle = `rgba(${INK},0.09)`;
          ctx.lineWidth = 1;
          ctx.strokeRect(x, y, CELL, CELL);
          if (BLOCKS.has(c + "," + r)) {
            ctx.fillStyle = "rgba(237,237,237,0.06)";
            ctx.fillRect(x + 4, y + 4, CELL - 8, CELL - 8);
            hatchRect(ctx, x + 4, y + 4, CELL - 8, CELL - 8, INK, 0.35, 7);
            ctx.strokeStyle = `rgba(${INK},0.45)`;
            ctx.strokeRect(x + 4, y + 4, CELL - 8, CELL - 8);
          }
        }
      }
      // Goal: a crosshair on the top row.
      const gx = cellX(GOAL);
      const gy = cellY(ROWS - 1);
      ctx.strokeStyle = `rgba(${INK},0.85)`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(gx, gy, 13, 0, Math.PI * 2);
      ctx.moveTo(gx - 20, gy);
      ctx.lineTo(gx + 20, gy);
      ctx.moveTo(gx, gy - 20);
      ctx.lineTo(gx, gy + 20);
      ctx.stroke();
      label(ctx, "goal", gx, gy - 24, 0.7, "center");

      // The simulation MCTS is running right now (selection, then random rollout).
      if (sim && fs.searching) {
        ctx.save();
        ctx.setLineDash([4, 5]);
        ctx.strokeStyle = `rgba(${INK},0.55)`;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        sim.forEach(([c, r], i) => {
          if (i === 0) {
            ctx.moveTo(cellX(c), cellY(r));
          } else {
            ctx.lineTo(cellX(c), cellY(r));
          }
        });
        ctx.stroke();
        ctx.restore();
        const [ec, er] = sim[sim.length - 1];
        if (blocked(ec, er)) {
          ctx.strokeStyle = `rgba(${INK},0.8)`;
          ctx.beginPath();
          ctx.moveTo(cellX(ec) - 6, cellY(er) - 6);
          ctx.lineTo(cellX(ec) + 6, cellY(er) + 6);
          ctx.moveTo(cellX(ec) + 6, cellY(er) - 6);
          ctx.lineTo(cellX(ec) - 6, cellY(er) + 6);
          ctx.stroke();
        }
      }

      // Path driven so far.
      const k = fs.step;
      const from = states[k];
      const to = states[k + 1];
      const rx = lerp(cellX(from[0]), cellX(to[0]), fs.move);
      const ry = lerp(cellY(from[1]), cellY(to[1]), fs.move);
      ctx.strokeStyle = `rgba(${INK},0.8)`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cellX(states[0][0]), cellY(states[0][1]));
      for (let i = 1; i <= k; i++) {
        ctx.lineTo(cellX(states[i][0]), cellY(states[i][1]));
      }
      ctx.lineTo(rx, ry);
      ctx.stroke();

      // Most-visited branch: the plan.
      if (plan.length > 1) {
        const alpha = fs.committed ? 1 : 0.45;
        ctx.strokeStyle = `rgba(${tint},${alpha})`;
        ctx.lineWidth = fs.committed ? 3 : 2;
        ctx.beginPath();
        ctx.moveTo(rx, ry);
        for (let i = 1; i < plan.length; i++) {
          if (i === 1 && fs.move > 0) {
            continue;
          }
          ctx.lineTo(cellX(plan[i].c), cellY(plan[i].r));
        }
        ctx.stroke();
      }

      // Robot: a triangle pointing the way it is going.
      let heading = -Math.PI / 2;
      if (fs.move > 0 || fs.committed) {
        heading = Math.atan2(cellY(to[1]) - cellY(from[1]), cellX(to[0]) - cellX(from[0]));
      }
      ctx.save();
      ctx.translate(rx, ry);
      ctx.rotate(heading + Math.PI / 2);
      ctx.fillStyle = `rgb(${INK})`;
      ctx.beginPath();
      ctx.moveTo(0, -13);
      ctx.lineTo(10, 10);
      ctx.lineTo(0, 5);
      ctx.lineTo(-10, 10);
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      label(ctx, "actions: L \u00b7 F \u00b7 R", GX, GY + 26, 0.5);
    }

    function drawTree(root, simPath, fs) {
      const nodes = layoutTree(root);
      const onPlan = new Set();
      let n = root;
      while (n) {
        onPlan.add(n);
        n = bestChild(n);
      }
      const onSim = new Set(fs.searching ? simPath : []);
      const total = Math.max(root.n, 1);

      label(ctx, "search tree", TX0, TY0 - 30, 0.5);
      label(ctx, "sims " + root.n, TX1, TY0 - 30, 0.5, "right");

      for (const m of nodes) {
        if (!m.parent) {
          continue;
        }
        const share = m.n / total;
        let colour = `rgba(${INK},${0.12 + 0.5 * Math.sqrt(share)})`;
        let width = 0.8 + 4 * share;
        if (onSim.has(m)) {
          colour = `rgba(${INK},0.95)`;
          width = Math.max(width, 1.6);
        }
        if (onPlan.has(m) && !fs.searching) {
          colour = `rgba(${tint},1)`;
          width += 1;
        } else if (onPlan.has(m)) {
          colour = `rgba(${tint},${0.4 + 0.5 * Math.sqrt(share)})`;
        }
        ctx.strokeStyle = colour;
        ctx.lineWidth = width;
        ctx.beginPath();
        ctx.moveTo(m.parent.px, m.parent.py);
        ctx.lineTo(m.px, m.py);
        ctx.stroke();
        if (m.parent === root) {
          const lx = lerp(m.parent.px, m.px, 0.45);
          const ly = lerp(m.parent.py, m.py, 0.45);
          ctx.fillStyle = "#0b0b0b";
          ctx.fillRect(lx - 9, ly - 9, 18, 18);
          label(ctx, "LFR"[m.a], lx, ly + 4, 0.85, "center");
        }
      }
      for (const m of nodes) {
        const share = m.n / total;
        if (m.dead) {
          ctx.strokeStyle = `rgba(${INK},0.45)`;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(m.px - 4, m.py - 4);
          ctx.lineTo(m.px + 4, m.py + 4);
          ctx.moveTo(m.px + 4, m.py - 4);
          ctx.lineTo(m.px - 4, m.py + 4);
          ctx.stroke();
          continue;
        }
        const rad = 2.6 + 6 * Math.sqrt(share);
        ctx.fillStyle = "#0c0c0c";
        ctx.strokeStyle = `rgba(${INK},${0.35 + 0.5 * Math.sqrt(share)})`;
        if (onPlan.has(m)) {
          ctx.strokeStyle = `rgba(${tint},1)`;
        }
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(m.px, m.py, rad, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        if (onPlan.has(m)) {
          ctx.fillStyle = `rgba(${tint},${0.5 + 0.3 * Math.sin(t * 4)})`;
          ctx.beginPath();
          ctx.arc(m.px, m.py, rad * 0.55, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      label(ctx, "bigger = visited more", TX0, 540, 0.35);
    }

    function update(dt) {
      progress = scrollProgress(section);
      t += dt;
    }

    function render() {
      ctx.clearRect(0, 0, W, H);
      const fs = frameState(progress);
      const [c, r] = states[fs.step];
      const { root, last } = runMCTS(c, r, fs.sims, 11 + fs.step);
      const plan = [];
      let n = root;
      while (n) {
        plan.push(n);
        n = bestChild(n);
      }
      let sim = null;
      if (last) {
        sim = last.path.map((m) => [m.c, m.r]).concat(last.roll);
      }
      drawGrid(fs, plan, sim);
      drawTree(root, last ? last.path : [], fs);
      drawBar(ctx, progress, MARKS, tint);
    }

    return { update, render, canvas };
  }

  // =====================================================================
  // Scene 2: planning while driving. Plans take time; obstacles pop up closer and closer.
  // =====================================================================
  function sceneLate(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section.closest(".project"));

    const MARKS = [
      { at: 0, text: "early warning" },
      { at: 0.3, text: "less warning" },
      { at: 0.55, text: "MCTS too late", bad: true },
    ];
    const CAR_SX = 230;
    const ROAD_Y = 236;
    const LANE = 60;
    const T_PLAN = 0.42;
    const SIDE_SPEED = 250;
    const STRIP_Y = 412;

    const rand = mulberry32(7);
    let progress = 0;
    let t = 0;
    let x = 0;
    let y = -LANE;
    let targetY = -LANE;
    let crash = 0;
    let crashAt = null;
    let nextObs = 760;
    let obstacles = [];
    let cycles = [];
    let cycle = { t0: 0, x0: 0 };

    function warning(p) {
      return lerp(640, 230, smooth(span(p, 0.05, 0.8)));
    }

    function speed(p) {
      return lerp(270, 330, smooth(span(p, 0.05, 0.8)));
    }

    function update(dt) {
      progress = scrollProgress(section);
      t += dt;
      if (crash > 0) {
        crash -= dt;
        return;
      }
      const d = warning(progress);
      const v = speed(progress);
      x += v * dt;

      while (nextObs < x + 1500) {
        obstacles.push({ x: nextObs, lane: 0, seenT: null, seenX: null, actX: null, hit: false });
        nextObs += 470 + rand() * 220;
      }
      for (const o of obstacles) {
        if (o.seenT === null && o.x - x <= d) {
          o.seenT = t;
          o.seenX = x;
          o.lane = Math.sign(targetY);
          o.warn = d;
        }
      }

      // The plan that finishes now only knows what was seen when it started.
      if (t - cycle.t0 >= T_PLAN) {
        for (const o of obstacles) {
          if (o.seenT !== null && o.seenT <= cycle.t0 && o.actX === null && o.x > x) {
            o.actX = x;
            if (o.lane === Math.sign(targetY)) {
              targetY = -targetY;
            }
          }
        }
        cycles.push({ x0: cycle.x0, x1: x });
        cycle = { t0: t, x0: x };
      }

      const dy = targetY - y;
      y += Math.sign(dy) * Math.min(Math.abs(dy), SIDE_SPEED * dt);

      for (const o of obstacles) {
        if (!o.hit && Math.abs(o.x - x) < 34 && Math.abs(y - o.lane * LANE) < 40) {
          o.hit = true;
          crash = 0.9;
          crashAt = { x: o.x, y: o.lane * LANE, t };
          // Brake hard, then carry on past it in the other lane.
          targetY = -o.lane * LANE;
          y = targetY;
          if (o.actX === null) {
            o.actX = x;
          }
        }
      }
      obstacles = obstacles.filter((o) => o.x > x - 900);
      cycles = cycles.filter((c) => c.x1 > x - 900);
    }

    const sx = (wx) => CAR_SX + (wx - x);

    function drawRoad(d) {
      ctx.strokeStyle = `rgba(${INK},0.35)`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, ROAD_Y - 2 * LANE);
      ctx.lineTo(W, ROAD_Y - 2 * LANE);
      ctx.moveTo(0, ROAD_Y + 2 * LANE);
      ctx.lineTo(W, ROAD_Y + 2 * LANE);
      ctx.stroke();
      ctx.save();
      ctx.setLineDash([22, 26]);
      ctx.lineDashOffset = x % 48;
      ctx.strokeStyle = `rgba(${INK},0.18)`;
      ctx.beginPath();
      ctx.moveTo(0, ROAD_Y);
      ctx.lineTo(W, ROAD_Y);
      ctx.stroke();
      ctx.restore();

      // Sensor range: everything past it is unknown.
      const edge = CAR_SX + d;
      const fog = ctx.createLinearGradient(edge, 0, edge + 80, 0);
      fog.addColorStop(0, "rgba(10,10,10,0.55)");
      fog.addColorStop(1, "rgba(10,10,10,0.92)");
      ctx.fillStyle = fog;
      ctx.fillRect(edge, ROAD_Y - 2 * LANE - 1, W - edge, 4 * LANE + 2);
      ctx.save();
      ctx.setLineDash([3, 5]);
      ctx.strokeStyle = `rgba(${INK},0.5)`;
      ctx.beginPath();
      ctx.moveTo(edge, ROAD_Y - 2 * LANE - 16);
      ctx.lineTo(edge, ROAD_Y + 2 * LANE);
      ctx.stroke();
      ctx.restore();
      label(ctx, "sensor range", edge + 8, ROAD_Y - 2 * LANE - 8, 0.55);
    }

    function drawBox(px, py, alpha) {
      ctx.fillStyle = "#151515";
      ctx.fillRect(px - 20, py - 20, 40, 40);
      hatchRect(ctx, px - 20, py - 20, 40, 40, INK, 0.4 * alpha, 6);
      ctx.strokeStyle = `rgba(${INK},${0.8 * alpha})`;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(px - 20, py - 20, 40, 40);
    }

    function drawCar(px, py, heading) {
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(heading);
      ctx.fillStyle = "#0c0c0c";
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 1.6;
      ctx.fillRect(-24, -13, 48, 26);
      ctx.strokeRect(-24, -13, 48, 26);
      ctx.fillStyle = `rgb(${INK})`;
      for (const [wx, wy] of [[-15, -16], [15, -16], [-15, 16], [15, 16]]) {
        ctx.fillRect(wx - 6, wy - 3, 12, 6);
      }
      ctx.fillRect(10, -8, 8, 16);
      ctx.restore();
    }

    function render() {
      ctx.clearRect(0, 0, W, H);
      const d = warning(progress);
      drawRoad(d);

      // Obstacles: only drawn once seen.
      for (const o of obstacles) {
        if (o.seenT === null || o.hit && crash <= 0) {
          continue;
        }
        drawBox(sx(o.x), ROAD_Y + o.lane * LANE, 1);
      }

      // After MCTS falls behind: where an instant plan would have gone.
      if (progress >= MARKS[2].at) {
        for (const o of obstacles) {
          if (o.seenX === null || o.x < x - 600) {
            continue;
          }
          const y0 = ROAD_Y + o.lane * LANE;
          const y1 = ROAD_Y - o.lane * LANE;
          const run = 330 * (2 * LANE) / SIDE_SPEED;
          ctx.save();
          ctx.setLineDash([3, 5]);
          ctx.strokeStyle = `rgba(${tint},0.75)`;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(sx(o.seenX), y0);
          ctx.bezierCurveTo(sx(o.seenX + run * 0.5), y0, sx(o.seenX + run * 0.5), y1, sx(o.seenX + run), y1);
          ctx.lineTo(sx(o.x + 80), y1);
          ctx.stroke();
          ctx.restore();
          label(ctx, "if planned instantly", sx(o.seenX) + 4, y1 + (o.lane < 0 ? 36 : -26), 0.7);
        }
      }

      // The plan clock: each block is one MCTS replan, laid out where the car was.
      label(ctx, "MCTS replans", 40, STRIP_Y - 12, 0.5);
      const all = cycles.concat([{ x0: cycle.x0, x1: x, live: true }]);
      for (const c of all) {
        const a = sx(c.x0) + 1;
        const b = sx(c.x1) - 1;
        if (b < 0 || b <= a) {
          continue;
        }
        ctx.strokeStyle = `rgba(${INK},${c.live ? 0.8 : 0.3})`;
        ctx.lineWidth = 1;
        ctx.strokeRect(a, STRIP_Y, b - a, 14);
        if (c.live) {
          ctx.fillStyle = `rgba(${INK},0.12)`;
          ctx.fillRect(a, STRIP_Y, b - a, 14);
        }
      }
      for (const o of obstacles) {
        if (o.seenX === null) {
          continue;
        }
        const a = sx(o.seenX);
        const late = o.actX === null ? x : o.actX;
        const b = sx(late);
        const yb = STRIP_Y + 30;
        if (o.hit) {
          hatchRect(ctx, a, yb - 5, Math.max(b - a, 2), 10, INK, 0.8, 4);
        } else {
          ctx.fillStyle = `rgba(${tint},0.8)`;
          ctx.fillRect(a, yb - 2, Math.max(b - a, 2), 4);
        }
        ctx.strokeStyle = `rgba(${INK},0.8)`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(a, STRIP_Y - 4);
        ctx.lineTo(a, yb + 8);
        ctx.stroke();
        label(ctx, "seen", a + 4, yb + 24, 0.6);
        if (o.actX !== null && !o.hit) {
          ctx.beginPath();
          ctx.moveTo(b, STRIP_Y - 4);
          ctx.lineTo(b, yb + 8);
          ctx.stroke();
          label(ctx, "reacts", b + 4, yb + 24, 0.6);
        }
        // Mark the box's position on the strip so the gap reads against it.
        ctx.strokeStyle = `rgba(${INK},0.35)`;
        ctx.beginPath();
        ctx.moveTo(sx(o.x), STRIP_Y - 4);
        ctx.lineTo(sx(o.x), yb + 8);
        ctx.stroke();
        label(ctx, "box", sx(o.x) + 4, yb + 24, 0.35);
      }

      // Car.
      const heading = clamp((targetY - y) / 140, -0.4, 0.4);
      drawCar(CAR_SX, ROAD_Y + y, crash > 0 ? 0 : heading);

      // Crash burst.
      if (crashAt && t - crashAt.t < 1.1) {
        const k = (t - crashAt.t) / 1.1;
        const cx = sx(crashAt.x);
        const cy = ROAD_Y + crashAt.y;
        ctx.strokeStyle = `rgba(${INK},${0.9 * (1 - k)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, 24 + 40 * k, 0, Math.PI * 2);
        ctx.stroke();
        label(ctx, "\u2715 crash", cx, cy - 46 - 10 * k, 0.95 * (1 - k * 0.6), "center");
      }

      // Is the planner thinking?
      const dots = ".".repeat(1 + (Math.floor(t * 5) % 3));
      label(ctx, "thinking" + dots, CAR_SX - 24, ROAD_Y + y - 26, 0.6);

      drawBar(ctx, progress, MARKS, tint);
    }

    return { update, render, canvas };
  }

  // =====================================================================
  // Scene 3: learn MCTS's next step as a flow, then chain it. No tree online.
  // =====================================================================
  function sceneFlow(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section.closest(".project"));

    const MARKS = [
      { at: 0, text: "learn 1 step" },
      { at: 0.22, text: "flow" },
      { at: 0.4, text: "chain \u00d76" },
      { at: 0.86, text: "no tree" },
    ];
    const STEPS = 6;
    const K = 60;
    const RX = 470;
    const RY = 318;
    const DX = 112;
    const DY = 44;
    const EPS = 9;
    const OBS = { k: 3, j: 0 };

    // MCTS-like next-step weights: stay clear of the box, stay near the middle.
    function cost(k, j) {
      const near = Math.exp(-((k - OBS.k) ** 2) / 1.1) * Math.exp(-((j - OBS.j) ** 2) / 0.7);
      return 8 * near + 0.12 * j * j;
    }

    function weights(k, j) {
      const w = [-1, 0, 1].map((a) => Math.exp(-cost(k + 1, j + a) / 0.45));
      const s = w[0] + w[1] + w[2];
      return w.map((v) => v / s);
    }

    const rand = mulberry32(3);
    const parts = [];
    for (let i = 0; i < K; i++) {
      const pts = [[RX + EPS * gauss(rand), RY + EPS * gauss(rand)]];
      const roots = [pts[0]];
      let j = 0;
      for (let k = 0; k < STEPS; k++) {
        const prev = pts[k];
        const root = k === 0 ? prev : [prev[0] + 0.6 * EPS * gauss(rand), prev[1] + 0.6 * EPS * gauss(rand)];
        roots.push(root);
        const w = weights(k, j);
        const u = rand();
        let a = 1;
        if (u < w[0]) {
          a = -1;
        } else if (u < w[0] + w[1]) {
          a = 0;
        }
        j += a;
        pts.push([RX + (k + 1) * DX + 3 * gauss(rand), RY + j * DY + 4 * gauss(rand)]);
      }
      // Smooth tangents through the waypoints, so each path reads as one feasible curve.
      const tans = pts.map((q, k) => {
        const a = pts[Math.max(k - 1, 0)];
        const b = pts[Math.min(k + 1, pts.length - 1)];
        const steps = Math.min(k + 1, pts.length - 1) - Math.max(k - 1, 0);
        return [(b[0] - a[0]) / steps, (b[1] - a[1]) / steps];
      });
      parts.push({ pts, roots, tans });
    }

    const net = makeNet([2, 4, 4, 1], 96, 300, 318, 56, 10);
    let progress = 0;
    let t = 0;
    let flashClock = 0;

    // Segment k of a particle's path at fraction s.
    function seg(part, k, s) {
      const a = part.roots[k];
      const b = part.pts[k + 1];
      const ta = part.tans[k];
      const tb = part.tans[k + 1];
      const c1 = [a[0] + ta[0] / 3, a[1] + ta[1] / 3];
      const c2 = [b[0] - tb[0] / 3, b[1] - tb[1] / 3];
      const m = 1 - s;
      return [
        m * m * m * a[0] + 3 * m * m * s * c1[0] + 3 * m * s * s * c2[0] + s * s * s * b[0],
        m * m * m * a[1] + 3 * m * m * s * c1[1] + 3 * m * s * s * c2[1] + s * s * s * b[1],
      ];
    }

    // How many steps (fractional) the particles have flowed.
    function flowed(p) {
      if (p < 0.22) {
        return 0;
      }
      if (p < 0.4) {
        return smooth(span(p, 0.24, 0.38));
      }
      return 1 + (STEPS - 1) * span(p, 0.42, 0.84);
    }

    function update(dt) {
      progress = scrollProgress(section);
      t += dt;
      flashClock += dt;
      // While learning, weight updates wash over the network.
      if (progress < 0.22 && flashClock > 0.5) {
        flashClock = 0;
        for (let g = 0; g < net.flash.length; g++) {
          net.flash[g] = 1;
        }
      }
      for (let g = 0; g < net.flash.length; g++) {
        net.flash[g] = Math.max(0, net.flash[g] - dt * (1.6 + g * 0.4));
      }
    }

    function render() {
      ctx.clearRect(0, 0, W, H);
      const p = progress;
      const f = flowed(p);

      // Network: inputs (state, root) -> control.
      const learning = p < 0.22;
      drawNet(ctx, net, t, { glow: learning ? 0.45 : 1, colour: tint, forward: !learning || true });
      const ins = net.layers[0];
      label(ctx, "state x", ins[0].x - 18, ins[0].y + 4, 0.7, "right");
      label(ctx, "root x\u2080", ins[1].x - 18, ins[1].y + 4, 0.7, "right");
      const out = net.layers[net.layers.length - 1][0];
      label(ctx, "control u", out.x, out.y + 34, 0.7, "center");
      label(ctx, learning ? "learning from MCTS" : "flow network", 70, 170, 0.5);
      wire(ctx, [out.x + 12, out.y], [RX - 26, RY], t, 0.45, tint, -40);

      // The box to steer around.
      const ox = RX + OBS.k * DX;
      const oy = RY + OBS.j * DY;
      ctx.fillStyle = "#151515";
      ctx.fillRect(ox - 22, oy - 22, 44, 44);
      hatchRect(ctx, ox - 22, oy - 22, 44, 44, INK, 0.4, 6);
      ctx.strokeStyle = `rgba(${INK},0.75)`;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ox - 22, oy - 22, 44, 44);

      // MCTS's depth-1 children: where the tree sends its visits from x0.
      const wt = weights(0, 0);
      const treeAlpha = lerp(1, 0.12, span(p, 0.2, 0.3));
      for (let a = -1; a <= 1; a++) {
        const cx = RX + DX;
        const cy = RY + a * DY;
        const share = wt[a + 1];
        ctx.strokeStyle = `rgba(${INK},${treeAlpha * (0.25 + 0.6 * share)})`;
        ctx.lineWidth = 1 + 4 * share;
        ctx.beginPath();
        ctx.moveTo(RX, RY);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.strokeStyle = `rgba(${tint},${treeAlpha})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(cx, cy, 5 + 15 * Math.sqrt(share), 0, Math.PI * 2);
        ctx.stroke();
      }
      if (treeAlpha > 0.5) {
        label(ctx, "MCTS next step", RX + DX, RY - DY - 30, 0.8 * treeAlpha, "center");
      }

      // Noise ball around the root.
      ctx.save();
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = `rgba(${INK},0.5)`;
      ctx.beginPath();
      ctx.arc(RX, RY, EPS * 2.4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      label(ctx, "x\u2080 + noise", RX, RY + 46, 0.6, "center");

      // Trails, then particles.
      const whole = Math.floor(f);
      const frac = f - whole;
      const done = p >= 0.86;
      ctx.lineWidth = 1;
      for (const part of parts) {
        ctx.strokeStyle = done ? `rgba(${tint},0.28)` : `rgba(${INK},0.14)`;
        ctx.beginPath();
        ctx.moveTo(part.roots[0][0], part.roots[0][1]);
        for (let k = 0; k < Math.min(whole, STEPS); k++) {
          for (let s = 1; s <= 10; s++) {
            const q = seg(part, k, s / 10);
            ctx.lineTo(q[0], q[1]);
          }
        }
        if (whole < STEPS && frac > 0) {
          for (let s = 1; s <= 10; s++) {
            const q = seg(part, whole, (s / 10) * frac);
            ctx.lineTo(q[0], q[1]);
          }
        }
        ctx.stroke();
      }
      for (const part of parts) {
        let q = part.pts[0];
        if (whole >= STEPS) {
          q = part.pts[STEPS];
        } else if (f > 0) {
          q = seg(part, whole, frac);
        }
        ctx.fillStyle = `rgba(${tint},0.95)`;
        ctx.beginPath();
        ctx.arc(q[0], q[1], 2.6, 0, Math.PI * 2);
        ctx.fill();
      }

      // During the chain: each endpoint becomes a fresh, slightly noisy root.
      if (p >= 0.4 && whole >= 1 && whole < STEPS) {
        const k = whole;
        const fade = 1 - frac;
        ctx.strokeStyle = `rgba(${INK},${0.35 * fade})`;
        for (const part of parts) {
          ctx.beginPath();
          ctx.arc(part.roots[k][0], part.roots[k][1], 5, 0, Math.PI * 2);
          ctx.stroke();
        }
        label(ctx, "new root + noise", RX + k * DX, RY + 3 * DY + 34, 0.6 * fade + 0.2, "center");
      }
      if (p >= 0.4) {
        const shown = Math.min(Math.max(whole, 1), STEPS);
        label(ctx, "step " + shown + "/" + STEPS, 1160, 90, 0.5, "right");
      }
      if (done) {
        label(ctx, K + " paths \u00b7 all at once \u00b7 no tree", 1160, 540, 0.85, "right");
      }

      drawBar(ctx, p, MARKS, tint);
    }

    return { update, render, canvas };
  }

  // =====================================================================
  // Scene 4: modes on the car. Particles split around the box; the best mode is followed.
  // =====================================================================
  function sceneModes(section) {
    const canvas = section.querySelector("canvas");
    const SW = 1200;
    const SH = 340;
    const ctx = setupCanvasSized(canvas, SW, SH);
    const tint = tintOf(section.closest(".project"));

    const MARKS = [
      { at: 0, text: "follow ref" },
      { at: 0.2, text: "box seen" },
      { at: 0.27, text: "modes" },
      { at: 0.35, text: "rank \u00b7 go" },
      { at: 0.8, text: "back on ref" },
    ];
    const REF_Y = 212;
    const BOX_X = 640;
    const SIDE = 64;
    const SEE = 352;
    const K = 40;
    const HORIZON = 330;
    const REPLAN = 0.32;

    let progress = 0;
    let t = 0;
    let replans = 0;
    let clock = 0;

    function bump(xw) {
      return smooth(span(xw, BOX_X - 190, BOX_X - 70)) * (1 - smooth(span(xw, BOX_X + 70, BOX_X + 200)));
    }

    function carX(p) {
      return lerp(80, 1120, p);
    }

    function carY(xw) {
      return REF_Y - SIDE * bump(xw);
    }

    function particles(cx, cy, seed, seen) {
      const rand = mulberry32(seed);
      const out = [];
      for (let i = 0; i < K; i++) {
        let side = 0;
        if (seen && cx < BOX_X - 110) {
          side = rand() < 0.55 ? -1 : 1;
        } else if (seen && cx < BOX_X + 60) {
          side = -1;
        }
        const spread = 8 + 22 * rand();
        const reach = 0.8 + 0.4 * rand();
        const pts = [];
        let dead = false;
        const wob = gauss(rand);
        for (let s = 0; s <= 12; s++) {
          const xw = cx + (HORIZON * s) / 12;
          const goal = REF_Y + side * SIDE * reach * bump(xw);
          const blend = smooth(clamp((xw - cx) / 120, 0, 1));
          const yw = lerp(cy, goal, blend) + wob * spread * (s / 12);
          pts.push([xw, yw]);
          if (Math.abs(xw - BOX_X) < 26 && Math.abs(yw - REF_Y) < 30) {
            dead = true;
          }
        }
        out.push({ pts, side, dead });
      }
      return out;
    }

    function update(dt) {
      progress = scrollProgress(section);
      t += dt;
      clock += dt;
      if (clock > REPLAN) {
        clock = 0;
        replans += 1;
      }
    }

    function render() {
      ctx.clearRect(0, 0, SW, SH);
      const p = progress;
      const cx = carX(p);
      const cy = carY(cx);
      const seen = cx >= BOX_X - SEE;
      const ranked = p >= MARKS[3].at;

      // Road and reference.
      ctx.strokeStyle = `rgba(${INK},0.3)`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, REF_Y - 110);
      ctx.lineTo(SW, REF_Y - 110);
      ctx.moveTo(0, REF_Y + 100);
      ctx.lineTo(SW, REF_Y + 100);
      ctx.stroke();
      ctx.save();
      ctx.setLineDash([8, 8]);
      ctx.strokeStyle = `rgba(${INK},0.3)`;
      ctx.beginPath();
      ctx.moveTo(0, REF_Y);
      ctx.lineTo(SW, REF_Y);
      ctx.stroke();
      ctx.restore();
      label(ctx, "reference", 40, REF_Y + 20, 0.4);

      // Box: hidden until the car is close enough to see it.
      if (seen) {
        ctx.fillStyle = "#151515";
        ctx.fillRect(BOX_X - 20, REF_Y - 20, 40, 40);
        hatchRect(ctx, BOX_X - 20, REF_Y - 20, 40, 40, INK, 0.45, 6);
        ctx.strokeStyle = `rgba(${INK},0.85)`;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(BOX_X - 20, REF_Y - 20, 40, 40);
      }

      // Path driven so far.
      ctx.strokeStyle = `rgba(${INK},0.75)`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let xw = 80; xw <= cx; xw += 6) {
        if (xw === 80) {
          ctx.moveTo(xw, carY(xw));
        } else {
          ctx.lineTo(xw, carY(xw));
        }
      }
      ctx.stroke();

      // This replan's flow particles.
      const set = particles(cx, cy, 100 + replans, seen);
      const modes = { "-1": [], "0": [], "1": [] };
      for (const q of set) {
        const live = !q.dead;
        let colour = `rgba(${INK},0.35)`;
        if (q.dead) {
          colour = `rgba(${INK},0.08)`;
        } else if (!seen || cx >= BOX_X - 110) {
          colour = `rgba(${tint},0.5)`;
        } else if (ranked && q.side === -1) {
          colour = `rgba(${tint},0.7)`;
        } else if (!ranked && p >= MARKS[2].at) {
          colour = q.side === -1 ? `rgba(${INK},0.5)` : `rgba(${INK},0.28)`;
        }
        ctx.strokeStyle = colour;
        ctx.lineWidth = 1;
        ctx.beginPath();
        q.pts.forEach(([a, b], i) => {
          if (i === 0) {
            ctx.moveTo(a, b);
          } else {
            ctx.lineTo(a, b);
          }
        });
        ctx.stroke();
        if (live) {
          modes[String(q.side)].push(q);
        }
      }

      // Mode labels at the end of each live cluster.
      if (seen && cx < BOX_X - 110 && p >= MARKS[2].at) {
        for (const side of [-1, 1]) {
          const group = modes[String(side)];
          if (!group.length) {
            continue;
          }
          // Label each mode where it passes the box.
          let idx = 0;
          for (let s = 0; s <= 12; s++) {
            if (Math.abs(group[0].pts[s][0] - BOX_X) < Math.abs(group[0].pts[idx][0] - BOX_X)) {
              idx = s;
            }
          }
          let ey = 0;
          for (const q of group) {
            ey += q.pts[idx][1];
          }
          ey /= group.length;
          const ex = BOX_X + 34;
          const best = side === -1;
          let text = best ? "mode A" : "mode B";
          if (ranked && best) {
            text = "\u2605 mode A";
          }
          const alpha = ranked && !best ? 0.4 : 0.85;
          label(ctx, text, ex, ey + (best ? -18 : 28), alpha);
        }
      }

      // The car, heading along its path.
      const ahead = carY(cx + 8);
      const heading = Math.atan2(ahead - cy, 8);
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(heading);
      ctx.fillStyle = "#0c0c0c";
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 1.6;
      ctx.fillRect(-22, -12, 44, 24);
      ctx.strokeRect(-22, -12, 44, 24);
      ctx.fillStyle = `rgb(${INK})`;
      for (const [wx, wy] of [[-14, -15], [14, -15], [-14, 15], [14, 15]]) {
        ctx.fillRect(wx - 6, wy - 3, 12, 6);
      }
      ctx.restore();

      label(ctx, "replans 10\u00d7 / s", SW - 40, 84, 0.4, "right");
      drawBar(ctx, p, MARKS, tint, SW);
    }

    return { update, render, canvas };
  }

  // ---------- run ----------
  const scenes = [];
  const pick = (name) => document.querySelector(`#fmcts [data-scene="${name}"]`);
  if (pick("fm-tree")) {
    scenes.push(sceneTree(pick("fm-tree")));
  }
  if (pick("fm-late")) {
    scenes.push(sceneLate(pick("fm-late")));
  }
  if (pick("fm-flow")) {
    scenes.push(sceneFlow(pick("fm-flow")));
  }
  if (pick("fm-modes")) {
    scenes.push(sceneModes(pick("fm-modes")));
  }
  runScenes(scenes);
})();
