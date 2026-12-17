// SURF (physics-informed neural ODEs): four pinned, scroll-driven canvas scenes.
//  1. "Physics built in": a black-box network vs a Lagrangian network on a chaotic double
//     pendulum. Real rollouts of the two trained models; scrolling plays 30 s of time and the
//     real energy traces draw underneath (black box leaks energy, the LNN stays bounded).
//  2. "Mapping chaos": a forced Duffing oscillator, then the real 61k-point regime atlas as a
//     cube that turns head-on, with a damping lever swept by scroll.
//  3. "Learning the vector field": a neural ODE's field over the Duffing phase space goes from
//     scrambled to the true double well (illustrative), then phase portraits of three regimes.
//  4. "The cylinder wake": real lattice-Boltzmann vorticity as Re rises through the Hopf
//     bifurcation, the real POD orbit, and measured growth rates with the onset estimates.

(() => {
  const {
    W, INK, clamp, lerp, smooth, tintOf, setupCanvas, scrollProgress,
    makeNet, drawNet, label, wire, runScenes,
  } = window.SiteDraw;
  const BAD = "196,118,118";
  const ASSETS = "assets/neural-ode/";

  function fadeNet(net, dt) {
    for (let g = 0; g < net.flash.length; g++) {
      net.flash[g] = Math.max(0, net.flash[g] - dt * 1.6);
    }
  }

  // Like label(), but keeps the case, for maths and Greek letters (label() uppercases).
  function mono(ctx, text, x, y, alpha = 0.55, align = "left", size = 12) {
    ctx.font = `${size}px "Space Mono", monospace`;
    ctx.textAlign = align;
    ctx.fillStyle = `rgba(${INK},${alpha})`;
    ctx.fillText(text, x, y);
  }

  function box(ctx, x, y, w, h, text, colour, alpha = 0.8) {
    ctx.fillStyle = "#0c0c0c";
    ctx.strokeStyle = `rgba(${colour},${alpha})`;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 5);
    ctx.fill();
    ctx.stroke();
    label(ctx, text, x + w / 2, y + h / 2 + 4, alpha, "center");
  }

  function curve(ctx, pts, colour, width, dash) {
    ctx.save();
    if (dash) {
      ctx.setLineDash(dash);
    }
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.stroke();
    ctx.restore();
  }

  // ======== Scene 1: black box vs Lagrangian network on a double pendulum ========
  function sceneLNN(section, data) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    const T_END = (data.true.length - 1) * data.dt;
    const blackNet = makeNet([2, 4, 4, 1], 70, 250, 170, 44, 9);
    const lagNet = makeNet([2, 4, 4, 1], 890, 1070, 140, 44, 9);
    let progress = 0;
    let t = 0;
    let clock = 0;

    function update(dt) {
      progress = scrollProgress(section);
      clock += dt;
      // Scrolling moves time through the 30 s rollout; ease toward it.
      t += (progress * T_END - t) * Math.min(1, dt * 6);
      fadeNet(blackNet, dt);
      fadeNet(lagNet, dt);
    }

    function frameAt(series, time) {
      const i = clamp(time / data.dt, 0, series.length - 1);
      const a = series[Math.floor(i)];
      const b = series[Math.min(Math.floor(i) + 1, series.length - 1)];
      const f = i - Math.floor(i);
      return [lerp(a[0], b[0], f), lerp(a[1], b[1], f)];
    }

    function pendulum(cx, cy, series, colour) {
      const L = 92;
      const pos = (time) => {
        const [a, b] = frameAt(series, time);
        const x1 = cx + L * Math.sin(a);
        const y1 = cy + L * Math.cos(a);
        return [x1, y1, x1 + L * Math.sin(b), y1 + L * Math.cos(b)];
      };
      // Trail of the lower bob.
      const trail = [];
      for (let k = 60; k >= 0; k--) {
        const time = t - k * 0.025;
        if (time >= 0) {
          const p = pos(time);
          trail.push([p[2], p[3], k]);
        }
      }
      for (let i = 1; i < trail.length; i++) {
        ctx.strokeStyle = `rgba(${colour},${0.5 * (1 - trail[i][2] / 60)})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(trail[i - 1][0], trail[i - 1][1]);
        ctx.lineTo(trail[i][0], trail[i][1]);
        ctx.stroke();
      }
      const [x1, y1, x2, y2] = pos(t);
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.fillStyle = "#0c0c0c";
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 2;
      for (const [x, y, r] of [[x1, y1, 7], [x2, y2, 8]]) {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.fillStyle = `rgb(${colour})`;
      ctx.beginPath();
      ctx.arc(x2, y2, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = `rgba(${INK},0.6)`;
      ctx.fillRect(cx - 14, cy - 2, 28, 3);
    }

    function energyPlot() {
      const x0 = 90;
      const x1 = 1110;
      const y0 = 530;
      const y1 = 400;
      const px = (time) => lerp(x0, x1, time / T_END);
      const py = (e) => lerp(y0, y1, (e + 27) / 6.6);
      ctx.strokeStyle = `rgba(${INK},0.25)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y1 - 6);
      ctx.lineTo(x0, y0);
      ctx.lineTo(x1, y0);
      ctx.stroke();
      label(ctx, "energy", x0, y1 - 14, 0.45);
      label(ctx, "time \u2192", x1, y0 + 18, 0.4, "right");
      const n = Math.floor(t / data.dt);
      const series = [
        [data.E_true, `rgba(${INK},0.8)`, 1.5, "true"],
        [data.E_blackbox, `rgb(${BAD})`, 2, "MLP"],
        [data.E_lnn, `rgb(${tint})`, 2, "LNN"],
      ];
      for (const [E, colour, width, name] of series) {
        const pts = [];
        for (let i = 0; i <= n; i += 2) {
          pts.push([px(i * data.dt), py(E[i])]);
        }
        curve(ctx, pts, colour, width);
        if (n > 20) {
          const [x, y] = pts[pts.length - 1];
          ctx.fillStyle = colour;
          ctx.beginPath();
          ctx.arc(x, y, 3.5, 0, Math.PI * 2);
          ctx.fill();
          if (name !== "true") {
            label(ctx, name, x + 10, y + (name === "LNN" ? -8 : 14), 0.85);
          }
        }
      }
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      // Black box: state -> acceleration directly.
      drawNet(ctx, blackNet, clock, { glow: 0.8, colour: BAD, forward: true });
      label(ctx, "plain MLP", 70, 70, 0.6);
      label(ctx, "angle", 52, blackNet.layers[0][0].y + 4, 0.45, "right");
      label(ctx, "speed", 52, blackNet.layers[0][1].y + 4, 0.45, "right");
      const bOut = blackNet.layers[3][0];
      label(ctx, "accel", bOut.x + 18, bOut.y + 4, 0.55);
      wire(ctx, [bOut.x + 60, bOut.y], [380, 150], clock, 0.3, BAD, -20);

      // LNN: state -> scalar L -> Euler-Lagrange -> acceleration.
      drawNet(ctx, lagNet, clock, { glow: 0.9, colour: tint, forward: true });
      label(ctx, "Lagrangian network", 890, 50, 0.6);
      label(ctx, "angle", 872, lagNet.layers[0][0].y + 4, 0.45, "right");
      label(ctx, "speed", 872, lagNet.layers[0][1].y + 4, 0.45, "right");
      const lOut = lagNet.layers[3][0];
      label(ctx, "L", lOut.x + 16, lOut.y + 4, 0.8);
      wire(ctx, [lOut.x, lOut.y + 12], [lOut.x - 40, 258], clock, 0.5, tint, 0);
      box(ctx, 940, 258, 170, 34, "Euler\u2013Lagrange", tint, 0.85);
      wire(ctx, [940, 275], [820, 150], clock, 0.4, tint, 20);

      pendulum(410, 150, data.blackbox, BAD);
      pendulum(790, 150, data.lnn, tint);
      energyPlot();
    }

    return { update, render, canvas };
  }

  // ======== Scene 2: the Duffing oscillator and its regime atlas ========
  function decodeAtlas(atlas) {
    const raw = atob(atlas.data);
    const codes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) {
      codes[i] = raw.charCodeAt(i);
    }
    return codes;
  }

  // Colours for the four regimes. level (0..1) = period lightness or chaos strength.
  function regimeColour(code, tint) {
    const bucket = code >> 6;
    const level = (code & 63) / 63;
    const [tr, tg, tb] = tint.split(",").map(Number);
    if (bucket === 0) {
      const v = Math.round(lerp(240, 170, level));
      return [v, v, v]; // chaotic: white, greyer as chaos strengthens
    }
    if (bucket === 1) {
      const v = Math.round(lerp(58, 120, level));
      return [v, v, v]; // one well: dark grey
    }
    if (bucket === 2) {
      return [lerp(tr * 0.75, 230, level * 0.6), lerp(tg * 0.75, 230, level * 0.6), lerp(tb * 0.75, 230, level * 0.6)].map(Math.round);
    }
    return [30, 30, 30];
  }

  function sceneAtlas(section, atlas) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    const codes = decodeAtlas(atlas);
    const ND = atlas.deltas.length;
    const NG = atlas.gammas.length;
    const NW = atlas.omegas.length;
    const at = (d, g, w) => codes[(d * NG + g) * NW + w];

    function texture(w, h, pick) {
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      const cx = c.getContext("2d");
      const img = cx.createImageData(w, h);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const [r, g, b] = regimeColour(pick(x, y), tint);
          const o = (y * w + x) * 4;
          img.data[o] = r;
          img.data[o + 1] = g;
          img.data[o + 2] = b;
          img.data[o + 3] = 255;
        }
      }
      cx.putImageData(img, 0, 0);
      return c;
    }
    // Top face for each damping value: omega across, gamma up.
    const tops = Array.from({ length: ND }, (_, d) => texture(NW, NG, (x, y) => at(d, NG - 1 - y, x)));
    // Front face: gamma = lowest; omega across, damping up.
    const front = texture(NW, ND, (x, y) => at(ND - 1 - y, 0, x));
    // Right face: omega = highest; gamma across, damping up.
    const side = texture(NG, ND, (x, y) => at(ND - 1 - y, x, NW - 1));

    let progress = 0;
    let clock = 0;
    // The oscillator: x'' + delta x' - x + x^3 = gamma cos(omega t), textbook chaotic values.
    const osc = { x: 1, v: 0, t: 0, d: 0.3, g: 0.5, w: 1.2 };
    const phaseTrail = [];
    function oscStep(h) {
      const f = (x, v, t) => [v, -osc.d * v + x - x * x * x + osc.g * Math.cos(osc.w * t)];
      const { x, v, t } = osc;
      const k1 = f(x, v, t);
      const k2 = f(x + (h / 2) * k1[0], v + (h / 2) * k1[1], t + h / 2);
      const k3 = f(x + (h / 2) * k2[0], v + (h / 2) * k2[1], t + h / 2);
      const k4 = f(x + h * k3[0], v + h * k3[1], t + h);
      osc.x += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
      osc.v += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      osc.t += h;
    }

    function update(dt) {
      progress = scrollProgress(section);
      clock += dt;
      for (let i = 0; i < 6; i++) {
        oscStep(dt * 2.2 / 6);
      }
      phaseTrail.push([osc.x, osc.v]);
      if (phaseTrail.length > 700) {
        phaseTrail.shift();
      }
    }

    function drawOscillator(alpha) {
      if (alpha < 0.01) {
        return;
      }
      ctx.save();
      ctx.globalAlpha = alpha;
      // Double-well potential with the ball on it.
      const cx = 330;
      const base = 380;
      const sx = 150;
      const sy = 260;
      const V = (x) => x ** 4 / 4 - x ** 2 / 2;
      const pts = [];
      for (let x = -1.62; x <= 1.62; x += 0.02) {
        pts.push([cx + x * sx, base - (V(x) + 0.25) * sy]);
      }
      curve(ctx, pts, `rgba(${INK},0.6)`, 2);
      const bx = cx + osc.x * sx;
      const by = base - (V(osc.x) + 0.25) * sy - 11;
      ctx.fillStyle = `rgb(${INK})`;
      ctx.beginPath();
      ctx.arc(bx, by, 10, 0, Math.PI * 2);
      ctx.fill();
      // The periodic push.
      const push = Math.cos(osc.w * osc.t);
      ctx.strokeStyle = `rgb(${tint})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx, by - 26);
      ctx.lineTo(bx + push * 46, by - 26);
      ctx.stroke();
      ctx.fillStyle = `rgb(${tint})`;
      ctx.beginPath();
      ctx.moveTo(bx + push * 46 + Math.sign(push) * 8, by - 26);
      ctx.lineTo(bx + push * 46, by - 31);
      ctx.lineTo(bx + push * 46, by - 21);
      ctx.fill();
      label(ctx, "Duffing oscillator", 100, 70, 0.6);
      mono(ctx, "x\u2033 + \u03b4x\u2032 \u2212 x + x\u00b3 = \u03b3 cos(\u03c9t)", 100, 96, 0.6, "left", 14);

      // Phase portrait (x, x').
      const px0 = 860;
      const py0 = 300;
      ctx.strokeStyle = `rgba(${INK},0.15)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px0 - 190, py0);
      ctx.lineTo(px0 + 190, py0);
      ctx.moveTo(px0, py0 - 180);
      ctx.lineTo(px0, py0 + 180);
      ctx.stroke();
      for (let i = 1; i < phaseTrail.length; i++) {
        const [a, b] = phaseTrail[i - 1];
        const [c, d] = phaseTrail[i];
        ctx.strokeStyle = `rgba(${INK},${0.6 * (i / phaseTrail.length)})`;
        ctx.beginPath();
        ctx.moveTo(px0 + a * 100, py0 - b * 100);
        ctx.lineTo(px0 + c * 100, py0 - d * 100);
        ctx.stroke();
      }
      label(ctx, "phase space", px0, py0 + 210, 0.5, "center");
      ctx.restore();
    }

    // Cube projection. world: x = omega (0..1), y = gamma (0..1), z = damping height.
    function project(cam, x, y, z) {
      const X = x - 0.5;
      const Y = y - 0.5;
      const Z = z - cam.height / 2;
      const xr = X * Math.cos(cam.yaw) - Y * Math.sin(cam.yaw);
      const yr = X * Math.sin(cam.yaw) + Y * Math.cos(cam.yaw);
      return [cam.cx + xr * cam.size, cam.cy - (Z * Math.cos(cam.pitch) + yr * Math.sin(cam.pitch)) * cam.size];
    }

    function face(img, sx, sy, sw, sh, o, u, v) {
      ctx.save();
      ctx.transform((u[0] - o[0]) / sw, (u[1] - o[1]) / sw, (v[0] - o[0]) / sh, (v[1] - o[1]) / sh, o[0], o[1]);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
      ctx.restore();
    }

    function drawCube(alpha) {
      if (alpha < 0.01) {
        return;
      }
      // 0.25-0.5: turn from an angled view to head-on. 0.55-0.95: lower the damping.
      const turn = smooth(clamp((progress - 0.27) / 0.23, 0, 1));
      const lever = smooth(clamp((progress - 0.55) / 0.4, 0, 1));
      const k = Math.round(lerp(ND - 1, 0, lever));
      const fullH = 0.62;
      const cam = {
        yaw: lerp(-0.62, 0, turn),
        pitch: lerp(0.5, Math.PI / 2, turn),
        size: lerp(300, 430, turn),
        cx: lerp(520, 520, turn),
        cy: lerp(300, 290, turn),
        height: fullH,
      };
      const top = fullH * (k + 1) / ND;
      const P = (x, y, z) => project(cam, x, y, z);
      ctx.save();
      ctx.globalAlpha = alpha;
      const rows = k + 1;
      // Front (gamma = 0) and right (omega = max) faces, cropped to the current damping.
      if (Math.cos(cam.pitch) > 0.02) {
        face(front, 0, ND - rows, NW, rows, P(0, 0, top), P(1, 0, top), P(0, 0, 0));
        if (Math.sin(cam.yaw) < -0.01) {
          face(side, 0, ND - rows, NG, rows, P(1, 0, top), P(1, 1, top), P(1, 0, 0));
        }
      }
      face(tops[k], 0, 0, NW, NG, P(0, 1, top), P(1, 1, top), P(0, 0, top));
      ctx.strokeStyle = `rgba(${INK},0.35)`;
      ctx.lineWidth = 1;
      const edge = (a, b) => {
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      };
      edge(P(0, 0, top), P(1, 0, top));
      edge(P(1, 0, top), P(1, 1, top));
      edge(P(1, 1, top), P(0, 1, top));
      edge(P(0, 1, top), P(0, 0, top));

      // Axis labels.
      const a0 = P(0, 0, turn > 0.5 ? top : 0);
      const a1 = P(1, 0, turn > 0.5 ? top : 0);
      mono(ctx, "FORCING FREQUENCY \u03c9 \u2192", (a0[0] + a1[0]) / 2, Math.max(a0[1], a1[1]) + 26, 0.55, "center");
      const g0 = P(turn > 0.5 ? 0 : 1, 0, top);
      const g1 = P(turn > 0.5 ? 0 : 1, 1, top);
      ctx.save();
      ctx.translate(Math.min(g0[0], g1[0]) - (turn > 0.5 ? 18 : -30), (g0[1] + g1[1]) / 2);
      if (turn > 0.5) {
        ctx.rotate(-Math.PI / 2);
      }
      if (turn > 0.5) {
        mono(ctx, "FORCING AMPLITUDE \u03b3 \u2192", 0, 0, 0.55, "center");
      }
      ctx.restore();
      ctx.restore();

      // The damping lever.
      const lx = 940;
      const ly0 = 120;
      const ly1 = 440;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = `rgba(${INK},0.3)`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(lx, ly0);
      ctx.lineTo(lx, ly1);
      ctx.stroke();
      for (let d = 0; d < ND; d += 4) {
        const y = lerp(ly1, ly0, d / (ND - 1));
        ctx.beginPath();
        ctx.moveTo(lx - 6, y);
        ctx.lineTo(lx + 6, y);
        ctx.stroke();
        label(ctx, atlas.deltas[d].toFixed(1), lx + 16, y + 4, 0.4);
      }
      const ky = lerp(ly1, ly0, k / (ND - 1));
      ctx.fillStyle = `rgb(${tint})`;
      ctx.fillRect(lx - 14, ky - 5, 28, 10);
      mono(ctx, "DAMPING \u03b4", lx, ly0 - 22, 0.6, "center");
      mono(ctx, `\u03b4 = ${atlas.deltas[k].toFixed(3)}`, lx - 22, ky + 5, 0.9, "right", 13);

      // Legend.
      const legend = [
        [[240, 240, 240], "chaotic"],
        [regimeColour((2 << 6) | 10, tint), "cross-well periodic"],
        [[70, 70, 70], "one-well periodic"],
      ];
      legend.forEach(([c, name], i) => {
        const y = 470 + i * 22;
        ctx.fillStyle = `rgb(${c.join(",")})`;
        ctx.fillRect(990, y - 9, 12, 12);
        label(ctx, name, 1010, y + 2, 0.6);
      });
      ctx.restore();
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      const showOsc = 1 - smooth(clamp((progress - 0.15) / 0.08, 0, 1));
      drawOscillator(showOsc);
      drawCube(smooth(clamp((progress - 0.19) / 0.08, 0, 1)));
    }

    return { update, render, canvas };
  }

  // ======== Scene 3: a neural ODE learns the vector field ========
  function sceneField(section) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    const net = makeNet([2, 4, 4, 1], 130, 290, 260, 50, 10);
    const PANEL = { x: 380, y: 60, w: 440, h: 440 };
    const XR = 2;
    const VR = 1.6;
    const DELTA = 0.25;
    let progress = 0;
    let clock = 0;
    let lastFlash = 0;

    // A fixed scrambled field standing in for an untrained network.
    const waves = Array.from({ length: 4 }, () => [Math.random() * 3, Math.random() * 3, Math.random() * 6, Math.random() * 6]);
    function scrambled(x, v) {
      let fx = 0;
      let fv = 0;
      for (const [a, b, c, d] of waves) {
        fx += Math.sin(a * x + b * v + c) * 0.5;
        fv += Math.cos(b * x - a * v + d) * 0.5;
      }
      return [fx, fv];
    }
    const truth = (x, v) => [v, -DELTA * v + x - x * x * x];
    function learned(x, v) {
      const s = smooth(clamp((progress - 0.05) / 0.6, 0, 1));
      const a = scrambled(x, v);
      const b = truth(x, v);
      return [lerp(a[0], b[0], s), lerp(a[1], b[1], s)];
    }

    const toPx = (x, v) => [PANEL.x + ((x + XR) / (2 * XR)) * PANEL.w, PANEL.y + ((VR - v) / (2 * VR)) * PANEL.h];
    const particles = Array.from({ length: 260 }, () => spawn());
    function spawn() {
      return { x: (Math.random() * 2 - 1) * XR, v: (Math.random() * 2 - 1) * VR, life: Math.random() * 4, hist: [] };
    }

    // Phase portraits of three regimes (true equations, parameters from the atlas, delta 0.3).
    const REGIMES = [
      { name: "one well", g: 0.225, w: 1.775 },
      { name: "cross-well", g: 0.8, w: 0.975 },
      { name: "chaotic", g: 0.5, w: 1.2 },
    ];
    for (const r of REGIMES) {
      let x = 1;
      let v = 0;
      let t = 0;
      const h = 0.02;
      const f = (x, v, t) => [v, -0.3 * v + x - x ** 3 + r.g * Math.cos(r.w * t)];
      r.pts = [];
      for (let i = 0; i < 60000; i++) {
        const k1 = f(x, v, t);
        const k2 = f(x + (h / 2) * k1[0], v + (h / 2) * k1[1], t + h / 2);
        const k3 = f(x + (h / 2) * k2[0], v + (h / 2) * k2[1], t + h / 2);
        const k4 = f(x + h * k3[0], v + h * k3[1], t + h);
        x += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
        v += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
        t += h;
        if (i > 30000 && i % 3 === 0) {
          r.pts.push([x, v]);
        }
      }
    }

    function update(dt) {
      progress = scrollProgress(section);
      clock += dt;
      fadeNet(net, dt);
      if (progress < 0.7 && clock - lastFlash > 0.9) {
        lastFlash = clock;
        for (let g = 0; g < net.flash.length; g++) {
          net.flash[g] = 1;
          for (const row of net.weights[g]) {
            for (let j = 0; j < row.length; j++) {
              row[j] = clamp(row[j] + (Math.random() * 2 - 1) * 0.3, -1, 1);
            }
          }
        }
      }
      for (const p of particles) {
        const [fx, fv] = learned(p.x, p.v);
        p.x += fx * dt * 0.8;
        p.v += fv * dt * 0.8;
        p.life -= dt;
        p.hist.push([p.x, p.v]);
        if (p.hist.length > 14) {
          p.hist.shift();
        }
        if (p.life < 0 || Math.abs(p.x) > XR || Math.abs(p.v) > VR) {
          Object.assign(p, spawn(), { life: 2 + Math.random() * 3 });
        }
      }
    }

    function drawField() {
      ctx.strokeStyle = `rgba(${INK},0.18)`;
      ctx.strokeRect(PANEL.x, PANEL.y, PANEL.w, PANEL.h);
      // Arrows.
      for (let i = 0; i <= 12; i++) {
        for (let j = 0; j <= 12; j++) {
          const x = -XR + (i / 12) * 2 * XR;
          const v = -VR + (j / 12) * 2 * VR;
          const [fx, fv] = learned(x, v);
          const n = Math.hypot(fx, fv) || 1;
          const [sx, sy] = toPx(x, v);
          const L = 11;
          ctx.strokeStyle = `rgba(${INK},0.22)`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(sx + (fx / n) * L * (2 * XR / PANEL.w) * (PANEL.w / (2 * XR)), sy - (fv / n) * L);
          ctx.stroke();
        }
      }
      // Flowing particles.
      for (const p of particles) {
        for (let i = 1; i < p.hist.length; i++) {
          const a = toPx(...p.hist[i - 1]);
          const b = toPx(...p.hist[i]);
          ctx.strokeStyle = `rgba(${tint},${0.75 * (i / p.hist.length)})`;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
          ctx.stroke();
        }
      }
      const learnedAmt = smooth(clamp((progress - 0.5) / 0.2, 0, 1));
      if (learnedAmt > 0.01) {
        ctx.save();
        ctx.globalAlpha = learnedAmt;
        for (const xw of [-1, 1]) {
          const [sx, sy] = toPx(xw, 0);
          ctx.fillStyle = `rgb(${INK})`;
          ctx.beginPath();
          ctx.arc(sx, sy, 5, 0, Math.PI * 2);
          ctx.fill();
        }
        const [mx, my] = toPx(0, 0);
        ctx.strokeStyle = `rgb(${INK})`;
        ctx.beginPath();
        ctx.arc(mx, my, 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
      label(ctx, "position \u2192", PANEL.x + PANEL.w, PANEL.y + PANEL.h + 18, 0.45, "right");
      label(ctx, "velocity \u2191", PANEL.x, PANEL.y - 10, 0.45);
    }

    function drawPortraits() {
      const show = smooth(clamp((progress - 0.75) / 0.12, 0, 1));
      if (show < 0.01) {
        return;
      }
      ctx.save();
      ctx.globalAlpha = show;
      REGIMES.forEach((r, i) => {
        const x0 = 880;
        const y0 = 60 + i * 152;
        const s = 136;
        ctx.strokeStyle = `rgba(${INK},0.18)`;
        ctx.strokeRect(x0, y0, s * 1.9, s);
        const colour = i === 2 ? INK : i === 1 ? tint : "150,150,150";
        ctx.fillStyle = `rgba(${colour},${i === 2 ? 0.35 : 0.9})`;
        for (const [x, v] of r.pts) {
          ctx.fillRect(x0 + s * 0.95 + x * 52, y0 + s / 2 - v * 40, 1.2, 1.2);
        }
        label(ctx, r.name, x0 + 8, y0 + 18, 0.75);
      });
      ctx.restore();
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      const out = net.layers[3];
      drawNet(ctx, net, clock, { glow: 1, colour: tint, forward: true });
      label(ctx, "neural ODE", 50, 150, 0.6);
      label(ctx, "position", net.layers[0][0].x - 16, net.layers[0][0].y + 4, 0.5, "right");
      label(ctx, "velocity", net.layers[0][1].x - 16, net.layers[0][1].y + 4, 0.5, "right");
      label(ctx, "arrow", out[0].x + 16, out[0].y + 4, 0.5);
      wire(ctx, [out[0].x + 64, out[0].y], [PANEL.x - 6, PANEL.y + PANEL.h / 2], clock, 0.35, tint, 0);
      drawField();
      drawPortraits();
    }

    return { update, render, canvas };
  }

  // ======== Scene 4: the cylinder wake, and a neural ODE predicting it ========
  // Wake frames are real lattice-Boltzmann vorticity. The phase portrait is the real shedding
  // pair of POD modes (grey) and the trained parametric NODE's rollout from the same start
  // (tint); that model never saw Re 41, 73 or 118.
  const RE_C = 44.15;

  function sceneWake(section, wake) {
    const canvas = section.querySelector("canvas");
    const ctx = setupCanvas(canvas);
    const tint = tintOf(section);
    const [tr, tg, tb] = tint.split(",").map(Number);
    const net = makeNet([2, 4, 4, 1], 700, 830, 225, 54, 11);
    const WAKE = { x: 30, y: 50, w: 580, h: 331 };
    const PORT = { x: 885, y: 60, s: 300 };
    const SLIDE = { x0: 30, x1: 610, y: 465 };
    // Re 45 sits so close to onset that its growth never finishes inside the run; skip it.
    const ORBIT_RE = Object.keys(wake.orbits).map(Number).filter((r) => r !== 45);
    let progress = 0;
    let clock = 0;
    let shownRe = 0;
    let drawn = 0;
    const sheets = {};

    for (const re of wake.re) {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = img.width;
        c.height = img.height;
        const cx = c.getContext("2d");
        cx.drawImage(img, 0, 0);
        const d = cx.getImageData(0, 0, c.width, c.height);
        for (let i = 0; i < d.data.length; i += 4) {
          const w = (d.data[i] - 128) / 127;
          const a = Math.min(1, Math.abs(w) * 1.3);
          const [r, g, b] = w > 0 ? [237, 237, 237] : [tr, tg, tb];
          d.data[i] = lerp(12, r, a);
          d.data[i + 1] = lerp(12, g, a);
          d.data[i + 2] = lerp(12, b, a);
          d.data[i + 3] = 255;
        }
        cx.putImageData(d, 0, 0);
        sheets[re] = c;
      };
      img.src = `${ASSETS}wake_${re}.png`;
    }

    const reNow = () => 30 * Math.pow(160 / 30, progress);
    const nearest = (list, re) => list.reduce((a, b) => (Math.abs(Math.log(b / re)) < Math.abs(Math.log(a / re)) ? b : a));

    function update(dt) {
      progress = scrollProgress(section);
      clock += dt;
      fadeNet(net, dt);
      const re = nearest(ORBIT_RE, reNow());
      if (re !== shownRe) {
        shownRe = re;
        drawn = 0;
        net.flash.fill(1);
      }
      drawn += dt * 90;
    }

    function drawWake(re) {
      const pick = nearest(wake.re, re);
      const sheet = sheets[pick];
      ctx.strokeStyle = `rgba(${INK},0.2)`;
      ctx.strokeRect(WAKE.x, WAKE.y, WAKE.w, WAKE.h);
      if (sheet) {
        const frame = Math.floor(clock * 8) % wake.frames;
        const col = frame % wake.cols;
        const row = Math.floor(frame / wake.cols);
        ctx.drawImage(sheet, col * wake.w, row * wake.h, wake.w, wake.h, WAKE.x, WAKE.y, WAKE.w, WAKE.h);
      }
      const cx = WAKE.x + (2 / 14) * WAKE.w;
      const cy = WAKE.y + WAKE.h / 2;
      ctx.fillStyle = "#0a0a0a";
      ctx.strokeStyle = `rgb(${INK})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, (0.5 / 14) * WAKE.w, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      label(ctx, "flow \u2192", WAKE.x + WAKE.w - 12, WAKE.y + 22, 0.5, "right");
    }

    function drawSlider(re) {
      const px = (r) => lerp(SLIDE.x0, SLIDE.x1, Math.log(r / 30) / Math.log(160 / 30));
      ctx.strokeStyle = `rgba(${INK},0.3)`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(SLIDE.x0, SLIDE.y);
      ctx.lineTo(SLIDE.x1, SLIDE.y);
      ctx.stroke();
      ctx.strokeStyle = `rgba(${INK},0.6)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px(RE_C), SLIDE.y - 10);
      ctx.lineTo(px(RE_C), SLIDE.y + 10);
      ctx.stroke();
      label(ctx, "onset", px(RE_C), SLIDE.y + 28, 0.5, "center");
      label(ctx, "30", SLIDE.x0, SLIDE.y + 28, 0.4);
      label(ctx, "160", SLIDE.x1, SLIDE.y + 28, 0.4, "right");
      const x = px(re);
      ctx.fillStyle = `rgb(${tint})`;
      ctx.fillRect(x - 5, SLIDE.y - 12, 10, 24);
      label(ctx, `Re ${Math.round(re)}`, x, SLIDE.y - 22, 0.9, "center");
    }

    function drawPortrait() {
      const orbit = wake.orbits[String(shownRe)];
      if (!orbit) {
        return;
      }
      const { x, y, s } = PORT;
      const P = ([a, b]) => [x + s / 2 + a * s * 0.42, y + s / 2 - b * s * 0.42];
      ctx.strokeStyle = `rgba(${INK},0.18)`;
      ctx.strokeRect(x, y, s, s);
      curve(ctx, orbit.true.map(P), `rgba(${INK},0.3)`, 1);
      const n = Math.min(orbit.node.length, Math.floor(drawn));
      const pts = orbit.node.slice(0, Math.max(1, n)).map(P);
      curve(ctx, pts, `rgba(${tint},0.95)`, 1.6);
      const [hx, hy] = pts[pts.length - 1];
      ctx.fillStyle = `rgb(${INK})`;
      ctx.beginPath();
      ctx.arc(hx, hy, 4, 0, Math.PI * 2);
      ctx.fill();
      label(ctx, "phase portrait", x, y - 14, 0.6);
      if (orbit.held) {
        label(ctx, "unseen Re", x + s - 10, y + 22, 0.8, "right");
      }
      // Legend.
      ctx.fillStyle = `rgba(${INK},0.45)`;
      ctx.fillRect(x, y + s + 22, 18, 2);
      label(ctx, "simulation", x + 26, y + s + 27, 0.5);
      ctx.fillStyle = `rgb(${tint})`;
      ctx.fillRect(x + 140, y + s + 22, 18, 2);
      label(ctx, "neural ODE", x + 166, y + s + 27, 0.7);
    }

    function render() {
      ctx.clearRect(0, 0, W, 560);
      const re = reNow();
      drawWake(re);
      drawSlider(re);
      drawNet(ctx, net, clock, { glow: 1, colour: tint, forward: true });
      const [i0, i1] = net.layers[0];
      const out = net.layers[3][0];
      label(ctx, "neural ODE", 700, 90, 0.6);
      label(ctx, "flow", i0.x - 16, i0.y + 4, 0.5, "right");
      label(ctx, "Re", i1.x - 16, i1.y + 4, 0.5, "right");
      wire(ctx, [WAKE.x + WAKE.w + 4, WAKE.y + WAKE.h / 2], [i0.x - 60, i0.y], clock, 0.35, tint, 0);
      wire(ctx, [SLIDE.x1 + 8, SLIDE.y], [i1.x - 40, i1.y + 8], clock, 0.35, tint, 20);
      wire(ctx, [out.x + 14, out.y], [PORT.x - 8, PORT.y + PORT.s / 2], clock, 0.45, tint, 0);
      drawPortrait();
    }

    return { update, render, canvas };
  }

  // ---------- load data, then run ----------
  const pick = (name) => document.querySelector(`[data-scene="${name}"]`);
  if (!pick("ode-lnn")) {
    return;
  }
  const load = (f) => fetch(ASSETS + f).then((r) => r.json());
  Promise.all([load("lnn.json"), load("atlas.json"), load("wake.json")]).then(([lnn, atlas, wake]) => {
    runScenes([
      sceneLNN(pick("ode-lnn"), lnn),
      sceneAtlas(pick("ode-atlas"), atlas),
      sceneField(pick("ode-field")),
      sceneWake(pick("ode-wake"), wake),
    ]);
  });
})();
