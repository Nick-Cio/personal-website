// Track chooser: two cards, ML Research and Hardware. Each has its own small live drawing:
// a neural network firing for ML Research, a spinning wireframe ducted fan for Hardware.
// Picking a track sends a "track:choose" event; js/site.js does the showing and hiding.

(() => {
  const { INK, lerp, makeNet, drawNet } = window.SiteDraw;
  const section = document.querySelector("#tracks");
  if (!section) {
    return;
  }
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const cards = [...section.querySelectorAll(".track")];

  // Fill each card's project list from the sections on that track.
  for (const card of cards) {
    const names = [...document.querySelectorAll(`.project[data-track="${card.dataset.track}"]`)]
      .map((p) => p.dataset.short);
    const list = card.querySelector(".track__list");
    if (names.length) {
      list.textContent = names.join(" \u00b7 ");
    } else {
      list.textContent = "Under construction";
      card.classList.add("is-soon");
    }
  }

  // ---------- which card is lit ----------
  let hover = -1; // card index under the pointer / focus, or -1
  let chosen = -1; // card the reader just clicked, while it flashes
  let current = -1; // track already chosen (after the launch)
  cards.forEach((card, i) => {
    card.addEventListener("pointerenter", () => (hover = i));
    card.addEventListener("pointerleave", () => (hover = hover === i ? -1 : hover));
    card.addEventListener("focus", () => (hover = i));
    card.addEventListener("blur", () => (hover = hover === i ? -1 : hover));
    card.addEventListener("click", () => launch(i));
  });
  document.addEventListener("track:set", (e) => {
    current = cards.findIndex((c) => c.dataset.track === e.detail);
    cards.forEach((c, i) => c.setAttribute("aria-pressed", String(i === current)));
  });

  function launch(i) {
    if (chosen !== -1) {
      return;
    }
    chosen = i;
    cards[i].classList.add("is-launch");
    const go = () => {
      document.dispatchEvent(new CustomEvent("track:choose", { detail: cards[i].dataset.track }));
      cards[i].classList.remove("is-launch");
      chosen = -1;
    };
    if (reduceMotion) {
      go();
    } else {
      setTimeout(go, 450);
    }
  }

  // ---------- card drawings ----------
  const VW = 600;
  const VH = 300;

  function setupViz(canvas) {
    const ctx = canvas.getContext("2d");
    const ratio = Math.min(window.devicePixelRatio || 1, window.innerWidth < 900 ? 1.25 : 2); // iOS caps total canvas memory
    canvas.width = VW * ratio;
    canvas.height = VH * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return ctx;
  }

  // ML Research: a small network firing left to right; weights pulse when hovered.
  const mlCard = cards.find((c) => c.dataset.track === "ml");
  const mlCtx = setupViz(mlCard.querySelector(".track__viz"));
  const net = makeNet([3, 5, 5, 2], 110, 490, 150, 48, 10);
  let mlFlash = 0;
  function renderML(t, on) {
    mlCtx.clearRect(0, 0, VW, VH);
    mlFlash += (on ? 1 : 0) * 0.016;
    if (on && mlFlash > 0.9) {
      mlFlash = 0;
      for (let g = 0; g < net.flash.length; g++) {
        net.flash[g] = 1;
      }
    }
    for (let g = 0; g < net.flash.length; g++) {
      net.flash[g] = Math.max(0, net.flash[g] - 0.02);
    }
    drawNet(mlCtx, net, t, { glow: lerp(0.35, 1, on), colour: INK, forward: true });
  }

  // Hardware: a wireframe ducted fan turning in 3D.
  const hwCard = cards.find((c) => c.dataset.track === "hardware");
  const hwCtx = setupViz(hwCard.querySelector(".track__viz"));
  const fanLines = [];
  (() => {
    const N = 40;
    const ring = (r, y) => Array.from({ length: N + 1 }, (_, k) => {
      const a = (k / N) * Math.PI * 2;
      return [r * Math.cos(a), y, r * Math.sin(a)];
    });
    // Duct: two rims, a lip, and vertical ribs.
    fanLines.push({ pts: ring(1, -0.42), w: 1.4 });
    fanLines.push({ pts: ring(1, 0.42), w: 1.4 });
    fanLines.push({ pts: ring(1.08, -0.42), w: 0.8 });
    for (let k = 0; k < N; k += 4) {
      const a = (k / N) * Math.PI * 2;
      fanLines.push({ pts: [[Math.cos(a), -0.42, Math.sin(a)], [Math.cos(a), 0.42, Math.sin(a)]], w: 0.7 });
    }
    // Motor hub and four struts out to the duct.
    fanLines.push({ pts: ring(0.2, -0.25), w: 1.1 });
    fanLines.push({ pts: ring(0.2, 0.3), w: 1.1 });
    for (let k = 0; k < 4; k++) {
      const a = (k / 4) * Math.PI * 2 + Math.PI / 4;
      fanLines.push({ pts: [[0.2 * Math.cos(a), 0.22, 0.2 * Math.sin(a)], [Math.cos(a), 0.22, Math.sin(a)]], w: 1 });
    }
  })();

  let spin = 0;
  function renderHW(t, on, dt) {
    hwCtx.clearRect(0, 0, VW, VH);
    spin += dt * lerp(1.2, 9, on);
    const yaw = t * 0.35;
    const pitch = 0.42;
    const S = 120;
    const project = ([x, y, z]) => {
      const xr = x * Math.cos(yaw) - z * Math.sin(yaw);
      const zr = x * Math.sin(yaw) + z * Math.cos(yaw);
      const yr = y * Math.cos(pitch) - zr * Math.sin(pitch);
      const zz = y * Math.sin(pitch) + zr * Math.cos(pitch);
      const f = 3.2 / (3.2 + zz);
      return [VW / 2 + xr * S * f, VH / 2 + yr * S * f];
    };
    const alpha = lerp(0.45, 0.95, on);
    const depth = ([x, , z]) => x * Math.sin(yaw) + z * Math.cos(yaw);
    // Split every duct line into segments behind and in front of the fan's axis, so the
    // blades can be drawn between them and hide what is behind.
    const back = [];
    const front = [];
    for (const line of fanLines) {
      for (let k = 1; k < line.pts.length; k++) {
        const seg = [line.pts[k - 1], line.pts[k], line.w];
        const d = (depth(seg[0]) + depth(seg[1])) / 2;
        if (d > 0) {
          back.push(seg);
        } else {
          front.push(seg);
        }
      }
    }
    const drawSegs = (segs, a) => {
      hwCtx.strokeStyle = `rgba(${INK},${a})`;
      for (const [p, q, w] of segs) {
        const [x0, y0] = project(p);
        const [x1, y1] = project(q);
        hwCtx.lineWidth = w;
        hwCtx.beginPath();
        hwCtx.moveTo(x0, y0);
        hwCtx.lineTo(x1, y1);
        hwCtx.stroke();
      }
    };
    hwCtx.save();
    if (on > 0.05) {
      hwCtx.shadowColor = `rgba(${INK},${0.6 * on})`;
      hwCtx.shadowBlur = 10 * on;
    }
    drawSegs(back, alpha * 0.45);
    // Five blades: flat twisted plates, filled so they cover the duct behind them.
    for (let b = 0; b < 5; b++) {
      const a0 = spin + (b / 5) * Math.PI * 2;
      const lead = [];
      const trail = [];
      for (let k = 0; k <= 6; k++) {
        const r = lerp(0.22, 0.94, k / 6);
        lead.push([r * Math.cos(a0), -0.06 * (1 - k / 6), r * Math.sin(a0)]);
        const a1 = a0 + lerp(0.55, 0.22, k / 6);
        trail.push([r * Math.cos(a1), 0.07 * (1 - k / 6), r * Math.sin(a1)]);
      }
      const outline = lead.concat(trail.reverse()).map(project);
      hwCtx.beginPath();
      outline.forEach(([x, y], k) => (k === 0 ? hwCtx.moveTo(x, y) : hwCtx.lineTo(x, y)));
      hwCtx.closePath();
      hwCtx.fillStyle = "rgba(14,14,14,0.92)";
      hwCtx.fill();
      hwCtx.strokeStyle = `rgba(${INK},${alpha * 0.9})`;
      hwCtx.lineWidth = 1;
      hwCtx.stroke();
    }
    drawSegs(front, alpha);
    hwCtx.restore();
  }

  // ---------- loop ----------
  const hot = [0, 0];
  let visible = false;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(section);

  let last = performance.now();
  let clock = 0;
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    if (visible) {
      clock += dt;
      const motion = dt;
      cards.forEach((c, i) => {
        const want = hover === i || chosen === i || current === i ? 1 : 0;
        hot[i] += (want - hot[i]) * Math.min(1, dt * 5);
      });
      renderML(clock, hot[cards.indexOf(mlCard)]);
      renderHW(clock, hot[cards.indexOf(hwCard)], motion);
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
