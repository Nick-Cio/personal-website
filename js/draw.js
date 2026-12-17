// Shared drawing helpers for the canvas scenes (quadruped, world models).
// Exposed as window.SiteDraw; each project script pulls what it needs.

(() => {
  // Older iPhones (iOS < 16) have no roundRect; fall back to a plain rectangle path.
  if (!CanvasRenderingContext2D.prototype.roundRect) {
    CanvasRenderingContext2D.prototype.roundRect = function (x, y, w, h) {
      this.rect(x, y, w, h);
    };
  }

  const W = 1200;
  const H = 560;
  const INK = "237,237,237";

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
    const ratio = Math.min(window.devicePixelRatio || 1, window.innerWidth < 900 ? 1.25 : 2); // iOS caps total canvas memory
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
      // Not pinned (phones): progress as the section crosses the screen.
      return clamp((window.innerHeight * 0.85 - box.top) / (box.height + window.innerHeight * 0.4), 0, 1);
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

  // Runs scenes ({update(dt), render(), canvas}) only while their canvas is on screen.
  function runScenes(scenes) {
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
      // Scenes run even with Reduce Motion on: they are the content, not decoration.
      for (const scene of visible) {
        scene.update(dt);
        scene.render();
      }
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  window.SiteDraw = {
    W, H, INK, clamp, lerp, smooth, tintOf, setupCanvas, scrollProgress, noise,
    makeNet, drawNet, label, wire, runScenes,
  };
})();
