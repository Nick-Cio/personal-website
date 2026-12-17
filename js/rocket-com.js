// Rocket COM: a rocket with a see-through propellant tank, drawn next to the real rig video.
// As the video plays, the propellant level drops and the centre of mass (COM) slides down,
// the same shift the rig makes by driving its battery pack down the trunk. The drawing reads
// the video's clock, so it pauses, loops and restarts with it. (The battery moves steadily
// down over the clip, so the drain follows the clip's time linearly.)
// The COM is computed, not drawn by hand: dry mass low (engine), propellant in the tank above.

(() => {
  const { INK, clamp, lerp, tintOf } = window.SiteDraw;
  const box = document.querySelector("[data-com-sync]");
  if (!box) {
    return;
  }
  const video = box.querySelector("video");
  const canvas = box.querySelector("canvas");
  const tint = tintOf(box.closest(".project"));
  const W = 600;
  const H = 800;
  const ctx = canvas.getContext("2d");
  const ratio = Math.min(window.devicePixelRatio || 1, window.innerWidth < 900 ? 1.25 : 2); // iOS caps total canvas memory
  canvas.width = W * ratio;
  canvas.height = H * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);

  // Rocket geometry (canvas px). The body runs from NOSE down to BASE.
  const CX = 250;
  const R = 62; // body half-width
  const NOSE = 70;
  const BODY_TOP = 190;
  const TANK_TOP = 230;
  const TANK_BOT = 470;
  const BASE = 600;
  const BELL = 660;

  // Masses for the COM (arbitrary units): dry rocket centred low, full propellant 3x dry.
  const DRY_MASS = 1;
  const DRY_Y = 520;
  const PROP_MASS = 3;
  const EMPTY = 0.12; // propellant left at the end of the clip

  function fillAt() {
    if (!video.duration) {
      return 1;
    }
    const f = video.currentTime / video.duration;
    return lerp(1, EMPTY, clamp(f, 0, 1));
  }

  function comY(fill) {
    const surface = lerp(TANK_BOT, TANK_TOP, fill);
    const propY = (surface + TANK_BOT) / 2;
    const m = PROP_MASS * fill;
    return (DRY_MASS * DRY_Y + m * propY) / (DRY_MASS + m);
  }

  function comMarker(x, y, r) {
    // The usual centre-of-mass symbol: a circle in quarters, two filled.
    ctx.fillStyle = "#0c0c0c";
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = `rgb(${INK})`;
    for (const a of [0, Math.PI]) {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.arc(x, y, r, a - Math.PI / 2, a);
      ctx.closePath();
      ctx.fill();
    }
    ctx.strokeStyle = `rgb(${INK})`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  function label(text, x, y, alpha, align = "left") {
    ctx.font = '20px "Space Mono", monospace';
    ctx.textAlign = align;
    ctx.fillStyle = `rgba(${INK},${alpha})`;
    ctx.fillText(text.toUpperCase(), x, y);
  }

  let clock = 0;
  function render(dt) {
    clock += dt;
    const fill = fillAt();
    const burning = !video.paused;
    ctx.clearRect(0, 0, W, H);

    // Flame: flickers while the video plays.
    if (burning) {
      const len = 90 + 18 * Math.sin(clock * 31) + 10 * Math.sin(clock * 17);
      const grad = ctx.createLinearGradient(0, BELL, 0, BELL + len);
      grad.addColorStop(0, `rgba(${INK},0.9)`);
      grad.addColorStop(1, `rgba(${INK},0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(CX - 34, BELL);
      ctx.quadraticCurveTo(CX - 16, BELL + len * 0.6, CX, BELL + len);
      ctx.quadraticCurveTo(CX + 16, BELL + len * 0.6, CX + 34, BELL);
      ctx.closePath();
      ctx.fill();
    }

    // Propellant inside the see-through tank, with a slight slosh on the surface.
    const surface = lerp(TANK_BOT, TANK_TOP, fill);
    ctx.save();
    ctx.beginPath();
    ctx.rect(CX - R + 6, TANK_TOP, 2 * (R - 6), TANK_BOT - TANK_TOP);
    ctx.clip();
    ctx.fillStyle = `rgba(${tint},0.55)`;
    ctx.beginPath();
    ctx.moveTo(CX - R, TANK_BOT);
    for (let x = CX - R; x <= CX + R; x += 4) {
      const wave = burning ? 2.5 * Math.sin(x * 0.08 + clock * 5) : 0;
      ctx.lineTo(x, surface + wave);
    }
    ctx.lineTo(CX + R, TANK_BOT);
    ctx.closePath();
    ctx.fill();
    // Bubbles rising through it.
    if (burning) {
      ctx.fillStyle = `rgba(${INK},0.35)`;
      for (let k = 0; k < 7; k++) {
        const bx = CX - R + 14 + ((k * 37) % (2 * R - 28));
        const by = TANK_BOT - ((clock * 40 + k * 53) % Math.max(1, TANK_BOT - surface));
        ctx.beginPath();
        ctx.arc(bx, by, 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();

    // Rocket outline: nose, body, tank walls (glass), engine bell, fins.
    ctx.strokeStyle = `rgba(${INK},0.85)`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(CX - R, BODY_TOP);
    ctx.quadraticCurveTo(CX - R, NOSE + 30, CX, NOSE);
    ctx.quadraticCurveTo(CX + R, NOSE + 30, CX + R, BODY_TOP);
    ctx.lineTo(CX + R, BASE);
    ctx.lineTo(CX - R, BASE);
    ctx.closePath();
    ctx.stroke();
    ctx.strokeStyle = `rgba(${INK},0.4)`;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(CX - R + 6, TANK_TOP, 2 * (R - 6), TANK_BOT - TANK_TOP);
    ctx.beginPath();
    ctx.moveTo(CX - R + 14, TANK_TOP + 14);
    ctx.lineTo(CX - R + 14, TANK_BOT - 14);
    ctx.stroke();
    ctx.strokeStyle = `rgba(${INK},0.85)`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(CX - 20, BASE);
    ctx.lineTo(CX - 34, BELL);
    ctx.lineTo(CX + 34, BELL);
    ctx.lineTo(CX + 20, BASE);
    ctx.stroke();
    for (const s of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(CX + s * R, BASE - 80);
      ctx.lineTo(CX + s * (R + 40), BASE + 10);
      ctx.lineTo(CX + s * R, BASE);
      ctx.stroke();
    }

    // COM: where it started, where it is now, and the path between.
    const start = comY(1);
    const now = comY(fill);
    const rx = CX + R + 70;
    ctx.save();
    ctx.setLineDash([4, 6]);
    ctx.strokeStyle = `rgba(${INK},0.35)`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(CX, start);
    ctx.lineTo(rx, start);
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = `rgb(${tint})`;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(rx, start);
    ctx.lineTo(rx, now);
    ctx.stroke();
    ctx.fillStyle = `rgb(${tint})`;
    ctx.beginPath();
    ctx.moveTo(rx, now + 10);
    ctx.lineTo(rx - 7, now - 2);
    ctx.lineTo(rx + 7, now - 2);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = `rgba(${INK},0.5)`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(CX + 16, now);
    ctx.lineTo(rx - 10, now);
    ctx.stroke();
    comMarker(CX, now, 14);
    label("COM", rx + 16, now + 5, 0.95);
    if (now - start > 24) {
      label("start", rx + 16, start + 5, 0.4);
    }
    label("propellant", CX - R - 14, (surface + TANK_BOT) / 2 + 5, 0.6, "right");
  }

  let visible = false;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(canvas);
  let last = performance.now();
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    if (visible) {
      render(dt);
    }
    requestAnimationFrame(frame);
  }
  render(0);
  requestAnimationFrame(frame);
})();
