// Hardware track: drives the shared hardware beats from scroll (adapted from agent B).
//  - .hw-wall:   rows of process cards drift sideways in alternating directions and fade in.
//  - .hw-reveal: the hardware photo; callouts and notes switch on at their data-step (--p).

(() => {
  const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => t * t * (3 - 2 * t);

  // 0..1 through a pinned block.
  function progress(el) {
    const box = el.getBoundingClientRect();
    const travel = box.height - window.innerHeight;
    if (travel <= 0) {
      return clamp((window.innerHeight * 0.85 - box.top) / (box.height + window.innerHeight * 0.4), 0, 1);
    }
    return clamp(-box.top / travel, 0, 1);
  }

  function onScreen(el) {
    const box = el.getBoundingClientRect();
    return box.height > 0 && box.bottom > 0 && box.top < window.innerHeight;
  }

  const walls = [...document.querySelectorAll("[data-wall]")].map((el) => ({
    el,
    stick: el.querySelector(".hw-wall__stick"),
    rows: [...el.querySelectorAll(".hw-row")],
    ghost: el.querySelector(".hw-wall__ghost"),
  }));
  const reveals = [...document.querySelectorAll("[data-reveal]")].map((el) => ({
    el,
    steps: [...el.querySelectorAll("[data-step]")],
  }));
  if (!walls.length && !reveals.length) {
    return;
  }

  function drawWall(w) {
    const p = progress(w.el);
    const width = w.stick.clientWidth;
    for (const row of w.rows) {
      const speed = parseFloat(row.dataset.speed);
      const extra = Math.max(row.scrollWidth - width, 0);
      const amount = Math.abs(speed);
      // Leftward rows start a little in from the right and slide left; rightward rows the
      // reverse. Slower rows travel less of their length.
      let x;
      if (speed < 0) {
        x = lerp(width * 0.1, -extra * amount, p);
      } else {
        x = lerp(-extra * amount, width * 0.1, p);
      }
      row.style.transform = `translate3d(${x.toFixed(1)}px, 0, 0)`;
    }
    // Fade in while the wall scrolls up into view, so it is never an empty screen.
    const top = w.el.getBoundingClientRect().top;
    const entering = clamp(1 - top / window.innerHeight, 0, 1);
    w.el.style.setProperty("--start", smooth(clamp(entering * 1.6, 0, 1)).toFixed(3));
    w.ghost.style.transform = `translate(-50%, -50%) translateX(${lerp(5, -5, p).toFixed(2)}%)`;
  }

  function drawReveal(r) {
    const p = progress(r.el);
    r.el.style.setProperty("--p", p.toFixed(3));
    for (const step of r.steps) {
      step.classList.toggle("is-on", p >= parseFloat(step.dataset.step));
    }
  }

  let queued = false;
  function frame() {
    queued = false;
    for (const w of walls) {
      if (onScreen(w.el)) {
        drawWall(w);
      }
    }
    for (const r of reveals) {
      if (onScreen(r.el)) {
        drawReveal(r);
      }
    }
  }

  function request() {
    if (!queued) {
      queued = true;
      requestAnimationFrame(frame);
    }
  }

  window.addEventListener("scroll", request, { passive: true });
  window.addEventListener("resize", request);
  document.addEventListener("track:set", request);
  // Images load lazily; widths change as they arrive.
  for (const w of walls) {
    for (const img of w.el.querySelectorAll("img")) {
      img.addEventListener("load", request);
    }
  }
  request();
})();
