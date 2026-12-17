// Progress bars for scroll-driven scenes. A pinned scene with data-checkpoints gets a bar at
// the top that fills as you scroll through it, with labelled checkpoints.
// data-checkpoints='[[0, "Falls over", "bad"], [0.18, "Stumbles"], [0.47, "Walks", "good"]]'
// Each checkpoint starts a phase that lasts until the next one; its kind colours that stretch:
// "bad" (a problem), "good" (the fix working, in the project's tint) or plain.

(() => {
  const { scrollProgress } = window.SiteDraw;
  const bars = [];

  for (const beat of document.querySelectorAll("[data-checkpoints]")) {
    const points = JSON.parse(beat.dataset.checkpoints);
    const bar = document.createElement("div");
    bar.className = "scrubbar";

    const track = document.createElement("div");
    track.className = "scrubbar__track";
    const colours = document.createElement("div");
    colours.className = "scrubbar__colours";
    const fill = document.createElement("div");
    fill.className = "scrubbar__colours scrubbar__fill";
    const stops = [];
    points.forEach(([at, , kind], i) => {
      const end = i + 1 < points.length ? points[i + 1][0] : 1;
      const colour = `var(--phase-${kind || "plain"})`;
      stops.push(`${colour} ${at * 100}%`, `${colour} ${end * 100}%`);
    });
    const gradient = `linear-gradient(90deg, ${stops.join(", ")})`;
    colours.style.background = gradient;
    fill.style.background = gradient;
    track.append(colours, fill);
    bar.append(track);

    let lastMark = null;
    const marks = points.map(([at, text, kind]) => {
      const mark = document.createElement("div");
      mark.className = `scrubbar__mark scrubbar__mark--${kind || "plain"}`;
      mark.style.left = `${at * 100}%`;
      if (at > 0.88) {
        mark.classList.add("is-end");
      }
      // Close checkpoints alternate onto a second row so their labels don't overlap.
      const prev = lastMark;
      if (prev && at - prev.at < 0.22 && !prev.low) {
        mark.classList.add("is-low");
        lastMark = { at, low: true };
      } else {
        lastMark = { at, low: false };
      }
      mark.innerHTML = `<i></i><span></span>`;
      mark.querySelector("span").textContent = text;
      bar.append(mark);
      return { at, mark };
    });

    const stick = beat.querySelector(".scrub__stick");
    const canvas = stick.querySelector("canvas");
    stick.insertBefore(bar, canvas);
    bars.push({ beat, fill, marks });
  }

  function update() {
    for (const { beat, fill, marks } of bars) {
      const box = beat.getBoundingClientRect();
      if (box.bottom < 0 || box.top > window.innerHeight) {
        continue;
      }
      const p = scrollProgress(beat);
      fill.style.clipPath = `inset(0 ${(1 - p) * 100}% 0 0)`;
      let current = 0;
      marks.forEach(({ at }, i) => {
        if (p >= at - 0.001) {
          current = i;
        }
      });
      marks.forEach(({ at, mark }, i) => {
        mark.classList.toggle("is-past", p >= at - 0.001);
        mark.classList.toggle("is-now", i === current);
      });
    }
    requestAnimationFrame(update);
  }
  requestAnimationFrame(update);
})();
