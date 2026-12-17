// Timeline, scroll reveals and video playback for the projects section.

(() => {
const projects = [...document.querySelectorAll(".project")];
const timeline = document.querySelector(".timeline");
const list = document.querySelector(".timeline__list");

// ---------- Timeline: one tick per project ----------
const ticks = new Map();
for (const project of projects) {
  const item = document.createElement("li");
  item.className = "tick";
  item.style.setProperty("--tint", getComputedStyle(project).getPropertyValue("--tint"));
  const link = document.createElement("a");
  link.href = "#" + project.id;
  link.innerHTML = '<span class="tick__mark"></span><span class="tick__name"></span>';
  link.querySelector(".tick__name").textContent = project.dataset.short;
  item.appendChild(link);
  list.appendChild(item);
  ticks.set(project, item);
}


// ---------- A dot on the timeline's line marks where the reader is ----------
// It sits on the current project's tick and slides toward the next one as that project
// scrolls by.
const dot = document.createElement("span");
dot.className = "timeline__dot";
list.appendChild(dot);
function placeDot() {
  const mid = window.innerHeight / 2;
  let i = 0;
  for (let k = 0; k < projects.length; k++) {
    if (projects[k].getBoundingClientRect().top <= mid) {
      i = k;
    }
  }
  const box = projects[i].getBoundingClientRect();
  const through = Math.min(1, Math.max(0, (mid - box.top) / box.height));
  const centre = (k) => {
    const el = ticks.get(projects[k]);
    return el.offsetTop + el.offsetHeight / 2;
  };
  let y = centre(i);
  if (i + 1 < projects.length) {
    y += (centre(i + 1) - y) * through;
  }
  dot.style.transform = `translateY(${y}px)`;
  dot.style.setProperty("--tint", getComputedStyle(projects[i]).getPropertyValue("--tint"));
}
window.addEventListener("scroll", placeDot, { passive: true });
window.addEventListener("resize", placeDot);
placeDot();

// ---------- Show the timeline once the projects start ----------
const projectsStart = document.querySelector("#projects");
new IntersectionObserver(
  ([entry]) => {
    const pastIntro = entry.isIntersecting || entry.boundingClientRect.top < 0;
    timeline.classList.toggle("is-visible", pastIntro);
    // The page glow only appears once the projects start; the intro stays black.
    document.documentElement.classList.toggle("in-projects", pastIntro);
  },
  { rootMargin: "0px 0px -40% 0px" }
).observe(projectsStart);

// The page glow uses each tint pushed to the same colourfulness, so muted tints (steel blue,
// sage) show at the top of the screen as clearly as the red one does.
function glowOf(tint) {
  const c = tint.split(",").map(Number);
  const mean = (c[0] + c[1] + c[2]) / 3;
  const spread = Math.max(...c.map((v) => Math.abs(v - mean))) || 1;
  const k = 70 / spread;
  return c.map((v) => Math.round(Math.min(255, Math.max(0, mean + (v - mean) * k)))).join(", ");
}

// ---------- Highlight the project on screen; tint the page with its colour ----------
const spotter = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) {
        continue;
      }
      for (const [project, tick] of ticks) {
        tick.classList.toggle("is-active", project === entry.target);
      }
      const tint = getComputedStyle(entry.target).getPropertyValue("--tint");
      document.documentElement.style.setProperty("--page-tint", glowOf(tint));
    }
  },
  { rootMargin: "-45% 0px -45% 0px" }
);
for (const project of projects) {
  spotter.observe(project);
}

// ---------- Reveal each beat as it scrolls in ----------
const revealer = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.classList.add("in");
        revealer.unobserve(entry.target);
      }
    }
  },
  { rootMargin: "0px 0px -18% 0px" }
);
for (const el of document.querySelectorAll(".project__head, .beat, .viz, .stat, .contact")) {
  revealer.observe(el);
}

// ---------- Videos play only while on screen ----------
const player = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      const video = entry.target;
      if (entry.isIntersecting) {
        video.preload = "auto";
        video.play().catch(() => {});
      } else {
        video.pause();
      }
    }
  },
  { threshold: 0.35 }
);
for (const video of document.querySelectorAll("video.clip")) {
  player.observe(video);
}
})();
