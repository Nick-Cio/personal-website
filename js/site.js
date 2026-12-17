// Timeline, filters, scroll reveals and video playback for the projects section.

(() => {
const FILTERS = ["All", "Robotics", "AI", "Aerospace", "Hardware", "Software", "Research"];

const projects = [...document.querySelectorAll(".project")];
const timeline = document.querySelector(".timeline");
const list = document.querySelector(".timeline__list");
const filterBox = document.querySelector(".timeline__filters");
let activeFilter = "All";

// ---------- Timeline: one tick per project ----------
const ticks = new Map();
for (const project of projects) {
  const item = document.createElement("li");
  item.className = "tick";
  item.style.setProperty("--tint", getComputedStyle(project).getPropertyValue("--tint"));
  const link = document.createElement("a");
  link.href = "#" + project.id;
  link.innerHTML = '<span class="tick__mark"></span><span class="tick__name"></span><span class="tick__when"></span>';
  link.querySelector(".tick__name").textContent = project.dataset.short;
  link.querySelector(".tick__when").textContent = project.dataset.when;
  item.appendChild(link);
  list.appendChild(item);
  ticks.set(project, item);
}

// ---------- Filters: only topics some project actually has ----------
const usedTags = new Set(projects.flatMap((p) => p.dataset.tags.split(" ")));
for (const name of FILTERS) {
  if (name !== "All" && !usedTags.has(name)) {
    continue;
  }
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.textContent = name;
  chip.setAttribute("aria-pressed", String(name === activeFilter));
  chip.addEventListener("click", () => applyFilter(name));
  filterBox.appendChild(chip);
}

function applyFilter(name) {
  // Clicking the active topic again goes back to all projects.
  if (name === activeFilter) {
    activeFilter = "All";
  } else {
    activeFilter = name;
  }
  for (const chip of filterBox.children) {
    chip.setAttribute("aria-pressed", String(chip.textContent === activeFilter));
  }
  for (const project of projects) {
    const tags = project.dataset.tags.split(" ");
    const show = activeFilter === "All" || tags.includes(activeFilter);
    project.hidden = !show;
    ticks.get(project).hidden = !show;
  }
  const first = projects.find((p) => !p.hidden);
  if (first) {
    first.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

// ---------- Show the timeline once the projects start ----------
const projectsStart = document.querySelector("#projects");
new IntersectionObserver(
  ([entry]) => {
    const pastIntro = entry.isIntersecting || entry.boundingClientRect.top < 0;
    timeline.classList.toggle("is-visible", pastIntro);
  },
  { rootMargin: "0px 0px -40% 0px" }
).observe(projectsStart);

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
      document.documentElement.style.setProperty("--page-tint", tint);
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
