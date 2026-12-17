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
  const shown = projects.filter((p) => !p.hidden);
  dot.hidden = shown.length === 0;
  if (dot.hidden) {
    return;
  }
  placeDotOn(shown);
}
function placeDotOn(projects) {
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

// ---------- Tracks: the reader picks ML Research or Hardware ----------
// Only the chosen track's projects (data-track on each section) show, on the page and on the
// timeline. js/tracks.js draws the chooser and sends "track:choose".
const TRACK_NAMES = { ml: "ML Research", hardware: "Hardware" };
let track = null;
let pastIntro = false;
const projectsBox = document.querySelector("#projects");
const soon = document.querySelector(".track-soon");
const endLabel = document.querySelector("[data-end-label]");
const switchLink = document.querySelector("[data-switch]");
const timelineHead = document.createElement("p");
timelineHead.className = "timeline__head";
timeline.prepend(timelineHead);

function otherTrack(name) {
  if (name === "ml") {
    return "hardware";
  }
  return "ml";
}

function setTrack(name, scrollTo) {
  track = name;
  document.documentElement.dataset.track = name;
  for (const project of projects) {
    const on = project.dataset.track === name;
    project.hidden = !on;
    ticks.get(project).hidden = !on;
  }
  const shown = projects.filter((p) => !p.hidden);
  soon.hidden = shown.length > 0;
  soon.querySelector("[data-track-name]").textContent = TRACK_NAMES[name];
  if (shown.length) {
    endLabel.textContent = `End of the ${TRACK_NAMES[name]} track`;
  } else {
    endLabel.textContent = "Nothing on this track yet";
  }
  switchLink.innerHTML = `Switch to ${TRACK_NAMES[otherTrack(name)]} <i>&rarr;</i>`;
  timelineHead.innerHTML = `<span>${TRACK_NAMES[name]}</span><a href="#tracks">Switch</a>`;
  timeline.classList.toggle("is-visible", pastIntro);
  placeDot();
  document.dispatchEvent(new CustomEvent("track:set", { detail: name }));
  if (scrollTo) {
    scrollTo.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

document.addEventListener("track:choose", (e) => setTrack(e.detail, projectsBox));
switchLink.addEventListener("click", (e) => {
  if (track === null) {
    return; // no track yet: the link just goes up to the chooser
  }
  e.preventDefault();
  setTrack(otherTrack(track), projectsBox);
});

// Until a track is chosen, no project shows.
for (const project of projects) {
  project.hidden = true;
  ticks.get(project).hidden = true;
}
// A link straight to #ml, #hardware or a project opens that track.
const hash = decodeURIComponent(location.hash.slice(1));
const linked = projects.find((p) => p.id === hash);
if (TRACK_NAMES[hash]) {
  setTrack(hash, projectsBox);
} else if (linked) {
  setTrack(linked.dataset.track, linked);
}

// ---------- Show the timeline once the projects start ----------
const projectsStart = document.querySelector("#projects");
new IntersectionObserver(
  ([entry]) => {
    pastIntro = entry.isIntersecting || entry.boundingClientRect.top < 0;
    timeline.classList.toggle("is-visible", pastIntro && track !== null);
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
        // If the phone refuses to autoplay (e.g. Low Power Mode), offer a play button instead.
        video.play().catch(() => {
          video.controls = true;
        });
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
