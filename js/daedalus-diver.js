// Daedalus Diver, scene "The vehicle": the full vehicle CAD assembling itself as you scroll.
// The parts start scattered around the screen, drifting, then fly in one by one (biggest
// first) and lock into place; each one flashes the project tint as it lands.
// Geometry is real: the team's SolidWorks assembly, exported from Onshape and baked by
// scratch bake.py into assets/daedalus-diver/cad/diver.{json,bin} (quantised meshes, feature
// edges, one world matrix per part). Only the scatter and the flight paths are made up.

import * as THREE from "./vendor/three.module.min.js";

const { clamp, smooth, tintOf, scrollProgress } = window.SiteDraw;
const beat = document.querySelector("[data-dd-cad]");

// Seeded random, so the scatter is the same on every visit.
function rand(i) {
  const s = Math.sin(i * 127.1 + 3.3) * 43758.5453;
  return s - Math.floor(s);
}

async function loadModel() {
  const [meta, buf] = await Promise.all([
    fetch("assets/daedalus-diver/cad/diver.json?v=2").then((r) => r.json()),
    fetch("assets/daedalus-diver/cad/diver.bin?v=2").then((r) => r.arrayBuffer()),
  ]);
  const unq = (m, at, count) => {
    const src = new Int16Array(buf, at, count);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = ((src[i] + 32768) / 65535) * m.span + m.min[i % 3];
    }
    return out;
  };
  const meshes = meta.meshes.map((m) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(unq(m, m.pos, m.vc * 3), 3));
    const Idx = m.wide ? Uint32Array : Uint16Array;
    geo.setIndex(new THREE.BufferAttribute(new Idx(buf, m.idx, m.ic), 1));
    geo.computeBoundingSphere();
    const lines = new THREE.BufferGeometry();
    lines.setAttribute("position", new THREE.BufferAttribute(unq(m, m.lin, m.lc), 3));
    return { geo, lines };
  });
  return { meta, meshes };
}

function mount(canvas, model) {
  const tint = new THREE.Color(`rgb(${tintOf(beat.closest(".project")).replace(/\s/g, "")})`);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x202020, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.position.set(-2, 3, 4);
  scene.add(key);
  const camera = new THREE.PerspectiveCamera(24, 1, 0.01, 50);

  // Frame the assembled vehicle: centre it and scale its height to 1 unit.
  const box = new THREE.Box3();
  const parts = model.meta.parts.map((p, i) => {
    const mat = new THREE.Matrix4().fromArray(p.m);
    const { geo, lines } = model.meshes[p.mesh];
    const material = new THREE.MeshStandardMaterial({
      color: 0x8d8d8d, roughness: 0.75, metalness: 0, flatShading: true, transparent: true,
      polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    });
    const edge = new THREE.LineBasicMaterial({ color: 0x0c0c0c, transparent: true, opacity: 0.75 });
    const inner = new THREE.Group();
    inner.add(new THREE.Mesh(geo, material), new THREE.LineSegments(lines, edge));
    inner.applyMatrix4(mat);
    const centre = geo.boundingSphere.center.clone().applyMatrix4(mat);
    box.expandByPoint(centre);
    // Pivot at the part's centre, so it tumbles about itself in flight.
    inner.position.sub(centre);
    const pivot = new THREE.Group();
    pivot.add(inner);
    const radius = geo.boundingSphere.radius * mat.getMaxScaleOnAxis();
    return { pivot, material, edge, centre, radius, seed: i };
  });
  const size = box.getSize(new THREE.Vector3());
  const mid = box.getCenter(new THREE.Vector3());
  const k = 1 / Math.max(size.y, 1e-6);
  const root = new THREE.Group();
  root.scale.setScalar(k);
  scene.add(root);
  const spinner = new THREE.Group();
  spinner.add(root);
  scene.add(spinner);
  root.position.set(-mid.x * k, -mid.y * k, -mid.z * k);

  // Landing order: big parts first, small ones last. Scatter: each part gets its own spot
  // out to the sides (radially, away from the vehicle's axis) and a tumble axis.
  [...parts].sort((a, b) => b.radius - a.radius).forEach((p, rank, list) => {
    p.order = (rank / (list.length - 1)) * 0.8 + rand(rank + 3) * 0.08;
    const side = rand(rank + 11) < 0.5 ? -1 : 1;
    const ang = (rand(rank + 17) - 0.5) * 1.4 + (side < 0 ? Math.PI : 0);
    const dist = (0.36 + rand(rank + 23) * 0.36) / k;
    p.scatter = new THREE.Vector3(
      Math.cos(ang) * dist,
      ((rand(rank + 29) - 0.5) * 0.45) / k,
      Math.sin(ang) * dist * 0.6,
    );
    p.axis = new THREE.Vector3(rand(rank + 31) - 0.5, rand(rank + 37) - 0.5, rand(rank + 41) - 0.5).normalize();
    p.turns = 0.6 + rand(rank + 43) * 0.9;
    p.drift = rand(rank + 47) * 6.28;
    root.add(p.pivot);
  });

  function resize() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, window.innerWidth < 900 ? 1.5 : 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Fit the vehicle (1 unit tall) with room for the scatter around it.
    const fitH = 1.28;
    const dist = fitH / 2 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    camera.position.set(0, dist * 0.28 - 0.07, dist);
    camera.lookAt(0, -0.07, 0);
    camera.updateProjectionMatrix();
  }

  const q = new THREE.Quaternion();
  let clock = 0;
  function render(dt) {
    clock += dt;
    const p = scrollProgress(beat);
    const build = clamp(p / 0.72, 0, 1);
    spinner.rotation.y = -0.6 + clock * 0.12 + p * 1.6;
    for (const part of parts) {
      const t = clamp((build * 1.12 - part.order) / 0.3, 0, 1);
      const e = 1 - Math.pow(1 - t, 3);
      const away = 1 - e;
      // Before it flies, a part floats gently where it was scattered.
      const bob = away * 0.012 / k;
      part.pivot.position.copy(part.centre).addScaledVector(part.scatter, away);
      part.pivot.position.y += Math.sin(clock * 0.9 + part.drift) * bob;
      q.setFromAxisAngle(part.axis, away * part.turns * Math.PI + Math.sin(clock * 0.5 + part.drift) * 0.15 * away);
      part.pivot.quaternion.copy(q);
      const alpha = 0.35 + 0.65 * smooth(t);
      part.material.opacity = alpha;
      part.edge.opacity = 0.75 * alpha;
      // Flash the tint as it locks in.
      const glow = t > 0.75 && t < 1 ? Math.sin(((t - 0.75) / 0.25) * Math.PI) : 0;
      part.material.emissive.copy(tint).multiplyScalar(glow * 0.55);
    }
    renderer.render(scene, camera);
  }

  resize();
  window.addEventListener("resize", resize);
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
  requestAnimationFrame(frame);
}

if (beat) {
  const canvas = beat.querySelector("canvas");
  // Load the model only once the reader gets near it.
  const near = new IntersectionObserver(async ([e]) => {
    if (!e.isIntersecting) {
      return;
    }
    near.disconnect();
    try {
      mount(canvas, await loadModel());
    } catch (err) {
      beat.classList.add("dd-cad--failed");
      console.error(err);
    }
  }, { rootMargin: "150% 0px" });
  near.observe(beat);
}

// ---------------------------------------------------------------------------------------------
// "In action": the scale run (test T010) beside its own logged thrust, current and voltage.
// All three traces are real: current and voltage from the flight controller's log, thrust read
// off the scale in the video at 5 fps (assets/daedalus-diver/t010.json). Times are seconds after
// the first throttle step; video time + 0.14 s = log time (the offset the bench analysis fit).
// The traces draw in up to the video's current frame, so they pause and loop with it.

const syncBox = document.querySelector("[data-dd-sync]");
if (syncBox) {
  const { INK: SYNC_INK, tintOf: tintOfSync } = window.SiteDraw;
  const video = syncBox.querySelector("[data-dd-run]");
  const canvas = syncBox.querySelector(".dd-sync__canvas");
  const tint = tintOfSync(syncBox.closest(".project"));
  const W = 600;
  const H = 800;
  const ctx = canvas.getContext("2d");
  const ratio = Math.min(window.devicePixelRatio || 1, window.innerWidth < 900 ? 1.25 : 2); // iOS caps total canvas memory
  canvas.width = W * ratio;
  canvas.height = H * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);

  const X0 = 40;
  const X1 = 560;
  const PANELS = [
    { key: "thrust", name: "Thrust", unit: "g", lo: 0, hi: 900, fmt: (v) => Math.round(v), tinted: true },
    { key: "curr", name: "Current", unit: "A", lo: 0, hi: 45, fmt: (v) => Math.round(v), tinted: false },
    { key: "volt", name: "Voltage", unit: "V", lo: 13, hi: 16.2, fmt: (v) => v.toFixed(1), tinted: false },
  ];
  const TOP = 40;
  const PANEL_H = 200;
  const GAP = 52;

  let data = null;
  fetch("assets/daedalus-diver/t010.json?v=1").then((r) => r.json()).then((d) => {
    data = d;
    data.t0 = d.video_offset;
    data.t1 = d.video_offset + 7.6;
  });

  function xOf(t) {
    return X0 + ((t - data.t0) / (data.t1 - data.t0)) * (X1 - X0);
  }

  function valueAt(series, t) {
    if (t <= series[0][0]) {
      return series[0][1];
    }
    for (let i = 1; i < series.length; i++) {
      if (series[i][0] >= t) {
        const [ta, va] = series[i - 1];
        const [tb, vb] = series[i];
        return va + ((vb - va) * (t - ta)) / Math.max(tb - ta, 1e-6);
      }
    }
    return series[series.length - 1][1];
  }

  function trace(series, panel, y0, upTo, style) {
    const yOf = (v) => y0 + PANEL_H - ((v - panel.lo) / (panel.hi - panel.lo)) * PANEL_H;
    ctx.strokeStyle = style;
    ctx.beginPath();
    let started = false;
    for (let x = X0; x <= X1; x += 2) {
      const t = data.t0 + ((x - X0) / (X1 - X0)) * (data.t1 - data.t0);
      if (t > upTo) {
        break;
      }
      const y = yOf(valueAt(series, t));
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    return yOf;
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    if (!data) {
      return;
    }
    const now = data.t0 + (video.currentTime || 0);
    const px = xOf(now);
    ctx.font = '22px "Space Mono", monospace';
    PANELS.forEach((panel, i) => {
      const y0 = TOP + i * (PANEL_H + GAP);
      const series = data[panel.key];
      const colour = panel.tinted ? `rgb(${tint})` : `rgb(${SYNC_INK})`;
      // Baseline and the panel's name.
      ctx.strokeStyle = `rgba(${SYNC_INK},0.18)`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(X0, y0 + PANEL_H);
      ctx.lineTo(X1, y0 + PANEL_H);
      ctx.stroke();
      ctx.textAlign = "left";
      ctx.fillStyle = `rgba(${SYNC_INK},0.55)`;
      ctx.fillText(`${panel.name.toUpperCase()} · ${panel.unit}`, X0, y0 - 12);
      // The whole run faintly, then the part already played, bright.
      ctx.lineWidth = 2;
      trace(series, panel, y0, Infinity, `rgba(${SYNC_INK},0.13)`);
      ctx.lineWidth = 2.6;
      const yOf = trace(series, panel, y0, now, colour);
      // Where the video is now, and the reading there.
      const v = valueAt(series, now);
      const py = yOf(v);
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.textAlign = "right";
      ctx.fillStyle = colour;
      ctx.fillText(`${panel.fmt(v)} ${panel.unit}`, X1, y0 - 12);
    });
    // Playhead through all three panels.
    ctx.strokeStyle = `rgba(${SYNC_INK},0.35)`;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    ctx.moveTo(px, TOP - 4);
    ctx.lineTo(px, TOP + 3 * PANEL_H + 2 * GAP);
    ctx.stroke();
    ctx.setLineDash([]);
    // Motors cut: mark it once the video gets there.
    if (now >= data.stop) {
      const sx = xOf(data.stop);
      ctx.textAlign = "center";
      ctx.fillStyle = `rgba(${SYNC_INK},0.5)`;
      ctx.fillText("CUT", sx, TOP + 3 * PANEL_H + 2 * GAP + 24);
    }
  }

  let visible = false;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(canvas);
  function frame() {
    if (visible) {
      render();
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
