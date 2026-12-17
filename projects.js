// Every project on the site. To add one, copy an entry, change the fields, and put a
// thumbnail in assets/projects/. Tags must come from TYPES or AREAS below.

export const TYPES = ["Hardware", "Software", "Research"];
export const AREAS = ["Robotics", "AI", "Aerospace"];

export const PROJECTS = [
  {
    title: "Quadruped Locomotion via Deep RL",
    where: "ARCL, Caltech",
    year: "2026",
    blurb: "A gated residual policy on top of a frozen walker teaches a Go1 quadruped to climb ledges: 96% success, vs 0% for a policy trained from scratch.",
    tags: ["Research", "Software", "Robotics", "AI"],
    image: "assets/projects/quadruped.jpg",
  },
  {
    title: "fMCTS: Real-Time Planning via Flow Matching",
    where: "ARCL, Caltech · RSS 2027 (under review)",
    year: "2026",
    blurb: "Flow matching learns what a tree search would choose, so an autonomous RC car can plan long horizons in real time.",
    tags: ["Research", "Software", "Robotics", "AI"],
    image: "assets/projects/fmcts.jpg",
  },
  {
    title: "Plan Shallow While You Learn",
    where: "NeurIPS 2026 workshop · first author",
    year: "2026",
    blurb: "While a world model adapts to new physics, a planner should spend its compute on search breadth instead of imagination depth.",
    tags: ["Research", "Software", "AI"],
    image: "assets/projects/continual-wm.jpg",
  },
  {
    title: "Physics-Informed Neural ODEs",
    where: "SURF · AI Institute in Dynamic Systems, UW",
    year: "2026",
    blurb: "Learning dynamics from data, one hard case at a time: unknown friction, a chaotic double pendulum, the Duffing oscillator, and cylinder wake flow.",
    tags: ["Research", "Software", "AI"],
    image: "assets/projects/surf-node.jpg",
  },
  {
    title: "Daedalus Diver",
    where: "PARSEC, Caltech rocketry",
    year: "2026",
    blurb: "A coaxial ducted-fan hover vehicle: CAD, a custom thrust test rig, and logged bench tests to push thrust-to-weight.",
    tags: ["Hardware", "Aerospace"],
    image: "assets/projects/daedalus-diver.jpg",
  },
  {
    title: "Rocket Center-of-Mass Emulator",
    where: "PARSEC · Guidance, Navigation & Controls",
    year: "2026",
    blurb: "A stepper-driven lead screw slides the battery pack to mimic a rocket's shifting center of mass, with interrupt-driven Arduino firmware.",
    tags: ["Hardware", "Software", "Aerospace"],
    image: "assets/projects/rocket-com.jpg",
  },
  {
    title: "Autonomous Mapping Robot",
    where: "ME 129, Caltech",
    year: "2026",
    blurb: "A small robot that follows lines, maps a street grid as it drives, and explores and navigates it on its own.",
    tags: ["Hardware", "Software", "Robotics"],
    image: "assets/projects/me129-robot.jpg",
  },
  {
    title: "2-DOF Object-Tracking Gimbal",
    where: "ME 8, Caltech",
    year: "2025",
    blurb: "A 3D-printed pan/tilt camera gimbal that scans a room, detects objects with OpenCV, and decides for itself what to look at next.",
    tags: ["Hardware", "Software", "Robotics"],
    image: "assets/projects/gimbal.jpg",
  },
  {
    title: "Autonomous Drone Navigation",
    where: "NJ GSET · IEEE URTC 2024",
    year: "2024",
    blurb: "Comparing A* and RRT* path planning on a DJI Tello drone flying through indoor mazes. Published at IEEE URTC.",
    tags: ["Research", "Software", "Robotics", "Aerospace"],
    image: "assets/projects/drone-nav.jpg",
  },
  {
    title: "Hoist Crane",
    where: "Personal project",
    year: "2026",
    blurb: "A motor-driven hoist crane designed in CAD and 3D-printed from scratch.",
    tags: ["Hardware"],
    image: "assets/projects/hoist-crane.jpg",
  },
];
