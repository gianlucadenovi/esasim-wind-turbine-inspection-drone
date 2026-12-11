<!-- esasim: cover -->
![Wind turbine inspection drone](assets/cover.jpg)
<!-- /esasim: cover -->

<div align="center">

<!-- Banner: upload a picture named banner.png under Data › Readme pictures (the drone beside a blade at sunset, from the Side camera with Structure on, works well), then: ![Wind turbine inspection drone](pictures/banner.png) -->

# Wind turbine inspection drone

**An inspection hexacopter learns to hold its position in gusty, shifting wind, a camera detector learns to find defects on wind turbine photos, then the drone inspects a whole turbine — its tower, its nacelle and the three blades — live in 3D: it takes off from beside the tower, flies the inspection, photographs every metre of surface it can, marks each defect on the turbine and lands with a report.**

The drone is an M600-class hexacopter with a Zenmuse XT2-class camera, flown by a learned policy in a physics model of its six rotors, its battery and the wind. The turbine is a full 3D model (74 m tower, 68 m rotor) standing on a hill by the sea, its rotor parked wherever it happened to stop. Every photo the drone takes is rendered from that same turbine, painted with its own defects, and checked by the detector; what it finds is placed back on the turbine in 3D.

![type](https://img.shields.io/badge/type-Drones-blue) ![language](https://img.shields.io/badge/language-Python-3776AB) ![runs on](https://img.shields.io/badge/runs%20on-NVIDIA%20%7C%20CPU-6f42c1) ![method](https://img.shields.io/badge/method-Reinforcement%20learning%20(PPO)%20%2B%20YOLO-orange) ![physics](https://img.shields.io/badge/physics-PyTorch%20%7C%20MuJoCo-2b6cb0) [![made with](https://img.shields.io/badge/made%20with-EsaSim-0b7285)](https://esacode.com/)

</div>

## Overview

Wind turbines are inspected by drone a few times a year: the rotor is braked and locked, a crew sets up at the tower's foot, and a drone flies up and down the tower and along every blade taking close photos, a few millimetres of surface per pixel. It is hard flying: within 8 m of a 70 m structure, in wind that gusts and turns, with a camera that has to stay on a surface a few metres wide.

This project splits the job as a real system does:

- **A mission planner** (written by hand) lays out the route before take-off: the passes along the tower and the blades, the transfers between them, the speeds, where the drone faces and when it goes home.
- **A learned policy** (PPO) flies it: it reads where the drone is, how fast it moves and how far it is from the planner's point, and sets the thrust of its six rotors, holding the line against the wind.
- **A detector** (YOLO) looks at every photo and finds the defects.

Nobody writes the flying: the policy learned it on thousands of drones at once, in wind up to 14 m/s with gusts, turbulence and sudden shifts of direction.

## Flows

Run them in this order:

- **0 · Make the 3D models**: once, before anything else: the turbine and the drone as the 3D views and the photos draw them, into the project's assets.
- **1 · Hold station in the wind**: thousands of drones at once (4,096 on a GPU) learn to hold a point, or follow a moving one, next to the tower in gusty, suddenly shifting wind. PPO starts from a hand-written controller and improves on it; the test compares the two wind band by wind band, and one tower pass is then flown live in 12 m/s. The policy goes to `turbine-policy/hold-policy.pt`.
- **2 · Learn to see defects**: photos of many turbines (12 by default), each painted with its own defects (cracks, rust, leading-edge erosion, lightning burns), rendered as a real camera takes them (sun and haze, lens distortion, vignetting, motion blur, sensor noise, JPEG), with exact labels from the 3D position of every defect. A YOLO detector (YOLO11s) is fine-tuned on them and tested on turbines it never saw. It goes to `turbine-detector/defect-detector.pt`.
- **3 · Inspect the turbine**: the whole inspection, live, with the views below. It uses the policy and the detector if they are there; without them it flies with the hand-written controller and marks the true defects instead of detected ones.
- **Maintenance · Probe the marketplace models**: scratch work on the turbine and hexacopter models (geometry, textures, node names).

## The inspection

1. **On the ground.** The drone stands on the pad beside the tower's door stairs, motors off. The crew's checks, then the motors start, idle, and spin up; dust blows off the ground and the grass bends in the downwash.
2. **The rotor.** It is parked wherever it stopped (blade A within 60° of straight down). Its angle is read before take-off, as a crew reads the turbine's SCADA azimuth and checks it from the ground (±0.5°), and the blade passes are laid out for the measured angle. The drone then flies against the true one.
3. **Take-off.** Straight up 12 m; the landing legs fold up 90° above 4 m.
4. **The passes**, in an order that changes every run (the run's seed):
   - the tower, its four sides, up or down;
   - the nacelle, from its side, level with its roof;
   - each blade: trailing edge, downwind side, leading edge, upwind face.
   
   Each pass keeps about 8 m from the surface and backs off wherever something else comes within 4 m; the transfers between passes take the shortest of a few routes that keep 4 m from every surface. 2 m/s on passes, 3.5 m/s between them, slowing before every sharp turn.
5. **The camera** is fixed to the drone, looking straight ahead; its mount keeps it level against the drone's lean up to ±20°, and only its zoom moves. So the drone flies level with the surface it photographs and turns to face it (and between passes already faces where the next one starts). The zoom keeps about 4 mm of surface per pixel at whatever distance the wind leaves it.
6. **Photos** every 2.5 m along a pass. Each is rendered from the turbine as the camera sees it, checked by the detector, and the surface it covers is marked: green where seen well enough and clear, red where something was found.
7. **Home.** At the end of the plan, when the battery reaches its 30 % reserve, or when you press **Finish**, the drone flies a safe route back over the pad, lowers its legs at 4 m, lands and stops its motors.
8. **A collision** (the drone within 0.8 m of a turbine's surface) breaks it: it tumbles to the ground and the mission fails. What it covered before is still in the report.

## The drone

| Part | What is simulated |
|---|---|
| **Body** | an M600-class hexacopter, 11.9 kg with the camera, six rotors at their real positions |
| **Rotors** | each thrust follows its command with a motor lag; the yaw comes only from the rotors' reaction torques; drawn as translucent discs when they spin fast |
| **Air** | drag sideways and vertically; it acts 6 cm above the centre of mass, so the wind also tilts the drone (a moment) |
| **Wind** | a mean that changes speed and, suddenly, direction; turbulence (15 %); gusts. The mean is set by the **Wind** setting or the slider in the view |
| **Battery** | six TB48S packs: about 32 minutes of hover, drawn faster when the motors work harder |
| **Camera** | a Zenmuse XT2-class camera under the body: fixed ahead, passively levelled to ±20°, zoom only |
| **Landing legs** | down on the ground and below 4 m, folded up 90° above |
| **Position** | the controller gets the true position, as from an RTK GNSS fix (1–2 cm); positions are metres east, north and up from the tower's foot, as inspection software uses them about a surveyed point |

## The views

- **Main**: the drone at work on the island (sea, grass and trees in the wind, rocks, a lighthouse, a second turbine turning on the next hill). Camera modes: **Director** (the default: a low shot by the pad for take-off and landing, then shots that cut between following, side, orbit, above and a long lens from the field), **Follow**, **Behind**, **Side**, **Free** (drag to turn, right-drag to move, wheel to zoom; **W A S D**, **E / Q**, **Shift** to fly; the camera never goes into the ground or a turbine).
  - **Structure**: the inspection drawn over the scene: the coloured cells, the camera's field of view, the drone's path (blue) beside the planned route (red), the thrust of each rotor, gravity, the wind's push and the moment it makes.
  - **Sound**: the sea, gulls, the wind (louder as it blows harder) and the rotors (pitch and volume with their speed). **Record** keeps it in the video.
  - The view's own tools (3D mouse, Picture, Record, settings), the **Wind** slider, **Inspection colours** and **Finish**; the battery at the bottom left; at the end, what was found (or why the mission failed).
- **Camera**: what the drone's camera sees, drawn live in the browser with the look of an onboard camera (colour fringing, noise, darker corners, muted colours, now and then a glitch of the video link), with the zoom, the distance to the surface, the detail per pixel and the RTK position.
- **Analytics / events**: wind, distance off the route, distance to the surface, zoom, detail, surface covered, photos, defects found, false alarms and battery, with every event.
- **Findings**: every finding with the photo it was found on (click to enlarge).
- **Report**: the inspection's report.

## Where it runs

- **NVIDIA GPU**: the way to train flow 1 (thousands of drones at once in PyTorch) and flow 2 (YOLO fine-tuning). Flow 3 renders its photos with MuJoCo's offscreen renderer (EGL on a Linux worker without a screen) and runs on any worker with a GPU or a fast CPU.
- **CPU**: works for everything, with 512 drones at once in flow 1; fine to try, slow to learn.

## What you need

- A machine with the EsaSim worker (Project › Compute), with an NVIDIA GPU for training.
- Python packages, installed by the worker the first time: `torch` (with CUDA on NVIDIA machines), `numpy`, `scipy`, `mujoco`, `trimesh`, `Pillow`, `ultralytics`. YOLO11s's starting weights are downloaded by Ultralytics; nothing else, and no account or key.
- The project's assets: the turbine (`wind_turbine*`), the island (`models/terrain-*.glb`), the scenes, textures and sounds. They come with the project.

## How to run it

1. Under **Compute**, check that a machine with an NVIDIA GPU is available for this project.
2. Run **0 · Make the 3D models** once.
3. Run **1 · Hold station in the wind** (20 minutes by default; **Finish** ends it early and keeps the policy).
4. Run **2 · Learn to see defects** (it renders the photos, then trains).
5. Run **3 · Inspect the turbine** and watch: about 10 minutes of flight. Turn on **Structure** to see the route and the forces, **Sound** to hear it; move the **Wind** slider to make it harder; **Finish** sends it home.

Flow 3 also runs straight away, before 1 and 2: it then flies with the hand-written controller and shows the true defects.

## Settings worth knowing

- **Inspect the turbine**: **Wind** (9 m/s), **Speed** (1 = real time), **Parts** (Everything, Tower and nacelle, Blades), **Photo every** (2.5 m), **Confidence** (0.35, the detector's threshold), **Seed** (0: a new turbine, new defects, a new rotor angle and a new order of passes every run).
- **Hold station in the wind**: **Drones** (0: 4,096 on a GPU, 512 on a CPU), **Minutes** (20), **Start** (Continue from the last policy, or from nothing), **Show flight** (a live tower pass after training).
- **Learn to see defects**: **Images** (1,200), **Turbines** (12), **Epochs** (40), **Image size** (960).

## What you get

- `turbine-policy/hold-policy.pt` and `turbine-detector/defect-detector.pt`, with their learning curves and test metrics.
- From each inspection:
  - **findings.csv**: every finding (kind, part, the true defect it matched, confidence, position, size, photo, time) and every false alarm;
  - the **photos** with what the detector marked;
  - the **report**: pilot, detector, wind, flight time, position error, photos, surface covered (overall and part by part), found, missed and why, false alarms;
  - **metrics/flight.csv**: the first three minutes of flight at every control step, for checking how smoothly it flies.

## Engineering notes

How this maps on a real inspection, and where it is simpler:

- **Frames**: the route is a list of points every 0.5 m in a local frame (metres east, north and up from the tower's foot), each with what it photographs, its speed and its pass. A real system ties that frame to a surveyed point (an RTK base on the pad); the Camera view shows the position as latitude and longitude about one.
- **Position**: real drones blend RTK GNSS (1–2 cm), the gyros and accelerometers and a barometer in a navigation filter. Here the controller gets the true position, a fair stand-in at RTK's accuracy. Not modelled: GNSS shadowing and multipath beside a steel tower, and the LiDAR or camera range that real systems add to hold the distance to the surface.
- **The turbine's pose**: the rotor's angle changes from visit to visit and is measured before the flight; the nacelle's heading is taken as known. A real system would also check the blade's position from the camera during the flight.
- **Planner and policy**: the planner decides where to go and which way to face; the policy only flies. Letting the policy choose its standoff and heading from what the camera sees would be the next step.

## Data and licences

- No dataset is read: the photos are rendered and the flights simulated.
- Wind turbine: "Wind Turbine" by **Sket_h** ([sketchfab.com/skettch](https://sketchfab.com/skettch)), CC BY 4.0, split into its moving parts (marketplace: Wind turbine, kinematic).
- Land (the island the turbines stand on): **Chris Bibb** — [sketchfab.com/chrisbibb](https://sketchfab.com/chrisbibb).
- Lighthouse ("FREE Old Style Lighthouse Assets (fixed)", CC BY 4.0): **aresdavide94** — [sketchfab.com/aresdavide94](https://sketchfab.com/aresdavide94).
- Trees ("Tree Animate", CC BY 4.0): **Node_λrt** — [sketchfab.com/Node_Art](https://sketchfab.com/Node_Art) (the model file names RandyGF, [sketchfab.com/RandyGF](https://sketchfab.com/RandyGF), as its author).
- Rocks ("Rocks Variants", CC BY 4.0): **RBG_illustrations** — [sketchfab.com/RBG_illustrations](https://sketchfab.com/RBG_illustrations).
- Hexacopter: the marketplace's hexa_xt2 model.
- Sounds (sea, gulls, wind, rotors): synthesised for this project.
- YOLO11 by Ultralytics (AGPL-3.0). MuJoCo by Google DeepMind (Apache 2.0). PyTorch (BSD-3-Clause).
- The code of the blocks is EsaSim's.

## Notes

- The views play the flight 3.5 s behind the worker: it uploads its data in bursts every 2–3 seconds, and the buffer keeps the drone moving smoothly between them.
- The second turbine on the next hill is scenery: it turns, and the drone keeps clear of it, but it is not inspected.
- The nacelle's top cannot be photographed by a camera that only looks ahead; the nacelle pass sees its side.

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Drones & aerial).

### Blueprints in this repository

- [0 · Make the 3D models](blueprints/0-make-the-3d-models.json) · 1 block · version 1
- [1 · Hold station in the wind](blueprints/1-hold-station-in-the-wind.json) · 9 blocks · version 1
- [2 · Learn to see defects](blueprints/2-learn-to-see-defects.json) · 8 blocks
- [3 · Inspect the turbine](blueprints/3-inspect-the-turbine.json) · 11 blocks · version 17
- [Maintenance · Probe the marketplace models](blueprints/maintenance-probe-the-marketplace-models.json) · 2 blocks · version 1

### Workspace blocks it uses

- [Wind turbine inspection drone](blocks/ws-wind-turbine-inspection-drone) · version 42
- [Findings with photos](blocks/ws-findings-with-photos) · version 1
- [Turbine and drone probe (scratch)](blocks/ws-turbine-and-drone-probe-scratch) · version 6

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/):

- [LICENSE_333380157](assets/LICENSE_333380157) · 1.2 KB
- [LICENSE_692872780](assets/LICENSE_692872780) · 1.2 KB
- [README_333380157.md](assets/README_333380157.md) · 4.4 KB
- [README_692872780.md](assets/README_692872780.md) · 4.0 KB
- [cover_333380157.webp](assets/cover_333380157.webp) · 32 KB
- [cover_692872780.webp](assets/cover_692872780.webp) · 17 KB
- [covers/928cafd0-3f68-4d04-a454-63f08750897f.png](assets/covers/928cafd0-3f68-4d04-a454-63f08750897f.png) · 546 KB
- [demo_333380157.json](assets/demo_333380157.json) · 105 KB
- [demo_692872780.json](assets/demo_692872780.json) · 29 KB
- [flight_333380157.csv](assets/flight_333380157.csv) · 531 KB
- [flight_333380157.png](assets/flight_333380157.png) · 95 KB
- [hexa_xt2.lab_333380157.json](assets/hexa_xt2.lab_333380157.json) · 1.7 KB
- [hexa_xt2_333380157.preview.glb](assets/hexa_xt2_333380157.preview.glb) · 4.7 MB
- [hexa_xt2_333380157.profile.json](assets/hexa_xt2_333380157.profile.json) · 4.5 KB
- [hexa_xt2_333380157.xml](assets/hexa_xt2_333380157.xml) · 20 KB
- [hexa_xt2__base_link__Reflective000000_333380157.obj](assets/hexa_xt2__base_link__Reflective000000_333380157.obj) · 182 KB
- [hexa_xt2__base_link__Reflective16203E_333380157.obj](assets/hexa_xt2__base_link__Reflective16203E_333380157.obj) · 2.2 MB
- [hexa_xt2__base_link__Reflective3A3074_333380157.obj](assets/hexa_xt2__base_link__Reflective3A3074_333380157.obj) · 25 KB
- [hexa_xt2__base_link__Reflective404041_333380157.obj](assets/hexa_xt2__base_link__Reflective404041_333380157.obj) · 206 KB
- [hexa_xt2__base_link__Reflective41A95C_333380157.obj](assets/hexa_xt2__base_link__Reflective41A95C_333380157.obj) · 19 KB
- [hexa_xt2__base_link__Reflective5B9DEC_333380157.obj](assets/hexa_xt2__base_link__Reflective5B9DEC_333380157.obj) · 377 KB
- [hexa_xt2__base_link__Reflective65669E_333380157.obj](assets/hexa_xt2__base_link__Reflective65669E_333380157.obj) · 2.2 MB
- [hexa_xt2__base_link__Reflective6C737D_333380157.obj](assets/hexa_xt2__base_link__Reflective6C737D_333380157.obj) · 31 KB
- [hexa_xt2__base_link__Reflective7B5987_333380157.obj](assets/hexa_xt2__base_link__Reflective7B5987_333380157.obj) · 65 KB
- [hexa_xt2__base_link__Reflective823990_333380157.obj](assets/hexa_xt2__base_link__Reflective823990_333380157.obj) · 17 KB
- [hexa_xt2__base_link__ReflectiveABABAB_333380157.obj](assets/hexa_xt2__base_link__ReflectiveABABAB_333380157.obj) · 76 KB
- [hexa_xt2__base_link__ReflectiveB1861A_333380157.obj](assets/hexa_xt2__base_link__ReflectiveB1861A_333380157.obj) · 983 KB
- [hexa_xt2__base_link__ReflectiveB2B5CE_333380157.obj](assets/hexa_xt2__base_link__ReflectiveB2B5CE_333380157.obj) · 97 KB
- [hexa_xt2__base_link__ReflectiveD75B43_333380157.obj](assets/hexa_xt2__base_link__ReflectiveD75B43_333380157.obj) · 1.1 MB
- [hexa_xt2__base_link__ReflectiveDBEE11_333380157.obj](assets/hexa_xt2__base_link__ReflectiveDBEE11_333380157.obj) · 1.4 KB
- [hexa_xt2__base_link__ReflectiveE56077_333380157.obj](assets/hexa_xt2__base_link__ReflectiveE56077_333380157.obj) · 50 KB
- [hexa_xt2__base_link__Standard131515_333380157.obj](assets/hexa_xt2__base_link__Standard131515_333380157.obj) · 28 KB
- [hexa_xt2__base_link__Standard596D68_333380157.obj](assets/hexa_xt2__base_link__Standard596D68_333380157.obj) · 471 KB
- [hexa_xt2__base_link__Standard6E979B_333380157.obj](assets/hexa_xt2__base_link__Standard6E979B_333380157.obj) · 667 KB
- [hexa_xt2__gimbal_pitch__Reflective16203E_333380157.obj](assets/hexa_xt2__gimbal_pitch__Reflective16203E_333380157.obj) · 122 KB
- [hexa_xt2__gimbal_pitch__Reflective7B5987_333380157.obj](assets/hexa_xt2__gimbal_pitch__Reflective7B5987_333380157.obj) · 9.9 KB
- [hexa_xt2__gimbal_pitch__ReflectiveABABAB_333380157.obj](assets/hexa_xt2__gimbal_pitch__ReflectiveABABAB_333380157.obj) · 75 KB
- [hexa_xt2__gimbal_pitch__ReflectiveB07EA4_333380157.obj](assets/hexa_xt2__gimbal_pitch__ReflectiveB07EA4_333380157.obj) · 688 B
- [hexa_xt2__gimbal_pitch__ReflectiveE56077_333380157.obj](assets/hexa_xt2__gimbal_pitch__ReflectiveE56077_333380157.obj) · 79 KB
- [hexa_xt2__gimbal_roll__Reflective16203E_333380157.obj](assets/hexa_xt2__gimbal_roll__Reflective16203E_333380157.obj) · 421 KB
- [hexa_xt2__gimbal_roll__Reflective65669E_333380157.obj](assets/hexa_xt2__gimbal_roll__Reflective65669E_333380157.obj) · 299 KB
- [hexa_xt2__gimbal_roll__ReflectiveB1861A_333380157.obj](assets/hexa_xt2__gimbal_roll__ReflectiveB1861A_333380157.obj) · 50 KB
- [hexa_xt2__leg_l__Reflective16203E_333380157.obj](assets/hexa_xt2__leg_l__Reflective16203E_333380157.obj) · 164 KB
- [hexa_xt2__leg_l__Standard613233_333380157.obj](assets/hexa_xt2__leg_l__Standard613233_333380157.obj) · 129 KB
- [hexa_xt2__leg_r__Reflective16203E_333380157.obj](assets/hexa_xt2__leg_r__Reflective16203E_333380157.obj) · 166 KB
- [hexa_xt2__leg_r__Standard613233_333380157.obj](assets/hexa_xt2__leg_r__Standard613233_333380157.obj) · 130 KB
- [hexa_xt2__prop_1__Reflective16203E_333380157.obj](assets/hexa_xt2__prop_1__Reflective16203E_333380157.obj) · 132 KB
- [hexa_xt2__prop_1__ReflectiveA06D23_333380157.obj](assets/hexa_xt2__prop_1__ReflectiveA06D23_333380157.obj) · 105 KB
- [hexa_xt2__prop_2__Reflective16203E_333380157.obj](assets/hexa_xt2__prop_2__Reflective16203E_333380157.obj) · 132 KB
- [hexa_xt2__prop_2__ReflectiveA06D23_333380157.obj](assets/hexa_xt2__prop_2__ReflectiveA06D23_333380157.obj) · 105 KB
- [hexa_xt2__prop_3__Reflective16203E_333380157.obj](assets/hexa_xt2__prop_3__Reflective16203E_333380157.obj) · 132 KB
- [hexa_xt2__prop_3__ReflectiveA06D23_333380157.obj](assets/hexa_xt2__prop_3__ReflectiveA06D23_333380157.obj) · 105 KB
- [hexa_xt2__prop_4__Reflective16203E_333380157.obj](assets/hexa_xt2__prop_4__Reflective16203E_333380157.obj) · 132 KB
- [hexa_xt2__prop_4__ReflectiveA06D23_333380157.obj](assets/hexa_xt2__prop_4__ReflectiveA06D23_333380157.obj) · 105 KB
- [hexa_xt2__prop_5__Reflective16203E_333380157.obj](assets/hexa_xt2__prop_5__Reflective16203E_333380157.obj) · 132 KB
- [hexa_xt2__prop_5__ReflectiveA06D23_333380157.obj](assets/hexa_xt2__prop_5__ReflectiveA06D23_333380157.obj) · 105 KB
- [hexa_xt2__prop_6__Reflective16203E_333380157.obj](assets/hexa_xt2__prop_6__Reflective16203E_333380157.obj) · 132 KB
- [hexa_xt2__prop_6__ReflectiveA06D23_333380157.obj](assets/hexa_xt2__prop_6__ReflectiveA06D23_333380157.obj) · 105 KB
- [models/drone.glb](assets/models/drone.glb) · 44 KB
- [models/lighthouse.glb](assets/models/lighthouse.glb) · 3.0 MB
- and 102 more

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
