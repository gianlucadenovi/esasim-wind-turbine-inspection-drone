<!-- esasim: cover -->
![Wind turbine inspection drone](assets/cover.svg)
<!-- /esasim: cover -->

# Wind turbine inspection drone

An offshore wind turbine (95 m tower, 112 m rotor, parked and locked as it is for every inspection) and a 7 kg inspection quadcopter with a gimbal camera.

1. **Hold station in the wind.** Thousands of drones learn at once (PPO, warm-started from a hand-written controller) to hold a point, or follow a moving one, next to the tower in wind up to 14 m/s with gusts, turbulence and sudden shifts of direction of 40–140°. The test compares the policy with the hand-written controller, wind band by wind band.
2. **Learn to see defects.** Photos of many turbines, each painted with its own defects (cracks, rust with streaks, leading-edge erosion, lightning burns), rendered as a real camera takes them: sun and haze, lens distortion, vignetting, motion blur, sensor noise, JPEG. The labels are exact, from the 3D position of every defect. A YOLO detector is fine-tuned on them and tested on turbines it never saw.
3. **Inspect the turbine.** The drone flies the inspection plan: four vertical passes of the tower, a pass over the nacelle, then four passes along each blade (pressure side, leading edge, suction side, trailing edge), keeping 9 m from the surface and at least 4 m from everything on its transfers. Every 2.5 m the gimbal camera takes a photo, the detector looks at it, and each finding is placed on the turbine in 3D. The report lists what was found, what was missed and why, and every false alarm.

The turbine of the 3D view and of the inspection is the same one, with the same textures, so what the 3D view's gimbal camera shows is what the photos show.

## Flows

- **0 · Make the 3D models** — run once: builds `models/turbine.glb` and `models/drone.glb` into the assets.
- **1 · Hold station in the wind** — keeps `turbine-policy/hold-policy.pt`.
- **2 · Learn to see defects** — keeps `turbine-detector/defect-detector.pt`.
- **3 · Inspect the turbine** — uses both if they are there (else the hand-written controller, and the true defects in place of the detector).

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Drones & aerial).

### Blueprints in this repository

None yet.

Keys pasted in blocks (secret settings) are not saved here. Datasets, results and the team stay in EsaSim.
