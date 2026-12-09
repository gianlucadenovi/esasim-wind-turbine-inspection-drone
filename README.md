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

- [0 · Make the 3D models](blueprints/0-make-the-3d-models.json) · 1 block · version 1
- [1 · Hold station in the wind](blueprints/1-hold-station-in-the-wind.json) · 9 blocks · version 1
- [2 · Learn to see defects](blueprints/2-learn-to-see-defects.json) · 8 blocks
- [3 · Inspect the turbine](blueprints/3-inspect-the-turbine.json) · 12 blocks · version 13
- [Maintenance · Probe the marketplace models](blueprints/maintenance-probe-the-marketplace-models.json) · 2 blocks · version 1

### Workspace blocks it uses

- [Wind turbine inspection drone](blocks/ws-wind-turbine-inspection-drone) · version 23
- [Turbine and drone probe (scratch)](blocks/ws-turbine-and-drone-probe-scratch) · version 6

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/):

- [LICENSE_333380157](assets/LICENSE_333380157) · 1.2 KB
- [LICENSE_692872780](assets/LICENSE_692872780) · 1.2 KB
- [README_333380157.md](assets/README_333380157.md) · 4.4 KB
- [README_692872780.md](assets/README_692872780.md) · 4.0 KB
- [cover_333380157.webp](assets/cover_333380157.webp) · 32 KB
- [cover_692872780.webp](assets/cover_692872780.webp) · 17 KB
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
- [models/terrain-far.glb](assets/models/terrain-far.glb) · 1.2 MB
- [models/terrain-near.glb](assets/models/terrain-near.glb) · 2.9 MB
- and 85 more

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
