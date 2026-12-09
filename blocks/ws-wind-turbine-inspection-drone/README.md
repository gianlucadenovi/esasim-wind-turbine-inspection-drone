# Wind turbine inspection drone

An onshore turbine on Northumberlandia and an M600-class hexacopter with a Zenmuse XT2: make the 3D models, learn to fly the six rotors and hold station in gusty shifting wind (PPO), learn to see crac

Mode picks the job. Make the 3D models: models/turbine.glb and models/drone.glb (keep them in the assets folder models). Learn to hold station: the hexacopter as a rigid body with six rotors, gravity and wind; the policy sets the six thrusts 50 times a second. PPO on thousands of drones at once (GPU or CPU), warm-started by imitating a hand-written cascade autopilot, tested against it per wind band; then one tower pass flown live in 12 m/s. Learn to see defects: renders photos of many turbines as a real camera takes them (haze, distortion, vignetting, blur, noise, JPEG) with exact labels, fine-tunes YOLO and shows it on turbines it never saw. Turbine: wire the marketplace turbine (project assets wind_turbine*) to Turbine; its surfaces are measured on the mesh, and each run paints its damage onto patches of the turbine's own texture. Inspect the turbine: flies the plan (4 tower passes, the nacelle, 4 passes per blade) with the policy wired to Policy, takes a photo every 2.5 m, runs the detector wired to Detector, places each finding in 3D and writes the report. Telemetry: drone, cam (gimbal pose), findings, photo, mission, train, event. Controls (channel control): wind, finish.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-wind-turbine-inspection-drone` · version 23 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `policy` Policy | Files (pt) | hold-policy.pt from Learn to hold station (to continue it, or to fly the inspection) Several connections. Optional. |
| `detector` Detector | Files (pt) | defect-detector.pt from Learn to see defects Several connections. Optional. |
| `terrain` Terrain | Files (glb) | terrain-near.glb and terrain-far.glb (the site, in the assets folder models): the camera sees them, the flight plan keeps clear of them Several connections. Optional. |
| `turbine` Turbine | Files | The marketplace turbine: wind_turbine*.xml with its meshes and textures (project assets wind_turbine*). Without it, the parametric turbine. Several connections. Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `models` 3D models | Files (glb, json) | turbine.glb, drone.glb, turbine-defects.json |
| `policy` Policy | Files (pt) | hold-policy.pt |
| `detector` Detector | Files (pt) | defect-detector.pt (YOLO) |
| `curve` Learning curve | Table (csv) |  |
| `test` Hold test | Table (csv) | Policy against the hand-written controller, per wind band |
| `examples` Detector examples | Files (jpg) |  |
| `photos` Inspection photos | Files (jpg) |  |
| `findings` Findings | Table (csv) |  |
| `report` Report | Text (md) |  |
| `metrics` Numbers | Metrics (json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `mode` Mode | select | `"Inspect the turbine"` |  |
| `wind` Wind (m/s) | number | `9` | Inspect: the mean wind; gusts, turbulence and sudden shifts come with it |
| `speed` Speed (x real time) | number | `2` | Inspect: how fast the flight plays; the photos may slow it |
| `parts` Inspect | select | `"Everything"` |  |
| `detail_mm` Camera: detail to zoom for (mm per pixel) | number | `4` | The zoom is set for this detail on the surface at the distance the drone really is (the wind moves it): it compensates the distance, up to its end (x1 to about x8.5) |
| `gsd_max_mm` Counts as inspected at (mm per pixel) or finer | number | `6` | A patch of surface turns green or red only if a sharp photo saw it this fine: the detail there depends on its distance, the zoom and how slanted it is to the camera |
| `min_dist` Closest a photo counts (m) | number | `4` |  |
| `max_dist` Farthest a photo counts (m) | number | `20` |  |
| `blur_max_px` Sharp enough: shake at most (px) | number | `3` | The drone's shake blurs the photo more with more zoom and more wind; blurrier photos are kept but not counted |
| `photo_every` A photo every (m) | number | `2` |  |
| `confidence` Detector confidence | number | `0.35` |  |
| `minutes` Learning minutes | number | `20` | Learn to hold station |
| `drones` Drones learning at once | number | `0` | 0: 4,096 on a GPU, 512 on a CPU |
| `start` Training | select | `"Continue"` | Continue from the policy wired in, if any |
| `show_flight` Fly a tower pass after learning | bool | `true` |  |
| `images` Photos to render | number | `1200` | Learn to see defects |
| `turbines` Turbines | number | `12` | Each with its own defects; the last 15 % are kept for testing |
| `epochs` Epochs | number | `40` |  |
| `imgsz` Detector image size | number | `960` |  |
| `seed` Seed | number | `0` | Inspect: 0 = new defects and a new flight path every run; the report gives the seed it used, to fly that one again |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
