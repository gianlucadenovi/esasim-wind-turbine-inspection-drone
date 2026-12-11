# ── EsaSim block ──────────────────────────────────────────────────────
# Wind turbine inspection drone (ws-wind-turbine-inspection-drone) · version 42 · worker block, Python: def run(ctx)
# An onshore turbine on Northumberlandia and an M600-class hexacopter with a Zenmuse XT2: make the 3D models, learn to fly the six rotors and hold station in gusty shifting wind (PPO), learn to see crac
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-09
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   policy      Files (pt)                Policy · several · optional · hold-policy.pt from Learn to hold station (to continue it, or to fly the inspection)
#   detector    Files (pt)                Detector · several · optional · defect-detector.pt from Learn to see defects
#   terrain     Files (glb)               Terrain · several · optional · terrain-near.glb and terrain-far.glb (the site, in the assets folder models): the camera sees them, the flight plan keeps clear of them
#   turbine     Files                     Turbine · several · optional · The marketplace turbine: wind_turbine*.xml with its meshes and textures (project assets wind_turbine*). Without it, the parametric turbine.
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   models      Files (glb, json)         3D models · turbine.glb, drone.glb, turbine-defects.json
#   policy      Files (pt)                Policy · hold-policy.pt
#   detector    Files (pt)                Detector · defect-detector.pt (YOLO)
#   curve       Table (csv)               Learning curve
#   test        Table (csv)               Hold test · Policy against the hand-written controller, per wind band
#   examples    Files (jpg)               Detector examples
#   photos      Files (jpg)               Inspection photos
#   findings    Table (csv)               Findings
#   report      Text (md)                 Report
#   metrics     Metrics (json)            Numbers
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   mode        select    Mode = "Inspect the turbine" of Inspect the turbine | Learn to hold station | Learn to see defects | Make the…
#   wind        number    Wind (m/s) = 9
#   speed       number    Speed (x real time) = 2
#   parts       select    Inspect = "Everything" of Everything | Tower and nacelle | Blades
#   detail_mm   number    Camera: detail to zoom for (mm per pixel) = 4
#   gsd_max_mm  number    Counts as inspected at (mm per pixel) or finer = 6
#   min_dist    number    Closest a photo counts (m) = 4
#   max_dist    number    Farthest a photo counts (m) = 20
#   blur_max_px number    Sharp enough: shake at most (px) = 3
#   photo_every number    A photo every (m) = 2
#   confidence  number    Detector confidence = 0.35
#   minutes     number    Learning minutes = 20
#   drones      number    Drones learning at once = 0
#   start       select    Training = "Continue" of Continue | Start over
#   show_flight bool      Fly a tower pass after learning = true
#   images      number    Photos to render = 1200
#   turbines    number    Turbines = 12
#   epochs      number    Epochs = 40
#   imgsz       number    Detector image size = 960
#   seed        number    Seed = 0
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, mujoco>=3.2, trimesh, scipy, pillow, numpy, ultralytics (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

# Wind turbine inspection drone: one block, four modes (make the 3D models, learn to hold station in the wind,
# learn to see defects, inspect the turbine). Its parts are kept as modules below, installed before run() is used.
import sys
import types

_SRC = {}
_SRC['part_geom'] = r'''# ── the turbine: geometry, paint and defects ─────────────────────────────────────────────────────────────────────
# A 3-bladed onshore turbine, upwind rotor parked with blade A pointing straight down (the inspection pose), z up,
# metres. Every surface is a function of (u, v) on its texture, so a defect painted on a texture has exact 3D points.
import math

K = 0.65                  # the size class: 0.65 = a 2.3 MW onshore turbine (64 m hub, 75 m rotor); 1.0 = 95 m / 116 m
TOWER_H = 95.0 * K        # top of the tower (the yaw bearing)
TOWER_R0, TOWER_R1 = 2.25 * (0.4 + 0.6 * K), 1.40 * (0.4 + 0.6 * K)
HUB = (-7.2 * K, 0.0, 98.6 * K)   # rotor centre: upwind (the wind blows along +x)
ROOT_R = 1.75 * K         # blade root radius from the hub centre
BLADE_L = 56.0 * K        # blade length
TIP_R = ROOT_R + BLADE_L
BLADE_ANG = (-90.0, 30.0, 150.0)   # A down, B and C up (degrees in the rotor plane, from +y)
BLADES = ("A", "B", "C")
PARTS = ("tower", "blade_A", "blade_B", "blade_C")
TEX = {"tower": (4096, 1024), "blade": (4096, 512)}   # (rows = along, columns = around)
PAINT = (0.835, 0.850, 0.843)      # RAL 7035 light grey
KINDS = ("crack", "rust", "erosion", "lightning")
FLANGES = tuple(round(TOWER_H * f, 1) for f in (0.25, 0.5, 0.75))


def smooth(a, b, x):
    import numpy as np
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ── tower ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def tower_r(z):
    return TOWER_R0 + (TOWER_R1 - TOWER_R0) * z / TOWER_H


def tower_point(u, v):
    """u around (0..1, 0 at +x, counter-clockwise), v up (0..1): points and outward normals"""
    import numpy as np
    u, v = np.asarray(u, float), np.asarray(v, float)
    z = v * TOWER_H
    r = tower_r(z)
    a = 2 * math.pi * u
    p = np.stack([r * np.cos(a), r * np.sin(a), z], -1)
    n = np.stack([np.cos(a), np.sin(a), np.full_like(a, (TOWER_R0 - TOWER_R1) / TOWER_H)], -1)
    return p, n / np.linalg.norm(n, axis=-1, keepdims=True)


# ── blades ────────────────────────────────────────────────────────────────────────────────────────────────────────
def blade_shape(s):
    """chord (m), thickness ratio, twist (deg) along the span s (0 root .. 1 tip)"""
    import numpy as np
    s = np.asarray(s, float)
    c_in = (2.5 + (4.1 - 2.5) * smooth(0.03, 0.21, s)) * K
    c_out = (4.1 - (4.1 - 1.0) * np.clip((s - 0.21) / 0.79, 0, 1) ** 0.85) * K
    c = np.where(s < 0.21, c_in, c_out)
    c = c * np.sqrt(np.clip(1 - ((s - 0.975) / 0.025).clip(0, None) ** 2, 0.02, 1))   # the rounded tip
    t = np.where(s < 0.21, 1.0 - (1.0 - 0.40) * smooth(0.03, 0.21, s), 0.40 - 0.22 * smooth(0.21, 0.6, s))
    tw = np.where(s < 0.15, 13.0, 13.0 * np.clip(1 - (s - 0.15) / 0.85, 0, 1) ** 1.4)
    return c, t, tw


def section(phi, c, t, s):
    """chord-wise a (m, + towards the trailing edge from the pitch axis) and thickness-wise b (+ suction side)"""
    import numpy as np
    xc = 0.5 * (1 + np.cos(phi))                       # 0 at the leading edge (phi = pi), 1 at the trailing edge
    yt = 5 * t * (0.2969 * np.sqrt(xc) - 0.126 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1036 * xc ** 4)
    camber = 0.025 * np.sin(math.pi * xc) * smooth(0.1, 0.4, s)
    up = np.sin(phi) >= 0
    a_f = (xc - 0.32) * c
    b_f = (np.where(up, yt, -yt) + camber) * c
    w = smooth(0.03, 0.19, s)                          # the round root turns into the airfoil
    a_c, b_c = 0.5 * c * np.cos(phi), 0.5 * c * np.sin(phi)
    return (1 - w) * a_c + w * a_f, (1 - w) * b_c + w * b_f


def blade_frame(k):
    import numpy as np
    th = math.radians(BLADE_ANG[k])
    d = np.array([0.0, math.cos(th), math.sin(th)])          # along the span
    x = np.array([1.0, 0.0, 0.0])                            # downwind (the suction side faces the tower)
    lead = np.cross(x, d)                                    # the way the blade turns: its leading edge first
    return d, x, lead


def blade_point(k, u, v):
    """u around the section (0 trailing edge, suction side, 0.5 leading edge, pressure side, 1), v along the span"""
    import numpy as np
    u, v = np.asarray(u, float), np.asarray(v, float)
    c, t, tw = blade_shape(v)
    phi = 2 * math.pi * u
    a, b = section(phi, c, t, v)
    d, x, lead = blade_frame(k)
    g = np.radians(tw)[..., None]
    ch = -lead * np.cos(g) + x * np.sin(g)                   # + towards the trailing edge, twisted
    th = x * np.cos(g) + lead * np.sin(g)
    r = ROOT_R + v * BLADE_L
    return np.array(HUB) + r[..., None] * d + a[..., None] * ch + b[..., None] * th


def blade_normal(k, u, v, h=1e-3):
    import numpy as np
    u, v = np.asarray(u, float), np.asarray(v, float)
    p = blade_point(k, u, v)
    pu = blade_point(k, u + h, v) - blade_point(k, u - h, v)
    pv = blade_point(k, u, np.clip(v + h, 0, 1)) - blade_point(k, u, np.clip(v - h, 0, 1))
    n = np.cross(pv, pu)
    return p, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def surface(part, u, v):
    if part == "tower":
        return tower_point(u, v)
    return blade_normal(BLADES.index(part[-1]), u, v)


# ── meshes ────────────────────────────────────────────────────────────────────────────────────────────────────────
def grid_mesh(fn, nu, v_pts, flip=False):
    """a grid over (u, v): vertices, uv, faces (the seam duplicated so the texture wraps)"""
    import numpy as np
    u = np.linspace(0, 1, nu + 1)
    U, V = np.meshgrid(u, v_pts)
    P = fn(U, V).reshape(-1, 3)
    uv = np.stack([U.ravel(), V.ravel()], -1)
    nv = len(v_pts) - 1
    i = np.arange(nv)[:, None] * (nu + 1) + np.arange(nu)[None, :]
    a = np.stack([i, i + 1, i + nu + 2], -1).reshape(-1, 3)
    b = np.stack([i, i + nu + 2, i + nu + 1], -1).reshape(-1, 3)
    f = np.concatenate([a, b])
    return P, uv, (f[:, ::-1] if flip else f)


def tower_mesh():
    import numpy as np
    return grid_mesh(lambda U, V: tower_point(U, V)[0], 128, np.linspace(0, 1, 161))


def blade_mesh(k):
    import numpy as np
    v = np.concatenate([np.linspace(0, 0.9, 200, endpoint=False), np.linspace(0.9, 1.0, 81)])
    return grid_mesh(lambda U, V: blade_point(k, U, V), 128, v, flip=True)


def _ring_mesh(rings, n):
    """rings: list of (n+1, 3) arrays from one end to the other; with caps at both ends"""
    import numpy as np
    P = np.concatenate(rings)
    L = len(rings)
    uv = np.stack([np.repeat(np.linspace(0, 1, L), n + 1), np.tile(np.linspace(0, 1, n + 1), L)], -1)
    i = np.arange(L - 1)[:, None] * (n + 1) + np.arange(n)[None, :]
    f = [np.stack([i, i + 1, i + n + 2], -1).reshape(-1, 3), np.stack([i, i + n + 2, i + n + 1], -1).reshape(-1, 3)]
    P2, UV2 = [P], [uv]
    for idx, flip in ((0, False), (L - 1, True)):
        ring = np.arange(idx * (n + 1), idx * (n + 1) + n)
        ci = len(P) + (0 if idx == 0 else 1)
        P2.append(P[ring].mean(0, keepdims=True)); UV2.append([[0.5, 0.5]])
        j = np.arange(n)
        tri = np.stack([np.full(n, ci), ring[j], ring[(j + 1) % n]], -1)
        f.append(tri[:, ::-1] if flip else tri)
    return np.concatenate(P2), np.concatenate(UV2), np.concatenate(f)


def spinner_mesh():
    import numpy as np
    n = 64
    a = np.linspace(0, 2 * math.pi, n + 1)
    rings = []
    for x in np.linspace(0, 1, 26):
        r = 2.05 * K * math.sqrt(max(0.0, 1 - (1 - x) ** 2.4)) + 0.01
        X = HUB[0] + (-3.3 + 3.9 * x) * K
        rings.append(np.stack([np.full_like(a, X), HUB[1] + r * np.cos(a), HUB[2] + r * np.sin(a)], -1))
    return _ring_mesh(rings, n)


def nacelle_mesh():
    """a long rounded box (superellipse section) behind the hub, on the yaw bearing"""
    import numpy as np
    n = 64
    a = np.linspace(0, 2 * math.pi, n + 1)
    cy = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.5
    cz = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.5
    rings = []
    for x in np.linspace(-6.7, 9.4, 48):
        k = 0.62 + 0.38 * float(smooth(-6.7, -3.6, x)) - 0.08 * float(smooth(7.8, 9.4, x))
        rings.append(np.stack([np.full_like(a, x * K), 2.05 * K * k * cy, HUB[2] + (-0.15 + 1.95 * k * cz) * K], -1))
    return _ring_mesh(rings, n)


def foundation_mesh():
    """the onshore foundation's pedestal: a concrete plinth on the crane pad, the tower bolted on top"""
    import numpy as np
    n = 64
    a = np.linspace(0, 2 * math.pi, n + 1)
    prof = [(-0.35, 2.16), (0.2, 2.08), (0.2, TOWER_R0 + 0.05)]       # 0.2 m out of the gravel, 4.2 m across
    rings = [np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, z)], -1) for z, r in prof]
    return _ring_mesh(rings, n)


# ── paint and defects ─────────────────────────────────────────────────────────────────────────────────────────────
def noise2(h, w, scale, rng, octaves=4):
    """smooth value noise in 0..1, shape (h, w); scale = size of the largest blobs in pixels"""
    import numpy as np
    from scipy.ndimage import zoom
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        sc = max(2.0, scale / (2 ** o))
        gh, gw = int(h / sc) + 3, int(w / sc) + 3
        g = rng.random((gh, gw)).astype(np.float32)
        z = zoom(g, ((h + 3 * sc) / gh, (w + 3 * sc) / gw), order=3, mode="grid-wrap")[:h, :w]
        if z.shape != (h, w):
            z = np.pad(z, ((0, h - z.shape[0]), (0, w - z.shape[1])), mode="edge")
        out += amp * z
        tot += amp
        amp *= 0.5
    return np.clip(out / tot, 0, 1)


def metres_per_px(part, v):
    """(m per px around, m per px along) at v, for a part's texture"""
    import numpy as np
    rows, cols = TEX["tower" if part == "tower" else "blade"]
    if part == "tower":
        return 2 * math.pi * tower_r(v * TOWER_H) / cols, TOWER_H / rows
    k = BLADES.index(part[-1])
    uu = np.linspace(0, 1, 129)
    p = blade_point(k, uu, np.full_like(uu, v))
    per = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return per / cols, BLADE_L / rows


def base_paint(part, rng):
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    rows, cols = TEX["tower" if part == "tower" else "blade"]
    img = np.ones((rows, cols, 3), np.float32) * np.array(PAINT, np.float32)
    n1 = noise2(rows, cols, 256, rng)
    n2 = noise2(rows, cols, 24, rng, 3)
    img *= (0.975 + 0.035 * n1 + 0.015 * n2)[..., None]
    if part == "tower":
        # rain streaks down the tower
        streak = np.repeat(noise2(rows, cols // 8, 40, rng, 2), 8, 1)[:, :cols]
        streak = gaussian_filter1d(streak, 30, axis=0)
        img *= (1 - 0.06 * np.clip((streak - 0.45) * 3, 0, 1))[..., None]
        for zf in FLANGES:                                   # the bolted flanges: a seam and its shadow
            r = int((1 - zf / TOWER_H) * rows)
            img[max(0, r - 3):r + 3] *= 0.72
            img[r + 3:r + 14] *= np.linspace(0.9, 1.0, 11)[:, None, None]
        # the door, facing -y (u = 0.75), above the platform
        cu = int(0.75 * cols)
        half = int(0.45 / (2 * math.pi * TOWER_R0) * cols)
        r0, r1 = int((1 - 2.7 / TOWER_H) * rows), int((1 - 0.4 / TOWER_H) * rows)
        img[r0:r1, cu - half:cu + half] = np.array([0.70, 0.72, 0.71])
        for sl in (np.s_[r0:r0 + 3, cu - half:cu + half], np.s_[r1 - 3:r1, cu - half:cu + half],
                   np.s_[r0:r1, cu - half:cu - half + 3], np.s_[r0:r1, cu + half - 3:cu + half]):
            img[sl] *= 0.6
    else:
        # dirt and insect debris along the leading edge, outboard (u around 0.5)
        u = (np.arange(cols) + 0.5) / cols
        v = 1 - (np.arange(rows) + 0.5) / rows
        le = np.exp(-((u - 0.5) / 0.035) ** 2)[None, :] * smooth(0.35, 0.9, v)[:, None]
        img *= (1 - 0.10 * le * n2)[..., None]
        img *= (1 - 0.03 * smooth(0.6, 1.0, v))[:, None, None]
        img[-24:] *= 0.62                                     # the root's bolted ring
    return img


def paint_defects(part, img, rng, n):
    """paints n defects on a part's texture; returns their records (kind, where, 3D sample points)"""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter, gaussian_filter1d
    rows, cols = img.shape[:2]
    out = []
    for _ in range(n):
        if part == "tower":
            kind = str(rng.choice(["rust", "rust", "crack"]))
            if kind == "rust":
                zf = float(rng.choice([1.0, *FLANGES, float(rng.uniform(3.0, TOWER_H - 4))]))      # the base flange, the others, anywhere
                v = min(0.99, max(0.6 / TOWER_H, (zf + rng.uniform(-0.4, 1.5)) / TOWER_H))
            else:
                v = float(rng.uniform(0.04, 0.95))
            u = float(rng.uniform(0, 1))
        else:
            kind = str(rng.choice(["crack", "erosion", "erosion", "lightning"]))
            if kind == "erosion":
                v, u = float(rng.uniform(0.70, 0.96)), 0.5 + float(rng.normal(0, 0.006))
            elif kind == "lightning":
                v = float(rng.uniform(0.92, 0.985))
                u = float(rng.choice([rng.uniform(0.05, 0.2), rng.uniform(0.8, 0.95), rng.uniform(0.45, 0.55)]))
            else:
                v, u = float(rng.uniform(0.08, 0.8)), float(rng.uniform(0.12, 0.88))
        mu, mv = metres_per_px(part, v)
        cx, cy = u * cols, (1 - v) * rows
        if kind == "crack":
            mask = Image.new("L", (cols, rows), 0)
            dr = ImageDraw.Draw(mask)
            L = rng.uniform(0.4, 1.8)
            ang = rng.normal(0, 0.35)
            pts, x, y = [], 0.0, 0.0
            steps = 18
            for i in range(steps + 1):
                pts.append((cx + x / mu, cy + y / mv))
                a = ang + rng.normal(0, 0.5)
                x += math.cos(a) * L / steps
                y += math.sin(a) * L / steps
            w = max(2, int(round(0.012 / min(mu, mv))) + 1)
            dr.line(pts, fill=255, width=w, joint="curve")
            for _b in range(int(rng.integers(1, 4))):                   # branches
                k = int(rng.integers(2, steps - 2))
                bx, by = pts[k]
                a = ang + rng.choice([-1, 1]) * rng.uniform(0.5, 1.2)
                bl = L * rng.uniform(0.1, 0.3)
                dr.line([(bx, by), (bx + math.cos(a) * bl / mu, by + math.sin(a) * bl / mv)], fill=200, width=max(1, w - 1))
            m = np.asarray(mask, np.float32) / 255
            halo = gaussian_filter(m, 2.5)
            img[:] = img * (1 - 0.30 * np.clip(halo * 3, 0, 1))[..., None]       # the paint crazed and dirty around it
            img[:] = img * (1 - m[..., None]) + np.array([0.17, 0.16, 0.15]) * m[..., None]
        else:
            R = {"rust": rng.uniform(0.18, 0.9), "erosion": rng.uniform(0.35, 1.6), "lightning": rng.uniform(0.12, 0.35)}[kind]
            if kind == "erosion":
                hw, hh = int(rng.uniform(0.05, 0.12) / mu) + 3, int(R / mv) + 2      # a band along the leading edge
            else:
                hw, hh = int(R / mu) + 2, int(R / mv * 0.7) + 2
            r0, r1 = int(max(0, cy - hh)), int(min(rows, cy + hh))
            if r1 - r0 < 3:
                continue
            xx = np.arange(int(cx - hw), int(cx + hw))
            cols_idx = np.mod(xx, cols)
            yy = np.arange(r0, r1)
            d = np.sqrt(((xx[None, :] - cx) / hw) ** 2 + ((yy[:, None] - cy) / hh) ** 2)
            nz = noise2(r1 - r0, len(xx), max(4, min(hw, hh) * 0.6), rng, 3)
            m = np.clip((1 - d) * 2.2 + (nz - 0.5) * 1.6, 0, 1) ** 1.5
            m[d > 1] = 0
            patch = img[yy[:, None], cols_idx[None, :]]
            if kind == "rust":
                base = np.array([0.46, 0.22, 0.09]) + (nz[..., None] - 0.5) * np.array([0.25, 0.14, 0.06])
                patch = patch * (1 - m[..., None]) + base * m[..., None]
            elif kind == "erosion":
                pits = (noise2(r1 - r0, len(xx), 3, rng, 2) > 0.62).astype(np.float32)
                base = np.array([0.66, 0.62, 0.52]) * (0.85 + 0.3 * nz[..., None])
                base = base * (1 - 0.65 * pits[..., None])
                patch = patch * (1 - m[..., None]) + base * m[..., None]
            else:
                char = np.array([0.08, 0.07, 0.06]) * (0.6 + 0.8 * nz[..., None])
                scorch = np.clip((1.6 - d) * 0.9, 0, 1)[..., None] * 0.5
                patch = patch * (1 - scorch) + np.array([0.33, 0.30, 0.26]) * scorch
                patch = patch * (1 - m[..., None]) + char * m[..., None]
            img[yy[:, None], cols_idx[None, :]] = patch
            if kind == "rust":
                # the streaks running down under it: thin, uneven fingers
                rs = int(cy + 0.4 * (r1 - cy))                  # from inside the spot, fading in to its edge
                run = min(rows - rs, int(rng.uniform(0.6, 2.8) / mv) + (r1 - rs))
                if run > 4:
                    colmax = m.max(0)
                    fing = gaussian_filter1d(rng.random(len(xx)), 1.2)
                    fing = np.clip((fing - fing.mean()) * 6 + 0.5, 0, 1)
                    Lc = run * gaussian_filter1d(0.25 + 0.75 * rng.random(len(xx)), 2.0)
                    T = np.arange(run)[:, None]
                    tail = np.clip(1 - T / np.maximum(Lc[None, :] + (r1 - rs), 1), 0, 1) ** 1.6 * (0.55 * colmax * fing)[None, :]
                    tail *= np.clip(T / max(1, r1 - rs), 0, 1) ** 1.5
                    rr = np.arange(rs, rs + run)
                    seg = img[rr[:, None], cols_idx[None, :]]
                    img[rr[:, None], cols_idx[None, :]] = seg * (1 - tail[..., None]) + np.array([0.50, 0.30, 0.16]) * tail[..., None]
            full = np.zeros((rows, cols), np.float32)
            full[yy[:, None], cols_idx[None, :]] = m
            m = full
        # where it is: its footprint in texels, then in 3D
        ys, xs = np.nonzero(m > 0.25)
        if len(xs) < 3:
            continue
        sel = rng.choice(len(xs), size=min(160, len(xs)), replace=False)
        uu = (xs[sel] + 0.5) / cols
        vv = 1 - (ys[sel] + 0.5) / rows
        pts, nrm = surface(part, uu, vv)
        out.append({"kind": kind, "part": part, "u": round(u, 4), "v": round(v, 4),
                    "size_m": round(float(np.ptp(pts, axis=0).max()), 2),
                    "centre": [round(float(x), 3) for x in pts.mean(0)], "normal": [round(float(x), 3) for x in nrm.mean(0)],
                    "points": pts.astype(np.float32), "normals": nrm.astype(np.float32), "uv": np.stack([uu, vv], -1).astype(np.float32)})
    return out


def make_turbine(seed, defects=(10, 7)):
    """the textures (float 0..1) and the defects of one turbine: defects = (on the tower, on each blade); None: clean"""
    import numpy as np
    rng = np.random.default_rng(seed)
    tex, found = {}, []
    for part in PARTS:
        img = base_paint(part, rng)
        if defects:
            n = defects[0] if part == "tower" else defects[1]
            found += paint_defects(part, img, rng, int(rng.integers(max(0, n - 2), n + 3)))
        tex[part] = np.clip(img, 0, 1)
    for i, d in enumerate(found):
        d["id"] = "%s-%02d" % (d["part"].replace("blade_", "Blade ").replace("tower", "Tower"), i + 1)
    return tex, found
'''

_SRC['part_turbine'] = r'''# ── the marketplace turbine ("Wind turbine (kinematic)"): its meshes, textures and frames, as the inspection uses them ──
# use(folder) reads the turbine's MJCF and makes part_geom work on it instead of the parametric turbine:
#  - the scene is turned 180° about z, so the rotor faces the wind coming from -x (the inspection's convention);
#  - every inspected surface (the tower, the three blades) gets a (u, v) of its own, measured on the real mesh: v along
#    the tower or the span, u around it, by slicing the mesh and casting rays from the axis (exact, mm);
#  - the defects of each run are painted in (u, v) as before; what a defect changes is kept as a multiply-and-add layer,
#    then only the small areas it touches become patches: a copy of the surface 6 mm out, with the turbine's own
#    texture under the paint (sampled where the real mesh maps it), so a photo of a patch is the turbine plus damage.
import math
import os

ROT = None          # the 3x3 turn applied to the asset (180° about z)
FLIP_T = False      # the texture's rows run the other way from the mesh's v (as MuJoCo uploads them)
A = {}              # what use() measured: per part its triangles, frames and (u, v) grids


def _rot(P):
    import numpy as np
    return np.asarray(P) @ ROT.T


def find_xml(folder):
    for root, _d, files in os.walk(folder):
        for f in sorted(files):
            if f.startswith("wind_turbine") and f.endswith(".xml"):
                return os.path.join(root, f)
    raise FileNotFoundError("no wind_turbine*.xml in " + folder)


def _textures(model):
    import numpy as np
    out = []
    nch = getattr(model, "tex_nchannel", None)
    for i in range(model.ntex):
        w, h = int(model.tex_width[i]), int(model.tex_height[i])
        c = int(nch[i]) if nch is not None else 3
        a = int(model.tex_adr[i])
        out.append(np.asarray(model.tex_data[a:a + w * h * c]).reshape(h, w, c)[..., :3].astype(np.float32) / 255.0)
    return out


def _mat_tex(model, m):
    t = model.mat_texid[m]
    try:
        return int(t[1]) if len(t) > 1 else int(t[0])          # the RGB role (MuJoCo >= 3.2), else the one texture
    except TypeError:
        return int(t)


def use(folder, rows=None, rotor_deg=0.0):
    """reads the turbine in folder and installs it into part_geom, its rotor turned rotor_deg from the model's own
    pose (the rotor joint's angle: where the rotor happens to be parked on the day)"""
    import numpy as np
    import mujoco
    global ROT
    G = __import__("part_geom")
    xml = find_xml(folder)
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    try:
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rotor")]] = math.radians(rotor_deg)
    except Exception:
        pass
    mujoco.mj_forward(model, data)
    ROT = np.diag([-1.0, -1.0, 1.0])
    texs = _textures(model)
    names = lambda kind, i: mujoco.mj_id2name(model, kind, i) or ""
    tris = {}
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g] == 3:
            continue
        b, chain = model.geom_bodyid[g], []
        while b > 0:
            chain.append(names(mujoco.mjtObj.mjOBJ_BODY, b)); b = model.body_parentid[b]
        part = None
        for n in chain:
            if n.startswith("blade_"):
                part = "blade_" + "ABC"[int(n.split("_")[1]) - 1]; break
            if n in ("nacelle", "hub"):
                part = "other"; break
            if n == "base_link":
                part = "tower"; break
        if part is None:
            continue
        m = model.geom_dataid[g]
        va, vn = model.mesh_vertadr[m], model.mesh_vertnum[m]
        fa, fn = model.mesh_faceadr[m], model.mesh_facenum[m]
        V = model.mesh_vert[va:va + vn].astype(np.float64) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        V = _rot(V)
        F = model.mesh_face[fa:fa + fn]
        T = V[F]
        Rg = ROT @ data.geom_xmat[g].reshape(3, 3)
        try:                                              # the normals MuJoCo shades the mesh with, per corner
            na = model.mesh_normaladr[m]
            NF = model.mesh_facenormal[fa:fa + fn]
            CN = model.mesh_normal[na:na + model.mesh_normalnum[m]][NF].astype(np.float64) @ Rg.T
        except Exception:
            CN = None
        if model.mesh_texcoordnum[m] > 0:
            ta = model.mesh_texcoordadr[m]
            TF = model.mesh_facetexcoord[fa:fa + fn]
            UV = model.mesh_texcoord[ta:ta + model.mesh_texcoordnum[m]][TF].astype(np.float64)
        else:
            UV = np.zeros((fn, 3, 2))
        mat = int(model.geom_matid[g])
        tris.setdefault(part, []).append((T, UV, np.full(fn, mat), CN))
    for part in tris:
        T, UV, M = (np.concatenate([x[i] for x in tris[part]]) for i in range(3))
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        CN = np.concatenate([x[3] if x[3] is not None else np.repeat(np.cross(x[0][:, 1] - x[0][:, 0], x[0][:, 2] - x[0][:, 0])[:, None], 3, 1)
                             for x in tris[part]])
        CN /= np.maximum(np.linalg.norm(CN, axis=-1, keepdims=True), 1e-12)
        tris[part] = {"T": T, "UV": UV, "M": M, "N": n, "CN": CN}
    hub = _rot(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hub")])
    A.clear()
    A.update(model=model, texs=texs, xml=xml, folder=os.path.dirname(xml), hub=hub, tris=tris)
    A["mats"] = [{"rgba": np.array(model.mat_rgba[m]), "tex": _mat_tex(model, m),
                  "rep": np.array(model.mat_texrepeat[m]), "spec": float(model.mat_specular[m]),
                  "shin": float(model.mat_shininess[m]), "refl": float(model.mat_reflectance[m])} for m in range(model.nmat)]
    # the frames: the tower's axis is z; each blade's span from the hub, its chord across, downwind = +x
    Tt = tris["tower"]["T"]
    A["H"] = float(Tt[..., 2].max())
    frames = {}
    for k, part in enumerate(("blade_A", "blade_B", "blade_C")):
        P = tris[part]["T"].reshape(-1, 3)
        c = P.mean(0)
        d = c - hub; d /= np.linalg.norm(d)
        s = (P - hub) @ d
        x = np.array([1.0, 0.0, 0.0]); x = x - d * (x @ d); x /= np.linalg.norm(x)
        lead = np.cross(x, d)
        frames[part] = {"d": d, "x": x, "lead": lead, "s0": float(s.min()), "s1": float(s.max())}
    A["frames"] = frames
    # the (u, v) grids: points, normals, the asset's own texture coordinates
    rows = rows or {"tower": (int(A["H"] / 0.12), 256), "blade": (520, 192)}
    A["grid"] = {}
    for part in ("tower", "blade_A", "blade_B", "blade_C"):
        nv, nu = rows["tower" if part == "tower" else "blade"]
        v = np.linspace(0, 1, nv + 1)
        u = np.linspace(0, 1, nu + 1)
        P, N, _uv, _m = cast(part, np.repeat(v, nu + 1), np.tile(u, nv + 1))
        A["grid"][part] = (P.reshape(nv + 1, nu + 1, 3), N.reshape(nv + 1, nu + 1, 3))
    # which way the blades turn: the trailing edge is the far one from the pitch axis
    for part, f in frames.items():
        P = A["grid"][part][0]
        mid = P[len(P) // 2]
        cen = mid.mean(0)
        far = mid[np.argmax(np.linalg.norm(mid - cen, axis=1))] - cen
        if far @ f["lead"] > 0:                     # u = 0.5 must be the leading edge: flip the turn
            f["lead"] = -f["lead"]
            P, N, _uv, _m = cast(part, np.repeat(np.linspace(0, 1, len(A["grid"][part][0])), A["grid"][part][0].shape[1]),
                                 np.tile(np.linspace(0, 1, A["grid"][part][0].shape[1]), len(A["grid"][part][0])))
            sh = A["grid"][part][0].shape
            A["grid"][part] = (P.reshape(sh), N.reshape(sh))
    _install(G)
    return A


# ── slicing and casting ───────────────────────────────────────────────────────────────────────────────────────────
def _plane(part, v):
    import numpy as np
    if part == "tower":
        z = min(max(v, 0.0015), 0.9985) * A["H"]
        return np.array([0, 0, 1.0]), z, np.array([0, 0, z]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    f = A["frames"][part]
    s = f["s0"] + min(max(v, 0.003), 0.997) * (f["s1"] - f["s0"])
    e1 = -f["lead"]                                  # u = 0: the trailing edge; 0.25: the downwind (suction) side
    e2 = np.cross(f["d"], e1)
    if e2 @ f["x"] < 0:
        e2 = -e2
    return f["d"], s, A["hub"] + f["d"] * s, e1, e2


def _slice(part, v):
    """the mesh cut by the plane at v: segments (m, 2, 3), their uv (m, 2, 2), triangle normals, materials"""
    import numpy as np
    t = A["tris"][part]
    key = "_ax"
    nrm, c, o, e1, e2 = _plane(part, v)
    if part == "tower":
        h = t["T"][..., 2]
    else:
        h = (t["T"] - A["hub"]) @ nrm
    h = h - (c + 1e-6)
    sel = np.nonzero((h.min(1) < 0) & (h.max(1) > 0))[0]
    if len(sel) == 0:
        return None, o, e1, e2
    T, UV, hh, CN = t["T"][sel], t["UV"][sel], h[sel], t["CN"][sel]
    pts, uvs, nrs = [], [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ha, hb = hh[:, a], hh[:, b]
        cross = (ha * hb) < 0
        w = np.where(cross, ha / np.where(cross, ha - hb, 1), 0)[:, None]
        pts.append((T[:, a] + w * (T[:, b] - T[:, a]), cross))
        uvs.append(UV[:, a] + w * (UV[:, b] - UV[:, a]))
        nrs.append(CN[:, a] + w * (CN[:, b] - CN[:, a]))
    P = np.stack([p for p, _ in pts], 1)
    C = np.stack([cc for _, cc in pts], 1)
    U = np.stack(uvs, 1)
    NR = np.stack(nrs, 1)
    order = np.argsort(~C, axis=1, kind="stable")[:, :2]          # the two edges that cross
    r = np.arange(len(sel))[:, None]
    seg, suv, snr = P[r, order], U[r, order], NR[r, order]
    if part != "tower":                                   # rays from the section's centre
        mid = seg.mean(1)
        ln = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) + 1e-9
        o = (mid * ln[:, None]).sum(0) / ln.sum()
    return (seg, suv, t["N"][sel], t["M"][sel], snr), o, e1, e2


def cast(part, v, u, smooth=False):
    """the surface at (u, v): points, normals (the faces', or with smooth the shading normals MuJoCo interpolates),
    the asset's uv there and its material (arrays, any order)"""
    import numpy as np
    v, u = np.asarray(v, float).ravel(), np.asarray(u, float).ravel()
    P = np.full((len(u), 3), np.nan); N = np.zeros((len(u), 3)); UV = np.zeros((len(u), 2)); M = np.full(len(u), -1)
    keys = np.round(v, 9)
    for vk in np.unique(keys):
        idx = np.nonzero(keys == vk)[0]
        sl, o, e1, e2 = _slice(part, float(vk))
        if sl is None:
            continue
        seg, suv, sn, sm, snr = sl
        phi = 2 * math.pi * u[idx]
        E = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2        # (k, 3)
        a = (seg[:, 0] - o); b = (seg[:, 1] - seg[:, 0])                 # o + t E = a0 + w b
        ax, ay = a @ e1, a @ e2
        bx, by = b @ e1, b @ e2
        ex, ey = E @ e1, E @ e2
        den = ex[:, None] * (-by[None, :]) - ey[:, None] * (-bx[None, :])
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        tt = (ax[None, :] * (-by[None, :]) - ay[None, :] * (-bx[None, :])) / den
        ww = (ex[:, None] * ay[None, :] - ey[:, None] * ax[None, :]) / den
        outward = (E @ sn.T) > 0.02
        ok = (tt > 1e-4) & (ww >= -1e-6) & (ww <= 1 + 1e-6) & outward
        if part == "tower":
            score = np.where(ok, tt, np.inf); j = score.argmin(1); hit = np.isfinite(score[np.arange(len(idx)), j])
        else:
            score = np.where(ok, tt, -np.inf); j = score.argmax(1); hit = np.isfinite(score[np.arange(len(idx)), j])
        k = np.arange(len(idx))
        w = np.clip(ww[k, j], 0, 1)[:, None]
        Pk = seg[j, 0] + w * (seg[j, 1] - seg[j, 0])
        UVk = suv[j, 0] + w * (suv[j, 1] - suv[j, 0])
        Nk = (snr[j, 0] + w * (snr[j, 1] - snr[j, 0])) if smooth else sn[j]
        P[idx[hit]] = Pk[hit]; N[idx[hit]] = Nk[hit]; UV[idx[hit]] = UVk[hit]; M[idx[hit]] = sm[j][hit]
    if smooth:
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    bad = np.isnan(P[:, 0])
    if bad.any() and (~bad).any():                        # the rare miss: the nearest ray that hit
        good = np.nonzero(~bad)[0]
        for i in np.nonzero(bad)[0]:
            g = good[np.argmin(np.abs(v[good] - v[i]) * 50 + np.abs((u[good] - u[i] + 0.5) % 1 - 0.5))]
            P[i], N[i], UV[i], M[i] = P[g], N[g], UV[g], M[g]
    return P, N, UV, M


def colour(UV, M):
    """the turbine's own colour where the mesh maps (UV, material): its texture times its material colour"""
    import numpy as np
    out = np.ones((len(M), 3))
    for m in np.unique(M):
        i = np.nonzero(M == m)[0]
        if m < 0:
            out[i] = 0.8; continue
        mt = A["mats"][m]
        c = np.ones((len(i), 3))
        if mt["tex"] >= 0:
            img = A["texs"][mt["tex"]]
            h, w = img.shape[:2]
            st = UV[i] * mt["rep"]
            x = (st[:, 0] % 1.0) * w - 0.5
            y = (((1.0 - st[:, 1]) if FLIP_T else st[:, 1]) % 1.0) * h - 0.5
            x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            g = lambda yy, xx: img[yy % h, xx % w]
            c = (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy) +
                 g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy)
        out[i] = c * mt["rgba"][:3]
    return out


# ── part_geom's functions, on the real turbine ────────────────────────────────────────────────────────────────────
def surface(part, u, v):
    """points and outward normals at (u, v), from the measured grid (bilinear; u wraps)"""
    import numpy as np
    u, v = np.asarray(u, float), np.asarray(v, float)
    shape = np.broadcast(u, v).shape
    u, v = np.broadcast_to(u, shape).ravel(), np.broadcast_to(v, shape).ravel()
    P, N = A["grid"][part]
    nv, nu = P.shape[0] - 1, P.shape[1] - 1
    x = (u % 1.0) * nu
    y = np.clip(v, 0, 1) * nv
    x0 = np.minimum(np.floor(x).astype(int), nu - 1); y0 = np.minimum(np.floor(y).astype(int), nv - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    def lerp(Q):
        return (Q[y0, x0] * (1 - fx) * (1 - fy) + Q[y0, x0 + 1] * fx * (1 - fy) + Q[y0 + 1, x0] * (1 - fx) * fy + Q[y0 + 1, x0 + 1] * fx * fy)
    p, n = lerp(P), lerp(N)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return p.reshape(shape + (3,)), n.reshape(shape + (3,))


def _install(G):
    import numpy as np
    H = A["H"]
    Pt = A["grid"]["tower"][0]
    rv = np.hypot(Pt[..., 0], Pt[..., 1]).mean(1)
    vv = np.linspace(0, 1, len(rv))
    G.ASSET = A
    G.TOWER_H = H
    G.tower_r = lambda z: np.interp(np.asarray(z, float) / H, vv, rv)
    G.TOWER_R0, G.TOWER_R1 = float(rv[2]), float(rv[-3])
    G.HUB = tuple(float(x) for x in A["hub"])
    fr = A["frames"]
    G.ROOT_R = float(np.mean([f["s0"] for f in fr.values()]))
    G.BLADE_L = float(np.mean([f["s1"] - f["s0"] for f in fr.values()]))
    G.TIP_R = float(max(np.linalg.norm(A["grid"][p][0] - A["hub"], axis=-1).max() for p in fr))
    G.FLANGES = tuple(round(H * f, 1) for f in (0.25, 0.5, 0.75))
    G.surface = surface
    G.tower_point = lambda u, v: surface("tower", u, v)
    G.blade_point = lambda k, u, v: surface("blade_" + "ABC"[k], u, v)[0]
    G.blade_normal = lambda k, u, v, h=1e-3: surface("blade_" + "ABC"[k], u, v)
    G.blade_frame = lambda k: (fr["blade_" + "ABC"[k]]["d"], fr["blade_" + "ABC"[k]]["x"], fr["blade_" + "ABC"[k]]["lead"])
    G.metres_per_px = metres_per_px
    G.make_turbine = make_turbine
    # the nacelle and the hub's box, for the flight plan's clearances
    O = A["tris"].get("other")
    if O is not None:
        Q = O["T"].reshape(-1, 3)
        G.NACELLE = {"x0": float(Q[:, 0].min()), "x1": float(Q[:, 0].max()), "y": float(np.abs(Q[:, 1]).max()),
                     "z0": float(Q[:, 2].min()), "z1": float(Q[:, 2].max())}
    G.PART_FRAMES = part_frames()


def metres_per_px(part, v):
    import numpy as np
    G = __import__("part_geom")
    rows, cols = G.TEX["tower" if part == "tower" else "blade"]
    P = A["grid"][part][0]
    i = int(round(np.clip(v, 0, 1) * (len(P) - 1)))
    per = float(np.linalg.norm(np.diff(P[i], axis=0), axis=1).sum())
    length = A["H"] if part == "tower" else A["frames"][part]["s1"] - A["frames"][part]["s0"]
    return per / cols, length / rows


def part_frames():
    """what the 3D view needs to find each vertex's cell: the axes, and the section centres along the span"""
    import numpy as np
    out = {"tower": {"kind": "tower", "H": round(A["H"], 3),
                     "r": [round(float(x), 3) for x in np.hypot(A["grid"]["tower"][0][..., 0], A["grid"]["tower"][0][..., 1]).mean(1)[::max(1, len(A["grid"]["tower"][0]) // 40)]]}}
    for part, f in A["frames"].items():
        e1 = -f["lead"]; e2 = np.cross(f["d"], e1)
        if e2 @ f["x"] < 0:
            e2 = -e2
        P = A["grid"][part][0]
        cen = []
        for i in np.linspace(0, len(P) - 1, 41).astype(int):
            _sl, o, _a, _b = _slice(part, i / (len(P) - 1))
            cen.append([round(float((o - A["hub"]) @ e1), 4), round(float((o - A["hub"]) @ e2), 4)])
        out[part] = {"kind": "blade", "o": [round(float(x), 4) for x in A["hub"]], "d": [round(float(x), 5) for x in f["d"]],
                     "e1": [round(float(x), 5) for x in e1], "e2": [round(float(x), 5) for x in e2],
                     "s0": round(f["s0"], 4), "s1": round(f["s1"], 4), "cen": cen}
    return out


# ── defects: painted as layers, then baked onto patches ───────────────────────────────────────────────────────────
def make_turbine(seed, defects=(10, 7)):
    """the patches (with the damage on the turbine's own surface) and the defect records of one turbine"""
    import copy
    import numpy as np
    G = __import__("part_geom")
    rng = np.random.default_rng(seed)
    found, patches = [], []
    if defects:
        for part in G.PARTS:
            rows, cols = G.TEX["tower" if part == "tower" else "blade"]
            n = defects[0] if part == "tower" else defects[1]
            n = int(rng.integers(max(0, n - 2), n + 3))
            r2 = copy.deepcopy(rng)
            one = np.ones((rows, cols, 3), np.float32)
            G.paint_defects(part, one, r2, n)
            zero = np.zeros((rows, cols, 3), np.float32)
            found += G.paint_defects(part, zero, rng, n)
            patches += _patches(part, one - zero, zero)
    for i, d in enumerate(found):
        d["id"] = "%s-%02d" % (d["part"].replace("blade_", "Blade ").replace("tower", "Tower"), i + 1)
    return {"patches": patches, "seed": seed}, found


def _patches(part, a, c, pad=10, step=6):
    import numpy as np
    from scipy import ndimage
    rows, cols = a.shape[:2]
    ch = (np.abs(a - 1).max(2) > 0.003) | (c.max(2) > 0.003)
    if not ch.any():
        return []
    lab, n = ndimage.label(ndimage.binary_dilation(ch, iterations=pad))
    out = []
    for sl in ndimage.find_objects(lab):
        r0, r1 = sl[0].start, sl[0].stop
        c0, c1 = sl[1].start, sl[1].stop
        rr = np.arange(r0, r1); cc = np.arange(c0, c1)
        # the texels: the turbine's colour under them, then the damage
        V = 1 - (rr + 0.5) / rows
        U = (cc + 0.5) / cols
        VV, UU = np.meshgrid(V, U, indexing="ij")
        _P, _N, UV, M = cast(part, VV.ravel(), UU.ravel())
        base = colour(UV, M).reshape(len(rr), len(cc), 3)
        img = np.clip(base * a[r0:r1, c0:c1] + c[r0:r1, c0:c1], 0, 1)
        # the patch's surface, 6 mm out: a grid of exact points over the texels' edges
        ve = np.unique(np.r_[np.arange(r0, r1 + 1, step), r1])
        ue = np.unique(np.r_[np.arange(c0, c1 + 1, step), c1])
        Vg, Ug = np.meshgrid(1 - ve / rows, ue / cols, indexing="ij")
        P, _N, _uv, Mg = cast(part, Vg.ravel(), Ug.ravel())
        _P, N, _uv, _m = cast(part, Vg.ravel(), Ug.ravel(), smooth=True)
        P = P + N * 0.006
        tu = (ue - c0) / (c1 - c0)
        tv = 1 - (ve - r0) / (r1 - r0)                    # the image's top row is the highest v
        TV, TU = np.meshgrid(tv, tu, indexing="ij")
        uv = np.stack([TU.ravel(), TV.ravel()], -1)
        nr, nc = len(ve), len(ue)
        i = np.arange(nr - 1)[:, None] * nc + np.arange(nc - 1)[None, :]
        F = np.concatenate([np.stack([i, i + 1, i + nc + 1], -1).reshape(-1, 3), np.stack([i, i + nc + 1, i + nc], -1).reshape(-1, 3)])
        fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        flip = (fn * N[F].mean(1)).sum(1) < 0
        F[flip] = F[flip][:, ::-1]
        m = int(np.bincount(M[M >= 0]).argmax()) if (M >= 0).any() else -1
        out.append({"part": part, "P": P, "N": N, "uv": uv, "F": F, "img": img, "mat": m, "base": base,
                    "lay": (a[r0:r1, c0:c1], c[r0:r1, c0:c1]), "UV": UV, "M": M})
    return out


# ── the camera's scene: the asset as it is, plus the patches ──────────────────────────────────────────────────────
def camera_xml(folder, tex):
    """(defaults, assets, bodies) to put in the camera's MJCF; copies the asset's files into folder"""
    import shutil
    import xml.etree.ElementTree as ET
    import numpy as np
    from PIL import Image
    W = __import__("part_render")
    src = A["folder"]
    root = ET.parse(A["xml"]).getroot()
    pre = "wt_"
    refs = ("mesh", "material", "texture", "class", "childclass")
    def rename(el):
        for k in ("name",) + refs:
            if k in el.attrib and not (k in ("class", "childclass")):
                el.attrib[k] = pre + el.attrib[k]
        for ch in el:
            rename(ch)
    assets = root.find("asset")
    defaults = root.find("default")
    wb = root.find("worldbody")
    for el in ([assets] if assets is not None else []):
        for ch in el:
            f = ch.attrib.get("file")
            if f:
                shutil.copy(os.path.join(src, f), os.path.join(folder, os.path.basename(f)))
                ch.attrib["file"] = os.path.basename(f)
            for k in ("fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"):
                if k in ch.attrib:
                    shutil.copy(os.path.join(src, ch.attrib[k]), os.path.join(folder, os.path.basename(ch.attrib[k])))
                    ch.attrib[k] = os.path.basename(ch.attrib[k])
        rename(el)
    bodies = []
    for b in wb:
        if b.tag == "light":
            continue
        for l in list(b.iter()):
            for ch in list(l):
                if ch.tag in ("light", "camera"):
                    l.remove(ch)
        rename(b)
        bodies.append(ET.tostring(b, encoding="unicode"))
    a_xml = "".join(ET.tostring(ch, encoding="unicode") for ch in (assets if assets is not None else []))
    d_xml = "".join(ET.tostring(ch, encoding="unicode") for ch in (defaults if defaults is not None else []))
    # the patches
    model = A["model"]
    cs = getattr(model, "tex_colorspace", None)
    for i, p in enumerate((tex or {}).get("patches", [])):
        with open(os.path.join(folder, "patch%d.obj" % i), "w") as f:      # with the normals the turbine is shaded with
            f.write("".join("v %.4f %.4f %.4f\n" % tuple(q) for q in p["P"]))
            f.write("".join("vn %.5f %.5f %.5f\n" % tuple(q) for q in p["N"]))
            f.write("".join("vt %.5f %.5f\n" % tuple(q) for q in p["uv"]))
            f.write("".join("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % (a + 1, a + 1, a + 1, b + 1, b + 1, b + 1, c + 1, c + 1, c + 1) for a, b, c in p["F"]))
        rgb = (np.clip(p["img"], 0, 1) * 255 + 0.5).astype("uint8")
        if p.get("alpha") is not None:          # feathered edges: the patch fades into the turbine's own surface
            rgb = np.concatenate([rgb, (np.clip(p["alpha"], 0, 1) * 255 + 0.5).astype("uint8")[..., None]], -1)
        Image.fromarray(rgb).save(os.path.join(folder, "patch%d.png" % i))
        mt = A["mats"][p["mat"]] if p["mat"] >= 0 else {"spec": 0.3, "shin": 0.4, "refl": 0.0, "tex": -1}
        space = ""
        if cs is not None and mt["tex"] >= 0:
            space = {1: ' colorspace="linear"', 2: ' colorspace="sRGB"'}.get(int(cs[mt["tex"]]), "")
        a_xml += ('<mesh name="patch%d" file="patch%d.obj"/><texture name="tpatch%d" type="2d" file="patch%d.png"%s/>'
                  '<material name="mpatch%d" texture="tpatch%d" specular="%.3f" shininess="%.3f" reflectance="%.3f" rgba="1 1 1 %s"/>'
                  % (i, i, i, i, space, i, i, mt["spec"], mt["shin"], mt["refl"], "0.999" if p.get("alpha") is not None else "1"))
    q = np.zeros(4)
    import mujoco
    mujoco.mju_mat2Quat(q, ROT.ravel())
    body = '<body name="turbine_asset" quat="%.6f %.6f %.6f %.6f">%s</body>' % (q[0], q[1], q[2], q[3], "".join(bodies))
    # the other hill's turbine: the same model (its meshes and materials shared), in production, its rotor turning
    import re as _re
    Si = __import__("part_site")
    t2 = _re.sub(r'name="wt_', 'name="t2_wt_', "".join(bodies))
    body += '<body name="turbine_2" pos="%.3f %.3f %.3f" quat="%.6f %.6f %.6f %.6f">%s</body>' % (
        Si.TURBINE2[0], Si.TURBINE2[1], Si.TURBINE2[2], q[0], q[1], q[2], q[3], t2)
    body += "".join('<geom type="mesh" mesh="patch%d" material="mpatch%d" contype="0" conaffinity="0" group="2"/>' % (i, i)
                    for i in range(len((tex or {}).get("patches", []))))
    comp = root.find("compiler")
    angle = comp.attrib.get("angle", "degree") if comp is not None else "degree"
    return d_xml, a_xml, body, angle
'''

_SRC['part_site'] = r'''# ── the site: Northumberlandia (the land sculpture near Cramlington), the turbine on the hill nearest its middle ──
# The terrain comes from the project's assets (terrain-near.glb: 220 m square round the turbine, 1 m grid; terrain-far.glb:
# the rest of the scan, 4 m grid), in metres, the turbine's base at the origin on its levelled crane pad. Beyond the
# scan: open grass at the level of the fields around the sculpture.
import math

GROUND_Z = -92.4                       # beyond the scanned hill: the sea
GROUND_RGB = (0.525, 0.537, 0.290)
SUN_DIR = (-0.8951, -0.4174, 0.1564)   # towards the sun at sunset, 9 degrees up in the west-south-west (as the views' sky dome)
SEA_Z = -92.4                          # the sea round the island (its waves never reach the land)
TURBINE2 = (-249.0, -25.5, 22.58)        # the other hill's turbine (in production: turning)
T2_DEG_S = -84.0                       # its rotor: 14 rpm
SKY = {}                               # the sky dome's cube faces (right, left, up, down, front, back), when wired in


def load_terrain(paths):
    """the terrain tiles: [(name, P (n, 3) z-up, uv (n, 2), F (m, 3), PIL image)]"""
    import numpy as np
    import trimesh
    out = []
    for p in sorted(paths):
        sc = trimesh.load(p)
        geoms = sc.geometry.items() if hasattr(sc, "geometry") else [("terrain", sc)]
        for name, g in geoms:
            V = np.asarray(g.vertices, float)
            P = np.stack([V[:, 0], -V[:, 2], V[:, 1]], -1)      # glTF y-up -> z-up
            img = g.visual.material.baseColorTexture
            out.append((name, P, np.asarray(g.visual.uv, float), np.asarray(g.faces), img.convert("RGB")))
    return out


def grass_texture(path, rng):
    import numpy as np
    from PIL import Image
    noise2 = __import__("part_geom").noise2
    n = noise2(1024, 1024, 96, rng, 5)
    f = noise2(1024, 1024, 4, rng, 2)
    base = np.array(GROUND_RGB) * (0.82 + 0.3 * n[..., None]) * (0.93 + 0.12 * f[..., None])
    Image.fromarray((np.clip(base, 0, 1) * 255).astype("uint8")).save(path)


class Ground:
    """the height of the ground under any point (for the flight plan's clearance)"""

    def __init__(self, terrain):
        import numpy as np
        from scipy.spatial import cKDTree
        if terrain:
            P = np.concatenate([t[1] for t in terrain])
            self.P = P
            self.tree = cKDTree(P[:, :2])
        else:
            self.P, self.tree = None, None

    def z(self, x, y):
        import numpy as np
        if self.tree is None:
            return np.full(np.shape(x), -0.3)
        d, i = self.tree.query(np.stack([np.ravel(x), np.ravel(y)], -1), k=4)
        w = 1.0 / np.maximum(d, 1e-3)
        z = (self.P[i, 2] * w).sum(1) / w.sum(1)
        z = np.where(d[:, 0] > 12.0, GROUND_Z, z)
        return z.reshape(np.shape(x))

    def points(self, step=3.0, radius=260.0):
        """surface points near the turbine (for the clearance tree)"""
        import numpy as np
        if self.P is None:
            return np.zeros((0, 3))
        P = self.P[np.hypot(self.P[:, 0], self.P[:, 1]) < radius]
        k = max(1, int(len(P) / (math.pi * radius * radius / step / step)))
        return P[::k]


# ── what the inspection has covered: the surfaces in cells, each unseen, seen clean, or with an issue ──────────────
class Coverage:
    """cells over the tower's and the blades' (u, v): 0 not seen yet, 1 seen and clean, 2 an issue found there"""
    DIMS = {"tower": (36, 0), "blade": (16, 60)}

    def __init__(self):
        import numpy as np
        from scipy.spatial import cKDTree
        G = __import__("part_geom")
        self.dims, self.state, self.P, self.N = {}, {}, {}, {}
        allp, self.index = [], []
        for part in G.PARTS:
            nu, nv = (36, max(20, int(round(G.TOWER_H / 1.5)))) if part == "tower" else (16, 60)
            u = (np.arange(nu) + 0.5) / nu
            v = (np.arange(nv) + 0.5) / nv
            U, V = np.meshgrid(u, v)                       # rows: v (along), columns: u (around)
            P, N = G.surface(part, U.ravel(), V.ravel())
            self.dims[part] = (nu, nv)
            self.state[part] = np.zeros(nu * nv, np.uint8)
            self.P[part], self.N[part] = P, N
            allp.append(P)
            self.index += [(part, i) for i in range(nu * nv)]
        self.tree = cKDTree(np.concatenate(allp))

    def see(self, cam, depth, gsd_max_mm=6.0, min_dist=4.0, max_dist=20.0, floor_mm_per_m=0.0):
        """the cells this photo shows well enough to judge: in frame, facing the camera, not hidden, between min_dist and
        max_dist, and seen at gsd_max_mm per pixel or finer (the detail at the cell: its distance, the zoom, and how
        slanted the surface is to the camera)"""
        import numpy as np
        pos, R, fovy = cam.pose
        px_per_m_at_1m = (cam.h / 2) / math.tan(math.radians(fovy) / 2)
        n_new = 0
        for part, P in self.P.items():
            x, y, z = cam.project(P)
            ok = (z > 0.5) & (x >= 8) & (x < cam.w - 8) & (y >= 8) & (y < cam.h - 8)
            to = pos - P
            dist = np.linalg.norm(to, axis=1)
            cosi = (self.N[part] * to).sum(1) / np.maximum(dist, 1e-6)
            gsd = np.maximum(1000.0 * z / px_per_m_at_1m, floor_mm_per_m * z) / np.maximum(cosi, 1e-3)
            ok &= (cosi > 0.25) & (dist >= min_dist) & (dist <= max_dist) & (gsd <= gsd_max_mm)
            if not ok.any():
                continue
            xi, yi = x[ok].astype(int), y[ok].astype(int)
            vis = np.abs(depth[yi, xi] - z[ok]) < 0.03 * z[ok] + 0.12
            idx = np.nonzero(ok)[0][vis]
            st = self.state[part]
            n_new += int((st[idx] == 0).sum())
            st[idx] = np.maximum(st[idx], 1)
        return n_new

    def issue_defect(self, d):
        """a defect found: the cells under its footprint"""
        import numpy as np
        nu, nv = self.dims[d["part"]]
        uv = d.get("uv")
        if uv is None:
            return self.issue_point(d["centre"])
        cu = np.clip((uv[:, 0] * nu).astype(int), 0, nu - 1)
        cv = np.clip((uv[:, 1] * nv).astype(int), 0, nv - 1)
        self.state[d["part"]][cv * nu + cu] = 2

    def issue_point(self, p, radius=1.2):
        """an issue reported at a point (a detection with no true defect under it): the cells near it"""
        for i in self.tree.query_ball_point(p, radius) or [self.tree.query(p)[1]]:
            part, j = self.index[i]
            self.state[part][j] = 2

    def shape(self, lift=0.05):
        """where the cells are, for the 3D view to draw them over the turbine (5 cm off the surface): the tower as its
        radius at each row's edge; each blade as its cell corners, in cm from the hub, int16, base64"""
        import base64
        import numpy as np
        G = __import__("part_geom")
        out = {}
        hub = np.array(G.HUB, float)
        for part, (nu, nv) in self.dims.items():
            v = np.linspace(0, 1, nv + 1)
            if part == "tower":
                out[part] = {"nu": nu, "nv": nv, "H": round(float(G.TOWER_H), 3),
                             "r": [round(float(x) + lift, 3) for x in G.tower_r(v * G.TOWER_H)]}
                continue
            U, V = np.meshgrid(np.linspace(0, 1, nu + 1), v)
            P, N = G.surface(part, U.ravel(), V.ravel())
            Q = np.round((P + N * lift - hub) * 100).astype("<i2")
            out[part] = {"nu": nu, "nv": nv, "o": [round(float(x), 3) for x in hub],
                         "pts": base64.b64encode(Q.tobytes()).decode("ascii")}
        return out

    def message(self):
        msg = {"parts": {}}
        for part, st in self.state.items():
            nu, nv = self.dims[part]
            msg["parts"][part] = {"nu": nu, "nv": nv, "cells": "".join("012"[c] for c in st)}
        tot = sum(len(s) for s in self.state.values())
        msg["seen_pct"] = round(100.0 * sum(int((s > 0).sum()) for s in self.state.values()) / tot, 1)
        msg["issue_cells"] = int(sum(int((s == 2).sum()) for s in self.state.values()))
        return msg
'''

_SRC['part_render'] = r'''# ── the inspection camera: the turbine rendered in MuJoCo as the drone's camera sees it ──────────────────────────
# The same meshes and textures as the 3D view's models, offshore under a real sky; then what a real camera adds to
# the picture: exposure, lens distortion, vignetting, motion blur, sensor noise and JPEG. Labels are exact: each
# defect's 3D points projected through the same camera, kept where the depth buffer shows them.
import math
import os

CAM_W, CAM_H = 1280, 720


def write_obj(path, P, uv, F):
    import numpy as np
    with open(path, "w") as f:
        f.write("".join("v %.4f %.4f %.4f\n" % tuple(p) for p in P))
        f.write("".join("vt %.5f %.5f\n" % tuple(t) for t in uv))
        f.write("".join("f %d/%d %d/%d %d/%d\n" % (a + 1, a + 1, b + 1, b + 1, c + 1, c + 1) for a, b, c in np.asarray(F)))


def sea_texture(path, rng):
    import numpy as np
    from PIL import Image
    noise2 = __import__("part_geom").noise2
    n = noise2(1024, 1024, 64, rng, 5)
    base = np.array([0.10, 0.19, 0.24]) + (n[..., None] - 0.5) * np.array([0.10, 0.12, 0.12])
    caps = (noise2(1024, 1024, 6, rng, 2) > 0.80).astype(np.float32)[..., None] * 0.25    # whitecaps
    Image.fromarray((np.clip(base + caps, 0, 1) * 255).astype("uint8")).save(path)


class Camera:
    """the turbine in MuJoCo: build(textures), then shot(pos, forward, up, fovy) -> RGB, depth"""

    def __init__(self, folder, tex, seed=0, w=CAM_W, h=CAM_H, sun=(0.45, -0.35, 0.82), haze=0.0, terrain=None):
        import numpy as np
        from PIL import Image
        G = __import__("part_geom")
        os.makedirs(folder, exist_ok=True)
        self.w, self.h = w, h
        rng = np.random.default_rng(seed)
        files = {}
        asset = getattr(G, "ASSET", None)
        if asset:                                   # the marketplace turbine, with this run's damage on patches
            meshes = {"foundation": G.foundation_mesh()}
            d_xml, a_xml, turbine_xml, angle = __import__("part_turbine").camera_xml(folder, tex)
            tex = {}
        else:
            meshes = {"tower": G.tower_mesh(), "blade_A": G.blade_mesh(0), "blade_B": G.blade_mesh(1), "blade_C": G.blade_mesh(2),
                      "spinner": G.spinner_mesh(), "nacelle": G.nacelle_mesh(), "foundation": G.foundation_mesh()}
            d_xml, a_xml, angle = "", "", "degree"
            turbine_xml = "".join('<geom type="mesh" mesh="%s" material="%s" contype="0" conaffinity="0"/>' % (k, m) for k, m in (
                ("tower", "m_tower"), ("nacelle", "paint"), ("spinner", "paint"), ("blade_A", "m_blade_A"), ("blade_B", "m_blade_B"), ("blade_C", "m_blade_C")))
        for k, (P, uv, F) in meshes.items():
            files[k] = os.path.join(folder, k + ".obj")
            write_obj(files[k], P, uv, F)
        for k, img in tex.items():
            Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).save(os.path.join(folder, k + ".png"))
        Si = __import__("part_site")
        Si.grass_texture(os.path.join(folder, "grass.png"), rng)
        sea_texture(os.path.join(folder, "sea.png"), rng)          # the North Sea round the hill
        terr_assets, terr_geoms = "", ""
        for i, (name, P, uv, F, img) in enumerate(terrain or []):
            write_obj(os.path.join(folder, "terrain%d.obj" % i), P, uv, F)
            img.save(os.path.join(folder, "terrain%d.png" % i))
            terr_assets += ('<mesh name="terrain%d" file="terrain%d.obj"/><texture name="tt%d" type="2d" file="terrain%d.png"/>'
                            '<material name="tm%d" texture="tt%d" specular="0.05" shininess="0.05"/>' % (i, i, i, i, i, i))
            terr_geoms += '<geom type="mesh" mesh="terrain%d" material="tm%d" contype="0" conaffinity="0"/>' % (i, i)
        ground_z = Si.SEA_Z if terrain else -0.3
        sky_xml = '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.22 0.28 0.48" rgb2="0.96 0.64 0.44" width="512" height="512"/>'
        if len(Si.SKY) == 6:                             # the same sunset dome as the 3D views
            import shutil
            for k, p in Si.SKY.items():
                shutil.copy(p, os.path.join(folder, "sky_%s.png" % k))
            sky_xml = ('<texture name="sky" type="skybox" fileright="sky_right.png" fileleft="sky_left.png" fileup="sky_up.png" '
                       'filedown="sky_down.png" filefront="sky_front.png" fileback="sky_back.png"/>')
        sx, sy, sz = sun
        fog = 0.6 + 0.4 * haze
        xml = f"""
<mujoco>
  <compiler meshdir="{folder}" texturedir="{folder}" angle="{angle}"/>
  <option><flag contact="disable" gravity="disable"/></option>
  <default>{d_xml}</default>
  <visual>
    <global offwidth="{w}" offheight="{h}" fovy="40"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.22 0.21 0.24" diffuse="0.03 0.03 0.03" specular="0 0 0"/>
    <map znear="0.0005" zfar="20" shadowclip="420"/>
    <rgba fog="{0.79 * fog} {0.57 * fog} {0.47 * fog} 1" haze="0.95 0.66 0.48 1"/>
  </visual>
  <asset>
    {sky_xml}
    <texture name="grass" type="2d" file="grass.png"/>
    <material name="grass" texture="grass" texrepeat="40 40" specular="0.02" shininess="0.02"/>
    <texture name="sea" type="2d" file="sea.png"/>
    <material name="sea" texture="sea" texrepeat="80 80" rgba="0.55 0.70 0.85 1" specular="0.9" shininess="0.95" reflectance="0.25"/>
    <material name="concrete" rgba="0.62 0.61 0.58 1" specular="0.1" shininess="0.1"/>
    {terr_assets}
    <material name="paint" rgba="0.80 0.82 0.81 1" specular="0.35" shininess="0.4"/>
    {a_xml}
    {"".join(f'<mesh name="{k}" file="{os.path.basename(f)}"/>' for k, f in files.items())}
    {"".join(f'<texture name="t_{k}" type="2d" file="{k}.png"/><material name="m_{k}" texture="t_{k}" specular="0.35" shininess="0.45" reflectance="0.02"/>' for k in tex)}
  </asset>
  <worldbody>
    <light name="sun" directional="true" castshadow="true" pos="{sx * 400} {sy * 400} {sz * 400}" dir="{-sx} {-sy} {-sz}" diffuse="1.30 0.86 0.58" specular="0.45 0.32 0.22"/>
    <light name="sky" directional="true" castshadow="false" pos="0 0 500" dir="0 0 -1" diffuse="0.14 0.15 0.22" specular="0 0 0"/>
    <geom name="ground" type="plane" pos="0 0 {ground_z}" size="4000 4000 1" material="{"sea" if terrain else "grass"}" contype="0" conaffinity="0"/>
    {terr_geoms}
    <geom type="mesh" mesh="foundation" material="concrete" contype="0" conaffinity="0"/>
    {turbine_xml}
    <body name="cam" mocap="true" pos="30 0 50">
      <camera name="cam" fovy="40"/>
    </body>
  </worldbody>
</mujoco>"""
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.r = mujoco.Renderer(self.model, h, w)
        self.rd = mujoco.Renderer(self.model, h, w)
        self.rd.enable_depth_rendering()
        self.opt = mujoco.MjvOption()
        self.haze = haze

    def spin(self, t):
        """the other hill's turbine: its rotor where it is at time t (it turns at 14 rpm)"""
        import math as _m
        j = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_JOINT, "t2_wt_rotor")
        if j >= 0:
            Si = __import__("part_site")
            self.data.qpos[self.model.jnt_qposadr[j]] = _m.radians(Si.T2_DEG_S * float(t)) % (2 * _m.pi)

    def place(self, pos, forward, up=(0, 0, 1), fovy=40.0):
        """the camera at pos, looking along forward; returns its rotation (columns: right, up, back)"""
        import numpy as np
        f = np.asarray(forward, float); f = f / np.linalg.norm(f)
        u = np.asarray(up, float)
        r = np.cross(f, u)
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, [0, 1, 0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        R = np.stack([r, u, -f], 1)
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, R.ravel())
        self.data.mocap_pos[0] = pos
        self.data.mocap_quat[0] = q
        self.model.cam_fovy[0] = fovy
        self.mj.mj_forward(self.model, self.data)
        self.pose = (np.asarray(pos, float), R, fovy)
        return R

    def raw(self, depth=False):
        rr = self.rd if depth else self.r
        rr.update_scene(self.data, camera="cam")
        return rr.render()

    def project(self, P):
        """pixel coordinates (x, y) and distance along the view of world points P (n, 3)"""
        import numpy as np
        pos, R, fovy = self.pose
        pc = (np.asarray(P) - pos) @ R
        z = -pc[:, 2]
        f = (self.h / 2) / math.tan(math.radians(fovy) / 2)
        x = self.w / 2 + f * pc[:, 0] / np.maximum(z, 1e-6)
        y = self.h / 2 - f * pc[:, 1] / np.maximum(z, 1e-6)
        return x, y, z


# ── what a real camera adds ───────────────────────────────────────────────────────────────────────────────────────
K1 = -0.045          # barrel distortion of a mid-range zoom lens (normalised radius)


def distort_points(x, y, w, h, k1=K1):
    """where the lens moves pixel coordinates (the same distortion applied to the picture)"""
    import numpy as np
    cx, cy, s = w / 2, h / 2, math.hypot(w / 2, h / 2)
    xn, yn = (np.asarray(x) - cx) / s, (np.asarray(y) - cy) / s
    r2 = xn * xn + yn * yn
    k = 1 + k1 * r2
    return cx + xn * k * s, cy + yn * k * s


def camera_effects(img, rng, blur_px=0.0, blur_dir=0.0, iso=200, quality=None, k1=K1, depth=None, haze_m=0.0):
    """air (haze from the depth), exposure, lens distortion, vignetting, motion blur, sensor noise, then JPEG:
    uint8 RGB in, uint8 RGB and the JPEG bytes out"""
    import io
    import numpy as np
    from PIL import Image
    from scipy.ndimage import map_coordinates, convolve1d, rotate, gaussian_filter
    a = img.astype(np.float32) / 255.0
    h, w = a.shape[:2]
    # linear light, auto exposure on the middle of the picture (as a camera meters), a small error in it
    lin = a ** 2.2
    if depth is not None and haze_m > 0:
        far = depth > 3500                                          # the sky: left as it is
        t = np.exp(-np.clip(depth, 0, None) / haze_m)[..., None]
        air = np.array([0.62, 0.70, 0.80], np.float32) ** 2.2
        lin = np.where(far[..., None], lin, lin * t + air * (1 - t))
    mid = lin[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean()
    lin *= (0.18 / max(mid, 1e-3)) ** 0.85 * rng.uniform(0.85, 1.15)
    # the lens: barrel distortion (inverse map), a little softness, vignetting
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = math.hypot(w / 2, h / 2)
    xn, yn = (xx - w / 2) / s, (yy - h / 2) / s
    r2 = xn * xn + yn * yn
    k = 1 + k1 * r2      # the inverse of distort_points, to first order
    sx, sy = w / 2 + xn / k * s, h / 2 + yn / k * s
    lin = np.stack([map_coordinates(lin[..., c], [sy, sx], order=1, mode="reflect") for c in range(3)], -1)
    lin = gaussian_filter(lin, (0.6, 0.6, 0))
    lin *= (1 - 0.35 * r2)[..., None]
    # motion blur along the direction the picture moved during the exposure
    if blur_px >= 1.0:
        n = int(round(blur_px)) | 1
        kern = np.ones(n, np.float32) / n
        if abs(math.cos(blur_dir)) > abs(math.sin(blur_dir)):
            lin = convolve1d(lin, kern, axis=1, mode="nearest")
        else:
            lin = convolve1d(lin, kern, axis=0, mode="nearest")
    # sensor: shot noise and read noise (higher ISO, more of both), then the camera's tone curve
    gain = iso / 100.0
    e = np.clip(lin, 0, 4) * 900 / gain
    lin = rng.poisson(e).astype(np.float32) * gain / 900 + rng.normal(0, 0.0025 * gain, lin.shape).astype(np.float32)
    x = np.clip(lin, 0, None)
    tone = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)          # filmic curve
    out = np.clip(tone, 0, 1) ** (1 / 2.2)
    out8 = (out * 255 + rng.uniform(0, 1, out.shape)).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out8).save(buf, "JPEG", quality=int(quality or rng.integers(80, 95)))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")), buf.getvalue()


def labels(cam, defects, depth, min_px=10, k1=K1):
    """the boxes of the defects the camera sees: [(kind, x0, y0, x1, y1, id, share seen)] in pixels"""
    import numpy as np
    pos, R, fovy = cam.pose
    out = []
    view = -R[:, 2]
    for d in defects:
        P, N = d["points"], d["normals"]
        x, y, z = cam.project(P)
        ok = (z > 0.3) & (x >= 0) & (x < cam.w) & (y >= 0) & (y < cam.h)
        facing = (N @ -view) > 0.05
        ok &= facing
        if ok.sum() < 3:
            continue
        xi, yi = x[ok].astype(int), y[ok].astype(int)
        seen = np.abs(depth[yi, xi] - z[ok]) < 0.04 * z[ok] + 0.08
        share = float(seen.sum()) / len(P)
        if seen.sum() < 3 or share < 0.25:
            continue
        xs, ys = distort_points(x[ok][seen], y[ok][seen], cam.w, cam.h, k1)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        pad = 3
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(cam.w - 1, x1 + pad), min(cam.h - 1, y1 + pad)
        if max(x1 - x0, y1 - y0) < min_px:
            continue
        out.append((d["kind"], float(x0), float(y0), float(x1), float(y1), d["id"], round(share, 2)))
    return out
'''

_SRC['part_flight'] = r'''# ── the drone and the wind: thousands at once on the GPU (or the CPU), and PPO that learns to fly them ────────────
# A heavy-lift hexacopter of 11.9 kg (M600 class, with a Zenmuse XT2 on its gimbal), as a rigid body in 6 degrees of
# freedom: six rotors, each pushing along the body's up axis at the end of its arm (0 to 50 N, with the motors' 0.08 s
# lag) and twisting the body the other way to its spin (yaw comes only from that difference); gravity; the wind's drag
# on the body; the inertia of the frame. Nothing between the policy and the rotors: 50 times a second it sets the six
# rotors' thrusts from what the drone senses (RTK GNSS position and velocity, its attitude and rates from the IMU, the
# accelerometer, the rotors' last commands, and the tower's surface near it).
# The wind: a mean that changes speed and, suddenly, direction; turbulence (15 % intensity); gusts.
# The numbers are the marketplace model's (hexa_xt2): masses, inertia, rotor positions, thrust range, lag, torque.
import math

MASS, G0, RHO = 11.91, 9.81, 1.225
J = (0.47, 0.47, 0.86)                    # the inertia about x, y, z (kg m2): frame, battery, arms, props, gimbal
ROTORS = ((0.4573, 0.3229, 0.074), (-0.0242, 0.5782, 0.087), (-0.4937, 0.2558, 0.081),
          (-0.4605, -0.3537, 0.078), (0.0325, -0.5485, 0.083), (0.5055, -0.2727, 0.085))
SPIN = (-1, 1, -1, 1, -1, 1)              # each rotor's reaction torque per newton of thrust, times K_YAW
K_YAW = 0.02                              # (m): the yaw torque of a rotor is 0.02 N m per N of its thrust
T_ROTOR = 50.0                            # the most one rotor pushes (N); hover is about 19.5 N each
MOTOR_LAG = 0.08                          # the rotors' thrust lag (s)
CDA_H, CDA_V = 0.20, 0.42                 # drag area sideways and vertical (m2)
C_ROT = 0.06                              # rotational damping (N m s)
H_CP = 0.06                               # the wind's drag acts 6 cm above the centre of mass (the arms, the rotors, the
                                          # GPS mast sit above it; the battery and the gimbal below): a lean, a moment
TILT_MAX = math.radians(25)               # the hand-written controller keeps the M600's attitude limit
DT, SUB = 0.005, 4                        # physics at 200 Hz, a decision every 4 steps (50 Hz)
OBS = 43
ACT = 6
ACC_MAX = 4.5                             # what the hand-written controller asks at most horizontally (m/s2)
HOVER = MASS * G0 / 6                     # each rotor's thrust in a hover (N)
SPAN = 29.0                               # an action of +-1 is the hover thrust +-29 N


def _t():
    import torch
    return torch


class Wind:
    """per drone: mean speed and direction (changing, sometimes suddenly), turbulence, gusts"""

    def __init__(self, n, dev, gen, u_max=14.0, shift_every=18.0):
        torch = _t()
        f = dict(device=dev)
        self.n, self.dev, self.g = n, dev, gen
        self.u_max, self.shift_every = u_max, shift_every
        self.U = torch.zeros(n, **f)
        self.th = torch.zeros(n, **f)
        self.th_to = torch.zeros(n, **f)
        self.gust = torch.zeros(n, **f)
        self.gust_t = torch.zeros(n, **f)
        self.turb = torch.zeros(n, 3, **f)
        self.reset(torch.ones(n, dtype=torch.bool, device=dev))

    def rand(self, *s):
        return _t().rand(*s, device=self.dev, generator=self.g)

    def reset(self, m, u_lo=0.0):
        torch = _t()
        k = int(m.sum())
        if k == 0:
            return
        self.U[m] = u_lo + (self.u_max - u_lo) * self.rand(k) ** 0.8
        self.th[m] = self.rand(k) * 2 * math.pi
        self.th_to[m] = self.th[m]
        self.gust[m] = 0
        self.gust_t[m] = 0
        self.turb[m] = 0

    def step(self, dt):
        """the wind vector at the drones (m/s)"""
        torch = _t()
        n = self.n
        # sudden shifts of direction (40 to 140 degrees, over about 2 s)
        shift = self.rand(n) < dt / self.shift_every
        sgn = torch.where(self.rand(n) < 0.5, -1.0, 1.0)
        self.th_to = torch.where(shift, self.th + sgn * math.radians(40) + sgn * self.rand(n) * math.radians(100), self.th_to)
        d = torch.atan2(torch.sin(self.th_to - self.th), torch.cos(self.th_to - self.th))
        self.th = self.th + d.clamp(-dt * 1.0, dt * 1.0)
        # gusts: up to +60 % over 1-2 s, then back
        start = (self.rand(n) < dt / 8.0) & (self.gust_t <= 0)
        self.gust_t = torch.where(start, 1.5 + 1.5 * self.rand(n), (self.gust_t - dt).clamp(min=0))
        target = torch.where(self.gust_t > 0, 0.25 + 0.35 * self.rand(n) * 0 + 0.35, torch.zeros_like(self.gust))
        self.gust = self.gust + (target - self.gust) * min(1.0, dt / 0.6)
        # turbulence: an Ornstein-Uhlenbeck process per axis, 15 % of the mean, 2.5 s
        sig = 0.15 * self.U.unsqueeze(-1) * torch.tensor([1.0, 1.0, 0.5], device=self.dev)
        a = math.exp(-dt / 2.5)
        self.turb = a * self.turb + math.sqrt(1 - a * a) * sig * torch.randn(n, 3, device=self.dev, generator=self.g)
        U = self.U * (1 + self.gust)
        mean = torch.stack([U * torch.cos(self.th), U * torch.sin(self.th), torch.zeros_like(U)], -1)
        return mean + self.turb


class Drones:
    """n hexacopters: position, velocity, attitude (quaternion w, x, y, z), body rates, the six rotors' thrusts"""

    def __init__(self, n, dev, gen):
        torch = _t()
        f = dict(device=dev)
        self.n, self.dev, self.g = n, dev, gen
        z = lambda *s: torch.zeros(n, *s, **f)   # noqa: E731
        self.pos, self.vel, self.w = z(3), z(3), z(3)
        self.q = z(4); self.q[:, 0] = 1.0
        self.T = torch.full((n, 6), MASS * G0 / 6, **f)
        self.acc_meas = z(3)
        self.r = torch.tensor(ROTORS, **f)
        self.k = torch.tensor(SPIN, **f) * K_YAW
        self.J = torch.tensor(J, **f)
        # the mixer: collective thrust and the three torques from the six thrusts, and back (least squares)
        A = torch.stack([torch.ones(6, **f), self.r[:, 1], -self.r[:, 0], self.k])
        self.A = A
        self.Ainv = torch.linalg.pinv(A)

    def R(self):
        """body to world rotation matrices (n, 3, 3)"""
        torch = _t()
        w, x, y, z = self.q.unbind(-1)
        return torch.stack([
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)

    @property
    def yaw(self):
        R = self.R()
        return _t().atan2(R[:, 1, 0], R[:, 0, 0])

    def set_pose(self, m, pos, yaw):
        """drones m (a mask or index) level at pos, heading yaw, still, rotors at hover"""
        torch = _t()
        self.pos[m] = pos
        self.vel[m] = 0
        self.w[m] = 0
        yaw = torch.as_tensor(yaw, dtype=self.q.dtype, device=self.dev)
        q = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
        self.q[m] = q
        self.T[m] = MASS * G0 / 6

    def step(self, T_cmd, wind, dt):
        torch = _t()
        self.T = self.T + (T_cmd.clamp(0, T_ROTOR) - self.T) * min(1.0, dt / MOTOR_LAG)
        R = self.R()
        Tsum = self.T.sum(-1)
        thrust = R[:, :, 2] * Tsum.unsqueeze(-1)
        va = self.vel - wind
        dh = torch.cat([va[:, :2], torch.zeros_like(va[:, 2:])], -1)
        Fd = -0.5 * RHO * CDA_H * dh.norm(dim=-1, keepdim=True) * dh
        Fd[:, 2] = Fd[:, 2] - 0.5 * RHO * CDA_V * va[:, 2].abs() * va[:, 2]
        F = thrust + Fd
        # the drag's moment about the centre of mass (it acts at the centre of pressure, H_CP up the body's z axis)
        Mw = torch.cross(R[:, :, 2] * H_CP, Fd, dim=-1)
        self.Fd, self.Mw = Fd, Mw
        self.acc_meas = F / MASS                                   # what the accelerometer reads (world frame)
        acc = self.acc_meas - torch.tensor([0.0, 0.0, G0], device=self.dev)
        self.vel = self.vel + acc * dt
        self.pos = self.pos + self.vel * dt
        # the torques in the body: the arms' lever on each thrust, and the rotors' reaction about z
        tau = torch.stack([(self.r[:, 1] * self.T).sum(-1), (-self.r[:, 0] * self.T).sum(-1), (self.k * self.T).sum(-1)], -1)
        tau = tau + (R.transpose(1, 2) @ Mw.unsqueeze(-1)).squeeze(-1)
        Jw = self.J * self.w
        wdot = (tau - torch.cross(self.w, Jw, dim=-1) - C_ROT * self.w) / self.J
        self.w = self.w + wdot * dt
        # the attitude: q <- q * exp(w dt / 2)
        wx, wy, wz = (self.w * (0.5 * dt)).unbind(-1)
        qw, qx, qy, qz = self.q.unbind(-1)
        dq = torch.stack([-qx * wx - qy * wy - qz * wz, qw * wx + qy * wz - qz * wy, qw * wy - qx * wz + qz * wx, qw * wz + qx * wy - qy * wx], -1)
        self.q = self.q + dq
        self.q = self.q / self.q.norm(dim=-1, keepdim=True)

    def quat(self):
        """the body's orientation [x, y, z, w]"""
        return _t().stack([self.q[:, 1], self.q[:, 2], self.q[:, 3], self.q[:, 0]], -1)

    @property
    def b(self):
        return self.R()[:, :, 2]


def tower_r(z):
    G = __import__("part_geom")
    return G.TOWER_R0 + (G.TOWER_R1 - G.TOWER_R0) * z.clamp(0, G.TOWER_H) / G.TOWER_H


class HoldEnv:
    """n drones each told to hold a point near the tower (sometimes a moving one), in the wind"""

    def __init__(self, n, dev, seed=1, u_max=14.0, episode_s=30.0):
        torch = _t()
        self.n, self.dev = n, torch.device(dev)
        self.g = torch.Generator(device=self.dev); self.g.manual_seed(seed)
        self.d = Drones(n, self.dev, self.g)
        self.w = Wind(n, self.dev, self.g, u_max)
        f = dict(device=self.dev)
        self.sp, self.sp_v = torch.zeros(n, 3, **f), torch.zeros(n, 3, **f)
        self.sp_yaw = torch.zeros(n, **f)
        self.last = torch.zeros(n, ACT, **f)
        self.ie = torch.zeros(n, 3, **f)                      # the hand-written controller's integral
        self.t = torch.zeros(n, **f)
        self.err_sum = torch.zeros(n, **f)
        self.steps = 0
        self.T_ep = episode_s
        self.wind_now = torch.zeros(n, 3, **f)
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def rand(self, *s):
        return _t().rand(*s, device=self.dev, generator=self.g)

    def reset(self, m):
        torch = _t()
        G = __import__("part_geom")
        k = int(m.sum())
        if k == 0:
            return
        z = 5 + (G.TOWER_H - 8) * self.rand(k)
        a = self.rand(k) * 2 * math.pi
        r = tower_r(z) + 5 + 10 * self.rand(k)
        sp = torch.stack([r * torch.cos(a), r * torch.sin(a), z], -1)
        self.sp[m] = sp
        mv = self.rand(k) < 0.5
        dirv = torch.randn(k, 3, device=self.dev, generator=self.g); dirv[:, 2] *= 0.6
        dirv = dirv / dirv.norm(dim=-1, keepdim=True)
        self.sp_v[m] = torch.where(mv.unsqueeze(-1), dirv * (0.3 + 1.7 * self.rand(k)).unsqueeze(-1), torch.zeros_like(dirv))
        self.sp_yaw[m] = a + math.pi                                   # facing the tower
        self.d.set_pose(m, sp + torch.randn(k, 3, device=self.dev, generator=self.g) * 0.8, self.sp_yaw[m] + (self.rand(k) - 0.5) * 0.6)
        self.d.vel[m] = torch.randn(k, 3, device=self.dev, generator=self.g) * 0.5
        self.d.w[m] = torch.randn(k, 3, device=self.dev, generator=self.g) * 0.15
        self.last[m] = 0
        self.ie[m] = 0
        self.t[m] = 0
        self.err_sum[m] = 0
        self.w.reset(m)

    def frame(self, v):
        """world vectors into the setpoint's heading frame (so the policy does not depend on where on the tower it is)"""
        torch = _t()
        c, s = torch.cos(self.sp_yaw), torch.sin(self.sp_yaw)
        return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)

    def obs(self):
        torch = _t()
        d = self.d
        R = d.R()
        e = self.frame(d.pos - self.sp + torch.randn(self.n, 3, device=self.dev, generator=self.g) * 0.02)
        v = self.frame(d.vel)
        bx, bz = self.frame(R[:, :, 0]), self.frame(R[:, :, 2])
        am = self.frame(d.acc_meas) - torch.tensor([0, 0, G0], device=self.dev)
        sv = self.frame(self.sp_v)
        rt = tower_r(d.pos[:, 2])
        hz = d.pos[:, :2]
        dist = (hz.norm(dim=-1) - rt).clamp(min=0)
        tw = torch.cat([-hz / hz.norm(dim=-1, keepdim=True).clamp(min=1e-3), torch.zeros_like(hz[:, :1])], -1)
        tw = self.frame(tw)
        yerr = torch.atan2(torch.sin(d.yaw - self.sp_yaw), torch.cos(d.yaw - self.sp_yaw))
        o = torch.cat([e.clamp(-8, 8) / 2, v / 4, bx, bz, d.w / 3, (d.T - HOVER) / SPAN, self.last, am / 5, sv / 2, self.frame(self.ie) / 4,
                       tw[:, :2], (1 / (1 + dist)).unsqueeze(-1), torch.sin(yerr).unsqueeze(-1), torch.cos(yerr).unsqueeze(-1),
                       (e.norm(dim=-1, keepdim=True) / 4).clamp(max=2), (d.pos[:, 2:3] - 50) / 50], -1)
        return o

    def act_to_thrust(self, a):
        """the policy's six outputs (-1..1) to the six rotors' thrusts: hover +- 29 N, within 0..50 N"""
        return (HOVER + a.clamp(-1, 1) * SPAN).clamp(0, T_ROTOR)

    def baseline(self):
        """the hand-written flight controller the policy learns from and is compared with: a cascade as in a real
        autopilot. Position and velocity (with an integral for the wind) ask for an acceleration; that gives the thrust
        vector, so the attitude to fly (tilt at most 25 degrees, heading as asked); the attitude error and the body rates
        give the torques; the mixer shares the collective thrust and the torques among the six rotors."""
        torch = _t()
        d = self.d
        e = d.pos - self.sp
        ve = d.vel - self.sp_v
        a = -1.8 * e - 2.8 * ve - 0.35 * self.ie
        ah = a[:, :2]
        n = ah.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        a = torch.cat([ah * (ACC_MAX / n).clamp(max=1.0), a[:, 2:].clamp(-4, 4)], -1)
        F = MASS * (a + torch.tensor([0.0, 0.0, G0], device=self.dev))
        bz = F / F.norm(dim=-1, keepdim=True)
        cmax = math.cos(TILT_MAX)
        low = bz[:, 2] < cmax
        h = bz[:, :2] / bz[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-6) * math.sin(TILT_MAX)
        bz = torch.where(low.unsqueeze(-1), torch.cat([h, torch.full_like(bz[:, :1], cmax)], -1), bz)
        xc = torch.stack([torch.cos(self.sp_yaw), torch.sin(self.sp_yaw), torch.zeros_like(self.sp_yaw)], -1)
        by = torch.cross(bz, xc, dim=-1); by = by / by.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        bx = torch.cross(by, bz, dim=-1)
        Rd = torch.stack([bx, by, bz], -1)
        R = d.R()
        T = (F * R[:, :, 2]).sum(-1)
        E = Rd.transpose(1, 2) @ R - R.transpose(1, 2) @ Rd
        eR = 0.5 * torch.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], -1)
        KR = torch.tensor([16.0, 16.0, 5.0], device=self.dev)
        KW = torch.tensor([4.2, 4.2, 3.2], device=self.dev)
        tau = -KR * eR - KW * d.w + torch.cross(d.w, d.J * d.w, dim=-1)
        u = torch.cat([T.unsqueeze(-1), tau], -1)
        Tr = (u @ d.Ainv.T).clamp(0, T_ROTOR)
        return ((Tr - HOVER) / SPAN).clamp(-1, 1)

    def physics(self, a):
        T_cmd = self.act_to_thrust(a)
        for _ in range(SUB):
            self.wind_now = self.w.step(DT)
            self.d.step(T_cmd, self.wind_now, DT)
            self.sp = self.sp + self.sp_v * DT
        # the autopilot's integral of the position error (what the wind pushes it off by, over time): kept for both
        # the hand-written controller and the policy, which sees it
        self.ie = (self.ie + (self.d.pos - self.sp) * DT * SUB).clamp(-4, 4)

    def step(self, a):
        torch = _t()
        self.physics(a)
        # a moving setpoint stays clear of the tower and between 6 m and 110 m: it bounces back
        hz = self.sp[:, :2]
        rr = hz.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        radial = (self.sp_v[:, :2] * hz / rr).sum(-1, keepdim=True)
        near = (rr < tower_r(self.sp[:, 2]).unsqueeze(-1) + 4.0) & (radial < 0)
        self.sp_v[:, :2] = torch.where(near, self.sp_v[:, :2] - 2 * radial * hz / rr, self.sp_v[:, :2])
        bad_z = ((self.sp[:, 2] < 6) & (self.sp_v[:, 2] < 0)) | ((self.sp[:, 2] > 110) & (self.sp_v[:, 2] > 0))
        self.sp_v[:, 2] = torch.where(bad_z, -self.sp_v[:, 2], self.sp_v[:, 2])
        dtp = DT * SUB
        self.t += dtp
        d = self.d
        e = (d.pos - self.sp).norm(dim=-1)
        self.err_sum += e * dtp
        yerr = torch.atan2(torch.sin(d.yaw - self.sp_yaw), torch.cos(d.yaw - self.sp_yaw)).abs()
        rt = tower_r(d.pos[:, 2])
        hit = d.pos[:, :2].norm(dim=-1) < rt + 0.9
        flipped = d.b[:, 2] < math.cos(math.radians(70))
        lost = (e > 6.0) | hit | (d.pos[:, 2] < 2) | flipped
        a = a.clamp(-1, 1)
        da = (a - self.last).pow(2).sum(-1)
        r = (torch.exp(-(e / 0.6) ** 2) + 0.5 * torch.exp(-(e / 2.0) ** 2) - 0.15 * yerr - 0.02 * da
             - 0.02 * d.w.pow(2).sum(-1))
        r = torch.where(lost, torch.full_like(r, -20.0), r)
        self.last = a
        timeout = self.t >= self.T_ep
        done = lost | timeout
        info = {"err": e, "lost": lost, "timeout": timeout, "wind": self.w.U.clone(), "mean_err": self.err_sum / self.t.clamp(min=1e-3)}
        self.reset(done)
        return self.obs(), r, done, timeout, info


# ── PPO ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def make_policy(hidden=256):
    torch = _t()
    nn = torch.nn

    class AC(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.Linear(OBS, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, ACT))
            self.v = nn.Sequential(nn.Linear(OBS, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            self.log_std = nn.Parameter(torch.full((ACT,), -2.6))     # about 1.9 N of exploration per rotor

        def act(self, o, deterministic=False):
            mu = self.pi(o)
            if deterministic:
                return mu
            return mu + torch.randn_like(mu) * self.log_std.exp()

    return AC()


def ppo_train(env, net, minutes, log, stop=None, horizon=96, epochs=4, mb=4, lr=1.2e-4, gamma=0.995, lam=0.95, every_s=10.0,
              on_report=None, warm_rounds=30):
    """learning: first imitate the baseline (a few rounds), then PPO; reports every few seconds"""
    import time
    torch = _t()
    dev = env.dev
    net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    o = env.obs()
    # warm start: behaviour cloning of the baseline, driving with a mix of both
    bopt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
    DX, DY = [], []
    for r in range(warm_rounds):
        X, Y = [], []
        share = 1.0 - min(0.8, r / max(1, warm_rounds - 1))       # the teacher flies at first, then the student (DAgger)
        for _ in range(horizon):
            with torch.no_grad():
                y = env.baseline()
                a = torch.where(torch.rand(env.n, 1, device=dev) < share, y, net.act(o, True)).clamp(-1, 1)
            X.append(o); Y.append(y)
            o, _, _, _, _ = env.step(a)
        DX.append(torch.cat(X)); DY.append(torch.cat(Y))
        DX, DY = DX[-6:], DY[-6:]
        X, Y = torch.cat(DX), torch.cat(DY)
        for _ in range(120):
            idx = torch.randint(0, len(X), (min(len(X), 32768),), device=dev)
            loss = (net.pi(X[idx]) - Y[idx]).pow(2).mean()
            bopt.zero_grad(); loss.backward(); bopt.step()
        log("Warm start %d/%d: imitation loss %.4f" % (r + 1, warm_rounds, float(loss.detach())))
    t0 = time.time()
    last_rep = t0
    it = 0
    best = [1e9, None]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    stats = {"held": [], "lost": 0, "ended": 0, "err": []}
    while time.time() - t0 < minutes * 60:
        if stop and stop():
            break
        obs_b, act_b, logp_b, rew_b, val_b, done_b, to_b, tea_b = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                tea_b.append(env.baseline())               # what the autopilot would do here (the anchor)
                mu = net.pi(o)
                std = net.log_std.exp()
                a = mu + torch.randn_like(mu) * std
                logp = (-0.5 * ((a - mu) / std) ** 2 - net.log_std - 0.9189385).sum(-1)
                v = net.v(o).squeeze(-1)
                o2, r, done, to, info = env.step(a)
                obs_b.append(o); act_b.append(a); logp_b.append(logp); rew_b.append(r); val_b.append(v); done_b.append(done); to_b.append(to)
                stats["err"].append(float(info["err"].mean()))
                ended = done
                if bool(ended.any()):
                    stats["ended"] += int(ended.sum())
                    stats["lost"] += int(info["lost"].sum())
                    stats["held"] += info["mean_err"][ended].tolist()[:256]
                o = o2
            v_last = net.v(o).squeeze(-1)
        # GAE (time-outs bootstrap from the value of where they were)
        T = len(rew_b)
        adv = torch.zeros(T, env.n, device=dev)
        g = torch.zeros(env.n, device=dev)
        for t in reversed(range(T)):
            nv = v_last if t == T - 1 else val_b[t + 1]
            nonterm = (~done_b[t]).float() + to_b[t].float() * 0
            delta = rew_b[t] + gamma * nv * nonterm + gamma * val_b[t] * to_b[t].float() - val_b[t]
            g = delta + gamma * lam * nonterm * g
            adv[t] = g
        ret = adv + torch.stack(val_b)
        O, A, LP, TE = torch.cat(obs_b), torch.cat(act_b), torch.cat(logp_b), torch.cat(tea_b)
        frac = (time.time() - t0) / max(1.0, minutes * 60)
        anchor = max(0.02, 2.0 * (1.0 - frac / 0.7))       # held to the autopilot at first, let go of it gradually
        critic_only = it < 8                                # the critic learns the returns before the policy moves
        ADV, RET = adv.reshape(-1), ret.reshape(-1)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        N = len(O)
        too_far = False
        for _ in range(epochs):
            if too_far:
                break
            perm = torch.randperm(N, device=dev)
            for k in range(mb):
                idx = perm[k * N // mb:(k + 1) * N // mb]
                mu = net.pi(O[idx]); std = net.log_std.exp()
                lp = (-0.5 * ((A[idx] - mu) / std) ** 2 - net.log_std - 0.9189385).sum(-1)
                ratio = (lp - LP[idx]).exp()
                with torch.no_grad():                       # the policy moved enough for this batch of experience
                    if not critic_only and float(((ratio - 1) - (lp - LP[idx])).mean()) > 0.015:
                        too_far = True
                        break
                pl = -torch.min(ratio * ADV[idx], ratio.clamp(0.9, 1.1) * ADV[idx]).mean()
                vl = (net.v(O[idx]).squeeze(-1) - RET[idx]).pow(2).mean()
                ent = net.log_std.sum()
                bc = (mu - TE[idx]).pow(2).sum(-1).mean()
                loss = 0.5 * vl if critic_only else pl + 0.5 * vl - 0.0005 * ent + anchor * bc
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        it += 1
        if time.time() - last_rep >= every_s:
            last_rep = time.time()
            err = sum(stats["err"]) / max(1, len(stats["err"]))
            lost = stats["lost"] / max(1, stats["ended"])
            score = err + 3.0 * lost                       # the best policy so far is kept, not just the last
            if score < best[0]:
                best[0] = score
                best[1] = {k: v.detach().clone() for k, v in net.state_dict().items()}
            if on_report:
                on_report(it, (time.time() - t0) / 60, stats)
            stats = {"held": [], "lost": 0, "ended": 0, "err": []}
    if best[1] is not None:
        net.load_state_dict(best[1])
        log("Kept the best policy of the run (mean error plus 3 x the share lost: %.3f)" % best[0])
    return net


def evaluate(env, act_fn, seconds=30.0):
    """every drone flies one episode with act_fn: mean position error, time within 0.5 m and 1 m, and how many
    were lost, binned by mean wind speed"""
    torch = _t()
    o = env.obs()
    env.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev))
    o = env.obs()
    U = env.w.U.clone()
    n_steps = int(seconds / (DT * SUB))
    err = torch.zeros(env.n, device=env.dev)
    in05 = torch.zeros(env.n, device=env.dev)
    in1 = torch.zeros(env.n, device=env.dev)
    lost = torch.zeros(env.n, dtype=torch.bool, device=env.dev)
    alive = torch.ones(env.n, dtype=torch.bool, device=env.dev)
    T_ep, env.T_ep = env.T_ep, 1e9
    with torch.no_grad():
        for _ in range(n_steps):
            o, r, done, to, info = env.step(act_fn(o))
            e = info["err"]
            err += torch.where(alive, e, torch.zeros_like(e))
            in05 += (alive & (e < 0.5)).float()
            in1 += (alive & (e < 1.0)).float()
            lost |= alive & info["lost"]
            alive &= ~info["lost"]
    env.T_ep = T_ep
    rows = []
    for lo in range(0, 16, 2):
        m = (U >= lo) & (U < lo + 2)
        if int(m.sum()) == 0:
            continue
        rows.append({"wind_mps": lo + 1, "drones": int(m.sum()), "mean_error_m": round(float((err[m] / n_steps).mean()), 3),
                     "time_within_0_5m": round(float((in05[m] / n_steps).mean()), 3), "time_within_1m": round(float((in1[m] / n_steps).mean()), 3),
                     "lost": round(float(lost[m].float().mean()), 3)})
    return rows
'''

_SRC['part_vision'] = r'''# ── learning to see the defects: rendered inspection photos with exact labels, then a YOLO detector ──────────────
import math
import os

CLASSES = ["crack", "rust", "erosion", "lightning"]


def gl_setup():
    """MuJoCo's offscreen drawing: EGL on a Linux worker without a screen (Windows and macOS need nothing)"""
    import sys
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")


def random_view(cam_rng, defects, part_weights=None):
    """where the camera is and what it looks at: mostly at a defect (from the side it faces), else anywhere"""
    import numpy as np
    G = __import__("part_geom")
    rng = cam_rng
    if defects and rng.random() < 0.65:
        d = defects[int(rng.integers(len(defects)))]
        c = np.array(d["centre"]) + rng.normal(0, 0.4, 3)
        n = np.array(d["normal"])
        part = d["part"]
    else:
        part = str(rng.choice(G.PARTS, p=[0.4, 0.2, 0.2, 0.2]))
        u, v = rng.random(), rng.uniform(0.04, 0.98)
        p, nn = G.surface(part, np.array([u]), np.array([v]))
        c, n = p[0], nn[0]
    # stand off along the surface normal, tilted up to 40 degrees, never inside the tower or below 3 m
    tilt = rng.normal(0, 0.35, 3)
    dirn = n + tilt
    dirn /= np.linalg.norm(dirn)
    dist = rng.uniform(5.0, 16.0)
    pos = c + dirn * dist
    pos[2] = max(pos[2], 3.0)
    r = math.hypot(pos[0], pos[1])
    if r < G.tower_r(pos[2]) + 2.0 and pos[2] < G.TOWER_H + 2:
        pos[:2] *= (G.tower_r(pos[2]) + 2.0) / max(r, 1e-3)
    fov = __import__("part_mission").lens(dist, float(rng.uniform(2.5, 9.0)))[0]      # the zoom, as the inspection camera sets it
    look = c - pos + rng.normal(0, 0.15 * dist * math.tan(math.radians(fov) / 2), 3)
    up = np.array([0, 0, 1.0]) + rng.normal(0, 0.06, 3)
    return pos, look, up, fov, part


def make_dataset(out, images=2400, turbines=16, seed=1, w=1280, h=720, log=print, progress=None, on_sample=None, val_share=0.15, terrain=None):
    """renders the photos and their YOLO labels into out/{images,labels}/{train,val}; returns counts"""
    import json
    import numpy as np
    from PIL import Image
    G = __import__("part_geom")
    Rn = __import__("part_render")
    gl_setup()
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    rng = np.random.default_rng(seed)
    per = max(1, images // turbines)
    n_val_t = max(1, int(round(turbines * val_share)))
    counts = {"train": 0, "val": 0, "boxes": {k: 0 for k in CLASSES}, "empty": 0}
    k = 0
    for t in range(turbines):
        split = "val" if t >= turbines - n_val_t else "train"
        tseed = int(seed * 1000 + t)
        tex, defects = G.make_turbine(tseed)
        sun_el = math.radians(rng.uniform(15, 70)); sun_az = rng.uniform(0, 2 * math.pi)
        sun = (math.cos(sun_el) * math.cos(sun_az), math.cos(sun_el) * math.sin(sun_az), math.sin(sun_el))
        cam = Rn.Camera(os.path.join(out, "_scene"), tex, seed=tseed, w=w, h=h, sun=sun, terrain=terrain)
        haze = float(rng.uniform(600, 5000))
        log("Turbine %d of %d (%s): %d defects, sun %.0f degrees up, haze %.0f m" % (t + 1, turbines, split, len(defects), math.degrees(sun_el), haze))
        for i in range(per):
            pos, look, up, fov, part = random_view(rng, defects)
            cam.spin(float(rng.uniform(0, 100)))
            cam.place(pos, look, up, fov)
            img = cam.raw()
            dep = cam.raw(True)
            blur = float(rng.choice([0, 0, rng.uniform(1, 7)]))
            out_img, jpg = Rn.camera_effects(img, rng, blur_px=blur, blur_dir=rng.uniform(0, math.pi), iso=int(rng.choice([100, 200, 400, 800])),
                                             depth=dep, haze_m=haze)
            boxes = Rn.labels(cam, defects, dep)
            name = "t%02d_%04d" % (t, i)
            with open(os.path.join(out, "images", split, name + ".jpg"), "wb") as f:
                f.write(jpg)
            lines = []
            for kind, x0, y0, x1, y1, did, share in boxes:
                lines.append("%d %.6f %.6f %.6f %.6f" % (CLASSES.index(kind), (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
                counts["boxes"][kind] += 1
            if not lines:
                counts["empty"] += 1
            with open(os.path.join(out, "labels", split, name + ".txt"), "w") as f:
                f.write("\n".join(lines))
            counts[split] += 1
            k += 1
            if progress:
                progress(k, images, split)
            if on_sample and i % max(1, per // 6) == 0:
                on_sample(out_img, boxes, name)
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n%s" % (out.replace("\\", "/"), "".join("  %d: %s\n" % (i, c) for i, c in enumerate(CLASSES))))
    with open(os.path.join(out, "counts.json"), "w") as f:
        json.dump(counts, f, indent=1)
    return counts


def draw_boxes(img, boxes, pred=False):
    """the boxes on a photo: the true ones thin and dashed-coloured, the detector's thick with their score"""
    from PIL import Image, ImageDraw
    col = {"crack": (255, 64, 64), "rust": (255, 150, 30), "erosion": (60, 190, 255), "lightning": (200, 90, 255)}
    im = Image.fromarray(img) if not isinstance(img, Image.Image) else img
    dr = ImageDraw.Draw(im)
    for b in boxes:
        kind, x0, y0, x1, y1 = b[:5]
        tag = b[5] if len(b) > 5 else ""
        c = col.get(kind, (255, 255, 255))
        dr.rectangle([x0, y0, x1, y1], outline=c, width=4 if pred else 2)
        label = ("%s %.0f%%" % (kind, 100 * tag) if pred and isinstance(tag, float) else "%s %s" % (kind, tag)).strip()
        tw = 7 * len(label) + 8
        dr.rectangle([x0, max(0, y0 - 18), x0 + tw, max(18, y0)], fill=c)
        dr.text((x0 + 4, max(0, y0 - 17)), label, fill=(10, 10, 10))
    return im


def train_detector(data_yaml, out, epochs=60, imgsz=960, model="yolo11s.pt", device=None, log=print, on_epoch=None, stop=None):
    """fine-tunes a small YOLO on the rendered photos; returns the path of the best weights and the last metrics"""
    from ultralytics import YOLO
    m = YOLO(model)
    state = {"epoch": 0}

    def ep_end(trainer):
        state["epoch"] += 1
        mt = {k.split("/")[-1].replace("(B)", ""): float(v) for k, v in (trainer.metrics or {}).items()}
        if on_epoch:
            on_epoch(state["epoch"], epochs, mt, trainer)
        if stop and stop():
            trainer.stop = True

    m.add_callback("on_fit_epoch_end", ep_end)
    r = m.train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=-1, device=device, project=out, name="detector", exist_ok=True,
                verbose=False, plots=False, mosaic=1.0, degrees=0.0, fliplr=0.5, hsv_v=0.3, close_mosaic=10, patience=25, workers=2)
    best = os.path.join(out, "detector", "weights", "best.pt")
    return best, (getattr(r, "results_dict", {}) or {})


def detect(model, img, conf=0.3, imgsz=960):
    """the detector on one photo: [(kind, x0, y0, x1, y1, score)]"""
    res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    out = []
    for b in res.boxes:
        x0, y0, x1, y1 = [float(v) for v in b.xyxy[0]]
        out.append((CLASSES[int(b.cls[0])], x0, y0, x1, y1, float(b.conf[0])))
    return out


def iou(a, b):
    x0, y0 = max(a[1], b[1]), max(a[2], b[2])
    x1, y1 = min(a[3], b[3]), min(a[4], b[4])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / ua if ua > 0 else 0.0
'''

_SRC['part_models'] = r'''# ── the 3D view's models: the turbine (same meshes and textures as the camera's), the drone ──────────────────────
import math


def _yup(P):
    """z-up metres to glTF's y-up"""
    import numpy as np
    P = np.asarray(P, float)
    return np.stack([P[:, 0], P[:, 2], -P[:, 1]], -1)


def _textured(P, uv, F, img, rough=0.55, metal=0.0, max_side=None, quality=88):
    import io
    import numpy as np
    import trimesh
    from PIL import Image
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8"))
    if max_side and max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((max(1, int(im.size[0] * k)), max(1, int(im.size[1] * k))), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=quality); buf.seek(0)
    im = Image.open(buf)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=im, roughnessFactor=rough, metallicFactor=metal)
    vis = trimesh.visual.TextureVisuals(uv=np.asarray(uv), material=mat)
    return trimesh.Trimesh(vertices=_yup(P), faces=np.asarray(F), visual=vis, process=False)


def _plain(P, F, rgb, rough=0.5, metal=0.0, alpha=1.0):
    import numpy as np
    import trimesh
    mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[*rgb, alpha], roughnessFactor=rough, metallicFactor=metal,
                                              alphaMode="BLEND" if alpha < 1 else None)
    m = trimesh.Trimesh(vertices=_yup(P), faces=np.asarray(F), process=False)
    m.visual = trimesh.visual.TextureVisuals(material=mat)
    return m


def turbine_glb(path, tex):
    """the turbine with its painted textures (one seed: the defects the mission will find)"""
    import numpy as np
    import trimesh
    G = __import__("part_geom")
    sc = trimesh.Scene()
    P, uv, F = G.tower_mesh(); sc.add_geometry(_textured(P, uv, F, tex["tower"], 0.5, 0.15, 4096), node_name="tower")
    for k, name in enumerate(("blade_A", "blade_B", "blade_C")):
        P, uv, F = G.blade_mesh(k); sc.add_geometry(_textured(P, uv, F, tex[name], 0.42, 0.0, 4096), node_name=name)
    paint = (0.80, 0.82, 0.81)
    P, uv, F = G.nacelle_mesh(); sc.add_geometry(_plain(P, F, paint, 0.45), node_name="nacelle")
    P, uv, F = G.spinner_mesh(); sc.add_geometry(_plain(P, F, paint, 0.40), node_name="spinner")
    P, uv, F = G.foundation_mesh(); sc.add_geometry(_plain(P, F, (0.62, 0.61, 0.58), 0.9, 0.0), node_name="plinth")
    sc.export(path)
    return path


def drone_glb(path):
    """an inspection quadcopter (about 0.9 m between motors, an M300-class airframe) with its gimbal camera under the nose:
    x forward, z up; the propellers' discs are see-through, as when they spin"""
    import numpy as np
    import trimesh

    def mat(rgb, rough=0.5, metal=0.0, alpha=1.0, emissive=None):
        m = trimesh.visual.material.PBRMaterial(baseColorFactor=[*rgb, alpha], roughnessFactor=rough, metallicFactor=metal,
                                                alphaMode="BLEND" if alpha < 1 else None, emissiveFactor=emissive)
        return trimesh.visual.TextureVisuals(material=m)

    sc = trimesh.Scene()

    def add(m, v, name):
        m.vertices = _yup(m.vertices)
        m.visual = v
        sc.add_geometry(m, node_name=name)

    body = trimesh.creation.box([0.36, 0.26, 0.14]); body.apply_translation([0, 0, 0.0])
    add(body, mat((0.13, 0.14, 0.15), 0.6), "body")
    top = trimesh.creation.box([0.30, 0.20, 0.04]); top.apply_translation([0.0, 0, 0.09])
    add(top, mat((0.20, 0.21, 0.22), 0.5), "cover")
    batt = trimesh.creation.box([0.20, 0.17, 0.09]); batt.apply_translation([-0.04, 0, 0.155])
    add(batt, mat((0.08, 0.08, 0.09), 0.4), "battery")
    for k in range(4):
        a = math.radians(45 + 90 * k)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        arm = trimesh.creation.cylinder(0.018, 0.44, sections=16)
        R = trimesh.geometry.align_vectors([0, 0, 1], d)
        arm.apply_transform(R); arm.apply_translation(d * 0.24)
        add(arm, mat((0.06, 0.06, 0.07), 0.35, 0.2), "arm_%d" % k)
        mot = trimesh.creation.cylinder(0.042, 0.06, sections=24); mot.apply_translation(d * 0.45 + [0, 0, 0.04])
        add(mot, mat((0.12, 0.12, 0.13), 0.3, 0.6), "motor_%d" % k)
        disc = trimesh.creation.cylinder(0.27, 0.004, sections=48); disc.apply_translation(d * 0.45 + [0, 0, 0.08])
        add(disc, mat((0.15, 0.15, 0.16), 0.3, 0.0, 0.18), "prop_disc_%d" % k)
        for s in (0, 1):
            blade = trimesh.creation.box([0.52, 0.035, 0.006])
            blade.apply_transform(trimesh.transformations.rotation_matrix(a + s * math.pi / 2 + 0.3, [0, 0, 1]))
            blade.apply_translation(d * 0.45 + [0, 0, 0.08])
            add(blade, mat((0.05, 0.05, 0.05), 0.4), "prop_%d_%d" % (k, s))
        led = trimesh.creation.icosphere(1, 0.015); led.apply_translation(d * 0.45 + [0, 0, 0.0])
        add(led, mat((1, 0.1, 0.1) if k in (1, 2) else (0.1, 1, 0.2), 0.3, 0, 1.0, (1, 0.1, 0.1) if k in (1, 2) else (0.1, 1, 0.2)), "nav_light_%d" % k)
    for s in (-1, 1):                         # the landing gear: two legs and skids
        for x in (-0.1, 0.1):
            leg = trimesh.creation.cylinder(0.012, 0.26, sections=10)
            leg.apply_transform(trimesh.transformations.rotation_matrix(s * 0.35, [1, 0, 0]))
            leg.apply_translation([x, s * 0.1, -0.17])
            add(leg, mat((0.07, 0.07, 0.08), 0.4), "leg")
        skid = trimesh.creation.cylinder(0.012, 0.42, sections=10)
        skid.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        skid.apply_translation([0, s * 0.145, -0.29])
        add(skid, mat((0.07, 0.07, 0.08), 0.4), "skid")
    for y in (-0.06, 0.06):                   # the RTK antennas
        ant = trimesh.creation.cylinder(0.008, 0.12, sections=8); ant.apply_translation([-0.12, y, 0.24])
        add(ant, mat((0.85, 0.85, 0.85), 0.5), "antenna")
        cap = trimesh.creation.cylinder(0.025, 0.012, sections=16); cap.apply_translation([-0.12, y, 0.305])
        add(cap, mat((0.9, 0.9, 0.9), 0.5), "antenna_cap")
    # the gimbal and its camera (a zoom camera with a wide lens beside it)
    mount = trimesh.creation.cylinder(0.03, 0.06, sections=16); mount.apply_translation([0.17, 0, -0.10])
    add(mount, mat((0.1, 0.1, 0.1), 0.5), "gimbal_mount")
    cam = trimesh.creation.box([0.13, 0.15, 0.11]); cam.apply_translation([0.19, 0, -0.18])
    add(cam, mat((0.09, 0.09, 0.10), 0.45, 0.2), "camera")
    for y, r in ((0.035, 0.035), (-0.04, 0.02)):
        lens = trimesh.creation.cylinder(r, 0.03, sections=24)
        lens.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        lens.apply_translation([0.265, y, -0.18])
        add(lens, mat((0.02, 0.03, 0.05), 0.08, 0.5), "lens")
    sc.export(path)
    return path
'''

_SRC['part_mission'] = r'''# ── the inspection: a flight plan round the tower, the nacelle and the three blades, flown with the hold policy ──
import math

STANDOFF = 8.0           # metres from the surface the camera looks at
SAFE_X = -22.0           # the clear plane upwind of the rotor, for the transfers
PASS_V, MOVE_V = 2.0, 3.5
R_COLLIDE = 0.8                   # the drone's reach from its centre (arms and rotor tips), less a little: closer is a hit
LAUNCH_XY = (4.6, 2.9)            # where the drone stands to take off: on the pad by the tower, beside the door stairs
                                  # (main.scene.json shows the drone there until the flight's first data)


def _pts(a, b, step=0.5):
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    return [a + (b - a) * t for t in np.linspace(0, 1, n)]


def _surfaces(ground=None):
    """a k-d tree of points on every surface of the turbine and the ground near it (for the clearance of the transfers)"""
    import numpy as np
    from scipy.spatial import cKDTree
    G = __import__("part_geom")
    S = []
    for part in G.PARTS:
        U, V = np.meshgrid(np.linspace(0, 1, 48), np.linspace(0, 1, 300))
        S.append(G.surface(part, U.ravel(), V.ravel())[0])
    if getattr(G, "ASSET", None):                       # the real nacelle and hub
        O = G.ASSET["tris"].get("other")
        if O is not None:
            S.append(O["T"].reshape(-1, 3)[::3])
            S.append(O["T"].mean(1))
        S.append(G.foundation_mesh()[0])
    else:
        for f in (G.nacelle_mesh, G.spinner_mesh, G.foundation_mesh):
            S.append(f()[0])
    # the other hill's turbine: its tower, and the whole disc its blades sweep
    Si = __import__("part_site")
    tx, ty, tz = Si.TURBINE2
    zz = np.arange(0, 75, 1.0)
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    S.append(np.stack([tx + 1.4 * np.cos(a)[None, :].repeat(len(zz), 0).ravel(), ty + 1.4 * np.sin(a)[None, :].repeat(len(zz), 0).ravel(),
                       tz + zz[:, None].repeat(len(a), 1).ravel()], -1))
    rr, aa = np.meshgrid(np.arange(0, 35, 1.0), np.linspace(0, 2 * math.pi, 90, endpoint=False))
    hub = np.array([tx - 4.0, ty, tz + 75.3])                    # its rotor upwind of its tower, as the first one's
    S.append(np.stack([np.full(rr.size, hub[0]), hub[1] + (rr * np.cos(aa)).ravel(), hub[2] + (rr * np.sin(aa)).ravel()], -1))
    if ground is not None:
        S.append(ground.points())
    return cKDTree(np.concatenate(S))


def plan(parts=("tower", "nacelle", "blades"), ground=None, rng=None):
    """the flight plan: [{p, look, part, pass, v, fov}] every 0.5 m (look: the point the camera aims at, None on transfers).
    With rng, every flight is different: where the drone takes off (somewhere round the hill), which side of the tower
    it starts on and which way it goes round, up or down first, the order of the blades and of each blade's passes."""
    import numpy as np
    G = __import__("part_geom")
    rng = rng if rng is not None else np.random.default_rng(0)
    W = []
    tip = G.TIP_R
    safe_x = G.HUB[0] - 0.3 * tip - 2.0          # the clear plane upwind of the rotor
    NAC = getattr(G, "NACELLE", None) or {"x0": -4.0 * G.K, "x1": 9.4 * G.K, "z1": G.HUB[2] + 2.0 * G.K}
    down_x = NAC["x1"] + 5.0                    # and behind the nacelle

    def leg(points, looks, part, name, v, fov=40.0):
        for p, l in zip(points, looks):
            W.append({"p": np.asarray(p, float), "look": None if l is None else np.asarray(l, float), "part": part, "pass": name, "v": v, "fov": fov})

    tree = _surfaces(ground)

    def safe_pass(P, L, part, name, v, fov=40.0, via_safe=True):
        """a pass, kept 4 m from everything: points too close (a crane hanging from the nacelle, another blade, the
        tower) back off along the line from the surface they look at, up to 6 m more; the rest are left out, and
        the drone goes round them between the pieces of the pass"""
        P = [np.asarray(p, float) for p in P]
        # the camera looks straight ahead, level (it is fixed to the drone, steadied only against the drone's lean): so
        # the drone flies level with the point it photographs, at the same distance, off to the side of it
        for n, (p, l) in enumerate(zip(P, L)):
            l = np.asarray(l, float); dv = p - l; dist = float(np.linalg.norm(dv)); vh = np.array([dv[0], dv[1], 0.0]); nh = float(np.linalg.norm(vh))
            if nh > 0.2 * dist:
                P[n] = l + vh / nh * dist
            else:                                          # straight above or below (the nacelle's top): to its side instead,
                side = 1.0 if l[1] >= 0 else -1.0          # square to the rotor's axis (x), never along it into the rotor
                P[n] = l + np.array([0.0, side, 0.0]) * dist
        outs, push = [], []
        for p, l in zip(P, L):
            out = p - np.asarray(l, float); out /= max(np.linalg.norm(out), 1e-6)
            k = 0
            while k < 12 and float(tree.query(p + out * 0.5 * k)[0]) < 4.0:
                k += 1
            outs.append(out); push.append(0.5 * k)
        # the back-offs eased along the pass (no steps in the path): the largest nearby, then averaged
        push = np.array(push)
        if push.any():
            n = len(push)
            wide = np.array([push[max(0, i - 10):i + 11].max() for i in range(n)])
            ker = np.ones(21) / 21
            push = np.maximum(push, np.convolve(np.pad(wide, 10, mode="edge"), ker, mode="valid"))
        keep = []
        for i in range(len(P)):
            q = P[i] + outs[i] * push[i]
            keep.append(float(tree.query(q)[0]) >= 3.6 and push[i] <= 6.01)
            P[i] = q
        runs, cur = [], []
        for i, ok in enumerate(keep):
            if ok:
                cur.append(i)
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        for r in runs:
            if len(r) < 4:
                continue
            transfer(P[r[0]], via_safe=via_safe)
            leg([P[i] for i in r], [L[i] for i in r], part, name, v, fov)

    def gz(x, y):
        return float(ground.z(np.array([x]), np.array([y]))[0]) if ground is not None else -0.3

    def transfer(to, via_safe=True):
        """to the next pass by the shortest of a few paths that keeps 4 m from every surface and the ground: straight,
        through the clear plane upwind, or across the rotor plane through one of the gaps between the blades"""
        if not W:
            return
        a, b = W[-1]["p"], np.asarray(to, float)
        lo = 10.0
        cands = [[a, b]]
        sa, sb = np.array([safe_x, a[1], max(a[2], lo)]), np.array([safe_x, b[1], max(b[2], lo)])
        cands.append([a, sa, sb, b])
        r_gap = 0.36 * tip
        for g in (-30.0, 90.0, 210.0):
            gy, gzz = G.HUB[1] + r_gap * math.cos(math.radians(g)), G.HUB[2] + r_gap * math.sin(math.radians(g))
            up, dn = np.array([safe_x, gy, gzz]), np.array([down_x, gy, gzz])
            cands += [[a, sa, up, dn, b], [a, dn, up, sb, b], [a, up, dn, b], [a, dn, up, b], [a, sa, up, dn, np.array([down_x, b[1], b[2]]), b]]
        best, best_key = None, None
        for c in cands:
            pts = []
            for x, y in zip(c[:-1], c[1:]):
                pts += _pts(x, y)[1:]
            P = np.array(pts)
            clear = float(tree.query(P)[0].min())
            length = sum(float(np.linalg.norm(y - x)) for x, y in zip(c[:-1], c[1:]))
            key = (0, length) if clear >= 4.0 else (1, -clear)
            if best_key is None or key < best_key:
                best, best_key = pts, key
        leg(best, [None] * len(best), "transfer", "transfer", MOVE_V)

    # take-off: from the level ground at the tower's foot, as a crew would set up beside the tower: 10-13 m from its
    # axis, wherever round it is clearest of the door's stairs and the tower itself (and flattest)
    from scipy.spatial import cKDTree
    D = tree.data
    near = D[(np.hypot(D[:, 0], D[:, 1]) < 22) & (D[:, 2] < 8)]
    near = near[np.array([p[2] > gz(p[0], p[1]) + 0.3 for p in near], bool)] if len(near) else near
    stuff = cKDTree(near[:, :2]) if len(near) else None   # the tower's foot, its stairs (seen from above)
    best_l, best_s = None, None
    for k in range(24):
        az = 2 * math.pi * k / 24 + rng.uniform(-0.05, 0.05)
        for rr in (10.5, 12.0, 13.5):
            lx, ly = rr * math.cos(az), rr * math.sin(az)
            z0 = gz(lx, ly)
            slope = max(abs(gz(lx + 1.5, ly) - gz(lx - 1.5, ly)), abs(gz(lx, ly + 1.5) - gz(lx, ly - 1.5))) / 3.0
            clear = float(stuff.query([lx, ly])[0]) if stuff is not None else 8.0
            score = min(clear, 8.0) - 25.0 * slope + rng.uniform(0, 0.3)
            if best_s is None or score > best_s:
                best_s, best_l = score, (lx, ly)
    lx, ly = LAUNCH_XY if LAUNCH_XY is not None else best_l   # the crew's spot: always the same, so the views can
    launch = np.array([lx, ly, gz(lx, ly) + 0.4])             # show the drone there before the run sends anything
    climb = launch + np.array([0, 0, 12.0])
    leg(_pts(launch, climb), [None] * 999, "transfer", "Taking off", 1.5)

    jobs = []
    if "tower" in parts:
        a0 = rng.uniform(0, 2 * math.pi)
        turn = rng.choice([-1, 1])
        up_first = rng.random() < 0.5
        for i in range(4):
            jobs.append(("tower", i, a0 + turn * i * math.pi / 2, (i % 2 == 0) == up_first))
    blade_jobs = []
    if "blades" in parts:
        for k in rng.permutation(3):
            order = list(range(4))
            if rng.random() < 0.5:
                order = order[::-1]
            first_out = rng.random() < 0.5
            for n, j in enumerate(order):
                blade_jobs.append(("blade", int(k), j, (n % 2 == 0) == first_out))
    nac = [("nacelle",)] if "nacelle" in parts else []
    # the nacelle between the tower and the blades, or first or last, by chance
    if nac and rng.random() < 0.5:
        jobs = jobs + nac + blade_jobs
    elif nac and rng.random() < 0.5:
        jobs = nac + jobs + blade_jobs
    else:
        jobs = jobs + blade_jobs + nac
    side = 0
    for job in jobs:
        if job[0] == "tower":
            _, i, ang, upward = job
            side += 1
            zs = np.arange(3.0, G.TOWER_H - 2.99, 0.5)
            if not upward:
                zs = zs[::-1]
            P = [[(G.tower_r(z) + STANDOFF) * math.cos(ang), (G.tower_r(z) + STANDOFF) * math.sin(ang), z] for z in zs]
            L = [[G.tower_r(z) * math.cos(ang), G.tower_r(z) * math.sin(ang), z] for z in zs]
            last = W[-1]["p"]
            near_tower = abs(math.hypot(last[0], last[1]) - (G.tower_r(last[2]) + STANDOFF)) < 1.0 and last[2] < G.TOWER_H
            if near_tower:   # round the tower at the same height, at the same distance, then along it to the start
                z = last[2]
                b0 = math.atan2(last[1], last[0])
                da = math.atan2(math.sin(ang - b0), math.cos(ang - b0))
                arc = [b0 + da * t for t in np.linspace(0, 1, 40)]
                pts = [[(G.tower_r(z) + STANDOFF) * math.cos(b), (G.tower_r(z) + STANDOFF) * math.sin(b), z] for b in arc]
                leg(pts, [None] * len(pts), "transfer", "transfer", MOVE_V)
                leg(_pts(W[-1]["p"], P[0])[1:], [None] * 999, "transfer", "transfer", MOVE_V)
            safe_pass(P, L, "tower", "Tower, side %d of 4" % side, PASS_V)
        elif job[0] == "nacelle":
            top = NAC["z1"]
            h = 6.0
            xs = np.arange(NAC["x1"] + 1.5, max(NAC["x0"], G.HUB[0]) + 0.5, -0.5)
            if rng.random() < 0.5:
                xs = xs[::-1]
            O = (getattr(G, "ASSET", None) or {}).get("tris", {}).get("other")
            if O is not None:                    # the real roof under each point: the highest surface along the middle
                Q = O["T"].reshape(-1, 3)
                Q = Q[np.abs(Q[:, 1] - G.HUB[1]) < 0.8]
                tops = []
                for x in xs:
                    z = Q[np.abs(Q[:, 0] - x) < 0.4, 2]
                    tops.append(float(z.max()) if len(z) else None)
                keep = [i for i, z in enumerate(tops) if z is not None and z > G.TOWER_H - 1.0]
                xs = xs[keep]
                roof = np.array([tops[i] for i in keep])
            else:
                roof = np.full(len(xs), top - 0.2)
            L = [[x, G.HUB[1], z] for x, z in zip(xs, roof)]
            P = [[x, G.HUB[1], float(roof.max()) + h] for x in xs]          # level, 6 m over the highest point
            safe_pass(P, L, "nacelle", "Nacelle, from the side", PASS_V, via_safe=False)   # (the level camera: from beside it, at its roof)
        else:
            _, k, j, outward = job
            name = "blade_" + G.BLADES[k]
            d, x, lead = G.blade_frame(k)
            passes = [
                ("Blade %s, upwind face" % G.BLADES[k], -x, 0.04, 0.985, 0.75),
                ("Blade %s, leading edge" % G.BLADES[k], lead, 0.17, 0.985, 0.5),
                ("Blade %s, suction side (from the leading side)" % G.BLADES[k], (x + lead) / math.sqrt(2), 0.04, 0.985, 0.25),
                ("Blade %s, trailing edge" % G.BLADES[k], -lead, 0.17, 0.985, 0.0),
            ]
            pname, off, s0, s1, u_look = passes[j]
            ss = np.arange(s0, s1, 0.5 / G.BLADE_L)
            if not outward:
                ss = ss[::-1]
            look = [G.blade_point(k, np.array(u_look), np.array(s)) for s in ss]
            P = [np.asarray(l) + off * STANDOFF for l in look]
            safe_pass(P, look, name, pname, PASS_V, fov=24.0 if "edge" in pname else 40.0)
    # home: back over the launch point, then down
    transfer(climb, via_safe=False)
    leg(_pts(climb, launch)[1:], [None] * 999, "transfer", "Landing", 1.2)

    def home_from(p):
        """the way home from p (the battery at its reserve, or the pilot calling the flight off): by the same safe
        transfers back over the launch point, then straight down onto it"""
        saved = W[:]
        del W[:]
        W.append({"p": np.asarray(p, float), "look": None, "part": "transfer", "pass": "Returning home", "v": MOVE_V, "fov": 40.0})
        transfer(climb, via_safe=False)
        for w in W:
            w["pass"] = "Returning home"
        leg(_pts(climb, launch)[1:], [None] * 999, "transfer", "Landing", 1.2)
        H = W[:]
        W[:] = saved
        return H
    HOME[0] = home_from
    return W


HOME = [None]


# ── the camera's zoom: it keeps the detail on the surface it looks at, whatever the distance the wind leaves it at ──
# The Zenmuse XT2's visual camera: a fixed 8 mm lens on a 4000 x 3000 sensor (57.1 x 42.4 degrees), recording 16:9
# (the sensor's middle 4000 x 2250: 34.1 degrees high), with a digital zoom up to 8x. Zooming crops the sensor: past
# about 3x the crop has fewer rows than the picture, so it is enlarged and the detail stops improving.
SENSOR_ROWS = 2250
LENS_FOV_WIDE = 2 * math.degrees(math.atan(math.tan(math.radians(42.44 / 2)) * 2250 / 3000))
ZOOM_MAX = 8.0
LENS_FOV_TELE = 2 * math.degrees(math.atan(math.tan(math.radians(LENS_FOV_WIDE / 2)) / ZOOM_MAX))


def sensor_mm(dist):
    """the finest detail the sensor itself resolves at dist metres (mm per pixel, at 1x: one sensor row per pixel)"""
    return 2 * dist * math.tan(math.radians(LENS_FOV_WIDE / 2)) / SENSOR_ROWS * 1000.0


def lens(dist, detail_mm=4.0, h_px=720):
    """the zoom for a surface at dist metres to be photographed at detail_mm per pixel: (fov in degrees, zoom x, the
    detail it really gets in mm per pixel: coarser when the zoom is at its end, or past what the sensor resolves)"""
    fov = 2 * math.degrees(math.atan(detail_mm / 1000.0 * h_px / (2 * max(dist, 0.1))))
    fov = min(LENS_FOV_WIDE, max(LENS_FOV_TELE, fov))
    t = math.tan(math.radians(fov / 2))
    return fov, math.tan(math.radians(LENS_FOV_WIDE / 2)) / t, max(2 * dist * t / h_px * 1000.0, sensor_mm(dist))


def soft_px(zoom, h_px=720):
    """the softness of a digital zoom past the sensor's rows (Gaussian sigma, in pixels of the picture)"""
    k = h_px * zoom / SENSOR_ROWS
    return 0.5 * math.sqrt(max(0.0, k * k - 1.0))


def shake_px(fov, wind_mps, err_m, h_px=720):
    """the blur from the drone shaking during the exposure (the gimbal takes out most of it, not all): an angle that
    grows with the wind and with how hard the drone is working to hold its place, times the lens's focal length in
    pixels, so the more zoom, the more blur"""
    jitter = 0.0002 + 0.00006 * wind_mps + 0.0004 * min(err_m, 2.0)
    return jitter * (h_px / 2) / math.tan(math.radians(fov / 2))


def plan_length(W):
    import numpy as np
    return float(sum(np.linalg.norm(b["p"] - a["p"]) for a, b in zip(W[:-1], W[1:])))


def plan_time(W):
    import numpy as np
    return float(sum(np.linalg.norm(b["p"] - a["p"]) / b["v"] for a, b in zip(W[:-1], W[1:])))


def gimbal_pose(drone_pos, look, yaw):
    """the camera's world rotation (columns: forward, left, up) aiming at look; level, ahead, on transfers"""
    import numpy as np
    cpos = np.asarray(drone_pos, float) + np.array([0.125 * math.cos(yaw), 0.125 * math.sin(yaw), -0.26])   # the XT2 under the body
    f = (np.asarray(look) - cpos) if look is not None else np.array([math.cos(yaw), math.sin(yaw), -0.15])
    f = f / np.linalg.norm(f)
    up = np.array([0, 0, 1.0])
    left = np.cross(up, f)
    if np.linalg.norm(left) < 1e-6:
        left = np.array([-math.sin(yaw), math.cos(yaw), 0])
    left /= np.linalg.norm(left)
    u = np.cross(f, left)
    return cpos, np.stack([f, left, u], 1)


def mat_quat(M):
    """a rotation matrix to a quaternion [x, y, z, w]"""
    m = M
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]


def quat_mat(q):
    """a quaternion [x, y, z, w] to a rotation matrix"""
    import numpy as np
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ── flying the plan ─────────────────────────────────────────────────────────────────────────────────────────────
def mission_env(seed, wind_mps):
    """one drone in the hold environment, its setpoint driven by the plan instead of reset at random"""
    F = __import__("part_flight")
    torch = F._t()

    G = __import__("part_geom")

    class MissionEnv(F.HoldEnv):
        def obs(self):
            o = super().obs()
            o[:, -1] = o[:, -1].clamp(-0.9, (G.TOWER_H - 53) / 50)      # the height cue as in training (5 m to the tower top)
            return o

        def step(self, a):
            sp = self.sp.clone()
            self.physics(a)                        # the rotors, gravity and the wind; the plan moves the setpoint
            self.sp = sp
            self.last = a.clamp(-1, 1)
            return self.obs()

    env = MissionEnv(1, "cpu", seed=seed, u_max=max(0.1, wind_mps))
    env.w.U[:] = float(wind_mps)
    return env


def fly(W, act_fn, wind_mps=9.0, seed=7, photo_every_m=2.5, on_tick=None, on_photo=None, stop=None, controls=None, rth=None, yaw0=None):
    """flies the plan: the setpoint walks along it (slowing when the drone falls behind), the drone follows with
    act_fn; on_tick(state) every control step, on_photo(state, pos, look, rot) every photo_every_m along a pass"""
    import numpy as np
    F = __import__("part_flight")
    torch = F._t()
    env = mission_env(seed, wind_mps)
    dtc = F.DT * F.SUB
    s, t, yaw_sp = 0.0, 0.0, None
    next_photo = 0.0
    # a flyable profile along the route, as a flight controller's mission planner would make it: the speed changes by
    # at most ACC_SP, and it slows down before every turn sharper than 20 degrees, so the drone never gets a step
    ACC_SP, V_TURN = 0.8, 0.4

    def setup(W):
        P = np.array([w["p"] for w in W])
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        S = np.concatenate([[0], np.cumsum(seg)])
        U = np.diff(P, axis=0) / np.maximum(seg, 1e-9)[:, None]
        cosang = (U[:-1] * U[1:]).sum(1)
        corner_S = S[1:-1][cosang < math.cos(math.radians(20))]
        next_look = [None] * len(W)                      # for each waypoint, the next point a pass will look at
        nxt = None
        for j in range(len(W) - 1, -1, -1):
            if W[j]["look"] is not None:
                nxt = W[j]["look"]
            next_look[j] = nxt if nxt is not None else (np.asarray(W[j]["p"]) + np.array([10.0, 0.0, -1.5]))
        return P, seg, S, corner_S, next_look
    P, seg, S, corner_S, next_look = setup(W)
    homing = False
    replan_out = [None]
    s0_frac = [1.0]
    v_now = 0.0
    d = env.d
    d.set_pose(0, torch.tensor(P[0], dtype=torch.float32), 0.0)
    st = {"err_max": 0.0, "err_sum": 0.0, "steps": 0, "photos": 0}
    # the turbines' surfaces, for collisions: the drone (its rotors' tips 0.85 m from its centre) touching any of them
    # breaks it, and the flight ends there
    ctree = _surfaces(None)
    gim = {"f": None}
    while s < S[-1] - 1e-6:
        if stop and stop():
            break
        if rth and not homing and HOME[0] is not None and t > 5.0:
            why = rth()
            if why:
                i0 = int(np.searchsorted(S, s, side="right") - 1)
                if W[min(i0 + 1, len(W) - 1)]["pass"] != "Landing":
                    homing = True
                    s0_frac[0] = s / max(S[-1], 1e-9)
                    sp0 = P[min(i0, len(W) - 2)] + (P[min(i0, len(W) - 2) + 1] - P[min(i0, len(W) - 2)]) * ((s - S[min(i0, len(W) - 2)]) / max(seg[min(i0, len(W) - 2)], 1e-9))
                    W = HOME[0](sp0)
                    for w in W:
                        if w["pass"] == "Returning home":
                            w["pass"] = "Returning home: " + why
                    P, seg, S, corner_S, next_look = setup(W)
                    s = 0.0
                    v_now = min(v_now, 0.6)
                    st["rth"] = why
                    replan_out[0] = [list(map(float, w["p"])) for w in W]
                    st["done"] = float(s0_frac[0])
        if controls:
            c = controls()
            if c.get("wind") is not None:
                env.w.U[:] = float(c["wind"])
        i = int(np.searchsorted(S, s, side="right") - 1)
        i = min(i, len(W) - 2)
        a_ = (s - S[i]) / max(seg[i], 1e-9)
        sp = P[i] + (P[i + 1] - P[i]) * a_
        wp = W[i + 1]
        err = float((d.pos[0] - torch.tensor(sp, dtype=torch.float32)).norm())
        v_want = wp["v"] * float(np.clip(1.0 - (err - 1.0) / 2.0, 0.0, 1.0))
        k = int(np.searchsorted(corner_S, s + 1e-6))
        if k < len(corner_S):                             # room to slow down for the next turn
            v_want = min(v_want, math.sqrt(V_TURN ** 2 + 2 * ACC_SP * max(0.0, corner_S[k] - s)))
        v_want = min(v_want, math.sqrt(2 * ACC_SP * max(0.0, S[-1] - s)) + 0.05)
        v_now += max(-ACC_SP * dtc, min(ACC_SP * dtc, v_want - v_now))
        v = max(0.0, v_now)
        dirv = (P[i + 1] - P[i]) / max(seg[i], 1e-9)
        look = wp["look"]
        # the heading: towards what the camera looks at, along the way on transfers (at most 35 degrees a second)
        # (the camera only looks ahead: between passes the drone already faces where the next one begins)
        tgt = look if look is not None else next_look[min(i + 1, len(W) - 1)]
        h = np.asarray(tgt) - sp
        want = math.atan2(h[1], h[0]) if np.hypot(h[0], h[1]) > 0.8 else (yaw_sp if yaw_sp is not None else 0.0)
        if yaw_sp is None:                                 # facing as it stood on the ground; it turns from there, at the
            yaw_sp = want if yaw0 is None else yaw0        # rate a heading can change, never in one jump
            d.set_pose(0, torch.tensor(P[0], dtype=torch.float32), yaw_sp)
        dy = math.atan2(math.sin(want - yaw_sp), math.cos(want - yaw_sp))
        if float(d.pos[0][2]) - float(P[0][2]) < 3.0 and t < 30.0:
            dy = 0.0
        yaw_sp += max(-math.radians(45) * dtc, min(math.radians(45) * dtc, dy))
        env.sp[0] = torch.tensor(sp, dtype=torch.float32)
        env.sp_v[0] = torch.tensor(dirv * v, dtype=torch.float32)
        env.sp_yaw[0] = yaw_sp
        with torch.no_grad():
            env.step(act_fn(env))
        s += v * dtc
        t += dtc
        hit_d, hit_i = ctree.query(d.pos[0].numpy().astype(float))
        if hit_d < R_COLLIDE:
            st["crash"] = {"t": t, "pos": d.pos[0].numpy().astype(float).tolist(), "vel": d.vel[0].numpy().astype(float).tolist(),
                           "quat": d.quat()[0].numpy().astype(float).tolist(), "surface": ctree.data[hit_i].tolist(), "pass": wp["pass"]}
            break
        e2 = float((d.pos[0] - env.sp[0]).norm())
        st["err_max"] = max(st["err_max"], e2); st["err_sum"] += e2; st["steps"] += 1
        pos = d.pos[0].numpy().astype(float)
        state = {"t": t, "s": s, "total": float(S[-1]), "pos": pos, "quat": d.quat()[0].numpy().astype(float).tolist(),
                 "yaw": float(d.yaw[0]), "err": e2, "thrust": d.T[0].numpy().astype(float).tolist(), "wind": env.wind_now[0].numpy().astype(float).tolist(),
                 "wind_speed": float(env.w.U[0]), "wind_force": d.Fd[0].numpy().astype(float).tolist() if hasattr(d, "Fd") else [0.0] * 3,
                 "wind_moment": d.Mw[0].numpy().astype(float).tolist() if hasattr(d, "Mw") else [0.0] * 3, "part": wp["part"], "pass": wp["pass"], "look": look, "i": i, "replan": replan_out[0]}
        replan_out[0] = None
        # the camera: fixed to the drone, looking straight ahead along its heading; the only active thing is the
        # zoom. Its mount steadies it passively against the drone's roll and pitch up to +-20 degrees (it stays level);
        # a lean beyond that tilts the picture by the excess, through the mount's dampers (0.15 s)
        yw = float(d.yaw[0])
        cpos, rot = gimbal_pose(pos, pos + np.array([10.0 * math.cos(yw), 10.0 * math.sin(yw), -0.26]), yw)
        qx, qy, qz, qw = state["quat"]
        roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        pitch_b = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
        lim = math.radians(20.0)
        er_t = math.copysign(max(0.0, abs(roll) - lim), roll)
        ep_t = math.copysign(max(0.0, abs(pitch_b) - lim), pitch_b)
        ex = gim.setdefault("ex", [0.0, 0.0])
        kf = 1.0 - math.exp(-dtc / 0.15)
        ex[0] += (er_t - ex[0]) * kf
        ex[1] += (ep_t - ex[1]) * kf
        er, ep = ex
        if abs(er) > 1e-6 or abs(ep) > 1e-6:
            cy, sy = math.cos(yw), math.sin(yw)
            Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
            cr, sr, cp_, sp_ = math.cos(er), math.sin(er), math.cos(ep), math.sin(ep)
            Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            Ry = np.array([[cp_, 0, sp_], [0, 1, 0], [-sp_, 0, cp_]])
            rot = Rz @ Ry @ Rx @ Rz.T @ rot
        state["gimbal_excess_deg"] = (math.degrees(er), math.degrees(ep))
        state["cam_pos"], state["cam_rot"] = cpos, rot
        if on_tick:
            on_tick(state)
        if look is not None and s >= next_photo:
            if on_photo:
                on_photo(state, cpos, look, rot)
            st["photos"] += 1
            next_photo = s + photo_every_m
        elif look is None:
            next_photo = min(next_photo, s)     # the first photo of the next pass comes straight away
    st["mean_err"] = st["err_sum"] / max(1, st["steps"])
    st["time"] = t
    return st
'''


def _install():
    for name in ['part_geom', 'part_turbine', 'part_site', 'part_render', 'part_flight', 'part_vision', 'part_models', 'part_mission']:
        if name in sys.modules and getattr(sys.modules[name], "_turbine", False):
            continue
        m = types.ModuleType(name)
        m.__file__ = name + ".py"
        m._turbine = True
        sys.modules[name] = m
        exec(compile(_SRC[name], name + ".py", "exec"), m.__dict__)


_install()

# ── the block: four modes ───────────────────────────────────────────────────────────────────────────────────────
import math
import os
import time
import json

MODES = ["Inspect the turbine", "Learn to hold station", "Learn to see defects", "Make the 3D models"]
SHOWPIECE = 2026            # the turbine of the 3D view and of the inspection (the detector never sees it in training)
KIND_COL = {"crack": "#ff4040", "rust": "#ff961e", "erosion": "#3cbeff", "lightning": "#c85aff"}


_T0 = [None]


def _clock():
    """seconds since the flight began (the clock the views play by); 0 before it"""
    return round(time.time() - _T0[0], 2) if _T0[0] else 0.0


def _num(ctx, k, d):
    try:
        return float(ctx.params.get(k, d))
    except (TypeError, ValueError):
        return float(d)


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _data_url(img, width=960, limit=56000):
    """a picture as a data URL small enough for one telemetry item (at most 60 kB)"""
    import base64, io
    from PIL import Image
    im = (img if isinstance(img, Image.Image) else Image.fromarray(img)).convert("RGB")
    for w, q in ((width, 80), (width, 70), (width, 60), (800, 60), (720, 55), (640, 50), (480, 45), (360, 40)):
        x = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) if im.width > w else im
        b = io.BytesIO()
        x.save(b, "JPEG", quality=q, optimize=True)
        url = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
        if len(url) < limit:
            return url
    return url


class Controls:
    """what the view's controls sent: wind, finish"""

    def __init__(self, ctx):
        self.ctx, self.wind, self.finish = ctx, None, False

    def __call__(self):
        try:
            msgs = self.ctx.messages("control")
        except Exception:
            msgs = []
        for m in msgs or []:
            d = m.get("data") if isinstance(m, dict) else None
            if not isinstance(d, dict):
                continue
            c, v = str(d.get("control", "")).strip().lower(), d.get("value")
            if c == "wind":
                try:
                    self.wind = max(0.0, min(16.0, float(v)))
                except (TypeError, ValueError):
                    pass
            elif c in ("finish", "finish now", "stop"):
                self.finish = True
        return {"wind": self.wind}


def load_site(ctx):
    """the terrain tiles wired to Terrain (terrain-near.glb, terrain-far.glb), and the ground under them"""
    Si = __import__("part_site")
    files = [f.path for f in ctx.inputs.get("terrain", []) if f.name.lower().endswith(".glb")]
    for f in ctx.inputs.get("terrain", []):              # the sky dome's cube faces travel with the site
        n = f.name.lower()
        if n.startswith("sky_") and n.endswith(".png"):
            Si.SKY[n[4:-4]] = f.path
    terrain = Si.load_terrain(files) if files else []
    if not terrain:
        ctx.log("No terrain wired in: the turbine stands on open grass")
    return terrain, Si.Ground(terrain)


SITE = [None]          # the day's turbine: where its rotor is parked (for the views)


def load_turbine(ctx):
    """the marketplace turbine wired to Turbine (wind_turbine*.xml with its meshes and textures): from now on part_geom
    is that turbine; without it, the parametric one"""
    files = [f.path for f in ctx.inputs.get("turbine", [])]
    xml = [p for p in files if os.path.basename(p).startswith("wind_turbine") and p.endswith(".xml")]
    if not xml:
        ctx.log("No turbine wired in: using the parametric turbine")
        return None
    t0 = time.time()
    A = __import__("part_turbine").use(os.path.dirname(xml[0]))
    G = __import__("part_geom")
    ctx.log("Turbine: %s, tower %.1f m (radius %.2f to %.2f m), hub at %.1f m, rotor %.1f m across; surfaces measured in %.0f s"
            % (os.path.basename(xml[0]), G.TOWER_H, G.TOWER_R0, G.TOWER_R1, G.HUB[2], 2 * G.TIP_R, time.time() - t0))
    return A


def run(ctx):
    V = __import__("part_vision")
    V.gl_setup()
    mode = str(ctx.params.get("mode", MODES[0]))
    if mode == "Make the 3D models":
        return make_models(ctx)
    load_turbine(ctx)
    if mode == "Learn to hold station":
        return learn_hold(ctx)
    if mode == "Learn to see defects":
        return learn_see(ctx)
    return inspect(ctx)


# ── 0 · the 3D models ────────────────────────────────────────────────────────────────────────────────────────────
def make_models(ctx):
    G = __import__("part_geom")
    Mo = __import__("part_models")
    ctx.progress(5, "Painting the turbine")
    tex, defects = G.make_turbine(SHOWPIECE, defects=None)      # clean: each inspection paints its own defects
    ctx.progress(55, "Writing turbine.glb")
    Mo.turbine_glb(ctx.output("models", "turbine.glb"), tex)
    Mo.drone_glb(ctx.output("models", "drone.glb"))
    sizes = {n: os.path.getsize(ctx.output("models", n)) for n in ("turbine.glb", "drone.glb")}
    ctx.log("turbine.glb %.1f MB (tower %.0f m, rotor %.0f m), drone.glb %.0f kB" % (sizes["turbine.glb"] / 1e6, G.TOWER_H, 2 * G.TIP_R, sizes["drone.glb"] / 1e3))
    ctx.progress(100, "Done")
    return {"tower_m": round(G.TOWER_H, 1), "rotor_m": round(2 * G.TIP_R, 1), "turbine_mb": round(sizes["turbine.glb"] / 1e6, 2)}


# ── 1 · holding station in the wind ──────────────────────────────────────────────────────────────────────────────
def load_policy(ctx):
    import torch
    F = __import__("part_flight")
    files = [f for f in ctx.inputs.get("policy", []) if f.name.endswith(".pt")]
    if not files:
        return None, None
    f = sorted(files, key=lambda f: f.name)[-1]
    ck = torch.load(f.path, map_location="cpu", weights_only=False)
    sd = ck.get("state", ck) if isinstance(ck, dict) else ck
    if not isinstance(ck, dict) or ck.get("obs") != F.OBS or ck.get("act") != F.ACT:
        ctx.log("%s was learned for another drone model (it does not command the six rotors): not used" % f.name)
        return None, None
    hidden = int(ck.get("hidden", 256))
    net = F.make_policy(hidden)
    net.load_state_dict(sd)
    net.eval()
    return net, f.name


def learn_hold(ctx):
    import torch
    F = __import__("part_flight")
    Mi = __import__("part_mission")
    dev = _device()
    n = int(_num(ctx, "drones", 0)) or (4096 if dev == "cuda" else 512)
    minutes = _num(ctx, "minutes", 20)
    seed = int(_num(ctx, "seed", 1))
    torch.manual_seed(seed)
    env = F.HoldEnv(n, dev, seed=seed, u_max=14.0)
    net, name = load_policy(ctx) if str(ctx.params.get("start", "Continue")) == "Continue" else (None, None)
    if net is None:
        net = F.make_policy()
        warm = 30
        ctx.log("Starting from nothing: %d drones at once on %s, %.0f minutes" % (n, dev, minutes))
    else:
        warm = 0
        ctx.log("Continuing from %s: %d drones at once on %s, %.0f minutes" % (name, n, dev, minutes))
    ctl = Controls(ctx)
    curve = open(ctx.output("curve", "training.csv"), "w", encoding="utf-8")
    curve.write("minutes,iteration,mean_error_m,lost_share\n")
    ctx.telemetry("event", {"t": _clock(), "text": "Learning to hold station: %d drones in gusts up to 14 m/s with sudden wind shifts" % n})

    def report(it, mins, st):
        err = sum(st["err"]) / max(1, len(st["err"]))
        lost = st["lost"] / max(1, st["ended"])
        curve.write("%.2f,%d,%.4f,%.4f\n" % (mins, it, err, lost)); curve.flush()
        ctx.telemetry("train", {"minutes": round(mins, 2), "mean_error_cm": round(100 * err, 1), "lost_pct": round(100 * lost, 2)})
        ctx.progress(min(95, 5 + 90 * mins / max(minutes, 1e-3)), "%.1f min: holding within %.0f cm on average" % (mins, 100 * err))
        ctx.log("%.1f min, iteration %d: mean error %.2f m, lost %.1f %%" % (mins, it, err, 100 * lost))

    stop = lambda: (ctl() and False) or ctl.finish
    F.ppo_train(env, net, minutes, ctx.log, stop=stop, on_report=report, warm_rounds=warm)
    curve.close()
    net.eval().cpu()
    torch.save({"state": net.state_dict(), "hidden": 256, "obs": F.OBS, "act": F.ACT, "model": "hexa_xt2 rotors"}, ctx.output("policy", "hold-policy.pt"))
    # the test: hand-written controller against the policy, 512 drones, 30 s each, binned by wind
    ctx.progress(96, "Testing against the hand-written controller")
    tenv = F.HoldEnv(512, "cpu", seed=seed + 99, u_max=14.0)
    with torch.no_grad():
        base = F.evaluate(tenv, lambda o: tenv.baseline())
        tenv = F.HoldEnv(512, "cpu", seed=seed + 99, u_max=14.0)
        pol = F.evaluate(tenv, lambda o: net.act(o, True))
    rows = []
    for b, p in zip(base, pol):
        rows.append({"wind_mps": b["wind_mps"], "controller_error_m": b["mean_error_m"], "policy_error_m": p["mean_error_m"],
                     "controller_within_1m": b["time_within_1m"], "policy_within_1m": p["time_within_1m"],
                     "controller_lost": b["lost"], "policy_lost": p["lost"]})
    with open(ctx.output("test", "hold-test.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")
    strong = [r for r in rows if r["wind_mps"] >= 11] or rows
    m = {"policy_error_m_strong_wind": round(sum(r["policy_error_m"] for r in strong) / len(strong), 3),
         "controller_error_m_strong_wind": round(sum(r["controller_error_m"] for r in strong) / len(strong), 3),
         "policy_within_1m_strong_wind": round(sum(r["policy_within_1m"] for r in strong) / len(strong), 3)}
    ctx.write_json("metrics", "hold.json", m)
    ctx.telemetry("event", {"t": _clock(), "text": "Policy saved. In 11-15 m/s wind it holds within %.2f m (the hand-written controller: %.2f m)" % (m["policy_error_m_strong_wind"], m["controller_error_m_strong_wind"])})
    # the show: one tower pass in strong, shifting wind, live in 3D
    if bool(ctx.params.get("show_flight", True)):
        terrain, ground = load_site(ctx)
        import numpy as np
        W = Mi.plan(("tower",), ground=ground, rng=np.random.default_rng(seed))
        first = next(i for i, w in enumerate(W) if w["part"] == "tower")
        cut = next((i for i in range(first, len(W)) if W[i]["part"] != "tower"), len(W))
        fly_live(ctx, W[:cut], lambda e: net.act(e.obs(), True), 12.0, speed=1.0, label="the learned policy", photos=False)
    ctx.progress(100, "Done")
    return m


# ── 2 · seeing defects ───────────────────────────────────────────────────────────────────────────────────────────
def learn_see(ctx):
    V = __import__("part_vision")
    import tempfile
    work = tempfile.mkdtemp(prefix="turbine-vision-")
    out = os.path.join(work, "dataset")
    images = int(_num(ctx, "images", 1200))
    turbines = int(_num(ctx, "turbines", 12))
    epochs = int(_num(ctx, "epochs", 40))
    imgsz = int(_num(ctx, "imgsz", 960))
    seed = int(_num(ctx, "seed", 1))
    ctl = Controls(ctx)
    t0 = time.time()
    ctx.telemetry("event", {"t": _clock(), "text": "Rendering %d inspection photos of %d turbines, each with its own defects, light and haze" % (images, turbines)})

    def prog(k, total, split):
        if k % 10 == 0:
            el = time.time() - t0
            ctx.progress(45 * k / total, "Photo %d of %d (%s), %.1f s each" % (k, total, split, el / k))

    def sample(img, boxes, name):
        ctx.telemetry("photo", {"image": _data_url(V.draw_boxes(img.copy(), boxes)), "label": "%s · %d true defects" % (name, len(boxes))})

    terrain, ground = load_site(ctx)
    counts = V.make_dataset(out, images=images, turbines=turbines, seed=seed, log=ctx.log, progress=prog, on_sample=sample, terrain=terrain)
    ctx.write_json("metrics", "dataset.json", counts)
    ctx.log("Dataset: %s" % json.dumps(counts))
    curve = open(ctx.output("curve", "detector.csv"), "w", encoding="utf-8")
    curve.write("epoch,precision,recall,mAP50,mAP50_95\n")

    def on_epoch(ep, total, mt, trainer):
        if ep > total:          # the final validation calls once more
            return
        row = (mt.get("precision", 0), mt.get("recall", 0), mt.get("mAP50", 0), mt.get("mAP50-95", 0))
        curve.write("%d,%.4f,%.4f,%.4f,%.4f\n" % ((ep,) + row)); curve.flush()
        ctx.telemetry("train", {"epoch": ep, "precision": round(row[0], 3), "recall": round(row[1], 3), "mAP50": round(row[2], 3)})
        ctx.progress(45 + 50 * ep / max(1, total), "Epoch %d of %d: mAP50 %.2f" % (ep, total, row[2]))
        ctx.log("Epoch %d/%d: precision %.3f recall %.3f mAP50 %.3f mAP50-95 %.3f" % ((ep, total) + row))

    import torch
    dev = 0 if torch.cuda.is_available() else "cpu"
    best, res = V.train_detector(os.path.join(out, "data.yaml"), os.path.join(work, "yolo"), epochs=epochs, imgsz=imgsz,
                                 device=dev, log=ctx.log, on_epoch=on_epoch, stop=lambda: (ctl() and False) or ctl.finish)
    curve.close()
    import shutil
    shutil.copy(best, ctx.output("detector", "defect-detector.pt"))
    # a look at what it finds on photos it never trained on
    from ultralytics import YOLO
    model = YOLO(best)
    vdir = os.path.join(out, "images", "val")
    names = sorted(os.listdir(vdir))[:: max(1, len(os.listdir(vdir)) // 12)][:12]
    from PIL import Image
    import numpy as np
    for nm in names:
        img = np.array(Image.open(os.path.join(vdir, nm)).convert("RGB"))
        pred = V.detect(model, img, imgsz=imgsz)
        im = V.draw_boxes(img.copy(), pred, pred=True)
        im.save(ctx.output("examples", nm), quality=85)
        ctx.telemetry("photo", {"image": _data_url(im), "label": "Never seen in training: %d found" % len(pred)})
    m = {k.split("/")[-1].replace("(B)", ""): round(float(v), 4) for k, v in (res or {}).items() if "metrics" in k}
    ctx.write_json("metrics", "detector.json", m)
    ctx.telemetry("event", {"t": _clock(), "text": "Detector saved: mAP50 %.2f on turbines it never saw" % m.get("mAP50", 0)})
    ctx.progress(100, "Done")
    return m


# ── 3 · the inspection ───────────────────────────────────────────────────────────────────────────────────────────
GEAR_DOWN = 70.0   # legs down: splayed 20 deg out from vertical, the same on the pad, at take-off and at landing


def fly_live(ctx, W, act_fn, wind, speed=2.0, label="", photos=True, on_photo=None, ctl=None, on_live=None, ground=None):
    """flies a plan with the drone and its gimbal camera streamed to the 3D view, paced to speed x real time"""
    Mi = __import__("part_mission")
    Fl = __import__("part_flight")
    import threading
    RESERVE = 30.0                                      # the charge at which the drone heads home (a 30 % landing reserve)
    import numpy as np
    RPM_HOVER = 3650.0                                  # the M600's 2170 propellers at hover (about 3,600-3,700 rpm)
    ctl = ctl or Controls(ctx)
    lens_mm = _num(ctx, "detail_mm", 4.0)
    t_wall0 = time.time()
    _T0[0] = t_wall0
    last = {"tick": -1.0, "prog": 0.0, "t0": t_wall0}
    trace = []
    last["bat"] = 100.0
    p0 = [float(v) for v in W[0]["p"]]
    ang = last.setdefault("ang", [0.0] * 6)

    tel_raw, tel_lock = ctx.telemetry, threading.Lock()

    def send_raw(ch, d):
        with tel_lock:
            tel_raw(ch, d)

    def ground_sample(tw, pos, q, rpm, pname, extra=None):
        """the drone standing on the ground (before take-off, after landing): no wind on it, the rotors at rpm"""
        dt_t = tw - last.get("tg", tw); last["tg"] = tw
        for k in range(6):
            ang[k] = (ang[k] + Fl.SPIN[k] * 780.0 * (rpm / RPM_HOVER) * dt_t) % 360.0
        d = {"t": round(tw, 2), "sim_t": 0.0, "pos": [round(v, 3) for v in pos], "quat": [round(v, 4) for v in q], "err": 0.0,
             "wind": round(wind, 1), "wind_vec": [round(wind, 2), 0.0, 0.0], "wind_speed": round(wind, 1), "wind_mean": round(wind, 1),
             "battery": round(last["bat"], 1), "part": "transfer", "pass": pname, "done_pct": 0.0 if not extra else 100.0,
             "p1": round(ang[0], 1), "p2": round(ang[1], 1), "p3": round(ang[2], 1), "p4": round(ang[3], 1), "p5": round(ang[4], 1), "p6": round(ang[5], 1),
             "thrust": [0.0] * 6, "rpm": [round(rpm)] * 6, "rpm_mean": round(rpm), "gear_l": -GEAR_DOWN, "gear_r": GEAR_DOWN, "tilt": 0.0, "landed": False}
        d.update(extra or {})
        send_raw("drone", d)
        yaw = 2 * math.atan2(q[2], q[3])
        cpos, rot = Mi.gimbal_pose(np.array(pos), np.array(pos) + np.array([10 * math.cos(yaw), 10 * math.sin(yaw), -0.5]), yaw)
        send_raw("cam", {"t": round(tw, 2), "fov": Mi.LENS_FOV_WIDE, "zoom": 1.0, "dist": 0.0, "gsd_mm": 0.0,
                              "pos": [round(float(v), 3) for v in cpos], "quat": [round(v, 5) for v in Mi.mat_quat(rot)]})

    # the day's turbine (where its rotor is parked) and the plan as made, for the views (Structure draws it in red)
    def plan_msg(pts, tw):
        P = np.asarray(pts, float)
        if len(P) > 1:
            keep = [0]
            for k in range(1, len(P)):
                if np.linalg.norm(P[k] - P[keep[-1]]) >= 1.0 or k == len(P) - 1:
                    keep.append(k)
            P = P[keep]
        return {"t": round(tw, 2), "pts": [round(float(v), 2) for v in P.ravel()]}
    if SITE[0]:
        ctx.telemetry("site", dict(SITE[0], t=0.0))
    ctx.telemetry("plan", plan_msg([w["p"] for w in W], 0.0))

    # on the ground first, motors off: the crew's checks, then the motors start, idle, and spin up for the take-off
    # (in a thread: it holds the drone at take-off power until the simulation's first step is ready, so the views
    # never wait between the two)
    # the drone stands facing where it will first look (the crew sets it down so): no turn on the pad
    lk = next((w["look"] for w in W if w.get("look") is not None), None)
    yaw0 = math.atan2(float(lk[1]) - p0[1], float(lk[0]) - p0[0]) if lk is not None else 0.0
    q0 = [0.0, 0.0, math.sin(yaw0 / 2), math.cos(yaw0 / 2)]
    PRE_OFF, PRE_IDLE, PRE_UP = 5.0, 3.0, 1.2
    pre = {"go": False}

    def preflight():
        t_pre = time.time()
        while True:
            e = time.time() - t_pre
            if e > PRE_OFF + PRE_IDLE + PRE_UP and pre["go"]:
                break
            if e < PRE_OFF:
                rpm, pname = 0.0, "On the ground: pre-flight checks"
            elif e < PRE_OFF + PRE_IDLE:
                rpm, pname = 1700.0 * min(1.0, (e - PRE_OFF) / 1.5), "Motors started"
            else:
                rpm, pname = 1700.0 + (RPM_HOVER - 1700.0) * min(1.0, (e - PRE_OFF - PRE_IDLE) / PRE_UP), "Taking off"
            ground_sample(time.time() - t_wall0, p0, q0, rpm, pname)
            time.sleep(0.1)
    pre_th = threading.Thread(target=preflight, daemon=True)
    pre_th.start()
    last["t0"] = None

    # The views get the flight at an even pace, whatever the worker does. The simulation runs up to LEAD seconds ahead
    # of the views; every sample it makes (the drone, the camera, and what the inspection sends meanwhile: photos,
    # coverage, findings) waits in a queue with the time it is due, and a sender thread lets each go at that time.
    # A photo being rendered and checked stalls the simulation for a moment, not the views: the queue still holds
    # seconds of flight. (Before, the stalls reached the views: their clock ran past the newest sample and jumped.)
    import collections
    LEAD = 3.0
    Qs = collections.deque()
    tel0 = tel_raw
    flying = {"on": True, "due": time.time() + 9.3}

    def tel_now(ch, d):
        with tel_lock:
            tel0(ch, d)

    def tel_q(ch, d, due=None):
        due = flying["due"] if due is None else due
        if isinstance(d, dict) and "t" in d:
            d = dict(d, t=round(due - t_wall0, 2))
        Qs.append((due, ch, d))

    # Everything the block tells the worker during the flight (telemetry, progress, log lines) goes through this one
    # thread, in order: the worker's channel is used by one thread only. Progress and log lines go at once.
    prog0, log0 = ctx.progress, ctx.log
    Qn = collections.deque()                             # (kind, args): progress and log, not timed

    def sender():
        while flying["on"] or Qs or Qn:
            try:
                while Qn:
                    kind, args = Qn.popleft()
                    with tel_lock:
                        (prog0 if kind == "p" else log0)(*args)
                if Qs and Qs[0][0] <= time.time():
                    _, ch, d = Qs.popleft()
                    with tel_lock:
                        tel0(ch, d)
                else:
                    time.sleep(0.004)
            except Exception as e:                       # a bad message is dropped, the sender goes on
                try:
                    import sys
                    print("telemetry: %r" % (e,), file=sys.stderr)
                except Exception:
                    pass

    def tel_main(ch, d):          # what the rest of the block sends during the flight goes in the queue too, in order
        tel_q(ch, d)
    patched = False
    try:
        ctx.telemetry = tel_main
        ctx.progress = lambda *a: Qn.append(("p", a))
        ctx.log = lambda *a: Qn.append(("l", a))
        patched = True
    except Exception:
        pass
    th = [threading.Thread(target=sender, daemon=True)]
    th[0].start()

    def watchdog():               # (if the sender ever stopped, a new one takes over)
        if not th[0].is_alive() and flying["on"]:
            th[0] = threading.Thread(target=sender, daemon=True)
            th[0].start()

    def dt_gear(t):
        d = max(0.0, t - last.get("tg_gear", t)); last["tg_gear"] = t
        return d

    def tick(st):
        t = st["t"]
        if last["t0"] is None:                               # the first step: the pre-flight ends here
            pre["go"] = True
            pre_th.join()
            last["t0"] = time.time() + 0.05 - t / max(speed, 0.05)
        # the battery: six TB48S packs, about 32 min of hover with the XT2, drawn faster when the motors work harder
        Tn = st.get("thrust") or [Fl.HOVER] * 6
        load = max(0.2, sum(float(v) for v in Tn) / (6 * Fl.HOVER))
        last["bat"] = max(0.0, last["bat"] - (t - last.get("tb", 0.0)) * 100.0 / (32 * 60) * load ** 1.5)
        last["tb"] = t
        last["pos"], last["quat_raw"] = [float(v) for v in st["pos"]], list(st["quat"])
        if st.get("replan"):                              # the way home, when the battery or the pilot called it
            last["replan"] = st["replan"]
        # the flight as flown, every control step for the first 3 minutes: for checking how smoothly it flies
        if t < 180.0:
            trace.append((round(t, 3), *[round(float(v), 4) for v in st["pos"]], *[round(float(v), 5) for v in st["quat"]],
                          *[round(float(v), 2) for v in (st.get("thrust") or [0] * 6)], round(float(st["err"]), 3)))
        # paced to speed x real time. When the worker falls behind (a photo being rendered and checked), the flight
        # does not race to catch up (the drone would dart about in the views): the clock slips instead, and the views,
        # which play half a second behind, show a steady flight
        due = last["t0"] + t / max(speed, 0.05)              # when the views should show this moment
        now = time.time()
        if due - now > LEAD:
            time.sleep(min(due - now - LEAD, 0.5))
        elif due < now + 0.05:                               # the queue ran dry (a long stall): the clock slips
            last["t0"] += now + 0.05 - due
            due = now + 0.05
        flying["due"] = due
        watchdog()
        if t - last["tick"] < 0.1:                      # 10 samples a second to the views (the worker uploads about 35 items a second: more and the views fall behind)
            return
        last["tick"] = t
        p = st["pos"]
        # the rotors as they really turn: each at the speed its own thrust needs (thrust ~ speed squared), shown
        # slowed down as a camera's shutter would catch them; and the quaternions kept on one side (q and -q are the
        # same turn, but a view easing between them would flip the drone round)
        dt_t = t - last.get("tp", t); last["tp"] = t
        Tr = st.get("thrust") or [Fl.HOVER] * 6
        ang = last.setdefault("ang", [0.0] * 6)
        for k in range(6):
            w = 780.0 * math.sqrt(max(0.0, float(Tr[k])) / Fl.HOVER)
            ang[k] = (ang[k] + Fl.SPIN[k] * w * dt_t) % 360.0
        q = list(st["quat"]); qp = last.get("q")
        if qp is not None and sum(a * b for a, b in zip(q, qp)) < 0:
            q = [-v for v in q]
        last["q"] = q
        bat = last["bat"]
        # the landing gear (the model's legs are drawn folded, out level; -90/+90 swings them down): down on the ground
        # and below 4 m, folded up 90 degrees, out level, above, swinging at
        # 50 degrees a second, as the M600's retracting legs do a few metres after take-off and before landing
        h_agl = float(p[2]) - (p0[2] - 0.4)
        gw = 90.0 if h_agl > 4.0 else 0.0
        g = last.get("gear", 0.0)
        dg = 50.0 * dt_gear(t)
        g += max(-dg, min(dg, gw - g))
        last["gear"] = g
        fz = float(st["cam_rot"][2, 0])
        tilt = max(-90.0, min(30.0, math.degrees(math.asin(max(-1.0, min(1.0, fz))))))
        tw = round(flying["due"] - t_wall0, 2)              # the flight's own time on the views' clock: evenly spaced
        last["tw"] = tw
        if last.get("replan"):
            tel_q("plan", plan_msg(last.pop("replan"), tw))
        if math.hypot(float(p[0]) - p0[0], float(p[1]) - p0[1]) < 3.0 and float(p[2]) < p0[2]:
            p = [float(p[0]), float(p[1]), p0[2]]           # (on the pad: the gear stands on it, it does not sink in)
        tel_q("drone", {"t": tw, "sim_t": round(t, 2), "pos": [round(float(v), 3) for v in p], "quat": [round(v, 4) for v in q],
                                "err": round(st["err"], 3), "wind": round(st["wind_speed"], 1), "wind_vec": [round(v, 2) for v in st["wind"]],
                                "wind_speed": round(math.hypot(st["wind"][0], st["wind"][1]), 1), "wind_mean": round(st["wind_speed"], 1),
                                "battery": round(bat, 1), "part": st["part"], "pass": st["pass"] if st["pass"] != "transfer" else "Moving to the next pass",
                                "done_pct": round(100 * st["s"] / st["total"], 1), "rpm": round(3600 + 140 * st["err"] + 70 * math.hypot(*st["wind"][:2])),
                                # the hexacopter's moving parts: the rotors (shown turning slowly, as a camera would catch
                                # them), the landing gear (down for take-off and landing), the gimbal's tilt
                                "p1": round(ang[0], 1), "p2": round(ang[1], 1), "p3": round(ang[2], 1), "p4": round(ang[3], 1), "p5": round(ang[4], 1), "p6": round(ang[5], 1),
                                "thrust": [round(float(v), 1) for v in Tr],
                                "rpm": [round(RPM_HOVER * math.sqrt(max(0.0, float(v)) / Fl.HOVER)) for v in Tr],
                                "rpm_mean": round(sum(RPM_HOVER * math.sqrt(max(0.0, float(v)) / Fl.HOVER) for v in Tr) / 6),
                                "gear_l": round(-GEAR_DOWN * (1 - g / 90.0), 1), "gear_r": round(GEAR_DOWN * (1 - g / 90.0), 1),
                                "tilt": round(-tilt, 1), "landed": False,
                                # the wind's push on the drone (N) and the moment it makes about its centre (N m)
                                "wf": [round(float(v), 2) for v in st.get("wind_force", [0, 0, 0])],
                                "wm": [round(float(v), 3) for v in st.get("wind_moment", [0, 0, 0])]})
        if st["look"] is not None:
            dist = float(math.dist(st["look"], st["cam_pos"]))
            fov, zoom, gsd = Mi.lens(dist, lens_mm)
        else:
            dist, fov, zoom, gsd = 0.0, Mi.LENS_FOV_WIDE, 1.0, 0.0
        cq = [round(v, 5) for v in Mi.mat_quat(st["cam_rot"])]; cp = last.get("cq")
        if cp is not None and sum(a * b for a, b in zip(cq, cp)) < 0:
            cq = [-v for v in cq]
        last["cq"] = cq
        tel_q("cam", {"t": tw, "fov": round(fov, 2), "zoom": round(zoom, 2), "dist": round(dist, 2), "gsd_mm": round(gsd, 2), "pos": [round(float(v), 3) for v in st["cam_pos"]], "quat": cq})
        if on_live is not None:
            on_live(st, dist, fov, zoom, gsd)
        if st["s"] / st["total"] - last["prog"] > 0.01:
            last["prog"] = st["s"] / st["total"]
            ctx.progress(min(97, 3 + 94 * last["prog"]), "%s · %.0f %%" % (st["pass"] if st["part"] != "transfer" else "moving", 100 * last["prog"]))

    ctx.telemetry("event", {"t": _clock(), "text": "Flying with %s in %.0f m/s wind" % (label, wind)})
    res = Mi.fly(W, act_fn, wind_mps=wind, seed=int(_num(ctx, "seed", 1)) + 7, photo_every_m=_num(ctx, "photo_every", 2.0), yaw0=yaw0,
                 on_tick=tick, on_photo=on_photo if photos else None, controls=ctl,
                 rth=lambda: "battery at its 30 % reserve" if last["bat"] < RESERVE else ("inspection called off" if ctl.finish else None))
    # the queue played out, then back to sending straight away
    flying["on"] = False
    th[0].join(timeout=LEAD + 10)
    if patched:
        try:
            ctx.telemetry, ctx.progress, ctx.log = tel0, prog0, log0
        except Exception:
            pass
    crash = res.get("crash")
    if crash:
        # it hit the turbine: the rotors break, the drone tumbles and falls (gravity, the air's drag, a bounce off the
        # surface it struck), and lies where it lands. The mission has failed
        rng_c = np.random.default_rng(int(crash["t"] * 1000) % 100000)
        P = np.array(crash["pos"], float); Vv = np.array(crash["vel"], float)
        nrm = P - np.array(crash["surface"], float); nn = float(np.linalg.norm(nrm)); nrm = nrm / nn if nn > 1e-6 else np.array([0, 0, 1.0])
        vn = float(Vv @ nrm)
        if vn < 0:
            Vv = Vv - 1.3 * vn * nrm                          # it bounces off, losing most of the speed it hit with
        Vv = Vv + nrm * 1.5
        q = np.array(crash["quat"], float)
        w = rng_c.normal(0, 1, 3); w = w / np.linalg.norm(w) * rng_c.uniform(4.0, 7.0)   # tumbling (rad/s)
        msg = "Collision with the turbine (%s): mission failed" % crash["pass"]
        ctx.telemetry("event", {"t": _clock(), "text": "The drone hit the turbine on %s and fell: mission failed" % crash["pass"]})
        def gz_at(x, y):
            try:
                return float(ground.z(np.array([x]), np.array([y]))[0]) if ground is not None else p0[2] - 0.4
            except Exception:
                return p0[2] - 0.4
        t_c = time.time(); tw0 = max(last.get("tw", 0.0), t_c - t_wall0 - 0.05); tl = t_c; down = False; e_down = None
        while True:
            now = time.time(); dt = min(0.05, now - tl); tl = now; e = now - t_c
            if not down:
                Vv = Vv + np.array([0, 0, -9.81]) * dt - 0.5 * 1.225 * 0.3 * np.linalg.norm(Vv) * Vv / 11.91 * dt
                P = P + Vv * dt
                a_t = np.linalg.norm(w) * dt; ax = w / max(np.linalg.norm(w), 1e-9)   # (not "ang": the rotors' angles)
                dq = np.array([*(ax * math.sin(a_t / 2)), math.cos(a_t / 2)])
                x1, y1, z1, w1 = dq; x2, y2, z2, w2 = q
                q = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                              w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]); q /= np.linalg.norm(q)
                g = gz_at(P[0], P[1])
                if P[2] <= g + 0.25:                          # on the ground: on its side, still
                    P[2] = g + 0.25; down = True; e_down = e
                    yw = 2 * math.atan2(q[2], q[3]); r = math.radians(rng_c.uniform(60, 100))
                    cy, sy, cr, sr = math.cos(yw / 2), math.sin(yw / 2), math.cos(r / 2), math.sin(r / 2)
                    q = np.array([sr * cy, sr * sy, cr * sy, cr * cy])
            ground_sample(tw0 + 0.05 + e, [float(v) for v in P], [float(v) for v in q], 0.0, msg,
                          {"crashed": True, "landed": False, "gear_l": -GEAR_DOWN * (1 - last.get("gear", 0.0) / 90.0), "gear_r": GEAR_DOWN * (1 - last.get("gear", 0.0) / 90.0)})
            if down and e - e_down > 4.0:
                break
            if e > 40:
                break
            time.sleep(0.1)
        res["failed"] = msg
    # down: the motors spin down on the ground, and the battery's charge is read
    elif "pos" in last:
        pe, qe = last["pos"], last["quat_raw"]
        yaw = math.atan2(2 * (qe[3] * qe[2] + qe[0] * qe[1]), 1 - 2 * (qe[1] ** 2 + qe[2] ** 2))
        ql = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
        t_end = time.time()
        tw0 = max(last.get("tw", 0.0), t_end - t_wall0 - 0.05)
        why = res.get("rth")
        msg = "Landed: %s" % ("returned with the battery at its reserve" if why and "battery" in why else "inspection called off" if why else "inspection complete")
        rpm0 = 3200.0
        while time.time() - t_end < 7.0:
            e = time.time() - t_end
            pos = [pe[0] + (p0[0] - pe[0]) * min(1, e), pe[1] + (p0[1] - pe[1]) * min(1, e), pe[2] + (p0[2] - pe[2]) * min(1, e)] if math.dist(pe, p0) < 3 else pe
            rpm = rpm0 * math.exp(-e / 0.9) if e < 4.5 else 0.0
            ground_sample(tw0 + 0.05 + e, pos, ql, rpm, "Motors stopping" if rpm > 0 else msg,
                          {"landed": rpm == 0, "done_pct": 100.0 if not why else round(100 * res.get("done", 0), 1)})
            time.sleep(0.1)
        ctx.telemetry("event", {"t": _clock(), "text": "%s, battery %.0f %%" % (msg, last["bat"])})
    res["battery"] = last["bat"]
    try:
        with open(ctx.output("metrics", "flight.csv"), "w", encoding="utf-8") as f:
            f.write("t,x,y,z,qx,qy,qz,qw,T1,T2,T3,T4,T5,T6,err\n")
            for r in trace:
                f.write(",".join(str(v) for v in r) + "\n")
    except Exception as e:
        ctx.log("flight trace not written: %s" % e)
    return res


def inspect(ctx):
    import numpy as np
    G = __import__("part_geom")
    Rn = __import__("part_render")
    V = __import__("part_vision")
    Mi = __import__("part_mission")
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    seed = int(_num(ctx, "seed", 0)) or int(time.time() * 1000) % 1000000007      # 0: a new turbine and flight every run
    try:
        ctx.params["seed"] = seed
    except Exception:
        pass
    rng = np.random.default_rng(seed)
    wind = _num(ctx, "wind", 9.0)
    speed = _num(ctx, "speed", 2.0)
    conf = _num(ctx, "confidence", 0.35)
    parts_sel = str(ctx.params.get("parts", "Everything"))
    parts = {"Everything": ("tower", "nacelle", "blades"), "Tower and nacelle": ("tower", "nacelle"), "Blades": ("blades",)}.get(parts_sel, ("tower", "nacelle", "blades"))
    net, pname = load_policy(ctx)
    if net is not None:
        act_fn, pilot = (lambda e: net.act(e.obs(), True)), "the learned policy (%s)" % pname
    else:
        act_fn, pilot = (lambda e: e.baseline()), "the hand-written controller (no policy wired in: run flow 1 first)"
    det_files = [f for f in ctx.inputs.get("detector", []) if f.name.endswith(".pt")]
    model = None
    if det_files:
        from ultralytics import YOLO
        model = YOLO(sorted(det_files, key=lambda f: f.name)[-1].path)
    terrain, ground = load_site(ctx)
    Si = __import__("part_site")
    # The rotor is parked wherever it stopped (braked and locked, blade A within 60 degrees of straight down), not in
    # the pose the inspection was planned on. As a crew does, the rotor's angle is read before take-off (the turbine's
    # SCADA azimuth, checked from the ground: about +-0.5 degrees) and the blade passes are laid out for that angle.
    # The plan is made on the measured angle; the turbine the drone meets is at the true one.
    tfiles = [f.path for f in ctx.inputs.get("turbine", [])]
    txml = [p for p in tfiles if os.path.basename(p).startswith("wind_turbine") and p.endswith(".xml")]
    rotor_true = float(rng.uniform(-60.0, 60.0)) if txml else 0.0
    rotor_meas = rotor_true + float(rng.normal(0.0, 0.5)) if txml else 0.0
    T = __import__("part_turbine")
    if txml:
        T.use(os.path.dirname(txml[0]), rotor_deg=rotor_meas)
    W = Mi.plan(parts, ground=ground, rng=rng)
    if txml:
        T.use(os.path.dirname(txml[0]), rotor_deg=rotor_true)
    SITE[0] = {"rotor": round(rotor_true, 2), "rotor_measured": round(rotor_meas, 2)}
    ctx.log("Rotor parked at %.1f degrees from the model's pose; measured %.1f (the plan's)" % (rotor_true, rotor_meas))
    ctx.progress(1, "Painting the turbine's defects (seed %d)" % seed)
    tex, defects = G.make_turbine(seed)
    by_id = {d["id"]: d for d in defects}
    import tempfile
    cam = Rn.Camera(tempfile.mkdtemp(prefix="turbine-scene-"), tex, seed=SHOWPIECE, terrain=terrain, sun=Si.SUN_DIR)
    haze = float(rng.uniform(3000, 6000))
    cov = Si.Coverage()
    ctx.log("Flight plan: %d passes, %.0f m, about %.1f minutes; pilot: %s; detector: %s" % (
        len(set(w["pass"] for w in W if w["part"] != "transfer")), Mi.plan_length(W), Mi.plan_time(W) / 60, pilot,
        det_files[0].name if det_files else "none (the true defects are shown instead)"))
    ctx.telemetry("event", {"t": _clock(), "text": "Inspection: %s · %d passes · %.1f km" % (parts_sel.lower(), len(set(w["pass"] for w in W if w["part"] != "transfer")), Mi.plan_length(W) / 1000)})
    S = {"seen": set(), "found": {}, "fp": [], "photos": 0, "last_sent": 0.0, "tp": 0, "pred": 0, "wall0": time.time(),
         "rejected": 0, "why": {"blurred": 0, "too far": 0, "too close": 0}}
    detail_mm = _num(ctx, "detail_mm", 4.0)
    gsd_max = _num(ctx, "gsd_max_mm", 6.0)
    min_d, max_d = _num(ctx, "min_dist", 4.0), _num(ctx, "max_dist", 20.0)
    blur_max = _num(ctx, "blur_max_px", 3.0)

    def locate(box, dep, pos, R, fov):
        """the 3D point under the middle of a box, from the depth buffer"""
        x, y = int((box[1] + box[3]) / 2), int((box[2] + box[4]) / 2)
        x, y = min(cam.w - 1, max(0, x)), min(cam.h - 1, max(0, y))
        z = float(dep[y, x])
        f = (cam.h / 2) / math.tan(math.radians(fov) / 2)
        pc = np.array([(x - cam.w / 2) / f * z, -(y - cam.h / 2) / f * z, -z])
        return pos + R @ pc

    def photo(st, cpos, look, rot):
        dist = float(np.linalg.norm(np.asarray(look) - cpos))
        fov, zoom, gsd = Mi.lens(dist, detail_mm, cam.h)          # the zoom keeps the detail, whatever the distance
        cam.spin(st["t"])
        R = cam.place(cpos, rot[:, 0], rot[:, 2], fov)
        img = cam.raw()
        dep = cam.raw(True)
        blur = Mi.shake_px(fov, math.hypot(*st["wind"][:2]), st["err"], cam.h) * float(rng.uniform(0.6, 1.3))
        soft = Mi.soft_px(zoom, cam.h)                             # the digital zoom past the sensor's rows
        if soft > 0.2:
            from scipy.ndimage import gaussian_filter
            img = np.clip(gaussian_filter(img.astype(np.float32), (soft, soft, 0)), 0, 255).astype(np.uint8)
        out, jpg = Rn.camera_effects(img, rng, blur_px=blur, blur_dir=float(rng.uniform(0, math.pi)), iso=200, depth=dep, haze_m=haze)
        truth = Rn.labels(cam, defects, dep)
        sharp, in_range = math.hypot(blur, 2 * soft) <= blur_max, min_d <= dist <= max_d
        if sharp and in_range:
            cov.see(cam, dep, gsd_max, min_d, max_d, floor_mm_per_m=Mi.sensor_mm(1.0))
        else:
            S["rejected"] += 1
            S["why"]["blurred" if not sharp else "too far" if dist > max_d else "too close"] += 1
        for b in truth:
            S["seen"].add(b[5])
        preds = V.detect(model, out, conf=conf) if model is not None else [(b[0], b[1], b[2], b[3], b[4], 1.0) for b in truth]
        S["photos"] += 1
        name = "%04d.jpg" % S["photos"]
        new = []
        for p in preds:
            S["pred"] += 1
            match = max(truth, key=lambda b: V.iou(p, b) if b[0] == p[0] else 0, default=None)
            ok = match is not None and match[0] == p[0] and V.iou(p, match) >= 0.25
            if ok:
                S["tp"] += 1
                did = match[5]
                f = S["found"].get(did)
                if f is None or p[5] > f["confidence"]:
                    d = by_id[did]
                    if f is None:
                        new.append(did)
                    cov.issue_defect(d)
                    S["found"][did] = {"id": did, "kind": p[0], "part": d["part"], "confidence": round(p[5], 3), "pos": [round(float(v), 2) for v in d["centre"]],
                                       "photo": name, "t": round(st["t"], 1), "size_m": d["size_m"]}
            else:
                P = locate(p, dep, cpos, R, fov)
                cov.issue_point(P)
                if not any(q["kind"] == p[0] and np.linalg.norm(np.array(q["pos"]) - P) < 1.5 for q in S["fp"]):
                    S["fp"].append({"kind": p[0], "confidence": round(p[5], 3), "pos": [round(float(v), 2) for v in P], "photo": name, "t": round(st["t"], 1)})
        if preds or S["photos"] % 6 == 0:
            ann = V.draw_boxes(out.copy(), [(p[0], p[1], p[2], p[3], p[4], p[5]) for p in preds], pred=True)
            ann.save(ctx.output("photos", name), quality=86)
        else:
            ann = None
        for did in new:
            f = S["found"][did]
            ctx.telemetry("event", {"t": _clock(), "text": "Found %s on %s (%s, %.0f %%)" % (f["kind"], did, f["part"].replace("_", " "), 100 * f["confidence"])})
        if new or S["fp"]:
            items = [{"id": f["id"], "kind": f["kind"], "pos": f["pos"], "color": KIND_COL.get(f["kind"], "#ffffff"), "label": "%s · %s" % (f["id"], f["kind"])} for f in S["found"].values()]
            items += [{"id": "?%d" % i, "kind": q["kind"], "pos": q["pos"], "color": "#9aa4b2", "label": "unconfirmed %s" % q["kind"]} for i, q in enumerate(S["fp"])]
            ctx.telemetry("findings", {"t": round(time.time() - S["wall0"], 2), "items": items, "count": len(S["found"]), "false": len(S["fp"])})
        # (no pictures in the telemetry: the views draw the camera themselves, and the photos with findings are files
        # of the photos output, shown in the Findings table. Pictures in the live stream slowed the worker's uploads
        # until they were sent again late and out of order, and the 3D views stalled waiting for the flight's data)
        if time.time() - S.get("shape_t", -1e9) > 90:            # the cells' places, now and then (for views opened late)
            S["shape_t"] = time.time()
            ctx.telemetry("shape", dict(shape, t=round(time.time() - S["wall0"], 2)))
        cm = cov.message()
        cm["t"] = round(time.time() - S["wall0"], 2)
        ctx.telemetry("coverage", cm)
        S["seen_pct"] = cm["seen_pct"]
        ctx.telemetry("mission", {"covered_pct": cm["seen_pct"], "t": round(time.time() - S["wall0"], 2), "photos": S["photos"], "found": len(S["found"]), "seen": len(S["seen"]), "false_alarms": len(S["fp"]), "rejected": S["rejected"]})

    S["wall0"] = time.time()
    shape = cov.shape()
    S["shape_t"] = time.time()
    ctx.telemetry("shape", dict(shape, t=0.0))
    def live(st, dist, fov, zoom, gsd):
        """what the camera sees between the photos: a frame every 0.25 s, at the zoom it holds"""
        now = time.time()
        if now < S.get("hold_until", 0) or now - S.get("live_t", 0) < 0.25:
            return
        S["live_t"] = now
        rot = st["cam_rot"]
        cam.spin(st["t"])
        cam.place(st["cam_pos"], rot[:, 0], rot[:, 2], fov)
        frame = cam.raw()
        ctx.telemetry("live", {"t": round(now - S["wall0"], 2), "image": _data_url(frame, width=960, limit=52000),
                               "label": ("%s · %.1f m · zoom %.1fx · %.1f mm/px" % (st["pass"], dist, zoom, gsd)) if dist > 0 else
                               "%s · zoom 1.0x" % (st["pass"] if st["pass"] != "transfer" else "Moving to the next pass")})

    st = fly_live(ctx, W, act_fn, wind, speed=speed, label=pilot, on_photo=photo, on_live=None, ground=ground)   # (the Camera view draws itself in the browser now)
    # the report
    parts_in = {"tower": "tower", "nacelle": "nacelle", "blades": "blade"}
    targets = [d for d in defects if any(d["part"].startswith(parts_in[p]) for p in parts if p != "nacelle")]
    tid = {d["id"] for d in targets}
    extra = {k: v for k, v in S["found"].items() if k not in tid}      # seen on other parts in passing (blade A beside the tower)
    found, fp = {k: v for k, v in S["found"].items() if k in tid}, S["fp"]
    found_all = dict(found, **extra)
    recall_seen = len(found) / max(1, len(S["seen"] & tid))
    recall_all = len([d for d in targets if d["id"] in found]) / max(1, len(targets))
    precision = S["tp"] / max(1, S["pred"])
    with open(ctx.output("findings", "findings.csv"), "w", encoding="utf-8") as f:
        f.write("finding,kind,part,true_defect,confidence,x_m,y_m,z_m,size_m,photo,time_s\n")
        for i, x in enumerate(sorted(found_all.values(), key=lambda x: x["t"])):
            f.write("F%02d,%s,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%s,%.1f\n" % (i + 1, x["kind"], x["part"], x["id"], x["confidence"], *x["pos"], x["size_m"], x["photo"], x["t"]))
        for i, q in enumerate(fp):
            f.write("U%02d,%s,,(none: false alarm),%.2f,%.2f,%.2f,%.2f,,%s,%.1f\n" % (i + 1, q["kind"], q["confidence"], *q["pos"], q["photo"], q["t"]))
    missed = [d for d in targets if d["id"] not in found]
    lines = ["# Wind turbine inspection report", ""] + (["**Mission failed.** %s, %.0f s into the flight: the drone broke and fell. What it covered before is below." % (st["failed"], st["crash"]["t"]), ""] if st.get("failed") else []) + [
             "Turbine: onshore, on Northumberlandia, %.0f m tower, %.0f m rotor (parked and locked for the inspection). Inspected: %s." % (G.TOWER_H, 2 * G.TIP_R, parts_sel.lower()), "",
             "| | |", "|---|---|",
             "| Pilot | %s |" % pilot,
             "| Detector | %s |" % (det_files[0].name if det_files else "none: the true defects were used") ,
             "| Wind | %.0f m/s mean, gusts and sudden shifts of direction |" % wind,
             "| Flight time | %.1f min |" % (st["time"] / 60),
             "| Position error | %.2f m mean, %.2f m worst |" % (st["mean_err"], st["err_max"]),
             "| Photos | %d |" % S["photos"],
             "| Surface covered | %.0f %% of the tower and blades, judged only where seen at %.0f mm per pixel or finer, %.0f-%.0f m away |" % (S.get("seen_pct", 0), gsd_max, min_d, max_d),
             "| Covered, part by part | %s |" % ", ".join("%s %.0f %%" % (p.replace("_", " "), 100.0 * float((cov.state[p] > 0).mean())) for p in cov.state),
             "| Camera | zoom set for %.1f mm per pixel at the surface (x1 to x%.1f) |" % (detail_mm, Mi.lens(100, 0.1)[1]),
             "| Photos not counted | %d (blurred %d, too far %d, too close %d; sharp means at most %.1f px of shake) |" % (S["rejected"], S["why"]["blurred"], S["why"]["too far"], S["why"]["too close"], blur_max),
             "| Turbine and flight | seed %d (set Seed to it to fly this one again) |" % seed,
             "| Defects in the inspected parts | %d |" % len(targets),
             "| Seen in at least one photo | %d |" % len(S["seen"] & {d["id"] for d in targets}),
             "| Found | %d (%.0f %% of all, %.0f %% of those seen) |" % (len(found), 100 * recall_all, 100 * recall_seen),
             "| False alarms | %d places |" % len(fp),
             "| Detections that were right | %.0f %% |" % (100 * precision), "",
             "## Findings", "", "| Defect | Kind | Part | Size | Confidence | Photo |", "|---|---|---|---|---|---|"]
    for x in sorted(found.values(), key=lambda x: (x["part"], x["id"])):
        lines.append("| %s | %s | %s | %.2f m | %.0f %% | %s |" % (x["id"], x["kind"], x["part"].replace("_", " "), x["size_m"], 100 * x["confidence"], x["photo"]))
    if extra:
        lines += ["", "Also seen in passing, on parts not inspected this time: " + ", ".join("%s (%s)" % (k, v["kind"]) for k, v in sorted(extra.items())) + "."]
    if missed:
        lines += ["", "## Missed", "", "| Defect | Kind | Part | Size | Why |", "|---|---|---|---|---|"]
        for d in missed:
            lines.append("| %s | %s | %s | %.2f m | %s |" % (d["id"], d["kind"], d["part"].replace("_", " "), d["size_m"], "seen, not recognised" if d["id"] in S["seen"] else "never in view"))
    ctx.write_text("report", "report.md", "\n".join(lines) + "\n")
    m = {"seed": seed, "covered_pct": S.get("seen_pct", 0), "flight_min": round(st["time"] / 60, 1), "mean_error_m": round(st["mean_err"], 3), "photos": S["photos"], "defects": len(targets),
         "found": len(found), "recall": round(recall_all, 3), "false_alarms": len(fp), "precision": round(precision, 3)}
    ctx.write_json("metrics", "inspection.json", m)
    ctx.telemetry("event", {"t": _clock(), "text": "Inspection done: %d of %d defects found, %d false alarms" % (len(found), len(targets), len(fp))})
    ctx.progress(100, "Done")
    return m
