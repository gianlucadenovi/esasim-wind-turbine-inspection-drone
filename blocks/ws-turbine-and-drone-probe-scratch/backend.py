# ── EsaSim block ──────────────────────────────────────────────────────
# Turbine and drone probe (scratch) (ws-turbine-and-drone-probe-scratch) · version 6 · worker block, Python: def run(ctx)
# Scratch: tests the inspection modules on the marketplace turbine (surfaces, defects, renders, plan) and reads the GLBs.
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-09
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   in          Files                     Files · several
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   files       Files                     Files
#   result      Metrics (json)            Result
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   (none)
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages mujoco>=3.2, numpy, pillow, scipy (installed by the worker with pip when missing)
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
    prof = [(-1.2, 3.6), (0.15, 3.6), (0.35, 3.3), (0.35, TOWER_R0 + 0.12)]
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


def use(folder, rows=None):
    """reads the turbine in folder and installs it into part_geom"""
    import numpy as np
    import mujoco
    global ROT
    G = __import__("part_geom")
    xml = find_xml(folder)
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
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

GROUND_Z = -25.0                       # the fields round the sculpture, below the turbine's pad
GROUND_RGB = (0.525, 0.537, 0.290)
SUN_DIR = (-0.410, 0.535, 0.738)       # towards the sun at 14:30, as the 3D view's sky has it (scene file: environment.time)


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
        z = np.where(d[:, 0] > 6.0, GROUND_Z, z)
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

    def message(self):
        msg = {"parts": {}}
        frames = getattr(__import__("part_geom"), "PART_FRAMES", None)
        if frames:
            msg["frames"] = frames                     # how the 3D view finds each vertex's cell on the real turbine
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
        terr_assets, terr_geoms = "", ""
        for i, (name, P, uv, F, img) in enumerate(terrain or []):
            write_obj(os.path.join(folder, "terrain%d.obj" % i), P, uv, F)
            img.save(os.path.join(folder, "terrain%d.png" % i))
            terr_assets += ('<mesh name="terrain%d" file="terrain%d.obj"/><texture name="tt%d" type="2d" file="terrain%d.png"/>'
                            '<material name="tm%d" texture="tt%d" specular="0.05" shininess="0.05"/>' % (i, i, i, i, i, i))
            terr_geoms += '<geom type="mesh" mesh="terrain%d" material="tm%d" contype="0" conaffinity="0"/>' % (i, i)
        ground_z = Si.GROUND_Z - 0.3 if terrain else -0.3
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
    <headlight ambient="0.40 0.41 0.43" diffuse="0.05 0.05 0.05" specular="0 0 0"/>
    <map znear="0.0005" zfar="20" shadowclip="260"/>
    <rgba fog="{0.70 * fog} {0.77 * fog} {0.84 * fog} 1" haze="0.78 0.84 0.90 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.36 0.55 0.80" rgb2="0.82 0.87 0.92" width="512" height="512"/>
    <texture name="grass" type="2d" file="grass.png"/>
    <material name="grass" texture="grass" texrepeat="40 40" specular="0.02" shininess="0.02"/>
    <material name="concrete" rgba="0.62 0.61 0.58 1" specular="0.1" shininess="0.1"/>
    {terr_assets}
    <material name="paint" rgba="0.80 0.82 0.81 1" specular="0.35" shininess="0.4"/>
    {a_xml}
    {"".join(f'<mesh name="{k}" file="{os.path.basename(f)}"/>' for k, f in files.items())}
    {"".join(f'<texture name="t_{k}" type="2d" file="{k}.png"/><material name="m_{k}" texture="t_{k}" specular="0.35" shininess="0.45" reflectance="0.02"/>' for k in tex)}
  </asset>
  <worldbody>
    <light name="sun" directional="true" castshadow="true" pos="{sx * 400} {sy * 400} {sz * 400}" dir="{-sx} {-sy} {-sz}" diffuse="1.15 1.10 1.02" specular="0.35 0.35 0.33"/>
    <light name="sky" directional="true" castshadow="false" pos="0 0 500" dir="0 0 -1" diffuse="0.18 0.20 0.24" specular="0 0 0"/>
    <geom name="ground" type="plane" pos="0 0 {ground_z}" size="4000 4000 1" material="grass" contype="0" conaffinity="0"/>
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

_SRC['part_flight'] = r'''# ── the drone and the wind: thousands at once on the GPU (or the CPU), and PPO that learns to hold station ──────
# A heavy-lift hexacopter of 11.9 kg (M600 class, with a Zenmuse XT2 on its gimbal). Its flight controller tracks the
# acceleration it is asked for (tilt and thrust, with the lag of its attitude loop and motors); the policy asks for
# that acceleration and a yaw rate, 25 times a second, from what the drone senses: where it is from where it should
# be (RTK GNSS), its velocity, tilt and accelerometer, the last command, and the tower's surface near it.
# The wind: a mean that changes speed and, suddenly, direction; turbulence (15 % intensity); gusts.
import math

MASS, G0, RHO = 11.91, 9.81, 1.225   # the M600-class hexacopter with its Zenmuse XT2 (the marketplace model's masses)
CDA_H, CDA_V = 0.20, 0.42         # drag area sideways and vertical (m2): six arms, 21-inch props, the battery pack
T_MAX = 6 * 5.1 * G0              # six rotors of 5.1 kgf
TILT_MAX = math.radians(25)       # the M600's attitude limit
MOTOR_LAG = 0.08                  # the rotors' thrust lag (s), as the model's actuators
DT, SUB = 0.02, 2                 # physics step, physics steps per decision (25 Hz)
ACC_MAX = 7.0                     # the most the policy may ask (m/s2), horizontally and vertically
YAW_MAX = math.radians(60)
OBS = 29
ACT = 4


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
    """n drones: the body, the attitude loop's lag, thrust, drag in the wind"""

    def __init__(self, n, dev, gen):
        torch = _t()
        f = dict(device=dev)
        self.n, self.dev, self.g = n, dev, gen
        z = lambda *s: torch.zeros(n, *s, **f)   # noqa: E731
        self.pos, self.vel = z(3), z(3)
        self.b = z(3); self.b[:, 2] = 1.0          # thrust direction (the tilt)
        self.bd = z(3)
        self.T = torch.full((n,), MASS * G0, **f)
        self.yaw = z()
        self.acc_meas = z(3)

    def step(self, a_cmd, yaw_rate, wind, dt):
        torch = _t()
        gz = torch.tensor([0.0, 0.0, G0], device=self.dev)
        want = a_cmd + gz
        Tc = (MASS * want.norm(dim=-1)).clamp(0.2 * MASS * G0, T_MAX)
        bc = want / want.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        cmax = math.cos(TILT_MAX)
        low = bc[:, 2] < cmax
        h = bc[:, :2] / bc[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-6) * math.sin(TILT_MAX)
        bc = torch.where(low.unsqueeze(-1), torch.cat([h, torch.full_like(bc[:, :1], cmax)], -1), bc)
        # the attitude loop: second order, 9 rad/s, damping 0.8
        w, z = 7.0, 0.8
        self.bd = self.bd + (w * w * (bc - self.b) - 2 * z * w * self.bd) * dt
        self.b = self.b + self.bd * dt
        self.b = self.b / self.b.norm(dim=-1, keepdim=True)
        self.T = self.T + (Tc - self.T) * min(1.0, dt / MOTOR_LAG)
        va = self.vel - wind
        dh = torch.cat([va[:, :2], torch.zeros_like(va[:, 2:])], -1)
        Fd = -0.5 * RHO * CDA_H * dh.norm(dim=-1, keepdim=True) * dh
        Fd[:, 2] -= 0.5 * RHO * CDA_V * va[:, 2].abs() * va[:, 2]
        F = self.T.unsqueeze(-1) * self.b + Fd
        acc = F / MASS - gz
        self.acc_meas = F / MASS
        self.vel = self.vel + acc * dt
        self.pos = self.pos + self.vel * dt
        self.yaw = self.yaw + yaw_rate * dt

    def quat(self):
        """the body's orientation [x, y, z, w]: yaw, then the tilt that brings z to b"""
        torch = _t()
        cy, sy = torch.cos(self.yaw / 2), torch.sin(self.yaw / 2)
        qy = torch.stack([torch.zeros_like(cy), torch.zeros_like(cy), sy, cy], -1)
        z = torch.tensor([0.0, 0.0, 1.0], device=self.dev).expand_as(self.b)
        ax = torch.cross(z, self.b, dim=-1)
        s = ax.norm(dim=-1, keepdim=True)
        c = self.b[:, 2:3]
        ang = torch.atan2(s, c)
        ax = ax / s.clamp(min=1e-9)
        qt = torch.cat([ax * torch.sin(ang / 2), torch.cos(ang / 2)], -1)
        x1, y1, z1, w1 = qt.unbind(-1)
        x2, y2, z2, w2 = qy.unbind(-1)
        return torch.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)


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
        self.d.pos[m] = sp + torch.randn(k, 3, device=self.dev, generator=self.g) * 0.8
        self.d.vel[m] = torch.randn(k, 3, device=self.dev, generator=self.g) * 0.5
        self.d.b[m] = torch.tensor([0.0, 0.0, 1.0], device=self.dev); self.d.bd[m] = 0
        self.d.T[m] = MASS * G0
        self.d.yaw[m] = self.sp_yaw[m] + (self.rand(k) - 0.5) * 0.6
        self.last[m] = 0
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
        e = self.frame(d.pos - self.sp + torch.randn(self.n, 3, device=self.dev, generator=self.g) * 0.02)
        v = self.frame(d.vel)
        b = self.frame(d.b)
        am = self.frame(d.acc_meas) - torch.tensor([0, 0, G0], device=self.dev)
        sv = self.frame(self.sp_v)
        # the tower surface: the nearest point's direction and distance
        rt = tower_r(d.pos[:, 2])
        hz = d.pos[:, :2]
        dist = (hz.norm(dim=-1) - rt).clamp(min=0)
        tw = torch.cat([-hz / hz.norm(dim=-1, keepdim=True).clamp(min=1e-3), torch.zeros_like(hz[:, :1])], -1)
        tw = self.frame(tw)
        yerr = torch.atan2(torch.sin(d.yaw - self.sp_yaw), torch.cos(d.yaw - self.sp_yaw))
        o = torch.cat([e.clamp(-8, 8) / 2, v / 4, b[:, :2] * 3, d.bd[:, :2] / 3, am / 5, sv / 2, self.last,
                       tw[:, :2], (1 / (1 + dist)).unsqueeze(-1), torch.sin(yerr).unsqueeze(-1), torch.cos(yerr).unsqueeze(-1),
                       (e.norm(dim=-1, keepdim=True) / 4).clamp(max=2), d.vel.norm(dim=-1, keepdim=True) / 6,
                       (d.pos[:, 2:3] - 50) / 50, torch.zeros_like(e[:, :1])], -1)
        return o

    def act_to_cmd(self, a):
        """the policy's output (-1..1) to an acceleration (in the setpoint frame -> world) and a yaw rate"""
        torch = _t()
        a = a.clamp(-1, 1)
        acc_f = a[:, :3] * ACC_MAX
        c, s = torch.cos(self.sp_yaw), torch.sin(self.sp_yaw)
        acc = torch.stack([c * acc_f[:, 0] - s * acc_f[:, 1], s * acc_f[:, 0] + c * acc_f[:, 1], acc_f[:, 2]], -1)
        return acc, a[:, 3] * YAW_MAX

    def baseline(self):
        """a well-tuned PID-like hold (the hand-written controller the policy starts from and is compared with)"""
        torch = _t()
        e = self.frame(self.d.pos - self.sp)
        v = self.frame(self.d.vel - self.sp_v)
        a = (-1.6 * e - 2.6 * v) / ACC_MAX
        yerr = torch.atan2(torch.sin(self.d.yaw - self.sp_yaw), torch.cos(self.d.yaw - self.sp_yaw))
        return torch.cat([a, (-2.0 * yerr / YAW_MAX).unsqueeze(-1)], -1).clamp(-1, 1)

    def step(self, a):
        torch = _t()
        acc, yr = self.act_to_cmd(a)
        for _ in range(SUB):
            self.wind_now = self.w.step(DT)
            self.d.step(acc, yr, self.wind_now, DT)
            self.sp = self.sp + self.sp_v * DT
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
        lost = (e > 6.0) | hit | (d.pos[:, 2] < 2)
        da = (a - self.last).pow(2).sum(-1)
        r = torch.exp(-(e / 0.6) ** 2) + 0.5 * torch.exp(-(e / 2.0) ** 2) - 0.15 * yerr - 0.05 * da - 0.01 * a[:, :3].pow(2).sum(-1)
        r = torch.where(lost, torch.full_like(r, -20.0), r)
        self.last = a.clamp(-1, 1)
        timeout = self.t >= self.T_ep
        done = lost | timeout
        info = {"err": e, "lost": lost, "timeout": timeout, "wind": self.w.U.clone(), "mean_err": self.err_sum / self.t.clamp(min=1e-3)}
        self.reset(done)
        return self.obs(), r, done, timeout, info


# ── PPO ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def make_policy(hidden=192):
    torch = _t()
    nn = torch.nn

    class AC(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.Linear(OBS, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, ACT))
            self.v = nn.Sequential(nn.Linear(OBS, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            self.log_std = nn.Parameter(torch.full((ACT,), -1.2))

        def act(self, o, deterministic=False):
            mu = self.pi(o)
            if deterministic:
                return mu
            return mu + torch.randn_like(mu) * self.log_std.exp()

    return AC()


def ppo_train(env, net, minutes, log, stop=None, horizon=64, epochs=4, mb=4, lr=3e-4, gamma=0.99, lam=0.95, every_s=10.0,
              on_report=None, warm_rounds=6):
    """learning: first imitate the baseline (a few rounds), then PPO; reports every few seconds"""
    import time
    torch = _t()
    dev = env.dev
    net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    o = env.obs()
    # warm start: behaviour cloning of the baseline, driving with a mix of both
    for r in range(warm_rounds):
        X, Y = [], []
        for _ in range(horizon):
            with torch.no_grad():
                y = env.baseline()
                a = torch.where(torch.rand(env.n, 1, device=dev) < 0.5, y, net.act(o, True)).clamp(-1, 1)
            X.append(o); Y.append(y)
            o, _, _, _, _ = env.step(a)
        X, Y = torch.cat(X), torch.cat(Y)
        for _ in range(30):
            idx = torch.randint(0, len(X), (min(len(X), 16384),), device=dev)
            loss = (net.pi(X[idx]) - Y[idx]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        log("Warm start %d/%d: imitation loss %.4f" % (r + 1, warm_rounds, float(loss.detach())))
    t0 = time.time()
    last_rep = t0
    it = 0
    stats = {"held": [], "lost": 0, "ended": 0, "err": []}
    while time.time() - t0 < minutes * 60:
        if stop and stop():
            break
        obs_b, act_b, logp_b, rew_b, val_b, done_b, to_b = [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(horizon):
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
        O, A, LP = torch.cat(obs_b), torch.cat(act_b), torch.cat(logp_b)
        ADV, RET = adv.reshape(-1), ret.reshape(-1)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        N = len(O)
        for _ in range(epochs):
            perm = torch.randperm(N, device=dev)
            for k in range(mb):
                idx = perm[k * N // mb:(k + 1) * N // mb]
                mu = net.pi(O[idx]); std = net.log_std.exp()
                lp = (-0.5 * ((A[idx] - mu) / std) ** 2 - net.log_std - 0.9189385).sum(-1)
                ratio = (lp - LP[idx]).exp()
                pl = -torch.min(ratio * ADV[idx], ratio.clamp(0.8, 1.2) * ADV[idx]).mean()
                vl = (net.v(O[idx]).squeeze(-1) - RET[idx]).pow(2).mean()
                ent = net.log_std.sum()
                loss = pl + 0.5 * vl - 0.001 * ent
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        it += 1
        if time.time() - last_rep >= every_s and on_report:
            last_rep = time.time()
            on_report(it, (time.time() - t0) / 60, stats)
            stats = {"held": [], "lost": 0, "ended": 0, "err": []}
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
        keep = []
        for i, (p, l) in enumerate(zip(P, L)):
            out = p - np.asarray(l, float); out /= max(np.linalg.norm(out), 1e-6)
            q = p.copy()
            for _ in range(13):
                if float(tree.query(q)[0]) >= 4.0:
                    break
                q = q + out * 0.5
            ok = float(tree.query(q)[0]) >= 3.6 and np.linalg.norm(q - p) <= 6.01
            P[i] = q
            keep.append(ok)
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

    # take-off: somewhere round the hill, 35-70 m from the tower, on the ground
    az = rng.uniform(0, 2 * math.pi)
    rr = rng.uniform(35, 70)
    lx, ly = rr * math.cos(az), rr * math.sin(az)
    if lx > G.HUB[0] - tip - 5 and lx < down_x and abs(ly) < tip + 5:       # not under the rotor
        lx = G.HUB[0] - tip - 8
    launch = np.array([lx, ly, gz(lx, ly) + 0.4])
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
            P = [[x, 0.0, top + h] for x in xs]
            safe_pass(P, [[x, 0.0, top - 0.2] for x in xs], "nacelle", "Nacelle, from above", PASS_V, via_safe=False)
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
    return W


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


# ── flying the plan ─────────────────────────────────────────────────────────────────────────────────────────────
def mission_env(seed, wind_mps):
    """one drone in the hold environment, its setpoint driven by the plan instead of reset at random"""
    F = __import__("part_flight")
    torch = F._t()

    G = __import__("part_geom")

    class MissionEnv(F.HoldEnv):
        def obs(self):
            o = super().obs()
            o[:, -2] = o[:, -2].clamp(-0.9, (G.TOWER_H - 53) / 50)      # the height cue as in training (5 m to the tower top)
            return o

        def step(self, a):
            acc, yr = self.act_to_cmd(a)
            for _ in range(F.SUB):
                self.wind_now = self.w.step(F.DT)
                self.d.step(acc, yr, self.wind_now, F.DT)
            self.last = a.clamp(-1, 1)
            return self.obs()

    env = MissionEnv(1, "cpu", seed=seed, u_max=max(0.1, wind_mps))
    env.w.U[:] = float(wind_mps)
    return env


def fly(W, act_fn, wind_mps=9.0, seed=7, photo_every_m=2.5, on_tick=None, on_photo=None, stop=None, controls=None):
    """flies the plan: the setpoint walks along it (slowing when the drone falls behind), the drone follows with
    act_fn; on_tick(state) every control step, on_photo(state, pos, look, rot) every photo_every_m along a pass"""
    import numpy as np
    F = __import__("part_flight")
    torch = F._t()
    env = mission_env(seed, wind_mps)
    P = np.array([w["p"] for w in W])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    S = np.concatenate([[0], np.cumsum(seg)])
    dtc = F.DT * F.SUB
    s, t, yaw_sp = 0.0, 0.0, None
    next_photo = 0.0
    d = env.d
    d.pos[0] = torch.tensor(P[0], dtype=torch.float32); d.vel[0] = 0
    d.b[0] = torch.tensor([0.0, 0.0, 1.0]); d.bd[0] = 0; d.T[0] = F.MASS * F.G0
    st = {"err_max": 0.0, "err_sum": 0.0, "steps": 0, "photos": 0}
    while s < S[-1] - 1e-6:
        if stop and stop():
            break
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
        v = wp["v"] * float(np.clip(1.0 - (err - 1.0) / 2.0, 0.0, 1.0))
        dirv = (P[i + 1] - P[i]) / max(seg[i], 1e-9)
        look = wp["look"]
        # the heading: towards what the camera looks at, along the way on transfers (at most 35 degrees a second)
        tgt = look if look is not None else sp + dirv * 10
        h = np.asarray(tgt) - sp
        want = math.atan2(h[1], h[0]) if np.hypot(h[0], h[1]) > 0.8 else (yaw_sp if yaw_sp is not None else 0.0)
        if yaw_sp is None:
            yaw_sp = want
            d.yaw[0] = want
        dy = math.atan2(math.sin(want - yaw_sp), math.cos(want - yaw_sp))
        yaw_sp += max(-math.radians(35) * dtc, min(math.radians(35) * dtc, dy))
        env.sp[0] = torch.tensor(sp, dtype=torch.float32)
        env.sp_v[0] = torch.tensor(dirv * v, dtype=torch.float32)
        env.sp_yaw[0] = yaw_sp
        with torch.no_grad():
            env.step(act_fn(env))
        s += v * dtc
        t += dtc
        e2 = float((d.pos[0] - env.sp[0]).norm())
        st["err_max"] = max(st["err_max"], e2); st["err_sum"] += e2; st["steps"] += 1
        pos = d.pos[0].numpy().astype(float)
        state = {"t": t, "s": s, "total": float(S[-1]), "pos": pos, "quat": d.quat()[0].numpy().astype(float).tolist(),
                 "yaw": float(d.yaw[0]), "err": e2, "wind": env.wind_now[0].numpy().astype(float).tolist(),
                 "wind_speed": float(env.w.U[0]), "part": wp["part"], "pass": wp["pass"], "look": look, "i": i}
        if look is not None:
            cpos, rot = gimbal_pose(pos, look, float(d.yaw[0]))
        else:
            cpos, rot = gimbal_pose(pos, None, float(d.yaw[0]))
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



def _glb(path):
    import struct, json as js
    with open(path, "rb") as f:
        f.read(12); n, t = struct.unpack("<II", f.read(8)); j = js.loads(f.read(n))
    nodes = j.get("nodes", [])
    out = []
    for i, nd in enumerate(nodes):
        out.append({"i": i, "name": nd.get("name"), "children": nd.get("children"), "mesh": nd.get("mesh"),
                    "t": nd.get("translation"), "r": nd.get("rotation"), "s": nd.get("scale"), "m": nd.get("matrix")})
    mats = [m.get("name") for m in j.get("materials", [])]
    acc = j.get("accessors", [])
    meshes = [{"name": m.get("name"), "prims": [{"attrs": list(p["attributes"].keys()), "mat": p.get("material"),
               "min": acc[p["attributes"]["POSITION"]].get("min"), "max": acc[p["attributes"]["POSITION"]].get("max")} for p in m["primitives"]]} for m in j.get("meshes", [])]
    return {"scenes": j.get("scenes"), "nodes": out, "materials": mats, "meshes": meshes}


def run(ctx):
    import os, time, json, math
    import numpy as np
    from PIL import Image
    V = __import__("part_vision"); V.gl_setup()
    files = {f.name: f.path for f in ctx.inputs.get("in", [])}
    res = {}
    for n, p in files.items():
        if n.endswith(".glb"):
            res["glb_" + n] = _glb(p)
    xml = [p for n, p in files.items() if n.startswith("wind_turbine_") and n.endswith(".xml")][0]
    t0 = time.time()
    G = __import__("part_geom"); PT = __import__("part_turbine")
    PT.use(os.path.dirname(xml))
    res["use_s"] = round(time.time() - t0, 1)
    res["geom"] = {"H": G.TOWER_H, "R0": G.TOWER_R0, "R1": G.TOWER_R1, "HUB": G.HUB, "TIP_R": G.TIP_R, "BLADE_L": G.BLADE_L, "ROOT_R": G.ROOT_R,
                   "NACELLE": getattr(G, "NACELLE", None),
                   "frames": {p: {k: (np.round(v, 3).tolist() if hasattr(v, "shape") else v) for k, v in f.items()} for p, f in PT.A["frames"].items()},
                   "parts_tris": {p: int(len(t["T"])) for p, t in PT.A["tris"].items()},
                   "mats": [{k: (np.round(v, 3).tolist() if hasattr(v, "shape") else v) for k, v in m.items()} for m in PT.A["mats"]],
                   "tex": [list(t.shape) for t in PT.A["texs"]]}
    ctx.log("use %.1fs H %.2f hub %s tip %.1f" % (res["use_s"], G.TOWER_H, G.HUB, G.TIP_R))
    t0 = time.time()
    tex, found = G.make_turbine(2026)
    res["make_s"] = round(time.time() - t0, 1)
    res["defects"] = [{k: d[k] for k in ("id", "kind", "part", "u", "v", "size_m", "centre")} for d in found]
    res["patches"] = [[p["part"], list(p["img"].shape)] for p in tex["patches"]]
    ctx.log("make %.1fs: %d defects, %d patches" % (res["make_s"], len(found), len(tex["patches"])))
    Rn = __import__("part_render")
    Si = __import__("part_site")
    import tempfile
    picks = [d for d in found if d["part"] == "tower"][:2] + [d for d in found if d["part"] != "tower"][:2]
    def clean(flip):
        PT.FLIP_T = flip
        out = []
        for p in tex["patches"]:
            q = dict(p); q["img"] = np.clip(PT.colour(p["UV"], p["M"]).reshape(p["base"].shape), 0, 1); out.append(q)
        return {"patches": out}
    variants = [("bare", {"patches": []}), ("clean_noflip", clean(False)), ("clean_flip", clean(True))]
    imgs = {}
    for name, tx in variants:
        cam = Rn.Camera(tempfile.mkdtemp(prefix="scene_" + name), tx, w=960, h=540, sun=Si.SUN_DIR)
        for i, d in enumerate(picks):
            c = np.array(d["centre"]); n = np.array(d["normal"])
            pos = c + n * 7 + np.array([0, 0, 0.5])
            cam.place(pos, c - pos, fovy=24)
            imgs[(name, i)] = cam.raw().astype(np.float32)
            if i in (0, 2):
                Image.fromarray(imgs[(name, i)].astype(np.uint8)).save(ctx.output("files", "%s_%d.jpg" % (name, i)), quality=88)
    res["flip_test"] = {}
    for i in range(len(picks)):
        for name in ("clean_noflip", "clean_flip"):
            dimg = np.abs(imgs[(name, i)] - imgs[("bare", i)]).sum(2)
            res["flip_test"]["%s_%d" % (name, i)] = [round(float(dimg.mean()), 3), round(float(np.percentile(dimg, 99)), 1)]
    ctx.log(json.dumps(res["flip_test"]))
    PT.FLIP_T = False
    Mi = __import__("part_mission")
    W = Mi.plan(rng=np.random.default_rng(3))
    tree = Mi._surfaces()
    P = np.array([w["p"] for w in W]); dd = tree.query(P)[0]
    res["plan"] = {"n": len(W), "len_m": round(Mi.plan_length(W)), "min_s": round(Mi.plan_time(W) / 60, 1),
                   "clear": {part: round(float(dd[[w["part"] == part for w in W]].min()), 2) for part in set(w["part"] for w in W)}}
    cov = Si.Coverage()
    res["cov_bytes"] = len(json.dumps(cov.message()))
    res["frames_bytes"] = len(json.dumps(G.PART_FRAMES))
    ctx.write_json("result", "probe2.json", res)
    ctx.log(json.dumps(res["plan"]))
    return {"use_s": res["use_s"], "make_s": res["make_s"]}
