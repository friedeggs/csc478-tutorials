"""Given code for Tutorial 11 (2026-11-26, 3D Gaussian Splatting vs NeRF).

The scene is a snowman (with mittens, a gift box and a candy cane) written as a signed distance field of
35 primitives, Lambert-shaded under a fixed light (the same colour from every view). It is reconstructed
two ways from the same photos:

    3D Gaussian splatting   an explicit list of Gaussians (mean, scale, rotation, opacity, colour),
                            projected to 2D ellipses, depth-sorted and alpha-composited (splat)
    NeRF                    a network F(x) = (sigma, c), volume-rendered along each ray (NeRFFit)

Both use the same compositing sum C = sum_i T_i alpha_i c_i + T_end c_bg; they differ in where the
alphas come from. Here: the scene and its exact render (render_truth), cameras, the splatting renderer
with every intermediate kept (for the step-by-step views), the Gaussian optimizer (GSFit), the NeRF,
and the floater test (distance of a Gaussian or of density from the true surface).
"""
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch

import nerf_lib

torch.set_grad_enabled(False)          # turned on only where we train

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
BG = np.array([0.36, 0.42, 0.49])       # blue-grey slate
LIGHT = np.array([0.35, 0.85, 0.55]) / np.linalg.norm([0.35, 0.85, 0.55])
CENTER = np.array([0.0, -0.15, 0.0])    # the orbit centre
BOX_LO = np.array([-0.95, -1.12, -0.75])    # a box around the snowman (seeding, NeRF)
BOX_HI = np.array([1.0, 0.85, 0.75])
DIST, FOV = 3.7, 38.0


# ---------------------------------------------------------------- rotations

def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def frame_from_axis(u):
    """Rotation whose second column (local y) is the unit vector u."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 0, 1.0])
    x = np.cross(u, a)
    x /= np.linalg.norm(x)
    z = np.cross(x, u)
    return np.stack([x, u, z], axis=1)


# ---------------------------------------------------------------- the snowman

WHITE = (0.95, 0.95, 0.93)
SNOW = (0.86, 0.90, 0.96)
COAL = (0.07, 0.07, 0.08)
RED = (0.82, 0.10, 0.14)
TWIG = (0.42, 0.26, 0.14)
MITTEN = (0.10, 0.45, 0.22)
GIFT = (0.42, 0.80, 0.22)
CARROT = (0.96, 0.50, 0.10)

HEAD_C = np.array([0.0, 0.39, 0.0])
HEAD_R = 0.19
MID_C = np.array([0.0, 0.0, 0.0])
MID_R = 0.27


def on_sphere(c, r, x, y, sink=0.4, size=0.0):
    """Point on the front of a sphere at offsets x, y (pushed in by sink * size)."""
    z = math.sqrt(max(r * r - x * x - y * y, 0.0))
    n = np.array([x, y, z]) / r
    return c + n * (r - sink * size)


# candy cane: a straight shaft leaning 5 degrees towards the snowman, a half-torus hook and a short tip
CANE_R = 0.05
CANE_LEN = 1.45
CANE_BASE = np.array([0.70, -0.86, 0.12])
CANE_U = np.array([-math.sin(math.radians(5)), math.cos(math.radians(5)), 0.0])
CANE_TOP = CANE_BASE + CANE_LEN * CANE_U
CANE_X = np.array([CANE_U[1], -CANE_U[0], 0.0])          # outward, away from the snowman
CANE_F = np.stack([CANE_X, CANE_U, np.cross(CANE_X, CANE_U)], 1)
HOOK_R = 0.15
HOOK_C = CANE_TOP + HOOK_R * CANE_X
CANE_TIP = CANE_TOP + 2 * HOOK_R * CANE_X - 0.10 * CANE_U
STRIPE_PITCH = 0.17


def cane_colour(p):
    """Helical red / white stripes: phase = arc length / pitch + angle around the tube / 2 pi."""
    q = (p - CANE_BASE) @ CANE_F                          # x outward, y along the shaft, z
    s = q[:, 1]
    ang = np.arctan2(q[:, 2], q[:, 0])
    h = (p - HOOK_C) @ CANE_F                             # hook frame: centre of the bend
    phi = np.arctan2(h[:, 1], -h[:, 0])                   # 0 at the top of the shaft, pi at the tip
    on_hook = (h[:, 1] > 0) & (s > CANE_LEN - 1e-3)
    radial = np.stack([-np.cos(phi), np.sin(phi), np.zeros_like(phi)], 1)
    rr = (h * radial).sum(1) - HOOK_R
    s = np.where(on_hook, CANE_LEN + HOOK_R * phi, s)
    ang = np.where(on_hook, np.arctan2(h[:, 2], rr), ang)
    tip = (h[:, 1] <= 0) & (h[:, 0] > 0) & (q[:, 1] > 1.2)  # the short tip hanging down
    s = np.where(tip, CANE_LEN + HOOK_R * math.pi - h[:, 1], s)
    red = np.mod(s / STRIPE_PITCH + ang / (2 * math.pi), 1.0) < 0.42
    return np.where(red[:, None], np.array(RED), np.array(WHITE))


# gift box held in the left mitten
GIFT_C = np.array([-0.58, -0.40, 0.19])
GIFT_R = rot('y', 25)
GIFT_H = np.array([0.16, 0.13, 0.16])
GIFT_TOP = GIFT_C + GIFT_R @ np.array([0, GIFT_H[1], 0])

L_HAND = np.array([-0.56, -0.17, 0.16])
R_HAND = CANE_BASE + 0.73 / CANE_U[1] * CANE_U + np.array([-0.005, 0, 0.015])   # gripping the cane

PARTS = [
    dict(name='snow', kind='ell', c=(0.0, -0.95, 0.0), R=np.eye(3), radii=(0.85, 0.14, 0.65), color=SNOW, lv=0),
    dict(name='bottom', kind='sphere', c=(0.0, -0.52, 0.0), radius=0.36, color=WHITE, lv=0),
    dict(name='middle', kind='sphere', c=tuple(MID_C), radius=MID_R, color=WHITE, lv=0),
    dict(name='head', kind='sphere', c=tuple(HEAD_C), radius=HEAD_R, color=WHITE, lv=0),
    dict(name='brim', kind='cyl', c=(0.0, 0.555, 0.0), R=rot('z', 6), radius=0.21, half=0.018, round=0.008,
         color=COAL, lv=0, n=[0, 6, 8]),
    dict(name='crown', kind='cyl', c=(-0.013, 0.675, 0.0), R=rot('z', 6), radius=0.13, half=0.12, round=0.01,
         color=COAL, lv=0, n=[0, 0, 0]),
    dict(name='carrot', kind='cone', c=tuple(HEAD_C + np.array([0, -0.01, 0.15])),
         R=frame_from_axis((0, -0.12, 1)), radius=0.042, height=0.24, color=CARROT, lv=0, n=[1, 2, 3]),
    dict(name='scarf', kind='torus', c=(0.0, 0.215, 0.0), R=np.eye(3), major=0.165, minor=0.05, color=RED, lv=1,
         n=[0, 4, 8]),
    dict(name='scarf tail', kind='box', c=(0.10, 0.05, 0.255), R=rot('z', -12) @ rot('x', -14),
         half=(0.048, 0.13, 0.02), round=0.01, color=RED, lv=1, n=[0, 1, 1]),
    dict(name='left arm', kind='capsule', a=np.array([-0.22, 0.05, 0.02]), b=L_HAND, radius=0.022, color=TWIG,
         lv=1, n=[0, 1, 2]),
    dict(name='right arm', kind='capsule', a=np.array([0.22, 0.05, 0.02]), b=R_HAND, radius=0.022, color=TWIG,
         lv=1, n=[0, 1, 2]),
    dict(name='left twig', kind='capsule', a=np.array([-0.40, -0.05, 0.08]), b=np.array([-0.47, 0.06, 0.10]),
         radius=0.014, color=TWIG, lv=2, n=[0, 0, 1]),
    dict(name='right twig', kind='capsule', a=np.array([0.43, -0.04, 0.07]), b=np.array([0.48, 0.07, 0.04]),
         radius=0.014, color=TWIG, lv=2, n=[0, 0, 1]),
    dict(name='left mitten', kind='ell', c=tuple(L_HAND), R=rot('z', 30), radii=(0.07, 0.085, 0.06),
         color=MITTEN, lv=1),
    dict(name='left thumb', kind='ell', c=tuple(L_HAND + np.array([0.04, 0.03, 0.05])), R=rot('z', 30),
         radii=(0.025, 0.04, 0.025), color=MITTEN, lv=2),
    dict(name='right mitten', kind='ell', c=tuple(R_HAND), R=rot('z', -10), radii=(0.08, 0.09, 0.08),
         color=MITTEN, lv=1),
    dict(name='right thumb', kind='ell', c=tuple(R_HAND + np.array([-0.05, 0.04, 0.06])), R=rot('z', -30),
         radii=(0.025, 0.04, 0.025), color=MITTEN, lv=2),
    dict(name='gift', kind='box', c=tuple(GIFT_C), R=GIFT_R, half=tuple(GIFT_H), round=0.012, color=GIFT, lv=1,
         n=[0, 1, 2]),
    dict(name='ribbon x', kind='box', c=tuple(GIFT_C), R=GIFT_R,
         half=(GIFT_H[0] + 0.006, GIFT_H[1] + 0.006, 0.028), round=0.004, color=RED, lv=2, n=[0, 0, 1]),
    dict(name='ribbon z', kind='box', c=tuple(GIFT_C), R=GIFT_R,
         half=(0.028, GIFT_H[1] + 0.007, GIFT_H[2] + 0.007), round=0.004, color=RED, lv=2, n=[0, 0, 1]),
    dict(name='bow left', kind='torus', c=tuple(GIFT_TOP + GIFT_R @ np.array([-0.045, 0.035, 0])),
         R=GIFT_R @ rot('z', 35) @ rot('x', 90), major=0.04, minor=0.014, color=RED, lv=2, n=[0, 0, 1]),
    dict(name='bow right', kind='torus', c=tuple(GIFT_TOP + GIFT_R @ np.array([0.045, 0.035, 0])),
         R=GIFT_R @ rot('z', -35) @ rot('x', 90), major=0.04, minor=0.014, color=RED, lv=2, n=[0, 0, 1]),
    dict(name='cane', kind='capsule', a=CANE_BASE, b=CANE_TOP, radius=CANE_R, color=cane_colour, lv=1,
         n=[0, 2, 9]),
    dict(name='hook', kind='hook', c=tuple(HOOK_C), R=CANE_F, major=HOOK_R, minor=CANE_R, color=cane_colour, lv=1,
         n=[0, 2, 4]),
    dict(name='cane tip', kind='capsule', a=CANE_TOP + 2 * HOOK_R * CANE_X, b=CANE_TIP, radius=CANE_R,
         color=cane_colour, lv=2, n=[0, 0, 1]),
]
for sx in (-1, 1):
    PARTS.append(dict(name='eye', kind='sphere', radius=0.027, color=COAL, lv=1,
                      c=tuple(on_sphere(HEAD_C, HEAD_R, 0.068 * sx, 0.055, size=0.027))))
for x in np.linspace(-0.085, 0.085, 5):
    PARTS.append(dict(name='smile', kind='sphere', radius=0.02, color=COAL, lv=2,
                      c=tuple(on_sphere(HEAD_C, HEAD_R, x, -0.095 + 4.5 * x * x, size=0.02))))
for y in (0.13, 0.02, -0.09):
    PARTS.append(dict(name='button', kind='sphere', radius=0.03, color=COAL, lv=2,
                      c=tuple(on_sphere(MID_C, MID_R, 0.0, y, size=0.03))))


def part_colour(part, p):
    c = part['color']
    return c(p) if callable(c) else np.tile(np.asarray(c, float), (len(p), 1))


def _local(p, part):
    return (p - np.asarray(part['c'])) @ part['R']


def part_sdf(p, part):
    k = part['kind']
    if k == 'sphere':
        return np.linalg.norm(p - np.asarray(part['c']), axis=-1) - part['radius']
    if k == 'capsule':
        a, b = part['a'], part['b']
        pa, ba = p - a, b - a
        h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
        return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - part['radius']
    q = _local(p, part)
    if k == 'ell':
        r = np.asarray(part['radii'])
        k0 = np.linalg.norm(q / r, axis=-1)
        k1 = np.linalg.norm(q / r ** 2, axis=-1)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
    if k == 'torus':
        rq = np.hypot(q[..., 0], q[..., 2]) - part['major']
        return np.hypot(rq, q[..., 1]) - part['minor']
    if k == 'hook':      # half torus in the local xy-plane, the half with y >= 0 (iq's capped torus)
        x, y, z = np.abs(q[..., 0]), q[..., 1], q[..., 2]
        kk = np.where(y > 0, np.hypot(x, y), x)
        ra = part['major']
        return np.sqrt(np.maximum(x * x + y * y + z * z + ra * ra - 2 * ra * kk, 0)) - part['minor']
    if k == 'box':
        rr = part['round']
        dq = np.abs(q) - np.asarray(part['half']) + rr
        return np.linalg.norm(np.maximum(dq, 0), axis=-1) + np.minimum(dq.max(-1), 0) - rr
    if k == 'cyl':
        rr = part['round']
        dx = np.hypot(q[..., 0], q[..., 2]) - part['radius'] + rr
        dy = np.abs(q[..., 1]) - part['half'] + rr
        return (np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) - rr)
    if k == 'cone':      # base on local y = 0, apex at y = height (iq's capped cone)
        r, H = part['radius'], part['height']
        qx, y = np.hypot(q[..., 0], q[..., 2]), q[..., 1] - H / 2
        h, r1, r2 = H / 2, r, 0.0
        k1 = np.array([r2, h])
        k2 = np.array([r2 - r1, 2 * h])
        ca = np.stack([qx - np.minimum(qx, np.where(y < 0, r1, r2)), np.abs(y) - h], -1)
        qq = np.stack([qx, y], -1)
        t = np.clip(((k1 - qq) @ k2) / (k2 @ k2), 0, 1)
        cb = qq - k1 + t[..., None] * k2
        s = np.where((cb[..., 0] < 0) & (ca[..., 1] < 0), -1.0, 1.0)
        return s * np.sqrt(np.minimum((ca ** 2).sum(-1), (cb ** 2).sum(-1)))
    raise ValueError(k)


def scene_sdf(p):
    d = np.stack([part_sdf(p, q) for q in PARTS], -1)
    return d.min(-1), d.argmin(-1)


def albedo_at(p):
    _, idx = scene_sdf(p)
    out = np.zeros((len(p), 3))
    for k in np.unique(idx):
        m = idx == k
        out[m] = part_colour(PARTS[k], p[m])
    return out


def sdf_normal(p, e=1e-4):
    g = np.stack([scene_sdf(p + e * np.eye(3)[k])[0] - scene_sdf(p - e * np.eye(3)[k])[0] for k in range(3)], -1)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)


def shaded_colour(p, nrm):
    """Albedo times Lambert shading under the fixed light: the same from every view."""
    return np.clip(albedo_at(p) * (0.55 + 0.50 * np.clip(nrm @ LIGHT, 0, 1))[:, None], 0, 1)


# ---------------------------------------------------------------- cameras

class Camera:
    """Pinhole camera looking at `target`. Pixel (u, v) = (column, row); z = depth along the view axis."""

    def __init__(self, eye, target=CENTER, fov=FOV):
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, (0, 1, 0))
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, (0, 0, 1))
        r /= np.linalg.norm(r)
        self.R = np.stack([r, np.cross(r, f), f])      # rows: right, up, forward
        self.target = np.asarray(target, float)
        self.fov = fov

    def focal(self, w, h):
        return 0.5 * min(w, h) / math.tan(math.radians(self.fov) / 2)

    def dirs(self, w, h):
        fl = self.focal(w, h)
        j, i = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        d = ((j - w / 2) / fl)[..., None] * self.R[0] - ((i - h / 2) / fl)[..., None] * self.R[1] + self.R[2]
        return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)

    def ray(self, u, v, w, h):
        fl = self.focal(w, h)
        d = (u - w / 2) / fl * self.R[0] - (v - h / 2) / fl * self.R[1] + self.R[2]
        return self.eye.copy(), d / np.linalg.norm(d)

    def project(self, X, w, h):
        Xc = (np.asarray(X, float) - self.eye) @ self.R.T
        z = Xc[..., 2]
        zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
        fl = self.focal(w, h)
        return w / 2 + fl * Xc[..., 0] / zs, h / 2 - fl * Xc[..., 1] / zs, z

    def unproject(self, u, v, z, w, h):
        """The world point at pixel (u, v) and view depth z."""
        fl = self.focal(w, h)
        return self.eye + z * ((u - w / 2) / fl * self.R[0] - (v - h / 2) / fl * self.R[1] + self.R[2])


def orbit_camera(az, el, dist=DIST, fov=FOV):
    a, e = math.radians(az), math.radians(el)
    return Camera(CENTER + dist * np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)]),
                  CENTER, fov)


TRAIN_VIEWS = [(a, e) for e in (10, 40) for a in range(0, 360, 30)]
HELD_VIEWS = [(15, 25), (135, 5), (255, 55)]
PHOTO_RES = 96


# ---------------------------------------------------------------- the exact render (ground truth)

def trace(o, d, steps=160):
    """Sphere-trace rays (o (3,) or (n, 3), d (n, 3)) to the snowman: t, hit."""
    n = d.shape[0]
    o = np.broadcast_to(o, d.shape)
    oc = o - CENTER
    b = (d * oc).sum(-1)
    disc = b ** 2 - ((oc * oc).sum(-1) - 1.4 ** 2)
    sq = np.sqrt(np.maximum(disc, 0))
    t = np.maximum(-b - sq, 0)
    tfar = -b + sq
    hit = np.zeros(n, bool)
    alive = np.nonzero(disc > 0)[0]
    for _ in range(steps):
        if alive.size == 0:
            break
        s, _ = scene_sdf(o[alive] + t[alive, None] * d[alive])
        t[alive] += s * 0.9
        done = s < 2e-4
        hit[alive[done]] = True
        alive = alive[~done & (t[alive] < tfar[alive])]
    return t, hit


def render_truth(cam, w, h=None, ss=1, depth=False):
    """The exact snowman from `cam`: image (h, w, 3) (and view depth, inf where empty)."""
    h = h or w
    W, H = w * ss, h * ss
    d = cam.dirs(W, H)
    t, hit = trace(cam.eye, d)
    img = np.tile(BG, (W * H, 1))
    i = np.nonzero(hit)[0]
    p = cam.eye + t[i, None] * d[i]
    img[i] = shaded_colour(p, sdf_normal(p))
    img = img.reshape(H, W, 3).reshape(h, ss, w, ss, 3).mean((1, 3))
    if not depth:
        return img
    z = np.full(W * H, np.inf)
    z[i] = t[i] * (d[i] @ cam.R[2])
    return img, z.reshape(H, W)[::ss, ::ss]


def truth_pixel(cam, u, v, w, h):
    """Colour of the exact snowman at one pixel (the eyedropper), or None for the background."""
    o, d = cam.ray(u, v, w, h)
    t, hit = trace(o, d[None])
    if not hit[0]:
        return None
    p = o + t[0] * d
    return shaded_colour(p[None], sdf_normal(p[None]))[0]


class TruthWorker:
    """Renders the exact snowman for the latest requested view in a background thread."""

    def __init__(self, keep=24):
        self.cache, self.keep = {}, keep
        self.want = None
        self.lock = threading.Lock()
        self.wake = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def request(self, key, cam, w, h):
        with self.lock:
            if key not in self.cache:
                self.want = (key, cam, w, h)
                self.wake.set()

    def get(self, key):
        with self.lock:
            return self.cache.get(key)

    def _run(self):
        while True:
            self.wake.wait()
            with self.lock:
                job, self.want = self.want, None
                self.wake.clear()
            if job is None:
                continue
            key, cam, w, h = job
            img = render_truth(cam, w, h)
            with self.lock:
                self.cache[key] = img
                while len(self.cache) > self.keep:
                    self.cache.pop(next(iter(self.cache)))


# ---------------------------------------------------------------- photos

def load_photos(path=None):
    """The 24 training and 3 held-out photos (render them with notes/11-make-assets.py)."""
    path = Path(path or ASSETS / 'gs_snowman_views.npz')
    if path.exists():
        z = np.load(path)
        return z['train'].astype(np.float32) / 255, z['held'].astype(np.float32) / 255
    train = np.stack([render_truth(orbit_camera(a, e), PHOTO_RES, ss=2) for a, e in TRAIN_VIEWS])
    held = np.stack([render_truth(orbit_camera(a, e), PHOTO_RES, ss=2) for a, e in HELD_VIEWS])
    return train.astype(np.float32), held.astype(np.float32)


def nearest_view(cam, views=TRAIN_VIEWS):
    """Index of the training view whose direction is closest to `cam`'s."""
    f = cam.R[2]
    best = [(-(orbit_camera(a, e).R[2] @ f), i) for i, (a, e) in enumerate(views)]
    return min(best)[1]


def psnr(mse):
    return 99.0 if mse <= 1e-10 else -10 * math.log10(mse)


# ---------------------------------------------------------------- Gaussians

OMAX_HAND = 4.0      # Tab 1: opacity up to 4, alpha = min(0.99, o G) saturates in a flat core
OMAX_FIT = 1.0       # Tabs 2-3: the paper's range
ALPHA_MIN = 1 / 255  # as in 3DGS: smaller alphas are skipped (so a pixel touches few Gaussians)
LOWPASS = 0.3        # px^2 added to every 2D covariance (anti-aliasing, as in 3DGS)
NEAR = 0.2

PALETTE = [('snow', 0.85 * np.array(WHITE)), ('coal', 0.85 * np.array(COAL)),
           ('carrot', 0.85 * np.array(CARROT)), ('red', 0.85 * np.array(RED)), ('twig', 0.85 * np.array(TWIG)),
           ('mitten', 0.85 * np.array(MITTEN)), ('gift', 0.85 * np.array(GIFT)),
           ('mound', 0.85 * np.array(SNOW))]


def quat_to_R(q):
    """Unit quaternions (w, x, y, z) (N, 4) -> rotation matrices (N, 3, 3), torch or numpy."""
    if isinstance(q, np.ndarray):
        return quat_to_R(torch.tensor(q, dtype=torch.float64)).numpy()
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def R_to_quat(R):
    R = np.asarray(R, float).reshape(-1, 3, 3)
    qs = []
    for M in R:
        tr = np.trace(M)
        if tr > 0:
            s = 2 * math.sqrt(tr + 1)
            q = [0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s]
        else:
            i = int(np.argmax(np.diag(M)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2 * math.sqrt(1 + M[i, i] - M[j, j] - M[k, k])
            q = [0.0] * 4
            q[0] = (M[k, j] - M[j, k]) / s
            q[1 + i] = 0.25 * s
            q[1 + j] = (M[j, i] + M[i, j]) / s
            q[1 + k] = (M[k, i] + M[i, k]) / s
        qs.append(q)
    q = np.array(qs).reshape(-1, 4)
    return q * np.where(q[:, :1] < 0, -1, 1)


def axis_angle(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def rotation_between(a, b):
    """The smallest rotation taking unit vector a to unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        return axis_angle(p, 180)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class Gaussians:
    """An explicit list of N Gaussians: mean (N, 3), rotation as a quaternion (N, 4), scale = the standard
    deviations along the three rotated axes (N, 3), colour (N, 3) in [0, 1], opacity (N,) in (0, omax)."""

    def __init__(self, mean=None, quat=None, scale=None, color=None, opacity=None, omax=OMAX_HAND):
        z = lambda k: np.zeros((0, k)) if k else np.zeros(0)
        self.mean = np.asarray(mean if mean is not None else z(3), float).reshape(-1, 3)
        self.quat = np.asarray(quat if quat is not None else z(4), float).reshape(-1, 4)
        self.scale = np.asarray(scale if scale is not None else z(3), float).reshape(-1, 3)
        self.color = np.asarray(color if color is not None else z(3), float).reshape(-1, 3)
        self.opacity = np.asarray(opacity if opacity is not None else z(0), float).reshape(-1)
        self.omax = omax

    FIELDS = ('mean', 'quat', 'scale', 'color', 'opacity')

    def __len__(self):
        return len(self.mean)

    def copy(self):
        return Gaussians(*(getattr(self, f).copy() for f in self.FIELDS), omax=self.omax)

    def R(self):
        return quat_to_R(self.quat) if len(self) else np.zeros((0, 3, 3))

    def add(self, mean, R=None, scale=(0.08, 0.08, 0.08), color=(0.8, 0.8, 0.8), opacity=None):
        """Append one Gaussian; returns its index."""
        row = lambda x, k: np.asarray(x, float).reshape(1, k)
        self.mean = np.concatenate([self.mean, row(mean, 3)])
        self.quat = np.concatenate([self.quat, R_to_quat(np.eye(3) if R is None else R)])
        self.scale = np.concatenate([self.scale, row(scale, 3)])
        self.color = np.concatenate([self.color, row(color, 3)])
        self.opacity = np.append(self.opacity, 0.75 * self.omax if opacity is None else float(opacity))
        return len(self) - 1

    def remove(self, idx):
        keep = np.ones(len(self), bool)
        keep[np.atleast_1d(idx)] = False
        for f in self.FIELDS:
            setattr(self, f, getattr(self, f)[keep])

    def extend(self, other):
        for f in self.FIELDS:
            setattr(self, f, np.concatenate([getattr(self, f), getattr(other, f)]))

    def with_omax(self, omax):
        g = self.copy()
        g.omax = omax
        g.opacity = np.minimum(g.opacity, 0.99 * omax)
        return g

    def set_R(self, i, R):
        self.quat[i] = R_to_quat(R)[0]

    def tensors(self):
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        return t(self.mean), quat_to_R(t(self.quat)) if len(self) else torch.zeros(0, 3, 3), t(self.scale), \
            t(self.color), t(self.opacity)

    def n_params(self):
        return 14 * len(self)

    def save(self, path):
        np.savez(path, **{f: getattr(self, f) for f in self.FIELDS}, omax=self.omax)

    @staticmethod
    def load(path):
        z = np.load(path)
        return Gaussians(*(z[f] for f in Gaussians.FIELDS), omax=float(z['omax']))


# ---------------------------------------------------------------- hand-placed starts

K_EDGE = 0.5


def gaussians_for(part, level):
    """List of (mean, R, sigma(3)) for one part at level 0 (coarsest), 1, 2. A part appears from level
    part['lv'] on; part['n'][level] sets how many Gaussians its chain / ring / grid uses."""
    if level < part['lv']:
        return []
    n = part.get('n', [1, 1, 1])[level]
    out = []
    k = part['kind']
    if k == 'ell':
        out.append((np.asarray(part['c']), part['R'], K_EDGE * np.asarray(part['radii'])))
    elif k == 'sphere':
        out.append((np.asarray(part['c']), np.eye(3), K_EDGE * part['radius'] * np.ones(3)))
    elif k == 'capsule':
        a, b, r = part['a'], part['b'], part['radius']
        L = np.linalg.norm(b - a)
        F = frame_from_axis(b - a)
        for j in range(n):
            out.append((a + (b - a) * (j + 0.5) / n, F, K_EDGE * np.array([r, 0.5 * L / n + 0.4 * r, r])))
    elif k in ('torus', 'hook'):
        R0, r = part['major'], part['minor']
        span = 2 * math.pi if k == 'torus' else math.pi
        for j in range(n):
            ph = span * (j + 0.5) / n
            half = R0 * span / (2 * n)
            if k == 'torus':           # ring in the local xz-plane
                lp = np.array([R0 * math.cos(ph), 0, R0 * math.sin(ph)])
                Rl = np.stack([[math.cos(ph), 0, math.sin(ph)], [0, 1, 0], [-math.sin(ph), 0, math.cos(ph)]], 1)
                sig = K_EDGE * np.array([r, r, half + 0.4 * r])
            else:                      # half ring in the local xy-plane, y >= 0, from x = -R0 to x = +R0
                lp = np.array([-R0 * math.cos(ph), R0 * math.sin(ph), 0])
                Rl = np.stack([[-math.cos(ph), math.sin(ph), 0], [math.sin(ph), math.cos(ph), 0], [0, 0, 1]], 1)
                sig = K_EDGE * np.array([r, half + 0.4 * r, r])
            out.append((np.asarray(part['c']) + part['R'] @ lp, part['R'] @ Rl, sig))
    elif k == 'box':
        hb = np.asarray(part['half'])
        for idx in np.ndindex(n, n, n):
            lp = hb * (2 * (np.array(idx) + 0.5) / n - 1)
            out.append((np.asarray(part['c']) + part['R'] @ lp, part['R'], K_EDGE * hb / n * 1.08))
    elif k == 'cyl':
        Rd, h, c, Rp = part['radius'], part['half'], np.asarray(part['c']), part['R']
        if n == 0:
            out.append((c, Rp, K_EDGE * np.array([Rd, h, Rd])))
        else:
            inner = Rd * 0.55
            out.append((c, Rp, K_EDGE * np.array([inner, h, inner])))
            for j in range(n):
                ph = 2 * math.pi * j / n
                rad = 0.5 * (inner + Rd) + 0.03
                lp = np.array([rad * math.cos(ph), 0, rad * math.sin(ph)])
                Rl = np.stack([[math.cos(ph), 0, math.sin(ph)], [0, 1, 0], [-math.sin(ph), 0, math.cos(ph)]], 1)
                sig = K_EDGE * np.array([0.5 * (Rd - inner) + 0.02, h, rad * math.sin(math.pi / n) + 0.02])
                out.append((c + Rp @ lp, Rp @ Rl, sig))
    elif k == 'cone':
        r, H, c, Rp = part['radius'], part['height'], np.asarray(part['c']), part['R']
        for j in range(n):
            y0, y1 = H * j / n, H * (j + 1) / n
            rm = r * (1 - (y0 + y1) / (2 * H))
            yc = 0.5 * (y0 + y1) - (0.06 * H if n == 1 else 0)
            out.append((c + Rp @ np.array([0, yc, 0]), Rp,
                        K_EDGE * np.array([rm, 0.5 * (y1 - y0) + 0.25 * rm, rm])))
    return out


def _edge_k(omax):
    """sigma = k * semi-axis puts the alpha = 0.5 contour of a Gaussian with opacity 0.99 omax on the surface."""
    return 1 / math.sqrt(2 * math.log(1.98 * omax))


def hand_gaussians(level, omax=OMAX_HAND):
    """The instructor's hand-placed start: level 0 = 7 Gaussians (balls, hat, carrot, mound),
    level 1 = 30 (plus arms, mittens, scarf, gift, cane, eyes), level 2 = 72 (plus the details)."""
    global K_EDGE
    K_EDGE = _edge_k(omax)
    gs = [g for p in PARTS for g in gaussians_for(p, level)]
    mean = np.array([g[0] for g in gs])
    return Gaussians(mean, R_to_quat(np.array([g[1] for g in gs])), np.array([g[2] for g in gs]),
                     0.85 * albedo_at(mean), np.full(len(gs), 0.99 * omax), omax=omax)


# ---------------------------------------------------------------- splatting

def project(cam, w, h, mean, R, scale):
    """EWA projection (torch): pixel centres u, v, view depth z and 2D covariances
    Sigma' = J W Sigma W^T J^T + lowpass I, with Sigma = R S S^T R^T."""
    Rc = torch.tensor(cam.R, dtype=torch.float32)
    eye = torch.tensor(cam.eye, dtype=torch.float32)
    Xc = (mean - eye) @ Rc.T
    x, y, z = Xc.unbind(-1)
    zs = z.clamp(min=1e-3)
    fl = cam.focal(w, h)
    u = w / 2 + fl * x / zs
    v = h / 2 - fl * y / zs
    zero = torch.zeros_like(zs)
    J = torch.stack([torch.stack([fl / zs, zero, -fl * x / zs ** 2], -1),
                     torch.stack([zero, -fl / zs, fl * y / zs ** 2], -1)], 1)
    S3 = R @ torch.diag_embed(scale ** 2) @ R.transpose(1, 2)
    JW = J @ Rc
    M = JW @ S3 @ JW.transpose(1, 2) + LOWPASS * torch.eye(2)
    return u, v, z, M


def splat(cam, w, h, G, bg=BG, keep=False, pix=None, chunk=12288, tensors=None):
    """Render Gaussians G from cam at w x h: project, sort front to back by depth, composite.

    alpha_i(p) = min(0.99, o_i exp(-1/2 d^T Sigma'_i^-1 d)), zero below 1/255
    C(p) = sum_i T_i alpha_i c_i + T_end bg,   T_i = prod_{j<i} (1 - alpha_j)

    Returns dict(img (h, w, 3), depth (h, w), cover (h, w)); with keep=True also the sorted order, u, v,
    z, cov and the alpha and T matrices (sorted Gaussians x pixels) for the step-by-step views.
    pix: optional (P, 2) pixel positions to render instead of the full grid (returns img (P, 3)).
    tensors: (mean, R, scale, color, opacity) torch tensors instead of G (for training)."""
    mean, R, scale, color, opac = tensors if tensors is not None else G.tensors()
    bgt = torch.tensor(np.asarray(bg), dtype=torch.float32)
    if pix is None:
        j, i = torch.meshgrid(torch.arange(w) + 0.5, torch.arange(h) + 0.5, indexing='xy')
        P = torch.stack([j.reshape(-1), i.reshape(-1)], -1)
    else:
        P = torch.as_tensor(np.asarray(pix), dtype=torch.float32).reshape(-1, 2)
    n = mean.shape[0]
    if n == 0:
        img = bgt.expand(P.shape[0], 3)
        out = dict(img=img, depth=torch.full((P.shape[0],), float('inf')), cover=torch.zeros(P.shape[0]),
                   order=torch.zeros(0, dtype=torch.long), n_front=0)
        return _shape(out, w, h, pix is None)
    u, v, z, M = project(cam, w, h, mean, R, scale)
    order = torch.argsort(z.detach())
    order = order[z.detach()[order] > NEAR]
    u, v, z, M, color, opac = u[order], v[order], z[order], M[order], color[order], opac[order]
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] ** 2
    a, b, c = M[:, 1, 1] / det, -M[:, 0, 1] / det, M[:, 0, 0] / det     # the conic Sigma'^-1
    if pix is None and not keep:
        out = _tiles(u, v, z, M, a, b, c, color, opac, w, h, bgt)
        out.update(order=order, n_front=len(order))
        return out
    imgs, deps, covs, alphas, Ts = [], [], [], [], []
    for s in range(0, P.shape[0], chunk if not keep else P.shape[0]):
        Q = P[s:s + chunk] if not keep else P
        du = Q[None, :, 0] - u[:, None]
        dv = Q[None, :, 1] - v[:, None]
        q = a[:, None] * du ** 2 + 2 * b[:, None] * du * dv + c[:, None] * dv ** 2
        al = (opac[:, None] * torch.exp(-0.5 * q)).clamp(max=0.99)
        al = torch.where(al >= ALPHA_MIN, al, torch.zeros_like(al))
        T = torch.cumprod(torch.cat([torch.ones(1, al.shape[1]), 1 - al], 0), 0)
        wgt = T[:-1] * al
        imgs.append(wgt.T @ color + T[-1][:, None] * bgt)
        cover = 1 - T[-1]
        covs.append(cover)
        deps.append(torch.where(cover > 1e-3, (wgt.T @ z) / cover.clamp(min=1e-6), torch.full_like(cover, float('inf'))))
        if keep:
            alphas.append(al)
            Ts.append(T)
    out = dict(img=torch.cat(imgs), depth=torch.cat(deps), cover=torch.cat(covs), order=order, n_front=len(order))
    if keep:
        out.update(u=u, v=v, z=z, cov=M, alpha=alphas[0], T=Ts[0], color=color, opacity=opac)
    return _shape(out, w, h, pix is None)


TILE = 16


def _tiles(u, v, z, M, a, b, c, color, opac, w, h, bgt):
    """Tile-based compositing as in 3DGS: each 16 x 16 tile only evaluates the Gaussians whose footprint
    (out to where alpha < 1/255) overlaps it, still in global depth order."""
    with torch.no_grad():
        lam = 0.5 * (M[:, 0, 0] + M[:, 1, 1]) + torch.sqrt(0.25 * (M[:, 0, 0] - M[:, 1, 1]) ** 2 + M[:, 0, 1] ** 2)
        r = torch.sqrt(2 * torch.log((opac.detach() / ALPHA_MIN).clamp(min=1.0)) * lam)
        nx, ny = -(-w // TILE), -(-h // TILE)
        ty, tx = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing='ij')
        x0, y0 = (tx.reshape(-1) * TILE).float(), (ty.reshape(-1) * TILE).float()
        ud, vd = u.detach()[:, None], v.detach()[:, None]
        rr = r[:, None]
        over = (ud + rr >= x0) & (ud - rr <= x0 + TILE) & (vd + rr >= y0) & (vd - rr <= y0 + TILE)
        counts = over.sum(0)
        K = max(int(counts.max()) if len(u) else 0, 1)
        idx = torch.argsort((~over).to(torch.int8), dim=0, stable=True)[:K]     # (K, tiles), depth order kept
        valid = torch.arange(K)[:, None] < counts[None]
        loc = torch.arange(TILE) + 0.5
        ly, lx = torch.meshgrid(loc, loc, indexing='ij')
        px = x0[:, None] + lx.reshape(1, -1)                                     # (tiles, 256)
        py = y0[:, None] + ly.reshape(1, -1)
    if len(u) == 0:
        idx = torch.zeros(1, nx * ny, dtype=torch.long)
        u, v, z, a, b, c = [torch.zeros(1)] * 6
        opac, color = torch.zeros(1), torch.zeros(1, 3)
    du = px[None] - u[idx][..., None]
    dv = py[None] - v[idx][..., None]
    q = a[idx][..., None] * du ** 2 + 2 * b[idx][..., None] * du * dv + c[idx][..., None] * dv ** 2
    al = (opac[idx][..., None] * torch.exp(-0.5 * q)).clamp(max=0.99)
    al = torch.where(valid[..., None] & (al >= ALPHA_MIN), al, torch.zeros_like(al))
    T = torch.cumprod(torch.cat([torch.ones_like(al[:1]), 1 - al], 0), 0)
    wgt = T[:-1] * al
    img = torch.einsum('ktp,ktc->tpc', wgt, color[idx]) + T[-1][..., None] * bgt
    cover = 1 - T[-1]
    dep = torch.einsum('ktp,kt->tp', wgt, z[idx])
    dep = torch.where(cover > 1e-3, dep / cover.clamp(min=1e-6), torch.full_like(cover, float('inf')))
    untile = lambda x: x.reshape(ny, nx, TILE, TILE, *x.shape[2:]).transpose(1, 2).reshape(
        ny * TILE, nx * TILE, *x.shape[2:])[:h, :w]
    return dict(img=untile(img), depth=untile(dep), cover=untile(cover), K=K)


def _shape(out, w, h, grid):
    if grid:
        out['img'] = out['img'].reshape(h, w, 3)
        out['depth'] = out['depth'].reshape(h, w)
        out['cover'] = out['cover'].reshape(h, w)
    return out


def partial_composite(sp, k, bg=BG):
    """The image after compositing the first k sorted Gaussians (front to back), and the remaining T."""
    al, T, col = sp['alpha'][:k], sp['T'], sp['color'][:k]
    wgt = T[:k] * al
    Tk = T[k]
    img = wgt.T @ col + Tk[:, None] * torch.tensor(np.asarray(bg), dtype=torch.float32)
    return img, Tk


def pixel_breakdown(cam, w, h, G, px, py, bg=BG):
    """Every Gaussian that touches pixel (px, py), front to back: index into G, depth z, Gaussian value
    g = exp(-1/2 d^T Sigma'^-1 d), opacity o, alpha, T before it, weight w = T alpha, colour, and the running
    colour C. Returns (rows, C, T_end)."""
    if len(G) == 0:
        return [], np.asarray(bg, float), 1.0
    mean, R, scale, color, opac = G.tensors()
    u, v, z, M = project(cam, w, h, mean, R, scale)
    order = torch.argsort(z)
    order = order[z[order] > NEAR]
    rows, T, C = [], 1.0, np.zeros(3)
    for i in order.tolist():
        Mi = M[i].double().numpy()
        d = np.array([px - float(u[i]), py - float(v[i])])
        q = float(d @ np.linalg.solve(Mi, d))
        g = math.exp(-0.5 * q)
        al = min(0.99, float(opac[i]) * g)
        if al < ALPHA_MIN:
            continue
        wgt = T * al
        C = C + wgt * G.color[i]
        rows.append(dict(i=i, z=float(z[i]), g=g, o=float(opac[i]), alpha=al, T=T, w=wgt, c=G.color[i].copy(),
                         C=C + (T - wgt) * np.asarray(bg)))
        T *= 1 - al
    return rows, C + T * np.asarray(bg), T


def ellipse_points(mu, cov, r=2.0, n=40):
    """Points on the 2D ellipse d^T cov^-1 d = r^2 (for drawing a footprint)."""
    vals, vecs = np.linalg.eigh(np.asarray(cov, float))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    circ = np.stack([np.cos(t), np.sin(t)], 1) * r * np.sqrt(np.maximum(vals, 1e-9))
    return np.asarray(mu) + circ @ vecs.T


def gaussian_grad_pixel(cam, w, h, G, px, py, target, bg=BG):
    """Gradient of one pixel's squared error with respect to every Gaussian parameter: returns per
    Gaussian the gradient of the mean (N, 3), and the norm of all its parameters' gradients (N,)."""
    mean, R, scale, color, opac = [t.clone() for t in G.tensors()]
    quat = torch.tensor(G.quat, dtype=torch.float32)
    with torch.enable_grad():
        ps = [mean.requires_grad_(), quat.requires_grad_(), scale.requires_grad_(), color.requires_grad_(),
              opac.requires_grad_()]
        out = splat(cam, w, h, None, bg, pix=[[px, py]], tensors=(mean, quat_to_R(quat), scale, color, opac))
        loss = ((out['img'][0] - torch.tensor(np.asarray(target), dtype=torch.float32)) ** 2).sum()
        grads = torch.autograd.grad(loss, ps, allow_unused=True)
    g = [torch.zeros_like(p) if gr is None else gr for p, gr in zip(ps, grads)]
    norm = torch.sqrt(sum((x.reshape(len(G), -1) ** 2).sum(1) for x in g))
    return g[0].numpy(), norm.numpy(), float(loss)


# ---------------------------------------------------------------- optimizing Gaussians

def photo_cams(views=TRAIN_VIEWS):
    return [orbit_camera(a, e) for a, e in views]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class GSFit:
    """Gradient descent on every Gaussian parameter against the training photos.

    Parameters: mean, quaternion, log scale, colour (sigmoid), opacity (omax * sigmoid). Each step renders
    `batch` random photos and takes an Adam step on L = mean |I_hat - I| (as 3DGS, without D-SSIM).
    add(k) seeds k new Gaussians where the error is largest; prune() removes nearly transparent ones."""

    LR = dict(mean=0.004, quat=0.01, scale=0.01, color=0.03, opacity=0.05)

    def __init__(self, G, photos, held=None, omax=OMAX_FIT, batch=1, seed=0):
        self.omax = omax
        self.photos = torch.tensor(np.asarray(photos), dtype=torch.float32)
        self.held = None if held is None else torch.tensor(np.asarray(held), dtype=torch.float32)
        self.cams = photo_cams()
        self.held_cams = photo_cams(HELD_VIEWS)
        self.res = self.photos.shape[1]
        self.batch = batch
        self.rng = np.random.default_rng(seed)
        self.k, self.losses, self.step_ms, self.pruned, self.added = 0, [], [], 0, 0
        self.held_hist = []                  # (step, compute seconds, held-out PSNR)
        self.compute = 0.0
        self._set(G.with_omax(omax))

    def _set(self, G, state=None):
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.p = dict(mean=t(G.mean), quat=t(G.quat), scale=t(np.log(np.maximum(G.scale, 1e-4))),
                      color=t(_logit(G.color)), opacity=t(_logit(G.opacity / self.omax)))
        for v in self.p.values():
            v.requires_grad_()
        self.opt = torch.optim.Adam([dict(params=[self.p[k]], lr=self.LR[k], name=k) for k in self.p], eps=1e-15)
        if state:
            for k, st in state.items():
                self.opt.state[self.p[k]] = st

    def gaussians(self):
        p = {k: v.detach() for k, v in self.p.items()}
        return Gaussians(p['mean'].numpy(), (p['quat'] / p['quat'].norm(dim=-1, keepdim=True)).numpy(),
                         p['scale'].exp().numpy(), torch.sigmoid(p['color']).numpy(),
                         (self.omax * torch.sigmoid(p['opacity'])).numpy(), omax=self.omax)

    def tensors(self):
        p = self.p
        return (p['mean'], quat_to_R(p['quat']), p['scale'].exp(), torch.sigmoid(p['color']),
                self.omax * torch.sigmoid(p['opacity']))

    def __len__(self):
        return self.p['mean'].shape[0]

    def step(self, n=1):
        for _ in range(n):
            t0 = time.perf_counter()
            if len(self) == 0:
                return
            with torch.enable_grad():
                ts = self.tensors()
                loss = 0
                for idx in self.rng.choice(len(self.cams), self.batch, replace=False):
                    out = splat(self.cams[idx], self.res, self.res, None, tensors=ts)
                    loss = loss + (out['img'] - self.photos[idx]).abs().mean()
                loss = loss / self.batch
                self.photo_loss = float(loss.detach())
                loss = loss + self.regularize(ts, idx, out)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            self.k += 1
            self.losses.append(float(loss))
            dt = time.perf_counter() - t0
            self.compute += dt
            self.step_ms.append(1000 * dt)
            if self.k % 50 == 0:
                self.prune()

    def regularize(self, ts, idx, out):
        """Extra loss terms (none here; SuGaRFit adds the surface alignment)."""
        return 0

    def _edit(self, keep=None, extra=None):
        """Keep a subset and/or append new Gaussians, carrying Adam's moments along."""
        G = self.gaussians()
        state = {}
        n_old = len(G)
        sel = np.arange(n_old) if keep is None else np.nonzero(keep)[0]
        for k, v in self.p.items():
            st = self.opt.state.get(v)
            if st:
                ea, eb = st['exp_avg'][sel], st['exp_avg_sq'][sel]
                if extra is not None:
                    pad = torch.zeros((len(extra),) + tuple(ea.shape[1:]))
                    ea, eb = torch.cat([ea, pad]), torch.cat([eb, pad])
                state[k] = dict(step=st['step'], exp_avg=ea, exp_avg_sq=eb)
        if keep is not None:
            G.remove(np.nonzero(~keep)[0])
        if extra is not None:
            G.extend(extra.with_omax(self.omax))
        self._set(G, state)

    def prune(self, thresh=0.01):
        o = (self.omax * torch.sigmoid(self.p['opacity'])).detach().numpy()
        keep = o >= thresh * self.omax
        if not keep.all():
            self.pruned += int((~keep).sum())
            self._edit(keep=keep)

    def renders(self, cams=None, res=None):
        cams = cams or self.cams
        res = res or self.res
        G = self.gaussians()
        return torch.stack([splat(c, res, res, G)['img'] for c in cams])

    def add(self, k=10):
        """Seed k Gaussians where the error is largest: pick (photo, pixel) with probability proportional to
        its error, put a small Gaussian on that pixel's ray at a random depth inside the snowman's box,
        coloured like the photo there."""
        err = (self.renders() - self.photos).abs().sum(-1).numpy()
        p = err.reshape(-1) + 1e-6
        p /= p.sum()
        idx = self.rng.choice(p.size, k, p=p)
        new = Gaussians(omax=self.omax)
        for f in idx:
            ci, rest = divmod(int(f), self.res * self.res)
            r, c = divmod(rest, self.res)
            cam = self.cams[ci]
            o, d = cam.ray(c + 0.5, r + 0.5, self.res, self.res)
            inv = 1 / np.where(np.abs(d) < 1e-9, 1e-9, d)
            t0, t1 = (BOX_LO - o) * inv, (BOX_HI - o) * inv
            tn, tf = np.minimum(t0, t1).max(), np.maximum(t0, t1).min()
            t = self.rng.uniform(tn, max(tn, tf))
            new.add(o + t * d, scale=(0.04, 0.04, 0.04), color=self.photos[ci, r, c].numpy(), opacity=0.5 * self.omax)
        self.added += k
        self._edit(extra=new)
        return new.mean

    def held_psnr(self, res=PHOTO_RES):
        if self.held is None:
            return None
        h = torch.nn.functional.interpolate(self.held.permute(0, 3, 1, 2), size=(res, res), mode='area')
        r = self.renders(self.held_cams, res).permute(0, 3, 1, 2)
        val = psnr(float(((r - h) ** 2).mean()))
        self.held_hist.append((self.k, self.compute, val))
        return val

    def train_psnr(self):
        return psnr(float(((self.renders() - self.photos) ** 2).mean()))


# ---------------------------------------------------------------- SuGaR: aligning Gaussians with the surface

class SuGaRFit(GSFit):
    """GSFit plus the surface-alignment regularization of SuGaR (Guedon & Lepetit, CVPR 2024), on a short
    schedule for this small scene:

    phase 1 (ENT_STEPS steps)  entropy of the opacities, E = -mean[a log a + (1 - a) log(1 - a)], pushes each
                               opacity to 0 or 1; then Gaussians with opacity < 0.5 are removed
    phase 2                    R (density or SDF version) and R_N on points p sampled from the Gaussians

    With g* the Gaussian nearest to p (in Mahalanobis distance), n* its shortest axis and s* its shortest scale:
        d(p)    = sum_g a_g exp(-1/2 (p - mu_g)^T Sigma_g^-1 (p - mu_g))      the actual density
        dbar(p) = exp(-<p - mu*, n*>^2 / (2 s*^2))                          the density if g* were flat, opaque
                                                                            and alone
        density version   R = mean |d(p) - dbar(p)|
        SDF version       R = mean |fhat(p) - f(p)|,  f = s* sqrt(-2 log d(p))  (distance the density implies)
                          fhat(p) = rendered depth at p's pixel - depth of p    (distance the depth map says)
        R_N = mean || grad f / |grad f| - n* ||^2  (up to the sign of n*: 2 - 2 |cos|)
    The paper sums d over each Gaussian's 16 nearest neighbours; with ~1 000 Gaussians we sum over all."""

    ENT_STEPS = 300
    N_SAMPLES = 1024
    DETACH = False
    LAMBDA = dict(entropy=0.05, density=0.002, sdf=0.02, normal=0.0005)   # tuned for this scene (see notes)

    def __init__(self, G, photos, held=None, term='density', regularize=True, **kw):
        super().__init__(G, photos, held, **kw)
        self.term = term
        self.on = regularize
        self.ak = 0                     # steps taken with the regularization on
        self.terms = {}
        self.samples = None             # the last step's sample points and their residuals (for drawing)

    def phase(self):
        if not self.on:
            return 0
        return 1 if self.ak < self.ENT_STEPS else 2

    def regularize(self, ts, idx, out):
        if not self.on:
            return 0
        mean, R, scale, color, opac = ts
        self.ak += 1
        lam = self.LAMBDA
        if self.ak <= self.ENT_STEPS:
            o = opac.clamp(1e-6, 1 - 1e-6) / self.omax
            E = -(o * torch.log(o) + (1 - o) * torch.log(1 - o)).mean()
            self.terms = dict(entropy=float(E.detach()))
            return lam['entropy'] * E
        n = len(mean)
        P = min(self.N_SAMPLES, 4 * n)
        gi = torch.as_tensor(self.rng.integers(0, n, P))
        eps = torch.as_tensor(self.rng.standard_normal((P, 3)), dtype=torch.float32)
        p = mean[gi] + torch.einsum('pij,pj->pi', R[gi], scale[gi] * eps)     # p ~ the Gaussians (differentiable)
        if self.DETACH:
            p = p.detach()
        diff = p[None] - mean[:, None]                                  # (N, P, 3)
        loc = torch.einsum('nji,npj->npi', R, diff) / scale[:, None]   # S^-1 R^T (p - mu)
        q = (loc ** 2).sum(-1)                                          # Mahalanobis^2, (N, P)
        wg = opac[:, None] * torch.exp(-0.5 * q)
        d = wg.sum(0)                                                   # d(p)
        gs = q.detach().argmin(0)                                       # g*
        kmin = scale.detach()[gs].argmin(1)
        nstar = R[gs, :, kmin]                                          # shortest axis of g*
        sstar = scale[gs, kmin]
        proj = ((p - mean[gs]) * nstar).sum(-1)
        dbar = torch.exp(-0.5 * proj ** 2 / sstar ** 2)
        if self.term == 'density':
            res = d - dbar
            Rt = res.abs().mean()
        else:
            cam = self.cams[idx]
            Rc = torch.tensor(cam.R, dtype=torch.float32)
            Xc = (p - torch.tensor(cam.eye, dtype=torch.float32)) @ Rc.T
            fl = cam.focal(self.res, self.res)
            u = self.res / 2 + fl * Xc[:, 0] / Xc[:, 2]
            v = self.res / 2 - fl * Xc[:, 1] / Xc[:, 2]
            dep = out['depth'].detach()
            ok_map = torch.isfinite(dep)
            dep = torch.where(ok_map, dep, torch.zeros_like(dep))
            grid = torch.stack([u / self.res * 2 - 1, v / self.res * 2 - 1], -1)[None, None]
            zs = torch.nn.functional.grid_sample(dep[None, None], grid, align_corners=False)[0, 0, 0]
            cov = torch.nn.functional.grid_sample(ok_map.float()[None, None], grid, align_corners=False)[0, 0, 0]
            valid = (cov > 0.99) & (u >= 0) & (u < self.res) & (v >= 0) & (v < self.res)
            fhat = zs - Xc[:, 2]                                        # > 0: p is in front of the surface
            f = sstar * torch.sqrt(-2 * torch.log(d.clamp(1e-6, 1 - 1e-6)))
            res = torch.where(valid, fhat.abs() - f, torch.zeros_like(f))
            Rt = res.abs().sum() / valid.sum().clamp(min=1)
        # grad d = -sum_g a_g G_g Sigma_g^-1 (p - mu_g); grad f points the opposite way
        sinv = torch.einsum('nij,npj->npi', R, loc / scale[:, None])
        grad = -(wg[..., None] * sinv).sum(0)
        a = grad / grad.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        RN = (2 - 2 * (a * nstar).sum(-1).abs()).mean()
        self.terms = {self.term: float(Rt.detach()), 'normal': float(RN.detach())}
        self.samples = (p.detach().numpy(), res.detach().abs().numpy())
        return lam[self.term] * Rt + lam['normal'] * RN

    def step(self, n=1):
        for _ in range(n):
            super().step()
            if self.on and self.ak == self.ENT_STEPS:
                self.prune(0.5)                                         # SuGaR drops opacity < 0.5 after phase 1


def align_stats(G):
    """How surface-like the Gaussians are, measured against the true snowman (opacity-weighted):
    flatness = median shortest / middle scale (0 = a flat disc, 1 = round), normal agreement = mean
    |cos| between each Gaussian's shortest axis and the true surface normal nearest its centre, and the mean
    distance of the centres from the true surface."""
    if len(G) == 0:
        return dict(flat=float('nan'), normal=float('nan'), dist=float('nan'))
    s = np.sort(G.scale, axis=1)
    R = G.R()
    kmin = G.scale.argmin(1)
    nrm = R[np.arange(len(G)), :, kmin]
    d, _ = scene_sdf(G.mean)
    true_n = sdf_normal(G.mean)
    w = G.opacity / G.opacity.sum()
    return dict(flat=float(np.median(s[:, 0] / s[:, 1])), normal=float((w * np.abs((nrm * true_n).sum(1))).sum()),
                dist=float((w * np.abs(d)).sum()))


_TRUE_DEPTH = {}


def depth_error(G, views=HELD_VIEWS, res=PHOTO_RES):
    """Mean |rendered depth - true depth| over the pixels where both see the snowman, on the held-out views
    (the geometry the photos never showed directly)."""
    errs = []
    for a, e in views:
        cam = orbit_camera(a, e)
        if (a, e, res) not in _TRUE_DEPTH:
            _TRUE_DEPTH[(a, e, res)] = render_truth(cam, res, depth=True)[1]
        zt = _TRUE_DEPTH[(a, e, res)]
        out = splat(cam, res, res, G)
        z = np.where(out['cover'].numpy() > 0.5, out['depth'].numpy(), np.inf)
        ok = np.isfinite(z) & np.isfinite(zt)
        errs.append(np.abs(z[ok] - zt[ok]))
    return float(np.concatenate(errs).mean())


def normal_colours(G, cam):
    """Each Gaussian's shortest axis (its normal), turned to face the camera, as an RGB colour."""
    R = G.R()
    n = R[np.arange(len(G)), :, G.scale.argmin(1)]
    n = n * np.where(((cam.eye - G.mean) * n).sum(1, keepdims=True) < 0, -1, 1)
    return 0.5 + 0.5 * n


def flatness_colours(G):
    """Shortest / middle scale: blue for flat discs, red for round blobs."""
    import matplotlib.cm as cm
    s = np.sort(G.scale, axis=1)
    return cm.coolwarm(np.clip(s[:, 0] / s[:, 1], 0, 1))[:, :3]


# ---------------------------------------------------------------- floaters

FLOAT_DIST = 0.08


def gaussian_floaters(G, dist=FLOAT_DIST):
    """Gaussians whose centre is farther than `dist` outside the true surface and that are not nearly
    transparent: they explain some photo from the wrong place."""
    if len(G) == 0:
        return np.zeros(0, bool)
    d, _ = scene_sdf(G.mean)
    return (d > dist) & (G.opacity > 0.1 * G.omax)


# ---------------------------------------------------------------- NeRF

NERF_LO = CENTER - 1.15                 # the snowman's cube, mapped to the unit cube for the network
NERF_SIDE = 2.3


class NeRFFit:
    """The Tutorial 10 network F(x) = (sigma, c) (positional encoding, 4 x 128 ReLU), fitted to the same
    photos: random batches of rays, stratified samples between where each ray enters and leaves the
    snowman's cube, volume rendering, squared error."""

    SAMPLES, RENDER_SAMPLES = 48, 64

    def __init__(self, photos, held=None, seed=0, lr=2e-3, batch=1024):
        torch.manual_seed(seed)
        self.photos = torch.tensor(np.asarray(photos), dtype=torch.float32)
        self.held = None if held is None else torch.tensor(np.asarray(held), dtype=torch.float32)
        self.res = self.photos.shape[1]
        self.cams = photo_cams()
        self.held_cams = photo_cams(HELD_VIEWS)
        o, d = [], []
        for c in self.cams:
            dd = c.dirs(self.res, self.res)
            d.append(dd)
            o.append(np.broadcast_to(c.eye, dd.shape))
        self.o = torch.tensor(np.concatenate(o), dtype=torch.float32)
        self.d = torch.tensor(np.concatenate(d), dtype=torch.float32)
        self.C = self.photos.reshape(-1, 3)
        self.net = nerf_lib.NeRFNet()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gen = torch.Generator().manual_seed(seed)
        self.batch, self.k, self.losses, self.step_ms = batch, 0, [], []
        self.compute = 0.0
        self.held_hist = []

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def field(self, X):
        """sigma, c at world points X (..., 3)."""
        return self.net((X - torch.tensor(NERF_LO, dtype=torch.float32)) / NERF_SIDE)

    def render_rays(self, o, d, n=None, stratified=False, keep=False):
        n = n or self.RENDER_SAMPLES
        lo = torch.tensor(NERF_LO, dtype=torch.float32)
        tn, tf, hit = nerf_lib.box_intersect((o - lo) / NERF_SIDE, d / NERF_SIDE)
        tf = torch.where(hit, tf, tn + 1e-3)
        u = (torch.arange(n) + (torch.rand(o.shape[0], n, generator=self.gen) if stratified else 0.5)) / n
        t = tn[:, None] + (tf - tn)[:, None] * u
        X = o[:, None] + t[..., None] * d[:, None]
        sigma, c = self.field(X)
        delta = torch.cat([t[:, 1:] - t[:, :-1], (tf - t[:, -1])[:, None] + 1e-3], 1)
        alpha = 1 - torch.exp(-sigma * delta)
        T = torch.cumprod(torch.cat([torch.ones(o.shape[0], 1), 1 - alpha + 1e-10], 1), 1)
        w = T[:, :-1] * alpha
        bg = torch.tensor(BG, dtype=torch.float32)
        C = (w[..., None] * c).sum(1) + T[:, -1:] * bg
        if keep:
            return dict(C=C, t=t, X=X, sigma=sigma, c=c, delta=delta, alpha=alpha, T=T, w=w)
        return C, w, t

    def step(self, n=1):
        for _ in range(n):
            t0 = time.perf_counter()
            i = torch.randint(0, self.o.shape[0], (self.batch,), generator=self.gen)
            with torch.enable_grad():
                pred, _, _ = self.render_rays(self.o[i], self.d[i], self.SAMPLES, stratified=True)
                loss = ((pred - self.C[i]) ** 2).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            self.losses.append(float(loss))
            self.k += 1
            dt = time.perf_counter() - t0
            self.compute += dt
            self.step_ms.append(1000 * dt)

    def render(self, cam, w, h, n=None, depth=False, chunk=8192):
        d = torch.tensor(cam.dirs(w, h), dtype=torch.float32)
        o = torch.tensor(cam.eye, dtype=torch.float32).expand_as(d)
        cs, ds = [], []
        fwd = torch.tensor(cam.R[2], dtype=torch.float32)
        for s in range(0, d.shape[0], chunk):
            C, wgt, t = self.render_rays(o[s:s + chunk], d[s:s + chunk], n)
            cs.append(C)
            cov = wgt.sum(1)
            z = (wgt * t).sum(1) / cov.clamp(min=1e-6) * (d[s:s + chunk] @ fwd)
            ds.append(torch.where(cov > 0.5, z, torch.full_like(z, float('inf'))))
        img = torch.cat(cs).reshape(h, w, 3).numpy()
        return (img, torch.cat(ds).reshape(h, w).numpy()) if depth else img

    def pixel(self, cam, u, v, w, h, n=None):
        o, d = cam.ray(u, v, w, h)
        o = torch.tensor(o, dtype=torch.float32)[None]
        d = torch.tensor(d, dtype=torch.float32)[None]
        r = self.render_rays(o, d, n, keep=True)
        return {k: v[0].numpy().astype(float) for k, v in r.items()}

    def grad_pixel(self, cam, u, v, w, h, target):
        """Gradient of one pixel's squared error with respect to every weight: per layer (name, n weights,
        n nonzero, norm)."""
        o, d = cam.ray(u, v, w, h)
        o = torch.tensor(o, dtype=torch.float32)[None]
        d = torch.tensor(d, dtype=torch.float32)[None]
        with torch.enable_grad():
            C, _, _ = self.render_rays(o, d)
            loss = ((C[0] - torch.tensor(np.asarray(target), dtype=torch.float32)) ** 2).sum()
            params = [p for p in self.net.parameters()]
            grads = torch.autograd.grad(loss, params, allow_unused=True)
        out = []
        for (name, p), g in zip(self.net.named_parameters(), grads):
            g = torch.zeros_like(p) if g is None else g
            out.append((name, p.numel(), int((g != 0).sum()), float(g.norm())))
        return out, float(loss)

    def held_psnr(self, res=PHOTO_RES):
        if self.held is None:
            return None
        h = torch.nn.functional.interpolate(self.held.permute(0, 3, 1, 2), size=(res, res), mode='area')
        r = torch.stack([torch.tensor(self.render(c, res, res, n=48)) for c in self.held_cams]).permute(0, 3, 1, 2)
        val = psnr(float(((r - h) ** 2).mean()))
        self.held_hist.append((self.k, self.compute, val))
        return val

    def floaters(self, G=40, sigma_min=5.0, dist=FLOAT_DIST):
        """Grid points with density above sigma_min that lie farther than `dist` outside the true surface."""
        g = np.linspace(0, 1, G) * NERF_SIDE
        X = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3) + NERF_LO
        X = X[((X >= BOX_LO) & (X <= BOX_HI)).all(1)]
        sigma, _ = self.field(torch.tensor(X, dtype=torch.float32))
        dense = sigma.numpy() > sigma_min
        d, _ = scene_sdf(X[dense])
        return X[dense][d > dist], int(dense.sum())

    def save(self, path):
        torch.save(dict(net=self.net.state_dict(), k=self.k, compute=self.compute), path)

    def load(self, path):
        z = torch.load(path, weights_only=True)
        self.net.load_state_dict(z['net'])
        self.k, self.compute = z['k'], z['compute']
