"""Given code for Tutorial 10 (2026-11-19, Coordinate-Based Networks).

The scene is a Menger sponge in the unit cube [0, 1]^3, written three ways:

    menger_sdf(x)            signed distance (DeepSDF's output)
    occupancy(x, P)          1 inside, 0 outside (ONet's output), from the recursive rule
                             o(x) = prod_k P[d_k(x)],  d_k(x) = floor(3^k x) mod 3
    density(x) = SIGMA_MAX * occupancy(x),  colour(x)   (NeRF's outputs)

and rendered two ways: sphere tracing the SDF (the shaded 3D views) and volume rendering the
density (the camera images, the ray walk-through, and training).
"""
import json
import math
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ANSWERS = os.path.join(HERE, 'answers')
ASSETS = os.path.join(HERE, 'assets')

CENTER = np.array([0.5, 0.5, 0.5])
SIGMA_MAX = 40.0                       # density inside the solid, per unit length
BG_COLOR = np.array([0.90, 0.92, 0.95])
LEVEL = 2

torch.set_grad_enabled(False)          # turned on only where we train


# ---------------------------------------------------------------- the recursive pattern

def cell_of(i):
    """Flat cell index 0..26 -> (ix, iy, iz)."""
    return i // 9, (i // 3) % 3, i % 3


def flat(ix, iy, iz):
    return ix * 9 + iy * 3 + iz


MENGER = np.array([0.0 if sum(v == 1 for v in cell_of(i)) >= 2 else 1.0 for i in range(27)])
FULL = np.ones(27)


def digits(x, k):
    """Level-k digits floor(3^k x) mod 3 per axis, as int64 (..., 3). x is clamped into the cube."""
    s = 3 ** k
    return (torch.floor(x.clamp(0, 1 - 1e-7) * s).long() % 3)


def cell_index(x, k):
    d = digits(x, k)
    return d[..., 0] * 9 + d[..., 1] * 3 + d[..., 2]


def inside_cube(x):
    return ((x >= 0) & (x <= 1)).all(dim=-1)


def occupancy(x, P, levels=LEVEL):
    """o(x) = prod_k P[d_k(x)] inside the cube, 0 outside. P: 27 numbers (0/1 or soft)."""
    P = torch.as_tensor(P, dtype=torch.float32)
    o = inside_cube(x).float()
    for k in range(1, levels + 1):
        o = o * P[cell_index(x, k)]
    return o


def colour(x, levels=LEVEL):
    """Fixed colour field c(x): blue -> orange across the cube, brighter at the top, and a faint
    checker on the finest cells so their faces read. It is given, never learned."""
    a = torch.tensor([0.22, 0.45, 0.92])
    m = torch.tensor([0.20, 0.70, 0.45])
    b = torch.tensor([0.98, 0.62, 0.10])
    s = ((x[..., 0] - x[..., 2] + 1) * 0.5).clamp(0, 1)[..., None]
    c = torch.where(s < 0.5, a + (m - a) * (2 * s), m + (b - m) * (2 * s - 1))
    c = c * (0.70 + 0.38 * x[..., 1:2].clamp(0, 1))
    d = digits(x, levels)
    odd = ((d.sum(dim=-1) % 2) == 1)[..., None]
    c = torch.where(odd, c * 0.84, c)
    return c.clamp(0, 1)


# ---------------------------------------------------------------- the SDF

def _box2(u, v, h):
    qx, qy = u.abs() - h, v.abs() - h
    out = torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2)
    return out + torch.maximum(qx, qy).clamp(max=0)


def box_sdf(x):
    q = (x - 0.5).abs() - 0.5
    return q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0)


def menger_sdf(x, levels=LEVEL):
    """Signed distance to the Menger sponge: the cube minus the tunnels of every level.
    The level-k tunnels are infinite square prisms of half-width 3^-k / 2, one per axis,
    repeated with period 3^-(k-1)."""
    holes = None
    for k in range(1, levels + 1):
        period = 3.0 ** (1 - k)
        h = 0.5 * 3.0 ** (-k)
        u = torch.remainder(x, period) - period / 2
        for a, b in ((0, 1), (1, 2), (0, 2)):
            d = _box2(u[..., a], u[..., b], h)
            holes = d if holes is None else torch.minimum(holes, d)
    return torch.maximum(box_sdf(x), -holes)


def sdf_normal(x, levels=LEVEL, h=2e-4):
    e = torch.eye(3) * h
    g = torch.stack([menger_sdf(x + e[i], levels) - menger_sdf(x - e[i], levels) for i in range(3)], dim=-1)
    return g / g.norm(dim=-1, keepdim=True).clamp(min=1e-9)


# ---------------------------------------------------------------- cameras and rays

class Camera:
    """Pinhole camera looking at `target`. Pixel (i, j) = (row, column); rays through pixel centres."""

    def __init__(self, eye, target=CENTER, up=(0, 1, 0), fov=38.0):
        self.eye = np.asarray(eye, float)
        self.target = np.asarray(target, float)
        f = self.target - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, up)
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, (0, 0, 1))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.R = np.stack([r, u, f])           # rows: right, up, forward
        self.fov = fov

    def focal(self, w):
        return 0.5 * w / math.tan(math.radians(self.fov) / 2)

    def dirs(self, w, h=None):
        h = h or w
        fl = self.focal(w)
        j, i = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        x = (j - w / 2) / fl
        y = -(i - h / 2) / fl
        d = x[..., None] * self.R[0] + y[..., None] * self.R[1] + self.R[2]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d

    def rays(self, w, h=None):
        d = torch.tensor(self.dirs(w, h), dtype=torch.float32).reshape(-1, 3)
        o = torch.tensor(self.eye, dtype=torch.float32).expand_as(d).contiguous()
        return o, d

    def ray(self, px, py, w, h=None):
        """Ray through the (float) pixel position (px = column, py = row)."""
        h = h or w
        fl = self.focal(w)
        x = (px - w / 2) / fl
        y = -(py - h / 2) / fl
        d = x * self.R[0] + y * self.R[1] + self.R[2]
        return self.eye.copy(), d / np.linalg.norm(d)

    def project(self, X, w, h=None):
        """World points (..., 3) -> pixel x, y and depth along the view axis."""
        h = h or w
        Xc = (np.asarray(X, float) - self.eye) @ self.R.T
        z = Xc[..., 2]
        fl = self.focal(w)
        zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
        return w / 2 + fl * Xc[..., 0] / zs, h / 2 - fl * Xc[..., 1] / zs, z


def orbit_camera(az, el, dist=2.7, fov=38.0):
    """az, el in degrees. az = el = 0 looks down the -z axis (the Front view)."""
    a, e = math.radians(az), math.radians(el)
    eye = CENTER + dist * np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
    up = (0, 1, 0) if abs(el) < 89 else (0, 0, -1)
    return Camera(eye, CENTER, up, fov)


VIEWS = {'Front': (0.0, 0.0), 'Corner': (45.0, 35.264)}


def box_intersect(o, d):
    """Slab test with the unit cube. Returns t_near (>= 0), t_far, hit (torch or numpy alike)."""
    if isinstance(o, np.ndarray):
        inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        t0, t1 = (0 - o) * inv, (1 - o) * inv
        tn = np.maximum(np.minimum(t0, t1).max(axis=-1), 0.0)
        tf = np.maximum(t0, t1).min(axis=-1)
        return tn, tf, tf > tn
    inv = 1.0 / torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
    t0, t1 = (0 - o) * inv, (1 - o) * inv
    tn = torch.minimum(t0, t1).max(dim=-1).values.clamp(min=0)
    tf = torch.maximum(t0, t1).min(dim=-1).values
    return tn, tf, tf > tn


# ---------------------------------------------------------------- sphere tracing (shaded views)

LIGHT = np.array([0.35, 0.85, 0.55]) / np.linalg.norm([0.35, 0.85, 0.55])


def sphere_trace(o, d, levels=LEVEL, steps=160, eps=3e-4):
    """March each ray by f(o + t d) until f < eps. Returns t, hit mask, step counts."""
    tn, tf, hit = box_intersect(o, d)
    t = tn.clone()
    n_steps = torch.zeros_like(t)
    active = torch.nonzero(hit).squeeze(1)
    done = torch.zeros_like(hit)
    for it in range(steps):
        if active.numel() == 0:
            break
        p = o[active] + t[active, None] * d[active]
        f = menger_sdf(p, levels)
        conv = f < eps
        done[active[conv]] = True
        t[active] = t[active] + torch.where(conv, torch.zeros_like(f), f)
        n_steps[active] += 1
        keep = (~conv) & (t[active] < tf[active])
        active = active[keep]
    return t, done & hit, n_steps


def shade(cam, w, h, levels=LEVEL):
    """Sphere-traced, Lambert-shaded image (h, w, 3) in [0, 1] and its depth (inf where empty)."""
    o, d = cam.rays(w, h)
    t, hit, _ = sphere_trace(o, d, levels)
    img = torch.tensor(BG_COLOR, dtype=torch.float32).expand(o.shape[0], 3).clone()
    depth = torch.full((o.shape[0],), float('inf'))
    if hit.any():
        idx = torch.nonzero(hit).squeeze(1)
        p = o[idx] + t[idx, None] * d[idx]
        n = sdf_normal(p, levels)
        lam = (n @ torch.tensor(LIGHT, dtype=torch.float32)).clamp(min=0)
        head = (-(n * d[idx]).sum(-1)).clamp(min=0)
        k = 0.42 + 0.48 * lam + 0.22 * head
        img[idx] = (colour(p, levels) * k[:, None]).clamp(0, 1)
        fwd = torch.tensor(cam.R[2], dtype=torch.float32)
        depth[idx] = t[idx] * (d[idx] @ fwd)
    return img.reshape(h, w, 3).numpy(), depth.reshape(h, w).numpy()


# ---------------------------------------------------------------- sampling along a ray

def uniform_ts(tn, tf, n):
    """t_i = t_n + (i - 1) (t_f - t_n) / N,  i = 1..N  (left end of each bin)."""
    return tn + (tf - tn) * np.arange(n) / n


def stratified_ts(tn, tf, n, rng):
    """t_i = t_n + (i - 1 + u_i) (t_f - t_n) / N,  u_i ~ U[0, 1)."""
    return tn + (tf - tn) * (np.arange(n) + rng.random(n)) / n


def deltas(ts, tf):
    """delta_i = t_{i+1} - t_i with t_{N+1} = t_f."""
    nxt = np.append(ts[1:], tf)
    return np.maximum(nxt - ts, 0.0)


def fine_ts(ts, w, tf, n_fine, rng=None):
    """NeRF's second pass: draw n_fine more samples where the coarse weights are large
    (inverse CDF of the piecewise-constant pdf over the bins [t_i, t_{i+1}])."""
    edges = np.append(ts, tf)
    pdf = np.asarray(w, float) + 1e-5
    cdf = np.concatenate([[0], np.cumsum(pdf) / pdf.sum()])
    u = (np.arange(n_fine) + (rng.random(n_fine) if rng is not None else 0.5)) / n_fine
    k = np.clip(np.searchsorted(cdf, u, side='right') - 1, 0, len(pdf) - 1)
    frac = (u - cdf[k]) / np.maximum(cdf[k + 1] - cdf[k], 1e-12)
    tnew = edges[k] + frac * (edges[k + 1] - edges[k])
    return np.sort(np.concatenate([ts, tnew]))


# ---------------------------------------------------------------- volume rendering, one ray at a time

def query(points, P=MENGER, levels=LEVEL, sigma_max=SIGMA_MAX, field=None):
    """The 'network': x -> (sigma, c). numpy in, numpy out."""
    x = torch.tensor(np.asarray(points, float), dtype=torch.float32)
    o = occupancy(x, P, levels) if field is None else field(x)
    return (sigma_max * o).numpy().astype(float), colour(x, levels).numpy().astype(float)


def composite(sigma, c, delta, bg=BG_COLOR):
    """The per-sample loop of the volume rendering equation, every intermediate kept.

        alpha_i = 1 - exp(-sigma_i delta_i)
        T_i     = prod_{j<i} (1 - alpha_j)
        w_i     = T_i alpha_i
        C       = sum_i w_i c_i + T_{N+1} c_bg
    """
    n = len(sigma)
    alpha = 1.0 - np.exp(-np.asarray(sigma) * np.asarray(delta))
    T = np.ones(n + 1)
    for i in range(n):
        T[i + 1] = T[i] * (1.0 - alpha[i])
    w = T[:n] * alpha
    C_run = np.cumsum(w[:, None] * np.asarray(c).reshape(n, 3), axis=0) if n else np.zeros((0, 3))
    C = (C_run[-1] if n else np.zeros(3)) + T[n] * np.asarray(bg)
    return dict(alpha=alpha, T=T, w=w, C_run=C_run, C=C)


def ray_breakdown(o, d, ts, tf, **kw):
    pts = o[None, :] + ts[:, None] * d[None, :]
    sigma, c = query(pts, **kw) if len(ts) else (np.zeros(0), np.zeros((0, 3)))
    delta = deltas(ts, tf)
    out = composite(sigma, c, delta)
    out.update(t=ts, sigma=sigma, c=c, delta=delta, points=pts)
    return out


def sigma_profile(o, d, tn, tf, n=1200, **kw):
    ts = np.linspace(tn, tf, n)
    sigma, _ = query(o[None, :] + ts[:, None] * d[None, :], **kw)
    return ts, sigma


# ---------------------------------------------------------------- volume rendering, whole images

def sample_grid(tn, tf, n, mode='uniform', gen=None):
    """(R,) near/far -> (R, n) sample positions, uniform or stratified."""
    i = torch.arange(n, dtype=torch.float32)[None, :]
    u = torch.rand(tn.shape[0], n, generator=gen) if mode == 'stratified' else torch.zeros(1, n)
    return tn[:, None] + (tf - tn)[:, None] * (i + u) / n


def render_rays(o, d, n=64, P=MENGER, levels=LEVEL, sigma_max=SIGMA_MAX, mode='uniform', fine=0,
                gen=None, field=None, bg=BG_COLOR):
    """Volume-render a batch of rays. Returns colours (R, 3) and the expected-hit depth."""
    tn, tf, hit = box_intersect(o, d)
    tf = torch.where(hit, tf, tn)
    ts = sample_grid(tn, tf, n, mode, gen)
    if fine:
        ts = _fine_torch(o, d, ts, tf, n, fine, P, levels, sigma_max, field, mode, gen)
    nxt = torch.cat([ts[:, 1:], tf[:, None]], dim=1)
    delta = (nxt - ts).clamp(min=0)
    X = o[:, None, :] + ts[..., None] * d[:, None, :]
    occ = occupancy(X, P, levels) if field is None else field(X)
    alpha = 1 - torch.exp(-sigma_max * occ * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha], dim=1), dim=1)
    w = trans[:, :-1] * alpha
    C = (w[..., None] * colour(X, levels)).sum(1) + trans[:, -1:] * torch.tensor(bg, dtype=torch.float32)
    return C, w


def _fine_torch(o, d, ts, tf, n, n_fine, P, levels, sigma_max, field, mode, gen):
    nxt = torch.cat([ts[:, 1:], tf[:, None]], dim=1)
    delta = (nxt - ts).clamp(min=0)
    X = o[:, None, :] + ts[..., None] * d[:, None, :]
    occ = occupancy(X, P, levels) if field is None else field(X)
    alpha = 1 - torch.exp(-sigma_max * occ * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha], dim=1), dim=1)
    w = trans[:, :-1] * alpha + 1e-5
    cdf = torch.cat([torch.zeros_like(w[:, :1]), torch.cumsum(w, 1) / w.sum(1, keepdim=True)], dim=1)
    if mode == 'stratified':
        u = (torch.arange(n_fine)[None, :] + torch.rand(ts.shape[0], n_fine, generator=gen)) / n_fine
    else:
        u = ((torch.arange(n_fine) + 0.5) / n_fine)[None, :].expand(ts.shape[0], n_fine)
    k = (torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True) - 1).clamp(0, n - 1)
    edges = torch.cat([ts, tf[:, None]], dim=1)
    c0, c1 = cdf.gather(1, k), cdf.gather(1, k + 1)
    e0, e1 = edges.gather(1, k), edges.gather(1, k + 1)
    tnew = e0 + (u - c0) / (c1 - c0).clamp(min=1e-12) * (e1 - e0)
    return torch.sort(torch.cat([ts, tnew], dim=1), dim=1).values


def render_image(cam, w, n=64, chunk=8192, **kw):
    o, d = cam.rays(w)
    out = [render_rays(o[s:s + chunk], d[s:s + chunk], n, **kw)[0] for s in range(0, o.shape[0], chunk)]
    return torch.cat(out).reshape(w, w, 3).numpy()


# ---------------------------------------------------------------- learning (tab 3)

TRAIN_VIEWS = [(18.0, 12.0), (140.0, -30.0), (250.0, 38.0)]
HELD_VIEW = (80.0, 24.0)
TRAIN_RES = 64
TRAIN_SAMPLES = 96
VOXEL_RES = 9


class Views:
    """Rays of some cameras with everything the field needs precomputed, so a loss or a
    gradient over all of them is one gather: cell indices per level, colours, deltas."""

    def __init__(self, cams, res=TRAIN_RES, n=TRAIN_SAMPLES, levels=LEVEL):
        self.cams, self.res, self.levels = cams, res, levels
        os_, ds = zip(*[c.rays(res) for c in cams])
        o, d = torch.cat(os_), torch.cat(ds)
        tn, tf, hit = box_intersect(o, d)
        tf = torch.where(hit, tf, tn)
        ts = sample_grid(tn, tf, n)
        nxt = torch.cat([ts[:, 1:], tf[:, None]], dim=1)
        self.delta = (nxt - ts).clamp(min=0)
        X = o[:, None, :] + ts[..., None] * d[:, None, :]
        self.inside = inside_cube(X).float()
        self.idx = [cell_index(X, k) for k in range(1, levels + 1)]
        self.vox = self._voxel_index(X)
        self.c = colour(X, levels)
        self.ts, self.o, self.d = ts, o, d
        self.bg = torch.tensor(BG_COLOR, dtype=torch.float32)

    @staticmethod
    def _voxel_index(X):
        v = torch.floor(X.clamp(0, 1 - 1e-7) * VOXEL_RES).long()
        return (v[..., 0] * VOXEL_RES + v[..., 1]) * VOXEL_RES + v[..., 2]

    def occ(self, P, rows=None, kind='recursive'):
        sel = (lambda a: a) if rows is None else (lambda a: a[rows])
        if kind == 'voxels':
            return sel(self.inside) * P[sel(self.vox)]
        o = sel(self.inside)
        for idx in self.idx:
            o = o * P[sel(idx)]
        return o

    def render(self, P, rows=None, kind='recursive', sigma_max=SIGMA_MAX):
        P = torch.as_tensor(P, dtype=torch.float32)
        sel = (lambda a: a) if rows is None else (lambda a: a[rows])
        alpha = 1 - torch.exp(-sigma_max * self.occ(P, rows, kind) * sel(self.delta))
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha], dim=1), dim=1)
        w = trans[:, :-1] * alpha
        return (w[..., None] * sel(self.c)).sum(1) + trans[:, -1:] * self.bg, w

    def images(self, P, kind='recursive'):
        C, _ = self.render(P, kind=kind)
        return C.reshape(len(self.cams), self.res, self.res, 3).numpy()

    def first_hit(self, view, i, j, P):
        """World point where the ray of pixel (i, j) of `view` collects most of its weight."""
        r = view * self.res * self.res + i * self.res + j
        rows = torch.tensor([r])
        _, w = self.render(P, rows)
        k = int(torch.argmax(w[0]))
        if float(w[0, k]) < 1e-3:
            return None
        return (self.o[r] + self.ts[r, k] * self.d[r]).numpy()


def loss_of(views, P, targets, kind='recursive'):
    C, _ = views.render(P, kind=kind)
    return float(((C - targets) ** 2).sum(-1).mean())


def gradient(views, P, targets):
    """dL/dP_j of the soft model at the current pattern (27,)."""
    with torch.enable_grad():
        p = torch.tensor(np.asarray(P, float), dtype=torch.float32, requires_grad=True)
        C, _ = views.render(p)
        loss = ((C - targets) ** 2).sum(-1).mean()
        loss.backward()
    return p.grad.numpy().astype(float)


def flip_costs(views, P, targets, kind='recursive'):
    """L(P with bit j flipped) - L(P) for every j: what each single click would do."""
    P = np.asarray(P, float)
    base = loss_of(views, P, targets, kind)
    out = np.empty(len(P))
    for j in range(len(P)):
        Q = P.copy()
        Q[j] = 1 - Q[j]
        out[j] = loss_of(views, Q, targets, kind) - base
    return out


class Trainer:
    """Adam on logits theta, P = sigmoid(theta), random batches of rays (as NeRF).
    kind 'recursive': 27 parameters; 'voxels': 9^3 = 729 free voxels, no prior."""

    def __init__(self, views, targets, kind="recursive", lr=0.2, batch=2048, steps=150, seed=0):
        self.views, self.targets, self.kind = views, targets, kind
        self.n = 27 if kind == 'recursive' else VOXEL_RES ** 3
        self.theta = torch.zeros(self.n, requires_grad=True)
        self.opt = torch.optim.Adam([self.theta], lr=lr)
        self.gen = torch.Generator().manual_seed(seed)
        self.batch, self.steps, self.k = batch, steps, 0
        self.losses = []

    @property
    def P(self):
        return torch.sigmoid(self.theta).detach().numpy().astype(float)

    @property
    def done(self):
        return self.k >= self.steps

    def step(self, n=1):
        R = self.targets.shape[0]
        for _ in range(n):
            if self.done:
                break
            rows = torch.randint(0, R, (self.batch,), generator=self.gen)
            with torch.enable_grad():
                C, _ = self.views.render(torch.sigmoid(self.theta), rows, self.kind)
                loss = ((C - self.targets[rows]) ** 2).sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            self.losses.append(float(loss))
            self.k += 1

    def snapped(self):
        return (self.P > 0.5).astype(float)


def train_views(levels=LEVEL):
    return Views([orbit_camera(*v) for v in TRAIN_VIEWS], levels=levels)


def held_view(levels=LEVEL):
    return Views([orbit_camera(*HELD_VIEW)], levels=levels)


MYSTERY_FILES = [f'nerf_mystery_{i}.png' for i in range(len(TRAIN_VIEWS))] + ['nerf_mystery_held.png']


def load_mystery():
    """The mystery photos (3 training views + held-out), float (4, res, res, 3), or None."""
    import matplotlib.image as mpimg
    imgs = []
    for f in MYSTERY_FILES:
        p = os.path.join(ASSETS, f)
        if not os.path.exists(p):
            return None
        imgs.append(mpimg.imread(p)[..., :3].astype(np.float32))
    return np.stack(imgs)


def released_mystery():
    """The mystery pattern, if answers/n_mystery.json is present (and NERF_NO_ANSWERS is unset)."""
    if os.environ.get('NERF_NO_ANSWERS'):
        return None
    p = os.path.join(ANSWERS, 'n_mystery.json')
    try:
        with open(p) as fh:
            return np.array(json.load(fh)['P'], float)
    except (OSError, ValueError, KeyError):
        return None


def pattern_text(P):
    """Three 3x3 layers (z = 0, 1, 2), '#' full, '.' empty; rows are y from the top."""
    P = np.asarray(P).round().astype(int)
    rows = []
    for iy in (2, 1, 0):
        rows.append('   '.join(''.join('#' if P[flat(ix, iy, iz)] else '.' for ix in range(3)) for iz in range(3)))
    return '\n'.join(rows)
