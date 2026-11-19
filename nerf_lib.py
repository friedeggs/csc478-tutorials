"""Given code for Tutorial 10 (2026-11-19, Coordinate-Based Networks).

The scene is a level-2 Menger sponge in the unit cube [0, 1]^3, written as functions of a point x:

    menger_sdf(x)            signed distance (what DeepSDF learns)
    occupancy(x, P)          o(x) = P[d1(x)] * P[d2(x)],  d_k(x) = floor(3^k x) mod 3
    density SIGMA_MAX * o(x) and colour(x)   (what NeRF learns)

Rendering: voxel_cast / shade_voxels draw the 9 x 9 x 9 small cubes exactly (3D views, picking);
volume_render / ray_breakdown volume-render the density; SDFFit and NeRFFit are the two networks.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CENTER = np.array([0.5, 0.5, 0.5])
SIGMA_MAX = 40.0                       # density inside the solid, per unit length
BG_COLOR = np.array([0.93, 0.94, 0.96])
LEVEL = 2
GRID = 3 ** LEVEL                      # 9 small cubes per side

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
    """Level-k digits floor(3^k x) mod 3 per axis, int64 (..., 3)."""
    return torch.floor(x.clamp(0, 1 - 1e-7) * 3 ** k).long() % 3


def cell_index(x, k):
    d = digits(x, k)
    return d[..., 0] * 9 + d[..., 1] * 3 + d[..., 2]


def inside_cube(x):
    return ((x >= 0) & (x <= 1)).all(dim=-1)


def occupancy(x, P=MENGER, levels=LEVEL):
    """o(x) = prod_k P[d_k(x)] inside the cube, 0 outside."""
    P = torch.as_tensor(np.asarray(P, float), dtype=torch.float32)
    o = inside_cube(x).float()
    for k in range(1, levels + 1):
        o = o * P[cell_index(x, k)]
    return o


def voxel_grid(P=MENGER):
    """The 9 x 9 x 9 small cubes of the level-2 pattern, bool [ix, iy, iz]."""
    a = np.asarray(P).reshape(3, 3, 3) > 0.5
    i = np.arange(GRID)
    d1, d2 = i // 3, i % 3
    return a[d1][:, d1][:, :, d1] & a[d2][:, d2][:, :, d2]


def colour(x):
    """Fixed colour field c(x): blue -> green -> orange across the cube, brighter at the top,
    a faint checker on the small cubes. Given in tabs 3-4, learned in tab 5."""
    a = torch.tensor([0.22, 0.45, 0.92])
    m = torch.tensor([0.20, 0.70, 0.45])
    b = torch.tensor([0.98, 0.62, 0.10])
    s = ((x[..., 0] - x[..., 2] + 1) * 0.5).clamp(0, 1)[..., None]
    c = torch.where(s < 0.5, a + (m - a) * (2 * s), m + (b - m) * (2 * s - 1))
    c = c * (0.70 + 0.38 * x[..., 1:2].clamp(0, 1))
    odd = ((digits(x, LEVEL).sum(dim=-1) % 2) == 1)[..., None]
    return torch.where(odd, c * 0.9, c).clamp(0, 1)


# ---------------------------------------------------------------- the SDF

def _box2(u, v, h):
    qx, qy = u.abs() - h, v.abs() - h
    return torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2) + torch.maximum(qx, qy).clamp(max=0)


def box_sdf(x):
    q = (x - 0.5).abs() - 0.5
    return q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0)


def menger_sdf(x, levels=LEVEL):
    """Signed distance to the Menger sponge: the cube minus the tunnels of every level
    (infinite square prisms of half-width 3^-k / 2, repeated with period 3^-(k-1))."""
    holes = None
    for k in range(1, levels + 1):
        period, h = 3.0 ** (1 - k), 0.5 * 3.0 ** (-k)
        u = torch.remainder(x, period) - period / 2
        for a, b in ((0, 1), (1, 2), (0, 2)):
            d = _box2(u[..., a], u[..., b], h)
            holes = d if holes is None else torch.minimum(holes, d)
    return torch.maximum(box_sdf(x), -holes)


def sdf_at(p):
    return float(menger_sdf(torch.tensor(np.asarray(p, float)[None], dtype=torch.float32))[0])


# ---------------------------------------------------------------- cameras and rays

class Camera:
    """Pinhole camera looking at `target`; rays through pixel centres (column, row)."""

    def __init__(self, eye, target=CENTER, up=(0, 1, 0), fov=38.0):
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, up)
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, (0, 0, 1))
        r /= np.linalg.norm(r)
        self.R = np.stack([r, np.cross(r, f), f])      # rows: right, up, forward
        self.fov = fov

    def focal(self, w, h):
        return 0.5 * min(w, h) / math.tan(math.radians(self.fov) / 2)

    def rays(self, w, h=None):
        h = h or w
        fl = self.focal(w, h)
        j, i = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        d = ((j - w / 2) / fl)[..., None] * self.R[0] - ((i - h / 2) / fl)[..., None] * self.R[1] + self.R[2]
        d = torch.tensor(d / np.linalg.norm(d, axis=-1, keepdims=True), dtype=torch.float32).reshape(-1, 3)
        return torch.tensor(self.eye, dtype=torch.float32).expand_as(d).contiguous(), d

    def ray(self, px, py, w, h):
        fl = self.focal(w, h)
        d = (px - w / 2) / fl * self.R[0] - (py - h / 2) / fl * self.R[1] + self.R[2]
        return self.eye.copy(), d / np.linalg.norm(d)

    def project(self, X, w, h):
        """World points (..., 3) -> pixel x, y and depth along the view axis."""
        Xc = (np.asarray(X, float) - self.eye) @ self.R.T
        z = Xc[..., 2]
        zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
        fl = self.focal(w, h)
        return w / 2 + fl * Xc[..., 0] / zs, h / 2 - fl * Xc[..., 1] / zs, z


def orbit_camera(az, el, dist=2.9, fov=38.0):
    a, e = math.radians(az), math.radians(el)
    eye = CENTER + dist * np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
    return Camera(eye, CENTER, (0, 1, 0), fov)


def box_intersect(o, d):
    """Slab test with the unit cube: t_near (>= 0), t_far, hit. numpy or torch."""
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


# ---------------------------------------------------------------- drawing the small cubes exactly

LIGHT = np.array([0.35, 0.85, 0.55]) / np.linalg.norm([0.35, 0.85, 0.55])


def voxel_cast(o, d, grid):
    """Walk each ray through the voxel grid (Amanatides & Woo) to its first full cube.
    Returns t, hit, the face normal and the cube (ix, iy, iz), -1 where nothing is hit."""
    g = torch.as_tensor(np.asarray(grid), dtype=torch.bool)
    n = g.shape[0]
    R = o.shape[0]
    t_hit = torch.full((R,), float('inf'))
    normal = torch.zeros(R, 3)
    cell_out = torch.full((R, 3), -1, dtype=torch.long)
    tn, tf, inbox = box_intersect(o, d)
    idx = torch.nonzero(inbox).squeeze(1)
    if idx.numel() == 0:
        return t_hit, torch.zeros(R, dtype=torch.bool), normal, cell_out
    oo, dd, t0 = o[idx], d[idx], tn[idx]
    inv = 1.0 / torch.where(dd.abs() < 1e-12, torch.full_like(dd, 1e-12), dd)
    axis = torch.minimum((0 - oo) * inv, (1 - oo) * inv).argmax(dim=1)
    cell = torch.floor((oo + (t0 + 1e-6)[:, None] * dd) * n).long().clamp(0, n - 1)
    step = torch.where(dd >= 0, 1, -1)
    tmax = ((cell + (step > 0).long()).float() / n - oo) * inv
    tdelta = inv.abs() / n
    tcur = t0.clone()
    alive = torch.arange(idx.numel())
    for _ in range(3 * n + 3):
        c = cell[alive]
        occ = g[c[:, 0], c[:, 1], c[:, 2]]
        if occ.any():
            h = alive[occ]
            gi = idx[h]
            t_hit[gi] = tcur[h]
            nrm = torch.zeros(h.numel(), 3)
            nrm[torch.arange(h.numel()), axis[h]] = -step[h, axis[h]].float()
            normal[gi] = nrm
            cell_out[gi] = cell[h]
            alive = alive[~occ]
        if alive.numel() == 0:
            break
        tm = tmax[alive]
        a = tm.argmin(dim=1)
        r = torch.arange(alive.numel())
        tcur[alive] = tm[r, a]
        axis[alive] = a
        cell[alive, a] += step[alive, a]
        tmax[alive, a] += tdelta[alive, a]
        cc = cell[alive]
        alive = alive[((cc >= 0) & (cc < n)).all(dim=1)]
        if alive.numel() == 0:
            break
    return t_hit, torch.isfinite(t_hit), normal, cell_out


def _lit(p, nrm, d, base):
    lam = (nrm @ torch.tensor(LIGHT, dtype=torch.float32)).clamp(min=0)
    head = (-(nrm * d).sum(-1)).clamp(min=0)
    return (base * (0.40 + 0.46 * lam + 0.22 * head)[:, None]).clamp(0, 1)


def shade_voxels(cam, w, h, grid=None):
    """The small cubes, Lambert-shaded with dark edges. Returns image (h, w, 3) and depth (h, w)."""
    grid = voxel_grid() if grid is None else grid
    o, d = cam.rays(w, h)
    t, hit, nrm, cell = voxel_cast(o, d, grid)
    img = torch.tensor(BG_COLOR, dtype=torch.float32).expand(o.shape[0], 3).clone()
    depth = torch.full((o.shape[0],), float('inf'))
    if hit.any():
        i = torch.nonzero(hit).squeeze(1)
        p = o[i] + t[i, None] * d[i]
        n = np.asarray(grid).shape[0]
        local = p * n - cell[i].float()
        in_face = nrm[i].abs() < 0.5
        e = torch.where(in_face, torch.minimum(local, 1 - local), torch.ones_like(local)).min(dim=1).values
        base = colour(p - nrm[i] * 1e-4)
        base = torch.where((e < 0.05)[:, None], base * 0.72, base)
        img[i] = _lit(p, nrm[i], d[i], base)
        depth[i] = t[i] * (d[i] @ torch.tensor(cam.R[2], dtype=torch.float32))
    return img.reshape(h, w, 3).numpy(), depth.reshape(h, w).numpy()


def pick(cam, px, py, w, h, grid=None):
    """The cube under a pixel: dict(o, d, t, point, normal, cell) or None."""
    grid = voxel_grid() if grid is None else grid
    o, d = cam.ray(px, py, w, h)
    t, hit, nrm, cell = voxel_cast(torch.tensor(o[None], dtype=torch.float32),
                                   torch.tensor(d[None], dtype=torch.float32), grid)
    if not bool(hit[0]):
        return None
    t = float(t[0])
    return dict(o=o, d=d, t=t, point=o + t * d, normal=nrm[0].numpy(), cell=tuple(cell[0].tolist()))


def cube_edges(lo, size):
    """The 12 edges of an axis-aligned cube, as pairs of 3D points."""
    lo = np.asarray(lo, float)
    c = [lo + size * np.array(v, float) for v in
         ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
    e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(c[a], c[b]) for a, b in e]


# ---------------------------------------------------------------- volume rendering

def composite(sigma, c, delta, bg=BG_COLOR):
    """The per-sample loop: alpha_i = 1 - exp(-sigma_i delta_i), T_i = prod_{j<i} (1 - alpha_j),
    w_i = T_i alpha_i, C = sum_i w_i c_i + T_{N+1} c_bg. Every intermediate is kept."""
    n = len(sigma)
    alpha = 1.0 - np.exp(-np.asarray(sigma) * np.asarray(delta))
    T = np.ones(n + 1)
    for i in range(n):
        T[i + 1] = T[i] * (1.0 - alpha[i])
    w = T[:n] * alpha
    c = np.asarray(c).reshape(n, 3)
    C_run = np.cumsum(w[:, None] * c, axis=0) if n else np.zeros((0, 3))
    C = (C_run[-1] if n else np.zeros(3)) + T[n] * np.asarray(bg)
    return dict(alpha=alpha, T=T, w=w, C_run=C_run, C=C)


def ray_breakdown(o, d, n):
    """N uniform samples between where the ray enters and leaves the cube, every quantity kept."""
    tn, tf, hit = box_intersect(o[None], d[None])
    if not bool(hit[0]):
        return None
    tn, tf = float(tn[0]), float(tf[0])
    ts = tn + (tf - tn) * np.arange(n) / n
    pts = o[None] + ts[:, None] * d[None]
    x = torch.tensor(pts, dtype=torch.float32)
    sigma = (SIGMA_MAX * occupancy(x)).numpy().astype(float)
    c = colour(x).numpy().astype(float)
    delta = np.append(ts[1:], tf) - ts
    out = composite(sigma, c, delta)
    out.update(t=ts, points=pts, sigma=sigma, c=c, delta=delta, tn=tn, tf=tf, o=o, d=d)
    return out


def sample_grid(tn, tf, n, stratified=False, gen=None):
    i = torch.arange(n, dtype=torch.float32)[None, :]
    u = torch.rand(tn.shape[0], n, generator=gen) if stratified else torch.zeros(1, n)
    return tn[:, None] + (tf - tn)[:, None] * (i + u) / n


def volume_render(o, d, field, n=64, stratified=False, gen=None):
    """field(X) -> (sigma, c). Returns pixel colours (R, 3)."""
    tn, tf, hit = box_intersect(o, d)
    tf = torch.where(hit, tf, tn)
    ts = sample_grid(tn, tf, n, stratified, gen)
    delta = (torch.cat([ts[:, 1:], tf[:, None]], dim=1) - ts).clamp(min=0)
    sigma, c = field(o[:, None, :] + ts[..., None] * d[:, None, :])
    alpha = 1 - torch.exp(-sigma * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha], dim=1), dim=1)
    w = trans[:, :-1] * alpha
    return (w[..., None] * c).sum(1) + trans[:, -1:] * torch.tensor(BG_COLOR, dtype=torch.float32)


def true_field(X):
    return SIGMA_MAX * occupancy(X), colour(X)


def render_image(cam, w, h=None, n=64, field=true_field, chunk=8192):
    h = h or w
    o, d = cam.rays(w, h)
    out = [volume_render(o[s:s + chunk], d[s:s + chunk], field, n) for s in range(0, o.shape[0], chunk)]
    return torch.cat(out).reshape(h, w, 3).numpy()


# ---------------------------------------------------------------- tab 4: carving, the photometric loss

CARVE_VIEWS = [(18.0, 12.0), (140.0, -30.0), (250.0, 38.0), (300.0, -10.0)]


class CarveLoss:
    """L(P) = mean over the pixels of a few views of |C_P - C_photo|^2. Everything the
    recursive field needs is precomputed, so one loss is a gather (about 10 ms)."""

    def __init__(self, res=64, n=96):
        cams = [orbit_camera(*v) for v in CARVE_VIEWS]
        os_, ds = zip(*[c.rays(res) for c in cams])
        o, d = torch.cat(os_), torch.cat(ds)
        tn, tf, hit = box_intersect(o, d)
        tf = torch.where(hit, tf, tn)
        ts = sample_grid(tn, tf, n)
        self.delta = (torch.cat([ts[:, 1:], tf[:, None]], dim=1) - ts).clamp(min=0)
        X = o[:, None, :] + ts[..., None] * d[:, None, :]
        self.inside = inside_cube(X).float()
        self.idx = [cell_index(X, k) for k in (1, 2)]
        self.c = colour(X)
        self.bg = torch.tensor(BG_COLOR, dtype=torch.float32)
        self.photos = self.render(MENGER)

    def render(self, P):
        P = torch.as_tensor(np.asarray(P, float), dtype=torch.float32)
        occ = self.inside * P[self.idx[0]] * P[self.idx[1]]
        alpha = 1 - torch.exp(-SIGMA_MAX * occ * self.delta)
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha], dim=1), dim=1)
        return ((trans[:, :-1] * alpha)[..., None] * self.c).sum(1) + trans[:, -1:] * self.bg

    def __call__(self, P):
        return float(((self.render(P) - self.photos) ** 2).sum(-1).mean())


# ---------------------------------------------------------------- the networks

class PosEnc(nn.Module):
    """gamma(x) = (x, sin(2^k pi x), cos(2^k pi x)), k = 0..n-1 (NeRF's positional encoding)."""

    def __init__(self, n):
        super().__init__()
        self.register_buffer('f', 2.0 ** torch.arange(n) * math.pi)

    def forward(self, x):
        xb = (x[..., None] * self.f).flatten(-2)
        return torch.cat([x, torch.sin(xb), torch.cos(xb)], dim=-1)


def mlp(n_in, hidden, n_out, depth):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    return nn.Sequential(*layers, nn.Linear(d, n_out))


N_FREQ, HIDDEN, DEPTH = 6, 128, 4
NET_TEXT = f'x → γ(x) ({N_FREQ} frequencies) → {DEPTH} × {HIDDEN} ReLU →'


class SDFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.net = PosEnc(N_FREQ), mlp(3 + 6 * N_FREQ, HIDDEN, 1, DEPTH)

    def forward(self, x):
        return self.net(self.enc(x)).squeeze(-1)


class NeRFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.net = PosEnc(N_FREQ), mlp(3 + 6 * N_FREQ, HIDDEN, 4, DEPTH)

    def forward(self, x):
        y = self.net(self.enc(x))
        return torch.relu(y[..., 0]), torch.sigmoid(y[..., 1:])


SDF_BOX = (-0.05, 1.05)


class SDFFit:
    """DeepSDF-style fit of one shape: random points near and far from the surface,
    L1 loss on the clamped signed distance."""

    def __init__(self, seed=0, lr=2e-3, batch=4096, clamp=0.1):
        torch.manual_seed(seed)
        self.net = SDFNet()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.batch, self.clamp, self.k, self.losses = batch, clamp, 0, []

    def step(self, n=1):
        for _ in range(n):
            far = torch.rand(self.batch, 3) * 1.2 - 0.1
            cand = torch.rand(4 * self.batch, 3) * 1.1 - 0.05
            near = cand[menger_sdf(cand).abs() < 0.03][:self.batch]
            x = torch.cat([far, near])
            f = menger_sdf(x).clamp(-self.clamp, self.clamp)
            with torch.enable_grad():
                loss = (self.net(x).clamp(-self.clamp, self.clamp) - f).abs().mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            self.losses.append(float(loss))
            self.k += 1

    def grid(self, G=88):
        g = torch.linspace(SDF_BOX[0], SDF_BOX[1], G)
        X = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), dim=-1).reshape(-1, 3)
        return torch.cat([self.net(X[i:i + 65536]) for i in range(0, X.shape[0], 65536)]).reshape(G, G, G)

    def query(self, p):
        return float(self.net(torch.tensor(np.asarray(p, float)[None], dtype=torch.float32))[0])


def trace_sdf_grid(vals, cam, w, h, steps=110):
    """Sphere-trace an SDF stored on a grid over SDF_BOX (trilinear lookups)."""
    lo, hi = SDF_BOX
    vol = vals.permute(2, 1, 0)[None, None]               # grid_sample wants [z, y, x]

    def f(p):
        q = (p - lo) / (hi - lo) * 2 - 1
        return F.grid_sample(vol, q[None, None, None], align_corners=True, padding_mode='border').reshape(-1)

    o, d = cam.rays(w, h)
    tn, tf, hit = box_intersect(o, d)
    t, act = tn.clone(), hit.clone()
    for _ in range(steps):
        idx = torch.nonzero(act).squeeze(1)
        if idx.numel() == 0:
            break
        v = f(o[idx] + t[idx, None] * d[idx])
        conv = v < 1e-3
        t[idx] = t[idx] + torch.where(conv, torch.zeros_like(v), 0.8 * v.clamp(min=1e-3))
        act[idx] = ~conv & (t[idx] < tf[idx])
    p = o + t[:, None] * d
    img = torch.tensor(BG_COLOR, dtype=torch.float32).expand(o.shape[0], 3).clone()
    i = torch.nonzero(hit & (t < tf)).squeeze(1)
    if i.numel():
        i = i[f(p[i]) < 5e-3]
        e = torch.eye(3) * 2e-3
        nrm = torch.stack([f(p[i] + e[k]) - f(p[i] - e[k]) for k in range(3)], dim=-1)
        nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        img[i] = _lit(p[i], nrm, d[i], colour(p[i]))
    return img.reshape(h, w, 3).numpy()


class NeRFFit:
    """Fit NeRFNet to photos of the sponge from N_VIEWS cameras: random batches of rays,
    stratified samples, the same volume rendering as tab 3, squared error."""

    N_VIEWS, RES, SAMPLES = 16, 64, 48

    def __init__(self, seed=0, lr=2e-3, batch=1024):
        torch.manual_seed(seed)
        az = [(i * 137.508) % 360 for i in range(self.N_VIEWS)]
        el = np.degrees(np.arcsin(np.linspace(-0.8, 0.8, self.N_VIEWS)))
        self.cams = [orbit_camera(a, e) for a, e in zip(az, el)]
        self.photos = [render_image(c, self.RES, n=256) for c in self.cams]
        rays = [c.rays(self.RES) for c in self.cams]
        self.o = torch.cat([r[0] for r in rays])
        self.d = torch.cat([r[1] for r in rays])
        self.C = torch.cat([torch.tensor(p).reshape(-1, 3) for p in self.photos])
        self.net = NeRFNet()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gen = torch.Generator().manual_seed(seed)
        self.batch, self.k, self.losses = batch, 0, []

    def step(self, n=1):
        for _ in range(n):
            i = torch.randint(0, self.o.shape[0], (self.batch,), generator=self.gen)
            with torch.enable_grad():
                pred = volume_render(self.o[i], self.d[i], self.net, self.SAMPLES, True, self.gen)
                loss = ((pred - self.C[i]) ** 2).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            self.losses.append(float(loss))
            self.k += 1

    def render(self, cam, w, h, n=64):
        return render_image(cam, w, h, n, field=self.net)


def psnr(mse):
    return 99.0 if mse <= 1e-10 else -10 * math.log10(mse)
