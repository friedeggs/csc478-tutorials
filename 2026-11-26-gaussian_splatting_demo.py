"""Gaussian splatting demo for Tutorial 11 (2026-11-26, 3D Gaussian Splatting vs NeRF).

A snowman with a gift box and a candy cane, rebuilt from photos three ways:

    1 Place      add, move, stretch, rotate and colour Gaussians by hand; P shows how the image is made
    2 Optimize   start from your Gaussians, add more with N, and let gradient descent fit them all
    3 vs NeRF    the same photos fitted by a NeRF: forward and backward pass side by side, speed,
                 depth and floaters
    4 Align      SuGaR's regularization: binary opacities, then flat Gaussians lying on the surface,
                 next to plain 3DGS trained for the same steps

Everywhere: drag empty space to orbit (every view is a new view), wheel to zoom, hold G for the true
snowman from this view, V for the training photos, 1-4 to change tab, Esc to quit.

Run:  python 2026-11-26-gaussian_splatting_demo.py      (--tab 2 starts on a tab)
"""
import argparse
import io
import json
import math
import time

import numpy as np
import pygame
import torch

import gs_lib as L

# ---------------------------------------------------------------- layout and colours

WIN_W, WIN_H = 1260, 720
VIEW = pygame.Rect(20, 64, 820, 604)
HALVES = (pygame.Rect(20, 64, 408, 604), pygame.Rect(432, 64, 408, 604))
PANEL = pygame.Rect(860, 64, 380, 604)

BG = (248, 250, 252)
FG = (15, 23, 42)
MUTED = (100, 116, 139)
FAINT = (148, 163, 184)
LINE = (226, 232, 240)
ACCENT = (37, 99, 235)
WHITE = (255, 255, 255)
SELECT = (139, 92, 246)
FLOATER = (236, 72, 153)
ALPHA_C = (37, 99, 235)
T_C = (22, 163, 74)
W_C = (220, 38, 38)
SIGMA_C = (100, 116, 139)
AXIS_C = [(239, 68, 68), (34, 197, 94), (59, 130, 246)]
NEAR_C, FAR_C = np.array([251, 146, 60]), np.array([96, 165, 250])
ON_SLATE = (226, 232, 240)

SANS = 'helveticaneue,helvetica,arial,dejavusans'
MONO = 'menlo,consolas,dejavusansmono,couriernew,monospace'
SUB = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')

TABS = [(1, 'Place'), (2, 'Optimize'), (3, 'vs NeRF'), (4, 'Align')]
HELP = {
    1: 'Double-click: add  ·  drag it: move  ·  Up/Down: depth  ·  drag a handle: stretch + rotate  ·  Q/E: spin  '
       '·  wheel on it: size  ·  [ ]: opacity  ·  I: eyedropper  ·  D: copy  ·  X: delete  ·  U: undo  ·  P: render step by step  '
       '·  V: training photos  ·  hold G: truth',
    2: 'Space: train / pause  ·  N: add 10 Gaussians (Shift: 50)  ·  E: outlines  ·  C: cameras  ·  R: start again '
       'from tab 1  ·  drag: orbit  ·  V: training photos  ·  hold G: truth',
    3: 'Space: train both / pause  ·  click: choose a pixel  ·  F: forward pass  ·  B: backward pass  ·  D: depth  '
       '·  O: floaters  ·  K: load pretrained  ·  V: training photos  ·  hold G: truth',
    4: 'Space: train both / pause  ·  M: colour / normals / flatness  ·  T: density / SDF term  ·  S: sample points  '
       '·  R: start again from tab 2  ·  K: from the pretrained 3DGS  ·  V: training photos  ·  hold G: truth',
}
OBJECTIVE = {
    1: 'A 3DGS scene is a list of Gaussians: position, scale, rotation, opacity, colour.',
    2: 'Gradient descent moves every Gaussian until the renders match all 24 photos.',
    3: 'Same compositing sum, different alphas: a few sorted Gaussians vs many samples of a network.',
    4: 'SuGaR: make every Gaussian an opaque flat disc lying on the surface.',
}
HANDLE_R = 2.0          # handles sit at 2 sigma along each axis
STAGES = ['Project', 'Sort', 'Composite', 'One pixel']
GOAL_DB = 25.0


def sub(n):
    return str(n).translate(SUB)


def to_rgb(c):
    return tuple(int(255 * min(1, max(0, x))) for x in c)


def np_surface(img, size=None):
    a = (np.clip(np.asarray(img), 0, 1) * 255).astype(np.uint8)
    s = pygame.surfarray.make_surface(np.ascontiguousarray(a.transpose(1, 0, 2)))
    if size is not None and s.get_size() != tuple(size):
        s = pygame.transform.smoothscale(s, size)
    return s


def depth_colours(z, lo, hi):
    """View depth -> colour (near: warm light, far: dark blue), slate where empty."""
    import matplotlib.cm as cm
    t = np.clip((np.asarray(z) - lo) / (hi - lo), 0, 1)
    img = cm.magma(1 - 0.85 * t)[..., :3]
    return np.where(np.isfinite(z)[..., None], img, L.BG)


def lerp_c(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class TexCache:
    """Equations rendered once with matplotlib's mathtext."""

    def __init__(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        self._figure = Figure
        self.cache = {}

    def get(self, tex, size=14, color=FG):
        key = (tex, size, color)
        if key not in self.cache:
            fig = self._figure(figsize=(1, 1), dpi=100)
            fig.text(0, 0, tex, fontsize=size, color='#%02x%02x%02x' % color, math_fontfamily='dejavusans')
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100, transparent=True, bbox_inches='tight', pad_inches=0.02)
            buf.seek(0)
            self.cache[key] = pygame.image.load(buf, 'tex.png').convert_alpha()
        return self.cache[key]


class Orbit:
    def __init__(self, az=20.0, el=12.0, dist=L.DIST):
        self.az, self.el, self.dist = az, el, dist

    def cam(self):
        return L.orbit_camera(self.az, self.el, self.dist)

    def key(self):
        return (round(self.az, 2), round(self.el, 2), round(self.dist, 3))

    def drag(self, dx, dy):
        self.az = (self.az - dx * 0.4) % 360
        self.el = max(-60.0, min(85.0, self.el + dy * 0.4))


# ---------------------------------------------------------------- the app

class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption('Tutorial 11 — Gaussian Splatting vs NeRF')
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.fonts = dict(title=pygame.font.SysFont(SANS, 21, bold=True), h=pygame.font.SysFont(SANS, 19, bold=True),
                          body=pygame.font.SysFont(SANS, 15), small=pygame.font.SysFont(SANS, 13),
                          tab=pygame.font.SysFont(SANS, 15, bold=True), mono=pygame.font.SysFont(MONO, 13),
                          monos=pygame.font.SysFont(MONO, 11), big=pygame.font.SysFont(MONO, 30, bold=True),
                          bold=pygame.font.SysFont(SANS, 14, bold=True))
        self.tex = TexCache()
        self.clock = pygame.time.Clock()
        self.tab = args.tab
        self.orbits = {1: Orbit(), 2: Orbit(), 3: Orbit(), 4: Orbit()}
        self.truth = L.TruthWorker()
        self.train_photos, self.held_photos = L.load_photos()
        self.drag = None
        self.mouse = (0, 0)
        self.hit = {'tabs': [], 'buttons': [], 'swatches': []}
        self.cache = {}
        self.last_click = (0.0, (0, 0))
        self.toast = None
        self.gallery = False
        self.thumbs = None
        # tab 1
        self.G = L.Gaussians(omax=L.OMAX_HAND)
        self.version = 0
        self.sel = None
        self.undo = []
        self.brush = L.PALETTE[0][1].copy()
        self.anim = None
        self.pix = None                   # chosen pixel, in view coordinates relative to the view's corner
        self.score = dict(version=-1, t=0.0, photos=None, view=None, view_key=None)
        # tab 2
        self.fit = None
        self.fit_run = False
        self.fit_from = 0
        self.outlines = False
        self.show_cams = False
        self.new_marks = None
        self.held_t = 0.0
        # tab 3
        self.nerf = None
        self.run3 = False
        self.depth_mode = False
        self.floater_mode = False
        self.fwd = None
        self.bwd = None
        self.pix3 = None
        self.nerf_job = None
        self.nerf_img = None
        self.nerf_key = None
        self.nerf_render_ms = None
        self.gs_render_ms = None
        self.nerf_floaters = None
        self.held3_t = 0.0
        # tab 4
        self.al = None
        self.al_run = False
        self.al_mode = 1
        self.al_term = 'density'
        self.show_samples = False

    # ------------------------------------------------------------ helpers

    def text(self, s, x, y, font='body', col=FG):
        t = self.fonts[font].render(s, True, col)
        self.screen.blit(t, (x, y))
        return t.get_width()

    def rtext(self, s, x, y, font='body', col=FG):
        t = self.fonts[font].render(s, True, col)
        self.screen.blit(t, (x - t.get_width(), y))

    def wrap(self, s, width, font='body'):
        f = self.fonts[font]
        lines, cur = [], ''
        for w in s.split(' '):
            nxt = f'{cur} {w}'.strip()
            if cur and f.size(nxt)[0] > width:
                lines.append(cur)
                cur = w
            else:
                cur = nxt
        return lines + [cur]

    def para(self, s, x, y, width=PANEL.w - 48, font='body', col=FG, lh=20):
        for line in self.wrap(s, width, font):
            self.text(line, x, y, font, col)
            y += lh
        return y

    def eq(self, tex, x, y, size=14, col=FG):
        s = self.tex.get(tex, size, col)
        self.screen.blit(s, (x, y))
        return y + s.get_height()

    def button(self, label, action, x, y, primary=False):
        t = self.fonts['small'].render(label, True, WHITE if primary else FG)
        r = pygame.Rect(x, y, t.get_width() + 22, 28)
        pygame.draw.rect(self.screen, ACCENT if primary else WHITE, r, border_radius=8)
        if not primary:
            pygame.draw.rect(self.screen, LINE, r, 1, border_radius=8)
        self.screen.blit(t, (r.x + 11, r.y + 6))
        self.hit['buttons'].append((r, action))
        return r.right + 6

    def panel(self, title):
        pygame.draw.rect(self.screen, WHITE, PANEL, border_radius=12)
        pygame.draw.rect(self.screen, LINE, PANEL, 1, border_radius=12)
        self.text(title, PANEL.x + 24, PANEL.y + 20, 'h')
        return PANEL.y + 54

    def sparkline(self, values, x, y, w, h, col=ACCENT, goal=None):
        pygame.draw.line(self.screen, LINE, (x, y + h), (x + w, y + h))
        if len(values) < 2:
            return
        lo, hi = min(values + ([goal] if goal else [])) - 0.5, max(values + ([goal] if goal else [])) + 0.5
        Y = lambda v: y + h - (v - lo) / (hi - lo) * h
        if goal:
            for xx in range(x, x + w, 8):
                pygame.draw.line(self.screen, FAINT, (xx, Y(goal)), (xx + 4, Y(goal)))
        pts = [(x + i / (len(values) - 1) * w, Y(v)) for i, v in enumerate(values)]
        pygame.draw.lines(self.screen, col, False, pts, 2)

    def say(self, msg):
        self.toast = (msg, time.time())

    def dragging(self):
        return self.drag is not None and self.drag.get('moved') and self.drag.get('kind') == 'orbit'

    def cam(self, tab=None):
        return self.orbits[tab or self.tab].cam()

    def rect(self):
        return VIEW

    def res(self, rect, scale=None):
        s = scale or (5 if self.dragging() else 3)
        return max(8, rect.w // s), max(8, rect.h // s)

    def project(self, X, rect=VIEW, cam=None):
        cam = cam or self.cam()
        u, v, z = cam.project(X, rect.w, rect.h)
        return rect.x + u, rect.y + v, z

    def g_footprints(self, G, cam, rect=VIEW):
        """Every Gaussian's 2D centre (screen) and covariance (screen px^2), in G's order."""
        if len(G) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0)
        mean, R, scale, _, _ = G.tensors()
        u, v, z, M = L.project(cam, rect.w, rect.h, mean, R, scale)
        return (np.stack([u.numpy() + rect.x, v.numpy() + rect.y], 1).astype(float), M.numpy().astype(float),
                z.numpy().astype(float))

    def ellipse(self, mu, cov, col, width=1, r=HANDLE_R):
        pts = L.ellipse_points(mu, cov, r, 36)
        if np.all(np.isfinite(pts)) and np.abs(pts).max() < 1e5:
            pygame.draw.polygon(self.screen, col, [tuple(p) for p in pts], width)

    def clip(self, rect=VIEW):
        app = self

        class _Clip:
            def __enter__(self):
                app.screen.set_clip(rect)

            def __exit__(self, *a):
                app.screen.set_clip(None)
        return _Clip()

    def truth_surface(self, rect, cam_key, cam):
        """The exact render for this view if the background thread has it, else the nearest photo."""
        w, h = self.res(rect, 3)
        key = (cam_key, w, h)
        img = self.truth.get(key)
        if img is not None:
            return np_surface(img, rect.size), 'the true snowman from this view'
        if not self.dragging():
            self.truth.request(key, cam, w, h)
        i = L.nearest_view(cam)
        a, e = L.TRAIN_VIEWS[i]
        ph = self.train_photos[i]
        s = min(rect.w, rect.h)
        surf = pygame.Surface(rect.size)
        surf.fill(to_rgb(L.BG))
        surf.blit(np_surface(ph, (s, s)), ((rect.w - s) // 2, (rect.h - s) // 2))
        return surf, f'rendering the truth...  nearest photo (az {a}°, el {e}°)'

    def splat_surface(self, name, G, rect, extra=()):
        """Cached splat render of G for this tab's view (re-rendered when G, the view or the size changes)."""
        orbit = self.orbits[self.tab]
        w, h = self.res(rect)
        key = (orbit.key(), w, h, extra)
        c = self.cache.get(name)
        if c is None or c['key'] != key:
            t0 = time.perf_counter()
            out = L.splat(orbit.cam(), w, h, G)
            ms = 1000 * (time.perf_counter() - t0)
            dep = np.where(out['cover'].numpy() > 0.5, out['depth'].numpy(), np.inf)   # as for the NeRF
            c = dict(key=key, img=out['img'].numpy(), depth=dep, ms=ms, w=w, h=h)
            c['surf'] = np_surface(c['img'], rect.size)
            self.cache[name] = c
        return c

    def holding_g(self):
        return pygame.key.get_pressed()[pygame.K_g]

    def view_label(self, s, rect=VIEW, col=ON_SLATE):
        t = self.fonts['small'].render(s, True, col)
        self.screen.blit(t, (rect.x + 12, rect.y + 10))

    # ------------------------------------------------------------ frame

    def draw_header(self):
        self.text('Gaussian splatting vs NeRF', 20, 20, 'title')
        x = VIEW.right - 470
        for k, name in TABS:
            on = k == self.tab
            t = self.fonts['tab'].render(f'{k}  {name}', True, WHITE if on else FG)
            r = pygame.Rect(x, 16, t.get_width() + 28, 34)
            pygame.draw.rect(self.screen, ACCENT if on else WHITE, r, border_radius=17)
            if not on:
                pygame.draw.rect(self.screen, LINE, r, 1, border_radius=17)
            self.screen.blit(t, (r.x + 14, r.y + 8))
            self.hit['tabs'].append((r, k))
            x = r.right + 8

    def draw(self):
        self.screen.fill(BG)
        self.hit = {'tabs': [], 'buttons': [], 'swatches': [], 'photos': []}
        self.draw_header()
        getattr(self, f'draw_tab{self.tab}')()
        if self.gallery:
            self.draw_gallery()
        for i, line in enumerate(self.wrap(HELP[self.tab], WIN_W - 40, 'small')[:2]):
            self.text(line, 20, 676 + 18 * i, 'small', MUTED)
        if self.toast and time.time() - self.toast[1] < 3:
            t = self.fonts['bold'].render(self.toast[0], True, WHITE)
            r = pygame.Rect(0, 0, t.get_width() + 28, 34)
            r.midbottom = (VIEW.centerx, VIEW.bottom - 14)
            pygame.draw.rect(self.screen, SELECT, r, border_radius=10)
            self.screen.blit(t, (r.x + 14, r.y + 9))
        pygame.display.flip()

    # ============================================================ the training photos

    def toggle_gallery(self):
        self.gallery = not self.gallery
        self.drag = None

    def jump_to_photo(self, i):
        """Put this tab's camera exactly where training photo i was taken."""
        a, e = L.TRAIN_VIEWS[i]
        o = self.orbits[self.tab]
        o.az, o.el, o.dist = float(a), float(e), L.DIST
        self.gallery = False
        self.say(f'Camera at photo {i + 1} (az {a}°, el {e}°): hold G to compare')

    def draw_gallery(self):
        """The 24 training photos over the view; click one to look from where it was taken."""
        shade = pygame.Surface(VIEW.size, pygame.SRCALPHA)
        shade.fill((15, 23, 42, 255))
        self.screen.blit(shade, VIEW.topleft)
        if self.thumbs is None:
            self.thumbs = [np_surface(p, (108, 108)) for p in self.train_photos]
        self.text('The 24 training photos: what the fit has to match', VIEW.x + 20, VIEW.y + 14, 'bold', WHITE)
        self.text('Click one to move the camera there (then hold G to compare).  V or click outside to close.',
                  VIEW.x + 20, VIEW.y + 34, 'small', ON_SLATE)
        near = L.nearest_view(self.cam())
        cols, size, gap = 6, 108, 14
        x0 = VIEW.x + (VIEW.w - cols * size - (cols - 1) * gap) // 2
        y0 = VIEW.y + 62
        for i, th in enumerate(self.thumbs):
            r = pygame.Rect(x0 + (i % cols) * (size + gap), y0 + (i // cols) * (size + 18), size, size)
            self.screen.blit(th, r)
            hover = r.collidepoint(self.mouse)
            col = ACCENT if i == near else (WHITE if hover else (71, 85, 105))
            pygame.draw.rect(self.screen, col, r.inflate(4, 4), 3 if (i == near or hover) else 1)
            a, e = L.TRAIN_VIEWS[i]
            self.text(f'{i + 1}.  az {a}°  el {e}°', r.x, r.bottom + 2, 'small', ON_SLATE if i != near else WHITE)
            self.hit['photos'].append((r, i))
        self.text('blue: the photo nearest to your current view.  3 more views are held out for testing and never '
                  'shown to the fit.', x0, VIEW.bottom - 22, 'small', FAINT)

    # ============================================================ tab 1: place Gaussians by hand

    def edited(self, push=True):
        self.version += 1
        self.cache.pop('g1', None)

    def snapshot(self):
        self.undo.append((self.G.copy(), self.sel))
        self.undo = self.undo[-60:]

    def undo_edit(self):
        if self.undo:
            self.G, self.sel = self.undo.pop()
            self.anim = None
            self.edited()

    def load_start(self, level):
        self.snapshot()
        self.G = L.hand_gaussians(level, L.OMAX_HAND)
        self.sel = None
        self.anim = None
        self.edited()
        self.say(f'Loaded the instructor\'s {len(self.G)} Gaussians')

    def handles(self, cam):
        """Screen positions of the selected Gaussian's six axis handles: list of (pos, axis, sign, depth)."""
        if self.sel is None:
            return []
        R = self.G.R()[self.sel]
        mu, s = self.G.mean[self.sel], self.G.scale[self.sel]
        out = []
        cu, cv, _ = self.project(mu[None], VIEW, cam)
        for k in range(3):
            for sign in (1, -1):
                P = mu + sign * HANDLE_R * s[k] * R[:, k]
                u, v, z = self.project(P[None], VIEW, cam)
                if math.hypot(u[0] - cu[0], v[0] - cv[0]) > 7 and z[0] > L.NEAR:
                    out.append(((float(u[0]), float(v[0])), k, sign, float(z[0])))
        return out

    def pick_gaussian(self, pos, cam):
        rows, _, _ = L.pixel_breakdown(cam, VIEW.w, VIEW.h, self.G, pos[0] - VIEW.x, pos[1] - VIEW.y)
        if not rows:
            return None
        return max(rows, key=lambda r: r['w'])['i']

    def add_gaussian(self, pos, cam):
        self.snapshot()
        z = float((L.CENTER - cam.eye) @ cam.R[2])
        P = cam.unproject(pos[0] - VIEW.x, pos[1] - VIEW.y, z, VIEW.w, VIEW.h)
        self.sel = self.G.add(P, scale=(0.08, 0.08, 0.08), color=self.brush, opacity=0.75 * self.G.omax)
        self.edited()

    def depth_move(self, ds):
        if self.sel is None:
            return
        cam = self.cam()
        d = self.G.mean[self.sel] - cam.eye
        self.G.mean[self.sel] += ds * d / np.linalg.norm(d)
        self.edited()

    def spin(self, deg):
        if self.sel is None:
            return
        self.snapshot()
        R = L.axis_angle(self.cam().R[2], deg) @ self.G.R()[self.sel]
        self.G.set_R(self.sel, R)
        self.edited()

    def set_opacity(self, f):
        if self.sel is None:
            return
        self.snapshot()
        self.G.opacity[self.sel] = float(np.clip(self.G.opacity[self.sel] * f, 0.02, 0.99 * self.G.omax))
        self.edited()

    def set_colour(self, c):
        self.brush = np.asarray(c, float).copy()
        if self.sel is not None:
            self.snapshot()
            self.G.color[self.sel] = self.brush
            self.edited()

    def eyedropper(self):
        if not VIEW.collidepoint(self.mouse):
            return
        c = L.truth_pixel(self.cam(), self.mouse[0] - VIEW.x, self.mouse[1] - VIEW.y, VIEW.w, VIEW.h)
        if c is None:
            self.say('That pixel is background')
            return
        self.set_colour(c)

    def duplicate(self):
        if self.sel is None:
            return
        self.snapshot()
        i = self.sel
        cam = self.cam()
        self.sel = self.G.add(self.G.mean[i] + 0.12 * cam.R[0], self.G.R()[i], self.G.scale[i], self.G.color[i],
                              self.G.opacity[i])
        self.edited()

    def delete(self):
        if self.sel is None:
            return
        self.snapshot()
        self.G.remove(self.sel)
        self.sel = None
        self.edited()

    def update_scores(self, cam_key, cam):
        sc = self.score
        if sc['version'] != self.version and time.time() - sc['t'] > 0.3:
            sc['version'], sc['t'] = self.version, time.time()
            cams = L.photo_cams()
            r = np.stack([L.splat(c, L.PHOTO_RES, L.PHOTO_RES, self.G)['img'].numpy() for c in cams])
            sc['photos'] = [L.psnr(float(((r[i] - self.train_photos[i]) ** 2).mean())) for i in range(len(cams))]
            sc['view_key'] = None
        vk = (cam_key, self.version)
        if sc['view_key'] != vk:
            w, h = self.res(VIEW, 3)
            tr = self.truth.get((cam_key, w, h))
            c = self.cache.get('g1')
            if tr is not None and c is not None and (c['w'], c['h']) == (w, h):
                sc['view'] = L.psnr(float(((c['img'] - tr) ** 2).mean()))
                sc['view_key'] = vk

    def draw_tab1(self):
        orbit = self.orbits[1]
        cam = orbit.cam()
        if self.anim is not None:
            self.draw_anim()
            return
        c = self.splat_surface('g1', self.G, VIEW, (self.version,))
        g = self.holding_g()
        if g:
            surf, label = self.truth_surface(VIEW, orbit.key(), cam)
        else:
            surf, label = c['surf'], OBJECTIVE[1]
            self.truth_surface(VIEW, orbit.key(), cam)       # keep the truth coming for the score
        self.screen.blit(surf, VIEW.topleft)
        with self.clip():
            if not g and self.sel is not None and self.sel < len(self.G):
                mu2, cov2, _ = self.g_footprints(self.G, cam)
                self.ellipse(mu2[self.sel], cov2[self.sel], SELECT, 2)
                cu, cv = float(mu2[self.sel][0]), float(mu2[self.sel][1])
                for (p, k, sign, _) in self.handles(cam):
                    pygame.draw.line(self.screen, AXIS_C[k], (cu, cv), p, 1)
                    pygame.draw.circle(self.screen, WHITE, p, 6)
                    pygame.draw.circle(self.screen, AXIS_C[k], p, 5 if sign > 0 else 4, 0 if sign > 0 else 2)
                pygame.draw.circle(self.screen, SELECT, (cu, cv), 4)
            if len(self.G) == 0 and not g:
                t = self.fonts['h'].render('Double-click to add your first Gaussian (or L for a start)', True, ON_SLATE)
                self.screen.blit(t, t.get_rect(center=VIEW.center))
        self.view_label(label)
        pygame.draw.rect(self.screen, LINE, VIEW, 1)
        self.update_scores(orbit.key(), cam)
        self.panel1()

    def panel1(self):
        y = self.panel('Place Gaussians')
        x0 = PANEL.x + 24
        y = self.eq(r'$\Sigma = R\,S\,S^\top R^\top,\quad \alpha = \min(0.99,\ o\,G(x))$', x0, y, 13) + 10
        sc = self.score
        self.text(f'{len(self.G)}', x0, y, 'big')
        self.text('Gaussians', x0 + 4 + self.fonts['big'].size(f'{len(self.G)}')[0] + 6, y + 12, 'body', MUTED)
        y += 42
        v = sc['view']
        self.text('PSNR from this view', x0, y, 'small', MUTED)
        self.rtext('…' if v is None or sc['view_key'] is None else f'{v:.1f} dB', PANEL.right - 24, y, 'mono')
        y += 20
        if sc['photos'] is not None:
            m = float(np.mean(sc['photos']))
            self.text('mean PSNR over the 24 photos', x0, y, 'small', MUTED)
            self.rtext(f'{m:.1f} dB', PANEL.right - 24, y, 'mono')
            y += 18
            vals = sc['photos']
            bw = (PANEL.w - 48) / len(vals)
            for i, p in enumerate(vals):
                hgt = max(1, min(30, (p - 10) * 2))
                pygame.draw.rect(self.screen, ACCENT if i < 12 else (96, 165, 250),
                                 (x0 + i * bw, y + 30 - hgt, bw - 1, hgt))
            y += 34
            self.text('each photo: ring at 10° | ring at 40°', x0, y, 'small', FAINT)
            y += 22
        pygame.draw.line(self.screen, LINE, (x0, y), (PANEL.right - 24, y))
        y += 10
        if self.sel is not None and self.sel < len(self.G):
            i = self.sel
            R = self.G.R()[i]
            yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
            tilt = math.degrees(math.acos(np.clip(R[1, 1], -1, 1)))
            self.text(f'Gaussian {i + 1}', x0, y, 'bold')
            y += 22
            rows = [('position μ', '(' + ', '.join(f'{a:+.2f}' for a in self.G.mean[i]) + ')'),
                    ('scale s (σ per axis)', '(' + ', '.join(f'{a:.3f}' for a in self.G.scale[i]) + ')'),
                    ('rotation (yaw, tilt)', f'{yaw:+.0f}°, {tilt:.0f}°'),
                    ('opacity o', f'{self.G.opacity[i]:.2f} of max {self.G.omax:g}')]
            for k, val in rows:
                self.text(k, x0, y, 'small', MUTED)
                self.rtext(val, PANEL.right - 24, y, 'mono')
                y += 19
            self.text('colour c', x0, y, 'small', MUTED)
            pygame.draw.rect(self.screen, to_rgb(self.G.color[i]), (PANEL.right - 60, y, 36, 16), border_radius=4)
            pygame.draw.rect(self.screen, LINE, (PANEL.right - 60, y, 36, 16), 1, border_radius=4)
            y += 24
        else:
            y = self.para('Click a Gaussian to select it. Double-click empty space to add one at the depth of '
                          'the centre of the scene.', x0, y, font='small', col=MUTED, lh=17) + 6
        self.text('Colour (I: pick from the truth under the mouse)', x0, y, 'small', MUTED)
        y += 20
        for k, (name, col) in enumerate(L.PALETTE):
            r = pygame.Rect(x0 + k * 41, y, 34, 26)
            pygame.draw.rect(self.screen, to_rgb(col), r, border_radius=6)
            on = np.allclose(col, self.brush)
            pygame.draw.rect(self.screen, ACCENT if on else LINE, r, 2 if on else 1, border_radius=6)
            self.hit['swatches'].append((r, col))
        y += 38
        x = self.button('Render step by step (P)', self.start_anim, x0, y, primary=True)
        self.button('Photos (V)', self.toggle_gallery, x, y)
        y += 36
        x = self.button('Load 7 (L)', lambda: self.load_start(0), x0, y)
        x = self.button('Load 30 (Shift+L)', lambda: self.load_start(1), x, y)
        self.button('Undo (U)', self.undo_edit, x, y)
        y = PANEL.bottom - 58
        self.para(f'Here opacity may go up to {L.OMAX_HAND:g}: α = min(0.99, o·G) then has a flat solid core, so a few '
                  f'Gaussians look solid. Tabs 2 and 3 use the paper\'s o ≤ 1.', x0, y, font='small', col=FAINT, lh=16)

    # ------------------------------------------------------------ tab 1: the rendering animation

    def start_anim(self):
        if len(self.G) == 0:
            self.say('Add or load some Gaussians first')
            return
        self.sel = None
        cam = self.cam(1)
        w, h = self.res(VIEW, 3 if len(self.G) < 120 else 4)
        sp = L.splat(cam, w, h, self.G, keep=True)
        sx, sy = VIEW.w / w, VIEW.h / h
        n = sp['n_front']
        order = sp['order'].numpy()
        mu = np.stack([sp['u'].numpy() * sx + VIEW.x, sp['v'].numpy() * sy + VIEW.y], 1).astype(float)
        cov = sp['cov'].numpy().astype(float) * np.array([[sx * sx, sx * sy], [sx * sy, sy * sy]])
        if self.pix is None:
            self.pix = (VIEW.w // 2, VIEW.h // 2)
        self.anim = dict(cam=cam, sp=sp, w=w, h=h, n=n, order=order, mu=mu, cov=cov, z=sp['z'].numpy(),
                         stage=0, k=0.0, play=True, frames={})
        self.anim_pixel()

    def anim_pixel(self):
        a = self.anim
        px, py = self.pix
        rows, C, T = L.pixel_breakdown(a['cam'], VIEW.w, VIEW.h, self.G, px, py)
        a['rows'], a['C'], a['Tend'] = rows, C, T
        a['truth_px'] = L.truth_pixel(a['cam'], px, py, VIEW.w, VIEW.h)

    def anim_len(self):
        a = self.anim
        return {0: a['n'], 1: a['n'], 2: a['n'], 3: max(1, len(a['rows']))}[a['stage']]

    def anim_rate(self):
        a = self.anim
        return {0: max(5.0, a['n'] / 4), 1: max(8.0, a['n'] / 1.5), 2: max(3.0, a['n'] / 5), 3: 2.5}[a['stage']]

    def anim_step(self, d):
        a = self.anim
        k = int(a['k']) + d
        if k > self.anim_len():
            if a['stage'] < 3:
                a['stage'] += 1
                k = 0
            else:
                k = self.anim_len()
        elif k < 0:
            if a['stage'] > 0:
                a['stage'] -= 1
                k = self.anim_len()
            else:
                k = 0
        a['k'] = float(k)
        a['play'] = False

    def update_anim(self, dt):
        a = self.anim
        if not a['play']:
            return
        a['k'] += dt * self.anim_rate()
        if a['k'] >= self.anim_len() + 0.999:
            if a['stage'] < 3:
                a['stage'] += 1
                a['k'] = 0.0
            else:
                a['k'] = float(self.anim_len())
                a['play'] = False

    def composite_surface(self, k):
        a = self.anim
        key = ('c', k)
        if key not in a['frames']:
            img, Tk = L.partial_composite(a['sp'], k)
            a['frames'] = {kk: v for kk, v in a['frames'].items() if kk[1] in (k - 1, k)}
            a['frames'][key] = (np_surface(img.reshape(a['h'], a['w'], 3).numpy(), VIEW.size),
                                np_surface(np.repeat(Tk.reshape(a['h'], a['w'], 1).numpy(), 3, -1), (200, 148)))
        return a['frames'][key]

    def depth_col(self, j):
        a = self.anim
        z = a['z']
        t = (z[j] - z.min()) / max(1e-6, z.max() - z.min())
        return tuple(int(c) for c in NEAR_C + (FAR_C - NEAR_C) * t)

    def draw_ellipsoid_wire(self, i_sorted, cam, col, t):
        """The 3D Gaussian's three principal 2-sigma ellipses, projected exactly (perspective)."""
        gi = int(self.anim['order'][i_sorted])
        R = self.G.R()[gi]
        mu, s = self.G.mean[gi], self.G.scale[gi]
        th = np.linspace(0, 2 * math.pi, 40)
        for a_, b_ in ((0, 1), (1, 2), (0, 2)):
            P = mu + HANDLE_R * (np.cos(th)[:, None] * s[a_] * R[:, a_] + np.sin(th)[:, None] * s[b_] * R[:, b_])
            u, v, z = self.project(P, VIEW, cam)
            if (z > L.NEAR).all():
                pygame.draw.lines(self.screen, lerp_c(col, (255, 255, 255), 0.3 * (1 - t)), True,
                                  list(zip(u, v)), 2)

    def draw_anim(self):
        a = self.anim
        cam = a['cam']
        n, k, st = a['n'], int(a['k']), a['stage']
        if st <= 1:
            self.screen.fill(to_rgb(L.BG), VIEW)
        elif st == 2:
            surf, tsurf = self.composite_surface(min(k, n))
            self.screen.blit(surf, VIEW.topleft)
        else:
            self.screen.blit(self.composite_surface(n)[0], VIEW.topleft)
        with self.clip():
            if st == 0:
                for j in range(min(k, n)):
                    self.ellipse(a['mu'][j], a['cov'][j], to_rgb(a['sp']['color'][j].numpy()), 2)
                if k < n:
                    frac = a['k'] - k
                    col = to_rgb(a['sp']['color'][k].numpy())
                    if frac < 0.55:
                        self.draw_ellipsoid_wire(k, cam, col, frac / 0.55)
                    else:
                        self.ellipse(a['mu'][k], a['cov'][k], SELECT, 3)
                    pygame.draw.circle(self.screen, SELECT, a['mu'][k], 4)
            elif st == 1:
                for j in range(n):
                    shown = j < k
                    self.ellipse(a['mu'][j], a['cov'][j], self.depth_col(j) if shown else (120, 130, 145),
                                 2 if shown else 1)
                for j in range(min(k, n)):
                    t = self.fonts['monos'].render(str(j + 1), True, FG)
                    r = t.get_rect(center=a['mu'][j])
                    pygame.draw.rect(self.screen, self.depth_col(j), r.inflate(6, 2), border_radius=4)
                    self.screen.blit(t, r)
            elif st == 2:
                if k < n:
                    self.ellipse(a['mu'][k], a['cov'][k], SELECT, 2)
                inset = pygame.Rect(VIEW.right - 212, VIEW.y + 12, 200, 148)
                self.screen.blit(tsurf, inset)
                pygame.draw.rect(self.screen, WHITE, inset, 1)
                self.text('transmittance T (white = still clear)', inset.x, inset.bottom + 4, 'small', ON_SLATE)
            if st >= 2 or st == 0:
                self.crosshair((VIEW.x + self.pix[0], VIEW.y + self.pix[1]))
            if st == 3:
                for row in a['rows']:
                    j = int(np.nonzero(a['order'] == row['i'])[0][0])
                    self.ellipse(a['mu'][j], a['cov'][j], SELECT, 1)
        self.view_label(f'Rendering step by step:  {st + 1}. {STAGES[st]}   ({"playing" if a["play"] else "paused"})')
        pygame.draw.rect(self.screen, LINE, VIEW, 1)
        self.panel_anim()

    def crosshair(self, p, col=WHITE):
        x, y = p
        pygame.draw.circle(self.screen, (15, 23, 42), (x, y), 9, 3)
        pygame.draw.circle(self.screen, col, (x, y), 9, 1)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(self.screen, col, (x + 11 * dx, y + 11 * dy), (x + 18 * dx, y + 18 * dy), 2)

    def panel_anim(self):
        a = self.anim
        y = self.panel('How the image is made')
        x0 = PANEL.x + 24
        n, k, st = a['n'], int(a['k']), a['stage']
        for j, name in enumerate(STAGES):
            col = ACCENT if j == st else (FG if j < st else FAINT)
            self.text(f'{j + 1} {name}', x0 + j * 84, y, 'bold' if j == st else 'small', col)
        y += 28
        if st == 0:
            y = self.para('Each 3D Gaussian becomes a 2D Gaussian on the image: its centre is projected like a point, '
                          'its covariance through the camera\'s local linear map J.', x0, y, font='small', col=MUTED,
                          lh=17) + 6
            y = self.eq(r"$\mu' = \pi(W\mu),\qquad \Sigma' = J\,W\,\Sigma\,W^\top J^\top$", x0, y, 14) + 10
            j = min(k, n - 1)
            gi = int(a['order'][j])
            Xc = (self.G.mean[gi] - a['cam'].eye) @ a['cam'].R.T
            cv = a['cov'][j]
            lines = [f'Gaussian {j + 1} of {n}',
                     'μ  = (' + ', '.join(f'{v:+.2f}' for v in self.G.mean[gi]) + ')',
                     'Wμ = (' + ', '.join(f'{v:+.2f}' for v in Xc) + ')  in the camera',
                     f"μ' = ({a['mu'][j][0] - VIEW.x:.0f}, {a['mu'][j][1] - VIEW.y:.0f}) px,  depth z = {Xc[2]:.2f}",
                     f"Σ' = [[{cv[0, 0]:7.1f} {cv[0, 1]:7.1f}]", f"      [{cv[1, 0]:7.1f} {cv[1, 1]:7.1f}]]  px²"]
            for s in lines:
                self.text(s, x0, y, 'mono')
                y += 19
        elif st == 1:
            y = self.para('Sort the Gaussians by depth z of their centres. Compositing goes front to back, so the '
                          'nearest one is drawn first and hides what is behind it.', x0, y, font='small', col=MUTED,
                          lh=17) + 8
            for j in range(min(k, n, 14)):
                gi = int(a['order'][j])
                pygame.draw.rect(self.screen, self.depth_col(j), (x0, y + 2, 12, 12), border_radius=3)
                pygame.draw.rect(self.screen, to_rgb(self.G.color[gi]), (x0 + 18, y + 2, 12, 12), border_radius=3)
                self.text(f'{j + 1:>3}.  z = {a["z"][j]:.3f}', x0 + 40, y, 'mono')
                y += 18
            if n > 14 and k > 14:
                self.text(f'... {n - 14} more', x0 + 40, y, 'small', MUTED)
        elif st == 2:
            y = self.para('Add the Gaussians one at a time, front to back. Each covers a fraction α of what is still '
                          'visible; T is how much light still gets through.', x0, y, font='small', col=MUTED,
                          lh=17) + 6
            y = self.eq(r'$\alpha_i = \min(0.99,\ o_i\,e^{-\frac{1}{2}d^\top\Sigma_i^{\prime -1}d})$', x0, y, 13) + 4
            y = self.eq(r'$C \leftarrow C + T\,\alpha_i\,c_i,\qquad T \leftarrow T\,(1-\alpha_i)$', x0, y, 13) + 10
            self.text(f'Gaussian {min(k, n)} of {n} added', x0, y, 'bold')
            y += 24
            j = min(k, n) - 1
            gi = int(a['order'][j]) if j >= 0 else -1
            row = next((r for r in a['rows'] if r['i'] == gi), None)
            self.text('at the chosen pixel (click to move it):', x0, y, 'small', MUTED)
            y += 20
            if j < 0:
                self.text('nothing added yet: C = 0, T = 1', x0, y, 'mono')
            elif row is None:
                self.text(f'Gaussian {j + 1} does not reach this pixel', x0, y, 'mono')
                y += 18
                self.text('(α < 1/255, skipped)', x0, y, 'mono', MUTED)
            else:
                for s in [f'G = exp(-½ dᵀΣ\'⁻¹d) = {row["g"]:.3f}',
                          f'α = min(0.99, {row["o"]:.2f}·{row["g"]:.3f}) = {row["alpha"]:.3f}',
                          f'T = {row["T"]:.3f}  →  w = Tα = {row["w"]:.3f}',
                          f'T ← {row["T"]:.3f}·(1 − {row["alpha"]:.3f}) = {row["T"] * (1 - row["alpha"]):.3f}']:
                    self.text(s, x0, y, 'mono')
                    y += 19
        else:
            y = self.para('Every Gaussian that touches the chosen pixel, front to back. The pixel is the sum of their '
                          'colours weighted by w = T α, plus the background for what is left.', x0, y, font='small',
                          col=MUTED, lh=17) + 4
            self.text('  i      z      α      T      w    C so far', x0, y, 'monos', MUTED)
            y += 16
            rows = a['rows']
            for r_i, r in enumerate(rows[:min(len(rows), max(1, k + 1), 12)]):
                j = int(np.nonzero(a['order'] == r['i'])[0][0])
                pygame.draw.rect(self.screen, to_rgb(r['c']), (x0, y + 1, 10, 12), border_radius=2)
                self.text(f' {j + 1:>3} {r["z"]:6.2f} {r["alpha"]:6.3f} {r["T"]:6.3f} {r["w"]:6.3f}', x0 + 10, y, 'monos')
                pygame.draw.rect(self.screen, to_rgb(r['C']), (PANEL.right - 60, y + 1, 30, 12), border_radius=2)
                y += 17
            if not rows:
                self.text('no Gaussian reaches this pixel: C = background', x0, y, 'small', MUTED)
                y += 18
            y += 8
            tot = sum(r['w'] for r in rows)
            self.text(f'Σ w = {tot:.3f},  T_end = {a["Tend"]:.3f}  (sum = 1)', x0, y, 'mono')
            y += 24
            self.text('rendered', x0, y, 'small', MUTED)
            pygame.draw.rect(self.screen, to_rgb(a['C']), (x0 + 70, y - 2, 40, 20), border_radius=4)
            if a['truth_px'] is not None:
                self.text('truth', x0 + 130, y, 'small', MUTED)
                pygame.draw.rect(self.screen, to_rgb(a['truth_px']), (x0 + 172, y - 2, 40, 20), border_radius=4)
        y = PANEL.bottom - 66
        x = self.button('Pause (Space)' if a['play'] else 'Play (Space)', self.anim_toggle, x0, y, primary=True)
        x = self.button('Back', lambda: self.anim_step(-1), x, y)
        x = self.button('Next', lambda: self.anim_step(1), x, y)
        self.button('Done (P)', self.stop_anim, x, y)
        self.text('Left / Right arrows: step.  Click the view to choose the pixel.', x0, y + 36, 'small', FAINT)

    def anim_toggle(self):
        a = self.anim
        if a['stage'] == 3 and a['k'] >= self.anim_len():
            a['stage'], a['k'] = 0, 0.0
        a['play'] = not a['play']

    def stop_anim(self):
        self.anim = None

    # ============================================================ tab 2: optimize

    def ensure_fit(self, reset=False):
        if self.fit is None or reset:
            G = self.G if len(self.G) else L.hand_gaussians(0, L.OMAX_HAND)
            self.fit = L.GSFit(G, self.train_photos, self.held_photos)
            self.fit_from = len(G)
            self.fit_run = False
            self.fit.held_psnr()
            self.cache.pop('g2', None)
            self.cache.pop('g3', None)
            if reset:
                self.say(f'Started again from tab 1\'s {len(G)} Gaussians')

    def add_seeds(self, k):
        self.ensure_fit()
        pts = self.fit.add(k)
        self.new_marks = (pts, time.time())
        self.cache.pop('g2', None)

    def fit_version(self):
        return (self.fit.k, len(self.fit))

    def draw_tab2(self):
        self.ensure_fit()
        orbit = self.orbits[2]
        cam = orbit.cam()
        fit = self.fit
        c = self.cache.get('g2')
        stale = c is None or c['key'][:3] != (orbit.key(), *self.res(VIEW)) or (
            c['key'][3] != self.fit_version() and (not self.fit_run or time.time() - c.get('t', 0) > 0.25))
        if stale:
            self.cache.pop('g2', None)
            c = self.splat_surface('g2', fit.gaussians(), VIEW, self.fit_version())
            c['t'] = time.time()
        g = self.holding_g()
        surf, label = self.truth_surface(VIEW, orbit.key(), cam) if g else (c['surf'], OBJECTIVE[2])
        self.screen.blit(surf, VIEW.topleft)
        with self.clip():
            if not g and (self.outlines or self.new_marks):
                G = fit.gaussians()
                mu2, cov2, z = self.g_footprints(G, cam)
                if self.outlines:
                    for i in range(len(G)):
                        if z[i] > L.NEAR:
                            self.ellipse(mu2[i], cov2[i], to_rgb(0.5 + 0.5 * G.color[i]), 1)
                if self.new_marks and time.time() - self.new_marks[1] < 2.5:
                    u, v, zz = self.project(self.new_marks[0], VIEW, cam)
                    for a, b, zz_ in zip(u, v, zz):
                        if zz_ > L.NEAR:
                            pygame.draw.circle(self.screen, SELECT, (a, b), 6, 2)
            if self.show_cams and not g:
                self.draw_cameras(cam, VIEW)
        self.view_label(label)
        pygame.draw.rect(self.screen, LINE, VIEW, 1)
        self.panel2()

    def draw_cameras(self, cam, rect):
        for i, (a, e) in enumerate(L.TRAIN_VIEWS):
            pc = L.orbit_camera(a, e)
            corners = [pc.eye + 0.35 * (pc.R[2] + sx * 0.3 * pc.R[0] + sy * 0.3 * pc.R[1])
                       for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            P = np.array([pc.eye] + corners)
            u, v, z = self.project(P, rect, cam)
            if (z > L.NEAR).all():
                pts = list(zip(u, v))
                col = (250, 204, 21)
                for q in pts[1:]:
                    pygame.draw.line(self.screen, col, pts[0], q, 1)
                pygame.draw.polygon(self.screen, col, pts[1:], 1)

    def panel2(self):
        fit = self.fit
        y = self.panel('Optimize')
        x0 = PANEL.x + 24
        y = self.eq(r'$L = \mathrm{mean}\,|\hat I_k - I_k|$  over a random photo $k$', x0, y, 13) + 4
        y = self.eq(r'$\theta \leftarrow \mathrm{Adam}(\theta, \nabla_\theta L)$  for every $\mu, q, s, o, c$', x0, y,
                    13) + 12
        self.text(f'{len(fit)}', x0, y, 'big')
        self.text('Gaussians', x0 + self.fonts['big'].size(f'{len(fit)}')[0] + 10, y + 12, 'body', MUTED)
        y += 44
        rows = [('step', f'{fit.k}'),
                ('started from', f'{self.fit_from} (tab 1)'),
                ('added / pruned', f'{fit.added} / {fit.pruned}'),
                ('training loss L', f'{np.mean(fit.losses[-20:]):.4f}' if fit.losses else '–'),
                ('held-out PSNR (3 unseen views)', f'{fit.held_hist[-1][2]:.1f} dB' if fit.held_hist else '–'),
                ('time per step', f'{np.mean(fit.step_ms[-30:]):.0f} ms' if fit.step_ms else '–')]
        for k, v in rows:
            self.text(k, x0, y, 'small', MUTED)
            self.rtext(v, PANEL.right - 24, y, 'mono')
            y += 20
        y += 6
        hv = [h[2] for h in fit.held_hist]
        self.sparkline(hv, x0, y, PANEL.w - 48, 46, goal=GOAL_DB)
        self.text(f'held-out PSNR (dashed: {GOAL_DB:g} dB)', x0, y + 50, 'small', FAINT)
        y += 76
        x = self.button('Pause (Space)' if self.fit_run else 'Train (Space)', self.toggle_fit, x0, y, primary=True)
        x = self.button('+10 (N)', lambda: self.add_seeds(10), x, y)
        self.button('+50 (Shift+N)', lambda: self.add_seeds(50), x, y)
        y += 36
        x = self.button('Outlines (E)', self.toggle_outlines, x0, y)
        x = self.button('Cameras (C)', self.toggle_cams, x, y)
        self.button('Photos (V)', self.toggle_gallery, x, y)
        y += 36
        self.button('Start again (R)', lambda: self.ensure_fit(True), x0, y)
        y += 40
        self.para('New Gaussians go where the error is largest: a pixel of a photo, at a random depth along its ray. '
                  'Watch where they end up. Gaussians that fade to opacity < 0.01 are removed.', x0, y, font='small',
                  col=FAINT, lh=16)

    def toggle_fit(self):
        self.ensure_fit()
        self.fit_run = not self.fit_run

    def toggle_outlines(self):
        self.outlines = not self.outlines

    def toggle_cams(self):
        self.show_cams = not self.show_cams

    # ============================================================ tab 3: vs NeRF

    def ensure_nerf(self):
        self.ensure_fit()
        if self.nerf is None:
            self.nerf = L.NeRFFit(self.train_photos, self.held_photos)
            self.nerf_key = None

    def load_pretrained(self):
        self.ensure_nerf()
        gp, npth = L.ASSETS / 'gs_fit_snowman.npz', L.ASSETS / 'gs_nerf_snowman.pt'
        if not gp.exists() or not npth.exists():
            self.say('No pretrained fits: run notes/11-make-assets.py')
            return
        self.fit = L.GSFit(L.Gaussians.load(gp), self.train_photos, self.held_photos)
        self.nerf = L.NeRFFit(self.train_photos, self.held_photos)
        self.nerf.load(npth)
        sp = L.ASSETS / 'gs_pretrained_stats.json'
        if sp.exists():            # carry over the offline run's steps, compute time and held-out history
            st = json.loads(sp.read_text())
            for m, s in ((self.fit, st['gs']), (self.nerf, st['nerf'])):
                m.k, m.compute = s['k'], s['compute']
                m.held_hist = [tuple(h) for h in s['held']]
                m.step_ms = [s['step_ms']]
            self.fit.added, self.fit.pruned = st['gs']['added'], st['gs']['pruned']
            self.fit_from = 30
        self.fit.held_psnr()
        self.nerf.held_psnr()
        self.nerf_key = None
        self.cache.pop('g3', None)
        self.fwd = self.bwd = None
        self.nerf_floaters = None
        self.say('Loaded pretrained 3DGS and NeRF (step counts as trained offline)')

    def nerf_view(self, rect):
        """Quick low-resolution NeRF render while orbiting or training; when still, refine at a third of the
        view size a few chunks per frame, so the window never freezes."""
        orbit = self.orbits[3]
        ok = orbit.key()
        nerf = self.nerf
        want = (ok, nerf.k, self.depth_mode)
        quick = lambda s, n: self.nerf_render(orbit.cam(), rect, s, n)
        if self.dragging() or self.nerf_key is None or self.nerf_key[0] != ok:
            if self.nerf_key is None or self.nerf_key[:3] != want or self.nerf_key[3] > 8:
                self.nerf_img = quick(8, 32)
                self.nerf_key = want + (8,)
                self.nerf_job = None
            if self.dragging():
                return
        if self.run3:
            if self.nerf_key[1] != nerf.k and time.time() - getattr(self, 'nerf_t', 0) > 1.5:
                self.nerf_img = quick(6, 48)
                self.nerf_key = want + (6,)
                self.nerf_t = time.time()
            self.nerf_job = None
            return
        target = want + (3,)
        if self.nerf_key == target:
            return
        job = self.nerf_job
        if job is None or job['key'] != target:
            w, h = self.res(rect, 3)
            cam = orbit.cam()
            d = torch.tensor(cam.dirs(w, h), dtype=torch.float32)
            job = self.nerf_job = dict(key=target, d=d, o=torch.tensor(cam.eye, dtype=torch.float32).expand_as(d),
                                       w=w, h=h, out=[], dep=[], i=0, ms=0.0, fwd=torch.tensor(cam.R[2], dtype=torch.float32))
        end = time.time() + 0.04
        while job['i'] < job['d'].shape[0] and time.time() < end:
            t0 = time.perf_counter()
            s = slice(job['i'], job['i'] + 4096)
            C, wgt, t = nerf.render_rays(job['o'][s], job['d'][s])
            cov = wgt.sum(1)
            z = (wgt * t).sum(1) / cov.clamp(min=1e-6) * (job['d'][s] @ job['fwd'])
            job['out'].append(C)
            job['dep'].append(torch.where(cov > 0.5, z, torch.full_like(z, float('inf'))))
            job['i'] += 4096
            job['ms'] += 1000 * (time.perf_counter() - t0)
        if job['i'] >= job['d'].shape[0]:
            img = torch.cat(job['out']).reshape(job['h'], job['w'], 3).numpy()
            dep = torch.cat(job['dep']).reshape(job['h'], job['w']).numpy()
            self.nerf_img = np_surface(self.depth_img(dep) if self.depth_mode else img, rect.size)
            self.nerf_key = target
            self.nerf_render_ms = (job['ms'], job['w'], job['h'])
            self.nerf_job = None

    def nerf_render(self, cam, rect, s, n):
        w, h = self.res(rect, s)
        img, dep = self.nerf.render(cam, w, h, n=n, depth=True)
        return np_surface(self.depth_img(dep) if self.depth_mode else img, rect.size)

    def depth_img(self, z):
        d = self.orbits[3].dist
        return depth_colours(z, d - 1.3, d + 1.3)

    def draw_tab3(self):
        self.ensure_nerf()
        orbit = self.orbits[3]
        cam = orbit.cam()
        left, right = HALVES
        fit = self.fit
        g = self.holding_g()
        # left: Gaussians
        c = self.cache.get('g3')
        ver = (self.fit_version(), self.depth_mode)
        stale = c is None or c['key'][:3] != (orbit.key(), *self.res(left)) or (
            c['key'][3] != ver and (not self.run3 or time.time() - c.get('t', 0) > 0.5))
        if stale:
            self.cache.pop('g3', None)
            c = self.splat_surface('g3', fit.gaussians(), left, ver)
            c['t'] = time.time()
            if self.depth_mode:
                c['surf'] = np_surface(self.depth_img(c['depth']), left.size)
            if not self.dragging():
                self.gs_render_ms = (c['ms'], c['w'], c['h'])
        if g:
            ts, label = self.truth_surface(left, orbit.key(), cam)
            self.screen.blit(ts, left.topleft)
            self.screen.blit(ts, right.topleft)
            self.view_label(label, left)
        else:
            self.screen.blit(c['surf'], left.topleft)
            self.nerf_view(right)
            if self.nerf_img is not None:
                self.screen.blit(self.nerf_img, right.topleft)
            self.view_label('3D Gaussian splatting' + ('  ·  depth' if self.depth_mode else ''), left)
            self.view_label('NeRF' + ('  ·  depth' if self.depth_mode else ''), right)
            G = fit.gaussians()
            with self.clip(left):
                if self.floater_mode:
                    fl = L.gaussian_floaters(G)
                    mu2, cov2, z = self.g_footprints(G, cam, left)
                    for i in np.nonzero(fl)[0]:
                        if z[i] > L.NEAR:
                            self.ellipse(mu2[i], cov2[i], FLOATER, 2)
                if self.fwd is not None or self.bwd is not None:
                    self.draw_pixel_marks(G, cam, left)
            with self.clip(right):
                if self.floater_mode:
                    self.draw_nerf_floaters(cam, right)
                if self.pix3 is not None:
                    self.crosshair((right.x + self.pix3[0], right.y + self.pix3[1]))
        for r in HALVES:
            pygame.draw.rect(self.screen, LINE, r, 1)
        self.panel3()

    def draw_pixel_marks(self, G, cam, rect):
        if self.pix3 is None:
            return
        mu2, cov2, z = self.g_footprints(G, cam, rect)
        if self.fwd is not None:
            p = min(1.0, (time.time() - self.fwd['t0']) / self.fwd['dur'])
            zc = self.fwd['zlo'] + p * (self.fwd['zhi'] - self.fwd['zlo'])
            for r in self.fwd['gs']:
                if r['i'] < len(G):
                    self.ellipse(mu2[r['i']], cov2[r['i']], SELECT if r['z'] <= zc else (200, 200, 210), 2)
        if self.bwd is not None:
            b = self.bwd
            p = min(1.0, (time.time() - b['t0']) / 1.5)
            gm, gn = b['gmean'], b['gnorm']
            mx = gn.max() if gn.size and gn.max() > 0 else 1
            for i in np.nonzero(gn > 0)[0]:
                if i >= len(G) or z[i] <= L.NEAR:
                    continue
                self.ellipse(mu2[i], cov2[i], W_C, 2)
                d = -gm[i]
                if np.linalg.norm(d) > 0:
                    P = G.mean[i] + 0.05 * d / np.linalg.norm(d)
                    u, v, _ = self.project(np.stack([G.mean[i], P]), rect, cam)
                    vec = np.array([u[1] - u[0], v[1] - v[0]])
                    if np.linalg.norm(vec) > 1e-6:
                        vec = vec / np.linalg.norm(vec) * (10 + 30 * gn[i] / mx) * p
                        a0 = np.array([u[0], v[0]])
                        a1 = a0 + vec
                        pygame.draw.line(self.screen, W_C, a0, a1, 3)
                        nrm = np.array([-vec[1], vec[0]]) / max(np.linalg.norm(vec), 1e-6)
                        tip = vec / max(np.linalg.norm(vec), 1e-6)
                        pygame.draw.polygon(self.screen, W_C, [a1 + 6 * tip, a1 + 4 * nrm, a1 - 4 * nrm])
        self.crosshair((rect.x + self.pix3[0], rect.y + self.pix3[1]))

    def draw_nerf_floaters(self, cam, rect):
        nf = self.nerf_floaters
        if nf is None or (nf[2] != self.nerf.k and time.time() - nf[3] > 3):
            X, nd = self.nerf.floaters()
            self.nerf_floaters = (X, nd, self.nerf.k, time.time())
        X = self.nerf_floaters[0]
        if len(X):
            u, v, z = self.project(X, rect, cam)
            for a, b, zz in zip(u, v, z):
                if zz > L.NEAR:
                    pygame.draw.circle(self.screen, FLOATER, (a, b), 3)

    def panel3(self):
        fit, nerf = self.fit, self.nerf
        y = self.panel('3DGS vs NeRF')
        x0 = PANEL.x + 24
        c1, c2 = PANEL.x + 250, PANEL.right - 24
        self.rtext('3DGS', c1, y, 'bold')
        self.rtext('NeRF', c2, y, 'bold')
        y += 22

        def first_at(hist):
            for k, comp, v in hist:
                if v >= GOAL_DB:
                    return f'{comp:.0f} s'
            return '–'

        gms = f'{self.gs_render_ms[0]:.0f} ms' if self.gs_render_ms else '…'
        nms = f'{self.nerf_render_ms[0]:.0f} ms' if self.nerf_render_ms else '…'
        hp = lambda m: f'{m.held_hist[-1][2]:.1f} dB' if m.held_hist else '–'
        rows = [('render this view', gms, nms),
                ('one training step', f'{np.mean(fit.step_ms[-30:]):.0f} ms' if fit.step_ms else '–',
                 f'{np.mean(nerf.step_ms[-30:]):.0f} ms' if nerf.step_ms else '–'),
                ('  works on', '1 photo', '1 024 rays'),
                ('steps / compute', f'{fit.k} / {fit.compute:.0f} s', f'{nerf.k} / {nerf.compute:.0f} s'),
                ('held-out PSNR', hp(fit), hp(nerf)),
                (f'first ≥ {GOAL_DB:g} dB after', first_at(fit.held_hist), first_at(nerf.held_hist)),
                ('parameters', f'{fit.gaussians().n_params():,}', f'{nerf.n_params():,}')]
        if self.floater_mode:
            nf = len(self.nerf_floaters[0]) if self.nerf_floaters else 0
            rows.append(('floaters', f'{int(L.gaussian_floaters(fit.gaussians()).sum())} Gaussians', f'{nf} points'))
        for lab, a, b in rows:
            self.text(lab, x0, y, 'small', MUTED)
            self.rtext(a, c1, y, 'mono')
            self.rtext(b, c2, y, 'mono')
            y += 19
        y += 8
        x = self.button('Pause (Space)' if self.run3 else 'Train both (Space)', self.toggle3, x0, y, primary=True)
        x = self.button('Depth (D)', self.toggle_depth, x, y)
        x = self.button('Floaters (O)', self.toggle_floaters, x, y)
        y += 34
        x = self.button('Forward (F)', self.start_fwd, x0, y)
        x = self.button('Backward (B)', self.start_bwd, x, y)
        self.button('Pretrained (K)', self.load_pretrained, x, y)
        y += 40
        pygame.draw.line(self.screen, LINE, (x0, y), (PANEL.right - 24, y))
        y += 10
        if self.fwd is not None:
            self.draw_fwd(x0, y)
        elif self.bwd is not None:
            self.draw_bwd(x0, y)
        else:
            self.para('Click a pixel on either side, then press F to follow its forward pass through both methods, '
                      'or B to see which parameters its error changes.', x0, y, font='small', col=MUTED, lh=17)

    def toggle3(self):
        self.ensure_nerf()
        self.run3 = not self.run3

    def toggle_depth(self):
        self.depth_mode = not self.depth_mode
        self.nerf_key = None
        self.cache.pop('g3', None)

    def toggle_floaters(self):
        self.floater_mode = not self.floater_mode

    def pixel3(self):
        if self.pix3 is None:
            self.pix3 = (HALVES[0].w // 2, int(HALVES[0].h * 0.42))
        return self.pix3

    def start_fwd(self):
        self.ensure_nerf()
        px, py = self.pixel3()
        cam = self.cam(3)
        w, h = HALVES[0].w, HALVES[0].h
        G = self.fit.gaussians()
        rows, C, T = L.pixel_breakdown(cam, w, h, G, px, py)
        nr = self.nerf.pixel(cam, px, py, w, h)
        o, d = cam.ray(px, py, w, h)
        zs = nr['t'] * float(d @ cam.R[2])
        tp = L.truth_pixel(cam, px, py, w, h)
        self.fwd = dict(t0=time.time(), dur=4.0, gs=rows, gsC=C, gsT=T, nerf=nr, nz=zs, zlo=float(zs[0]),
                        zhi=float(zs[-1]), truth=L.BG if tp is None else tp)
        self.bwd = None

    def start_bwd(self):
        self.ensure_nerf()
        px, py = self.pixel3()
        cam = self.cam(3)
        w, h = HALVES[0].w, HALVES[0].h
        tp = L.truth_pixel(cam, px, py, w, h)
        target = L.BG if tp is None else tp
        G = self.fit.gaussians()
        gm, gn, gl = L.gaussian_grad_pixel(cam, w, h, G, px, py, target)
        layers, nl = self.nerf.grad_pixel(cam, px, py, w, h, target)
        self.bwd = dict(t0=time.time(), gmean=gm, gnorm=gn, gloss=gl, layers=layers, nloss=nl, n=len(G))
        self.fwd = None

    def draw_fwd(self, x0, y):
        f = self.fwd
        p = min(1.0, (time.time() - f['t0']) / f['dur'])
        zlo, zhi = f['zlo'], f['zhi']
        zc = zlo + p * (zhi - zlo)
        W = PANEL.w - 48 - 44
        X = lambda z: float(x0 + (z - zlo) / max(zhi - zlo, 1e-6) * W)
        self.text('Forward pass for the chosen pixel, along its ray', x0, y, 'bold')
        y += 22
        # 3DGS strip
        gs = f['gs']
        shown = [r for r in gs if r['z'] <= zc]
        self.text(f'3DGS: {len(shown)} of {len(gs)} Gaussians (sorted list, no network)', x0, y, 'small', MUTED)
        y += 18
        H = 62
        pygame.draw.line(self.screen, LINE, (x0, y + H), (x0 + W, y + H))
        Tprev = 1.0
        pts = [(x0, y + H - H * 1.0)]
        for r in shown:
            x = X(min(max(r['z'], zlo), zhi))
            pygame.draw.line(self.screen, ALPHA_C, (x, y + H), (x, y + H - H * r['alpha']), 4)
            pygame.draw.line(self.screen, W_C, (x + 4, y + H), (x + 4, y + H - H * r['w']), 4)
            pygame.draw.circle(self.screen, to_rgb(r['c']), (x + 2, y + 6), 5)
            pts += [(x, y + H - H * Tprev), (x, y + H - H * (Tprev * (1 - r['alpha'])))]
            Tprev *= 1 - r['alpha']
        pts.append((X(zc), y + H - H * Tprev))
        pygame.draw.lines(self.screen, T_C, False, pts, 2)
        Cg = (shown[-1]['C'] if shown else L.BG) if p < 1 else f['gsC']
        pygame.draw.rect(self.screen, to_rgb(Cg), (x0 + W + 12, y + 16, 30, 30), border_radius=5)
        pygame.draw.line(self.screen, FAINT, (X(zc), y), (X(zc), y + H), 1)
        y += H + 12
        # NeRF strip
        nr = f['nerf']
        zs = f['nz']
        ns = int((zs <= zc).sum())
        self.text(f'NeRF: {ns} of {len(zs)} samples, each one network evaluation', x0, y, 'small', MUTED)
        y += 18
        pygame.draw.line(self.screen, LINE, (x0, y + H), (x0 + W, y + H))
        smax = max(float(nr['sigma'].max()), 1e-6)
        pts = []
        for i in range(ns):
            x = X(zs[i])
            pygame.draw.line(self.screen, SIGMA_C, (x, y + H), (x, y + H - H * 0.35 * min(1, nr['sigma'][i] / smax)), 1)
            pygame.draw.line(self.screen, ALPHA_C, (x + 1, y + H), (x + 1, y + H - H * nr['alpha'][i]), 2)
            pygame.draw.line(self.screen, W_C, (x + 3, y + H), (x + 3, y + H - H * nr['w'][i]), 2)
            pts.append((x, y + H - H * nr['T'][i + 1]))
        if len(pts) > 1:
            pygame.draw.lines(self.screen, T_C, False, [(x0, y)] + pts, 2)
        Cn = (nr['w'][:ns, None] * nr['c'][:ns]).sum(0) + nr['T'][ns] * L.BG
        pygame.draw.rect(self.screen, to_rgb(Cn), (x0 + W + 12, y + 16, 30, 30), border_radius=5)
        pygame.draw.line(self.screen, FAINT, (X(zc), y), (X(zc), y + H), 1)
        y += H + 8
        x = x0
        for lab, col in (('σ', SIGMA_C), ('α', ALPHA_C), ('T', T_C), ('w = Tα', W_C)):
            pygame.draw.rect(self.screen, col, (x, y + 4, 10, 10))
            x += 14 + self.text(lab, x + 14, y, 'small', MUTED) + 12
        self.text('truth', x0 + W - 22, y, 'small', MUTED)
        pygame.draw.rect(self.screen, to_rgb(f['truth']), (x0 + W + 12, y - 2, 30, 18), border_radius=4)
        y += 24
        self.para(f'Same sum C = Σ T α c for both. The Gaussians come pre-sorted and few; the NeRF evaluates its '
                  f'network at all {len(zs)} samples, most of them in empty space.', x0, y, font='small', col=FAINT,
                  lh=16)

    def draw_bwd(self, x0, y):
        b = self.bwd
        p = min(1.0, (time.time() - b['t0']) / 1.5)
        nz = int((b['gnorm'] > 0).sum())
        self.text('Backward pass: gradient of this pixel\'s error', x0, y, 'bold')
        y += 24
        self.text(f'3DGS: {nz} of {b["n"]} Gaussians get a gradient', x0, y, 'body')
        y += 20
        self.text(f'      {14 * nz:,} of {14 * b["n"]:,} parameters ({100 * nz / max(1, b["n"]):.0f}%)', x0, y, 'mono',
                  MUTED)
        y += 20
        y = self.para('Only the Gaussians that cover the pixel (red outlines, arrows = how their centres move). '
                      'Everything else is untouched.', x0, y, font='small', col=MUTED, lh=16) + 10
        tot = sum(l[1] for l in b['layers'])
        nzw = sum(l[2] for l in b['layers'])
        self.text(f'NeRF: {nzw:,} of {tot:,} weights get a gradient', x0, y, 'body')
        y += 20
        self.text(f'      in every layer ({100 * nzw / max(1, tot):.0f}%)', x0, y, 'mono', MUTED)
        y += 22
        sizes = [39, 128, 128, 128, 128, 4]
        names = ['γ(x)', '128', '128', '128', '128', 'σ,c']
        W = PANEL.w - 48
        H = 84
        xs = [x0 + 10 + i * (W - 20) / (len(sizes) - 1) for i in range(len(sizes))]
        dots = [min(9, s) for s in sizes]
        Y = lambda i, j: y + 10 + (H - 20) * (j + 0.5) / dots[i]
        lit = p * len(sizes)                          # backprop sweeps from the output to the input
        for i in range(len(sizes) - 1):
            on = (len(sizes) - 1 - i) <= lit
            col = W_C if on else LINE
            for a in range(dots[i]):
                for c in range(dots[i + 1]):
                    pygame.draw.line(self.screen, col, (xs[i], Y(i, a)), (xs[i + 1], Y(i + 1, c)), 1)
        for i in range(len(sizes)):
            for j in range(dots[i]):
                pygame.draw.circle(self.screen, FG, (xs[i], Y(i, j)), 3)
            t = self.fonts['small'].render(names[i], True, MUTED)
            self.screen.blit(t, (xs[i] - t.get_width() / 2, y + H))
        y += H + 22
        self.para('The same weights compute every point, so one pixel\'s error reaches every layer (the zeros: '
                  'ReLUs that are off along this ray).', x0, y, font='small', col=MUTED, lh=16)

    # ============================================================ tab 4: align to the surface (SuGaR)

    def ensure_align(self, reset=False, pretrained=False):
        if self.al is not None and not reset and not pretrained:
            return
        gp = L.ASSETS / 'gs_fit_snowman.npz'
        if pretrained or self.fit is None or self.fit.k < 200:
            if not gp.exists():
                self.ensure_fit()
                G, src = self.fit.gaussians(), 'tab 2 (untrained)'
            else:
                G, src = L.Gaussians.load(gp), 'the pretrained 3DGS'
        else:
            G, src = self.fit.gaussians(), f'tab 2 ({self.fit.k} steps)'
        self.al = dict(plain=L.SuGaRFit(G, self.train_photos, self.held_photos, regularize=False),
                       sugar=L.SuGaRFit(G, self.train_photos, self.held_photos, term=self.al_term),
                       src=src, n0=len(G), stats=None, stats_t=0.0)
        self.al_run = False
        for k in ('a4l', 'a4r'):
            self.cache.pop(k, None)
        self.update_align_stats(force=True)
        if reset or pretrained:
            self.say(f'Both start from {src}: {len(G)} Gaussians')

    def update_align_stats(self, force=False):
        a = self.al
        if not force and time.time() - a['stats_t'] < (5.0 if self.al_run else 0.5):
            return
        out = {}
        for k in ('plain', 'sugar'):
            G = a[k].gaussians()
            st = L.align_stats(G)
            st['depth'] = L.depth_error(G)
            st['floaters'] = int(L.gaussian_floaters(G).sum())
            st['n'] = len(G)
            st['psnr'] = a[k].held_psnr()
            out[k] = st
        a['stats'], a['stats_t'] = out, time.time()

    def align_surface(self, name, fit, rect, cam):
        G = fit.gaussians()
        if self.al_mode == 1:
            G.color = L.normal_colours(G, cam)
        elif self.al_mode == 2:
            G.color = L.flatness_colours(G)
        c = self.cache.get(name)
        ver = (fit.k, len(fit), self.al_mode)
        stale = c is None or c['key'][:3] != (self.orbits[4].key(), *self.res(rect)) or (
            c['key'][3] != ver and (not self.al_run or time.time() - c.get('t', 0) > 0.5))
        if stale:
            self.cache.pop(name, None)
            c = self.splat_surface(name, G, rect, ver)
            c['t'] = time.time()
        return c['surf']

    def draw_tab4(self):
        self.ensure_align()
        a = self.al
        orbit = self.orbits[4]
        cam = orbit.cam()
        left, right = HALVES
        sug = a['sugar']
        if self.holding_g():
            ts, label = self.truth_surface(left, orbit.key(), cam)
            self.screen.blit(ts, left.topleft)
            self.screen.blit(ts, right.topleft)
            self.view_label(label, left)
        else:
            self.screen.blit(self.align_surface('a4l', a['plain'], left, cam), left.topleft)
            self.screen.blit(self.align_surface('a4r', sug, right, cam), right.topleft)
            mode = ['', '  ·  normals', '  ·  flatness'][self.al_mode]
            self.view_label('3DGS: photos only' + mode, left)
            ph = sug.phase()
            if ph == 1:
                lab = f'+ SuGaR  ·  phase 1: opacities to 0 or 1 ({sug.ak}/{sug.ENT_STEPS})'
            else:
                lab = f'+ SuGaR  ·  phase 2: flat on the surface ({sug.term} term)'
            self.view_label(lab + mode, right)
            if self.show_samples and sug.samples is not None and ph == 2:
                with self.clip(right):
                    p, r = sug.samples
                    u, v, z = self.project(p, right, cam)
                    rmax = max(float(np.percentile(r, 95)), 1e-6)
                    for i in range(0, len(p), 2):
                        if z[i] > L.NEAR:
                            t = min(1.0, r[i] / rmax)
                            pygame.draw.circle(self.screen, lerp_c((250, 250, 250), W_C, t), (u[i], v[i]), 2)
            if self.al_mode == 2:
                self.flat_legend(right)
        for r in HALVES:
            pygame.draw.rect(self.screen, LINE, r, 1)
        self.update_align_stats()
        self.panel4()

    def flat_legend(self, rect):
        import matplotlib.cm as cm
        x, y, w = rect.right - 150, rect.bottom - 30, 120
        for i in range(w):
            pygame.draw.line(self.screen, to_rgb(cm.coolwarm(i / (w - 1))[:3]), (x + i, y), (x + i, y + 8))
        self.text('flat', x - 26, y - 4, 'small', ON_SLATE)
        self.text('round', x + w + 4, y - 4, 'small', ON_SLATE)

    def panel4(self):
        a = self.al
        sug = a['sugar']
        y = self.panel('Align to the surface (SuGaR)')
        x0 = PANEL.x + 24
        c1, c2 = PANEL.x + 262, PANEL.right - 24
        self.rtext('photos only', c1, y, 'bold')
        self.rtext('+ SuGaR', c2, y, 'bold')
        y += 20
        st = a['stats']
        rows = [('Gaussians', 'n', '{:d}'), ('held-out PSNR', 'psnr', '{:.1f} dB'),
                ('flatness (0 = disc)', 'flat', '{:.2f}'), ('normal vs true surface', 'normal', '{:.2f}'),
                ('depth error (held-out)', 'depth', '{:.3f}'), ('floaters', 'floaters', '{:d}')]
        for lab, k, fmt in rows:
            self.text(lab, x0, y, 'small', MUTED)
            self.rtext(fmt.format(st['plain'][k]), c1, y, 'mono')
            self.rtext(fmt.format(st['sugar'][k]), c2, y, 'mono')
            y += 18
        self.text(f'both started from {a["src"]}; step {sug.k}', x0, y + 2, 'small', FAINT)
        y += 26
        pygame.draw.line(self.screen, LINE, (x0, y), (PANEL.right - 24, y))
        y += 8
        lam = sug.LAMBDA
        t = sug.terms
        ph = sug.phase()
        col1 = FG if ph == 1 else FAINT
        col2 = FG if ph == 2 else FAINT
        self.text(f'Phase 1 ({sug.ENT_STEPS} steps), then drop opacity < 0.5', x0, y, 'bold', col1)
        y += 20
        y = self.eq(r'$E = -\mathrm{mean}_g\,[\alpha_g\log\alpha_g + (1-\alpha_g)\log(1-\alpha_g)]$', x0, y, 11, col1)
        if ph == 1 and 'entropy' in t:
            self.rtext(f'E = {t["entropy"]:.3f}', PANEL.right - 24, y - 16, 'mono')
        y += 8
        self.text('Phase 2: points p sampled from the Gaussians', x0, y, 'bold', col2)
        y += 20
        y = self.eq(r'$d(p) = \sum_g \alpha_g\, e^{-\frac{1}{2}(p-\mu_g)^\top\Sigma_g^{-1}(p-\mu_g)}$', x0, y, 12, col2) + 2
        y = self.eq(r'$\bar d(p) = e^{-\langle p-\mu_{g^*},\, n_{g^*}\rangle^2 / 2 s_{g^*}^2}$', x0, y, 12, col2)
        self.text('g*: the Gaussian nearest p;  n, s: its thinnest axis, scale', x0, y, 'small', col2 if ph == 2 else FAINT)
        y += 18
        if sug.term == 'density':
            y = self.eq(r'$R = \mathrm{mean}_p\,|d(p) - \bar d(p)|$', x0, y, 12, col2)
        else:
            y = self.eq(r'$R = \mathrm{mean}_p\,|\hat f(p) - f(p)|,\ \ f = s_{g^*}\sqrt{-2\log d}$', x0, y, 12, col2)
        if ph == 2 and sug.term in t:
            self.rtext(f'{t[sug.term]:.3f}', PANEL.right - 24, y - 16, 'mono')
        y += 2
        y = self.eq(r'$R_N = \mathrm{mean}_p\,\| \nabla f/|\nabla f| - n_{g^*} \|^2$', x0, y, 12, col2)
        if ph == 2 and 'normal' in t:
            self.rtext(f'{t["normal"]:.3f}', PANEL.right - 24, y - 16, 'mono')
        y += 4
        self.text(f'L = L1 + {lam["entropy"]:g} E   (phase 1)', x0, y, 'monos', col1)
        y += 15
        self.text(f'L = L1 + {lam[sug.term]:g} R + {lam["normal"]:g} R_N   (phase 2)', x0, y, 'monos', col2)
        y += 22
        x = self.button('Pause (Space)' if self.al_run else 'Train both (Space)', self.toggle_align, x0, y, primary=True)
        x = self.button(['Colour', 'Normals', 'Flatness'][self.al_mode] + ' (M)', self.cycle_align_mode, x, y)
        self.button('Samples (S)', self.toggle_samples, x, y)
        y += 34
        x = self.button(f'{"Density" if sug.term == "density" else "SDF"} term (T)', self.toggle_term, x0, y)
        x = self.button('Again (R)', lambda: self.ensure_align(reset=True), x, y)
        self.button('Pretrained (K)', lambda: self.ensure_align(pretrained=True), x, y)

    def toggle_align(self):
        self.ensure_align()
        self.al_run = not self.al_run

    def cycle_align_mode(self):
        self.al_mode = (self.al_mode + 1) % 3

    def toggle_samples(self):
        self.show_samples = not self.show_samples

    def toggle_term(self):
        self.al_term = 'sdf' if self.al_term == 'density' else 'density'
        if self.al is not None:
            self.al['sugar'].term = self.al_term

    # ------------------------------------------------------------ input

    def select_tab(self, k):
        if k == self.tab:
            return
        self.tab = k
        self.drag = None
        if k == 2:
            self.ensure_fit()
        if k == 3:
            self.ensure_nerf()
        if k == 4:
            self.ensure_align()

    def mouse_down(self, ev):
        if ev.button not in (1, 3):
            return
        for r, k in self.hit.get('tabs', []):
            if r.collidepoint(ev.pos) and ev.button == 1:
                self.select_tab(k)
                return
        for r, act in self.hit.get('buttons', []):
            if r.collidepoint(ev.pos) and ev.button == 1:
                act()
                return
        for r, col in self.hit.get('swatches', []):
            if r.collidepoint(ev.pos):
                self.set_colour(col)
                return
        if self.gallery:
            for r, i in self.hit.get('photos', []):
                if r.collidepoint(ev.pos):
                    self.jump_to_photo(i)
                    return
            if VIEW.collidepoint(ev.pos):
                self.gallery = False
                return
        if not VIEW.collidepoint(ev.pos):
            return
        self.drag = dict(kind='orbit', start=ev.pos, last=ev.pos, moved=False, button=ev.button)
        if self.tab == 1 and self.anim is None and ev.button == 1:
            cam = self.cam()
            now = time.time()
            dbl = now - self.last_click[0] < 0.35 and math.hypot(ev.pos[0] - self.last_click[1][0],
                                                                  ev.pos[1] - self.last_click[1][1]) < 6
            self.last_click = (now, ev.pos)
            for (p, k, sign, z) in self.handles(cam):
                if math.hypot(ev.pos[0] - p[0], ev.pos[1] - p[1]) < 9:
                    self.snapshot()
                    self.drag = dict(kind='handle', k=k, sign=sign, z=z, moved=False, start=ev.pos, last=ev.pos)
                    return
            i = self.pick_gaussian(ev.pos, cam)
            if i is not None:
                self.sel = i
                u, v, z = self.project(self.G.mean[i][None], VIEW, cam)
                self.snapshot()
                self.drag = dict(kind='move', z=float(z[0]), off=(u[0] - ev.pos[0], v[0] - ev.pos[1]),
                                 moved=False, start=ev.pos, last=ev.pos)
                return
            if dbl:
                self.add_gaussian(ev.pos, cam)
                self.drag = None

    def mouse_motion(self, ev):
        dr = self.drag
        if dr is None:
            return
        if not dr['moved'] and math.hypot(ev.pos[0] - dr['start'][0], ev.pos[1] - dr['start'][1]) > 3:
            dr['moved'] = True
        if not dr['moved']:
            return
        cam = self.cam()
        if dr['kind'] == 'orbit':
            self.orbits[self.tab].drag(ev.pos[0] - dr['last'][0], ev.pos[1] - dr['last'][1])
        elif dr['kind'] == 'move' and self.sel is not None:
            self.G.mean[self.sel] = cam.unproject(ev.pos[0] + dr['off'][0] - VIEW.x, ev.pos[1] + dr['off'][1] - VIEW.y,
                                                  dr['z'], VIEW.w, VIEW.h)
            self.edited()
        elif dr['kind'] == 'handle' and self.sel is not None:
            i, k = self.sel, dr['k']
            P = cam.unproject(ev.pos[0] - VIEW.x, ev.pos[1] - VIEW.y, dr['z'], VIEW.w, VIEW.h)
            vec = dr['sign'] * (P - self.G.mean[i])
            ln = np.linalg.norm(vec)
            if ln > 1e-3:
                R = self.G.R()[i]
                R = L.rotation_between(R[:, k], vec / ln) @ R
                self.G.set_R(i, R)
                self.G.scale[i, k] = max(0.004, ln / HANDLE_R)
                self.edited()
        dr['last'] = ev.pos

    def mouse_up(self, ev):
        dr = self.drag
        self.drag = None
        if dr is None:
            return
        if dr['kind'] in ('move', 'handle') and not dr['moved'] and self.undo:
            self.undo.pop()                     # a plain click: nothing changed
        if dr['moved']:
            if dr['kind'] == 'orbit':
                self.cache.pop('g1', None)
            return
        if dr['kind'] != 'orbit':
            return
        pos = ev.pos
        if self.tab == 1:
            if self.anim is not None:
                self.pix = (pos[0] - VIEW.x, pos[1] - VIEW.y)
                self.anim_pixel()
            elif self.pick_gaussian(pos, self.cam()) is None:
                self.sel = None
        elif self.tab == 3:
            for r in HALVES:
                if r.collidepoint(pos):
                    self.pix3 = (pos[0] - r.x, pos[1] - r.y)
                    self.fwd = self.bwd = None

    def mouse_wheel(self, ev):
        mods = pygame.key.get_mods()
        dy = ev.y or ev.x
        if self.tab == 1 and self.anim is None and self.sel is not None:
            if mods & pygame.KMOD_SHIFT:
                self.depth_move(0.03 * dy)
                return
            cam = self.cam()
            mu2, cov2, _ = self.g_footprints(self.G, cam)
            d = np.array(self.mouse) - mu2[self.sel]
            try:
                inside = d @ np.linalg.solve(cov2[self.sel], d) < HANDLE_R ** 2
            except np.linalg.LinAlgError:
                inside = False
            if inside:
                self.snapshot()
                self.G.scale[self.sel] *= 1.08 if dy > 0 else 1 / 1.08
                self.edited()
                return
        if VIEW.collidepoint(pygame.mouse.get_pos()):
            o = self.orbits[self.tab]
            o.dist = min(8.0, max(1.6, o.dist * (0.92 if dy > 0 else 1.08)))

    def key_down(self, ev):
        k = ev.key
        shift = ev.mod & pygame.KMOD_SHIFT
        ctrl = ev.mod & (pygame.KMOD_CTRL | pygame.KMOD_META)
        if k == pygame.K_ESCAPE:
            raise SystemExit
        if k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.select_tab(k - pygame.K_0)
            return
        if k == pygame.K_v:
            self.toggle_gallery()
            return
        if self.gallery:
            return
        if self.tab == 1:
            if self.anim is not None:
                if k == pygame.K_SPACE:
                    self.anim_toggle()
                elif k == pygame.K_RIGHT:
                    self.anim_step(1)
                elif k == pygame.K_LEFT:
                    self.anim_step(-1)
                elif k == pygame.K_p:
                    self.stop_anim()
                return
            if k == pygame.K_p:
                self.start_anim()
            elif k in (pygame.K_UP, pygame.K_DOWN):
                if self.sel is not None:
                    self.snapshot()
                self.depth_move((0.1 if shift else 0.03) * (1 if k == pygame.K_UP else -1))
            elif k == pygame.K_q:
                self.spin(10)
            elif k == pygame.K_e:
                self.spin(-10)
            elif k == pygame.K_i:
                self.eyedropper()
            elif k == pygame.K_LEFTBRACKET:
                self.set_opacity(1 / 1.25)
            elif k == pygame.K_RIGHTBRACKET:
                self.set_opacity(1.25)
            elif k == pygame.K_d:
                self.duplicate()
            elif k in (pygame.K_x, pygame.K_BACKSPACE, pygame.K_DELETE):
                self.delete()
            elif k == pygame.K_l:
                self.load_start(1 if shift else 0)
            elif k == pygame.K_u or (k == pygame.K_z and ctrl):
                self.undo_edit()
        elif self.tab == 2:
            if k == pygame.K_SPACE:
                self.toggle_fit()
            elif k == pygame.K_n:
                self.add_seeds(50 if shift else 10)
            elif k == pygame.K_e:
                self.toggle_outlines()
            elif k == pygame.K_c:
                self.toggle_cams()
            elif k == pygame.K_r:
                self.ensure_fit(True)
        elif self.tab == 3:
            if k == pygame.K_SPACE:
                self.toggle3()
            elif k == pygame.K_f:
                self.start_fwd()
            elif k == pygame.K_b:
                self.start_bwd()
            elif k == pygame.K_d:
                self.toggle_depth()
            elif k == pygame.K_o:
                self.toggle_floaters()
            elif k == pygame.K_k:
                self.load_pretrained()
        elif self.tab == 4:
            if k == pygame.K_SPACE:
                self.toggle_align()
            elif k == pygame.K_m:
                self.cycle_align_mode()
            elif k == pygame.K_t:
                self.toggle_term()
            elif k == pygame.K_s:
                self.toggle_samples()
            elif k == pygame.K_r:
                self.ensure_align(reset=True)
            elif k == pygame.K_k:
                self.ensure_align(pretrained=True)

    def update(self, dt):
        if self.tab == 1 and self.anim is not None:
            self.update_anim(dt)
        budget = time.time() + 0.045
        if self.tab == 2 and self.fit_run and self.fit is not None:
            while time.time() < budget:
                self.fit.step()
            if time.time() - self.held_t > 4:
                self.fit.held_psnr()
                self.held_t = time.time()
        if self.tab == 3 and self.run3 and self.nerf is not None:
            half = time.time() + 0.022
            self.nerf.step()
            while time.time() < half:
                self.nerf.step()
            self.fit.step()
            while time.time() < budget:
                self.fit.step()
            if time.time() - self.held3_t > 6:
                self.fit.held_psnr()
                self.nerf.held_psnr()
                self.held3_t = time.time()
        if self.tab == 4 and self.al_run and self.al is not None:
            sug, plain = self.al['sugar'], self.al['plain']
            while time.time() < budget:            # same number of steps for both
                sug.step()
                plain.step()

    def handle(self, ev):
        if ev.type == pygame.QUIT:
            raise SystemExit
        if hasattr(ev, 'pos'):
            self.mouse = ev.pos
        if ev.type == pygame.MOUSEBUTTONDOWN:
            self.mouse_down(ev)
        elif ev.type == pygame.MOUSEBUTTONUP:
            self.mouse_up(ev)
        elif ev.type == pygame.MOUSEMOTION:
            self.mouse_motion(ev)
        elif ev.type == pygame.MOUSEWHEEL:
            self.mouse_wheel(ev)
        elif ev.type == pygame.KEYDOWN:
            self.key_down(ev)

    def loop(self):
        last = time.time()
        try:
            while True:
                for ev in pygame.event.get():
                    self.handle(ev)
                now = time.time()
                self.update(min(0.1, now - last))
                last = now
                self.draw()
                self.clock.tick(60)
        except SystemExit:
            pygame.quit()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tab', type=int, default=1, choices=range(1, 5), help='start on this tab')
    App(ap.parse_args()).loop()


if __name__ == '__main__':
    main()
