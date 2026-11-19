"""NeRF demo for Tutorial 10 (2026-11-19, Coordinate-Based Networks).

A level-2 Menger sponge in a 3D view you can orbit, five ways:

    1 SDF          click the sponge to place a query point and read its signed distance
    2 Learn SDF    fit a neural network to the SDF and watch the reconstruction
    3 NeRF         cast a ray, sample it, and add up the samples' contributions one by one
    4 Carve        remove and add cubes until your sponge matches the photos (the loss)
    5 Learn NeRF   fit a neural network to photos of the sponge

Everywhere: drag to orbit, wheel to zoom, 1-5 to change tab, Esc to quit.

Run:  python 2026-11-19-nerf_demo.py      (--tab 3 starts on a tab)
"""
import argparse
import io
import math
import time

import numpy as np
import pygame
import torch

import nerf_lib as L

# ---------------------------------------------------------------- layout and colours

WIN_W, WIN_H = 1260, 720
VIEW = pygame.Rect(20, 64, 820, 604)
PANEL = pygame.Rect(860, 64, 380, 604)

BG = (248, 250, 252)
FG = (15, 23, 42)
MUTED = (100, 116, 139)
FAINT = (148, 163, 184)
LINE = (226, 232, 240)
ACCENT = (37, 99, 235)
WHITE = (255, 255, 255)
INSIDE = (220, 38, 38)
OUTSIDE = (22, 163, 74)
RAY = (234, 88, 12)
REMOVE = (220, 38, 38)
ADD = (37, 99, 235)
SOLID = (139, 92, 246)
CONFETTI = [(37, 99, 235), (234, 88, 12), (220, 38, 38), (22, 163, 74), (139, 92, 246), (250, 204, 21)]

SANS = 'helveticaneue,helvetica,arial,dejavusans'
MONO = 'menlo,consolas,dejavusansmono,couriernew,monospace'
SUB = str.maketrans('0123456789+-', '₀₁₂₃₄₅₆₇₈₉₊₋')

TABS = [(1, 'SDF'), (2, 'Learn SDF'), (3, 'NeRF'), (4, 'Carve'), (5, 'Learn NeRF')]
HELP = {
    1: 'Click the sponge to place a query point  ·  Up / Down or Shift + wheel: move it along the ray  ·  drag: orbit  ·  wheel: zoom',
    2: 'Space: train / pause  ·  R: start again  ·  drag: orbit  ·  wheel: zoom',
    3: 'Click: cast a ray from your eye  ·  Right / Left: next / previous sample  ·  Space: play  ·  End: all  ·  Home: restart  ·  - / +: samples  ·  drag: orbit',
    4: 'Click: remove  ·  Shift + click or right-click: add  ·  U: undo  ·  R: full cube  ·  drag: orbit  ·  wheel: zoom',
    5: 'Space: train / pause  ·  R: start again  ·  drag: orbit (a view the network never saw)  ·  wheel: zoom',
}
N_CHOICES = [4, 8, 12, 16, 24, 32, 48, 64]
NET_TEX = r'$x \rightarrow \gamma(x) \rightarrow$ %d × %d ReLU $\rightarrow$ ' % (L.DEPTH, L.HIDDEN)
CARVE_GOAL = 1e-6


def sub(n):
    return str(n).translate(SUB)


def f3(v, k=2):
    return '(' + ', '.join(f'{x:.{k}f}' for x in v) + ')'


def to_rgb(c):
    return tuple(int(255 * min(1, max(0, x))) for x in c)


def lighter(c, f=0.55):
    return tuple(int(v + (255 - v) * f) for v in c)


def np_surface(img, size=None):
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    s = pygame.surfarray.make_surface(np.ascontiguousarray(a.transpose(1, 0, 2)))
    if size is not None and s.get_size() != tuple(size):
        s = pygame.transform.smoothscale(s, size)
    return s


def dashed_line(surf, color, a, b, dash=6, width=1):
    n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / dash))
    for i in range(0, n, 2):
        p = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
        q = (a[0] + (b[0] - a[0]) * min(n, i + 1) / n, a[1] + (b[1] - a[1]) * min(n, i + 1) / n)
        pygame.draw.line(surf, color, p, q, width)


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
    def __init__(self, az=28.0, el=22.0, dist=2.6):
        self.az, self.el, self.dist = az, el, dist

    def cam(self):
        return L.orbit_camera(self.az, self.el, self.dist)

    def key(self):
        return (round(self.az, 2), round(self.el, 2), round(self.dist, 3))

    def drag(self, dx, dy):
        self.az = (self.az - dx * 0.4) % 360
        self.el = max(-85.0, min(85.0, self.el + dy * 0.4))


# ---------------------------------------------------------------- the app

class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption('Tutorial 10 — Coordinate-Based Networks')
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.fonts = dict(title=pygame.font.SysFont(SANS, 21, bold=True), h=pygame.font.SysFont(SANS, 19, bold=True),
                          body=pygame.font.SysFont(SANS, 15), small=pygame.font.SysFont(SANS, 13),
                          tab=pygame.font.SysFont(SANS, 15, bold=True), mono=pygame.font.SysFont(MONO, 14),
                          monos=pygame.font.SysFont(MONO, 12), big=pygame.font.SysFont(MONO, 34, bold=True))
        self.tex = TexCache()
        self.clock = pygame.time.Clock()
        self.tab = args.tab
        self.orbits = {k: Orbit() for k, _ in TABS}
        self.views = {}
        self.hit = {}
        self.drag = None
        self.mouse = (0, 0)
        self.particles, self.banner = [], None
        # tab 1
        self.q = None
        # tab 2
        self.sdf = None
        self.sdf_run = False
        self.sdf_vals = None
        self.sdf_vals_k = -1
        self.sdf_vals_t = 0.0
        # tab 3
        self.N = 24
        self.bd = None
        self.rev = 0
        self.play = False
        self.play_t = 0.0
        self.old_rays = []
        # tab 4
        self.P = L.FULL.copy()
        self.undo = []
        self.carve = None
        self.losses = []
        self.hover = None
        self.carved = False
        # tab 5
        self.nerf = None
        self.nerf_run = False
        self.nerf_img = None
        self.nerf_key = None
        self.nerf_t = 0.0
        self.thumbs = None

    # ------------------------------------------------------------ 3D view helpers

    def cam(self):
        return self.orbits[self.tab].cam()

    def dragging(self):
        return self.drag is not None and self.drag.get('moved')

    def view_surface(self, kind, render, extra=()):
        """Cache a rendered view per tab: full size when still, half size while orbiting."""
        orbit = self.orbits[self.tab]
        scale = 2 if self.dragging() else 1
        key = (orbit.key(), kind, extra)
        v = self.views.get(self.tab)
        if v is None or v['key'] != key or (v['scale'] > scale and not self.dragging()):
            w, h = VIEW.w // scale, VIEW.h // scale
            img, depth = render(orbit.cam(), w, h)
            v = dict(key=key, surf=np_surface(img, VIEW.size), depth=depth, scale=scale)
            self.views[self.tab] = v
        return v

    def project(self, X):
        u, v, z = self.cam().project(X, VIEW.w, VIEW.h)
        return VIEW.x + u, VIEW.y + v, z

    def visible(self, u, v, z, eps=0.004):
        view = self.views.get(self.tab)
        if view is None or view['depth'] is None:
            return True
        dep = view['depth']
        s = view['scale']
        iu = int(np.clip((u - VIEW.x) / s, 0, dep.shape[1] - 1))
        iv = int(np.clip((v - VIEW.y) / s, 0, dep.shape[0] - 1))
        return z <= dep[iv, iu] + eps

    def draw_view(self, surf, label=None):
        self.screen.blit(surf, VIEW.topleft)
        pygame.draw.rect(self.screen, LINE, VIEW, 1)
        if label:
            t = self.fonts['small'].render(label, True, MUTED)
            self.screen.blit(t, (VIEW.x + 12, VIEW.y + 10))

    def clip(self):
        app = self

        class _Clip:
            def __enter__(self):
                app.screen.set_clip(VIEW)

            def __exit__(self, *a):
                app.screen.set_clip(None)
        return _Clip()

    def pick(self, pos, grid=None):
        return L.pick(self.cam(), pos[0] - VIEW.x, pos[1] - VIEW.y, VIEW.w, VIEW.h, grid)

    # ------------------------------------------------------------ drawing helpers

    def text(self, s, x, y, font='body', col=FG):
        t = self.fonts[font].render(s, True, col)
        self.screen.blit(t, (x, y))
        return t.get_width()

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
        r = pygame.Rect(x, y, t.get_width() + 24, 30)
        pygame.draw.rect(self.screen, ACCENT if primary else WHITE, r, border_radius=8)
        if not primary:
            pygame.draw.rect(self.screen, LINE, r, 1, border_radius=8)
        self.screen.blit(t, (r.x + 12, r.y + 7))
        self.hit['buttons'].append((r, action))
        return r.right + 8

    def panel(self, title):
        pygame.draw.rect(self.screen, WHITE, PANEL, border_radius=12)
        pygame.draw.rect(self.screen, LINE, PANEL, 1, border_radius=12)
        self.text(title, PANEL.x + 24, PANEL.y + 22, 'h')
        return PANEL.y + 60

    def sparkline(self, values, x, y, w, h, goal=None, col=ACCENT):
        pygame.draw.line(self.screen, LINE, (x, y + h), (x + w, y + h))
        vals = [v for v in values if v > 0]
        if len(vals) < 2:
            return
        lo = math.log10(min(min(vals), goal or min(vals)) * 0.7)
        hi = math.log10(max(vals) * 1.3)
        Y = lambda v: y + h - (math.log10(max(v, 10 ** lo)) - lo) / max(hi - lo, 1e-9) * h
        if goal:
            dashed_line(self.screen, SOLID, (x, Y(goal)), (x + w, Y(goal)), 5)
        step = max(1, len(values) // w)
        pts = [(x + i / (len(values) - 1) * w, Y(v)) for i, v in enumerate(values) if i % step == 0 or i == len(values) - 1]
        if len(pts) > 1:
            pygame.draw.lines(self.screen, col, False, pts, 2)

    # ------------------------------------------------------------ particles

    def celebrate(self, text):
        self.banner = dict(text=text, t0=time.time())
        rng = np.random.default_rng()
        for _ in range(120):
            self.particles.append(dict(x=VIEW.centerx + rng.normal(0, 90), y=VIEW.y + VIEW.h * 0.6,
                                       vx=rng.normal(0, 180), vy=-rng.uniform(300, 600), life=rng.uniform(1.6, 2.6),
                                       col=CONFETTI[rng.integers(len(CONFETTI))], w=rng.uniform(4, 7),
                                       h=rng.uniform(8, 12), spin=rng.uniform(-9, 9), a=rng.uniform(0, 6.3)))

    def update_particles(self, dt):
        for p in self.particles:
            p['life'] -= dt
            p['x'] += p['vx'] * dt
            p['y'] += p['vy'] * dt
            p['vy'] += 650 * dt
            p['a'] += p['spin'] * dt
        self.particles = [p for p in self.particles if p['life'] > 0]

    def draw_particles(self):
        for p in self.particles:
            c, s_ = math.cos(p['a']), math.sin(p['a'])
            w, h = p['w'] / 2, p['h'] / 2 * abs(math.cos(p['a'] * 0.7))
            pygame.draw.polygon(self.screen, p['col'], [(p['x'] + dx * c - dy * s_, p['y'] + dx * s_ + dy * c)
                                                        for dx, dy in ((-w, -h), (w, -h), (w, h), (-w, h))])
        b = self.banner
        if b:
            if time.time() - b['t0'] > 5:
                self.banner = None
                return
            t = self.fonts['tab'].render(b['text'], True, WHITE)
            r = pygame.Rect(0, 0, t.get_width() + 32, 40)
            r.midbottom = (VIEW.centerx, VIEW.bottom - 16)
            pygame.draw.rect(self.screen, SOLID, r, border_radius=10)
            self.screen.blit(t, (r.x + 16, r.y + 11))

    # ------------------------------------------------------------ frame

    def draw_header(self):
        self.text('Coordinate-based networks', 20, 20, 'title')
        x = VIEW.right - 520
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
        self.hit = {'tabs': [], 'buttons': []}
        self.draw_header()
        getattr(self, f'draw_tab{self.tab}')()
        self.text(HELP[self.tab], 20, 686, 'small', MUTED)
        self.draw_particles()
        pygame.display.flip()

    # ------------------------------------------------------------ tab 1: query the SDF

    def menger_view(self):
        return self.view_surface('menger', lambda c, w, h: L.shade_voxels(c, w, h))

    def query_point(self):
        q = self.q
        return q['o'] + (q['t0'] + q['s']) * q['d']

    def click1(self, pos):
        p = self.pick(pos)
        if p is not None:
            self.q = dict(o=p['o'], d=p['d'], t0=p['t'], s=0.0)
        else:
            o, d = self.cam().ray(pos[0] - VIEW.x, pos[1] - VIEW.y, VIEW.w, VIEW.h)
            self.q = dict(o=o, d=d, t0=max(0.0, float((L.CENTER - o) @ d)), s=0.0)

    def move_query(self, ds):
        if self.q is not None:
            self.q['s'] = round(self.q['s'] + ds, 4)

    def draw_tab1(self):
        v = self.menger_view()
        self.draw_view(v['surf'])
        scr = self.screen
        y = self.panel('Signed distance')
        y = self.para('f(x) is the distance from x to the nearest surface of the sponge, '
                      'negative inside it.', PANEL.x + 24, y, col=MUTED)
        if self.q is None:
            self.para('Click the sponge to place a query point.', PANEL.x + 24, y + 24)
            return
        x = self.query_point()
        f = L.sdf_at(x)
        col = INSIDE if f < 0 else OUTSIDE
        with self.clip():                     # the ray through the point, then the point
            a = self.project(self.q['o'] + (self.q['t0'] - 0.35) * self.q['d'])
            b = self.project(self.q['o'] + (self.q['t0'] + 0.65) * self.q['d'])
            if a[2] > 0 and b[2] > 0:
                dashed_line(scr, lighter(RAY, 0.3), a[:2], b[:2], 6, 2)
            surf = self.project(self.q['o'] + self.q['t0'] * self.q['d'])
            pygame.draw.circle(scr, WHITE, surf[:2], 3)
            u, vv, z = self.project(x)
            if self.visible(u, vv, z):
                pygame.draw.circle(scr, WHITE, (u, vv), 10)
                pygame.draw.circle(scr, col, (u, vv), 8)
            else:
                pygame.draw.circle(scr, WHITE, (u, vv), 10, 3)
                pygame.draw.circle(scr, col, (u, vv), 9, 2)
        # panel
        y += 24
        self.text('f(x) =', PANEL.x + 24, y + 12, 'body', MUTED)
        self.text(f'{f:+.4f}', PANEL.x + 90, y, 'big', col)
        y += 56
        where = 'on the surface' if abs(f) < 1e-3 else ('inside the sponge' if f < 0 else 'outside the sponge')
        self.text(where, PANEL.x + 24, y, 'tab', col)
        y += 34
        self.text(f'x = {f3(x, 3)}', PANEL.x + 24, y, 'mono')
        y += 22
        self.text(f'{self.q["s"]:+.3f} along the ray from the surface', PANEL.x + 24, y, 'monos', MUTED)
        y += 44
        self.para('Up / Down (or Shift + wheel) move the point along its ray, into the sponge or back out. '
                  'Orbit to watch it move. A hollow dot is behind the surface.', PANEL.x + 24, y, col=MUTED)
        y = PANEL.bottom - 92
        self.para('DeepSDF trains a network to output this number for any x. Tab 2 does that.',
                  PANEL.x + 24, y, col=MUTED)

    # ------------------------------------------------------------ tab 2: learn the SDF

    def ensure_sdf(self):
        if self.sdf is None:
            self.sdf = L.SDFFit(seed=int(time.time()) % 1000)
            self.sdf_vals = self.sdf.grid()
            self.sdf_vals_k = 0

    def draw_tab2(self):
        self.ensure_sdf()
        fit = self.sdf
        if self.sdf_vals_k != fit.k and (not self.sdf_run or time.time() - self.sdf_vals_t > 1.2):
            self.sdf_vals = fit.grid()
            self.sdf_vals_k = fit.k
            self.sdf_vals_t = time.time()
        v = self.view_surface('sdfnet', lambda c, w, h: (L.trace_sdf_grid(self.sdf_vals, c, w, h), None),
                              (self.sdf_vals_k,))
        self.draw_view(v['surf'], f'the network\'s surface  f_θ(x) = 0   ·   step {fit.k}')
        y = self.panel('Learn the SDF')
        y = self.eq(r'$f_\theta(x) \approx f(x)$', PANEL.x + 24, y, 16) + 8
        y = self.eq(NET_TEX + r'$f_\theta(x)$', PANEL.x + 24, y, 11, MUTED) + 6
        y = self.para(f'γ: positional encoding, {L.N_FREQ} frequencies. Each step: 8 192 random points, half of them '
                      'near the surface; loss |f_θ(x) − f(x)|, '
                      'both clamped to ±0.1.', PANEL.x + 24, y, col=MUTED, font='small', lh=18)
        y += 14
        x = self.button('Pause' if self.sdf_run else 'Train', self.toggle_sdf, PANEL.x + 24, y, primary=True)
        self.button('Start again', self.reset_sdf, x, y)
        y += 50
        loss = fit.losses[-1] if fit.losses else float('nan')
        self.text('loss', PANEL.x + 24, y + 12, 'body', MUTED)
        self.text(f'{loss:.4f}' if fit.losses else '—', PANEL.x + 80, y, 'big')
        y += 50
        self.sparkline(fit.losses, PANEL.x + 24, y, PANEL.w - 48, 50)
        y += 70
        self.text('the exact SDF, same view', PANEL.x + 24, y, 'small', MUTED)
        y += 20
        hgt = min(int((PANEL.w - 48) * VIEW.h / VIEW.w), PANEL.bottom - 20 - y)
        r = pygame.Rect(PANEL.x + 24, y, int(hgt * VIEW.w / VIEW.h), hgt)
        key = (self.orbits[2].key(), r.size)
        if getattr(self, '_exact_key', None) != key and not self.dragging():
            img, _ = L.shade_voxels(self.cam(), r.w, r.h)
            self._exact = np_surface(img)
            self._exact_key = key
        if getattr(self, '_exact', None) is not None:
            self.screen.blit(self._exact, r.topleft)
        pygame.draw.rect(self.screen, LINE, r, 1)

    def toggle_sdf(self):
        self.ensure_sdf()
        self.sdf_run = not self.sdf_run

    def reset_sdf(self):
        self.sdf = None
        self.sdf_run = False
        self.ensure_sdf()

    # ------------------------------------------------------------ tab 3: volume rendering

    def click3(self, pos):
        o, d = self.cam().ray(pos[0] - VIEW.x, pos[1] - VIEW.y, VIEW.w, VIEW.h)
        if self.bd is not None and self.rev >= self.n_samples():
            self.old_rays = (self.old_rays + [self.bd])[-3:]
        self.bd = L.ray_breakdown(o, d, self.N)
        self.rev = 0
        self.play = False

    def n_samples(self):
        return len(self.bd['t']) if self.bd is not None else 0

    def set_N(self, k):
        i = N_CHOICES.index(self.N) if self.N in N_CHOICES else 4
        self.N = N_CHOICES[max(0, min(len(N_CHOICES) - 1, i + k))]
        if self.bd is not None:
            done = self.rev >= self.n_samples()
            self.bd = L.ray_breakdown(self.bd['o'], self.bd['d'], self.N)
            self.rev = self.n_samples() if done else min(self.rev, self.n_samples())

    def draw_ray(self, bd, faint=False):
        scr = self.screen
        o, d = bd['o'], bd['d']
        ts = np.linspace(0, bd['tf'] + 0.3, 160)
        prev = None
        for t in ts:
            q = self.project(o + t * d)
            if prev is not None and q[2] > 0 and prev[2] > 0:
                vis = self.visible(*q)
                if faint:
                    pygame.draw.line(scr, lighter(RAY, 0.65), prev[:2], q[:2], 1)
                elif vis:
                    pygame.draw.line(scr, RAY, prev[:2], q[:2], 3)
                else:
                    pygame.draw.line(scr, lighter(RAY, 0.5), prev[:2], q[:2], 1)
            prev = q
        if faint:
            e = self.project(o + (bd['tn'] - 0.15) * d)
            if e[2] > 0:
                pygame.draw.circle(scr, to_rgb(bd['C']), e[:2], 7)
                pygame.draw.circle(scr, FG, e[:2], 7, 1)

    def draw_samples(self, bd, n, cur):
        scr = self.screen
        eye = self.project(bd['o'])
        if eye[2] > 0:
            pygame.draw.circle(scr, FG, eye[:2], 5)
            self.text('eye', eye[0] + 8, eye[1] - 8, 'small', FG)
        self.draw_ray(bd)
        for i in range(n):
            u, vv, z = self.project(bd['points'][i])
            if z <= 0:
                continue
            vis = self.visible(u, vv, z)
            if i < self.rev:
                r = 3 + 10 * math.sqrt(bd['w'][i])
                col = to_rgb(bd['c'][i]) if bd['sigma'][i] > 0 else WHITE
                pygame.draw.circle(scr, col, (u, vv), r, 0 if vis else 2)
                pygame.draw.circle(scr, FG, (u, vv), r, 1)
            else:
                pygame.draw.circle(scr, FAINT if vis else lighter(FAINT, 0.5), (u, vv), 3)
            if i == cur:
                pygame.draw.circle(scr, FG, (u, vv), 14, 2)

    def draw_tab3(self):
        scr = self.screen
        v = self.menger_view()
        self.draw_view(v['surf'])
        bd = self.bd
        n = self.n_samples()
        cur = self.rev - 1
        with self.clip():
            for old in self.old_rays:
                self.draw_ray(old, faint=True)
            if bd is not None:
                self.draw_samples(bd, n, cur)
        y = self.panel('Volume rendering')
        x0 = PANEL.x + 24
        if bd is None:
            for tex in (r'$r(t) = o + t\,d$', r'$\alpha_i = 1 - \exp(-\sigma_i\,\delta_i)$',
                        r'$T_i = \prod_{j<i}\,(1 - \alpha_j)$', r'$C = \sum_i T_i\,\alpha_i\,c_i \;+\; T_{N+1}\,c_{bg}$'):
                y = self.eq(tex, x0, y, 15) + 10
            self.para('Click anywhere to cast a ray from your eye through that point. '
                      'Then orbit to look at the ray from the side.', x0, y + 10, col=MUTED)
            return
        # panel: the current sample
        if self.rev == 0:
            y = self.para(f'{n} samples between where the ray enters the cube (t = {bd["tn"]:.2f}) and where it '
                          f'leaves (t = {bd["tf"]:.2f}).', x0, y, col=MUTED)
            y += 10
            self.para('Press the right arrow key to take the first sample.', x0, y)
        else:
            i = cur
            k = sub(i + 1)
            self.text(f'sample {i + 1} of {n}', x0, y, 'tab')
            y += 26
            lines = [
                (r'$x_i = o + t_i\,d$', f'x{k} = {f3(bd["points"][i])}'),
                (r'$\sigma_i = F(x_i)$', f'σ{k} = {bd["sigma"][i]:g}   ({"solid" if bd["sigma"][i] > 0 else "empty"})'),
                (r'$\alpha_i = 1 - \exp(-\sigma_i\,\delta_i)$',
                 f'α{k} = 1 − exp(−{bd["sigma"][i]:g} · {bd["delta"][i]:.3f}) = {bd["alpha"][i]:.3f}'),
                (r'$T_i = T_{i-1}\,(1 - \alpha_{i-1})$',
                 f'T{k} = {bd["T"][i - 1]:.3f} · (1 − {bd["alpha"][i - 1]:.3f}) = {bd["T"][i]:.3f}' if i > 0
                 else 'T₁ = 1   (nothing in front yet)'),
                (r'$w_i = T_i\,\alpha_i$', f'w{k} = {bd["T"][i]:.3f} · {bd["alpha"][i]:.3f} = {bd["w"][i]:.3f}'),
                (r'$C \leftarrow C + w_i\,c_i$', f'C = {f3(bd["C_run"][i])}'),
            ]
            for tex, num in lines:
                y = self.eq(tex, x0, y, 13) + 1
                self.text(num, x0 + 12, y, 'mono', ACCENT)
                y += 25
        # the sum: a bar of the weights coloured by c, the rest is background
        y = PANEL.bottom - 150
        self.text('the sum so far' if self.rev < n else 'the pixel', x0, y, 'tab')
        y += 26
        bw = PANEL.w - 48
        bar = pygame.Rect(x0, y, bw, 30)
        pygame.draw.rect(scr, LINE, bar)
        xx = float(bar.x)
        for i in range(min(self.rev, n)):
            wpx = bd['w'][i] * bw
            if wpx > 0.3:
                pygame.draw.rect(scr, to_rgb(bd['c'][i]), (xx, bar.y, math.ceil(wpx), bar.h))
            xx += wpx
        if self.rev >= n:
            pygame.draw.rect(scr, to_rgb(L.BG_COLOR), (xx, bar.y, bar.right - xx, bar.h))
        pygame.draw.rect(scr, FG, bar, 1)
        y += 38
        T_left = bd['T'][min(self.rev, n)]
        self.text(f'Σ w = {bd["w"][:self.rev].sum():.3f}   ·   T left = {T_left:.3f}',
                  x0, y, 'monos', MUTED)
        y += 24
        C = bd['C'] if self.rev >= n else (bd['C_run'][self.rev - 1] if self.rev else np.zeros(3))
        sw = pygame.Rect(x0, y, 40, 40)
        pygame.draw.rect(scr, to_rgb(C), sw, border_radius=6)
        pygame.draw.rect(scr, FG, sw, 1, border_radius=6)
        if self.rev >= n:
            self.text(f'C = Σ wᵢcᵢ + T{sub(n + 1)}·c_bg', sw.right + 12, y + 2, 'mono')
            self.text(f'  = {f3(C)}', sw.right + 12, y + 21, 'mono')
        else:
            self.text(f'C = {f3(C)}', sw.right + 12, y + 11, 'mono')
        self.text(f'N = {n}  (- +)', PANEL.right - 120, PANEL.y + 26, 'monos', MUTED)

    def advance(self, k):
        if self.bd is not None:
            self.rev = max(0, min(self.n_samples(), self.rev + k))

    # ------------------------------------------------------------ tab 4: carve

    def ensure_carve(self):
        if self.carve is None:
            self.carve = L.CarveLoss()
            self.losses = [self.carve(self.P)]

    def grid4(self):
        return L.voxel_grid(self.P)

    def targets(self, pos):
        """What a click would remove, and what a Shift-click would add, under the mouse."""
        if not VIEW.collidepoint(pos):
            return None
        grid = self.grid4()
        p = self.pick(pos, grid)
        if p is None:
            return None
        c = np.array(p['cell'])
        out = dict(cell=c)
        out['remove'] = L.flat(*(c % 3))                  # the small cube's place in its big cube
        q = np.floor((p['point'] + p['normal'] * 0.5 / L.GRID) * L.GRID).astype(int)
        out['add_cell'] = q
        if (q >= 0).all() and (q < L.GRID).all():
            d1, d2 = L.flat(*(q // 3)), L.flat(*(q % 3))
            out['add'] = d1 if self.P[d1] < 0.5 else (d2 if self.P[d2] < 0.5 else None)
        else:
            out['add'] = None
        return out

    def changed_cubes(self, j):
        P2 = self.P.copy()
        P2[j] = 1 - P2[j]
        a, b = self.grid4(), L.voxel_grid(P2)
        return np.argwhere(a & ~b), np.argwhere(b & ~a)

    def edit(self, j):
        self.undo.append(self.P.copy())
        self.P[j] = 1 - self.P[j]
        self.after_edit()

    def after_edit(self):
        self.ensure_carve()
        self.losses.append(self.carve(self.P))
        self.hover = self.targets(self.mouse)
        if self.losses[-1] < CARVE_GOAL and not self.carved:
            self.carved = True
            self.celebrate('Loss 0: that is the Menger sponge')
        elif self.losses[-1] >= CARVE_GOAL:
            self.carved = False

    def click4(self, pos, add):
        t = self.targets(pos)
        if t is None:
            return
        j = t['add'] if add else t['remove']
        if j is not None:
            self.edit(j)

    def draw_cube(self, lo, size, col, width=2, hidden=True):
        scr = self.screen
        for a, b in L.cube_edges(lo, size):
            pa, pb = self.project(a), self.project(b)
            if pa[2] <= 0 or pb[2] <= 0:
                continue
            if self.visible(*self.project((a + b) / 2), eps=0.02):
                pygame.draw.line(scr, col, pa[:2], pb[:2], width)
            elif hidden:
                pygame.draw.line(scr, lighter(col, 0.55), pa[:2], pb[:2], 1)

    def draw_change(self, j, cells, main, col):
        """The cube under the mouse in bold; a whole big cube as one outline; the other copies faint."""
        s = 1.0 / L.GRID
        cells = [tuple(c) for c in cells]
        big = [c for c in cells if L.flat(*(np.array(c) // 3)) == j]
        if big:
            self.draw_cube(np.array(L.cell_of(j)) / 3, 1 / 3, col, 2)
        for c in cells:
            if c not in big and tuple(c) != tuple(main):
                self.draw_cube(np.array(c) * s, s, lighter(col, 0.35), 1, hidden=False)
        if main is not None and tuple(main) in cells:
            self.draw_cube(np.array(main) * s, s, col, 3)

    def draw_tab4(self):
        self.ensure_carve()
        grid = self.grid4()
        v = self.view_surface('carve', lambda c, w, h: L.shade_voxels(c, w, h, grid), (tuple(self.P),))
        self.draw_view(v['surf'])
        add = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        t = self.hover if not self.dragging() else None
        changed = 0
        if t is not None:
            j = t['add'] if add else t['remove']
            if j is not None:
                gone, new = self.changed_cubes(j)
                cells = new if add else gone
                changed = len(cells)
                with self.clip():
                    self.draw_change(j, cells, t['add_cell'] if add else t['cell'], ADD if add else REMOVE)
        y = self.panel('Carve the sponge')
        x0 = PANEL.x + 24
        y = self.para('27 numbers P, one per cell of a 3 × 3 × 3 grid, used at both scales:', x0, y, col=MUTED)
        y = self.eq(r'$o(x) = P[d_1(x)] \cdot P[d_2(x)]$', x0, y + 6, 16) + 14
        y = self.para('Click removes the cube under the mouse; Shift + click adds one on that face. '
                      'Because the same 27 numbers are used at both scales, the outlined copies change too.',
                      x0, y, col=MUTED)
        y += 24
        loss = self.losses[-1]
        self.text('loss', x0, y + 12, 'body', MUTED)
        self.text(f'{loss * 1e3:.3f}', x0 + 56, y, 'big', SOLID if loss < CARVE_GOAL else FG)
        self.text('× 10⁻³', x0 + 66 + self.fonts['big'].size(f'{loss * 1e3:.3f}')[0], y + 14, 'body', MUTED)
        y += 52
        y = self.para('Mean squared difference between your sponge and four photos of the real one, '
                      'both volume-rendered.', x0, y, font='small', col=MUTED, lh=18)
        y += 12
        self.sparkline(self.losses, x0, y, PANEL.w - 48, 60, goal=CARVE_GOAL)
        self.text('one point per edit', PANEL.right - 126, y + 64, 'small', MUTED)
        y += 96
        if t is not None and changed:
            verb = 'adds' if add else 'removes'
            self.text(f'this click {verb} {changed} small cube{"s" if changed > 1 else ""}', x0, y, 'tab',
                      ADD if add else REMOVE)
        y = PANEL.bottom - 54
        x = self.button('Undo', self.undo_edit, x0, y)
        self.button('Full cube', self.reset_carve, x, y)

    def undo_edit(self):
        if self.undo:
            self.P = self.undo.pop()
            self.after_edit()

    def reset_carve(self):
        self.undo.append(self.P.copy())
        self.P = L.FULL.copy()
        self.after_edit()

    # ------------------------------------------------------------ tab 5: learn a NeRF

    def ensure_nerf(self):
        if self.nerf is None:
            self.nerf = L.NeRFFit(seed=int(time.time()) % 1000)
            self.nerf_key = None
            self.thumbs = [np_surface(p, (40, 40)) for p in self.nerf.photos]

    def draw_tab5(self):
        self.ensure_nerf()
        fit = self.nerf
        orbit = self.orbits[5]
        self.nerf_view(fit, orbit)
        self.draw_view(self.nerf_img, f'the network\'s rendering from your view   ·   step {fit.k}')
        y = self.panel('Learn a NeRF')
        x0 = PANEL.x + 24
        y = self.eq(r'$F_\theta(x) = (\sigma, c)$', x0, y, 16) + 8
        y = self.eq(NET_TEX + r'$(\sigma, c)$', x0, y, 11, MUTED) + 6
        y = self.para(f'γ: positional encoding, {L.N_FREQ} frequencies. Each step: 1 024 random rays from the '
                      f'{fit.N_VIEWS} photos below, '
                      f'{fit.SAMPLES} samples each, rendered as in tab 3; loss = squared error to the photo.',
                      x0, y, font='small', col=MUTED, lh=18)
        y += 12
        for i, th in enumerate(self.thumbs):
            self.screen.blit(th, (x0 + (i % 8) * 42, y + (i // 8) * 42))
        y += 92
        x = self.button('Pause' if self.nerf_run else 'Train', self.toggle_nerf, x0, y, primary=True)
        self.button('Start again', self.reset_nerf, x, y)
        y += 50
        if fit.losses:
            m = float(np.mean(fit.losses[-20:]))
            self.text('loss', x0, y + 12, 'body', MUTED)
            self.text(f'{m:.5f}', x0 + 56, y, 'big')
            y += 46
            self.text(f'PSNR {L.psnr(m):.1f} dB', x0, y, 'mono', MUTED)
            y += 24
            self.sparkline(fit.losses, x0, y, PANEL.w - 48, 50)
        else:
            self.para('Press Train. The picture starts as grey fog and sharpens within a minute or two.',
                      x0, y, col=MUTED)
        y = PANEL.bottom - 40
        self.text('Orbit to a view that is not among the photos.', x0, y, 'small', MUTED)

    def nerf_view(self, fit, orbit):
        """Quick low-resolution renders while orbiting or training; when still, refine to a third of
        the view size a few chunks per frame, so the window never freezes."""
        ok = orbit.key()
        have = self.nerf_key
        quick = lambda s, n: (np_surface(fit.render(orbit.cam(), VIEW.w // s, VIEW.h // s, n=n), VIEW.size),
                              (ok, fit.k, s))
        if self.dragging() or have is None or have[0] != ok:
            if have is None or have[:2] != (ok, fit.k) or have[2] > 8:
                self.nerf_img, self.nerf_key = quick(8, 32)
                self.nerf_job = None
            if self.dragging():
                return
        if self.nerf_run:
            if self.nerf_key[1] != fit.k and time.time() - self.nerf_t > 1.0:
                self.nerf_img, self.nerf_key = quick(6, 48)
                self.nerf_t = time.time()
            self.nerf_job = None
            return
        target = (ok, fit.k, 3)
        if self.nerf_key == target:
            return
        job = getattr(self, 'nerf_job', None)
        if job is None or job['key'] != target:
            w, h = VIEW.w // 3, VIEW.h // 3
            o, d = orbit.cam().rays(w, h)
            job = self.nerf_job = dict(key=target, o=o, d=d, w=w, h=h, out=[], i=0)
        end = time.time() + 0.04
        while job['i'] < job['o'].shape[0] and time.time() < end:
            s = slice(job['i'], job['i'] + 4096)
            job['out'].append(L.volume_render(job['o'][s], job['d'][s], fit.net, 64))
            job['i'] += 4096
        if job['i'] >= job['o'].shape[0]:
            img = torch.cat(job['out']).reshape(job['h'], job['w'], 3).numpy()
            self.nerf_img, self.nerf_key = np_surface(img, VIEW.size), target
            self.nerf_job = None

    def toggle_nerf(self):
        self.ensure_nerf()
        self.nerf_run = not self.nerf_run

    def reset_nerf(self):
        self.nerf = None
        self.nerf_run = False
        self.ensure_nerf()

    # ------------------------------------------------------------ input

    def select_tab(self, k):
        self.tab = k
        self.drag = None
        if k == 4:
            self.ensure_carve()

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
        if VIEW.collidepoint(ev.pos):
            self.drag = dict(start=ev.pos, last=ev.pos, moved=False, button=ev.button)

    def mouse_motion(self, ev):
        dr = self.drag
        if dr is not None and dr['button'] == 1:
            if dr['moved'] or math.hypot(ev.pos[0] - dr['start'][0], ev.pos[1] - dr['start'][1]) > 4:
                dr['moved'] = True
                self.orbits[self.tab].drag(ev.pos[0] - dr['last'][0], ev.pos[1] - dr['last'][1])
                dr['last'] = ev.pos
        elif self.tab == 4:
            self.hover = self.targets(ev.pos)

    def mouse_up(self, ev):
        dr = self.drag
        self.drag = None
        if dr is None or dr['moved']:
            if self.tab == 4:
                self.hover = self.targets(ev.pos)
            return
        shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        if self.tab == 1:
            self.click1(ev.pos)
        elif self.tab == 3 and dr['button'] == 1:
            self.click3(ev.pos)
        elif self.tab == 4:
            self.click4(ev.pos, add=shift or dr['button'] == 3)

    def mouse_wheel(self, ev):
        if self.tab == 1 and pygame.key.get_mods() & pygame.KMOD_SHIFT and self.q is not None:
            self.move_query(0.01 * (ev.y or ev.x))
            return
        if VIEW.collidepoint(pygame.mouse.get_pos()):
            o = self.orbits[self.tab]
            o.dist = min(6.0, max(1.3, o.dist * (0.92 if ev.y > 0 else 1.08)))

    def key_down(self, ev):
        k = ev.key
        shift = ev.mod & pygame.KMOD_SHIFT
        if k == pygame.K_ESCAPE:
            raise SystemExit
        if pygame.K_1 <= k <= pygame.K_5:
            self.select_tab(k - pygame.K_0)
        elif self.tab == 1 and k in (pygame.K_UP, pygame.K_DOWN):
            self.move_query((0.05 if shift else 0.01) * (1 if k == pygame.K_UP else -1))
        elif self.tab == 2:
            if k == pygame.K_SPACE:
                self.toggle_sdf()
            elif k == pygame.K_r:
                self.reset_sdf()
        elif self.tab == 3:
            if k == pygame.K_RIGHT:
                self.advance(1)
            elif k == pygame.K_LEFT:
                self.advance(-1)
            elif k == pygame.K_END:
                self.advance(10 ** 6)
            elif k == pygame.K_HOME:
                self.rev = 0
            elif k == pygame.K_SPACE:
                self.play = not self.play
                if self.play and self.bd is not None and self.rev >= self.n_samples():
                    self.rev = 0
            elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.set_N(-1)
            elif k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                self.set_N(1)
        elif self.tab == 4:
            if k in (pygame.K_u, pygame.K_BACKSPACE):
                self.undo_edit()
            elif k == pygame.K_r:
                self.reset_carve()
            elif k in (pygame.K_LSHIFT, pygame.K_RSHIFT):
                self.hover = self.targets(self.mouse)
        elif self.tab == 5:
            if k == pygame.K_SPACE:
                self.toggle_nerf()
            elif k == pygame.K_r:
                self.reset_nerf()

    def update(self, dt):
        if self.play and self.tab == 3:
            self.play_t += dt
            if self.play_t > 0.3:
                self.play_t = 0.0
                self.advance(1)
                if self.bd is None or self.rev >= self.n_samples():
                    self.play = False
        budget = time.time() + 0.045
        if self.sdf_run and self.sdf is not None and self.tab == 2:
            while time.time() < budget:
                self.sdf.step()
        if self.nerf_run and self.nerf is not None and self.tab == 5:
            self.nerf.step()
            while time.time() < budget - 0.03:
                self.nerf.step()
        self.update_particles(dt)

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
        elif ev.type == pygame.KEYUP and self.tab == 4:
            self.hover = self.targets(self.mouse)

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
    ap.add_argument('--tab', type=int, default=1, choices=range(1, 6), help='start on this tab')
    App(ap.parse_args()).loop()


if __name__ == '__main__':
    main()
