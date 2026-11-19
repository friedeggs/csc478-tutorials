"""NeRF demo for Tutorial 10 (2026-11-19, Coordinate-Based Networks).

A Menger sponge, written as functions of a 3D point and rendered by hand.

Tab 1 SDF        query the signed distance f(x) (DeepSDF) and sphere-trace a ray with it
Tab 2 Render     cast a ray, sample it, and walk through the volume rendering equation
                 one quantity at a time; render the whole image; change the viewpoint
Tab 3 Learn      the sponge is o(x) = prod_k P[d_k(x)], 27 bits used at every scale:
                 find them from photos by hand, then by gradient descent, vs 729 voxels

Mouse
    tab 1   slice: click / drag = query a point · right-drag = cast a ray · wheel = move the slice
            3D view: drag = orbit · wheel = zoom
    tab 2   camera image: click = cast the ray of that pixel · drag = move the camera
            ray strip (Manual): click = add a sample · right-click = remove one
            3D view: drag = orbit · wheel = zoom
    tab 3   cells: click = flip · training views: hover = show the cells of that point
            model view: drag = orbit

Keys
    0 / 1 / 2 / 3 / 4   intro / SDF / Render / Learn / summary
    tab 1   →  one sphere-tracing step · Space run · Backspace clear the ray · L level 2 / 3
    tab 2   →  reveal the next quantity · Shift+→ the next sample · ←  back · End all · Home restart
            Space play · F Front · K Corner · M Manual · U Uniform · S Stratified · G fine pass
            J new jitter · [ ] fewer / more samples · L level 2 / 3
    tab 3   H hints · T train · V train voxels · B full cube · E empty · Y mystery / Menger
    Esc     quit

Run:  python 2026-11-19-nerf_demo.py      (--tab 2 starts on a tab)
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
SB = pygame.Rect(884, 44, 364, 636)
STATUS = pygame.Rect(12, 684, 1236, 26)
MAIN = pygame.Rect(12, 44, 860, 632)
# tab 1
SLICE = pygame.Rect(12, 44, 480, 480)
V3D1 = pygame.Rect(504, 44, 368, 368)
CTRL1 = pygame.Rect(504, 420, 368, 104)
STRIP1 = pygame.Rect(12, 532, 860, 144)
# tab 2
WORLD = pygame.Rect(12, 44, 470, 396)
CAMIMG = pygame.Rect(494, 44, 288, 288)
THUMB_REF = pygame.Rect(792, 62, 80, 80)
THUMB_DIFF = pygame.Rect(792, 170, 80, 80)
CTRL2 = pygame.Rect(494, 340, 378, 100)
STRIP2 = pygame.Rect(12, 448, 860, 228)
# tab 3
MODEL = pygame.Rect(12, 44, 380, 380)
TRAINV = pygame.Rect(404, 44, 468, 380)
BOTTOM3 = pygame.Rect(12, 432, 860, 244)

BG = (248, 250, 252)
FG = (15, 23, 42)
MUTED = (100, 116, 139)
FAINT = (148, 163, 184)
TRACK = (226, 232, 240)
LINE = (203, 213, 225)
ACCENT = (37, 99, 235)
PANE_BG = (255, 255, 255)
WHITE = (255, 255, 255)
GOOD = (22, 163, 74)
BAD = (220, 38, 38)
AMBER = (217, 119, 6)
HILITE = (254, 243, 199)
SOLID = (139, 92, 246)
GLOW = (250, 204, 21)

COL_RAY = (245, 158, 11)
COL_SIGMA = (148, 163, 184)
COL_ALPHA = (37, 99, 235)
COL_T = (22, 163, 74)
COL_W = (220, 38, 38)
COL_IN = (220, 38, 38)
COL_OUT = (22, 163, 74)
COL_FILL = (37, 99, 235)
COL_EMPTY = (220, 38, 38)
COL_VOX = (245, 158, 11)
CONFETTI = [COL_ALPHA, COL_RAY, COL_W, COL_T, SOLID, GLOW]

MONO = 'menlo,consolas,dejavusansmono,couriernew,monospace'
SUB = str.maketrans('0123456789+-', '₀₁₂₃₄₅₆₇₈₉₊₋')
EXT0, EXT1 = -0.15, 1.15            # slice view extent
IMG_RES = 96
REF_SAMPLES = 512
GOAL_LOSS = 1e-4                     # tab 3 success
QUANT = ['σ, c', 'δ', 'α', 'T', 'w, C']

OBJECTIVES = [
    'A coordinate-based network is a function you query: a point x in, a number out '
    '(a signed distance in DeepSDF, an occupancy in ONet, a density and a colour in NeRF).',
    'An SDF says how far you can safely step, so a ray can sphere-trace to its surface. '
    'A density has no surface: the ray must be sampled along its whole length.',
    'Volume rendering by hand: α = 1 − exp(−σδ), T = Π(1 − α), pixel = Σ T·α·c.',
    'The picture depends on the viewpoint and the samples: down the tunnels you see through '
    'the sponge, from a corner you do not; too few samples step over thin walls.',
    'Learning = change the parameters until renders match the photos. A prior (the shape '
    'repeats at every scale) turns 729 unknowns into 27, enough for three photos.',
]

SUMMARY = [
    ('Tab 1 · f(x), o(x)', 'DeepSDF / ONet: an MLP f_θ(x) you query at any point; no mesh, no grid'),
    ('Tab 1 · sphere tracing', 'DVR: march to the surface of an SDF; one point per ray'),
    ('Tab 2 · σ(x), c(x)', 'NeRF\'s MLP F_θ(x, d) → (σ, c); ours ignores the view direction d'),
    ('Tab 2 · α, T, w, C', 'NeRF\'s renderer: the same four lines, differentiable in σ and c'),
    ('Tab 2 · stratified, fine pass', 'NeRF samples each bin at random and adds a second pass where w is large'),
    ('Tab 3 · digits ⌊3ᵏx⌋ mod 3', 'positional encoding: features of x at frequencies 3, 9, 27, …'),
    ('Tab 3 · 27 bits P', 'the network weights; shared across scales (our prior)'),
    ('Tab 3 · L(P), Train', 'NeRF training: photometric loss on random rays, gradient descent'),
    ('Tab 3 · 729 voxels', 'no prior: fits the photos, fails on a new view'),
]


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
        s = pygame.transform.scale(s, size) if min(size) >= 2 * min(s.get_size()) else pygame.transform.smoothscale(s, size)
    return s


def dashed_line(surf, color, a, b, dash=5, width=1):
    ax, ay = a
    bx, by = b
    n = max(1, int(math.hypot(bx - ax, by - ay) / dash))
    for i in range(0, n, 2):
        p = (ax + (bx - ax) * i / n, ay + (by - ay) * i / n)
        q = (ax + (bx - ax) * min(n, i + 1) / n, ay + (by - ay) * min(n, i + 1) / n)
        pygame.draw.line(surf, color, p, q, width)


def dashed_rect(surf, color, r, dash=4, width=1):
    r = pygame.Rect(r)
    for a, b in ((r.topleft, r.topright), (r.topright, r.bottomright), (r.bottomright, r.bottomleft),
                 (r.bottomleft, r.topleft)):
        dashed_line(surf, color, a, b, dash, width)


class TexCache:
    """Equations rendered once with matplotlib's mathtext."""

    def __init__(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        self._figure = Figure
        self.cache = {}

    def get(self, tex, size=13, color=FG):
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
    def __init__(self, az, el, dist):
        self.az, self.el, self.dist = az, el, dist

    def cam(self, fov=38.0):
        return L.orbit_camera(self.az, self.el, self.dist, fov)

    def key(self):
        return (round(self.az, 2), round(self.el, 2), round(self.dist, 3))

    def drag(self, dx, dy):
        self.az = (self.az - dx * 0.5) % 360
        self.el = max(-85, min(85, self.el + dy * 0.5))


# ---------------------------------------------------------------- the app

class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption('Tutorial 10 — Coordinate-Based Networks')
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.font = pygame.font.SysFont(MONO, 14)
        self.bold = pygame.font.SysFont(MONO, 14, bold=True)
        self.small = pygame.font.SysFont(MONO, 12)
        self.tiny = pygame.font.SysFont(MONO, 10)
        self.big = pygame.font.SysFont(MONO, 17, bold=True)
        self.huge = pygame.font.SysFont(MONO, 24, bold=True)
        self.tex = TexCache()
        self.clock = pygame.time.Clock()
        self.tab = args.tab
        self.level = L.LEVEL
        self.sigma_max = L.SIGMA_MAX
        self.shades = {}
        self.hit = {}
        self.drag = None
        self.mouse = (0, 0)
        self.msg, self.msg_col = '', MUTED
        self.particles = []
        self.banner = None

        # tab 1
        self.z0 = 0.05
        self.probe = np.array([0.5, 0.42])
        self.ray1 = None                        # dict(o, d, steps, shown)
        self.orbit1 = Orbit(35, 24, 2.9)
        self.slice_img = None
        self.slice_key = None
        self.run1 = False

        # tab 2
        self.cam2 = Orbit(28, 20, 2.7)
        self.orbit2 = Orbit(-62, 24, 4.6)
        self.N = 16
        self.mode = 'uniform'
        self.fine = False
        self.jitter = 1
        self.manual = []
        self.pixel = (52.5, 47.5)
        self.rev = 0
        self.play = False
        self.play_t = 0.0
        self.img_yours = self.img_ref = None
        self.yours_key = self.ref_key = None
        self.bd = None
        self.bd_key = None

        # tab 3
        self.views = L.train_views()
        self.held = L.held_view()
        self.mystery_imgs = L.load_mystery()
        self.mystery_P = L.released_mystery()
        self.orbit3 = Orbit(30, 24, 2.7)
        self.targets = {}
        self.learn = {}
        for name in ('menger', 'mystery'):
            if name == 'mystery' and self.mystery_imgs is None:
                continue
            if name == 'menger':
                imgs = self.views.images(L.MENGER)
                held = self.held.images(L.MENGER)[0]
            else:
                imgs, held = self.mystery_imgs[:3], self.mystery_imgs[3]
            self.targets[name] = dict(imgs=imgs, held=held,
                                      t=torch.tensor(imgs.reshape(-1, 3)),
                                      ht=torch.tensor(held.reshape(-1, 3)))
            self.learn[name] = dict(P=L.FULL.copy(), clicks=[], trainer=None, vtrainer=None, vox=None,
                                    done=False, show_vox=False)
        self.target = 'menger'
        self.hints = False
        self.fc = None
        self.fc_key = None
        self.model_img = None
        self.model_key = None
        self.hover_x = None
        self.new_pattern()

        self.intro_img = None
        self.say(self.tab_hint())

    # ------------------------------------------------------------ small helpers

    def say(self, msg, col=MUTED):
        self.msg, self.msg_col = msg, col

    def tab_hint(self):
        return {0: 'Press 1 (or click a tab) to start.',
                1: 'Click in the slice to query f(x). Right-drag in the slice to cast a ray, then → to step.',
                2: 'Click a pixel to cast its ray. → reveals one quantity at a time: work it out first, then press.',
                3: 'Click cells to flip them until your renders match the photos. H shows what each flip would do.',
                4: 'How each tab maps onto NeRF.'}[self.tab]

    def shade(self, orbit, rect, fast=False):
        w, h = (rect.w // 2, rect.h // 2) if fast else (rect.w, rect.h)
        key = (orbit.key(), w, h, self.level)
        k = (id(orbit), fast)
        if self.shades.get(k, (None,))[0] != key:
            cam = orbit.cam()
            img, depth = L.shade(cam, w, h, self.level)
            self.shades[k] = (key, np_surface(img, rect.size), depth, cam, w, h)
        return self.shades[k][1:]

    def view_shade(self, orbit, rect):
        dragging = self.drag is not None and self.drag.get('orbit') is orbit
        full = self.shades.get((id(orbit), False))
        if dragging and (full is None or full[0][0] != orbit.key()):
            return self.shade(orbit, rect, fast=True)
        return self.shade(orbit, rect)

    @staticmethod
    def project(cam, w, h, rect, X):
        u, v, z = cam.project(X, w, h)
        return rect.x + u * rect.w / w, rect.y + v * rect.h / h, z, u, v

    @staticmethod
    def visible(depth, u, v, z, eps=0.01):
        h, w = depth.shape
        iu, iv = int(np.clip(u, 0, w - 1)), int(np.clip(v, 0, h - 1))
        return z <= depth[iv, iu] + eps

    def panel(self, rect, title=None):
        pygame.draw.rect(self.screen, PANE_BG, rect)
        pygame.draw.rect(self.screen, LINE, rect, 1)
        if title:
            self.screen.blit(self.small.render(title, True, MUTED), (rect.x + 6, rect.y + 4))

    def text(self, s, x, y, font=None, col=FG):
        t = (font or self.small).render(s, True, col)
        self.screen.blit(t, (x, y))
        return t.get_width()

    def wrap(self, text, width, font=None):
        font = font or self.small
        lines, cur = [], ''
        for w in text.split(' '):
            nxt = f'{cur} {w}'.strip()
            if cur and font.size(nxt)[0] > width:
                lines.append(cur)
                cur = w
            else:
                cur = nxt
        return lines + [cur]

    def eq(self, tex, x, y, size=13, col=FG):
        s = self.tex.get(tex, size, col)
        self.screen.blit(s, (x, y))
        return s.get_height()

    def button(self, label, action, x, y, on=None, ready=True):
        t = self.small.render(label, True, WHITE if (on is None and ready) or on else FG if ready else FAINT)
        r = pygame.Rect(x, y, t.get_width() + 16, 24)
        if on is None:
            pygame.draw.rect(self.screen, ACCENT if ready else TRACK, r, border_radius=6)
        else:
            pygame.draw.rect(self.screen, ACCENT if on else WHITE, r, border_radius=6)
            if not on:
                pygame.draw.rect(self.screen, LINE, r, 1, border_radius=6)
        self.screen.blit(t, (r.x + 8, r.y + 5))
        if ready:
            self.hit['buttons'].append((r, action))
        return r.right + 6

    def slider(self, name, label, value_text, u, x, y, w=150, lw=46):
        scr = self.screen
        scr.blit(self.small.render(label, True, FG), (x, y))
        tx = x + lw
        pygame.draw.rect(scr, TRACK, (tx, y + 6, w, 4), border_radius=2)
        kx = tx + int(max(0, min(1, u)) * w)
        pygame.draw.rect(scr, ACCENT, (tx, y + 6, kx - tx, 4), border_radius=2)
        pygame.draw.circle(scr, ACCENT, (kx, y + 8), 7)
        scr.blit(self.small.render(value_text, True, FG), (tx + w + 10, y))
        self.hit['sliders'].append((pygame.Rect(tx - 8, y - 4, w + 16, 22), name, tx, w))

    def set_slider(self, name, u):
        u = max(0.0, min(1.0, u))
        if name == 'z0':
            self.z0 = round(u, 3)
            if self.ray1 is not None:
                self.ray1 = None
        elif name == 'N':
            n = int(round(2 * 64 ** u))
            if n != self.N:
                self.N = n
                self.samples_changed()
        elif name == 'sigma':
            s = float(2 * 200 ** u)
            s = round(s, 1) if s < 20 else float(round(s))
            if s != self.sigma_max:
                self.sigma_max = s
                self.samples_changed()

    # ------------------------------------------------------------ particles

    def celebrate(self, text, area):
        self.banner = dict(text=text, t0=time.time(), area=area)
        rng = np.random.default_rng()
        for _ in range(110):
            life = rng.uniform(1.6, 2.6)
            self.particles.append(dict(x=area.centerx + rng.normal(0, 80), y=area.y + area.h * 0.6,
                                       vx=rng.normal(0, 170), vy=-rng.uniform(280, 560), life=life,
                                       col=CONFETTI[rng.integers(len(CONFETTI))], w=rng.uniform(4, 7),
                                       h=rng.uniform(8, 12), spin=rng.uniform(-9, 9), a=rng.uniform(0, 6.3)))

    def update_particles(self, dt):
        alive = []
        for p in self.particles:
            p['life'] -= dt
            if p['life'] <= 0:
                continue
            p['x'] += p['vx'] * dt
            p['y'] += p['vy'] * dt
            p['vy'] += 650 * dt
            p['vx'] *= 1 - 1.2 * dt
            p['a'] += p['spin'] * dt
            alive.append(p)
        self.particles = alive

    def draw_particles(self):
        for p in self.particles:
            c, s_ = math.cos(p['a']), math.sin(p['a'])
            w, h = p['w'] / 2, p['h'] / 2 * abs(math.cos(p['a'] * 0.7))
            pts = [(p['x'] + dx * c - dy * s_, p['y'] + dx * s_ + dy * c) for dx, dy in ((-w, -h), (w, -h), (w, h), (-w, h))]
            pygame.draw.polygon(self.screen, p['col'], pts)
        b = self.banner
        if b:
            if time.time() - b['t0'] > 5:
                self.banner = None
                return
            t = self.bold.render(b['text'], True, WHITE)
            r = pygame.Rect(0, 0, t.get_width() + 28, 34)
            r.midbottom = (b['area'].centerx, b['area'].bottom - 10)
            pygame.draw.rect(self.screen, SOLID, r, border_radius=8)
            self.screen.blit(t, (r.x + 14, r.y + 9))

    # ------------------------------------------------------------ title bar and tabs

    def draw_title(self):
        names = {0: 'Intro', 1: 'SDF', 2: 'Volume rendering', 3: 'Learning', 4: 'Summary'}
        t = self.big.render(f'Coordinate-based networks · {names[self.tab]}', True, FG)
        self.screen.blit(t, (12, 11))
        x = SB.x - 250
        for k, lab in ((0, '0 Intro'), (1, '1 SDF'), (2, '2 Render'), (3, '3 Learn'), (4, '4 Summary')):
            s = self.small.render(lab, True, WHITE if k == self.tab else FG)
            r = pygame.Rect(x, 9, s.get_width() + 16, 26)
            pygame.draw.rect(self.screen, ACCENT if k == self.tab else WHITE, r, border_radius=6)
            if k != self.tab:
                pygame.draw.rect(self.screen, LINE, r, 1, border_radius=6)
            self.screen.blit(s, (r.x + 8, r.y + 6))
            self.hit['tabs'].append((r, k))
            x = r.right + 6

    def draw_status(self):
        pygame.draw.rect(self.screen, PANE_BG, STATUS)
        pygame.draw.rect(self.screen, LINE, STATUS, 1)
        msg = self.msg
        while self.small.size(msg)[0] > STATUS.w - 16 and len(msg) > 8:
            msg = msg[:-2].rstrip() + '…'
        self.text(msg, STATUS.x + 8, STATUS.y + 6, col=self.msg_col)

    def sidebar_title(self, title, y):
        self.text(title, SB.x + 12, y, self.bold)
        pygame.draw.line(self.screen, LINE, (SB.x + 12, y + 20), (SB.right - 12, y + 20))
        return y + 26

    # ------------------------------------------------------------ tab 0 / 4

    def draw_intro(self):
        if self.intro_img is None:
            img, _ = L.shade(L.orbit_camera(28, 22, dist=2.5), 360, 360, 2)
            self.intro_img = np_surface(img)
        self.panel(MAIN)
        self.screen.blit(self.intro_img, (MAIN.x + 20, MAIN.y + 60))
        self.text('A Menger sponge, as a function of a 3D point', MAIN.x + 20, MAIN.y + 24, self.big)
        x0, y = MAIN.x + 400, MAIN.y + 70
        self.text('You will learn', x0, y, self.bold)
        y += 28
        for i, o in enumerate(OBJECTIVES):
            self.text(f'{i + 1}.', x0, y, self.bold, ACCENT)
            for line in self.wrap(o, 410, self.font):
                self.text(line, x0 + 26, y, self.font)
                y += 19
            y += 10
        self.button('Start  ▸', lambda: self.select_tab(1), x0, y + 10)
        self.panel(SB)
        y = self.sidebar_title('The sponge', SB.y + 10)
        y += 4
        for tex in (r'$d_k(x) = \lfloor 3^k x \rfloor \ \mathrm{mod}\ 3$',
                    r'$o(x) = \prod_{k=1}^{L} P[d_k(x)]$',
                    r'$\sigma(x) = \sigma_{\max}\, o(x)$'):
            y += self.eq(tex, SB.x + 16, y, 14) + 10
        for line in self.wrap('Split the cube into 3 × 3 × 3 cells. A cell is empty when two of its three '
                              'digits are 1 (the six face centres and the body centre), full otherwise: '
                              '20 of 27. Do the same inside every full cell, again and again. Level 2 has '
                              '400 small cubes, level 3 has 8 000.', 336):
            self.text(line, SB.x + 14, y)
            y += 17

    def draw_summary(self):
        self.panel(MAIN)
        self.text('What each tab was, in NeRF', MAIN.x + 20, MAIN.y + 20, self.big)
        y = MAIN.y + 64
        for a, b in SUMMARY:
            self.text(a, MAIN.x + 24, y, self.bold, ACCENT)
            for line in self.wrap(b, 470, self.font):
                self.text(line, MAIN.x + 360, y, self.font)
                y += 19
            y += 14
        self.panel(SB)
        y = self.sidebar_title('NeRF in one line each', SB.y + 10) + 6
        for tex in (r'$F_\theta(\gamma(x), \gamma(d)) \rightarrow (\sigma, c)$',
                    r'$C(r) = \sum_i T_i\,(1 - e^{-\sigma_i \delta_i})\, c_i$',
                    r'$T_i = \exp(-\sum_{j<i} \sigma_j \delta_j)$',
                    r'$\mathcal{L} = \sum_r \Vert \hat C(r) - C(r) \Vert^2$'):
            y += self.eq(tex, SB.x + 16, y, 14) + 14
        for line in self.wrap('What NeRF adds to what you did: an MLP instead of a lookup table, '
                              'Fourier features instead of base-3 digits, the view direction d for '
                              'shiny surfaces, and a coarse and a fine network.', 336):
            self.text(line, SB.x + 14, y)
            y += 17

    # ------------------------------------------------------------ tab 1: SDF

    def w2s(self, x, y):
        s = SLICE.w / (EXT1 - EXT0)
        return SLICE.x + (x - EXT0) * s, SLICE.bottom - (y - EXT0) * s

    def s2w(self, px, py):
        s = SLICE.w / (EXT1 - EXT0)
        return EXT0 + (px - SLICE.x) / s, EXT0 + (SLICE.bottom - py) / s

    def sdf(self, pts):
        return L.menger_sdf(torch.tensor(np.asarray(pts, float), dtype=torch.float32), self.level).numpy().astype(float)

    def slice_surface(self):
        key = (self.z0, self.level)
        if self.slice_key != key:
            n = SLICE.w // 2
            g = EXT0 + (np.arange(n) + 0.5) / n * (EXT1 - EXT0)
            X, Y = np.meshgrid(g, g[::-1])
            f = self.sdf(np.stack([X, Y, np.full_like(X, self.z0)], -1))
            inside = f < 0
            base = np.where(inside[..., None], np.array(COL_IN) / 255, np.array(COL_OUT) / 255)
            k = 0.18 + 0.62 * np.clip(np.abs(f) / 0.3, 0, 1) ** 0.6
            img = 1 - (1 - base) * k[..., None]
            img *= (0.90 + 0.10 * np.cos(2 * np.pi * f / 0.025))[..., None]
            img[np.abs(f) < 0.0025] = 0.1
            self.slice_img = np_surface(img, SLICE.size)
            self.slice_key = key
        return self.slice_img

    def probe3(self):
        return np.array([self.probe[0], self.probe[1], self.z0])

    def cast1(self, a, b):
        o = np.array([a[0], a[1], self.z0])
        d = np.array([b[0] - a[0], b[1] - a[1], 0.0])
        if np.linalg.norm(d) < 1e-3:
            return
        d /= np.linalg.norm(d)
        f0 = float(self.sdf(o[None])[0])
        steps = [dict(t=0.0, p=o.copy(), f=f0)]
        status = 'inside' if f0 < 0 else None
        while status is None:
            s = steps[-1]
            if s['f'] < 1e-3:
                status = 'hit'
                break
            if len(steps) > 120 or s['t'] > 3:
                status = 'miss'
                break
            t = s['t'] + s['f']
            p = o + t * d
            steps.append(dict(t=t, p=p, f=float(self.sdf(p[None])[0])))
        self.ray1 = dict(o=o, d=d, steps=steps, shown=1, status=status)
        if status == 'inside':
            self.say('This ray starts inside the sponge (f < 0): sphere tracing needs a start outside.', AMBER)
        else:
            self.say('→ takes one step of t ← t + f(o + t d); Space runs to the end.', MUTED)

    def step1(self, n=1):
        r = self.ray1
        if r is None:
            return
        r['shown'] = min(len(r['steps']), r['shown'] + n)
        if r['shown'] == len(r['steps']):
            k = len(r['steps']) - 1
            if r['status'] == 'hit':
                self.say(f'Hit the surface after {k} steps at t = {r["steps"][-1]["t"]:.3f} '
                         f'(f = {r["steps"][-1]["f"]:.1e} < ε).', GOOD)
            elif r['status'] == 'miss':
                self.say(f'Left the scene after {k} steps without hitting anything.', MUTED)

    def draw_tab1(self):
        scr = self.screen
        scr.blit(self.slice_surface(), SLICE.topleft)
        pygame.draw.rect(scr, LINE, SLICE, 1)
        a, b = self.w2s(0, 0), self.w2s(1, 1)
        pygame.draw.rect(scr, FG, pygame.Rect(a[0], b[1], b[0] - a[0], a[1] - b[1]), 1)
        self.text(f'slice z = {self.z0:.3f}  (wheel)   red: inside f < 0 · green: outside f > 0 · black: f = 0',
                  SLICE.x + 6, SLICE.y + 4, self.tiny, FG)
        clip = scr.get_clip()
        scr.set_clip(SLICE)
        # probe
        p3 = self.probe3()
        f = float(self.sdf(p3[None])[0])
        cx, cy = self.w2s(*self.probe)
        rad = abs(f) * SLICE.w / (EXT1 - EXT0)
        if rad > 1:
            pygame.draw.circle(scr, FG, (cx, cy), rad, 2)
        pygame.draw.circle(scr, WHITE, (cx, cy), 5)
        pygame.draw.circle(scr, FG, (cx, cy), 5, 2)
        # ray
        r = self.ray1
        if r is not None:
            st = r['steps'][:r['shown']]
            o = r['o']
            for s in st:
                x, y = self.w2s(s['p'][0], s['p'][1])
                rr = abs(s['f']) * SLICE.w / (EXT1 - EXT0)
                if rr > 1:
                    pygame.draw.circle(scr, COL_RAY, (x, y), rr, 1)
            end = r['o'] + r['d'] * (st[-1]['t'] if st else 0)
            far = r['o'] + r['d'] * 3
            dashed_line(scr, COL_RAY, self.w2s(*end[:2]), self.w2s(*far[:2]), 6, 1)
            pygame.draw.line(scr, COL_RAY, self.w2s(*o[:2]), self.w2s(*end[:2]), 3)
            for i, s in enumerate(st):
                x, y = self.w2s(s['p'][0], s['p'][1])
                pygame.draw.circle(scr, COL_RAY, (x, y), 4)
            if self.drag and self.drag.get('kind') == 'ray1':
                pass
        if self.drag and self.drag.get('kind') == 'ray1':
            a = self.w2s(*self.drag['a'])
            pygame.draw.line(scr, COL_RAY, a, self.mouse, 2)
        scr.set_clip(clip)

        # 3D view
        surf, depth, cam, w, h = self.view_shade(self.orbit1, V3D1)
        scr.blit(surf, V3D1.topleft)
        pygame.draw.rect(scr, LINE, V3D1, 1)
        scr.set_clip(V3D1)
        corners = np.array([[EXT0, EXT0, self.z0], [EXT1, EXT0, self.z0], [EXT1, EXT1, self.z0], [EXT0, EXT1, self.z0]])
        pts = [self.project(cam, w, h, V3D1, c)[:2] for c in corners]
        for i in range(4):
            dashed_line(scr, FG, pts[i], pts[(i + 1) % 4], 5, 1)
        px, py, z, u, v = self.project(cam, w, h, V3D1, p3)
        rr = abs(f) * cam.focal(w) / max(z, 1e-3) * V3D1.w / w
        vis = self.visible(depth, u, v, z)
        if rr > 1:
            pygame.draw.circle(scr, FG, (px, py), rr, 1)
        pygame.draw.circle(scr, FG if vis else FAINT, (px, py), 4)
        if r is not None:
            st = r['steps'][:r['shown']]
            end = r['o'] + r['d'] * (st[-1]['t'] if st else 0)
            a3 = self.project(cam, w, h, V3D1, r['o'])
            b3 = self.project(cam, w, h, V3D1, end)
            pygame.draw.line(scr, COL_RAY, a3[:2], b3[:2], 2)
            for s in st:
                q = self.project(cam, w, h, V3D1, s['p'])
                pygame.draw.circle(scr, COL_RAY, q[:2], 3)
        scr.set_clip(clip)
        self.text('drag: orbit · wheel: zoom', V3D1.x + 6, V3D1.y + 4, self.tiny, FG)

        # controls
        self.panel(CTRL1)
        self.slider('z0', 'slice', f'z = {self.z0:.3f}', self.z0, CTRL1.x + 10, CTRL1.y + 12, w=200)
        x = self.text('level', CTRL1.x + 10, CTRL1.y + 44)
        x = CTRL1.x + 56
        x = self.button('2', lambda: self.set_level(2), x, CTRL1.y + 40, on=self.level == 2)
        x = self.button('3', lambda: self.set_level(3), x, CTRL1.y + 40, on=self.level == 3)
        x = self.button('Clear ray', self.clear_ray1, x + 20, CTRL1.y + 40, ready=self.ray1 is not None)
        lines = [f'x = {f3(p3, 3)}', f'f(x) = {f:+.4f}   o(x) = {int(f < 0)}   '
                 f'{"inside" if f < 0 else "outside"}, {abs(f):.4f} from the surface']
        self.text(lines[0], CTRL1.x + 10, CTRL1.y + 72)
        self.text(lines[1], CTRL1.x + 10, CTRL1.y + 86, self.tiny)

        # strip: f along the ray
        self.draw_strip1()
        self.draw_sidebar1(p3, f)

    def draw_strip1(self):
        scr = self.screen
        self.panel(STRIP1, 'f(o + t d) along the ray, and the steps of sphere tracing')
        r = self.ray1
        if r is None:
            self.text('Right-drag in the slice to cast a ray.', STRIP1.x + 12, STRIP1.y + 60, col=FAINT)
            return
        t_end = min(3.0, max(0.3, r['steps'][-1]['t'] * 1.15 + 0.05))
        ts = np.linspace(0, t_end, 500)
        fs = self.sdf(r['o'][None] + ts[:, None] * r['d'][None])
        x0, x1 = STRIP1.x + 50, STRIP1.right - 16
        y0, y1 = STRIP1.y + 24, STRIP1.bottom - 20
        fmax = max(0.05, float(np.abs(fs).max()))
        lo = min(0.0, float(fs.min()))
        X = lambda t: x0 + t / t_end * (x1 - x0)
        Y = lambda v: y1 - (v - lo) / (fmax - lo) * (y1 - y0)
        pygame.draw.line(scr, FG, (x0, Y(0)), (x1, Y(0)), 1)
        self.text('0', x0 - 14, Y(0) - 6, self.tiny, MUTED)
        self.text(f'{fmax:.2f}', x0 - 40, y0 - 4, self.tiny, MUTED)
        pts = [(X(t), Y(v)) for t, v in zip(ts, fs)]
        pygame.draw.lines(scr, FG, False, pts, 2)
        st = r['steps'][:r['shown']]
        for i, s in enumerate(st):
            if s['t'] > t_end:
                break
            a = (X(s['t']), Y(s['f']))
            pygame.draw.line(scr, lighter(COL_RAY, 0.3), (a[0], Y(0)), a, 1)
            if i + 1 < len(r['steps']) and i + 1 < r['shown']:
                nt = r['steps'][i + 1]['t']
                pygame.draw.line(scr, COL_RAY, a, (X(nt), Y(0)), 2)
            pygame.draw.circle(scr, COL_RAY, a, 4)
        for k in range(0, 6):
            t = t_end * k / 6
            self.text(f'{t:.2f}', X(t) - 12, y1 + 4, self.tiny, MUTED)
        self.text('t', x1 + 4, y1 - 10, self.tiny, MUTED)

    def draw_sidebar1(self, p3, f):
        self.panel(SB)
        x0 = SB.x + 14
        y = self.sidebar_title('Querying a coordinate network', SB.y + 10)
        y += self.eq(r'$f_\theta : \mathbb{R}^3 \rightarrow \mathbb{R}$   (DeepSDF; ours is exact)', x0, y, 12) + 6
        y += self.eq(r'surface $= \{\, x : f(x) = 0 \,\}$', x0, y, 12) + 6
        y += self.eq(r'$o(x) = \mathbb{1}[\,f(x) < 0\,]$   (occupancy, ONet)', x0, y, 12) + 8
        self.text(f'x    = {f3(p3, 3)}', x0, y)
        self.text(f'f(x) = {f:+.4f}', x0, y + 17, self.bold, COL_IN if f < 0 else COL_OUT)
        self.text(f'o(x) = {int(f < 0)}', x0 + 190, y + 17, self.bold)
        y += 44
        for line in self.wrap('The circle around the probe has radius |f(x)|: nothing of the surface is '
                              'inside it, and it touches the nearest surface.', 336):
            self.text(line, x0, y, col=MUTED)
            y += 16
        y = self.sidebar_title('Sphere tracing (DVR, slide 170)', y + 10)
        y += self.eq(r'$t_{k+1} = t_k + f(o + t_k\, d)$', x0, y, 13) + 4
        y += self.eq(r'stop when $f < \varepsilon = 10^{-3}$', x0, y, 12) + 10
        r = self.ray1
        if r is None:
            self.text('Right-drag in the slice to cast a ray.', x0, y, col=FAINT)
            y += 18
        else:
            st = r['steps']
            k = r['shown'] - 1
            s = st[k]
            self.text(f'o = {f3(r["o"], 3)}', x0, y)
            self.text(f'd = {f3(r["d"], 3)}', x0, y + 16)
            y += 38
            rows = range(max(0, k - 5), k + 1)
            for i in rows:
                si = st[i]
                bg = HILITE if i == k else None
                if bg:
                    pygame.draw.rect(self.screen, bg, (x0 - 4, y - 2, 338, 18))
                if i + 1 < len(st) and i + 1 <= r['shown'] - 1 or (i == k and i + 1 < len(st)):
                    nxt = si['t'] + si['f']
                    s_ = f't{sub(i + 1)} = t{sub(i)} + f = {si["t"]:.3f} + {si["f"]:.3f} = {nxt:.3f}'
                else:
                    s_ = f't{sub(i)} = {si["t"]:.3f},  f = {si["f"]:.2e}'
                self.text(s_, x0, y)
                y += 18
            done = r['shown'] == len(st)
            if done:
                msg = {'hit': f'hit after {len(st) - 1} steps', 'miss': f'missed after {len(st) - 1} steps',
                       'inside': 'starts inside: f < 0'}[r['status']]
                self.text(msg, x0, y + 4, self.bold, GOOD if r['status'] == 'hit' else AMBER)
            y += 26
        y += 6
        for line in self.wrap('Try a ray that grazes a tunnel wall: f stays small, so the steps stay small.', 336):
            self.text(line, x0, y, col=MUTED)
            y += 16
        y = SB.bottom - 66
        for line in ('click / drag: query · right-drag: cast a ray', '→ step · Space run · Backspace clear',
                     'wheel on the slice: move z · L: level 2 / 3'):
            self.text(line, x0, y, self.tiny, MUTED)
            y += 15

    def clear_ray1(self):
        self.ray1 = None

    def set_level(self, lv):
        if lv != self.level:
            self.level = lv
            self.ray1 = None
            self.samples_changed()
            self.say(f'Level {lv}: {20 ** lv:,} small cubes, the smallest holes are 1/{3 ** lv} of the side.')

    # ------------------------------------------------------------ tab 2: volume rendering

    def cam2_obj(self):
        return self.cam2.cam()

    def ray2(self):
        cam = self.cam2_obj()
        o, d = cam.ray(self.pixel[0], self.pixel[1], IMG_RES)
        tn, tf, hit = L.box_intersect(o[None], d[None])
        return o, d, float(tn[0]), float(tf[0]), bool(hit[0])

    def samples_changed(self, keep_rev=True):
        self.bd_key = None
        self.rev_full = keep_rev

    def sample_ts(self, tn, tf):
        rng = np.random.default_rng(self.jitter)
        if self.mode == 'manual':
            return np.array(sorted(self.manual)), None
        if self.mode == 'uniform':
            ts = L.uniform_ts(tn, tf, self.N)
        else:
            ts = L.stratified_ts(tn, tf, self.N, rng)
        coarse = ts
        if self.fine:
            o, d, _, _, _ = self.ray2()
            bd = L.ray_breakdown(o, d, ts, tf, levels=self.level, sigma_max=self.sigma_max)
            ts = L.fine_ts(ts, bd['w'], tf, self.N, rng if self.mode == 'stratified' else None)
        return ts, coarse

    def breakdown(self):
        o, d, tn, tf, hit = self.ray2()
        key = (self.cam2.key(), self.pixel, self.N, self.mode, self.fine, self.jitter, tuple(self.manual),
               self.level, self.sigma_max)
        if self.bd_key != key:
            if not hit:
                self.bd = None
            else:
                ts, coarse = self.sample_ts(tn, tf)
                bd = L.ray_breakdown(o, d, ts, tf, levels=self.level, sigma_max=self.sigma_max)
                bd.update(o=o, d=d, tn=tn, tf=tf, coarse=coarse)
                prof = L.sigma_profile(o, d, tn, tf, levels=self.level, sigma_max=self.sigma_max)
                bd['prof'] = prof
                self.bd = bd
            if getattr(self, 'rev_full', False):
                self.rev = self.rev_max()
            else:
                self.rev = min(self.rev, self.rev_max())
            self.rev_full = False
            self.bd_key = key
        return self.bd

    def rev_max(self):
        return 5 * len(self.bd['t']) + 1 if self.bd is not None else 0

    def revealed(self, i, q):
        return 5 * i + q < self.rev

    def images2(self):
        cam = self.cam2_obj()
        kind = 'stratified' if self.mode == 'stratified' else 'uniform'
        ky = (self.cam2.key(), self.N, kind, self.fine, self.jitter, self.level, self.sigma_max)
        if self.yours_key != ky:
            gen = torch.Generator().manual_seed(self.jitter)
            self.img_yours = L.render_image(cam, IMG_RES, n=self.N, levels=self.level, sigma_max=self.sigma_max,
                                            mode=kind, fine=self.N if self.fine else 0, gen=gen)
            self.yours_surf = np_surface(self.img_yours, CAMIMG.size)
            self.yours_key = ky
        kr = (self.cam2.key(), self.level, self.sigma_max)
        dragging = self.drag is not None and self.drag.get('kind') in ('cam2', 'slider')
        if self.ref_key != kr and not dragging:
            self.img_ref = L.render_image(cam, IMG_RES, n=REF_SAMPLES, levels=self.level, sigma_max=self.sigma_max)
            self.ref_surf = np_surface(self.img_ref, THUMB_REF.size)
            self.ref_key = kr
            self.diff_key = None
        if self.img_ref is not None and self.ref_key == kr and getattr(self, 'diff_key', None) != (ky, kr):
            dif = np.abs(self.img_yours - self.img_ref)
            self.diff_surf = np_surface(np.clip(dif * 4, 0, 1), THUMB_DIFF.size)
            mse = float(np.mean((self.img_yours - self.img_ref) ** 2))
            self.psnr = 99.0 if mse < 1e-10 else -10 * math.log10(mse)
            self.diff_key = (ky, kr)

    def draw_tab2(self):
        scr = self.screen
        bd = self.breakdown()
        self.images2()
        # camera image
        scr.blit(self.yours_surf, CAMIMG.topleft)
        pygame.draw.rect(scr, LINE, CAMIMG, 1)
        s = CAMIMG.w / IMG_RES
        px, py = CAMIMG.x + self.pixel[0] * s, CAMIMG.y + self.pixel[1] * s
        pr = pygame.Rect(0, 0, s + 4, s + 4)
        pr.center = (px, py)
        pygame.draw.rect(scr, WHITE, pr, 3)
        pygame.draw.rect(scr, COL_RAY, pr, 2)
        lab = {'manual': f'uniform N = {self.N} (Manual is for one ray)', 'uniform': f'uniform N = {self.N}',
               'stratified': f'stratified N = {self.N}'}[self.mode] + (' + fine pass' if self.fine else '')
        self.text(f'camera image, {lab}', CAMIMG.x + 4, CAMIMG.bottom - 15, self.tiny, FG)
        self.text('click: ray · drag: move camera', CAMIMG.x + 4, CAMIMG.y + 3, self.tiny, FG)
        # thumbnails
        self.text('reference', THUMB_REF.x, THUMB_REF.y - 15, self.tiny, MUTED)
        if self.img_ref is not None and self.ref_key == (self.cam2.key(), self.level, self.sigma_max):
            scr.blit(self.ref_surf, THUMB_REF.topleft)
            self.text(f'{REF_SAMPLES} samples', THUMB_REF.x, THUMB_REF.bottom + 2, self.tiny, MUTED)
            self.text('|yours − ref| ×4', THUMB_DIFF.x - 8, THUMB_DIFF.y - 15, self.tiny, MUTED)
            if getattr(self, 'diff_surf', None) is not None:
                scr.blit(self.diff_surf, THUMB_DIFF.topleft)
                self.text(f'PSNR {self.psnr:.1f} dB', THUMB_DIFF.x - 4, THUMB_DIFF.bottom + 2, self.tiny, FG)
        else:
            pygame.draw.rect(scr, TRACK, THUMB_REF)
        pygame.draw.rect(scr, LINE, THUMB_REF, 1)
        pygame.draw.rect(scr, LINE, THUMB_DIFF, 1)
        if self.img_ref is not None:
            iy, ix = int(self.pixel[1]), int(self.pixel[0])
            rc = self.img_ref[iy, ix]
            sw = pygame.Rect(THUMB_DIFF.x, THUMB_DIFF.bottom + 22, 34, 34)
            pygame.draw.rect(scr, to_rgb(rc), sw)
            pygame.draw.rect(scr, LINE, sw, 1)
            self.text('ref', sw.right + 4, sw.y + 2, self.tiny, MUTED)
            self.text('pixel', sw.right + 4, sw.y + 14, self.tiny, MUTED)
        self.draw_world(bd)
        self.draw_ctrl2()
        self.draw_strip2(bd)
        self.draw_sidebar2(bd)

    def draw_world(self, bd):
        scr = self.screen
        surf, depth, cam, w, h = self.view_shade(self.orbit2, WORLD)
        scr.blit(surf, WORLD.topleft)
        pygame.draw.rect(scr, LINE, WORLD, 1)
        clip = scr.get_clip()
        scr.set_clip(WORLD)
        vc = self.cam2_obj()
        E = vc.eye
        P = lambda X: self.project(cam, w, h, WORLD, X)
        corners = []
        for (a, b) in ((0, 0), (IMG_RES, 0), (IMG_RES, IMG_RES), (0, IMG_RES)):
            _, dd = vc.ray(a, b, IMG_RES)
            corners.append(E + 0.55 * dd / (dd @ vc.R[2]))
        e2 = P(E)
        cp = [P(c) for c in corners]
        for c in cp:
            pygame.draw.line(scr, FG, e2[:2], c[:2], 1)
        pygame.draw.polygon(scr, FG, [c[:2] for c in cp], 1)
        pygame.draw.circle(scr, FG, e2[:2], 4)
        self.text('camera', e2[0] + 6, e2[1] - 6, self.tiny, FG)
        if bd is not None:
            o, d, tn, tf = bd['o'], bd['d'], bd['tn'], bd['tf']
            ts = np.linspace(0, tf + 0.35, 140)
            prev = None
            for t in ts:
                q = P(o + t * d)
                vis = self.visible(depth, q[3], q[4], q[2])
                if prev is not None:
                    col = COL_RAY if vis else lighter(COL_RAY, 0.55)
                    pygame.draw.line(scr, col, prev[:2], q[:2], 3 if vis else 1)
                prev = q
            cur = min(len(bd['t']) - 1, max(0, (self.rev - 1) // 5))
            for i, (t, c) in enumerate(zip(bd['t'], bd['c'])):
                q = P(o + t * d)
                vis = self.visible(depth, q[3], q[4], q[2])
                col = to_rgb(c) if self.revealed(i, 0) else FAINT
                if vis:
                    pygame.draw.circle(scr, col, q[:2], 4)
                    pygame.draw.circle(scr, FG, q[:2], 4, 1)
                else:
                    pygame.draw.circle(scr, col, q[:2], 3, 1)
                if i == cur and self.rev > 0:
                    pygame.draw.circle(scr, FG, q[:2], 8, 2)
        scr.set_clip(clip)
        self.text('3D view · drag: orbit · wheel: zoom · hollow dots: hidden behind the surface',
                  WORLD.x + 6, WORLD.y + 4, self.tiny, FG)

    def draw_ctrl2(self):
        r = CTRL2
        self.panel(r)
        y = r.y + 8
        x = self.text('view', r.x + 8, y + 5) + r.x + 14
        here = lambda v: (round(self.cam2.az, 2), round(self.cam2.el, 2)) == tuple(round(a, 2) for a in L.VIEWS[v])
        x = self.button('Front F', lambda: self.set_view('Front'), x, y, on=here('Front'))
        x = self.button('Corner K', lambda: self.set_view('Corner'), x, y, on=here('Corner'))
        x = self.text('level', x + 14, y + 5) + x + 20
        x = self.button('2', lambda: self.set_level(2), x, y, on=self.level == 2)
        x = self.button('3', lambda: self.set_level(3), x, y, on=self.level == 3)
        y += 32
        x = self.text('samples', r.x + 8, y + 5) + r.x + 14
        x = self.button('Manual', lambda: self.set_mode('manual'), x, y, on=self.mode == 'manual')
        x = self.button('Uniform', lambda: self.set_mode('uniform'), x, y, on=self.mode == 'uniform')
        x = self.button('Stratified', lambda: self.set_mode('stratified'), x, y, on=self.mode == 'stratified')
        x = self.button('Fine G', self.toggle_fine, x, y, on=self.fine)
        y += 34
        self.slider('N', 'N', f'{self.N}', math.log(self.N / 2) / math.log(64), r.x + 8, y, w=90, lw=18)
        self.slider('sigma', 'σmax', f'{self.sigma_max:g}', math.log(self.sigma_max / 2) / math.log(200),
                    r.x + 176, y, w=110, lw=40)

    def set_view(self, name):
        self.cam2.az, self.cam2.el = L.VIEWS[name]
        self.cam2.dist = 2.7
        self.manual = []
        self.samples_changed(keep_rev=True)
        self.say(f'{name} view. ' + ('Looking down the tunnels: the light gets through.' if name == 'Front'
                                     else 'Along the diagonal: no tunnel lines up with your eye.'))

    def set_mode(self, m):
        self.mode = m
        self.samples_changed()
        if m == 'manual':
            self.say('Click on the ray strip to place samples; right-click removes one. '
                     'Can you see the thin walls with as few samples as possible?')
        elif m == 'stratified':
            self.say('Stratified: one random sample in each of the N bins (J: new jitter). Stripes become noise.')
        else:
            self.say('Uniform: N evenly spaced samples. Try level 3 with N = 16.')

    def toggle_fine(self):
        self.fine = not self.fine
        self.samples_changed()
        if self.fine:
            self.say('Fine pass: N more samples drawn where the coarse weights w are large (slide 188).')

    def strip2_geom(self, bd):
        span = bd['tf'] - bd['tn']
        t0, t1 = bd['tn'] - 0.04 * span, bd['tf'] + 0.04 * span
        x0, x1 = STRIP2.x + 56, STRIP2.right - 150
        return t0, t1, x0, x1

    def draw_strip2(self, bd):
        scr = self.screen
        r = STRIP2
        self.panel(r)
        if bd is None:
            self.text('This ray misses the cube: its pixel is the background colour. Click another pixel.',
                      r.x + 12, r.y + 80, col=MUTED)
            return
        t0, t1, x0, x1 = self.strip2_geom(bd)
        X = lambda t: x0 + (t - t0) / (t1 - t0) * (x1 - x0)
        ya0, ya1 = r.y + 24, r.y + 80          # lane A: sigma
        yb0, yb1 = r.y + 98, r.bottom - 26     # lane B: alpha, T, w
        # legend
        x = r.x + 8
        for lab, col in (('σ(t) along the ray', COL_SIGMA), ('α', COL_ALPHA), ('T', COL_T), ('w = T·α', COL_W)):
            pygame.draw.rect(scr, col, (x, r.y + 7, 10, 10))
            x += 14 + self.text(lab, x + 14, r.y + 5, self.tiny) + 10
        if self.mode == 'manual':
            self.text('click in the strip to add a sample · right-click removes', x + 20, r.y + 5, self.tiny, ACCENT)
        # lane A
        ts, sig = bd['prof']
        smax = max(self.sigma_max, 1e-6)
        poly = [(X(ts[0]), ya1)] + [(X(t), ya1 - s / smax * (ya1 - ya0)) for t, s in zip(ts, sig)] + [(X(ts[-1]), ya1)]
        pygame.draw.polygon(scr, lighter(COL_SIGMA, 0.45), poly)
        pygame.draw.line(scr, LINE, (x0, ya1), (x1, ya1))
        self.text('σ', x0 - 22, ya0 - 2, self.small, MUTED)
        self.text(f'{self.sigma_max:g}', x0 - 46, ya0 + 12, self.tiny, MUTED)
        for tt, name in ((bd['tn'], 't_n'), (bd['tf'], 't_f')):
            dashed_line(scr, MUTED, (X(tt), ya0 - 4), (X(tt), yb1), 4)
            self.text(name, X(tt) - 8, yb1 + 12, self.tiny, MUTED)
        # lane B grid
        for v in (0, 0.5, 1):
            y = yb1 - v * (yb1 - yb0)
            pygame.draw.line(scr, TRACK if v else LINE, (x0, y), (x1, y))
            self.text(f'{v:g}', x0 - 22, y - 6, self.tiny, MUTED)
        n = len(bd['t'])
        cur = min(n - 1, max(0, (self.rev - 1) // 5)) if n else -1
        coarse = set(np.round(bd['coarse'], 9)) if bd['coarse'] is not None and self.fine else None
        Tline = []
        for i in range(n):
            t, dl = bd['t'][i], bd['delta'][i]
            xa, xb = X(t), X(t + dl)
            col = to_rgb(bd['c'][i]) if self.revealed(i, 0) else FAINT
            fine_s = coarse is not None and round(t, 9) not in coarse
            pygame.draw.line(scr, col, (xa, ya0 - 2), (xa, ya1), 1)
            if self.revealed(i, 0):
                pygame.draw.circle(scr, col, (xa, ya1 - bd['sigma'][i] / smax * (ya1 - ya0)), 4)
                pygame.draw.circle(scr, FG, (xa, ya1 - bd['sigma'][i] / smax * (ya1 - ya0)), 4, 1)
            else:
                pygame.draw.circle(scr, FAINT, (xa, ya1), 3)
            if fine_s:
                pygame.draw.line(scr, AMBER, (xa, ya1 + 2), (xa, ya1 + 7), 2)
            if self.revealed(i, 2):
                h = bd['alpha'][i] * (yb1 - yb0)
                rr = pygame.Rect(xa, yb1 - h, max(1, xb - xa), h)
                s = pygame.Surface((max(1, rr.w), max(1, rr.h)), pygame.SRCALPHA)
                s.fill(COL_ALPHA + (70,))
                scr.blit(s, rr.topleft)
                pygame.draw.line(scr, COL_ALPHA, (xa, yb1 - h), (xb, yb1 - h), 1)
            if self.revealed(i, 3):
                Tline.append((xa, yb1 - bd['T'][i] * (yb1 - yb0)))
                Tline.append((xb, yb1 - bd['T'][i] * (yb1 - yb0)))
            if self.revealed(i, 4):
                h = bd['w'][i] * (yb1 - yb0)
                pygame.draw.rect(scr, COL_W, (xa - 2, yb1 - h, 4, h))
            if i == cur and self.rev > 0:
                pygame.draw.rect(scr, FG, (xa - 6, ya0 - 6, 12, yb1 - ya0 + 10), 1, border_radius=3)
        if len(Tline) >= 2:
            pygame.draw.lines(scr, COL_T, False, Tline, 2)
        for k in range(6):
            t = t0 + (t1 - t0) * k / 5
            self.text(f'{t:.2f}', X(t) - 12, yb1 + 2, self.tiny, MUTED)
        self.text('t', x1 + 4, yb1 + 2, self.tiny, MUTED)
        # swatches
        sx = r.right - 136
        C_now = bd['C_run'][cur] if (n and self.rev > 0 and self.revealed(cur, 4)) else np.zeros(3)
        if n and self.rev > 0 and not self.revealed(cur, 4):
            C_now = bd['C_run'][cur - 1] if cur > 0 else np.zeros(3)
        final = self.rev >= self.rev_max()
        if final:
            C_now = bd['C']
        sw = pygame.Rect(sx, r.y + 30, 56, 56)
        pygame.draw.rect(scr, to_rgb(C_now), sw)
        pygame.draw.rect(scr, FG, sw, 1)
        self.text('pixel C' if final else 'C so far', sx, r.y + 14, self.tiny, FG)
        self.text(f3(C_now), sx - 4, sw.bottom + 4, self.tiny)
        if self.img_ref is not None:
            rc = self.img_ref[int(self.pixel[1]), int(self.pixel[0])]
            sw2 = pygame.Rect(sx + 70, r.y + 30, 56, 56)
            pygame.draw.rect(scr, to_rgb(rc), sw2)
            pygame.draw.rect(scr, FG, sw2, 1)
            self.text('reference', sx + 70, r.y + 14, self.tiny, FG)
            if final:
                err = float(np.abs(bd['C'] - rc).max())
                self.text(f'max |diff| {err:.3f}', sx, sw.bottom + 22, self.tiny, GOOD if err < 0.02 else AMBER)
        self.text(f'{self.rev} / {self.rev_max()} revealed', sx, r.bottom - 40, self.tiny, MUTED)

    def draw_sidebar2(self, bd):
        scr = self.screen
        self.panel(SB)
        x0 = SB.x + 12
        y = self.sidebar_title('The volume rendering equation', SB.y + 10)
        n = len(bd['t']) if bd is not None else 0
        cur = min(n - 1, max(0, (self.rev - 1) // 5)) if n else 0
        q_last = (self.rev - 1) % 5 if self.rev > 0 else -1
        final = bd is not None and self.rev >= self.rev_max()
        active = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6}.get(q_last, -1) if not final else 7
        i1 = cur + 1
        rev = lambda q: bd is not None and n and self.revealed(cur, q)
        samp = {'manual': r'$t_i$ = your clicks, sorted',
                'uniform': r'$t_i = t_n + (i-1)\,\frac{t_f - t_n}{N}$',
                'stratified': r'$t_i = t_n + (i-1+u_i)\,\frac{t_f - t_n}{N},\ u_i \sim U[0,1)$'}[self.mode]
        rows = [
            (r'$r(t) = o + t\,d,\quad t \in [t_n, t_f]$',
             f't_n = {bd["tn"]:.3f}   t_f = {bd["tf"]:.3f}' if bd is not None else 'misses the cube'),
            (samp, (f'N = {n}' + (f' ({self.N} coarse + {self.N} fine)' if self.fine and self.mode != 'manual' else ''))
             if bd is not None else ''),
            (r'$\sigma_i,\ c_i = F(r(t_i))$   (the network)',
             f'σ{sub(i1)} = {bd["sigma"][cur]:g}   c{sub(i1)} = {f3(bd["c"][cur])}' if rev(0) else f'σ{sub(i1)} = ?'),
            (r'$\delta_i = t_{i+1} - t_i$',
             (f'δ{sub(i1)} = {bd["t"][cur + 1] if cur + 1 < n else bd["tf"]:.3f} − {bd["t"][cur]:.3f} = '
              f'{bd["delta"][cur]:.4f}' if rev(1) else f'δ{sub(i1)} = ?') if n else ''),
            (r'$\alpha_i = 1 - \exp(-\sigma_i\,\delta_i)$',
             (f'α{sub(i1)} = 1 − exp(−{bd["sigma"][cur]:g} · {bd["delta"][cur]:.4f}) = {bd["alpha"][cur]:.3f}'
              if rev(2) else f'α{sub(i1)} = ?') if n else ''),
            (r'$T_i = \prod_{j<i}(1 - \alpha_j) = T_{i-1}(1 - \alpha_{i-1})$',
             ((f'T{sub(i1)} = {bd["T"][cur - 1]:.3f} · (1 − {bd["alpha"][cur - 1]:.3f}) = {bd["T"][cur]:.3f}'
               if cur > 0 else 'T₁ = 1   (nothing in front yet)') if rev(3) else f'T{sub(i1)} = ?') if n else ''),
            (r'$w_i = T_i\,\alpha_i$',
             (f'w{sub(i1)} = {bd["T"][cur]:.3f} · {bd["alpha"][cur]:.3f} = {bd["w"][cur]:.3f}'
              if rev(4) else f'w{sub(i1)} = ?') if n else ''),
            (r'$C = \sum_i w_i\, c_i + T_{N+1}\, c_{bg}$',
             (f'C = Σw·c + {bd["T"][n]:.3f} · c_bg = {f3(bd["C"])}' if final else
              (f'Σ up to {i1}: {f3(bd["C_run"][cur])}' if rev(4) else '')) if n else ''),
        ]
        for k, (tex, num) in enumerate(rows):
            hgt = self.tex.get(tex, 12).get_height()
            box = pygame.Rect(x0 - 6, y - 3, SB.w - 12, hgt + (18 if num else 4) + 4)
            if k == active:
                pygame.draw.rect(scr, HILITE, box, border_radius=4)
            self.eq(tex, x0, y, 12)
            y += hgt + 2
            if num:
                self.text(num, x0 + 8, y, self.small, ACCENT if k == active else FG)
                y += 17
            y += 3
        # table
        y += 2
        cols = [('i', 22), ('t', 52), ('σ', 46), ('δ', 56), ('α', 50), ('T', 50), ('w', 50)]
        x = x0
        for name, wdt in cols:
            self.text(name, x, y, self.bold)
            x += wdt
        y += 18
        pygame.draw.line(scr, LINE, (x0, y - 2), (SB.right - 12, y - 2))
        if n:
            lo = max(0, min(cur - 3, n - 6))
            for i in range(lo, min(n, lo + 6)):
                vals = [str(i + 1), f'{bd["t"][i]:.3f}',
                        f'{bd["sigma"][i]:g}' if self.revealed(i, 0) else '?',
                        f'{bd["delta"][i]:.4f}' if self.revealed(i, 1) else '?',
                        f'{bd["alpha"][i]:.3f}' if self.revealed(i, 2) else '?',
                        f'{bd["T"][i]:.3f}' if self.revealed(i, 3) else '?',
                        f'{bd["w"][i]:.3f}' if self.revealed(i, 4) else '?']
                if i == cur and self.rev > 0:
                    pygame.draw.rect(scr, HILITE, (x0 - 4, y - 1, SB.w - 16, 16))
                x = x0
                for (name, wdt), v in zip(cols, vals):
                    self.text(v, x, y, self.small, FAINT if v == '?' else FG)
                    x += wdt
                y += 16
            if n > 6:
                self.text(f'{n} samples; the table follows the current one', x0, y, self.tiny, MUTED)
        y = SB.bottom - 36
        self.text('→ next quantity · Shift+→ next sample · ← back', x0, y, self.tiny, MUTED)
        self.text('End all · Home restart · Space play · [ ] N · J jitter', x0, y + 15, self.tiny, MUTED)

    def strip2_click(self, pos, button):
        bd = self.bd
        if bd is None:
            return
        t0, t1, x0, x1 = self.strip2_geom(bd)
        t = t0 + (pos[0] - x0) / (x1 - x0) * (t1 - t0)
        if self.mode != 'manual':
            self.say('Switch to Manual (M) to place samples by hand.', AMBER)
            return
        if button == 1:
            if bd['tn'] <= t < bd['tf']:
                self.manual.append(float(t))
                self.samples_changed()
        elif button == 3 and self.manual:
            k = int(np.argmin([abs(m - t) for m in self.manual]))
            self.manual.pop(k)
            self.samples_changed()

    def advance(self, n):
        if self.bd is None:
            return
        self.rev = max(0, min(self.rev_max(), self.rev + n))
        if self.rev == self.rev_max() and n > 0:
            rc = self.img_ref[int(self.pixel[1]), int(self.pixel[0])] if self.img_ref is not None else None
            msg = f'Pixel C = {f3(self.bd["C"])}'
            if rc is not None:
                msg += f'; the reference (512 samples) is {f3(rc)}.'
            self.say(msg, GOOD)

    def advance_sample(self, sign):
        if self.bd is None:
            return
        if sign > 0:
            self.rev = min(self.rev_max(), (self.rev // 5 + 1) * 5)
            if self.rev == 5 * len(self.bd['t']):
                self.rev = self.rev_max()
        else:
            self.rev = max(0, ((self.rev - 1) // 5) * 5)

    # ------------------------------------------------------------ tab 3: learning

    def lt(self):
        return self.learn[self.target]

    def tg(self):
        return self.targets[self.target]

    def new_pattern(self, record=True):
        st = self.lt()
        st['loss'] = L.loss_of(self.views, st['P'], self.tg()['t'])
        st['imgs'] = self.views.images(st['P'])
        st['surfs'] = [np_surface(im, (124, 124)) for im in st['imgs']]
        st['res'] = [np_surface(np.clip(np.abs(im - t) * 3, 0, 1), (124, 124))
                     for im, t in zip(st['imgs'], self.tg()['imgs'])]
        st['held_loss'] = L.loss_of(self.held, st['P'], self.tg()['ht'])
        st['held_surf'] = np_surface(self.held.images(st['P'])[0], (92, 92))
        if record:
            st['clicks'].append(st['loss'])
        self.fc_key = None
        self.model_key = None
        if st['loss'] < GOAL_LOSS and not st['done'] and self.tab == 3:
            st['done'] = True
            name = 'the Menger sponge' if self.target == 'menger' else 'the mystery fractal'
            self.celebrate(f'✓ {name}: L = {st["loss"] * 1e3:.3f}·10⁻³ · held-out view unlocked', TRAINV)

    def flip(self, j):
        st = self.lt()
        if st['trainer'] is not None and not st['trainer'].done:
            return
        st['P'][j] = 1 - st['P'][j]
        before = st['clicks'][-1] if st['clicks'] else None
        self.new_pattern()
        if before is not None and not st['done']:
            d = st['loss'] - before
            ix, iy, iz = L.cell_of(j)
            self.say(f'Cell (x {ix}, y {iy}, z {iz}) {"filled" if st["P"][j] else "emptied"}: '
                     f'L {before * 1e3:.3f} → {st["loss"] * 1e3:.3f} ·10⁻³ '
                     f'({"better" if d < 0 else "worse" if d > 0 else "no change: that cell is never seen"})',
                     GOOD if d < 0 else AMBER if d > 0 else MUTED)

    def set_pattern(self, P, msg=None):
        st = self.lt()
        st['P'] = np.asarray(P, float).copy()
        self.new_pattern()
        if msg:
            self.say(msg)

    def flip_costs(self):
        st = self.lt()
        key = (self.target, tuple(st['P']))
        if self.fc_key != key:
            self.fc = L.flip_costs(self.views, st['P'], self.tg()['t'])
            self.fc_key = key
        return self.fc

    def start_train(self, kind):
        st = self.lt()
        tr = L.Trainer(self.views, self.tg()['t'], kind, seed=int(time.time()) % 1000)
        st['trainer' if kind == 'recursive' else 'vtrainer'] = tr
        if kind == 'recursive':
            self.say('Training the 27 soft bits P = sigmoid(θ) from P = ½ with Adam on random batches of 2048 rays.')
        else:
            self.say('Training 9³ = 729 free voxels (no prior) on the same three photos.')

    def update_train(self):
        st = self.learn.get(self.target)
        if st is None:
            return
        for kind in ('trainer', 'vtrainer'):
            tr = st[kind]
            if tr is None or tr.done:
                continue
            tr.step(3)
            if kind == 'trainer':
                self.model_key = None
                if tr.done:
                    S = tr.snapped()
                    st['P'] = S
                    self.new_pattern()
                    self.say(f'Training done after {tr.k} steps; snapped to 0/1: L = {st["loss"] * 1e3:.3f}·10⁻³, '
                             f'held-out {st["held_loss"] * 1e3:.3f}·10⁻³.', GOOD if st['loss'] < GOAL_LOSS else AMBER)
            elif tr.done:
                V = tr.snapped()
                st['vox'] = V
                st['vox_loss'] = L.loss_of(self.views, V, self.tg()['t'], 'voxels')
                st['vox_held_loss'] = L.loss_of(self.held, V, self.tg()['ht'], 'voxels')
                C, _ = self.held.render(V, kind='voxels')
                st['vox_held'] = np_surface(C.reshape(L.TRAIN_RES, L.TRAIN_RES, 3).numpy(), (92, 92))
                st['vox_imgs'] = [np_surface(im, (124, 124)) for im in self.views.images(V, 'voxels')]
                self.say(f'Voxels: photos fit to L = {st["vox_loss"] * 1e3:.3f}·10⁻³, but the held-out view is off by '
                         f'{st["vox_held_loss"] * 1e3:.3f}·10⁻³.', AMBER)

    def model_surface(self):
        st = self.lt()
        tr = st['trainer']
        P = tr.P if (tr is not None and not tr.done) else st['P']
        key = (self.orbit3.key(), tuple(np.round(P, 3)), self.target)
        if self.model_key != key:
            busy = tr is not None and not tr.done
            if busy and self.model_img is not None and tr.k % 9 not in (0, 1, 2):
                return self.model_img
            img = L.render_image(self.orbit3.cam(), 127, n=96, P=P, levels=2)
            self.model_img = np_surface(img, MODEL.size)
            self.model_key = key
        return self.model_img

    def editor_geom(self):
        x0, y0 = SB.x + 14, SB.y + 204
        cs, gap = 34, 12
        cells = {}
        for iz in range(3):
            for ix in range(3):
                for iy in range(3):
                    r = pygame.Rect(x0 + iz * (3 * cs + gap) + ix * cs, y0 + (2 - iy) * cs, cs - 2, cs - 2)
                    cells[L.flat(ix, iy, iz)] = r
        return cells, x0, y0, cs, gap

    def draw_tab3(self):
        scr = self.screen
        st = self.lt()
        tg = self.tg()
        # model view
        scr.blit(self.model_surface(), MODEL.topleft)
        pygame.draw.rect(scr, LINE, MODEL, 1)
        self.text('your model o(x) = P[d₁]·P[d₂] · drag: orbit', MODEL.x + 6, MODEL.y + 4, self.tiny, FG)
        # training views
        self.panel(TRAINV)
        gx = TRAINV.x + 56
        for v in range(3):
            self.text(f'view {v + 1}', gx + v * 136 + 40, TRAINV.y + 6, self.tiny, MUTED)
        labels = ['photo', 'yours' if not st['show_vox'] else 'voxels', 'diff']
        self.hit['trainv'] = []
        for row in range(3):
            y = TRAINV.y + 22 + row * 120
            self.text(labels[row], TRAINV.x + 6, y + 52, self.small, FG)
            for v in range(3):
                x = gx + v * 136
                if row == 0:
                    s = getattr(self, '_tsurf', {}).get((self.target, v))
                    if s is None:
                        s = np_surface(tg['imgs'][v], (124, 124))
                        self.__dict__.setdefault('_tsurf', {})[(self.target, v)] = s
                elif row == 1:
                    s = st['vox_imgs'][v] if st['show_vox'] and st.get('vox_imgs') else st['surfs'][v]
                else:
                    s = st['res'][v]
                scr.blit(s, (x, y))
                pygame.draw.rect(scr, LINE, (x, y, 124, 124), 1)
                if row < 2:
                    self.hit['trainv'].append((pygame.Rect(x, y, 124, 124), v))
        # bottom: plots and held-out
        self.draw_bottom3()
        self.draw_sidebar3()

    def plot(self, rect, series, title, xlabel):
        scr = self.screen
        self.panel(rect, title)
        x0, x1 = rect.x + 44, rect.right - 10
        y0, y1 = rect.y + 24, rect.bottom - 22
        allv = [v for s, _ in series for v in s if v > 0]
        if not allv:
            self.text('nothing yet', rect.x + 50, rect.centery, col=FAINT)
            return
        lo = math.log10(max(min(min(allv), GOAL_LOSS) * 0.5, 1e-7))
        hi = math.log10(max(allv) * 1.5)
        Y = lambda v: y1 - (math.log10(max(v, 10 ** lo)) - lo) / (hi - lo) * (y1 - y0)
        for e in range(math.ceil(lo), math.floor(hi) + 1):
            y = Y(10 ** e)
            pygame.draw.line(scr, TRACK, (x0, y), (x1, y))
            self.text(f'1e{e}', rect.x + 6, y - 6, self.tiny, MUTED)
        yg = Y(GOAL_LOSS)
        dashed_line(scr, SOLID, (x0, yg), (x1, yg), 5)
        self.text('goal', x1 - 28, yg - 13, self.tiny, SOLID)
        n = max(len(s) for s, _ in series)
        for s, col in series:
            if not s:
                continue
            pts = [(x0 + (i / max(1, n - 1)) * (x1 - x0), Y(v)) for i, v in enumerate(s)]
            if len(pts) > 1:
                pygame.draw.lines(scr, col, False, pts, 2)
            if len(s) < 40:
                for p in pts:
                    pygame.draw.circle(scr, col, p, 3)
        self.text(xlabel, x1 - self.tiny.size(xlabel)[0], y1 + 6, self.tiny, MUTED)

    def draw_bottom3(self):
        st = self.lt()
        r = BOTTOM3
        pa = pygame.Rect(r.x, r.y, 290, r.h)
        pb = pygame.Rect(r.x + 298, r.y, 270, r.h)
        ph = pygame.Rect(r.x + 576, r.y, r.w - 576, r.h)
        self.plot(pa, [(st['clicks'], ACCENT)], 'loss L after each of your clicks', 'click')
        tr, vt = st['trainer'], st['vtrainer']
        self.plot(pb, [(tr.losses if tr else [], ACCENT), (vt.losses if vt else [], COL_VOX)],
                  'Train · blue: 27 bits · orange: voxels', 'step')
        self.panel(ph, 'held-out view (not in the photos)')
        scr = self.screen
        unlocked = st['done'] or st.get('vox') is not None or (tr is not None and tr.done)
        items = [('truth', 'held'), ('your P', 'mine'), ('voxels', 'vox')]
        for k, (lab, kind) in enumerate(items):
            x = ph.x + 8 + k * 94
            y = ph.y + 30
            self.text(lab, x, y - 14, self.tiny, FG)
            rr = pygame.Rect(x, y, 92, 92)
            if not unlocked:
                pygame.draw.rect(scr, TRACK, rr)
                self.text('?', rr.centerx - 5, rr.centery - 8, self.big, FAINT)
            elif kind == 'held':
                s = getattr(self, '_hsurf', {}).get(self.target)
                if s is None:
                    s = np_surface(self.tg()['held'], (92, 92))
                    self.__dict__.setdefault('_hsurf', {})[self.target] = s
                scr.blit(s, rr.topleft)
            elif kind == 'mine':
                scr.blit(st['held_surf'], rr.topleft)
                self.text(f'L {st["held_loss"] * 1e3:.3f}', x, rr.bottom + 4, self.tiny,
                          GOOD if st['held_loss'] < GOAL_LOSS else AMBER)
            elif st.get('vox') is not None:
                scr.blit(st['vox_held'], rr.topleft)
                self.text(f'L {st["vox_held_loss"] * 1e3:.3f}', x, rr.bottom + 4, self.tiny, AMBER)
            else:
                pygame.draw.rect(scr, TRACK, rr)
                self.text('V: train', rr.x + 18, rr.centery - 6, self.tiny, MUTED)
            pygame.draw.rect(scr, LINE, rr, 1)
        if not unlocked:
            for i, line in enumerate(self.wrap('Unlocks when your loss reaches the goal or after Train.', ph.w - 20, self.tiny)):
                self.text(line, ph.x + 8, ph.y + 150 + 13 * i, self.tiny, MUTED)
        else:
            self.text('L in units of 10⁻³', ph.x + 8, ph.y + 150, self.tiny, MUTED)
            if st.get('vox') is not None:
                for i, line in enumerate(self.wrap('The voxels match the photos but not the new view: '
                                                   '729 unknowns, three photos.', ph.w - 20, self.tiny)):
                    self.text(line, ph.x + 8, ph.y + 168 + 13 * i, self.tiny, MUTED)

    def draw_sidebar3(self):
        scr = self.screen
        st = self.lt()
        self.panel(SB)
        x0 = SB.x + 12
        y = self.sidebar_title('A fractal prior, learned from photos', SB.y + 10)
        for tex in (r'$d_k(x) = \lfloor 3^k x \rfloor\ \mathrm{mod}\ 3$   (the encoding)',
                    r'$o(x) = P[d_1(x)]\cdot P[d_2(x)],\ \ \sigma = \sigma_{\max}\, o$',
                    r'$L(P) = \frac{1}{|R|}\sum_{r} \Vert \hat C(r;P) - C(r) \Vert^2$',
                    r'Train: $\theta \leftarrow \theta - \eta\, \nabla_\theta L,\ \ P = \mathrm{sigmoid}(\theta)$'):
            y += self.eq(tex, x0, y, 12) + 6
        y += 2
        tr = st['trainer']
        busy = tr is not None and not tr.done
        self.text(f'L = {st["loss"] * 1e3:.3f} ·10⁻³', x0, y, self.bold, GOOD if st['loss'] < GOAL_LOSS else FG)
        self.text(f'goal < {GOAL_LOSS * 1e3:.1f}', x0 + 200, y + 1, self.small, SOLID)
        y += 20
        # editor
        cells, ex, ey, cs, gap = self.editor_geom()
        for iz in range(3):
            lab = ['z = 0 (back)', 'z = 1', 'z = 2 (front)'][iz]
            self.text(lab, ex + iz * (3 * cs + gap), ey - 15, self.tiny, MUTED)
        fc = self.flip_costs() if self.hints and not busy else None
        best = int(np.argmin(fc)) if fc is not None and fc.min() < 0 else None
        P = tr.P if busy else st['P']
        hov = None
        if self.hover_x is not None:
            hov = [L.flat(*L.digits(torch.tensor(self.hover_x[None], dtype=torch.float32), k)[0].tolist())
                   for k in (1, 2)]
        self.hit['cells'] = []
        for j, rr in cells.items():
            ix, iy, iz = L.cell_of(j)
            centre = torch.tensor([[(ix + 0.5) / 3, (iy + 0.5) / 3, (iz + 0.5) / 3]])
            col = np.array(to_rgb(L.colour(centre, 1)[0].numpy()))
            p = float(P[j])
            fillc = tuple(int(v) for v in (255 - (255 - col) * p))
            pygame.draw.rect(scr, fillc, rr, border_radius=3)
            pygame.draw.rect(scr, LINE if p < 0.5 else FG, rr, 1, border_radius=3)
            if fc is not None and fc[j] < 0:
                k = min(1.0, -fc[j] / max(1e-12, -fc.min()))
                hc = COL_EMPTY if P[j] > 0.5 else COL_FILL
                pygame.draw.rect(scr, hc, rr.inflate(2, 2), max(1, int(1 + 3 * k)), border_radius=4)
                v = fc[j] * 1e3
                lab = f'{v:.2f}' if abs(v) < 1 else f'{v:.1f}' if abs(v) < 10 else f'{v:.0f}'
                tw = self.tiny.size(lab)[0]
                self.text(lab, rr.centerx - tw // 2, rr.y + 12, self.tiny, hc if P[j] < 0.5 else WHITE)
                if j == best:
                    pygame.draw.circle(scr, GLOW, (rr.right - 4, rr.y + 4), 4)
            if hov is not None:
                if j == hov[0]:
                    pygame.draw.rect(scr, SOLID, rr.inflate(6, 6), 3, border_radius=5)
                if j == hov[1]:
                    dashed_rect(scr, SOLID, rr.inflate(-6, -6), 3, 2)
            if not busy:
                self.hit['cells'].append((rr, j))
        y = ey + 3 * cs + 8
        if hov is not None:
            d1 = L.cell_of(hov[0])
            d2 = L.cell_of(hov[1])
            self.text(f'x = {f3(self.hover_x)}   o(x) = P[d₁]·P[d₂] = {int(P[hov[0]] > .5)}·{int(P[hov[1]] > .5)}',
                      x0, y, self.tiny, SOLID)
            self.text(f'd₁ = {d1} thick outline · d₂ = {d2} dashed', x0, y + 13, self.tiny, SOLID)
        elif fc is not None:
            self.text('number = change of L (·10⁻³) if you flip that cell; ● best', x0, y, self.tiny, MUTED)
            self.text('blue: fill it · red: empty it', x0, y + 13, self.tiny, MUTED)
        else:
            self.text('hover a photo pixel: which cells decide that point', x0, y, self.tiny, MUTED)
        y += 34
        x = self.text('target', x0, y + 5) + x0 + 8
        x = self.button('Menger', lambda: self.set_target('menger'), x, y, on=self.target == 'menger')
        x = self.button('Mystery Y', lambda: self.set_target('mystery'), x, y, on=self.target == 'mystery',
                        ready='mystery' in self.targets)
        if self.target == 'mystery' and self.mystery_P is not None:
            self.button('Reveal', lambda: self.set_pattern(self.mystery_P, 'The released answer.'), x, y)
        y += 30
        x = self.button('Full cube B', lambda: self.set_pattern(L.FULL, 'Start again from the solid cube.'), x0, y,
                        ready=not busy)
        x = self.button('Empty E', lambda: self.set_pattern(np.zeros(27), 'Start again from nothing.'), x, y,
                        ready=not busy)
        x = self.button('Hints H', self.toggle_hints, x, y, on=self.hints)
        y += 30
        x = self.button('Train T', lambda: self.start_train('recursive'), x0, y, ready=not busy)
        vt = st['vtrainer']
        x = self.button('Train voxels V', lambda: self.start_train('voxels'), x, y,
                        ready=vt is None or vt.done)
        if st.get('vox_imgs'):
            self.button('show voxels', self.toggle_show_vox, x, y, on=st['show_vox'])
        y += 32
        info = f'parameters: 27 bits (recursive) vs 729 (voxels at level-2 resolution)'
        for line in self.wrap(info, 336, self.tiny):
            self.text(line, x0, y, self.tiny, MUTED)
            y += 13
        if busy:
            self.text(f'training… step {tr.k} / {tr.steps}, batch loss {tr.losses[-1] * 1e3:.3f}·10⁻³'
                      if tr.losses else 'training…', x0, y + 4, self.small, ACCENT)

    def set_target(self, name):
        if name not in self.targets:
            self.say('The mystery photos are missing: run notes/10-make-assets.py.', AMBER)
            return
        self.target = name
        self.hover_x = None
        self.fc_key = None
        self.model_key = None
        if 'imgs' not in self.lt():
            self.new_pattern(record=True)
        self.say('Menger sponge: you know the answer (20 cells). Get there from the full cube.' if name == 'menger'
                 else 'Mystery fractal: an unknown recursive shape, known only from these three photos.')

    def toggle_hints(self):
        self.hints = not self.hints
        if self.hints:
            self.say('Hints: each number is how L would change if you flipped that cell. '
                     'Flipping the best one again and again is greedy descent.')

    def toggle_show_vox(self):
        st = self.lt()
        st['show_vox'] = not st['show_vox']

    def hover3(self, pos):
        self.hover_x = None
        for r, v in self.hit.get('trainv', []):
            if r.collidepoint(pos):
                j = int((pos[0] - r.x) / r.w * L.TRAIN_RES)
                i = int((pos[1] - r.y) / r.h * L.TRAIN_RES)
                x = self.views.first_hit(v, i, j, self.lt()['P'])
                if x is not None:
                    self.hover_x = np.clip(x, 0, 1 - 1e-6)

    # ------------------------------------------------------------ input

    def select_tab(self, k):
        self.tab = k
        self.say(self.tab_hint())
        if k == 3:
            self.new_pattern(record=False)

    def mouse_down(self, ev):
        pos = ev.pos
        if ev.button in (4, 5):
            return
        for r, k in self.hit.get('tabs', []):
            if r.collidepoint(pos) and ev.button == 1:
                self.select_tab(k)
                return
        for r, act in self.hit.get('buttons', []):
            if r.collidepoint(pos) and ev.button == 1:
                act()
                return
        for r, name, tx, w in self.hit.get('sliders', []):
            if r.collidepoint(pos) and ev.button == 1:
                self.drag = dict(kind='slider', name=name, tx=tx, w=w)
                self.set_slider(name, (pos[0] - tx) / w)
                return
        if self.tab == 1:
            if SLICE.collidepoint(pos):
                wx, wy = self.s2w(*pos)
                if ev.button == 1:
                    self.probe = np.array([wx, wy])
                    self.drag = dict(kind='probe')
                elif ev.button == 3:
                    self.drag = dict(kind='ray1', a=(wx, wy))
            elif V3D1.collidepoint(pos) and ev.button == 1:
                self.drag = dict(kind='orbit', orbit=self.orbit1, last=pos)
        elif self.tab == 2:
            if CAMIMG.collidepoint(pos) and ev.button == 1:
                self.drag = dict(kind='cam2', start=pos, last=pos, moved=False)
            elif WORLD.collidepoint(pos) and ev.button == 1:
                self.drag = dict(kind='orbit', orbit=self.orbit2, last=pos)
            elif STRIP2.collidepoint(pos):
                self.strip2_click(pos, ev.button)
        elif self.tab == 3:
            for r, j in self.hit.get('cells', []):
                if r.collidepoint(pos) and ev.button == 1:
                    self.flip(j)
                    return
            if MODEL.collidepoint(pos) and ev.button == 1:
                self.drag = dict(kind='orbit', orbit=self.orbit3, last=pos)

    def mouse_motion(self, ev):
        pos = ev.pos
        dr = self.drag
        if dr is None:
            if self.tab == 3:
                self.hover3(pos)
            return
        if dr['kind'] == 'slider':
            self.set_slider(dr['name'], (pos[0] - dr['tx']) / dr['w'])
        elif dr['kind'] == 'probe' and SLICE.collidepoint(pos):
            self.probe = np.array(self.s2w(*pos))
        elif dr['kind'] == 'orbit':
            dr['orbit'].drag(pos[0] - dr['last'][0], pos[1] - dr['last'][1])
            dr['last'] = pos
        elif dr['kind'] == 'cam2':
            if dr['moved'] or math.hypot(pos[0] - dr['start'][0], pos[1] - dr['start'][1]) > 4:
                dr['moved'] = True
                self.cam2.drag(pos[0] - dr['last'][0], pos[1] - dr['last'][1])
                dr['last'] = pos

    def mouse_up(self, ev):
        dr = self.drag
        self.drag = None
        if dr is None:
            return
        if dr['kind'] == 'ray1' and ev.button == 3:
            b = self.s2w(*ev.pos)
            self.cast1(dr['a'], b)
        elif dr['kind'] == 'cam2':
            if not dr['moved']:
                s = CAMIMG.w / IMG_RES
                px = min(IMG_RES - 1, max(0, int((ev.pos[0] - CAMIMG.x) / s))) + 0.5
                py = min(IMG_RES - 1, max(0, int((ev.pos[1] - CAMIMG.y) / s))) + 0.5
                self.pixel = (px, py)
                self.manual = []
                self.rev = 0
                self.bd_key = None
                self.rev_full = False
                bd = self.breakdown()
                if bd is None:
                    self.say('This ray misses the cube: its pixel is just the background colour.', MUTED)
                else:
                    self.say(f'Ray of pixel ({int(px)}, {int(py)}) cast. Press → to reveal σ₁ and c₁, then δ₁, α₁, T₁, w₁ …'
                             if self.mode != 'manual' else 'Ray cast. Click on the strip below to place samples.')
            else:
                self.manual = []
                self.samples_changed()

    def mouse_wheel(self, ev):
        pos = pygame.mouse.get_pos()
        if self.tab == 1 and SLICE.collidepoint(pos):
            self.z0 = round(min(1.0, max(0.0, self.z0 + 0.01 * ev.y)), 3)
            self.ray1 = None
        for rect, orbit in ((V3D1, self.orbit1), (WORLD, self.orbit2), (MODEL, self.orbit3)):
            tab = {id(self.orbit1): 1, id(self.orbit2): 2, id(self.orbit3): 3}[id(orbit)]
            if self.tab == tab and rect.collidepoint(pos):
                orbit.dist = min(8.0, max(1.6, orbit.dist * (0.92 if ev.y > 0 else 1.08)))

    def key_down(self, ev):
        k = ev.key
        shift = ev.mod & pygame.KMOD_SHIFT
        if k == pygame.K_ESCAPE:
            raise SystemExit
        if k in (pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.select_tab(k - pygame.K_0)
            return
        if self.tab == 1:
            if k == pygame.K_RIGHT:
                self.step1()
            elif k == pygame.K_SPACE:
                self.run1 = True
            elif k == pygame.K_BACKSPACE:
                self.clear_ray1()
            elif k == pygame.K_l:
                self.set_level(5 - self.level)
        elif self.tab == 2:
            if k == pygame.K_RIGHT:
                self.advance_sample(1) if shift else self.advance(1)
            elif k == pygame.K_LEFT:
                self.advance_sample(-1) if shift else self.advance(-1)
            elif k == pygame.K_END:
                self.advance(10 ** 6)
            elif k == pygame.K_HOME:
                self.rev = 0
            elif k == pygame.K_SPACE:
                self.play = not self.play
            elif k == pygame.K_f:
                self.set_view('Front')
            elif k == pygame.K_k:
                self.set_view('Corner')
            elif k == pygame.K_m:
                self.set_mode('manual')
            elif k == pygame.K_u:
                self.set_mode('uniform')
            elif k == pygame.K_s:
                self.set_mode('stratified')
            elif k == pygame.K_g:
                self.toggle_fine()
            elif k == pygame.K_j:
                self.jitter += 1
                self.samples_changed()
            elif k == pygame.K_LEFTBRACKET:
                self.N = max(2, self.N // 2)
                self.samples_changed()
            elif k == pygame.K_RIGHTBRACKET:
                self.N = min(128, self.N * 2)
                self.samples_changed()
            elif k == pygame.K_l:
                self.set_level(5 - self.level)
        elif self.tab == 3:
            busy = self.lt()['trainer'] is not None and not self.lt()['trainer'].done
            if k == pygame.K_h:
                self.toggle_hints()
            elif k == pygame.K_t and not busy:
                self.start_train('recursive')
            elif k == pygame.K_v:
                self.start_train('voxels')
            elif k == pygame.K_b and not busy:
                self.set_pattern(L.FULL, 'Start again from the solid cube.')
            elif k == pygame.K_e and not busy:
                self.set_pattern(np.zeros(27), 'Start again from nothing.')
            elif k == pygame.K_y:
                self.set_target('mystery' if self.target == 'menger' else 'menger')

    def update(self, dt):
        if self.tab == 1 and self.run1 and self.ray1 is not None:
            self.step1(1)
            if self.ray1['shown'] == len(self.ray1['steps']):
                self.run1 = False
        elif self.ray1 is None:
            self.run1 = False
        if self.play and self.tab == 2:
            self.play_t += dt
            if self.play_t > 0.35:
                self.play_t = 0
                self.advance(1)
                if self.bd is None or self.rev >= self.rev_max():
                    self.play = False
        if self.tab == 3:
            self.update_train()
        self.update_particles(dt)

    # ------------------------------------------------------------ main loop

    def draw(self):
        self.screen.fill(BG)
        self.hit = {'tabs': [], 'buttons': [], 'sliders': [], 'cells': self.hit.get('cells', []),
                    'trainv': self.hit.get('trainv', [])}
        self.draw_title()
        {0: self.draw_intro, 1: self.draw_tab1, 2: self.draw_tab2, 3: self.draw_tab3, 4: self.draw_summary}[self.tab]()
        self.draw_status()
        self.draw_particles()
        pygame.display.flip()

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
    ap.add_argument('--tab', type=int, default=0, choices=range(5), help='start on this tab')
    args = ap.parse_args()
    App(args).loop()


if __name__ == '__main__':
    main()
