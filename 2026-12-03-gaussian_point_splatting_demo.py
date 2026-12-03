"""Gaussian point splatting demo for Tutorial 12 (2026-12-03, extensions of 3DGS).

Gaussian point splatting (Rijsdijk et al., SIGGRAPH 2026) renders a Gaussian by splatting opaque,
pixel-sized points sampled from it: a pixel turns black if at least one point lands on it. This is the
paper's Fig. 3 for one opaque Gaussian on a 40 x 40 pixel grid, in two tabs:

    1 Naive      N points drawn from the Gaussian itself. No N gives the right opacity: points that
                 land on an already black pixel are wasted, so the centre stays too light.
    2 Corrected  points drawn from -ln(1 - alpha) with a Poisson count of mean
                 lambda = 2 pi sigma1 sigma2 Li2(1): every pixel turns black with probability alpha.
                 M switches to a fixed count to see why the count is random.

Each tab shows one random sample, the chance each pixel is black (computed exactly), the target
opacity, and slices along a row and a column (target green; rendered green when it matches, red when
it does not).

Keys: 1 / 2 tab  ·  Space resample  ·  P show points  ·  S set the count from the formula  ·  M Poisson /
fixed count (tab 2)  ·  arrows or click a panel: choose the pixel  ·  Esc quit.

Run:  python 2026-12-03-gaussian_point_splatting_demo.py      (--tab 2 starts on a tab)
"""
import argparse
import io
import math

import numpy as np
import pygame

import gps_lib as L

# ---------------------------------------------------------------- layout and colours

WIN_W, WIN_H = 1260, 720
LEFT = pygame.Rect(20, 64, 820, 604)
PANEL = pygame.Rect(860, 64, 380, 604)
CELL = 6
PS = L.G * CELL                                   # 240 px per image panel
PANEL_X = [LEFT.x + 20 + k * (PS + 30) for k in range(3)]
PANEL_Y = LEFT.y + 44
PLOTS = (pygame.Rect(LEFT.x + 60, 476, 330, 150), pygame.Rect(LEFT.x + 470, 476, 330, 150))

BG = (248, 250, 252)
FG = (15, 23, 42)
MUTED = (100, 116, 139)
FAINT = (148, 163, 184)
LINE = (226, 232, 240)
GROUP_BG = (241, 245, 249)
ACCENT = (37, 99, 235)
ACCENT_SOFT = (147, 197, 253)
WHITE = (255, 255, 255)
GOOD = (22, 163, 74)
BAD = (220, 38, 38)
DOT = (235, 104, 52)

SANS = 'helveticaneue,helvetica,arial,dejavusans'
MONO = 'menlo,consolas,dejavusansmono,couriernew,monospace'

TABS = [(1, 'Naive'), (2, 'Corrected')]
OBJECTIVE = {
    1: 'Sampling points from the Gaussian itself: no number of points N reproduces its opacity.',
    2: 'Sample from −ln(1 − α) with a Poisson count: every pixel turns black with probability α.',
}
HELP = {
    1: 'Drag a slider  ·  Space: resample  ·  P: show points  ·  S: N = 2πσ₁σ₂  ·  click a panel or arrows: choose '
       'the pixel  ·  2: corrected tab  ·  Esc: quit',
    2: 'Drag a slider  ·  Space: resample  ·  P: show points  ·  S: λ = 2πσ₁σ₂·Li₂(1)  ·  M: Poisson / fixed count  '
       '·  click a panel or arrows: choose the pixel  ·  1: naive tab  ·  Esc: quit',
}
TOL = 0.02          # rendered and target count as matching when every pixel is this close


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


class Slider:
    """A value in [lo, hi], linear or logarithmic, optionally rounded to integers."""

    def __init__(self, label, lo, hi, value, fmt, log=False, integer=False):
        self.label, self.lo, self.hi, self.fmt, self.log, self.integer = label, lo, hi, fmt, log, integer
        self.value = value
        self.track = pygame.Rect(0, 0, 0, 0)

    def u(self):
        if self.log:
            return math.log(self.value / self.lo) / math.log(self.hi / self.lo)
        return (self.value - self.lo) / (self.hi - self.lo)

    def set_u(self, u):
        u = min(1.0, max(0.0, u))
        v = self.lo * (self.hi / self.lo) ** u if self.log else self.lo + u * (self.hi - self.lo)
        self.value = max(self.lo, round(v)) if self.integer else v

    def set(self, v):
        self.value = min(self.hi, max(self.lo, v))


def fmt_count(v):
    return f'{v:.2f}' if v < 10 else f'{round(v)}'


class Tab:
    """The state of one tab: the Gaussian, the count, the current sample and the chosen pixel."""

    def __init__(self, corrected):
        self.corrected = corrected
        self.size = Slider('Size √(σ₁σ₂)', 0.2, 6.0, 5.66, lambda v: f'{v:.2f} px')
        self.aniso = Slider('Anisotropy σ₁/σ₂', 1.0, 4.0, 2.0, lambda v: f'{v:.1f}')
        self.rot = Slider('Rotation φ', 0.0, 180.0, 30.0, lambda v: f'{round(v)}°')
        if corrected:
            self.count = Slider('Expected points λ', 0.1, 3000.0, 331.0, fmt_count, log=True)
        else:
            self.count = Slider('Number of points N', 1, 3000, 201, lambda v: f'{v}', log=True, integer=True)
        self.poisson = True
        self.show_points = True
        self.row, self.col = 20, 20
        self.row_sl = Slider('Row', 0, L.G - 1, 20, lambda v: f'{v}', integer=True)
        self.col_sl = Slider('Column', 0, L.G - 1, 20, lambda v: f'{v}', integer=True)
        self.rng = np.random.default_rng()
        self.shape = None
        self.tables = None
        self.points = np.zeros((0, 2))
        self.hit = np.zeros((L.G, L.G), bool)
        self.n_drawn = 0
        self.update_shape()
        self.count.set(self.count_formula())
        self.resample()

    # ---- model

    def update_shape(self):
        self.shape = L.Shape(self.size.value, self.aniso.value, self.rot.value)
        self.tables = L.pixel_tables(self.shape)

    def count_formula(self):
        if self.corrected:
            return L.lam_corrected(self.shape)
        return max(1, round(L.lam_naive(self.shape)))

    def q(self):
        return self.tables['q_corr' if self.corrected else 'q_naive']

    def p_black(self):
        c = self.count.value
        if self.corrected and self.poisson:
            return L.p_black_poisson(self.q(), c)
        return L.p_black_fixed(self.q(), round(c))

    def resample(self):
        c = self.count.value
        n = self.rng.poisson(c) if (self.corrected and self.poisson) else int(round(c))
        sampler = L.sample_corrected if self.corrected else L.sample_naive
        self.n_drawn = n
        self.points = sampler(self.shape, n, self.rng)
        self.hit = L.hits(self.points)

    def set_pixel(self, row, col):
        self.row = int(min(L.G - 1, max(0, row)))
        self.col = int(min(L.G - 1, max(0, col)))
        self.row_sl.set(self.row)
        self.col_sl.set(self.col)


class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption('Tutorial 12 — Gaussian point splatting')
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.fonts = dict(title=pygame.font.SysFont(SANS, 21, bold=True), h=pygame.font.SysFont(SANS, 16, bold=True),
                          body=pygame.font.SysFont(SANS, 15), small=pygame.font.SysFont(SANS, 13),
                          tab=pygame.font.SysFont(SANS, 15, bold=True), bold=pygame.font.SysFont(SANS, 14, bold=True),
                          keyl=pygame.font.SysFont(SANS, 16, bold=True), big=pygame.font.SysFont(SANS, 24, bold=True),
                          mono=pygame.font.SysFont(MONO, 13))
        self.tex = TexCache()
        self.clock = pygame.time.Clock()
        self.tab = args.tab
        self.tabs = {1: Tab(False), 2: Tab(True)}
        self.drag = None
        self.hit_tabs, self.hit_buttons, self.hit_sliders = [], [], []
        self.shot = args.shot

    @property
    def t(self):
        return self.tabs[self.tab]

    # ------------------------------------------------------------ drawing helpers

    def text(self, s, x, y, font='body', col=FG):
        surf = self.fonts[font].render(s, True, col)
        self.screen.blit(surf, (x, y))
        return surf.get_width()

    def button(self, label, x, y, action, on=False, font='small'):
        t = self.fonts[font].render(label, True, WHITE if on else FG)
        r = pygame.Rect(x, y, t.get_width() + 20, 28)
        pygame.draw.rect(self.screen, ACCENT if on else WHITE, r, border_radius=6)
        if not on:
            pygame.draw.rect(self.screen, LINE, r, 1, border_radius=6)
        self.screen.blit(t, (r.x + 10, r.y + 6))
        self.hit_buttons.append((r, action))
        return r

    def checkbox(self, label, x, y, value, action):
        box = pygame.Rect(x, y + 3, 16, 16)
        pygame.draw.rect(self.screen, ACCENT if value else WHITE, box, border_radius=4)
        pygame.draw.rect(self.screen, ACCENT if value else FAINT, box, 1, border_radius=4)
        if value:
            pygame.draw.lines(self.screen, WHITE, False, [(x + 4, y + 11), (x + 7, y + 14), (x + 12, y + 7)], 2)
        w = self.text(label, x + 24, y + 2, 'small', MUTED)
        self.hit_buttons.append((pygame.Rect(x, y, w + 26, 22), action))

    def slider(self, sl, key, x, y, label_w, track_w, big=False):
        lab_font, val_font = ('keyl', 'big') if big else ('small', 'small')
        self.text(sl.label, x, y + (0 if big else 1), lab_font, ACCENT if big else MUTED)
        tx = x + label_w
        cy = y + (11 if big else 9)
        track = pygame.Rect(tx, cy - 2, track_w, 4)
        pygame.draw.rect(self.screen, LINE, track, border_radius=2)
        kx = tx + int(sl.u() * track_w)
        pygame.draw.rect(self.screen, ACCENT, (tx, cy - 2, kx - tx, 4), border_radius=2)
        pygame.draw.circle(self.screen, ACCENT, (kx, cy), 9 if big else 7)
        pygame.draw.circle(self.screen, WHITE, (kx, cy), 3)
        val = self.fonts[val_font].render(sl.fmt(sl.value), True, FG)
        self.screen.blit(val, (tx + track_w + (22 if big else 14), cy - val.get_height() // 2))
        sl.track = track
        self.hit_sliders.append((pygame.Rect(tx - 10, cy - 12, track_w + 20, 24), sl, key))

    def dashed(self, col, pts, width=2, dash=7, gap=5):
        """A dashed polyline."""
        on, left = True, dash
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            pos = 0.0
            while pos < seg:
                step = min(left, seg - pos)
                if on:
                    a, b = pos / seg, (pos + step) / seg
                    pygame.draw.line(self.screen, col, (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                                     (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b), width)
                pos += step
                left -= step
                if left <= 0:
                    on = not on
                    left = dash if on else gap

    def grey_panel(self, values, x, label):
        v = np.clip(values, 0, 1)
        g = (255 * (1 - v)).astype(np.uint8)
        rgb = np.repeat(g[..., None], 3, axis=2)
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))
        self.screen.blit(pygame.transform.scale(surf, (PS, PS)), (x, PANEL_Y))
        pygame.draw.rect(self.screen, FAINT, (x - 1, PANEL_Y - 1, PS + 2, PS + 2), 1)
        t = self.fonts['small'].render(label, True, MUTED)
        self.screen.blit(t, (x + PS // 2 - t.get_width() // 2, PANEL_Y + PS + 8))

    def mark_pixel(self, x):
        t = self.t
        ry = PANEL_Y + t.row * CELL + CELL // 2
        cx = x + t.col * CELL + CELL // 2
        pygame.draw.line(self.screen, ACCENT_SOFT, (x, ry), (x + PS - 1, ry))
        pygame.draw.line(self.screen, ACCENT_SOFT, (cx, PANEL_Y), (cx, PANEL_Y + PS - 1))
        pygame.draw.rect(self.screen, ACCENT, (x + t.col * CELL - 2, PANEL_Y + t.row * CELL - 2, CELL + 4, CELL + 4), 2)

    def plot(self, rect, title, rend, target, sel, xlabel, rcol):
        scr = self.screen
        self.text(title, rect.x, rect.y - 26, 'h')
        X = lambda i: rect.x + (i + 0.5) / L.G * rect.w
        Y = lambda v: rect.bottom - v / 1.05 * rect.h
        for v in (0, 0.5, 1):
            pygame.draw.line(scr, LINE, (rect.x, Y(v)), (rect.right, Y(v)))
            t = self.fonts['small'].render(f'{v:g}', True, FAINT)
            scr.blit(t, (rect.x - 10 - t.get_width(), Y(v) - t.get_height() // 2))
        for i in (0, 10, 20, 30, 39):
            t = self.fonts['small'].render(str(i), True, FAINT)
            scr.blit(t, (X(i) - t.get_width() // 2, rect.bottom + 4))
        t = self.fonts['small'].render(xlabel, True, MUTED)
        scr.blit(t, (rect.centerx - t.get_width() // 2, rect.bottom + 20))
        self.dashed(ACCENT_SOFT, [(X(sel), rect.y), (X(sel), rect.bottom)], 1, 3, 3)
        tp = [(X(i), Y(v)) for i, v in enumerate(target)]
        rp = [(X(i), Y(v)) for i, v in enumerate(rend)]
        pygame.draw.lines(scr, GOOD, False, tp, 2)
        self.dashed(rcol, rp, 2)
        for p in tp:
            pygame.draw.circle(scr, GOOD, p, 2)
        for p in rp:
            pygame.draw.circle(scr, rcol, p, 2)

    # ------------------------------------------------------------ frame

    def draw_header(self):
        self.text('Gaussian point splatting: why the points need a new density', 20, 20, 'title')
        x = LEFT.right - 230
        for k, name in TABS:
            on = k == self.tab
            t = self.fonts['tab'].render(f'{k}  {name}', True, WHITE if on else FG)
            r = pygame.Rect(x, 16, t.get_width() + 28, 34)
            pygame.draw.rect(self.screen, ACCENT if on else WHITE, r, border_radius=17)
            if not on:
                pygame.draw.rect(self.screen, LINE, r, 1, border_radius=17)
            self.screen.blit(t, (r.x + 14, r.y + 8))
            self.hit_tabs.append((r, k))
            x = r.right + 8

    def draw_left(self):
        t = self.t
        self.text(OBJECTIVE[self.tab], LEFT.x + 20, LEFT.y + 10, 'bold')
        p = t.p_black()
        self.grey_panel(t.hit.astype(float), PANEL_X[0], 'one random sample')
        if t.show_points and len(t.points):
            clip = self.screen.get_clip()
            self.screen.set_clip(pygame.Rect(PANEL_X[0], PANEL_Y, PS, PS))
            for x, y in t.points:
                pygame.draw.circle(self.screen, DOT, (PANEL_X[0] + x * CELL, PANEL_Y + y * CELL), 2)
            self.screen.set_clip(clip)
        self.grey_panel(p, PANEL_X[1], 'chance each pixel is black')
        self.grey_panel(t.tables['target'], PANEL_X[2], 'target opacity')
        for x in PANEL_X:
            self.mark_pixel(x)
        y = PANEL_Y + PS + 40
        self.slider(t.row_sl, 'row', PANEL_X[0], y, 70, 640)
        self.slider(t.col_sl, 'col', PANEL_X[0], y + 28, 70, 640)
        gap = np.abs(p - t.tables['target']).max()
        rcol = GOOD if gap < TOL else BAD
        self.plot(PLOTS[0], f'along row {t.row}', p[t.row, :], t.tables['target'][t.row, :], t.col, 'column', rcol)
        self.plot(PLOTS[1], f'along column {t.col}', p[:, t.col], t.tables['target'][:, t.col], t.row, 'row', rcol)
        return p, gap, rcol

    def draw_panel(self, p, gap, rcol):
        t = self.t
        x0, y = PANEL.x, PANEL.y
        # the Gaussian's shape: quiet group
        grp = pygame.Rect(x0, y, PANEL.w, 116)
        pygame.draw.rect(self.screen, GROUP_BG, grp, border_radius=8)
        self.text('Gaussian shape', x0 + 14, y + 8, 'small', MUTED)
        for k, (sl, key) in enumerate([(t.size, 'size'), (t.aniso, 'aniso'), (t.rot, 'rot')]):
            self.slider(sl, key, x0 + 14, y + 32 + 26 * k, 128, 150)
        # the key control: number of points
        y += 128
        h = 144 if t.corrected else 108
        key = pygame.Rect(x0, y, PANEL.w, h)
        pygame.draw.rect(self.screen, WHITE, key, border_radius=12)
        pygame.draw.rect(self.screen, ACCENT, key, 2, border_radius=12)
        self.slider(t.count, 'count', x0 + 14, y + 14, 160, 110, big=True)
        yy = y + 50
        if t.corrected:
            r = self.button('Poisson count', x0 + 14, yy, 'poisson', on=t.poisson)
            self.button('Fixed count n = round(λ)', r.right + 8, yy, 'fixed', on=not t.poisson)
            yy += 36
        r = self.button('Resample', x0 + 14, yy, 'resample')
        if t.corrected:
            drawn = f'this sample: n = {t.n_drawn}' + (f' ~ Poisson({fmt_count(t.count.value)})' if t.poisson else ' (fixed)')
        else:
            drawn = f'this sample: N = {t.n_drawn}'
        self.text(drawn, r.right + 10, yy + 6, 'small', MUTED)
        yy += 34
        self.checkbox('Show points', x0 + 14, yy, t.show_points, 'points')
        f = t.count_formula()
        self.button(f'Set λ = 2πσ₁σ₂·Li₂(1) = {fmt_count(f)}' if t.corrected else f'Set N = 2πσ₁σ₂ = {f}',
                    x0 + 140, yy - 3, 'set')
        # how the points are drawn
        y = key.bottom + 18
        self.text('How each point is drawn', x0, y, 'h')
        y += 26
        if t.corrected:
            lines = [r'$u = \mathrm{Li}_2^{-1}(\xi\,\mathrm{Li}_2(1)),\quad r = \sqrt{-2\ln u}$',
                     r'$x = \mu + R\,\mathrm{diag}(\sigma_1,\sigma_2)\,(r\cos\theta,\ r\sin\theta)$']
        else:
            lines = [r'$r = \sqrt{-2\ln(1-\xi)}$  (Box–Muller)',
                     r'$x = \mu + R\,\mathrm{diag}(\sigma_1,\sigma_2)\,(r\cos\theta,\ r\sin\theta)$']
        for s in lines:
            img = self.tex.get(s, 13)
            self.screen.blit(img, (x0 + 4, y))
            y += img.get_height() + 8
        self.text('ξ uniform in [0, 1),  θ = 2π · (another uniform)', x0 + 4, y, 'small', MUTED)
        # the selected pixel
        y += 34
        self.text(f'Pixel (row {t.row}, column {t.col})', x0, y, 'h')
        y += 26
        if t.corrected and t.poisson:
            eq = r'$P(\mathrm{black}) = 1 - e^{-\lambda q}$'
        else:
            eq = r'$P(\mathrm{black}) = 1 - (1-q)^{N}$' if not t.corrected else r'$P(\mathrm{black}) = 1 - (1-q)^{n}$'
        img = self.tex.get(eq, 14)
        self.screen.blit(img, (x0 + 4, y))
        y += img.get_height() + 8
        q = t.q()[t.row, t.col]
        qs = f'{q:.2e}' if q < 1e-3 else f'{q:.4f}'
        self.text(f'q = {qs}  (chance one point lands here)', x0 + 4, y, 'small', MUTED)
        y += 24
        w = self.text('rendered ', x0 + 4, y, 'body')
        w += self.text(f'{p[t.row, t.col]:.2f}', x0 + 4 + w, y, 'bold', rcol)
        w += self.text('   target ', x0 + 4 + w, y, 'body')
        self.text(f'{t.tables["target"][t.row, t.col]:.2f}', x0 + 4 + w, y, 'bold', GOOD)
        y += 30
        status = 'matches the target' if gap < TOL else 'does not match the target'
        pygame.draw.circle(self.screen, rcol, (x0 + 10, y + 9), 6)
        self.text(f'Whole image {status}: largest gap {gap:.3f}', x0 + 24, y, 'small', rcol)
        y += 22
        self.dashed(rcol, [(x0 + 4, y + 9), (x0 + 28, y + 9)])
        self.text('rendered', x0 + 34, y, 'small', MUTED)
        pygame.draw.line(self.screen, GOOD, (x0 + 110, y + 9), (x0 + 134, y + 9), 2)
        self.text('target', x0 + 140, y, 'small', MUTED)

    def draw(self):
        self.screen.fill(BG)
        self.hit_tabs, self.hit_buttons, self.hit_sliders = [], [], []
        self.draw_header()
        p, gap, rcol = self.draw_left()
        self.draw_panel(p, gap, rcol)
        self.text(HELP[self.tab], 20, 684, 'small', MUTED)
        pygame.display.flip()

    # ------------------------------------------------------------ input

    def changed(self, key):
        t = self.t
        if key in ('size', 'aniso', 'rot'):
            t.update_shape()
            if key == 'size':
                t.count.set(t.count_formula())
            t.resample()
        elif key == 'count':
            t.resample()
        elif key == 'row':
            t.set_pixel(t.row_sl.value, t.col)
        elif key == 'col':
            t.set_pixel(t.row, t.col_sl.value)

    def act(self, action):
        t = self.t
        if action == 'resample':
            t.resample()
        elif action == 'points':
            t.show_points = not t.show_points
        elif action == 'set':
            t.count.set(t.count_formula())
            t.resample()
        elif action in ('poisson', 'fixed') and t.corrected:
            t.poisson = action == 'poisson'
            t.resample()

    def click_panel(self, pos):
        for x in PANEL_X:
            r = pygame.Rect(x, PANEL_Y, PS, PS)
            if r.collidepoint(pos):
                self.t.set_pixel((pos[1] - PANEL_Y) // CELL, (pos[0] - x) // CELL)
                return True
        return False

    def handle(self, e):
        if e.type == pygame.QUIT:
            raise SystemExit
        if e.type == pygame.KEYDOWN:
            t = self.t
            if e.key == pygame.K_ESCAPE:
                raise SystemExit
            elif e.key in (pygame.K_1, pygame.K_2):
                self.tab = 1 if e.key == pygame.K_1 else 2
            elif e.key in (pygame.K_SPACE, pygame.K_r):
                t.resample()
            elif e.key == pygame.K_p:
                self.act('points')
            elif e.key == pygame.K_s:
                self.act('set')
            elif e.key == pygame.K_m and t.corrected:
                self.act('fixed' if t.poisson else 'poisson')
            elif e.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                dr = {pygame.K_UP: -1, pygame.K_DOWN: 1}.get(e.key, 0)
                dc = {pygame.K_LEFT: -1, pygame.K_RIGHT: 1}.get(e.key, 0)
                t.set_pixel(t.row + dr, t.col + dc)
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            for r, k in self.hit_tabs:
                if r.collidepoint(e.pos):
                    self.tab = k
                    return
            for r, a in self.hit_buttons:
                if r.collidepoint(e.pos):
                    self.act(a)
                    return
            for r, sl, key in self.hit_sliders:
                if r.collidepoint(e.pos):
                    self.drag = (sl, key)
                    self.drag_to(e.pos[0])
                    return
            if self.click_panel(e.pos):
                self.drag = ('panel', None)
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            self.drag = None
        elif e.type == pygame.MOUSEMOTION and self.drag:
            if self.drag[0] == 'panel':
                self.click_panel(e.pos)
            else:
                self.drag_to(e.pos[0])

    def drag_to(self, mx):
        sl, key = self.drag
        old = sl.value
        sl.set_u((mx - sl.track.x) / max(1, sl.track.w))
        if sl.value != old:
            self.changed(key)

    def loop(self):
        try:
            while True:
                for e in pygame.event.get():
                    self.handle(e)
                self.draw()
                if self.shot:
                    pygame.image.save(self.screen, self.shot)
                    raise SystemExit
                self.clock.tick(60)
        except SystemExit:
            pygame.quit()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tab', type=int, default=1, choices=(1, 2), help='start on this tab')
    ap.add_argument('--shot', metavar='PNG', help='save the first frame to this file and quit')
    App(ap.parse_args()).loop()


if __name__ == '__main__':
    main()
