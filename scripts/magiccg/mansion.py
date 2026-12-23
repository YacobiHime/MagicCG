# -*- coding: utf-8 -*-
"""洋館。参考画像2のパースからカメラを逆算し、各部の寸法を割り出して作っている。

ローカル座標: 正面の壁が y=0 で -Y を向く。右端の角が原点。左へ行くほど -X、奥が +Y。
z=0 はテラスの床。前庭の地面は z=-1.3。
"""

import math

import numpy as np

from .kit import Mesh, unit
from .gate import put_leaves

COURT = -1.3
EAVE, RIDGE, DEPTH = 6.2, 9.55, 7.6


# ------------------------------------------------------------------ 屋根
class Roof:
    """瓦を1枚ずつ並べる屋根面"""

    def __init__(self, m, M):
        self.m, self.mat, self.trim, self.dark = m, M["slate"], M["trim"], M["dark"]

    def slope(self, p0, p1, q1, q0, row=.23, wid=.27, thick=.022, boards=True):
        """軒 p0→p1、棟側 q0→q1（三角形なら q0=q1）。外から見て反時計回り"""
        m, r = self.m, self.m.rng
        p0, p1, q0, q1 = (np.asarray(v, float) for v in (p0, p1, q0, q1))
        u = unit(p1 - p0)
        n = unit(np.cross(u, (q0 + q1) / 2 - p0))
        v = np.cross(n, u)
        loc = lambda p: np.array([(p - p0) @ u, (p - p0) @ v])
        A, B, C, D = loc(p0), loc(p1), loc(q1), loc(q0)
        top = max(C[1], D[1])
        m.add([p0 - n * .03, p1 - n * .03, q1 - n * .03, q0 - n * .03], [(0, 1, 2, 3)], self.dark)
        rows = max(2, int(round(top / row)))
        V, F, T = [], [], []
        k = 0
        for i in range(rows):
            v0, v1 = top * i / rows, top * (i + 1) / rows
            ext = min(v1 + .05, top)
            vm = (v0 + v1) / 2
            lo = A[0] + (D[0] - A[0]) * vm / max(D[1], 1e-6)
            hi = B[0] + (C[0] - B[0]) * vm / max(C[1], 1e-6)
            if hi - lo < .02:
                continue
            x = lo - r.uniform(0, wid)
            tone = 1 + r.normal(0, .05)
            while x < hi:
                w = wid * r.uniform(.75, 1.25)
                a, b = max(x + .004, lo), min(x + w - .004, hi)
                x += w
                if b - a < .02:
                    continue
                d = r.normal(0, .008)
                h0, h1 = thick + abs(r.normal(0, .006)), .004
                pts = [(a, v0 + d, h0), (b, v0 + d + r.normal(0, .004), h0), (b, ext, h1), (a, ext, h1),
                       (a, v0 + d, -.02), (b, v0 + d, -.02)]
                V += [p0 + u * s + v * t + n * z for s, t, z in pts]
                F += [(k, k + 1, k + 2, k + 3), (k + 4, k + 5, k + 1, k)]
                c = tone * (1 + r.normal(0, .13))
                w_ = r.normal(0, .03)
                T += [(c * (1 + w_), c, c * (1 - w_)), (c * .35,) * 3]
                k += 6
        m.add(V, F, self.mat, np.clip(T, .1, 2))
        return u, v, n

    def cap(self, a, b, up=(0, 0, 1), w=.2):
        """棟・隅棟の押さえ"""
        self.m.beam(np.asarray(a, float) + np.asarray(up) * .03, np.asarray(b, float) + np.asarray(up) * .03, w, .07,
                    self.trim, .62)

    def board(self, a, b, w=.24, t=.06, out=(0, -1, 0)):
        """破風板・鼻隠し。w=見付けの高さ"""
        self.m.beam(a, b, t, w, self.trim, self.m.jitter(.05), up=np.cross(unit(np.subtract(b, a)), out))

    def gable(self, xc, half, y0, y1, z_eave, z_ridge, side_eave=True, soffit=True, board=.24):
        """正面(-Y)に妻を見せる切妻。half は軒の出を含む"""
        L, R, T = xc - half, xc + half, (xc, z_ridge)
        self.slope((R, y0, z_eave), (R, y1, z_eave), (T[0], y1, T[1]), (T[0], y0, T[1]))
        self.slope((L, y1, z_eave), (L, y0, z_eave), (T[0], y0, T[1]), (T[0], y1, T[1]))
        self.cap((T[0], y0, T[1]), (T[0], y1, T[1]))
        for x in (L, R):
            self.board((x, y0 - .02, z_eave - .09), (T[0], y0 - .02, T[1] - .09), board)
            if soffit:                                     # 軒裏
                q = [(x, y0, z_eave - .12), (T[0], y0, T[1] - .12), (T[0], y1, T[1] - .12), (x, y1, z_eave - .12)]
                self.m.add(q if x > xc else q[::-1], [(0, 1, 2, 3)], self.trim, (.75, .72, .85))
            if side_eave:
                self.board((x, y0, z_eave - .08), (x, y1, z_eave - .08), .16, out=(1 if x > xc else -1, 0, 0))


# ------------------------------------------------------------------ 壁の部品（壁面の座標系で作る）
class Face:
    """壁面。o=左下の角（外から見て）、u=右向き。y は外向き"""

    def __init__(self, m, M, o, u):
        self.m, self.M = m, M
        self.o, self.u = np.asarray(o, float), unit(u)
        self.n = np.cross(self.u, (0, 0, 1.0))             # 外向き

    def _in(self):
        self.m.frame(self.o, self.u, zaxis=(0, 0, 1))      # ローカル: x=右, y=奥(-外), z=上

    def rect(self, x0, x1, z0, z1, out0, out1, mat, tint=None, bevel=0.0):
        """out: 壁から外への出"""
        self._in()
        self.m.box((x0, -out1, z0), (x1, -out0, z1), self.M[mat] if isinstance(mat, str) else mat, tint, bevel)
        self.m.world()

    def wood(self, x0, z0, x1, z1, w=.16, out=.05, mat="timber"):
        """木骨：2点を結ぶ材"""
        self._in()
        self.m.beam((x0, -out / 2, z0), (x1, -out / 2, z1), w, out, self.M[mat], self.m.jitter(.12), up=(0, 1, 0))
        self.m.world()

    def glass(self, x0, x1, z0, z1, depth=.05, tint=1.0):
        self._in()
        s = self.o @ self.u
        q = [(x0, depth, z0), (x1, depth, z0), (x1, depth, z1), (x0, depth, z1)]
        uv = [(x + s, z + self.o[2]) for x, _, z in q]
        self.m.add(q, [(0, 1, 2, 3)], self.M["glass"], tint, uv=np.array([uv]))
        self.m.world()

    def window(self, x0, x1, z0, z1, cols=2, rows=3, frame=.09, bar=.026, mat="frame", sill=False, tint=1.0, meet=None,
               curtain=False):
        """枠・桟・ガラスのある窓。壁に穴は開けず、枠の厚みで奥行きを出す"""
        self.glass(x0, x1, z0, z1, -.012, tint)
        if curtain:
            for a, b in ((x0, x0 + (x1 - x0) * .16), (x1 - (x1 - x0) * .2, x1)):
                self.rect(a, b, z0, z1, .012, .016, "curtain", self.m.rng.uniform(.55, .8))
        for a, b, c, d in ((x0 - frame, x1 + frame, z1, z1 + frame), (x0 - frame, x1 + frame, z0 - frame, z0),
                           (x0 - frame, x0, z0, z1), (x1, x1 + frame, z0, z1)):
            self.rect(a, b, c, d, 0, .075, mat, self.m.jitter(.1), .012)
        for i in range(1, cols):
            x = x0 + (x1 - x0) * i / cols
            self.rect(x - bar / 2, x + bar / 2, z0, z1, 0, .04, mat, .8)
        for j in range(1, rows):
            z = z0 + (z1 - z0) * j / rows
            self.rect(x0, x1, z - bar / 2, z + bar / 2, 0, .04, mat, .85)
        if meet is not None:
            z = z0 + (z1 - z0) * meet
            self.rect(x0, x1, z - .04, z + .04, 0, .06, mat, 1.1)
        if sill:
            self.rect(x0 - frame - .05, x1 + frame + .05, z0 - frame - .06, z0 - frame, 0, .14, mat, 1.0, .01)

    def french(self, x0, x1, z0, z_door, z_top, leaves=2, cols=2, rows=4, tint=1.0, trans=1):
        """フランス窓：格子の開き戸＋上の欄間"""
        f = .07
        self.rect(x0, x1, z_door, z_door + .1, 0, .10, "frame", self.m.jitter(.08), .01)
        self.rect(x0, x1, z_top, z_top + .07, 0, .10, "frame", .8, .01)
        for x in (x0, x1):
            self.rect(x - .04, x + .04, z0, z_top + .07, 0, .09, "frame", self.m.jitter(.1), .01)
        w = (x1 - x0) / trans
        for i in range(trans):
            self.glass(x0 + w * i, x0 + w * (i + 1), z_door + .1, z_top, -.012, tint * .9)
            if i:
                self.rect(x0 + w * i - .03, x0 + w * i + .03, z_door + .1, z_top, 0, .07, "frame")
        w = (x1 - x0) / leaves
        for i in range(leaves):
            a, b = x0 + w * i + .015, x0 + w * (i + 1) - .015
            self.glass(a, b, z0 + .1, z_door, -.012, tint)
            j = self.m.jitter(.12)
            self.rect(a, a + f, z0, z_door, 0, .065, "frame", j, .008)
            self.rect(b - f, b, z0, z_door, 0, .065, "frame", j, .008)
            self.rect(a, b, z_door - .1, z_door, 0, .065, "frame", j, .008)
            self.rect(a, b, z0, z0 + .2, 0, .065, "frame", j, .008)
            for c in range(1, cols):
                x = a + f + (b - a - 2 * f) * c / cols
                self.rect(x - .012, x + .012, z0 + .2, z_door - .1, 0, .035, "frame", .75)
            for c in range(1, rows):
                z = z0 + .2 + (z_door - z0 - .3) * c / rows
                self.rect(a + f, b - f, z - .012, z + .012, 0, .035, "frame", .8)


def wall(m, M, pts, mat="plaster", tint=None):
    m.poly(pts, M[mat], tint)


# ------------------------------------------------------------------ 煙突
def chimney(m, M, x0, x1, y0, y1, z0, z1, flue=True, course=.2, length=.42, taper=.0, cap=.5):
    """レンガを1個ずつ積んだ煙突"""
    r = m.rng
    m.box((x0 + .02, y0 + .02, z0), (x1 - .02, y1 - .02, z1), M["mortar"])
    n = int((z1 - z0) / course)
    c = (z1 - z0) / n
    for k in range(n):
        z = z0 + k * c
        g = taper * (1 - k / n)
        a0, a1, b0, b1 = x0 - g, x1 + g, y0 - g, y1 + g
        off = 0 if k % 2 else length / 2
        shade = 1 + r.normal(0, .04)
        for (lo, hi, fix, ax, sg) in ((a0, a1, b0, 0, -1), (a0, a1, b1, 0, 1), (b0, b1, a0, 1, -1), (b0, b1, a1, 1, 1)):
            t = lo - off
            while t < hi:
                p, q = max(t, lo), min(t + length, hi)
                t += length
                if q - p < .03:
                    continue
                j = r.uniform(-.008, .012)
                tint = np.clip(shade * (1 + r.normal(0, .14)) * np.array([1 + r.normal(0, .05), 1, 1 - r.normal(0, .05)]), .4, 1.6)
                e = .012
                A = [0, 0, z + .011]
                B = [0, 0, z + c - .011]
                A[ax], B[ax] = p + (e if p > lo else 0), q - (e if q < hi else 0)
                A[1 - ax], B[1 - ax] = fix - sg * .05, fix + sg * j
                m.box(A, B, M["brick"], tint, bevel=.008)
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    for a, b, o, t in ((0, .3 * cap, .06, .75), (.3 * cap, .55 * cap, .12, .65), (.55 * cap, .8 * cap, .2, .7),
                       (.8 * cap, cap, .26, .8)):
        m.box((cx - hx - o, cy - hy - o, z1 + a), (cx + hx + o, cy + hy + o, z1 + b), M["trim"], t * .7, bevel=.02)
    if flue:
        z = z1 + cap
        m.lathe([(.26, z), (.25, z + .1), (.21, z + .14), (.21, z + 1.0), (.24, z + 1.02), (.24, z + 1.06)], M["flue"], (cx - .1, cy, 0), 14)
        m.lathe([(.15, z + 1.06), (.36, z + 1.12), (.38, z + 1.16), (.2, z + 1.26), (.02, z + 1.32)], M["flue"], (cx - .1, cy, 0), 14, .7)


# ------------------------------------------------------------------ 壁の蔦
def creeper(m, M, o, u, w, h, roots, leaves=9, up=True, seed_len=(1.5, 3.5), mask=None, thick=.017):
    """壁を這う蔦：枝分かれする茎と、まばらな小さい葉。o=壁の左下 u=右向き"""
    r = m.rng
    o, u = np.asarray(o, float), unit(u)
    n = np.cross(u, (0, 0, 1.0))
    P, S = [], []

    def ok(x, z):
        return -.05 < x < w + .05 and -.1 < z < h + .1 and (mask is None or mask(x, z))

    def grow(x, z, a, L, rad, depth):
        pts = [(x, z)]
        k = max(3, int(L / .16))
        for i in range(k):
            a += r.normal(0, .38)
            a += (math.pi / 2 * (1 if up else -1) - a) * .10
            x, z = x + L / k * math.cos(a), z + L / k * math.sin(a)
            if not ok(x, z):
                break
            pts.append((x, z))
            if depth > 0 and r.random() < .42:
                grow(x, z, a + r.choice((-1, 1)) * r.uniform(.5, 1.2), L * r.uniform(.35, .7), rad * .62, depth - 1)
            for _ in range(r.poisson(leaves * L / k)):
                P.append(o + u * (x + r.normal(0, .06)) + np.array([0, 0, z + r.normal(0, .05)]) + n * r.uniform(.03, .1))
                S.append(r.uniform(.04, .095))
        if len(pts) > 1:
            q = np.array([o + u * a_ + np.array([0, 0, b_]) + n * .02 for a_, b_ in pts])
            m.tube(q, np.linspace(rad, rad * .55, len(q)), M["vine"], 4, tint=m.jitter(.2), smooth=False, caps=False)

    for x, z, L in roots:
        for _ in range(2):
            grow(x + r.normal(0, .1), z, math.pi / 2 * (1 if up else -1) + r.normal(0, .5), L, thick, 3)
    if P:
        c = len(P)
        put_leaves(m, "mini", M["leaf_olive"], np.array(P), n + r.normal(0, .5, (c, 3)) + (0, 0, .3),
                   np.array([0, 0, -1.0]) + r.normal(0, .7, (c, 3)), np.array(S),
                   np.stack([np.clip(r.normal(.55, .22, c), 0, 1), r.random(c), r.random(c)], 1))


# ------------------------------------------------------------------ 本体
def build(M, coll, root=None):
    X, Y = (1, 0, 0), (0, 1, 0)
    Xm, Ym = (-1, 0, 0), (0, -1, 0)
    w = Mesh(seed=100)
    f = Mesh(seed=101)                                   # 窓と木骨
    rf = Mesh(seed=102)
    R = Roof(rf, M)
    v = Mesh(seed=103)                                   # 蔦
    F = lambda o, u: Face(f, M, o, u)

    # ---- 主屋 ----
    Lx = -26.5
    w.box((-26.4, .02, COURT), (-.02, DEPTH, 0), M["plaster"], .8)
    wall(w, M, [(-26.4, 0, 0), (0, 0, 0), (0, 0, EAVE), (-26.4, 0, EAVE)])
    wall(w, M, [(0, 0, 0), (0, DEPTH, 0), (0, DEPTH, EAVE), (0, DEPTH / 2, RIDGE - .1), (0, 0, EAVE)])
    wall(w, M, [(0, DEPTH, 0), (-26.4, DEPTH, 0), (-26.4, DEPTH, EAVE), (0, DEPTH, EAVE)])
    e, yc = .55, DEPTH / 2
    k = (RIDGE - EAVE) / yc
    ze = EAVE - e * k
    R.slope((-17.0, -e, ze), (.55, -e, ze), (.55, yc, RIDGE), (-17.0, yc, RIDGE))
    R.slope((.55, DEPTH + e, ze), (-17.0, DEPTH + e, ze), (-17.0, yc, RIDGE), (.55, yc, RIDGE))
    R.cap((-17, yc, RIDGE), (.6, yc, RIDGE))
    R.board((-9.5, -e - .02, ze - .06), (.55, -e - .02, ze - .06), .2)
    for s, yy in ((-1, -e), (1, DEPTH + e)):
        R.board((.57, yy, ze - .1), (.57, yc, RIDGE - .1), .26, out=X)
        q = [(0, yy, ze - .12), (.55, yy, ze - .12), (.55, yc, RIDGE - .12), (0, yc, RIDGE - .12)]
        rf.add(q if s > 0 else q[::-1], [(0, 1, 2, 3)], M["trim"], (.8, .75, .95))
    rf.add([(-12, 0, ze - .1), (.55, 0, ze - .1), (.55, -e, ze - .1), (-12, -e, ze - .1)], [(0, 1, 2, 3)], M["trim"],
           (.85, .8, 1.0))
    # 正面の壁と右妻の木骨
    a = F((-12, 0, 0), X)
    a.rect(11.86, 12.0, 0, EAVE, 0, .06, "timber")
    b = F((0, 0, 0), Y)
    for x in (.08, 1.0, 2.0):
        b.wood(x, 0, x, EAVE + (x + .2) * k * .92, .17)
    b.wood(0, 5.0, 2.0, 5.0, .15)
    b.wood(yc, EAVE + 1.4, yc, RIDGE - .3, .16)
    b.wood(yc, EAVE + 1.5, DEPTH - .7, EAVE + 1.0, .12)
    creeper(v, M, (0, 0, 2.6), Y, 2.0, 5.2, [(.3, 0, 4.5), (.6, 0, 4.0), (1.4, 0, 4.6), (1.75, 0, 4.2), (1.2, .2, 4.0)], 5)
    creeper(v, M, (-4.6, 0, 2.6), X, 4.5, 3.1, [(1.5, .2, 2.5), (2.3, .1, 3.2), (3.0, 0, 3.0), (3.7, 0, 3.0), (4.1, 0, 2.6)], 10)

    # ---- 屋根窓3つ ----
    for xc in (-8.2, -5.42, -2.66):
        zf = EAVE + .55 * k + .06
        yf = .55
        d = F((xc - .82, yf, zf - .45), X)
        w.box((xc - .82, yf, zf - .5), (xc + .82, yf + 1.9, zf + .85), M["plaster"], 1.0)
        d.window(.36, 1.28, .52, 1.12, 4, 2, .09, .028, "frame_light")
        for xx in (.0, 1.42):
            d.rect(xx, xx + .22, .0, 1.32, 0, .05, "frame_light", 1.5, .01)
        z1 = zf + .88
        R.slope((xc - 1.06, yf - .16, z1), (xc + 1.06, yf - .16, z1), (xc + 1.06, yf + 1.75, z1 + .5), (xc - 1.06, yf + 1.75, z1 + .5),
                row=.2)
        R.board((xc - 1.06, yf - .18, z1 - .07), (xc + 1.06, yf - .18, z1 - .07), .17)
        for s in (-1, 1):
            R.board((xc + s * 1.06, yf - .16, z1 - .07), (xc + s * 1.06, yf + 1.7, z1 + .42), .15, out=(s, 0, 0))

    # ---- 大きな切妻 ----
    gx, gw, gy = -13.4, 3.55, -.8
    half, za, zf = 4.0, 10.85, 6.0
    sl = (za - zf) / half
    top = za - .12 - .0
    w.box((gx - gw, gy + .02, COURT), (gx + gw, 1.0, 0), M["plaster"], .8)
    wall(w, M, [(gx - gw, gy, 0), (gx + gw, gy, 0), (gx + gw, gy, za - gw * sl), (gx, gy, top), (gx - gw, gy, za - gw * sl)])
    wall(w, M, [(gx + gw, gy, 0), (gx + gw, 1, 0), (gx + gw, 1, 6.5), (gx + gw, gy, 6.5)])
    wall(w, M, [(gx - gw, 1, 0), (gx - gw, gy, 0), (gx - gw, gy, 6.5), (gx - gw, 1, 6.5)])
    R.gable(gx, half, gy - .55, 4.6, zf, za, board=.3)
    g = F((gx - gw, gy, 0), X)
    W = 2 * gw
    n = 5                                                # 縦長の大窓
    for i in range(n):
        x0 = .34 + i * (W - .68) / n
        x1 = x0 + (W - .68) / n
        g.glass(x0, x1, 3.05, 5.85, -.012, w.rng.uniform(.8, 1.05))
    for i in range(n + 1):
        x = .34 + i * (W - .68) / n
        g.rect(x - .06, x + .06, 2.95, 5.95, 0, .10, "frame_light", f.jitter(.1), .012)
    g.rect(.2, W - .2, 5.85, 6.0, 0, .12, "frame_light", 1.0, .012)
    g.rect(.2, W - .2, 2.88, 3.05, 0, .14, "frame_light", .95, .012)
    g.rect(0, .22, 0, 6.0, 0, .05, "frame_light", 1.1)
    g.rect(W - .22, W, 0, 6.0, 0, .05, "frame_light", 1.1)
    zs = lambda x: za - .25 - abs(x - gw) * sl
    g.wood(.25, 6.52, W - .25, 6.52, .22)
    g.wood(1.05, 7.75, W - 1.05, 7.75, .17)
    for x in (gw - .95, gw + .75):
        g.wood(x, 6.5, x, zs(x), .17)
    g.wood(gw - .95, 9.45, gw + .75, 9.45, .15)
    g.window(gw - .62, gw + .42, 7.98, 9.25, 3, 4, .11, .03, "frame_light", True)
    creeper(v, M, (gx - gw, gy, 6.0), X, W, 4.6,
            [(4.6, 0, 3.4), (5.2, .1, 2.6), (5.9, 0, 1.4), (3.0, .3, 1.4), (1.8, .2, 1.0), (4.2, 1.5, 2.2)], 9,
            mask=lambda x, z: z < 4.4 - abs(x - gw) * sl)
    creeper(v, M, (gx - gw, gy, 1.7), X, W, 1.2, [(1.0, 0, 1.3), (2.6, 0, 1.2), (4.4, 0, 1.4), (6.0, 0, 1.4)], 17)
    creeper(v, M, (gx + gw, gy, .3), Y, .9, 5.6, [(.2, 0, 4.0), (.5, 1, 4.0), (.7, 2, 3.5)], 16)

    # ---- 中央の低い切妻（1階いっぱいのフランス窓）----
    sx, sw, sy = -2.6, 4.25, -2.5
    half, za, zf = 4.95, 5.85, 2.55
    sl = (za - zf) / half
    w.box((sx - sw, sy + .02, COURT), (sx + sw, 0, 0), M["coping"], .7)
    wall(w, M, [(sx - sw, sy, 0), (sx + sw, sy, 0), (sx + sw, sy, za - sw * sl), (sx, sy, za - .1), (sx - sw, sy, za - sw * sl)])
    wall(w, M, [(sx - sw, 0, 0), (sx - sw, sy, 0), (sx - sw, sy, 3), (sx - sw, 0, 3)], tint=.95)
    R.gable(sx, half, sy - .62, .3, zf, za, board=.27)
    s = F((sx - sw, sy, 0), X)
    W = 2 * sw
    for i in range(4):
        x0, x1 = .28 + i * (W - .5) / 4, .28 + (i + 1) * (W - .5) / 4
        s.french(x0 + .1, x1 - .1, 0, 1.92, 2.42, 2, 2, 4, f.rng.uniform(.75, .95))
    for i in range(5):
        x = .28 + i * (W - .5) / 4
        s.rect(x - .075, x + .075, 0, 2.62, 0, .16, "frame_light", 1.35, .015)
    s.rect(-.1, .2, 0, 2.6, 0, .12, "plaster", 1.0)
    s.rect(-.05, W + .05, 2.5, 2.68, 0, .15, "timber", .9, .012)
    zs = lambda x: za - .3 - abs(x - sw) * sl
    s.wood(1.0, 3.12, W - 1.0, 3.12, .15)
    s.wood(1.9, 4.52, W - 1.9, 4.52, .14)
    for x in (sw - 1.35, sw + .02, sw + 1.35):
        s.wood(x, 3.12, x, zs(x), .15)
    s.window(sw - 1.08, sw - .32, 3.4, 4.3, 3, 4, .11, .026, "frame_light")
    s.window(sw + .32, sw + 1.08, 3.4, 4.3, 3, 4, .11, .026, "frame_light")
    creeper(v, M, (sx - sw, sy, 2.6), X, W, 3.2,
            [(2.0, 0, 1.2), (3.2, .1, 1.2), (4.6, 0, 1.6), (5.6, 0, 2.6), (6.2, 0, 2.2), (7.0, 0, 1.4), (6.0, .4, 2.0),
             (5.0, .2, 1.8), (2.4, .8, 1.6), (3.4, 1.7, 1.2), (1.2, 0, .8), (4.0, 0, .8), (7.4, 0, .9)], 9, mask=lambda x, z: z < 3.0 - abs(x - sw) * sl)

    # ---- サンルーム（角を落とした平屋）と、その上の2階 ----
    ya, za2 = -2.2, 2.85
    c0, c1 = (4.5, ya), (6.7, 0.0)
    foot = [(sx + sw + .05, ya), c0, c1, (6.7, 7.4)]
    for i, (p, q) in enumerate(zip(foot[:-1], foot[1:])):
        L = math.dist(p, q)
        u = ((q[0] - p[0]) / L, (q[1] - p[1]) / L, 0)
        wall(w, M, [(*p, COURT), (*q, COURT), (*q, za2), (*p, za2)], "timber", .55)
        a = F((*p, 0), u)
        nb = {0: 1, 1: 1, 2: 2}[i]
        for j in range(nb):
            x0, x1 = .28 + j * (L - .3) / nb, (j + 1) * (L - .3) / nb
            a.french(x0, x1, 0, 1.98, 2.5, 2, 3 if i != 2 else 3, 4, .95, 2)
        for x in (.1, L - .1):
            a.rect(x - .13, x + .13, 0, za2, 0, .05, "timber", .8, .01)
        creeper(v, M, (*p, .2), u, .5, 2.6, [(.05, 0, 2.6), (.15, 0, 2.2)], 13)
        creeper(v, M, (*p, 2.55), u, L, .35, [(x, .1, .5) for x in np.arange(.2, L, .5)], 14)
    # 2階：正面・角・側面
    zt = 5.6
    up = [(.05, .7), (3.5, .7), (5.75, 2.95), (5.75, 8.2)]
    for i, (p, q) in enumerate(zip(up[:-1], up[1:])):
        L = math.dist(p, q)
        u = ((q[0] - p[0]) / L, (q[1] - p[1]) / L, 0)
        wall(w, M, [(*p, 2.6), (*q, 2.6), (*q, zt), (*p, zt)], "timber" if i else "plaster", .75 if i else .9)
        a = F((*p, 0), u)
        if i == 0:
            a.window(1.35, 3.1, 3.75, 5.1, 2, 1, .12, .1, "frame", curtain=True, meet=.68)
            a.rect(1.35, 3.1, 4.2, 4.26, 0, .05, "frame")
            a.wood(.95, 2.6, .95, zt, .16)
        elif i == 1:
            a.window(.5, 2.72, 3.72, 5.0, 6, 4, .1, .028, "frame", curtain=True)
            a.rect(1.55, 1.67, 3.7, 5.0, 0, .08, "frame", .95, .01)
            a.window(.5, 2.72, 5.14, 5.38, 2, 1, .07, .08, "frame")
            for x in (.12, L - .12):
                a.rect(x - .16, x + .16, 2.6, zt, 0, .05, "timber", .8)
        else:
            a.window(.6, 1.7, 3.8, 5.2, 2, 2, .1, .06, "frame")
            a.window(2.6, 4.2, 3.8, 5.2, 3, 2, .1, .05, "frame")
        creeper(v, M, (*p, 2.9), u, .45, 2.6, [(.1, 0, 2.6), (.25, 0, 2.2)], 14)
        creeper(v, M, (*p, 5.15), u, L, .5, [(x, .2, .6) for x in np.arange(.2, L, .6)], 10)
    # サンルームのスカート屋根（隅棟つき）
    o = .42
    lo = [(1.55, ya - o), (4.5 + o * .41, ya - o), (6.7 + o, -o * .41), (6.7 + o, 7.8)]
    hi = [(.0, .7), (3.5, .7), (5.75, 2.95), (5.75, 7.8)]
    for i in range(3):
        R.slope((*lo[i], za2), (*lo[i + 1], za2), (*hi[i + 1], 3.85), (*hi[i], 3.85), row=.2, wid=.24)
        n_ = unit(np.cross(np.subtract((*lo[i + 1], 0), (*lo[i], 0)), (0, 0, 1)))
        R.board((*lo[i], za2 - .08), (*lo[i + 1], za2 - .08), .2, .08, out=n_)
        q = [(*lo[i], za2 - .16), (*foot[min(i, 3)], za2 - .16), (*foot[i + 1], za2 - .16), (*lo[i + 1], za2 - .16)]
        rf.add(q, [(0, 1, 2, 3)], M["trim"], (.6, .55, .65))
    for i in (0, 1, 2):
        R.cap((*lo[i], za2 + .03), (*hi[i], 3.88), w=.24)
    # 2階の屋根：片流れ＋正面の三角の壁
    A0, P0, F0 = (0, 2.0, 7.9), (5.35, .28, 5.72), (-.0, .28, 5.72)
    B0, R0 = (0, 8.6, 7.9), (6.2, 8.6, 5.55)
    P1 = (6.2, 1.2, 5.6)
    wall(w, M, [F0, (5.2, .32, 5.72), A0], "plaster", .62)
    R.slope(P1, R0, B0, A0)
    R.slope(P0, P1, A0, A0, row=.3)
    R.board((0, .24, 5.68), P0, .2)
    R.board(P0, P1, .2, out=(.7, -.7, 0))
    R.board((6.24, 1.2, 5.55), (6.24, 8.6, 5.5), .2, out=X)
    R.board(A0, (5.35, .26, 5.8), .2, .1, out=(0, -1, .3))
    rf.add([(0, .28, 5.6), (0, 1.5, 5.6), (6.2, 8.6, 5.5), (6.2, 1.2, 5.5), (5.35, .28, 5.6)], [(0, 1, 2, 3, 4)], M["trim"],
           (.55, .5, .62))
    creeper(v, M, (0, .3, 5.8), X, 3.6, 1.6, [(.5, 0, 2.2), (1.2, 0, 2.2), (2.0, 0, 1.8), (2.7, 0, 1.4)], 7,
            mask=lambda x, z: z < 1.7 * (1 - x / 4.2))

    # ---- 塔 ----
    x0, x1, y0, y1, zt = -16.95, -13.35, 3.3, 6.75, 12.05
    w.box((x0, y0, 6), (x1, y1, zt), M["plaster"], .95)
    for o_, u, L in (((x0, y0, 0), X, x1 - x0), ((x1, y0, 0), Y, y1 - y0), ((x1, y1, 0), Xm, x1 - x0), ((x0, y1, 0), Ym, y1 - y0)):
        a = F(o_, u)
        for x in (.11, L - .11):
            a.wood(x, 8, x, zt, .24, .07)
        a.wood(0, zt - .16, L, zt - .16, .3, .08)
        a.wood(0, 9.55, L, 9.55, .18, .06)
        for x in (L * .24, L * .78):
            a.wood(x, 9.5, x, zt - .2, .13)
        a.window(L * .24 + .16, L * .78 - .16, 9.82, 11.5, 1, 1, .1, .05, "frame", meet=.52, tint=1.15)
    tc = ((x0 + x1) / 2, (y0 + y1) / 2)
    o = .85
    C = [(x0 - o, y0 - o), (x1 + o, y0 - o), (x1 + o, y1 + o), (x0 - o, y1 + o)]
    ap, ez = (*tc, 15.45), 11.95
    for i in range(4):
        p, q = C[i], C[(i + 1) % 4]
        R.slope((*p, ez), (*q, ez), ap, ap)
        R.cap((*p, ez), ap, w=.13)
        n_ = unit(np.cross(np.subtract((*q, 0), (*p, 0)), (0, 0, 1)))
        R.board((*p, ez - .07), (*q, ez - .07), .17, .08, out=n_)
        R.m.add([(*p, ez - .13), (*tc, ez - .02), (*q, ez - .13)], [(0, 1, 2)], M["trim"], (.8, .75, .95))
        for t in np.linspace(.08, .92, 5):                 # 雪止めの金具
            z = np.array((*p, ez)) * (1 - t) + np.array((*q, ez)) * t
            z = z + (np.array(ap) - z) * .13
            R.m.beam(z, z + n_ * .1 + (0, 0, .2), .03, .03, M["trim"], .6)
        t0, t1 = (np.array((*c, ez)) + (np.array(ap) - np.array((*c, ez))) * .13 + n_ * .08 + (0, 0, .17) for c in (p, q))
        R.m.beam(t0, t1, .035, .035, M["trim"], .6)
    R.m.lathe([(.09, 15.4), (.05, 15.55), (.02, 15.7)], M["trim"], (*tc, 0), 8, .6)

    # ---- 煙突 ----
    ch = Mesh(seed=104)
    chimney(ch, M, -20.25, -17.95, -1.0, .8, COURT, 13.4, taper=.1)
    back = Mesh(seed=131)
    chimney(back, M, -4.75, -3.25, 3.15, 4.4, 8.6, 10.7, cap=.34, course=.19, length=.38)
    creeper(v, M, (-20.25, -1.02, 3), X, 2.3, 10, [(1.9, 0, 5), (2.1, 3, 3)], 5)
    creeper(v, M, (-17.93, -1.0, 3), Y, 1.8, 10, [(.3, 0, 5), (1.2, 0, 3)], 6)

    # ---- 左の棟とつなぎ ----
    lx, lw, ly = -29.0, 2.45, -1.0
    w.box((lx - lw, ly, COURT), (lx + lw, 9, 6.4), M["plaster"], .85)
    wall(w, M, [(lx - lw, ly, 6.3), (lx + lw, ly, 6.3), (lx, ly, 10.0)], tint=.85)
    R.gable(lx, 3.0, ly - .5, 9.3, 5.85, 10.35)
    a = F((lx - lw, ly, 0), X)
    a.wood(0, 6.35, 2 * lw, 6.35, .2)
    a.wood(lw, 6.3, lw, 9.7, .16)
    a.window(.9, 1.9, 3.8, 5.3, 2, 3, .1, .04)
    a.window(3.0, 4.0, 3.8, 5.3, 2, 3, .1, .04)
    creeper(v, M, (lx - lw, ly, 0), X, 2 * lw, 9, [(.8, 0, 5), (2.2, 0, 6), (3.6, 0, 6), (4.4, 0, 5)], 6,
            mask=lambda x, z: z < 6 + max(0, 3.4 - abs(x - lw) * 1.45))
    R.slope((-26.3, -.45, 6.0), (-17.0, -.45, 6.0), (-17.0, 3.4, 9.1), (-26.3, 3.4, 9.1))
    R.board((-26.3, -.47, 5.93), (-17.0, -.47, 5.93), .2)
    R.cap((-26.3, 3.4, 9.1), (-17, 3.4, 9.1))
    R.slope((-17.0, 8.0, 5.6), (-26.3, 8.0, 5.6), (-26.3, 3.4, 9.1), (-17.0, 3.4, 9.1))
    creeper(v, M, (-26.3, 0, 3), X, 6, 3, [(x, 0, 3) for x in (.5, 1.5, 2.5, 3.5, 5)], 5)

    # ---- 玄関ポーチ ----
    px0, px1, py0, py1 = -23.6, -11.4, -4.3, -.9
    w.box((px0 - .25, py0 - .25, 2.92), (px1, py1, 3.10), M["frame_light"], .95, bevel=.03)
    w.box((px0 - .1, py0 - .1, 2.62), (px1, py1, 2.92), M["frame_light"], .8, bevel=.02)
    for x in (px0 + .2, px0 + 2.6, -18.9, -16.2):
        for y in ((py0 + .2,) if x > -23 else (py0 + .2, py1 - .3)):
            w.lathe([(.24, 0), (.24, .18), (.18, .22), (.165, 2.35), (.21, 2.42), (.24, 2.5), (.24, 2.63)], M["frame_light"],
                    (x, y, 0), square=True, tint=.95)
    w.box((-13.6, py0 + .5, COURT), (px1, py1, 2.62), M["plaster"], .55)
    d = F((-19.0, -.96, 0), X)                             # アーチの玄関扉
    d.rect(0, 2.2, 0, 2.5, 0, .05, "timber", .8)
    d.french(.25, 1.95, 0, 1.6, 2.3, 2, 2, 3, .8, 3)

    obs = [w.to_object("Mansion_Walls", coll, root), f.to_object("Mansion_Windows_Timber", coll, root),
           rf.to_object("Mansion_Roof", coll, root), ch.to_object("Mansion_Chimneys", coll, root),
           v.to_object("Mansion_Ivy", coll, root), back.to_object("Mansion_Chimney_Back", coll, root)]
    return obs


def terrace(M, coll, root=None, left=-26.0, yf=-6.0, x_corner=6.8, steps=(-2.4, 1.76), depth=16.0, back=(0, 9, 0), ends=None):
    """前庭に面した石積みのテラスと階段。left〜x_corner=左右の端、steps=階段の左右、back=床の奥の端（階段の正面・右・左）、
    ends=(左の石積みの奥行き, 右奥の石積みの長さ)。None なら左と奥には積まない"""
    m = Mesh(seed=110)
    r = m.rng
    s0, s1 = steps
    X = (1, 0, 0)

    def rubble(o, u, L, z0, z1):
        """薄い割り石の乱れ積み"""
        m.frame(o, u)
        m.box((0, .06, z0 - .3), (L, .4, z1), M["dark"])
        z = z0 - .1
        while z < z1 - .02:
            h = min(r.uniform(.055, .125), z1 - z)
            x = -r.uniform(0, .3)
            while x < L:
                wd = r.uniform(.18, .62)
                a, b = max(x, 0), min(x + wd, L)
                x += wd
                if b - a > .04:
                    m.box((a + .006, r.uniform(-.045, .03), z + .005), (b - .006, .3, z + h - .005), M["rubble"], m.jitter(.3, .06),
                          bevel=.014)
            z += h
        m.world()

    def coping(o, u, L, z, dep=.62, h=.28):
        m.frame(o, u)
        x = 0
        while x < L - .01:
            b = min(x + r.uniform(.7, 1.3), L)
            m.box((x + .004, -.09 + r.uniform(-.012, .012), z - h), (b - .004, dep, z + r.uniform(-.008, .012)), M["coping"],
                  m.jitter(.14, .04), bevel=.03)
            x = b
        m.world()

    for (o, u, L) in (((s1, yf, 0), X, x_corner - s1), ((left, yf, 0), X, s0 - left), ((x_corner, yf, 0), (0, 1, 0), depth)):
        rubble(o, u, L, COURT, -.26)
        coping(o, u, L, 0.0)
    for (o, u, L) in () if ends is None else (((left, yf + ends[0], 0), (0, -1, 0), ends[0]), ((x_corner, yf + depth, 0), (-1, 0, 0), ends[1])):
        rubble(o, u, L, COURT, -.26)
        coping(o, u, L, 0.0)
    # 階段の脇の壁
    rubble((s0, yf, 0), (0, 1, 0), 1.6, COURT, -.26)
    coping((s0, yf, 0), (0, 1, 0), 1.6, 0, .4)
    rubble((s1, yf + 1.6, 0), (0, -1, 0), 1.6, COURT, -.26)
    n = 5
    for i in range(n):
        z = COURT + (i + 1) * 1.3 / (n + 1)
        y = yf - .1 + i * .36
        x = s0 + .02
        while x < s1:
            b = min(x + r.uniform(.9, 1.7), s1)
            m.box((x, y, z - .3), (b - .01, y + .9, z + r.uniform(-.01, .01)), M["coping"], m.jitter(.12), bevel=.025)
            x = b
    # 床
    m.box((s0, yf + 1.7, -.5), (s1, back[0], -.02), M["coping"], .85)
    m.box((s1, yf + .5, -.5), (x_corner - .3, back[1], -.03), M["soil_dry"], (0, .5, 0))
    m.box((left, yf + .5, -.5), (s0, back[2], -.03), M["soil_dry"], (0, .5, 0))
    return m.to_object("Terrace", coll, root)
