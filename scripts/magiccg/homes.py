# -*- coding: utf-8 -*-
"""町に並べる建物の原型：一戸建て・集合住宅・商店・ビル。

原型は敷地ごと作る。敷地の座標は、前の道に接する辺の真ん中が原点、x=間口、y=奥行き（前の道は -y 側）、z=0 が敷地の高さ。
敷地の土台は下へ深くのばしてあり、坂では石垣（擁壁）として見える。参考画像の場所の近くでは、同じ部品を一軒ずつ置く。
"""

import math

import numpy as np

from .kit import srgb
from .townkit import CARS, WHITE, aircon, car

LOT = (12.0, 15.0)                                        # 一戸建ての敷地


class Face:
    """外壁の1面。left・right=外から見た左右のはし。その面の上に窓や扉を置く"""

    def __init__(self, a, b):
        self.a, self.L = np.asarray(a, float), math.dist(a, b)
        self.t = (np.asarray(b, float) - self.a) / self.L
        self.n = np.array([self.t[1], -self.t[0]])

    def p(self, u, z, out=0.0):
        q = self.a + self.t * u + self.n * out
        return np.array([q[0], q[1], z])

    def box(self, m, u0, u1, z0, z1, o0, o1, mat, tint=None, bevel=0.0):
        keep = m.R, m.T
        m.frame(m.R @ self.p(0, 0) + m.T, m.R @ np.array([*self.t, 0]))
        m.box((u0, -o1, z0), (u1, -o0, z1), mat, tint, bevel)
        m.R, m.T = keep

    def pane(self, m, u0, u1, z0, z1, out, mat, tint=None):
        m.quad([self.p(u0, z0, out), self.p(u1, z0, out), self.p(u1, z1, out), self.p(u0, z1, out)], mat, tint)


def faces(x0, y0, x1, y1):
    """箱の4面：前・右・後ろ・左"""
    return Face((x0, y0), (x1, y0)), Face((x1, y0), (x1, y1)), Face((x1, y1), (x0, y1)), Face((x0, y1), (x0, y0))


def window(m, T, f, u, z, w, h, frame="alu", kind="slide", sill=True, curtain=None):
    """窓。u=中心、z=下のはし。kind: slide=引き違い fix=はめ殺し slit=縦長 shutter=雨戸の戸袋つき"""
    r = m.rng
    u0, u1, z1 = u - w / 2, u + w / 2, z + h
    k = .045
    f.pane(m, u0, u1, z, z1, .012, T["pane"], (r.random() if curtain is None else curtain, r.random(), .5))
    for a, b, c, d in ((u0 - k, u1 + k, z1 - .01, z1 + k), (u0 - k, u1 + k, z - k, z + .01), (u0 - k, u0 + .01, z, z1), (u1 - .01, u1 + k, z, z1)):
        f.box(m, a, b, c, d, 0, .055, T[frame])
    if kind in ("slide", "shutter"):
        n = 2 if w < 2.3 else 4
        for i in range(1, n):
            f.box(m, u0 + w * i / n - .022, u0 + w * i / n + .022, z, z1, .01, .035, T[frame])
    if h > 1.7 and kind != "fix":
        f.box(m, u0, u1, z + .95, z + 1.0, .01, .03, T[frame])
    if sill:
        f.box(m, u0 - k, u1 + k, z - k - .03, z - k, 0, .09, T[frame])
    if kind == "shutter":
        s = 1 if r.random() < .5 else -1
        a = u1 + k if s > 0 else u0 - k - w / 2 - .02
        f.box(m, a, a + w / 2 + .02, z - .04, z1 + .06, 0, .14, T["paint"], (.62, .60, .57), .01)


def balcony(m, T, f, u0, u1, z, d=1.0, style="panel", mat="conc_white", tint=None, h=1.1, pole=True):
    """ベランダ"""
    f.box(m, u0, u1, z - .14, z, 0, d, T["conc_white"], .9)
    if style == "panel":
        f.box(m, u0, u1, z - .14, z + h, d - .10, d, T[mat], tint)
        f.box(m, u0, u0 + .10, z - .14, z + h, 0, d - .1, T[mat], tint)
        f.box(m, u1 - .10, u1, z - .14, z + h, 0, d - .1, T[mat], tint)
        f.box(m, u0 - .02, u1 + .02, z + h, z + h + .04, d - .13, d + .02, T["alu"])
    else:
        for a in np.arange(u0 + .04, u1 - .03, .115):
            f.box(m, a - .010, a + .010, z, z + h, d - .04, d - .02, T[style])
        for a, b in ((z + .04, z + .08), (z + h - .02, z + h + .03)):
            f.box(m, u0, u1, a, b, d - .06, d, T[style])
            f.box(m, u0, u0 + .05, a, b, 0, d, T[style])
            f.box(m, u1 - .05, u1, a, b, 0, d, T[style])
        for a in np.arange(.12, d - .05, .115):
            for c in (u0 + .025, u1 - .025):
                f.box(m, c - .010, c + .010, z, z + h, a, a + .02, T[style])
    if pole:
        for a in (.45, .7):
            m.rod(f.p(u0 + .15, z + h + .28, d * a), f.p(u1 - .15, z + h + .28, d * a), .015, T["alu"], 5)


def roof(m, T, x0, y0, x1, y1, z, kind="hip", pitch=.42, over=.5, mat="slate", axis=None, wall="siding", wt=None, thick=.15, gutter="white", tint=None):
    """屋根。z=壁の上のはし。over=軒の出、axis=棟の向き（既定は長いほう）"""
    X0, X1, Y0, Y1 = x0 - over, x1 + over, y0 - over, y1 + over
    ax = axis or ("x" if x1 - x0 >= y1 - y0 else "y")
    if ax == "y":                                         # 90°まわして、棟が x 向きの場合に直す
        keep = m.R, m.T
        m.frame(m.R @ np.array([0, 0, 0]) + m.T, m.R @ np.array([0, 1.0, 0]))
        roof(m, T, y0, -x1, y1, -x0, z, kind, pitch, over, mat, "x", wall, wt, thick, gutter, tint)
        m.R, m.T = keep
        return
    q = T[mat]
    h = (Y1 - Y0) / 2
    yc, ze = (Y0 + Y1) / 2, z - over * pitch
    zr = ze + h * pitch
    k = math.hypot(1, pitch)
    if kind == "shed":
        zr = ze + (Y1 - Y0) * pitch
        m.add([(X0, Y0, ze), (X1, Y0, ze), (X1, Y1, zr), (X0, Y1, zr)], [(0, 1, 2, 3)], q, tint, uv=[[(0, 0), (X1 - X0, 0), (X1 - X0, (Y1 - Y0) * k), (0, (Y1 - Y0) * k)]])
        m.add([(X0, Y0, ze - thick), (X1, Y0, ze - thick), (X1, Y1, zr - thick), (X0, Y1, zr - thick)], [(3, 2, 1, 0)], T["soffit"], .8)
        for a, b in (((X0, Y0, ze), (X1, Y0, ze)), ((X1, Y0, ze), (X1, Y1, zr)), ((X1, Y1, zr), (X0, Y1, zr)), ((X0, Y1, zr), (X0, Y0, ze))):
            m.add([np.array(a) - (0, 0, thick), np.array(b) - (0, 0, thick), b, a], [(0, 1, 2, 3)], T[gutter], .8)
        za, zb = z, z + (y1 - y0) * pitch
        for x, f in ((x0, 1), (x1, -1)):
            m.add([(x, y0, z), (x, y1, z), (x, y1, zb)], [(0, 1, 2)[::f]], T[wall], wt, uv=[[(0, za), (y1 - y0, za), (y1 - y0, zb)][::f]])
        m.wall((x1, y1), (x0, y1), z, zb, T[wall], wt)
        return
    a = h if kind == "hip" else 0.0
    R0, R1 = (X0 + a, yc, zr), (X1 - a, yc, zr)
    E = [(X0, Y0, ze), (X1, Y0, ze), (X1, Y1, ze), (X0, Y1, ze)]
    L, v = X1 - X0, h * k
    m.add([E[0], E[1], R1, R0], [(0, 1, 2, 3)], q, tint, uv=[[(0, 0), (L, 0), (L - a, v), (a, v)]])
    m.add([E[2], E[3], R0, R1], [(0, 1, 2, 3)], q, tint, uv=[[(0, 0), (L, 0), (L - a, v), (a, v)]])
    cap = {"kawara": .10, "slate": .05, "metal_roof": .045}.get(mat, .05)
    if kind == "hip":
        m.add([E[1], E[2], R1], [(0, 1, 2)], q, tint, uv=[[(0, 0), (2 * h, 0), (h, v)]])
        m.add([E[3], E[0], R0], [(0, 1, 2)], q, tint, uv=[[(0, 0), (2 * h, 0), (h, v)]])
        m.add([(x, y, ze - thick) for x, y, _ in E], [(3, 2, 1, 0)], T["soffit"])
        for i in range(4):
            p, s = np.array(E[i]), np.array(E[(i + 1) % 4])
            m.add([p - (0, 0, thick), s - (0, 0, thick), s, p], [(0, 1, 2, 3)], T[gutter], .85)
        for p, s in ((E[0], R0), (E[1], R1), (E[2], R1), (E[3], R0)):
            m.tube([np.array(p) + (0, 0, .01), np.array(s) + (0, 0, .02)], cap, q, 5, tint=.85 if tint is None else tint)
    else:
        for s, f in ((Y0, 1), (Y1, -1)):                  # 軒天と鼻隠し
            m.add([(X0, s, ze - thick), (X1, s, ze - thick), (X1, yc, zr - thick), (X0, yc, zr - thick)], [(0, 1, 2, 3)[::-f]], T["soffit"], .85)
            m.add([(X0, s, ze - thick), (X1, s, ze - thick), (X1, s, ze), (X0, s, ze)], [(0, 1, 2, 3)[::f]], T[gutter], .85)
            for x, g in ((X0, -1), (X1, 1)):
                m.add([(x, s, ze - thick), (x, yc, zr - thick), (x, yc, zr), (x, s, ze)], [(0, 1, 2, 3)[::f * g]], T[gutter], .8)
        zg = z + (y1 - y0) / 2 * pitch
        for x, f in ((x0, -1), (x1, 1)):                  # 妻壁
            m.add([(x, y0, z), (x, y1, z), (x, yc, zg)], [(0, 1, 2)[::f]], T[wall], wt, uv=[[(0, z), (y1 - y0, z), ((y1 - y0) / 2, zg)][::f]])
            g = Face((x, y0), (x, y1)) if f > 0 else Face((x, y1), (x, y0))
            g.box(m, (y1 - y0) / 2 - .2, (y1 - y0) / 2 + .2, zg - 1.05, zg - .75, 0, .04, T["alu"], .8)
    m.tube([np.array(R0) + (0, 0, .01), np.array(R1) + (0, 0, .01)], cap * 1.35, q, 6, tint=.8 if tint is None else tint)
    for s in (Y0, Y1):                                    # 雨どい
        m.rod((X0, s + (-.05 if s == Y0 else .05), ze - .05), (X1, s + (-.05 if s == Y0 else .05), ze - .05), .055, T[gutter], 5, tint=.9)


def flat_roof(m, T, x0, y0, x1, y1, z, h=.45, wall="stucco", wt=None, w=.18):
    """パラペットで囲んだ平らな屋上"""
    m.add([(x0, y0, z + .02), (x1, y0, z + .02), (x1, y1, z + .02), (x0, y1, z + .02)], [(0, 1, 2, 3)], T["roof_flat"], uv=[[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        m.wall(a, b, z, z + h, T[wall], wt)
        f = Face(a, b)
        m.wall(f.p(f.L - w, 0, -w)[:2], f.p(w, 0, -w)[:2], z, z + h, T[wall], wt)
        f.box(m, -.02, f.L + .02, z + h, z + h + .04, -w - .02, .03, T["alu"], .95)


def box_house(m, T, x0, y0, x1, y1, z0, z1, wall, tint=None):
    for f in faces(x0, y0, x1, y1):
        m.wall(f.a, f.p(f.L, 0)[:2], z0, z1, T[wall], tint)


def downpipe(m, T, x, y, z0, z1, mat="white"):
    m.rod((x, y, z0), (x, y, z1), .038, T[mat], 5)


def fence_cb(m, T, a, b, h=1.4, w=.13, mat="cb", tint=None, cap=True):
    """塀。a→b"""
    f = Face(a, b)
    m.wall(f.p(0, 0, w / 2)[:2], f.p(f.L, 0, w / 2)[:2], -.1, h, T[mat], tint)
    m.wall(f.p(f.L, 0, -w / 2)[:2], f.p(0, 0, -w / 2)[:2], -.1, h, T[mat], tint)
    for u in (0, f.L):
        e = [f.p(u, 0, w / 2)[:2], f.p(u, 0, -w / 2)[:2]]
        m.wall(*(e if u else e[::-1]), -.1, h, T[mat], tint)
    f.box(m, -.015, f.L + .015, h, h + (.05 if cap else .004), -w / 2 - (.015 if cap else 0), w / 2 + (.015 if cap else 0), T["conc"] if cap else T[mat], tint)


def fence_bar(m, T, a, b, h=1.1, mat="alu_dark", step=.12, z=0.0):
    """縦格子のフェンス"""
    f = Face(a, b)
    for u in np.arange(.03, f.L, step):
        f.box(m, u - .011, u + .011, z + .06, z + h, -.011, .011, T[mat])
    for c in (z + .08, z + h - .10):
        f.box(m, 0, f.L, c, c + .035, -.018, .018, T[mat])
    for u in np.r_[np.arange(0, f.L, 2.0), f.L]:
        f.box(m, u - .025, u + .025, z, z + h + .03, -.025, .025, T[mat])


def pad(m, T, top="lot", w=LOT[0], d=LOT[1], deep=7.0, side="retain", tint=None):
    """敷地の土台"""
    m.block((-w / 2, 0, -deep), (w / 2, d, 0), T[side], T[top], ttint=tint)


# ------------------------------------------------------------------ 一戸建て
def house(m, T, M, style, lot=True, parked=None, front=True):
    """一戸建て。style で形が決まり、細部は乱数でばらつく。front=False で、道に面した塀と門をはぶく"""
    r = m.rng
    W, D = LOT
    old = style in ("kawara", "old")
    frame = "alu_dark" if style in ("kawara", "gable", "old") and r.random() < .6 else ("alu" if r.random() < .6 else "white")
    wall = {"hip": "siding", "gable": "siding", "kawara": "stucco", "flat": "stucco", "shed": "siding", "old": "wood_old", "big": "stucco", "three": "siding"}[style]
    if r.random() < .3 and not old:
        wall = "tile" if style in ("flat", "three", "big") else "stucco"
    side = -1 if r.random() < .5 else 1                   # 駐車場のある側
    w, d = {"hip": (7.7, 7.6), "gable": (6.9, 8.6), "kawara": (8.4, 7.2), "flat": (7.6, 8.2), "shed": (6.4, 9.2), "old": (7.4, 7.6), "big": (9.2, 8.6), "three": (5.6, 9.4)}[style]
    w, d = w * r.uniform(.94, 1.05), d * r.uniform(.94, 1.05)
    xc = -side * (W / 2 - .85 - w / 2)
    y0 = r.uniform(3.4, 4.3) if style != "three" else 1.6
    x0, x1, y1 = xc - w / 2, xc + w / 2, min(y0 + d, D - 1.0)
    H1, H = 2.95, 5.75
    if style == "three":
        H = 8.5
    if style == "old" and r.random() < .5:
        H = 3.1
    two = None
    if wall in ("siding", "stucco") and r.random() < .45:  # 1階だけ色を変える
        two = "tile" if r.random() < .4 else wall
    if lot:
        pad(m, T, "lot" if r.random() < .55 else "yard")
    # 壁
    dark = r.uniform(.62, .9)
    if two:
        box_house(m, T, x0, y0, x1, y1, 0, H1, two, dark if two == wall else None)
        box_house(m, T, x0, y0, x1, y1, H1, H, wall)
        for f in faces(x0, y0, x1, y1):
            f.box(m, 0, f.L, H1 - .07, H1 + .07, 0, .035, T["white"], .95)
    else:
        box_house(m, T, x0, y0, x1, y1, 0, H, wall)
    for f in faces(x0, y0, x1, y1):
        f.box(m, -.02, f.L + .02, 0, .38, 0, .025, T["conc"], .9)
    F, Rr, B, Lf = faces(x0, y0, x1, y1)
    # 屋根
    rm = {"hip": "slate", "gable": "slate", "kawara": "kawara", "flat": None, "shed": "metal_roof", "old": "metal_roof", "big": "kawara", "three": "slate"}[style]
    if style in ("hip", "gable", "big") and r.random() < .35:
        rm = "kawara" if rm == "slate" else "slate"
    if style == "flat":
        flat_roof(m, T, x0, y0, x1, y1, H, .5, wall)
    else:
        kind = {"hip": "hip", "gable": "gable", "kawara": "hip" if r.random() < .6 else "gable", "shed": "shed", "old": "gable", "big": "hip", "three": "gable"}[style]
        roof(m, T, x0, y0, x1, y1, H, kind, r.uniform(.36, .50) if kind != "shed" else .16, r.uniform(.42, .62), rm, "y" if style in ("gable", "three") else None, wall)
    # 平屋の張り出しと、その屋根
    if style in ("kawara", "big", "hip", "old") and H > 4 and r.random() < .8:
        e = r.uniform(1.2, 2.0)
        ex0, ex1 = (x0, x0 + w * r.uniform(.5, .75)) if r.random() < .5 else (x1 - w * r.uniform(.5, .75), x1)
        ya = y0 - e
        if ya > 1.4:
            box_house(m, T, ex0, ya, ex1, y0, 0, 2.6, two or wall, dark if two == wall else None)
            m.add([(ex0 - .4, ya - .45, 2.45), (ex1 + .4, ya - .45, 2.45), (ex1 + .4, y0 + .02, 2.45 + (e + .45) * .36), (ex0 - .4, y0 + .02, 2.45 + (e + .45) * .36)], [(0, 1, 2, 3)], T[rm],
                  uv=[[(0, 0), (ex1 - ex0 + .8, 0), (ex1 - ex0 + .8, e + .5), (0, e + .5)]])
            m.add([(ex0 - .4, ya - .45, 2.33), (ex1 + .4, ya - .45, 2.33), (ex1 + .4, y0, 2.33), (ex0 - .4, y0, 2.33)], [(3, 2, 1, 0)], T["soffit"])
            m.box((ex0 - .4, ya - .47, 2.32), (ex1 + .4, ya - .42, 2.46), T["white"], .85)
            f = Face((ex0, ya), (ex1, ya))
            window(m, T, f, f.L * .5, .35, min(2.55, f.L - .8), 1.95, frame, "shutter" if old and f.L > 4.6 else "slide")
    # 窓
    up = [H1 + .95] if H < 7 else [H1 + .95, H1 + 3.75]
    lines = []
    for f, n in ((F, 2), (Rr, 2), (B, 3), (Lf, 2)):
        for lv, z in enumerate([1.0, *up] if H > 4 else [1.0]):
            for i in range(n):
                u = f.L * (i + .5) / n + r.uniform(-.35, .35)
                if f is F and lv == 0 and i == (1 if side > 0 else 0):
                    continue                              # 玄関の場所
                if r.random() < .14:
                    continue
                big = f in (F,) or (r.random() < .25 and f is not B)
                ww = r.choice([1.65, 1.75]) if big else r.choice([.6, .75, 1.2, 1.65])
                hh = (1.95 if lv == 0 and big else 1.15) if ww > 1 else r.choice([.75, 1.1])
                window(m, T, f, np.clip(u, ww / 2 + .3, f.L - ww / 2 - .3), .32 if hh > 1.8 else z + (.25 if hh < .9 else 0), ww, hh, frame, "shutter" if old and ww > 1.5 and r.random() < .5 else "slide", hh < 1.8)
                lines.append(u)
    # ベランダ
    if H > 4 and style not in ("old",) and r.random() < .85:
        a = r.uniform(.45, .8) * F.L
        u0 = .15 if r.random() < .5 else F.L - a - .15
        balcony(m, T, F, u0, u0 + a, H1 + .02, r.uniform(.9, 1.3), "panel" if r.random() < .6 else ("alu" if r.random() < .5 else "alu_dark"), wall if r.random() < .5 else "conc_white")
        window(m, T, F, u0 + a / 2, H1 + .1, min(a - .4, 2.5), 1.95, frame, sill=False)
        if r.random() < .4:                               # 干した布団
            q = u0 + a * r.uniform(.3, .6)
            z = H1 + 1.12
            F.box(m, q, q + .95, z - .75, z + .05, 1.0, 1.34, T["paint"], srgb(str(r.choice(["#E8E4DA", "#C9D6E2", "#E6CDD0", "#D8DEC4"]))), .03)
    # 玄関
    u = F.L - 1.15 if side > 0 else 1.15
    F.box(m, u - .55, u + .55, .18, 2.25, 0, .05, T["alu_dark"], r.uniform(.8, 1.5))
    F.box(m, u - .45, u + .45, .2, 2.2, .04, .07, T["wood_old"] if r.random() < .5 else T["alu_dark"], r.uniform(.9, 1.6))
    F.box(m, u + .28, u + .32, .95, 1.25, .07, .12, T["alu"])
    F.box(m, u - .95, u + .95, 2.42, 2.54, 0, 1.15, T["white"], .95, .01)
    F.box(m, u - .85, u + .85, 0, .16, 0, 1.2, T["conc"])
    if r.random() < .5:
        F.box(m, u + .85, u + .95, 0, 2.42, 1.0, 1.1, T["white"], .95)
    # 設備
    for f in (Rr, Lf, B)[: 2 + int(r.random() < .5)]:
        q = f.p(r.uniform(.8, f.L - .8), 0, .42)
        aircon(m, T, q, (*f.n, 0))
        m.rod(f.p(np.dot(q[:2] - f.a, f.t) + .3, .5, .05), f.p(np.dot(q[:2] - f.a, f.t) + .3, H - 1.3, .05), .035, T["white"], 5)
    for x, y in ((x0 - .05, y0 + .1), (x1 + .05, y1 - .1)):
        downpipe(m, T, x, y, .1, H - .25, "white" if r.random() < .6 else "alu_dark")
    if H > 4 and r.random() < .7 and style != "flat":     # アンテナ
        z = H + (d if style in ("gable", "three") else w) * .13 + .9
        p = np.array([xc + r.uniform(-1, 1), (y0 + y1) / 2 + r.uniform(-.5, .5), z - .9])
        m.rod(p, p + (0, 0, 2.6), .02, T["alu"], 4)
        for k in np.linspace(-.7, .7, 8):
            m.rod(p + (k, -.28 + abs(k) * .1, 2.45), p + (k, .28 - abs(k) * .1, 2.45), .008, T["alu"], 3)
        m.rod(p + (-.8, 0, 2.45), p + (.8, 0, 2.45), .012, T["alu"], 4)
    if not lot:
        return
    # 塀・門・庭木・車
    a, b = -W / 2 + .07, W / 2 - .07
    kind = r.choice(["cb", "hedge", "bar", "stucco"], p=(.42, .2, .23, .15)) if not old else r.choice(["cb", "hedge"], p=(.65, .35))
    h = r.uniform(1.15, 1.6) if kind != "bar" else 1.0
    px = side * (W / 2 - 1.55)                            # 車の置き場所
    gate = xc + side * (w / 2 - 1.15)
    seg = [(a, gate - .65), (gate + .65, px - 1.45)] if side > 0 else [(px + 1.45, gate - .65), (gate + .65, b)]
    for p, q in seg if front else ():
        if q - p < .5:
            continue
        if kind == "hedge":
            m.hedge((p, .35), (q, .35), .5, 0, h, M["leaf_deep" if r.random() < .5 else "leaf_green"], 60, .17, .5, T["green"])
            m.block((p, .05, -.05), (q, .62, .18), T["cb"])
        elif kind == "bar":
            fence_cb(m, T, (p, .12), (q, .12), .55, .12)
            fence_bar(m, T, (p, .12), (q, .12), .75, "alu" if r.random() < .5 else "alu_dark", z=.55)
        else:
            fence_cb(m, T, (p, .12), (q, .12), h, .13, "stucco" if kind == "stucco" else "cb")
    if front:
        m.box((gate - .60, .10, .1), (gate + .60, .14, 1.05), T["alu_dark"], r.uniform(.8, 1.6))
    for x in (a, b):
        fence_cb(m, T, (x, .2), (x, D - .05), r.uniform(1.0, 1.5), .12)
    fence_cb(m, T, (a, D - .07), (b, D - .07), r.uniform(1.1, 1.6), .12)
    for _ in range(r.integers(2, 6)):                     # 庭木
        x = np.clip(xc + r.uniform(-w / 2, w / 2), a + .5, b - .5)
        y = r.uniform(.9, max(1.2, y0 - 1.0)) if r.random() < .7 else D - .6
        s = r.uniform(.4, .95)
        m.bush((x, y, s * .8), s, M["leaf_" + str(r.choice(["deep", "green", "olive", "bush", "rust"], p=(.35, .3, .15, .12, .08)))], int(90 + 110 * s), .17, .5, r.uniform(.8, 1.5), T["green"])
    if parked if parked is not None else r.random() < .6:
        k, c = CARS[r.integers(0, len(CARS))]
        car(m, T, k, srgb(c), (px, 3.0 if k != "kei" else 2.6, 0), 0.0 if r.random() < .5 else math.pi)
        if r.random() < .35:                              # カーポート
            for x in (px - 1.3, px + 1.3):
                m.box((x - .05, 1.0, 0), (x + .05, 1.1, 2.3), T["alu_dark"])
                m.box((x - .05, 4.4, 0), (x + .05, 4.5, 2.3), T["alu_dark"])
            m.box((px - 1.4, .5, 2.3), (px + 1.4, 5.1, 2.36), T["alu"], (1.1, 1.15, 1.2))


# ------------------------------------------------------------------ 集合住宅
def flats(m, T, floors=4, bays=5, bay=6.0, depth=8.6, style="panel", wall="conc_white", lot=True, stair=True, z=0.0, x=0.0, y=0.0, tint=None):
    """集合住宅。前（-y）にベランダが並ぶ。敷地は幅 bays*bay+6、奥行き 18"""
    r = m.rng
    L, h = bays * bay, 2.85
    x0, x1 = x - L / 2, x + L / 2
    y0 = y + (5.2 if lot else 0)
    y1 = y0 + depth
    H = floors * h + .35
    if lot:
        pad(m, T, "asphalt", L + 6, 18.0, 6.0, "retain", .9)
    box_house(m, T, x0, y0, x1, y1, z, z + H, wall, tint)
    flat_roof(m, T, x0, y0, x1, y1, z + H, .55, wall, tint)
    F, Rr, B, Lf = faces(x0, y0, x1, y1)
    for k in range(floors):
        zz = z + .3 + k * h
        F.box(m, 0, L, zz - .16, zz, 0, 1.25, T[wall], .92 if tint is None else tint)
        F.box(m, 0, L, zz + h - .24, zz + h - .16, 0, 1.25, T[wall], .92 if tint is None else tint) if k == floors - 1 else None
        for i in range(bays):
            u = i * bay
            if style == "panel":
                F.box(m, u + .06, u + bay - .06, zz - .02, zz + 1.08, 1.14, 1.25, T[wall], tint)
            else:
                F.box(m, u + .06, u + bay - .06, zz + 1.02, zz + 1.08, 1.17, 1.23, T[style])
                for a in np.arange(u + .12, u + bay - .08, .13):
                    F.box(m, a - .009, a + .009, zz, zz + 1.03, 1.19, 1.21, T[style])
            F.box(m, u - .06, u + .06, zz - .1, zz + h - .2, 0, 1.25, T[wall], .96 if tint is None else tint)
            window(m, T, F, u + bay * .28, zz + .08, 2.35, 2.0, "alu", sill=False)
            window(m, T, F, u + bay * .72, zz + .08, 2.35, 2.0, "alu", sill=False)
            if r.random() < .75:
                aircon(m, T, F.p(u + bay * .5 + r.uniform(-.1, .1), zz + .02, .45), (*F.n, 0), .92)
            if r.random() < .45:                          # 洗濯物
                q = u + r.uniform(.6, bay - 2.4)
                for j in range(r.integers(2, 6)):
                    F.box(m, q + j * .42, q + j * .42 + .34, zz + 1.2, zz + 1.2 + r.uniform(.4, .75), .75, .78, T["paint"], r.uniform(.45, .95, 3))
            m.rod(F.p(u + .3, zz + 1.95, .8), F.p(u + bay - .3, zz + 1.95, .8), .016, T["alu"], 5)
        F.box(m, L - .06, L + .06, zz - .1, zz + h - .2, 0, 1.25, T[wall], .96 if tint is None else tint)
        for f in (Rr, Lf):
            window(m, T, f, f.L * .3, zz + 1.0, .75, 1.1, "alu")
            if r.random() < .6:
                window(m, T, f, f.L * .72, zz + 1.0, 1.2, 1.1, "alu")
        for i in range(bays):                             # 裏の廊下側
            u = B.L - (i + .5) * bay
            window(m, T, B, u + 1.2, zz + 1.05, 1.5, 1.05, "alu")
            B.box(m, u - 1.0, u - .15, zz, zz + 2.0, 0, .05, T["steel"], (.7, .8, .85))
        B.box(m, 0, L, zz - .16, zz, 0, 1.4, T[wall], .9 if tint is None else tint)
        B.box(m, 0, L, zz, zz + 1.1, 1.3, 1.4, T[wall], tint)
    for u in (0.0, L):
        downpipe(m, T, *F.p(u + (-.08 if u == 0 else .08), 0, .3)[:2], z + .1, z + H)
    if stair:                                             # 階段室と給水タンク
        s = x0 + L * .5 if bays > 3 else x1 - 1.6
        box_house(m, T, s - 1.5, y1 - .2, s + 1.5, y1 + 2.6, z, z + H + 2.4, wall, .95 if tint is None else tint)
        flat_roof(m, T, s - 1.5, y1 - .2, s + 1.5, y1 + 2.6, z + H + 2.4, .25, wall)
        f = Face((s + 1.5, y1 + 2.6), (s - 1.5, y1 + 2.6))
        for k in range(floors):
            window(m, T, f, 1.5, z + 1.6 + k * h, 1.2, .9, "alu")
        m.lathe([(0, 0), (.95, 0), (.95, 1.7), (.5, 1.95), (0, 2.0)], T["white"], (x0 + L * .22, (y0 + y1) / 2, z + H + .8), 14)
        for a in (-.7, .7):
            for b in (-.7, .7):
                m.box((x0 + L * .22 + a - .05, (y0 + y1) / 2 + b - .05, z + H), (x0 + L * .22 + a + .05, (y0 + y1) / 2 + b + .05, z + H + .8), T["steel"])
    if lot:                                               # 駐車場
        for i in range(int((L + 4) / 2.6)):
            u = x0 - 1.5 + i * 2.6
            m.box((u - .05, .3, 0), (u + .05, 4.9, .008), T["line"])
            if r.random() < .55:
                k, c = CARS[r.integers(0, len(CARS))]
                car(m, T, k, srgb(c), (u + 1.3, 2.6, 0), 0.0 if r.random() < .7 else math.pi)


def old_flats(m, T, M, n=4, lot=True):
    """木造2階建てのアパート。外階段と外廊下。敷地は 18×15"""
    r = m.rng
    if lot:
        pad(m, T, "gravel", 18.0, 15.0)
    L = n * 3.7
    x0, x1, y0, y1 = -L / 2, L / 2, 4.6, 10.8
    box_house(m, T, x0, y0, x1, y1, 0, 5.6, "stucco")
    roof(m, T, x0, y0, x1, y1, 5.6, "gable", .34, .55, "slate", "x", "stucco")
    F, _, B, _ = faces(x0, y0, x1, y1)
    for k in range(2):
        z = .15 + k * 2.75
        if k:
            F.box(m, -.1, L + .1, z - .12, z, 0, 1.25, T["steel"], .8)
            for u in np.arange(0, L + .1, .14):
                F.box(m, u - .01, u + .01, z, z + 1.05, 1.18, 1.20, T["steel"], (.55, .6, .62))
            F.box(m, -.1, L + .1, z + 1.03, z + 1.08, 1.16, 1.22, T["steel"], (.55, .6, .62))
        for i in range(n):
            u = (i + .5) * 3.7
            F.box(m, u - 1.25, u - .40, z, z + 2.0, 0, .05, T["alu_dark"], (1.5, 1.35, 1.2))
            F.box(m, u - .52, u - .48, z + .9, z + 1.0, .05, .1, T["alu"])
            window(m, T, F, u + .75, z + 1.0, 1.25, .95, "alu_dark")
            F.box(m, u - .25, u - .02, z + .9, z + 1.35, 0, .16, T["steel"])
            window(m, T, B, L - u, z + .35, 1.75, 1.75, "alu_dark")
            if r.random() < .8:
                aircon(m, T, B.p(L - u + 1.3, z if not k else z - .1, .4), (*B.n, 0), .9)
            B.box(m, L - u - 1.1, L - u + 1.1, z + .25, z + .95, .28, .32, T["steel"], (.6, .65, .66)) if k else None
    for i in range(14):                                   # 外階段
        a = i / 13
        m.box((x1 - 3.6 + a * 3.4, y0 - 2.25, .15 + a * 2.65), (x1 - 3.6 + a * 3.4 + .27, y0 - 1.32, .19 + a * 2.65), T["steel"], .85)
    for y in (y0 - 2.25, y0 - 1.32):
        m.beam((x1 - 3.7, y, .05), (x1 + .1, y, 2.82), .05, .2, T["steel"], (.55, .6, .62))
        m.beam((x1 - 3.7, y, 1.0), (x1 + .1, y, 3.8), .04, .04, T["steel"], (.55, .6, .62))
        for a in np.linspace(0, 1, 9):
            m.box((x1 - 3.7 + a * 3.8 - .01, y - .01, .1 + a * 2.75), (x1 - 3.7 + a * 3.8 + .01, y + .01, 1.0 + a * 2.8), T["steel"], (.55, .6, .62))
    if lot:
        fence_cb(m, T, (-8.9, .2), (-8.9, 14.9), 1.3)
        fence_cb(m, T, (8.9, .2), (8.9, 14.9), 1.3)
        fence_cb(m, T, (-8.9, 14.9), (8.9, 14.9), 1.5)
        fence_cb(m, T, (-8.9, .12), (-2.0, .12), 1.2)
        for x in (-7.5, -5.6, 5.5):
            m.bush((x, 1.2, .7), .8, M["leaf_deep"], 170, .17, .5, 1.1, T["green"])
        for i in range(2):
            k, c = CARS[(i * 3 + 2) % 10]
            car(m, T, k, srgb(c), (i * 2.6, 2.6, 0))


# ------------------------------------------------------------------ 商店
SHOPS = ["青果", "鮮魚", "精肉店", "べんとう", "喫茶 こもれび", "そば処", "薬局", "理容室", "くつの店", "電器店", "文具", "書店", "花", "和菓子", "酒店", "クリーニング", "写真館", "時計店", "パン工房", "洋品店", "たばこ", "食堂", "定食屋", "お茶"]
SIGNS = ["#B5352C", "#2B5C94", "#2E7046", "#D8A22E", "#F1EDE2", "#6A3A2C", "#C9652A", "#38485E"]


def awning(m, T, f, u0, u1, z, d, col, stripe=None, drop=.55, n=None):
    """店先の日よけ"""
    n = n or max(2, int((u1 - u0) / .32))
    for i in range(n):
        a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        c = col if stripe is None or i % 2 else stripe
        m.quad([f.p(a, z - drop, d), f.p(b, z - drop, d), f.p(b, z, .02), f.p(a, z, .02)], T["paint"], c)
        m.quad([f.p(a, z - drop - .22, d), f.p(b, z - drop - .22, d), f.p(b, z - drop, d), f.p(a, z - drop, d)], T["paint"], np.asarray(c) * .9)
        m.quad([f.p(b, z - drop - .005, d), f.p(a, z - drop - .005, d), f.p(a, z - .005, .02), f.p(b, z - .005, .02)], T["paint"], np.asarray(c) * .6)
    for a in (u0, u1):
        m.add([f.p(a, z - drop, d), f.p(a, z, .02), f.p(a, z - drop - .2, .02), f.p(a, z - drop - .2, d)], [(0, 1, 2, 3) if a == u0 else (3, 2, 1, 0)], T["paint"], np.array([np.asarray(col) * .85]))


def front(m, T, f, u0, u1, z0, z1, kind="glass", dim=1.0):
    """1階の店構え：ガラス戸・シャッター。dim=中の明るさ"""
    r = m.rng
    if kind == "shutter":
        f.box(m, u0, u1, z0, z1, -.05, .02, T["steel"], (1.15, 1.15, 1.12))
        for z in np.arange(z0 + .1, z1, .1):
            f.box(m, u0, u1, z, z + .012, .02, .032, T["steel"], .7)
        return
    # 奥の明かりと棚の気配を、ガラスの後ろの色で見せる
    f.pane(m, u0, u1, z0, z1, .004, T["glow"], np.array([.17, .15, .13]) * dim)
    n = max(2, int((u1 - u0) / .62))
    for i in range(n):
        for z in np.arange(z0 + .15, z1 - .5, .5):
            if r.random() < .72:
                a, k = u0 + (u1 - u0) * (i + r.uniform(.05, .25)) / n, r.uniform(.12, .46)
                f.pane(m, a, a + (u1 - u0) / n * r.uniform(.45, .8), z, z + r.uniform(.16, .40), .008, T["glow"], k * dim * (.62 + .38 * r.random(3)) * (1.06, 1.0, .88))
    f.pane(m, u0, u1, z1 - .32, z1 - .16, .009, T["glow"], np.array([.80, .74, .60]) * dim ** 1.5)      # 天井の明かり
    k = max(1, int(round((u1 - u0) / 1.1)))
    for i in range(k + 1):
        u = u0 + (u1 - u0) * i / k
        f.box(m, u - .03, u + .03, z0, z1, .01, .06, T["alu_dark"] if r.random() < .5 else T["alu"])
    f.box(m, u0, u1, z1 - .05, z1 + .03, .01, .07, T["alu"])
    f.box(m, u0, u1, z0, z0 + .12, .01, .07, T["alu"])


def shop(m, T, M, floors=2, name=None, lot=True):
    """商店街の店。間口 8.4×奥行き 15"""
    r = m.rng
    W = 8.4
    if lot:
        pad(m, T, "lot", W, 15.0)
    h = 3.1
    H = .4 + floors * h
    x0, x1, y0, y1 = -W / 2 + .12, W / 2 - .12, .25, 11.5
    wall = str(r.choice(["stucco", "siding", "tile", "conc_white"]))
    box_house(m, T, x0, y0, x1, y1, 0, H, wall)
    F, _, B, _ = faces(x0, y0, x1, y1)
    name = name or str(r.choice(SHOPS))
    col = srgb(str(r.choice(SIGNS)))
    light = sum(col) > 1.5
    front(m, T, F, .35, F.L - .35, .05, 2.45, "shutter" if r.random() < .22 else "glass")
    F.box(m, .1, F.L - .1, 2.75, 3.75, 0, .18, T["sign"], col, .01)
    size = min(.66, (F.L - 1.2) / (len(name) * 1.02))
    m.text(name, F.p(F.L / 2, 3.25 - size * .38, .19), (1, 0, 0), (0, 0, 1), size, T["sign"], (.12, .10, .10) if light else (.92, .91, .88), align=.5)
    if r.random() < .7:
        c = srgb(str(r.choice(SIGNS)))
        awning(m, T, F, .25, F.L - .25, 2.72, r.uniform(.9, 1.4), c, WHITE if r.random() < .5 else None)
    for k in range(1, floors):
        z = .4 + k * h + .85
        n = int(r.integers(2, 4))
        for i in range(n):
            window(m, T, F, F.L * (i + .5) / n, z, F.L / n * .62, 1.35, "alu")
        window(m, T, B, 2, z, 1.6, 1.2, "alu")
    if r.random() < .6:                                   # 突き出し看板
        u = F.L - .45 if r.random() < .5 else .45
        c2 = srgb(str(r.choice(SIGNS)))
        z1 = H - .3
        n = min(len(name.replace(" ", "")), 5)
        F.box(m, u - .08, u + .08, z1 - n * .52 - .2, z1, .1, .72, T["sign"], c2, .01)
        for s in (-1, 1):
            m.text(name.replace(" ", "")[:5], F.p(u + s * .084, z1 - .12, .41), (0, s, 0), (0, 0, 1), .46, T["sign"], (.1, .1, .1) if sum(c2) > 1.5 else (.93, .92, .9), vertical=True)
    if r.random() < .55:
        flat_roof(m, T, x0, y0, x1, y1, H, .6, wall)
    else:
        roof(m, T, x0, y0, x1, y1, H, "gable", .36, .3, "kawara" if r.random() < .5 else "metal_roof", "x", wall)
    aircon(m, T, B.p(1.5, 0, .4), (*B.n, 0))
    for i in range(int(r.integers(0, 4))):                # 店先の台
        u = r.uniform(.8, F.L - .8)
        F.box(m, u - .4, u + .4, 0, .55, .3, .85, T["fence_wood"])
        for j in range(5):
            F.box(m, u - .36 + j * .15, u - .25 + j * .15, .55, .68, .36, .8, T["paint"], r.uniform(.2, .85, 3))
    if lot:
        for i in range(2):
            m.bush((r.uniform(-3, 3), 13.2, .6), .7, M["leaf_green"], 110, .17, core=T["green"])


# ------------------------------------------------------------------ ビル
def rooftop(m, T, x0, y0, x1, y1, z, wall="conc", rail=True):
    """屋上：塔屋・室外機・給水タンク・手すり"""
    r = m.rng
    w, d = x1 - x0, y1 - y0
    a, b = min(4.5, w * .4), min(4.2, d * .4)
    px, py = x0 + r.uniform(.15, .8) * (w - a), y0 + r.uniform(.3, .85) * (d - b)
    box_house(m, T, px, py, px + a, py + b, z, z + 3.0, wall)
    flat_roof(m, T, px, py, px + a, py + b, z + 3.0, .25, wall)
    for _ in range(int(w * d / 60) + 1):
        x, y = r.uniform(x0 + 1.2, x1 - 1.2), r.uniform(y0 + 1.2, y1 - 1.2)
        if px - 1 < x < px + a + 1 and py - 1 < y < py + b + 1:
            continue
        m.box((x - .7, y - .5, z + .15), (x + .7, y + .5, z + r.uniform(1.1, 1.8)), T["white"], r.uniform(.75, 1.0), .03)
    if r.random() < .55:
        c = (px + a / 2, py + b / 2, z + 3.6)
        m.lathe([(0, 0), (1.2, 0), (1.2, 1.9), (.6, 2.25), (0, 2.3)], T["white"], c, 14, tint=(.95, .95, .92))
        for k in range(4):
            m.box((c[0] + (-.8, .8, .8, -.8)[k] - .06, c[1] + (-.8, -.8, .8, .8)[k] - .06, z + 3), (c[0] + (-.8, .8, .8, -.8)[k] + .06, c[1] + (-.8, -.8, .8, .8)[k] + .06, z + 3.6), T["steel"])
    if rail:
        for p, q in (((x0 + .1, y0 + .1), (x1 - .1, y0 + .1)), ((x1 - .1, y0 + .1), (x1 - .1, y1 - .1)), ((x1 - .1, y1 - .1), (x0 + .1, y1 - .1)), ((x0 + .1, y1 - .1), (x0 + .1, y0 + .1))):
            f = Face(p, q)
            for zz in (z + .75, z + 1.15):
                m.rod(f.p(0, zz), f.p(f.L, zz), .025, T["steel"], 4)
            for u in np.arange(0, f.L + .1, 1.8):
                m.rod(f.p(u, z + .3), f.p(u, z + 1.15), .022, T["steel"], 4)


def tower(m, T, w=20.0, d=17.0, floors=9, fac="fac_punch", fl=3.5, lot=True, step=False, crown=None):
    """中高層のビル。窓は材質（facade）で描き、1階の店・庇・屋上だけ形を作る。敷地は 24×27"""
    r = m.rng
    if lot:
        pad(m, T, "walk", 24.0, 27.0, 3.0, "conc")
    x0, x1, y0, y1 = -w / 2, w / 2, 1.6, 1.6 + d
    H = 4.2 + floors * fl
    top = H
    box_house(m, T, x0, y0, x1, y1, 0, 4.2, "conc_white" if fac != "fac_tile" else "tile", .9)
    parts = [(x0, y0, x1, y1, 4.2, H)]
    if step:
        parts = [(x0, y0, x1, y1, 4.2, 4.2 + int(floors * .45) * fl), (x0 + w * .14, y0 + d * .16, x1 - w * .1, y1 - d * .08, 4.2 + int(floors * .45) * fl, H)]
    for a, b, c, e, z0, z1 in parts:
        for f in faces(a, b, c, e):                       # 窓が半端に切れないよう、UV を面の幅に合わせてそろえる
            u = (f.L % 3.2) / 2
            m.add([f.p(0, z0), f.p(f.L, z0), f.p(f.L, z1), f.p(0, z1)], [(0, 1, 2, 3)], T[fac], uv=[[(-u, z0 - 4.2), (f.L - u, z0 - 4.2), (f.L - u, z1 - 4.2), (-u, z1 - 4.2)]])
        flat_roof(m, T, a, b, c, e, z1, .9, "conc_white", .95, .25)
    a, b, c, e, _, z1 = parts[-1]
    rooftop(m, T, a + .5, b + .5, c - .5, e - .5, z1 + .02, "conc_white")
    F = Face((x0, y0), (x1, y0))
    n = max(2, int(w / 5.5))
    for i in range(n):
        u0, u1 = w * i / n + .35, w * (i + 1) / n - .35
        front(m, T, F, u0, u1, .1, 3.0, "shutter" if r.random() < .12 else "glass")
        if r.random() < .75:
            c = srgb(str(r.choice(SIGNS)))
            F.box(m, u0, u1, 3.1, 3.85, .02, .22, T["sign"], c, .01)
            s = str(r.choice(SHOPS + ["銀行", "証券", "カフェ", "旅行", "英会話", "歯科", "不動産", "書房"]))
            z = min(.5, (u1 - u0 - .4) / len(s))
            m.text(s, F.p((u0 + u1) / 2, 3.47 - z * .38, .23), (1, 0, 0), (0, 0, 1), z, T["sign"], (.1, .1, .1) if sum(c) > 1.5 else (.93, .93, .9), align=.5)
    for f in faces(x0, y0, x1, y1)[1:]:
        for i in range(int(f.L / 5)):
            window(m, T, f, 2.5 + i * 5, 1.1, 2.2, 1.6, "alu")
    F.box(m, 0, w, 3.95, 4.25, 0, .9, T["conc_white"], .9)
    if crown:                                             # 屋上の看板
        c, s = crown
        L = min(w * .8, len(s) * 2.6 + 1.5)
        m.box((-L / 2, y0 + .6, z1 + 1.2), (L / 2, y0 + .9, z1 + 5.0), T["sign"], srgb(c))
        m.text(s, (0, y0 + .59, z1 + 2.0), (1, 0, 0), (0, 0, 1), 2.4, T["sign"], (.94, .94, .92) if sum(srgb(c)) < 1.5 else (.1, .1, .12), align=.5)
        for x in np.arange(-L / 2 + .5, L / 2, 1.8):
            m.box((x - .06, y0 + .95, z1), (x + .06, y0 + 1.05, z1 + 5.0), T["steel"])
            m.beam((x, y0 + 1.0, z1 + 4.4), (x, y0 + 3.6, z1), .08, .08, T["steel"])
    return top


HOUSES = [(k, s) for k, n in (("hip", 6), ("gable", 5), ("kawara", 6), ("flat", 3), ("shed", 2), ("old", 3), ("big", 3), ("three", 2)) for s in range(n)]
