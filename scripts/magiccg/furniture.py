# -*- coding: utf-8 -*-
"""家具と調度品。

置き家具は place(m, x, y, 向き) で座標系を移してから、床の中心を原点・正面を -Y として作る。
壁に付くものは parts.Wall の座標系（x=右、z=上、d=部屋の側）で作る。
"""

import math

import numpy as np

from .kit import catmull, unit
from .parts import Wall, corbel, globe, scroll, tulip


def place(m, x, y, face=-90.0, z=0.0, scale=1.0):
    """face=正面の向き（度。-90 で -Y、0 で +X） scale=大きさの倍率"""
    a = math.radians(face + 90)
    m.frame((x, y, z), xaxis=(math.cos(a), math.sin(a), 0))
    m.R = m.R * scale
    return m


def superbox(m, c, size, mat, e=.28, tint=None, nu=36, nv=18, crown=0.0):
    """角の丸いふくらんだ箱（クッションなど）。e が小さいほど四角い"""
    a = np.linspace(-np.pi, np.pi, nu, endpoint=False)
    b = np.linspace(-np.pi / 2, np.pi / 2, nv)
    p = lambda v, k: np.sign(v) * np.abs(v) ** k
    x = p(np.cos(b), e)[:, None] * p(np.cos(a), e)[None]
    y = p(np.cos(b), e)[:, None] * p(np.sin(a), e)[None]
    z = np.repeat(p(np.sin(b), e)[:, None], nu, 1)
    z = z + crown * np.clip(z, 0, 1) * (1 - np.clip(x, -1, 1) ** 2) * (1 - np.clip(y, -1, 1) ** 2)
    V = np.stack([x, y, z], -1) * np.asarray(size, float) / 2 + np.asarray(c, float)
    i = np.arange(nv - 1)[:, None] * nu
    j = np.arange(nu)[None]
    k = (j + 1) % nu
    m.add(V.reshape(-1, 3), np.stack([i + j, i + k, i + nu + k, i + nu + j], -1).reshape(-1, 4), mat, tint, True)


def cabriole(m, top, foot, r0, r1, mat, bulge=.05, out=None, scrolled=True):
    """猫脚"""
    top, foot = np.asarray(top, float), np.asarray(foot, float)
    o = unit(out if out is not None else (foot - top) * (1, 1, 0) + 1e-6)
    H = top[2] - foot[2]
    z = np.array([0, 0, 1.0])
    P = catmull([top, top + o * bulge - z * H * .28, (top + foot) / 2 - z * H * .1 + o * bulge * .2, foot + z * H * .14 - o * bulge * .25, foot + o * bulge * .5 + z * r1], 8)
    n = len(P)
    m.tube(P, np.interp(np.linspace(0, 1, n), [0, .25, .6, .85, 1], [r0, r0 * .95, r0 * .6, r1 * .8, r1 * 1.25]), mat, sides=9)
    if scrolled:
        m.tube(scroll(foot + o * bulge * .6 + z * r1 * 1.2, o, z, r1 * 1.5, 1.0, -math.pi / 2), r1 * .45, mat, sides=6)


# ------------------------------------------------------------------ ホール
def fireplace(m, M, w, W=1.96, H=1.09, stone="marble"):
    """石の暖炉。w=煙突の出っ張りの正面の壁"""
    h = W / 2
    w.rect(-h - .06, h + .06, H - .05, H, 0, .36, stone, None, .012)
    w.rect(-h - .03, h + .03, H - .075, H - .05, 0, .32, stone, .92, .006)
    w.rect(-h, h, H - .11, H - .075, 0, .28, stone, .97, .006)
    w.rect(-h + .02, h - .02, H - .22, H - .11, 0, .235, stone)
    w.loops(-h + .26, h - .26, H - .205, H - .125, [(0, .235), (.006, .243), (.014, .243), (.02, .235)], stone)
    for s in (-1, 1):
        a, b = sorted((s * h - s * .02, s * h - s * .23))
        w.rect(a, b, 0, H - .22, 0, .215, stone)
        w.rect(a - .015, b + .015, 0, .13, 0, .24, stone, .93, .008)
        w.rect(a - .008, b + .008, .13, .15, 0, .23, stone, .95, .006)
        for k in range(4):                                       # 縦みぞ
            x = a + .035 + (b - a - .07) * k / 3
            w.rect(x - .012, x + .012, .19, .50, .215, .226, stone, 1.03, .005)
        c = Wall(m, M, w.at((a + b) / 2, H - .22, .215), w.r, w.up)
        corbel(c, 0, 0, .155, .34, .085, stone)
    x1 = h - .23
    w.loops(-x1, x1, -.3, H - .22, [(0, .19), (.02, .20), (.05, .20), (.06, .175), (.10, .165), (.115, .175), (.135, .175), (.145, .13), (.24, .125)], stone)
    ox, oz, ar = x1 - .24, .36, .26                              # 焚き口のアーチ
    top = H - .22 - .24
    xs = np.linspace(-ox + .06, ox - .06, 25)
    zs = oz + ar * np.sqrt(np.clip(1 - (xs / (ox - .06)) ** 2, 0, 1))
    top = max(top, oz + ar + .04)
    w.on()
    d = -.10
    V = [(x, d, z) for x, z in zip(xs, zs)] + [(x, d, top) for x in xs]
    m.add(V, [(k, k + 1, k + 26, k + 25) for k in range(24)], M["iron_grate"])
    m.add([(x, d, z) for x, z in zip(xs, zs)] + [(x, d + .32, z) for x, z in zip(xs, zs)], [(k, k + 25, k + 26, k + 1) for k in range(24)], M["soot"])
    m.tube(np.stack([xs, np.full(25, d - .012), zs], 1), .014, M["iron_grate"], sides=6, tint=1.7)
    m.tube(np.stack([xs * 1.09, np.full(25, d - .006), oz + (zs - oz) * 1.12], 1), .008, M["iron_grate"], sides=6, tint=1.6)
    m.world()
    for a, b in ((-ox, -ox + .06), (ox - .06, ox)):
        w.rect(a, b, 0, top, .09, .10, "iron_grate")
    w.quad(-ox, ox, 0, top, "soot", -.22)
    w.quad(-ox + .02, ox - .02, 0, .012, "soot", .0)
    w.on()
    for z in (.14, .20, .26):                                    # 火格子
        m.tube([(-ox + .1, -.05, z), (0, -.085, z), (ox - .1, -.05, z)], .010, M["iron_grate"], sides=6, tint=1.3)
    for k in range(9):
        x = -ox + .12 + (2 * ox - .24) * k / 8
        m.tube([(x, -.07, .07), (x, -.07, .28)], .007, M["iron_grate"], sides=5, tint=1.2)
    m.world()
    w.rect(-h - .12, h + .12, 0, .035, 0, .56, stone, .85, .008)
    w.rect(-ox, ox, .035, .05, .10, .5, "soot", 1.6)


def carved_frame(m, M, w, x0, x1, z0, z1, W=.115, mat="wood_carved", inner="mirror", tint=None):
    """唐草の彫りのある額縁"""
    w.loops(x0, x1, z0, z1, [(0, 0), (0, .02), (.012, .035), (W * .35, .03), (W * .7, .028), (W * .8, .05), (W * .92, .05), (W, .02)], mat, tint, cap=inner, uv="unit")
    w.on()
    mt = M[mat]
    f0 = W / .115                                                # 飾りの大きさは縁の幅に合わせる
    tint = 1.5 if tint is None else tint
    sides = [((x0, z0), (x1, z0), (0, 1)), ((x1, z0), (x1, z1), (-1, 0)), ((x1, z1), (x0, z1), (0, -1)), ((x0, z1), (x0, z0), (1, 0))]
    for a, b, inn in sides:
        a, b, inn = np.array(a, float), np.array(b, float), np.array(inn, float)
        L = np.linalg.norm(b - a)
        t = (b - a) / L
        n = max(2, int(round((L - 2 * W) / (.115 * f0))))
        for k in range(n):
            c = a + t * (W + (L - 2 * W) * (k + .5) / n) + inn * W * .42
            s = 1 if k % 2 else -1
            v = lambda q: np.array([q[0], 0, q[1]])
            m.tube(scroll((c[0], -.036, c[1]), v(t * s), v(inn), .046 * f0, 1.35, .3), np.linspace(.013, .006, 26) * f0, mt, sides=6, tint=tint)
            q = c + (t * s * .045 + inn * -.03) * f0
            m.tube(catmull([(q[0], -.034, q[1]), (q[0] + (t[0] * s * .03 - inn[0] * .02) * f0, -.05, q[1] + (t[1] * s * .03 - inn[1] * .02) * f0),
                            (q[0] + (t[0] * s * .055 - inn[0] * .005) * f0, -.036, q[1] + (t[1] * s * .055 - inn[1] * .005) * f0)], 5), .009 * f0, mt, sides=6, tint=tint)
        g = a + (t + inn) * W * .30                                # 角の葉
        o = -(t + inn) / math.sqrt(2)
        for f in (-.7, 0, .7):
            r = np.array([o[0] * math.cos(f) - o[1] * math.sin(f), o[0] * math.sin(f) + o[1] * math.cos(f)])
            m.tube([(g[0], -.04, g[1]), (g[0] + r[0] * .03 * f0, -.058, g[1] + r[1] * .03 * f0), (g[0] + r[0] * .072 * f0, -.03, g[1] + r[1] * .072 * f0)], np.array([.017, .015, .003]) * f0, mt, sides=6, tint=tint)
    m.world()


def console(m, M, W=.70, D=.38, H=.70, mat="wood_side"):
    """引き出し付きの小机（正面 -Y、背が原点側ではなく中心が原点）"""
    h, d = W / 2, D / 2
    m.box((-h - .02, -d - .02, H - .03), (h + .02, d, H), M[mat], None, .008)
    m.box((-h, -d, H - .20), (h, d, H - .03), M[mat])
    m.box((-h + .07, -d - .008, H - .175), (h - .07, -d, H - .055), M[mat], 1.1, .006)
    m.lathe([(.004, 0), (.014, .004), (.012, .016), (.004, .02)], M["brass"], (0, -d - .025, H - .125), seg=10)
    for x in (-h + .03, h - .03):
        for y in (-d + .03, d - .03):
            m.box((x - .032, y - .032, H - .22), (x + .032, y + .032, H - .031), M[mat], None, .004)
            m.lathe([(.013, 0), (.017, .02), (.014, .04), (.019, .10), (.025, H - .32), (.018, H - .29), (.028, H - .265), (.018, H - .245), (.024, H - .22)], M[mat], (x, y, 0), seg=12)


def bouquet(m, M, z, seed=3, mat="petal_white", n=10, vase="silver", H=.24, r=.13, tall=1.0):
    """花瓶に生けた花（z=花瓶の底、tall=花の高さの倍率）"""
    g = np.random.default_rng(seed)
    m.lathe([(.034, 0), (.038, .008), (.030, .03), (.034, .10), (.043, H * .75), (.040, H - .02), (.046, H)], M[vase], (0, 0, z), seg=24)
    for i in range(n):
        a, k = g.uniform(0, 2 * np.pi), math.sqrt(g.uniform(.03, 1))
        top = np.array([math.cos(a) * r * k, math.sin(a) * r * k, z + H + (g.uniform(.05, .10) + .11 * (1 - k)) * tall])
        m.tube(catmull([(0, 0, z + H - .05), (top[0] * .4, top[1] * .4, z + H + .03), top], 5), .0028, M["stem"], sides=4)
        ax = unit(top - (0, 0, z + H - .10))
        for q, f in ((1.0, 0), (.72, .006), (.45, .012)):
            tulip(m, top - ax * .012 + ax * f, ax, .036 * q, .034, M[mat], 5)
        for _ in range(3):
            b = g.uniform(0, 2 * np.pi)
            d = unit((math.cos(b), math.sin(b), g.uniform(-.2, .5)))
            s = unit(np.cross(d, (0, 0, 1)))
            c = top - ax * g.uniform(.03, .07)
            L = g.uniform(.05, .08)
            m.add([c, c + d * L * .5 + s * L * .24, c + d * L, c + d * L * .5 - s * L * .24], [(0, 1, 2, 3)], M["leaf_in"], g.uniform(.6, 1.2))


def longcase_clock(m, M, H=1.99, mat="wood_dark"):
    """床置きの大時計（正面 -Y、背が y=0）"""
    b = hm = M[mat]

    def box(hw, y, z0, z1, mt=b, bev=.006, t=None):
        m.box((-hw, -y, z0), (hw, 0, z1), mt, t, bev)
    box(.30, .30, 0, .10, hm)
    box(.285, .285, .10, .14, hm, .012)
    box(.255, .26, .14, .50)
    box(.27, .275, .50, .54, hm, .012)
    box(.205, .22, .54, 1.33)
    box(.235, .25, 1.33, 1.37, hm, .012)
    box(.27, .275, 1.37, 1.41, hm, .01)
    w = Wall(m, M, m.T + m.R @ np.array([0, 0, 0.0]), m.R[:, 0])
    R, T = m.R.copy(), m.T.copy()

    def back():
        m.R, m.T = R, T
    w.panel(-.19, .19, .20, .45, mat, .26, .012, .02)
    w.panel(-.15, .15, .60, 1.27, mat, .22, .018, .025, False, field="glass_clock")
    back()
    m.tube([(0, -.205, .80), (0, -.205, 1.22)], .005, M["brass"], sides=6)                   # 振り子と分銅
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    m.add([(0, -.216, .78)] + [(math.cos(q) * .055, -.21, .78 + math.sin(q) * .055) for q in a], [(0, k + 1, (k + 1) % 24 + 1) for k in range(24)], M["brass"])
    for x in (-.07, .07):
        m.lathe([(.001, 0), (.02, .005), (.02, .16), (.001, .165)], M["brass"], (x, -.20, .88), seg=12)
    for x in (-.17, .17):                                        # 胴の角の彫り
        for k in range(12):
            z = .64 + .052 * k
            m.tube([(x - .012, -.223, z), (x, -.23, z + .026), (x + .012, -.223, z + .052)], .005, b, sides=5)
    # 頭部：半円の屋根
    zc, r = 1.70, .235
    t = np.linspace(0, np.pi, 22)
    arc = [(math.cos(q) * r, zc + math.sin(q) * r * 1.02) for q in t]
    m.prism([(r, -.255, 1.41)] + [(x, -.255, z) for x, z in arc] + [(-r, -.255, 1.41)], (0, .255, 0), b)
    for dr, dy, th in ((.018, .285, .028), (.042, .305, .022)):
        o = [(math.cos(q) * (r + dr), zc + math.sin(q) * (r + dr) * 1.02) for q in t]
        for i in range(21):
            (xa, za), (xb, zb) = o[i], o[i + 1]
            m.beam((xa, -dy / 2 + .0, za), (xb, -dy / 2 + .0, zb), dy, th, hm, None, up=(xa + xb, 0, za + zb - 2 * zc))
    for s in (-1, 1):
        m.box((s * (r + .055) - .035, -.31, 1.655), (s * (r + .055) + .035, 0, 1.70), hm, None, .01)
        m.lathe([(.022, 1.41), (.024, 1.43), (.015, 1.44), (.017, 1.52), (.014, 1.62), (.023, 1.635), (.024, 1.655)], b, (s * (r + .005), -.275, 0), seg=14)
    c, rr = (0, 1.665), .165
    m.add([(0, -.262, c[1])] + [(math.cos(q) * rr, -.262, c[1] + math.sin(q) * rr) for q in a], [(0, k + 1, (k + 1) % 24 + 1) for k in range(24)], M["dial"])
    ring = [(math.cos(q) * rr, -.266, c[1] + math.sin(q) * rr) for q in np.r_[a, 0]]
    m.tube(ring, .011, M["brass"], sides=8)
    for k in range(12):
        q = k * math.pi / 6
        m.beam((math.cos(q) * rr * .76, -.264, c[1] + math.sin(q) * rr * .76), (math.cos(q) * rr * .9, -.264, c[1] + math.sin(q) * rr * .9), .009, .002, M["iron_black"], None, up=(0, 1, 0))
    for q, L, wd in ((2.35, .085, .011), (.70, .125, .007)):
        m.beam((0, -.268, c[1]), (math.cos(q) * L, -.268, c[1] + math.sin(q) * L), wd, .002, M["iron_black"], None, up=(0, 1, 0))
    m.lathe([(.001, 0), (.03, .02), (.02, .05), (.028, .075), (.012, .10), (.001, .15)], b, (0, -.15, zc + r + .03), seg=12)


def radiator(w, x0, x1, H=.75, D=.17, mat="radiator", gap=.05, foot=.07, pitch=.062, slab=False, tint=None, square=False):
    """蒸気ラジエーター。w=背の壁（床が z=0）。square=角ばった平たい柱"""
    m, M = w.m, w.M
    n = max(3, int(round((x1 - x0) / pitch)))
    mt = M[mat]
    rt = min(pitch * .39, D * .24)                               # 柱の太さ
    w.on()
    y0, y1 = -(gap + rt), -(gap + D - rt)
    c = np.linspace(0, np.pi, 7)
    for k in range(n):
        x = x0 + (x1 - x0) * (k + .5) / n
        ym, r = (y0 + y1) / 2, (y0 - y1) / 2
        if square:
            q = pitch * .43
            m.box((x - q, -(gap + D), foot + .02), (x + q, -gap, H), mt, tint, min(.016, q * .45))
            m.box((x - q * .30, -(gap + D) - .006, foot + .08), (x + q * .30, -(gap + D) + .01, H - .06), mt, tint, .005)
            m.box((x - q * 1.17, -(gap + D * .72), foot + .06), (x + q * 1.17, -(gap + D * .28), H - .05), mt, .45)
            if k in (0, n - 1):
                for y in (y0 - .02, y1 + .02):
                    m.lathe([(.022, 0), (.018, .02), (.02, .05), (.024, foot + .04)], mt, (x, y, 0), seg=10, tint=tint)
            continue
        z0, z1 = foot + r, H - .025 - r * .55
        top = [(x, ym + math.cos(q) * r, z1 + math.sin(q) * r * .55) for q in c]
        bot = [(x, ym - math.cos(q) * r, z0 - math.sin(q) * r * .8) for q in c]
        m.tube(top + bot + [top[0]], rt, mt, sides=10, tint=tint, caps=False)
        m.tube([(x, ym, foot + .02), (x, ym, H - .03)], rt * .92, mt, sides=10, tint=tint)
        if slab:
            m.box((x - rt * .42, y1, z0), (x + rt * .42, y0, z1), mt, tint)
        if k in (0, n - 1):
            for y in (y0 - .02, y1 + .02):
                m.lathe([(.022, 0), (.018, .02), (.02, .05), (.024, foot + .04)], mt, (x, y, 0), seg=10, tint=tint)
    for z in () if square else (foot + .045, H - .075):
        m.tube([(x0 + .01, (y0 + y1) / 2, z), (x1 - .01, (y0 + y1) / 2, z)], .026, mt, sides=8, tint=tint)
    xv = x0 - .05                                                # 弁
    m.tube([(xv, (y0 + y1) / 2, 0), (xv, (y0 + y1) / 2, foot + .05), (x0 + .02, (y0 + y1) / 2, foot + .05)], .014, M["brass"], sides=8)
    m.lathe([(.006, 0), (.022, .01), (.026, .02), (.022, .035), (.004, .04)], M["silver"], (xv, (y0 + y1) / 2, foot + .06), seg=12)
    m.world()


def side_table(m, M, W=.44, D=.38, H=.76, mat="wood_dark"):
    """猫脚の小卓。下の棚に本、上に置物（昼のホール）"""
    b = hm = M[mat]
    m.box((-W / 2 - .03, -D / 2 - .03, H - .03), (W / 2 + .03, D / 2 + .03, H), hm, None, .012)
    m.box((-W / 2, -D / 2, H - .13), (W / 2, D / 2, H - .03), b, None, .004)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cabriole(m, (sx * (W / 2 - .02), sy * (D / 2 - .02), H - .08), (sx * (W / 2 + .03), sy * (D / 2 + .03), 0), .026, .014, b, .035, (sx, sy, 0))
    m.box((-W / 2 + .02, -D / 2 + .02, H - .37), (W / 2 - .02, D / 2 - .02, H - .35), hm)
    z = H - .35
    for k, (c, h) in enumerate((("book_y", .045), ("book_g", .03), ("book_y", .05), ("book_r", .035))):
        o = (k % 2) * .012
        m.box((-W / 2 + .06 + o, -D / 2 + .04, z + .002), (W / 2 - .06 + o, D / 2 - .055, z + h - .005), M["paper"], .95)
        m.box((-W / 2 + .055 + o, -D / 2 + .042, z), (W / 2 - .055 + o, D / 2 - .05, z + .004), M[c])
        m.box((-W / 2 + .055 + o, -D / 2 + .042, z + h - .007), (W / 2 - .055 + o, D / 2 - .05, z + h - .003), M[c])
        m.box((-W / 2 + .055 + o, -D / 2 + .038, z), (W / 2 - .055 + o, -D / 2 + .046, z + h - .003), M[c])
        z += h
    m.lathe([(.05, 0), (.055, .01), (.03, .03), (.022, .05), (.045, .085), (.05, .11), (.03, .15), (.018, .17), (.028, .19), (.012, .215), (.001, .235)], M["brass"], (.02, 0, H), seg=18)


def porch_chair(m, M, W=.62, D=.52, mat="wood_side"):
    """風除室の、曲げた鉄の肘掛けのある木の椅子"""
    b = hm = M[mat]
    for k in range(5):
        y = -D / 2 + .05 + k * (D - .08) / 4
        m.box((-W / 2 + .02, y - .042, .42), (W / 2 - .02, y + .042, .445), hm, m.jitter(.1), .006)
    for k in range(7):
        x = -W / 2 + .06 + k * (W - .12) / 6
        m.beam((x, D / 2 - .02, .46), (x, D / 2 + .09, .92), .055, .016, b, m.jitter(.12), up=(0, 1, 0))
    m.beam((-W / 2 + .01, D / 2 + .10, .94), (W / 2 - .01, D / 2 + .10, .94), .03, .07, hm)
    m.beam((-W / 2 + .01, D / 2 - .01, .50), (W / 2 - .01, D / 2 - .01, .50), .03, .05, hm)
    for s in (-1, 1):
        x = s * W / 2
        m.tube(catmull([(x, D / 2 + .02, .70), (x, .02, .70), (x, -D / 2 - .02, .66), (x, -D / 2 - .05, .56), (x, -D / 2, .47)], 8), .012, M["silver"], sides=8)
        m.tube(scroll((x, -D / 2 - .01, .60), (0, -1, 0), (0, 0, 1), .05, 1.3), .008, M["silver"], sides=6)
        m.tube(catmull([(x, -D / 2 + .03, .42), (x, -D / 2 - .01, .22), (x, -D / 2 + .01, 0)], 6), .014, M["iron_black"], sides=8)
        m.tube(catmull([(x, D / 2 - .03, .42), (x, D / 2 + .04, .22), (x, D / 2 + .08, 0)], 6), .014, M["iron_black"], sides=8)
        m.tube([(x, -D / 2, .43), (x, D / 2, .43)], .012, M["iron_black"], sides=8)


# ------------------------------------------------------------------ 廊下と3階ホール
def plant_stand(m, M, H=.78, seed=8):
    """唐草の鉄の花台と、白い花の鉢"""
    g = np.random.default_rng(seed)
    ir = M["iron_black"]
    m.box((-.17, -.17, H - .018), (.17, .17, H), ir, None, .006)
    m.tube([(-.17, -.17, H - .03), (.17, -.17, H - .03), (.17, .17, H - .03), (-.17, .17, H - .03), (-.17, -.17, H - .03)], .008, ir, sides=6)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        d = np.array([math.cos(a), math.sin(a), 0])
        z = np.array([0, 0, 1.0])
        m.tube(catmull([d * .20 + z * (H - .03), d * .15 + z * (H * .74), d * .035 + z * (H * .48), d * .06 + z * (H * .22), d * .21 + z * .0], 8), .0095, ir, sides=7)
        m.tube(scroll(d * .235 + z * (H - .055), d, -z, .038, 1.4, math.pi), .006, ir, sides=6)
        m.tube(scroll(d * .245 + z * .03, d, z, .035, 1.3, math.pi), .006, ir, sides=6)
        m.tube(scroll(d * .085 + z * (H * .62), d, z, .045, 1.4, 0), .005, ir, sides=6)
    m.lathe([(.09, 0), (.095, .01), (.105, .04), (.128, .12), (.135, .17), (.128, .19), (.142, .20), (.142, .22), (.125, .22), (.12, .20)], M["glaze"], (0, 0, H), seg=28)
    m.lathe([(.12, .0), (.001, .012)], M["soil_pot"], (0, 0, H + .195), seg=16)
    z0 = H + .19
    for i in range(34):                                          # 細長い葉
        a = i * 2.4 + g.uniform(-.3, .3)
        d = np.array([math.cos(a), math.sin(a), 0])
        L, up = g.uniform(.17, .30), g.uniform(.05, .22)
        P = catmull([d * .02 + (0, 0, z0), d * L * .45 + (0, 0, z0 + up), d * L + (0, 0, z0 + up * .75 - .05)], 6)
        n = len(P)
        wd = .013 * np.sin(np.linspace(.25, np.pi, n)) ** .7
        s = np.cross(d, (0, 0, 1))
        V = np.concatenate([P - s * wd[:, None], P + (0, 0, -.004), P + s * wd[:, None]])
        m.add(V, [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)] + [(n + k, n + k + 1, 2 * n + k + 1, 2 * n + k) for k in range(n - 1)], M["leaf_in"], g.uniform(.6, 1.25), True)
    for i in range(9):                                           # 花茎と六弁の花
        a = i * 2.2 + g.uniform(-.3, .3)
        k = .13 * math.sqrt((i + .5) / 9)
        top = np.array([math.cos(a) * k, math.sin(a) * k, z0 + g.uniform(.33, .55)])
        m.tube(catmull([(0, 0, z0), (top[0] * .5, top[1] * .5, (z0 + top[2]) / 2), top], 6), .0035, M["stem"], sides=5)
        for j in range(2 if i % 2 else 1):
            c = top - (0, 0, j * .085)
            ax = unit((math.cos(a + j * 2.5), math.sin(a + j * 2.5), g.uniform(-.1, .5)))
            u = unit(np.cross(ax, (0, 0, 1)))
            v = np.cross(ax, u)
            for p in range(6):
                q = p * math.pi / 3 + g.uniform(-.1, .1)
                d = unit((u * math.cos(q) + v * math.sin(q)) * 1.0 + ax * .55)
                s = unit(np.cross(d, ax))
                L = .062 if p % 2 else .055
                pts = [c, c + d * L * .35 + s * .012, c + d * L * .72 + s * .015 + ax * .004, c + d * L + ax * -.006, c + d * L * .72 - s * .015 + ax * .004, c + d * L * .35 - s * .012]
                m.add(pts, [(0, 1, 2, 3), (0, 3, 4, 5)], M["petal_cream"], g.uniform(.85, 1.12), True)
            m.lathe([(.001, 0), (.009, .006), (.006, .02), (.001, .024)], M["petal_yellow"], c + ax * .004 - (0, 0, .01), seg=7)


def chest(m, M, W=1.3, D=.32, H=.5, mat="wood_dark"):
    """廊下の低い長持"""
    m.box((-W / 2, -D / 2, .05), (W / 2, D / 2, H - .04), M[mat])
    m.box((-W / 2 - .02, -D / 2 - .02, H - .04), (W / 2 + .02, D / 2, H), M[mat], None, .01)
    m.box((-W / 2 - .015, -D / 2 - .015, 0), (W / 2 + .015, D / 2, .07), M[mat], None, .01)
    R, T = m.R.copy(), m.T.copy()
    w = Wall(m, M, m.T + m.R @ np.array([0, -D / 2, 0.0]), m.R[:, 0])
    for k in range(3):
        a = -W / 2 + .06 + k * (W - .08) / 3
        w.panel(a, a + (W - .08) / 3 - .04, .12, H - .09, mat, .001, .012, .02)
    m.R, m.T = R, T


def bench(m, M, W=2.1, mat="wood_dark"):
    """背に横木の通った木のベンチ（3階ホール）"""
    b = hm = M[mat]
    m.box((-W / 2 + .05, -.27, .40), (W / 2 - .05, .18, .43), hm, None, .01)
    m.box((-W / 2 + .06, -.265, .34), (W / 2 - .06, -.24, .40), hm)
    for z, y in ((.90, .285), (.74, .25), (.58, .215)):
        m.beam((-W / 2 + .04, y, z), (W / 2 - .04, y, z), .028, .095 if z > .8 else .075, hm)
    for k in range(1, 3):
        x = -W / 2 + W * k / 3
        m.beam((x, .19, .43), (x, .285, .92), .06, .026, b, up=(0, 1, 0))
    for s in (-1, 1):
        x = s * (W / 2 - .02)
        m.tube(catmull([(x, .33, .97), (x, .28, .90), (x, .20, .50), (x, .19, .28), (x, .26, 0)], 8), [.030], b, sides=8)
        m.tube(catmull([(x, .255, .72), (x, .02, .70), (x, -.24, .69), (x, -.32, .63), (x, -.29, .55), (x, -.23, .50), (x, -.24, .36), (x, -.29, .12), (x, -.25, 0)], 7), .027, b, sides=8)
        m.beam((x, -.22, .37), (x, .19, .37), .045, .06, b)


def armchair_arts(m, M, W=.72, D=.72, mat="wood_mid", cloth="brocade"):
    """低くゆったりした木の肘掛け椅子（3階ホール）"""
    b = hm = M[mat]
    for s in (-1, 1):
        x = s * (W / 2 - .02)
        m.box((x - .035, -D / 2 - .03, .57), (x + .035, D / 2 - .06, .60), b, None, .01)
        m.box((x - .025, -D / 2, 0), (x + .025, -D / 2 + .055, .57), b, None, .006)
        m.beam((x, D / 2 - .08, 0), (x, D / 2 - .12, .60), .045, .05, b, up=(0, 1, 0))
        m.box((x - .018, -D / 2 + .02, .24), (x + .018, D / 2 - .08, .32), b, None, .006)
        m.tube(scroll((x, -D / 2 - .01, .575), (0, -1, 0), (0, 0, -1), .035, 1.0), .012, b, sides=6)
    m.box((-W / 2 + .03, -D / 2 + .01, .22), (W / 2 - .03, -D / 2 + .045, .32), hm, None, .008)
    superbox(m, (0, -.05, .37), (W - .12, D - .08, .17), M[cloth], .22, crown=.35)
    R, T = m.R.copy(), m.T.copy()
    m.frame(T + R @ np.array([0, .24, .42]), xaxis=R[:, 0], zaxis=R @ unit((0, .34, .94)))      # 背は少し後ろへ倒す
    superbox(m, (0, .02, .24), (W - .12, .15, .56), M[cloth], .2)
    m.R, m.T = R, T


def chandelier(m, M, x, y, zc, drop, n=(5, 6), R=(.36, .30), dz=(.0, -.20), shade=.085, metal="bronze", glass="tulip_warm", tilt=(.15, -.55)):
    """花形ガラスのシャンデリア。zc=天井、drop=天井から中心の胴まで"""
    z = zc - drop
    mt = M[metal]
    m.lathe([(.075, 0), (.075, -.012), (.05, -.03), (.03, -.055), (.012, -.07)], mt, (x, y, zc), seg=20)
    m.tube([(x, y, zc - .05), (x, y, z + .18)], .0085, mt, sides=8)
    m.lathe([(.001, .20), (.014, .19), (.012, .17), (.03, .155), (.045, .13), (.028, .10), (.018, .08), (.022, .05), (.05, .02), (.062, -.02), (.05, -.07), (.03, -.10),
             (.026, -.14), (.042, -.17), (.046, -.20), (.03, -.24), (.014, -.26), (.02, -.285), (.012, -.31), (.001, -.325)], mt, (x, y, z), seg=22)
    c = np.array([x, y, z])
    for ring, (k, r, h, tl) in enumerate(zip(n, R, dz, tilt)):
        for i in range(k):
            a = 2 * math.pi * (i + .5 * ring) / k + .3
            d = np.array([math.cos(a), math.sin(a), 0])
            up = np.array([0, 0, 1.0])
            e = c + d * r + up * (h + .05)
            P = catmull([c + d * .03 + up * (h * .5 + .02), c + d * r * .35 + up * (h - .06), c + d * r * .75 + up * (h - .04), e], 8)
            m.tube(P, np.linspace(.010, .006, len(P)), mt, sides=7)
            m.tube(scroll(c + d * r * .45 + up * (h + .035), d, up, .058, 1.5, math.pi), .005, mt, sides=6)
            m.tube(scroll(c + d * r * .30 + up * (h - .11), d, -up, .045, 1.4, math.pi), .0045, mt, sides=6)
            for f in (-1, 1):                                    # 腕に付く葉
                s = np.cross(d, up) * f
                q = c + d * r * .62 + up * (h - .045)
                m.tube([q, q + s * .02 + up * .03 + d * .01, q + s * .035 + up * .075 + d * .03], [.003, .009, .001], mt, sides=5)
            ax = unit(d + up * tl)
            m.lathe([(.012, -.01), (.026, 0), (.03, .014), (.022, .026)], mt, e, seg=12)
            tulip(m, e + ax * .012, ax, shade, shade * 1.55, M[glass], 6)
            globe(m, e + ax * shade * .75, shade * .36, M["bulb_warm"], 12)


# ------------------------------------------------------------------ 寝室
def cabinet_doors(w, x0, x1, z0, z1, mat="wood_cab"):
    """壁に作り付けの戸棚の両開き扉"""
    m = w.m
    w.loops(x0, x1, z0, z1, [(0, 0), (0, .03), (.012, .04), (.045, .04), (.06, .028), (.065, .016)], mat)
    a, b, c, d = x0 + .065, x1 - .065, z0 + .065, z1 - .065
    mid = (a + b) / 2
    for p, q in ((a, mid - .003), (mid + .003, b)):
        k = 4
        for i in range(k):
            xa, xb = p + (q - p) * i / k, p + (q - p) * (i + 1) / k
            w.rect(xa + .0008, xb - .0008, c, d, 0, .018, mat, m.jitter(.10, .03))
    w.rect(mid - .022, mid + .022, c, d, .018, .028, mat, .85, .004)
    for x, s in ((a - .01, 1), (b + .01, -1)):
        for z in (c + .05, d - .17):
            p, q = sorted((x - s * .045, x + s * .055))
            w.rect(p, q, z, z + .12, .02, .043, "brass_pale", None, .003)
            w.rect(x - .006, x + .006, z - .004, z + .124, .04, .052, "brass_pale", None, .005)
    zc = (z0 + z1) / 2 - .03
    w.rect(mid - .045, mid + .045, zc - .08, zc + .08, .028, .034, "brass_pale", None, .003)
    for s in (-1, 1):
        w.rect(mid + s * .02 - .009, mid + s * .02 + .009, zc - .06, zc + .06, .034, .05, "brass_pale", None, .006)


def brass_bed(m, M, W=.98, L=2.30, Hf=.78, Hh=1.045):
    """真鍮のベッド。足もとが -Y、枕が +Y。中心の足もとが原点"""
    br, h = M["brass_bed"], W / 2

    def post(x, y, H):
        m.lathe([(.016, 0), (.018, .02), (.013, .035), (.016, .05), (.016, H - .14), (.024, H - .135), (.024, H - .12), (.017, H - .11), (.03, H - .09), (.034, H - .07),
                 (.026, H - .045), (.014, H - .035), (.022, H - .02), (.02, H - .005), (.001, H)], br, (x, y, 0), seg=16)

    def rod(a, b, r=.0095):
        m.tube([a, b], r, br, sides=10)

    def bead(p, r=.017):
        m.lathe([(.001, -r), (r * .75, -r * .7), (r, 0), (r * .75, r * .7), (.001, r)], br, p, seg=12)
    for x in (-h, h):
        post(x, 0, Hf)
        post(x, L, Hh)
    # 足もと
    z1, z2, z3 = Hf - .09, Hf - .255, .27
    rod((-h, 0, z1), (h, 0, z1), .011)
    rod((-h, 0, z2), (h, 0, z2), .009)
    rod((-h, 0, z3), (h, 0, z3), .012)
    for k in range(1, 6):
        x = -h + W * k / 6
        rod((x, 0, .07 if k == 3 else z3), (x, 0, z2), .008)
        bead((x, 0, z2 + .012))
    rod((0, 0, z2), (0, 0, z1 + .02), .009)
    m.lathe([(.008, 0), (.018, .012), (.012, .03), (.001, .075)], br, (0, 0, z1), seg=12)
    # 頭
    z1, z2 = Hh - .09, Hh - .26
    rod((-h, L, z1), (h, L, z1), .011)
    rod((-h * .68, L, z2), (h * .68, L, z2), .009)
    rod((-h, L, .30), (h, L, .30), .012)
    for x, a, b in ((-h * .68, .30, z1 + .05), (h * .68, .30, z1 + .05), (0, .30, z1 + .03), (-h * .34, .30, z2), (h * .34, .30, z2)):
        rod((x, L, a), (x, L, b), .0085)
        bead((x, L, b + .008))
    bead((0, L, z2), .02)
    for x in (-h + .02, h - .02):
        m.box((x - .012, 0, .24), (x + .012, L, .29), M["iron_black"])


def bedspread(m, M, W=.98, L=2.30, z=.52, hem=.045, seed=4):
    """菱格子の掛け布。片側（+X）は床近くまでひだを作って垂れる"""
    g = np.random.default_rng(seed)
    nu, nv = 150, 150
    # 断面の道のり s：-X 側の垂れ → 天面 → +X 側の垂れ
    h = W / 2 + .035
    dropL, dropR = .26, z - hem
    S = np.linspace(0, dropL + 2 * h + dropR, nu)
    y = np.linspace(.035, L - .03, nv)
    V = np.zeros((nv, nu, 3))
    q = (y - (L - .42)) / np.where(y < L - .42, .52, .30)         # 枕のふくらみ
    pil = np.exp(-np.abs(q) ** 2.2) * .19
    ph = np.cumsum(g.uniform(.6, 1.5, nv))
    ph = ph / ph[-1] * 2 * np.pi * 8
    lump = lambda a, b: .008 * np.sin(5.1 * a + 2 * b + .4) + .006 * np.sin(9.3 * b - 3 * a) + .004 * np.sin(17 * a + 11 * b)
    r = .085
    for j, yy in enumerate(y):
        zt = z + pil[j]
        foot = np.clip((yy - .035) / .10, 0, 1)
        zt = zt - .05 * (1 - foot) ** 2
        for i, s in enumerate(S):
            if s < dropL:
                k = (dropL - s) / dropL
                V[j, i] = (-h - .01 * math.sin(ph[j]) * k, yy, zt - r * .5 - (dropL - s))
            elif s < dropL + 2 * h:
                x = s - dropL - h
                e = np.clip((h - abs(x)) / r, 0, 1)
                V[j, i] = (x, yy, zt - r * .5 * (1 - math.sqrt(max(0, 1 - (1 - e) ** 2))) + lump(x, yy) - pil[j] * .30 * abs(x / h) ** 3)
            else:
                k = (s - dropL - 2 * h) / dropR
                zz = zt - r * .5 - k * (zt - r * .5 - hem) - pil[j] * .30 * (1 - k)
                a = .017 * k ** 1.4 * (.30 + .70 * yy / L)
                V[j, i] = (h + .02 * k - .045 * k * max(0, 1 - yy / .45) + a * (math.sin(ph[j] + 1.2 * k) + .35 * math.sin(2 * ph[j] + 1)), yy + .008 * k * math.cos(ph[j]), zz + .020 * k * math.sin(ph[j] * .5 + .6))
    uv = np.stack(np.meshgrid(S, y), -1)
    m.grid(V, M["bedspread"], None, True, uv=uv)
    # 足もとの垂れ
    n = 60
    x = np.linspace(-h, h, n)
    P = np.stack([np.stack([x, .035 - .012 * k * np.abs(np.sin(x * 9)) - .01 * k, np.full(n, z - .075 - .22 * k)], 1) for k in np.linspace(0, 1, 6)])
    m.grid(P, M["bedspread"], None, True, uv=np.stack(np.meshgrid(x + h + dropL, np.linspace(0, -.22, 6)), -1))
    m.box((-W / 2 + .02, .04, .28), (W / 2 - .02, L - .03, z - .06), M["sheet"], .8)


def round_table(m, M, r=.36, H=.61, mat="wood_red"):
    """彫刻のある一本脚の丸テーブル"""
    b = M[mat]
    m.lathe([(r * .90, H - .055), (r * .97, H - .05), (r, H - .035), (r * 1.01, H - .022), (r * .985, H - .006), (r * .96, H), (r * .92, H - .003)], b, seg=56)
    q = np.linspace(0, 2 * np.pi, 56, endpoint=False)            # 天板は1枚の板
    m.add(np.stack([r * .925 * np.cos(q), r * .925 * np.sin(q), np.full(56, H - .003)], 1), [tuple(range(56))], b, 2.6)
    seg = 96                                                     # 波形の幕板
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    lo = H - .105 - .022 * np.abs(np.sin(a * 6)) - .012 * np.cos(a * 12)
    R = r * .87
    V = np.concatenate([np.stack([R * np.cos(a), R * np.sin(a), np.full(seg, H - .05)], 1), np.stack([R * 1.01 * np.cos(a), R * 1.01 * np.sin(a), lo], 1)])
    m.add(V, [(k, seg + k, seg + (k + 1) % seg, (k + 1) % seg) for k in range(seg)], b, None, True)
    for k in range(12):
        q = (k + .5) * math.pi / 6
        d = np.array([math.cos(q), math.sin(q), 0])
        s = np.array([-d[1], d[0], 0])
        c = d * (R + .006) + (0, 0, H - .085)
        for f in (-1, 1):
            m.tube(scroll(c + s * f * .025, s * f, (0, 0, -1), .028, 1.2), .006, b, sides=5)
    m.lathe([(.05, .15), (.085, .165), (.09, .185), (.06, .20), (.045, .22), (.06, .25), (.078, .29), (.07, .33), (.045, .36), (.05, .385), (.075, .40), (.07, .42), (.05, .44),
             (.07, .49), (.12, H - .06)], b, seg=28)
    for k in range(8):
        q = k * math.pi / 4
        d = np.array([math.cos(q), math.sin(q), 0])
        m.tube([d * .058 + (0, 0, .235), d * .083 + (0, 0, .285), d * .055 + (0, 0, .345)], [.004, .014, .004], b, sides=6)
    for k in range(4):
        q = k * math.pi / 2 + .5
        d = np.array([math.cos(q), math.sin(q), 0])
        z = np.array([0, 0, 1.0])
        P = catmull([d * .03 + z * .19, d * .12 + z * .21, d * .20 + z * .13, d * .26 + z * .055, d * .335 + z * .035], 9)
        m.tube(P, np.interp(np.linspace(0, 1, len(P)), [0, .4, .8, 1], [.045, .036, .026, .02]), b, sides=9)
        m.tube(scroll(d * .335 + z * .045, d, z, .042, 1.3, -math.pi / 2), .015, b, sides=7)
        m.tube(scroll(d * .15 + z * .235, d, z, .05, 1.4, math.pi), .013, b, sides=7)


def bentwood_chair(m, M, H=.92, zs=.45, mat="wood_black"):
    """曲木の椅子（背が +Y）"""
    b = M[mat]
    a = np.linspace(0, 2 * np.pi, 49)
    pw = lambda v, e: np.sign(v) * np.abs(v) ** e
    sx, sy = pw(np.cos(a), .55), pw(np.sin(a), .55)
    sx = sx * (1 - .07 * sy)                                     # 前が少し広い
    m.tube(np.stack([.200 * sx, .195 * sy - .01, np.full(49, zs - .012)], 1), .017, b, sides=9)
    rings = [(.001, .000), (.45, -.004), (.80, .003), (.96, .006), (1.0, -.004)]
    m.grid(np.stack([np.stack([.200 * k * sx, .195 * k * sy - .01, np.full(49, zs + z)], 1) for k, z in rings]), M["wood_seat"], None, True)
    hoop = catmull([(-.17, .175, 0), (-.165, .165, .22), (-.165, .165, zs), (-.18, .20, zs + .2), (-.165, .235, H - .12), (-.09, .255, H - .015), (0, .26, H),
                    (.09, .255, H - .015), (.165, .235, H - .12), (.18, .20, zs + .2), (.165, .165, zs), (.165, .165, .22), (.17, .175, 0)], 8)
    m.tube(hoop, .0145, b, sides=9)
    for x0, x1 in ((-.10, -.105), (-.05, -.055), (0, 0), (.05, .055), (.10, .105)):
        zt = H - .02 - 1.8 * x1 ** 2 * 3
        m.tube(catmull([(x0, .165, zs), (x1 * 1.15, .205, zs + .22), (x1, .248, zt)], 6), .0075, b, sides=7)
    for s in (-1, 1):
        m.tube(catmull([(s * .13, -.145, zs - .02), (s * .15, -.165, .24), (s * .172, -.19, 0)], 7), np.linspace(.018, .012, 15), b, sides=9)
    ring = np.stack([.155 * np.cos(a), .150 * np.sin(a), np.full(len(a), .23)], 1)
    m.tube(ring, .009, b, sides=7)
    for s in (-1, 1):
        m.tube(catmull([(s * .148, -.16, .30), (s * .10, -.165, .385), (0, -.18, zs - .03)], 6), .008, b, sides=6)


# ------------------------------------------------------------------ リビング
def rococo_seat(m, M, W=.86, D=.80, seats=1, back=.735, mat="velvet", wood="wood_gold"):
    """猫脚の布張りソファ。seats=1 で一人掛け、3 で三人掛け。正面が -Y"""
    vm, wm = M[mat], M[wood]
    h, d = W / 2, D / 2
    # 右の肘掛けの先 → 背 → 左の肘掛けの先、と回る平面の道
    half = [(-h + .050, -d + .10), (-h + .012, -d + .24), (-h, -.02), (-h + .006, d - .24), (-h + .045, d - .10), (-h + .14, d - .015), (-h * .5, d + .012)]
    P = catmull([(x, y, 0) for x, y in half + [(0, d + .022)] + [(-x, y) for x, y in half[::-1]]], 12)
    n = len(P)
    T = unit(np.gradient(P, axis=0))
    N = np.stack([-T[:, 1], T[:, 0], np.zeros(n)], 1)            # 外向き
    if (P[n // 2] - P.mean(0)) @ N[n // 2] < 0:
        N = -N
    tl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.abs(tl / tl[-1] - .5) * 2                             # 0=背の中央 1=肘掛けの先
    x = P[:, 0] / h
    armh, backh, crest, zf = .455, back, .070, .150              # 肘掛け・背の高さ、台輪の下端
    k0, k1 = (.40, .60) if seats == 1 else (.52, .67)            # 背から肘掛けへ下りる範囲
    rise = np.clip((k1 - q) / (k1 - k0), 0, 1)
    rise = rise * rise * (3 - 2 * rise)
    if seats == 1:
        hump = 1.15 * np.exp(-(x / .30) ** 2) - .55 * np.exp(-((np.abs(x) - .52) / .13) ** 2) + .55 * np.exp(-((np.abs(x) - .82) / .15) ** 2)
    else:
        hump = 1.30 * np.exp(-(x / .20) ** 2) - .5 * np.exp(-((np.abs(x) - .34) / .06) ** 2) + .75 * np.exp(-((np.abs(x) - .60) / .17) ** 2) - .3 * np.exp(-((np.abs(x) - .90) / .06) ** 2)
    Ht = armh + rise * (backh - armh + crest * hump)
    th = .055 + .045 * rise
    rows = []
    for k in np.linspace(0, 1, 8):                               # 外側の面：下から上へ、少しふくらむ
        rows.append(np.c_[(P + N * (.014 * np.sin(np.pi * k) - .004))[:, :2], zf + .06 + (Ht - .02 - zf - .06) * k])
    for f in (.3, .55, .8):
        rows.append(np.c_[(P - N * (th * .5 * (1 - np.cos(f * np.pi)))[:, None])[:, :2], Ht - .02 + .03 * np.sin(f * np.pi)])
    dark = []
    for k in np.linspace(0, 1, 26):                              # 内側の面：ボタン留めのくぼみ
        z = Ht - .02 + (.26 - Ht + .02) * k
        u, v = tl / .118, (Ht - z) / .118
        tuft = 1 - np.abs(np.sin(np.pi * (u + v) / 2) * np.sin(np.pi * (u - v) / 2)) ** .42
        dip = .062 * tuft * rise * np.clip(np.sin(np.pi * np.clip(k * 1.2 + .08, 0, 1)) * 2.2, 0, 1)
        rows.append(np.c_[(P - N * (th + .012 + .040 * np.sin(np.pi * min(k * 1.05, 1)) * rise - dip)[:, None])[:, :2], z])
        dark.append(1.12 - .85 * np.clip(dip / .062, 0, 1) ** .8)
    k = np.vstack([np.ones((len(rows) - len(dark), n)), dark])   # くぼみの底は暗く
    m.grid(np.stack(rows), vm, ((k[1:, 1:] + k[1:, :-1] + k[:-1, 1:] + k[:-1, :-1]) / 4).ravel(), True)
    ux, uz = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    # 肘掛け：布張りの丸い枕と、先の渦
    for f, idx in ((-1, np.nonzero((q > k1 - .05) & (P[:, 0] < 0))[0]), (1, np.nonzero((q > k1 - .05) & (P[:, 0] > 0))[0][::-1])):
        A = (P - N * .040)[idx] + uz * (armh - .012)
        r = np.full(len(A), .062)
        r[:3], r[-4:] = (.045, .055, .060), (.040, .052, .058, .061)
        m.tube(A, r, vm, sides=16)
        a = P[idx[0]]
        m.tube(scroll(a + np.array([0, -.030, armh - .030]), (0, -1, 0), (0, 0, 1), .052, 1.5, math.pi / 2), .015, wm, sides=8)
        m.tube(catmull([a + (0, -.042, armh - .07), a + (0, .012, armh - .15), a + (0, .010, zf + .13), a + (0, -.016, zf + .05)], 7), .020, wm, sides=8)
        cabriole(m, a + (0, -.005, zf + .05), a + (f * .020, -.050, 0), .032, .013, wm, .034, (f * .5, -1, 0))
        cabriole(m, (f * (h - .12), d - .06, zf + .05), (f * (h - .06), d + .035, 0), .030, .013, wm, .034, (f * .5, 1, 0))
    # 木の縁取り：背の上端から、肘掛けの付け根の渦まで
    j = np.nonzero(q < k1 + .03)[0]
    m.tube(np.c_[(P + N * .006)[j][:, :2], Ht[j] - .004], .019, wm, sides=9)
    m.tube(np.c_[(P - N * .022)[j][:, :2], Ht[j] + .010], .010, wm, sides=8)
    for e, f in ((j[0], 1), (j[-1], -1)):
        t = T[e] * -f                                            # 背の側へ向く
        m.tube(scroll(np.r_[(P + N * .008)[e][:2], Ht[e] + .022], -t, -uz, .034, 1.4, math.pi / 2), .011, wm, sides=7)
    m.tube(np.c_[(P + N * .004)[:, :2], np.full(n, zf + .034)], .020, wm, sides=8)
    # 背の飾り
    c = P[n // 2] + uz * (Ht[n // 2] + .010) + N[n // 2] * .004
    for f in (-1, 1):
        m.tube(scroll(c + ux * f * .045 + uz * .014, ux * f, uz, .036, 1.3, math.pi), .009, wm, sides=7)
        m.tube(catmull([c + ux * f * .02, c + ux * f * .10 + uz * .010, c + ux * f * .17 - uz * .020], 6), np.linspace(.016, .004, 13), wm, sides=7)
        m.tube([c + ux * f * .01 + uz * .01, c + ux * f * .03 + uz * .042, c + ux * f * .022 + uz * .066], [.008, .013, .002], wm, sides=7)
    m.tube([c, c + uz * .045, c + uz * .080], [.016, .02, .002], wm, sides=8)
    # 座：波形の台輪とクッション
    xs = np.linspace(-h + .05, h - .05, 41)
    bow = -d + .050 - .045 * np.cos(xs / (h - .05) * np.pi / 2)
    wave = .012 * np.cos(xs / h * np.pi * (3 if seats == 1 else 7))
    V = np.concatenate([np.stack([xs, bow + dy, np.full(41, zz) + (wave if zz < .28 else 0)], 1) for dy, zz in ((.02, zf - .012), (-.004, zf + .004), (-.012, zf + .05), (.0, zf + .085), (.02, zf + .09))])
    m.add(V, [(r * 41 + i, r * 41 + i + 1, r * 41 + 42 + i, r * 41 + 41 + i) for r in range(4) for i in range(40)], wm, None, True)
    m.box((-h + .05, -d + .06, zf + .03), (h - .05, d - .16, zf + .10), vm, .7)
    m.box((-h + .17, d - .17, zf + .03), (h - .17, d - .04, zf + .10), vm, .7)
    sw = (W - .15) / seats
    for k in range(seats):
        superbox(m, (-W / 2 + .075 + sw * (k + .5), -.055, zf + .150), (sw - .004, D - .12, .155), vm, .30, crown=.45, nu=44, nv=20)


def low_table(m, M, W=1.40, D=.95, H=.42, mat="wood_table"):
    """棚付きの低いテーブル"""
    b = hm = M[mat]
    m.box((-W / 2, -D / 2, H - .035), (W / 2, D / 2, H), hm, None, .007)
    m.box((-W / 2 + .03, -D / 2 + .03, H - .085), (W / 2 - .03, D / 2 - .03, H - .035), hm, .8)
    for x in (-W / 2 + .045, W / 2 - .045):
        for y in (-D / 2 + .045, D / 2 - .045):
            m.box((x - .028, y - .028, 0), (x + .028, y + .028, H - .035), b, None, .005)
    m.box((-W / 2 + .05, -D / 2 + .05, .13), (W / 2 - .05, D / 2 - .05, .15), hm, .85, .004)


def tv_set(m, M, W=.95, H=.80, D=.50):
    """ブラウン管テレビ（正面 -Y）"""
    k = M["tv_body"]
    h = W / 2
    w = Wall(m, M, m.T.copy(), m.R[:, 0])
    R, T = m.R.copy(), m.T.copy()
    y = D / 2
    m.box((-h, -y, .02), (h, -y + .16, H), k, None, .018)
    m.box((-h * .82, -y + .16, .08), (h * .82, y - .12, H * .93), k, .8, .04)
    m.box((-h * .6, y - .12, .14), (h * .6, y, H * .75), k, .7, .04)
    m.box((-h * .8, -y + .04, 0), (h * .8, y - .1, .03), k, .7)
    w.loops(-h + .055, h - .055, .135, H - .05, [(0, y), (.012, y + .010), (.026, y + .010), (.036, y + .001)], "tv_body", 1.25)
    m.R, m.T = R, T
    # ふくらんだ画面
    a, b = np.linspace(-1, 1, 21), np.linspace(-1, 1, 17)
    X, Z = np.meshgrid(a, b)
    hw, zc, hz = h - .092, (.135 + H - .05) / 2, (H - .185) / 2 - .037
    P = np.stack([X * hw * (1 - .012 * Z ** 2), -y - .002 - .016 * (1 - .55 * X ** 2 - .45 * Z ** 2), zc + Z * hz * (1 - .012 * X ** 2)], -1)
    m.grid(P, M["tv_screen"], None, True)
    m.box((-.035, -y - .003, H - .036), (.035, -y, H - .022), M["silver"])
    m.box((-h + .07, -y - .004, .05), (h - .07, -y, .10), k, .75, .003)
    for x in (.18, .22, .26, .30):
        m.box((x, -y - .008, .068), (x + .022, -y, .082), k, 1.6, .002)
    m.box((h - .14, -y - .006, .064), (h - .10, -y, .086), M["silver"], .8, .002)


def tv_stand(m, M, W=1.86, D=.52, H=.59, mat="wood_table"):
    """テレビ台：上段は棚、下段は引き出し3つ"""
    b = hm = M[mat]
    h, y = W / 2, D / 2
    m.box((-h - .025, -y - .025, H - .035), (h + .025, y, H), hm, None, .01)
    m.box((-h - .01, -y - .01, H - .05), (h + .01, y, H - .035), hm, .85, .004)
    m.box((-h - .015, -y - .015, 0), (h + .015, y, .07), hm, .85, .008)
    m.box((-h, y - .02, .07), (h, y, H - .05), b, .5)
    for x in (-h, -h / 3 - .012, h / 3 - .012, h - .035):
        m.box((x, -y, .07), (x + .035, y, H - .05), b, None, .003)
    m.box((-h, -y, .30), (h, y, .325), hm, None, .003)
    m.box((-h, -y, .07), (h, y, .09), hm)
    R, T = m.R.copy(), m.T.copy()
    w = Wall(m, M, T + R @ np.array([0, -y, 0.0]), R[:, 0])
    for k in range(3):
        a = -h + .035 + k * (W - .035) / 3
        c = a + (W - .035) / 3 - .035
        w.rect(a + .004, c - .004, .094, .296, -.02, .004, mat, m.jitter(.05))
        w.loops(a + .004, c - .004, .094, .296, [(0, .004), (.02, .006), (.03, -.002), (.036, -.002)], mat)
        w.rect((a + c) / 2 - .05, (a + c) / 2 + .05, .20, .212, .018, .026, "brass_old", None, .003)
        for s in (-1, 1):
            w.rect((a + c) / 2 + s * .045 - .005, (a + c) / 2 + s * .045 + .005, .20, .212, 0, .02, "brass_old")
    m.R, m.T = R, T
    m.box((-.24, -y + .04, .335), (.20, y - .05, .42), M["tv_body"], 1.1, .005)                 # ビデオデッキ
    m.box((-.20, -y + .036, .385), (.02, -y + .04, .405), M["tv_body"], .5)
    m.box((.06, -y + .036, .36), (.17, -y + .04, .38), M["silver"], .7)


def floor_lamp(m, M, H=1.40, r=.115, metal="steel_lamp", glass="shade_warm"):
    """上を照らす床置きランプ"""
    mt = M[metal]
    m.lathe([(.135, 0), (.14, .008), (.135, .018), (.05, .03), (.018, .045), (.014, .07)], mt, seg=36)
    m.lathe([(.0125, .06), (.0125, H - .24), (.019, H - .235), (.019, H - .20), (.013, H - .195)], mt, seg=14)
    m.lathe([(.016, H - .21), (.034, H - .19), (.032, H - .15), (.045, H - .145)], M["iron_black"], seg=20)
    k = r / .17
    m.lathe([(.034, H - .165), (.06 * k + .012, H - .145), (.105 * k + .004, H - .09), (.155 * k, H - .02), (r, H), (r - .006, H), (.10 * k, H - .075), (.03, H - .13)], M[glass], seg=40)


def octagon(w, x, z, r, mat="gilt", inner="lake_view"):
    """八角形の額"""
    m, M = w.m, w.M
    a = np.pi / 8 + np.arange(8) * np.pi / 4
    k = 1 / math.cos(np.pi / 8)
    w.on()
    prof = [(r, 0), (r, .03), (r * .97, .045), (r * .90, .035), (r * .86, .048), (r * .80, .042), (r * .77, .02), (r * .74, .02), (r * .72, .03), (r * .69, .012)]
    V = np.concatenate([np.stack([x + q * k * np.cos(a), np.full(8, -d), z + q * k * np.sin(a)], 1) for q, d in prof])
    m.add(V, [(i * 8 + j, i * 8 + (j + 1) % 8, i * 8 + 8 + (j + 1) % 8, i * 8 + 8 + j) for i in range(len(prof) - 1) for j in range(8)], M[mat])
    p = V[-8:]
    uv = (p[:, [0, 2]] - (x, z)) / (2 * r * .69) + .5
    m.add(p, [list(range(8))], M[inner], uv=uv[None])
    m.world()
