# -*- coding: utf-8 -*-
"""古い洋館の造作：格天井・漆喰の組み紐・羽目板・木彫りの暖炉・飾り棚・色ガラスの窓・ガス灯・石油ランプ・水まわりの箱など。

合体版だけの部屋（west1.py など）を、19世紀の英国の屋敷として仕上げるための部品。
久遠寺邸は英国から移した由緒ある洋館とされているので、手本はジャコビアン様式を写した19世紀後半の屋敷と、
背景のモデルとされる旧岩崎邸・旧石川組製糸西洋館・西郷従道邸に置いた。
壁に付くものは parts.Wall の座標系（x=右、z=上、d=部屋の側）、置くものは furniture.place の後の座標系で作る。
"""

import math

import numpy as np

from .furniture import cabriole, superbox
from .kit import catmull, unit
from .kitchen import glazed, local, step, turned
from .parts import Wall, corbel, globe, scroll
from .props import front, leg

DEEP = [(0, -.34), (.022, -.34), (.030, -.325), (.012, -.31), (.012, -.235), (.034, -.225), (.050, -.20), (.050, -.115), (.085, -.10), (.135, -.055), (.165, -.040), (.165, -.022), (.195, -.022), (.195, 0)]       # 歯飾りの付く太い回り縁
LOW = [(0, -.16), (.016, -.16), (.022, -.145), (.010, -.135), (.010, -.105), (.040, -.075), (.075, -.035), (.090, -.028), (.090, -.012), (.110, -.012), (.110, 0)]                                                  # 天井の低い部屋の回り縁


# ------------------------------------------------------------------ 天井
def lid(r):
    """天井を壁とみなした座標系：x=X、z=-Y、d=下への出"""
    return Wall(r.m, r.M, (0, 0, r.z + r.H), (1, 0, 0), (0, -1, 0))


def coffer(r, nx, ny, mat="wood_jac", panel="ceil_pressed", D=.15, w=.15, boss=True, area=None):
    """格天井：太い梁を縦横に組み、その間に型押しの板をはめる"""
    m, q = r.m, lid(r)
    x0, x1, y0, y1 = area or (r.x0, r.x1, r.y0, r.y1)
    X, Y = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    k = w / 2
    for x in X:
        t = m.jitter(.08)
        q.rect(x - k, x + k, -y1, -y0, 0, D, mat, t, .010)
        q.rect(x - k * .55, x + k * .55, -y1, -y0, D, D + .016, mat, t * 1.05, .006)
    for y in Y:
        t = m.jitter(.08)
        q.rect(x0, x1, -y - k, -y + k, 0, D - .004, mat, t, .010)
        q.rect(x0, x1, -y - k * .55, -y + k * .55, D - .004, D + .013, mat, t * 1.05, .006)
    for a, b in zip(X, X[1:]):
        for c, d in zip(Y, Y[1:]):
            q.loops(a + k - .002, b - k + .002, -d + k - .002, -c + k - .002, [(0, D * .80), (.018, D * .76), (.030, D * .50), (.060, D * .22), (.075, D * .20), (.082, .010)], mat, m.jitter(.06), cap=panel, cap_tint=m.jitter(.07, .02), uv="unit", shade=(1, .8, 1, .9, .55))
    if boss:
        for x in X[1:-1]:
            for y in Y[1:-1]:
                m.lathe([(.001, -.085), (.020, -.075), (.034, -.050), (.022, -.034), (.052, -.020), (.066, 0)], r.M[mat], (x, y, r.z + r.H - D - .014), 12)


def beams(r, n, along="x", mat="wood_jac", D=.17, w=.17, joists=0, jd=.07, jw=.075, corbels=True):
    """見せかけでない、角を落とした太い梁。joists=梁の間に渡す根太の数"""
    m, z = r.m, r.z + r.H
    a0, a1, b0, b1 = (r.y0, r.y1, r.x0, r.x1) if along == "x" else (r.x0, r.x1, r.y0, r.y1)
    P = lambda a, b, h: (b, a, h) if along == "x" else (a, b, h)
    C = a0 + (a1 - a0) * (np.arange(n) + .5) / n
    for c in C:
        m.box(tuple(np.minimum(P(c - w / 2, b0, z - D), P(c + w / 2, b1, z - .001))), tuple(np.maximum(P(c - w / 2, b0, z - D), P(c + w / 2, b1, z - .001))), r.M[mat], m.jitter(.10), .022)
    E = [a0, *sum(([c - w / 2, c + w / 2] for c in C), []), a1]
    for b in b0 + (b1 - b0) * (np.arange(joists) + .5) / max(joists, 1):
        for a, c in zip(E[::2], E[1::2]):
            p, q = P(a, b - jw / 2, z - jd), P(c, b + jw / 2, z - .001)
            m.box(tuple(np.minimum(p, q)), tuple(np.maximum(p, q)), r.M[mat], m.jitter(.12), .008)
    if corbels:
        for c in C:
            for b, s in ((b0, 1), (b1, -1)):
                w_ = Wall(m, r.M, P(c, b, 0), (-s if along != "x" else 0, s if along == "x" else 0, 0))
                w_.o = np.array(P(c, b, 0), float)
                n_ = -np.cross(w_.up, w_.r)
                if n_ @ np.array(P(0, s, 0), float) < 0:
                    w_ = Wall(m, r.M, w_.o, -w_.r)
                corbel(w_, 0, z - D, w * .85, .24, .15, mat)


def rib(m, P, w, h, mat, closed=False, tint=None):
    """天井の漆喰の細い盛り上げ。P は天井の面の点の列"""
    P = np.asarray(P, float)
    if closed:
        P = np.vstack([P, P[:1]])
    T = unit(np.gradient(P, axis=0))
    if closed:
        T[0] = T[-1] = unit(P[1] - P[-2])
    N = np.stack([-T[:, 1], T[:, 0], np.zeros(len(P))], 1) * w / 2
    z = np.array([0, 0, h])
    m.grid(np.stack([P - N, P - N * .62 - z, P + N * .62 - z, P + N]), mat, tint)


def strapwork(r, s=1.0, mat="plaster_ceil", w=.050, h=.014, area=None):
    """ジャコビアン様式の、漆喰の組み紐の天井：四つ葉の輪と菱形をつなぎ、中心に花"""
    m, M = r.m, r.M
    x0, x1, y0, y1 = area or (r.x0, r.x1, r.y0, r.y1)
    nx, ny = max(1, round((x1 - x0) / s)), max(1, round((y1 - y0) / s))
    sx, sy, z = (x1 - x0) / nx, (y1 - y0) / ny, r.z + r.H
    mt = M[mat]
    a = np.linspace(0, 2 * np.pi, 41)[:-1]
    q = .24 + .075 * np.abs(np.cos(2 * a)) ** .8
    for i in range(nx):
        for j in range(ny):
            cx, cy = x0 + (i + .5) * sx, y0 + (j + .5) * sy
            rib(m, np.stack([cx + np.cos(a) * q * sx, cy + np.sin(a) * q * sy, np.full(40, z)], 1), w, h, mt, True)
            for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                rib(m, [(cx + dx * .5 * sx, cy, z), (cx + dx * .27 * sx, cy + dy * .27 * sy, z), (cx, cy + dy * .5 * sy, z)], w, h * .95, mt)
                rib(m, [(cx + dx * .27 * sx, cy + dy * .27 * sy, z), (cx + dx * .40 * sx, cy + dy * .40 * sy, z)], w, h * .9, mt)
            for k in range(8):
                g = k * math.pi / 4
                m.tube([(cx, cy, z - .010), (cx + math.cos(g) * .055 * sx, cy + math.sin(g) * .055 * sy, z - .020), (cx + math.cos(g) * .115 * sx, cy + math.sin(g) * .115 * sy, z - .004)], [.012, .020, .005], mt, sides=6, flat=.8, ref=(0, 0, 1))
            m.lathe([(.001, -.045), (.022, -.036), (.030, -.012), (.030, 0)], mt, (cx, cy, z), 10)
    for i in range(nx + 1):
        for j in range(ny + 1):
            cx, cy = x0 + i * sx, y0 + j * sy
            if x0 < cx < x1 and y0 < cy < y1:
                rib(m, np.stack([cx + np.cos(a[::2]) * .115 * sx, cy + np.sin(a[::2]) * .115 * sy, np.full(20, z)], 1), w * .8, h, mt, True)
                m.lathe([(.001, -.038), (.030, -.020), (.040, 0)], mt, (cx, cy, z), 10)


def dentils(r, mat, z=-.205, h=.075, w=.050, gap=.045, d0=.045, d1=.085):
    """回り縁の歯飾り"""
    m = r.m
    for s in r.sides:
        L = s.b - s.a - .30
        n = int(L / (w + gap))
        s.w.on()
        for k in range(n):
            x = s.a + .15 + (k + .5) * L / n
            m.box((x - w / 2, -d1, r.H + z), (x + w / 2, -d0, r.H + z + h), r.M[mat], 1.05)
        m.world()


def rose(m, M, x, y, zc, R=.30, mat="plaster_ceil"):
    """灯をつる所の、漆喰の円花"""
    mt = M[mat]
    m.lathe([(R, 0), (R, -.012), (R * .93, -.022), (R * .86, -.014), (R * .80, -.010), (R * .30, -.012), (R * .24, -.034), (R * .10, -.045), (.001, -.045)], mt, (x, y, zc), 40)
    for k in range(12):
        g = k * math.pi / 6
        u = np.array([math.cos(g), math.sin(g), 0])
        c = np.array([x, y, zc - .012])
        m.tube([c + u * R * .28, c + u * R * .52 + (0, 0, -.018), c + u * R * .78 + (0, 0, .002)], [.012, R * .125, .006], mt, sides=7, flat=.35, ref=(0, 0, 1))


# ------------------------------------------------------------------ 壁
def panelled(w, x0, x1, h, mat, pitch=.44, tiers=3, base=.16, d=.030, field=None, frieze=True):
    """床から目の高さまでの、小さな鏡板を積んだ羽目板（ジャコビアン様式）。frieze=笠木の下の、細かい縦みぞの帯"""
    n = max(1, round((x1 - x0) / pitch))
    P = (x1 - x0) / n
    top = h - (.17 if frieze else .06)
    H = (top - base - .03) / tiers
    cells = [(x0 + P * i + .040, x0 + P * (i + 1) - .040, base + .035 + H * j + .035, base + .035 + H * (j + 1) - .030) for i in range(n) for j in range(tiers)]
    w.framed(x0, x1, 0, h, cells, mat, d, field=field, raised=False, w=.022, deep=.018)
    w.strip(x0, x1, 0, [(d + .024, 0), (d + .024, base - .035), (d + .014, base - .02), (d + .006, base - .008), (d, base)], mat)
    if frieze:
        w.strip(x0, x1, top, [(d, 0), (d + .016, .006), (d + .016, .018), (d, .026)], mat)
        k = max(1, round((x1 - x0) / .052))
        q = (x1 - x0) / k
        w.on()
        for i in range(k):
            c = x0 + (i + .5) * q
            w.m.tube([(c, -d + .004, top + .036), (c, -d + .004, h - .030)], q * .30, w.M[mat], sides=5, tint=1.10 if i % 2 else .8)
        w.m.world()
    w.strip(x0, x1, h - .012, [(d, 0), (d + .014, .006), (d + .014, .020), (d + .040, .040), (d + .056, .046), (d + .056, .062), (0, .066)], mat)


def overdoor(w, a, b, h, mat, gable=True):
    """扉の上の飾り：持ち送りで受けた棚と、低い破風"""
    c, L = (a + b) / 2, (b - a) / 2 + .13
    w.rect(c - L + .02, c + L - .02, h + .10, h + .26, 0, .040, mat, None, .006)
    w.panel(c - L + .10, c + L - .10, h + .13, h + .23, mat, .040, .012, .016)
    for s in (-1, 1):
        corbel(w, c + s * (L - .055), h + .27, .070, .19, .10, mat)
    w.strip(c - L - .03, c + L + .03, h + .26, [(.04, 0), (.07, .010), (.10, .030), (.10, .044), (.135, .052), (.135, .072), (0, .076)], mat)
    if gable:
        z, k = h + .335, .20
        w.on()
        for s in (-1, 1):
            w.m.beam((c + s * (L + .02), -.055, z + .012), (c, -.055, z + k), .11, .034, w.M[mat], up=(0, 0, 1))
        w.m.add([(c - L + .01, -.035, z), (c + L - .01, -.035, z), (c, -.035, z + k - .01)], [(0, 1, 2)], w.M[mat], .8)
        w.m.world()
        shell(w, c, z + .015, .085, .040, mat)


def shell(w, x, z, r, d, mat, tint=1.25):
    """貝殻の彫り"""
    w.on()
    for k in range(7):
        g = math.pi * (k + .5) / 7
        w.m.tube([(x + math.cos(g) * r * .12, -d, z + math.sin(g) * r * .12), (x + math.cos(g) * r * .6, -d - r * .20, z + math.sin(g) * r * .6), (x + math.cos(g) * r, -d - .002, z + math.sin(g) * r)],
                 [r * .04, r * .15, r * .10], w.M[mat], sides=6, tint=tint)
    w.m.world()


def bell_pull(w, x, z=2.05, L=1.05):
    """使用人を呼ぶ、刺繍の帯のひも"""
    w.rect(x - .045, x + .045, z, z + .035, 0, .030, "brass_old", None, .006)
    w.quad(x - .034, x + .034, z - L, z + .005, "tapestry", .020)
    w.on()
    w.m.tube([(x - .042, -.022, z - L), (x + .042, -.022, z - L)], .010, w.M["brass_old"], sides=7)
    w.m.lathe([(.010, 0), (.020, -.02), (.014, -.035), (.026, -.06), (.024, -.15), (.001, -.152)], w.M["fringe"], (x, -.022, z - L - .01), 10)
    w.m.world()


def round_mirror(w, x, z, r=.50, mat="gilt"):
    """丸い大きな鏡"""
    w.on()
    m, M = w.m, w.M
    with local(m, (x, 0, z), 0, 90):
        turned(m, [(r + .085, 0), (r + .090, .020), (r + .060, .045), (r + .030, .040), (r + .018, .055), (r - .004, .030)], M[mat], seg=64)
        m.lathe([(r, .028), (.001, .0281)], M["mirror"], seg=64)
        for k in range(24):
            a = k * math.pi / 12
            globe(m, (math.cos(a) * (r + .066), math.sin(a) * (r + .066), .040), .014, M[mat], 8)
    m.world()
    shell(w, x, z + r + .075, .11, .030, mat, 1.1)


def tapestry(w, x0, x1, z0, z1, mat="tapestry"):
    """壁に掛けた綴れ織り"""
    w.on()
    m = w.m
    m.tube([(x0 - .07, -.040, z1 + .02), (x1 + .07, -.040, z1 + .02)], .014, w.M["wood_jac"], sides=9)
    for x in (x0 - .08, x1 + .08):
        globe(m, (x, -.040, z1 + .02), .026, w.M["brass_old"], 10)
    n = max(3, round((x1 - x0) / .30))
    for k in range(n):
        x = x0 + (x1 - x0) * (k + .5) / n
        m.box((x - .035, -.058, z1 - .03), (x + .035, -.022, z1 + .038), w.M["curtain_wine"], .9, .008)
    u = np.linspace(x0, x1, 25)
    P = np.stack([np.stack([u, -.030 - .010 * np.sin(u * 7 + k) * (.3 + k * .2), np.full(25, z)], 1) for k, z in enumerate(np.linspace(z1 - .02, z0, 6))])
    m.grid(P, w.M[mat], None, True)
    m.world()
    for a, b, c, e in ((x0, x1, z0, z0 + .06), (x0, x1, z1 - .08, z1 - .02)):
        w.rect(a - .004, b + .004, c, e, .018, .052, "curtain_wine", .8, .004)


# ------------------------------------------------------------------ 窓の飾り
def pelmet(w, a, b, z, wood, cloth, out=.17, h=.34, edge="fringe"):
    """窓の上の、木の箱と、たるませた飾り布。a..b は箱の幅、z=箱の下端"""
    m, M = w.m, w.M
    w.rect(a, b, z, z + .070, 0, out, wood, None, .006)
    w.strip(a - .012, b + .012, z + .070, [(out, 0), (out + .012, .006), (out + .012, .016), (out + .034, .040), (out + .034, .052), (0, .056)], wood)
    n = max(1, round((b - a) / .62))
    L = (b - a - .04) / n
    w.on()
    for k in range(n):
        x0 = a + .02 + L * k
        t, v = np.linspace(0, 1, 15), np.linspace(0, 1, 10)
        T, V = np.meshgrid(t, v)
        sag = np.sin(np.pi * T) ** .8
        Z = z + .012 - h * V * (.30 + .70 * sag)
        D = out - .020 + .020 * sag * np.sin(V * 4.5 * np.pi) + .045 * sag * V * (1 - V) * 2
        P = np.stack([x0 + L * T, -D, Z], -1)
        m.grid(P, M[cloth], None, True, uv=np.stack([T * L * 1.4, Z], -1))
        m.tube(P[-1] + (0, -.004, 0), .008, M[edge], sides=6)
        for i in range(0, 14):
            for f in (.25, .75):
                p = P[-1, i] * (1 - f) + P[-1, i + 1] * f
                m.lathe([(.0035, 0), (.0070, -.016), (.0060, -.034), (.0085, -.050), (.001, -.052)], M[edge], p + (0, -.004, 0), 5, m.jitter(.15))
    for x in np.linspace(a + .02, b - .02, n + 1):               # 合わせ目に垂らすひだ
        for k in range(3):
            y = (k - 1) * .026
            m.tube([(x + y, -out - .008, z + .010), (x + y * 1.3, -out - .014, z - h * .45), (x + y * 1.7, -out - .010, z - h * (1.02 - .12 * abs(k - 1)))], [.012, .017, .020], M[cloth], sides=7, tint=.92 + .08 * k)
        m.lathe([(.022, 0), (.026, .008), (.012, .018), (.001, .020)], M["brass_old"], (x, -out - .030, z + .004), 10)
    m.world()


def clip(poly, x0, x1, z0, z1):
    """多角形を長方形で切り取る"""
    for k, v, s in ((0, x0, 1), (0, x1, -1), (1, z0, 1), (1, z1, -1)):
        out = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            a, b = s * (p[k] - v), s * (q[k] - v)
            if a >= 0:
                out.append(p)
            if a * b < 0:
                t = a / (a - b)
                out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
        poly = out
        if len(poly) < 3:
            return []
    return poly


def leaded(w, x0, x1, z0, z1, d, s=.105, border=True, seed=0, tints=("glass_straw", "glass_moss", "glass_rose"), jewel=("glass_ruby", "glass_amber", "glass_cobalt")):
    """鉛の桟で菱形に組んだガラス。border=ふちの色ガラスの帯。まばらに色の付いた菱形が入る"""
    g = np.random.default_rng(seed)
    m, M = w.m, w.M
    a, b, c, e = x0, x1, z0, z1
    if border:
        k = min(.045, (x1 - x0) * .12)
        a, b, c, e = x0 + k, x1 - k, z0 + k, z1 - k
        for p, q, u0, u1, v0, v1 in ((a, b, None, None, z0, c), (a, b, None, None, e, z1), (c, e, x0, a, None, None), (c, e, b, x1, None, None)):
            n = max(2, round((q - p) / .13))
            for i in range(n):
                f0, f1 = p + (q - p) * i / n, p + (q - p) * (i + 1) / n
                w.quad(*((f0, f1, v0, v1) if u0 is None else (u0, u1, f0, f1)), jewel[i % 2], d)
                w.rect(*((f1 - .003, f1 + .003, v0, v1) if u0 is None else (u0, u1, f1 - .003, f1 + .003)), d - .003, d + .003, "lead")
        for u, v in ((x0, z0), (b, z0), (x0, e), (b, e)):
            w.quad(u, u + k, v, v + k, jewel[2], d)
    t = s * 1.45
    w.on()
    for i in range(int((b - a) / s) + 2):
        for j in range(-1, int((e - c) / t * 2) + 2):
            cx, cz = a + (i + (.5 if j % 2 else 0)) * s, c + j * t / 2
            q = clip([(cx - s / 2, cz), (cx, cz - t / 2), (cx + s / 2, cz), (cx, cz + t / 2)], a, b, c, e)
            if q:
                u = g.random()
                mt = "glass_leaded" if u < .62 else tints[int(g.integers(len(tints)))] if u < .95 else jewel[int(g.integers(len(jewel)))]
                m.add([(x, -d, z) for x, z in q], [tuple(range(len(q)))], M[mt], g.uniform(.92, 1.0))
    L = (b - a) + (e - c) * s / t
    for k in range(-int((e - c) / t) - 2, int(L / s) + 3):      # 斜めの桟
        for o in (1, -1):
            xa = a + k * s if o > 0 else a + k * s + 0
            p, q = (xa, c), (xa + o * (e - c) * s / t, e)
            p, q = (xa - (0 if o > 0 else 0), c), q
            u0, u1 = sorted((p[0], q[0]))
            lo, hi = max(u0, a), min(u1, b)
            if hi - lo > .004:
                f = lambda x: c + (x - xa) * o * t / s
                m.beam((lo, -d - .003, f(lo)), (hi, -d - .003, f(hi)), .006, .006, M["lead"], up=(0, 1, 0))
    m.world()
    for q in ((a - .004, a + .004, c, e), (b - .004, b + .004, c, e), (a, b, c - .004, c + .004), (a, b, e - .004, e + .004)):
        w.rect(*q, d - .004, d + .005, "lead")


# ------------------------------------------------------------------ 灯り
def gas_globe(m, M, c, r=.075, h=.115, mat="gas_shade"):
    """上に口の開いた、縁を波形に絞ったガス灯のほや。c=受け口の中心"""
    n, prof = 40, [(.36, 0), (.66, .06), (.96, .32), (1.0, .56), (.84, .80), (.88, .92), (1.08, 1.06)]
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = []
    for i, (q, z) in enumerate(prof):
        k = max(0, i - 3) / 3
        rr = r * q * (1 + .055 * k * np.cos(a * 10))
        V.append(np.stack([c[0] + rr * np.cos(a), c[1] + rr * np.sin(a), c[2] + h * z + .006 * k * np.cos(a * 10)], 1))
    F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(prof) - 1) for j in range(n)]
    m.add(np.concatenate(V), F, M[mat], None, True)
    globe(m, (c[0], c[1], c[2] + h * .45), .016, M["flame"], 8)


def gas_arm(m, M, c, u, R, metal, drop=.10, r=.0075):
    """c から水平な向き u へ伸び、下へたわんで先で立ち上がる管と、栓と受け皿。受け口の中心を返す"""
    c, z = np.asarray(c, float), np.array([0, 0, 1.0])
    m.tube(catmull([c, c + u * R * .28 - z * drop * .75, c + u * R * .72 - z * drop, c + u * R - z * drop * .45, c + u * R + z * .02], 7), r, M[metal], sides=8)
    m.tube(scroll(c + u * R * .36 - z * drop * .20, u, -z, drop * .42, 1.3), r * .7, M[metal], sides=6)
    m.tube(scroll(c + u * R * .68 - z * drop * .35, -u, z, drop * .30, 1.2), r * .55, M[metal], sides=6)
    p = c + u * R
    s = np.array([-u[1], u[0], 0])
    m.tube([p - z * drop * .22 - s * .022, p - z * drop * .22 + s * .022], .0045, M[metal], sides=6)       # ガスの栓
    m.lathe([(.010, 0), (.016, .010), (.012, .022), (.030, .030), (.034, .040), (.028, .044)], M[metal], p, 14)
    return p + z * .040


def gasolier(m, M, x, y, zc, drop, arms=4, R=.34, metal="brass_old", shade="gas_shade", plaster="plaster_ceil", turn=.4, size=1.0):
    """真鍮のガス灯のシャンデリア。ほやは上を向く"""
    z = zc - drop
    if plaster:
        rose(m, M, x, y, zc, min(.34, R * .95), plaster)
    mt = M[metal]
    m.lathe([(.060, 0), (.060, -.012), (.026, -.040), (.012, -.055)], mt, (x, y, zc - (.045 if plaster else 0)), 18)
    m.tube([(x, y, zc - .05), (x, y, z + .10)], .009, mt, sides=9)
    for k in range(1, max(2, int(drop / .28))):
        m.lathe([(.010, -.026), (.019, -.014), (.012, 0), (.019, .014), (.010, .026)], mt, (x, y, zc - .05 - (drop - .20) * k / max(2, int(drop / .28))), 12)
    m.lathe([(.010, .14), (.020, .125), (.014, .105), (.034, .075), (.048, .040), (.044, .010), (.020, -.020), (.026, -.034), (.014, -.052), (.022, -.066), (.012, -.085), (.001, -.100)], mt, (x, y, z), 18)
    for k in range(arms):
        a = turn + 2 * math.pi * k / arms
        u = np.array([math.cos(a), math.sin(a), 0])
        p = gas_arm(m, M, np.array([x, y, z + .030]) + u * .035, u, R - .035, metal)
        gas_globe(m, M, p, .075 * size, .115 * size, shade)
    return x, y, z + .10


def gas_bracket(w, x, z, arms=1, metal="brass_old", shade="gas_shade", R=.17):
    """壁付けのガス灯。灯の位置（空間の点）を返す"""
    m, M = w.m, w.M
    w.on()
    with local(m, (x, 0, z), 0, 90):
        m.lathe([(.055, 0), (.055, .008), (.040, .016), (.026, .020), (.020, .036), (.001, .040)], M[metal], seg=22)
    out = []
    for s in ((0,) if arms == 1 else (-1, 1)):
        u = unit((s * .85, -1, 0)) if s else np.array([0, -1.0, 0])
        p = gas_arm(m, M, (x, -.030, z), u, R, metal, .075, .0065)
        gas_globe(m, M, p, .066, .100, shade)
        out.append(p)
    p = np.mean(out, 0) + (0, -.02, .05)
    m.world()
    return w.at(p[0], p[2], -p[1])


def oil_lamp(m, M, x, y, z, H=.46, shade="oil_shade", font="brass_old", base="brass_old", dome=False, s=1.0):
    """卓上の石油ランプ：台・油つぼ・ほや・乳白の笠。dome=True で、机に使う伏せた笠。炎の位置を返す"""
    c = np.array([x, y, z], float)
    h = H * .42
    m.lathe([(.068 * s, 0), (.070 * s, .008), (.052 * s, .018), (.030 * s, .028), (.016 * s, .050), (.012 * s, h * .55), (.022 * s, h * .64), (.014 * s, h * .72), (.018 * s, h * .80)], M[base], c, 22)
    m.lathe([(.018 * s, h * .78), (.052 * s, h * .86), (.066 * s, h * 1.02), (.056 * s, h * 1.18), (.022 * s, h * 1.27)], M[font], c, 24)
    m.lathe([(.024 * s, h * 1.26), (.028 * s, h * 1.30), (.026 * s, h * 1.42), (.034 * s, h * 1.46), (.030 * s, h * 1.50)], M["brass"], c, 18)
    m.tube([c + (.024 * s, 0, h * 1.36), c + (.058 * s, 0, h * 1.36)], .003, M["brass"], sides=6)
    m.lathe([(.001, -.002), (.009, -.002), (.009, .002), (.001, .002)], M["brass"], c + (.060 * s, 0, h * 1.36), 10)
    f = c + (0, 0, h * 1.62)
    m.lathe([(.004, -.012), (.0095, .0), (.007, .014), (.001, .030)], M["flame"], f, 10)
    turned(m, [(.022 * s, h * 1.48), (.030 * s, h * 1.62), (.020 * s, h * 1.86), (.016 * s, H * .97)], M["glass_jar"], c, 18)
    if dome:
        turned(m, [(.036 * s, H * .92), (.048 * s, H * .90), (.092 * s, H * .80), (.120 * s, H * .66), (.124 * s, H * .60), (.118 * s, H * .60)], M[shade], c, 32)
    else:
        turned(m, [(.040 * s, h * 1.46), (.072 * s, h * 1.58), (.090 * s, h * 1.82), (.082 * s, h * 2.06), (.050 * s, h * 2.24), (.056 * s, h * 2.30)], M[shade], c, 32)
    return tuple(f + (0, 0, .04))


def oil_hanger(m, M, x, y, zc, drop, metal="brass_old", shade="oil_shade", font="glass_moss", r=.17):
    """鎖で吊った石油ランプ。伏せた大きな笠と、その下の油つぼ。灯の位置を返す"""
    z = zc - drop                                                 # 笠のふちの高さ
    mt = M[metal]
    m.lathe([(.040, 0), (.040, -.010), (.014, -.028)], mt, (x, y, zc), 16)
    top = z + r * 1.15 + .10
    m.tube([(x, y, zc - .02), (x, y, top + .10)], .0045, mt, sides=6)
    m.lathe([(.001, .10), (.016, .085), (.045, .050), (.062, .010), (.058, .006)], mt, (x, y, top), 20)      # 煤よけの鐘
    for k in range(3):
        a = .5 + 2 * math.pi * k / 3
        u = np.array([math.cos(a), math.sin(a), 0])
        c = np.array([x, y, 0.0])
        m.tube(catmull([c + u * .020 + (0, 0, top + .06), c + u * r * .85 + (0, 0, top - .03), c + u * (r + .030) + (0, 0, z + .02), c + u * r * .80 + (0, 0, z - .085), c + u * .050 + (0, 0, z - .105)], 6), .0055, mt, sides=6)
        m.tube(scroll(c + u * (r + .030) + (0, 0, z + .045), u, (0, 0, 1), .026, 1.2), .004, mt, sides=5)
    turned(m, [(.046, z + r * .72), (.060, z + r * .70), (r * .62, z + r * .46), (r * .92, z + r * .16), (r, z), (r * .97, z)], M[shade], (x, y, 0), 36)
    turned(m, [(r * 1.01, z - .008), (r * 1.02, z + .010)], mt, (x, y, 0), 36)
    m.lathe([(.001, -.150), (.014, -.140), (.020, -.122), (.050, -.112), (.066, -.085), (.058, -.055), (.026, -.040)], M[font], (x, y, z), 22)
    m.lathe([(.026, -.042), (.030, -.036), (.028, -.010), (.034, -.004)], M["brass"], (x, y, z), 16)
    turned(m, [(.024, z - .006), (.031, z + .020), (.020, z + r * .5), (.017, z + r * .86)], M["glass_jar"], (x, y, 0), 16)
    m.lathe([(.004, .0), (.010, .014), (.007, .028), (.001, .044)], M["flame"], (x, y, z), 10)
    return x, y, z - .02


def lantern(m, M, x, y, zc, drop, metal="iron_black", r=.115, h=.27, n=6):
    """玄関や廊下に下げる、六角の角灯。灯の位置を返す"""
    z, mt = zc - drop, M[metal]
    m.lathe([(.045, 0), (.045, -.010), (.012, -.030)], mt, (x, y, zc), 14)
    m.tube([(x, y, zc - .02), (x, y, z + h + .14)], .0055, mt, sides=6)
    a = np.arange(n + 1) * 2 * math.pi / n + .3
    P = lambda k, q, zz: np.array([x + math.cos(a[k]) * q, y + math.sin(a[k]) * q, zz])
    for k in range(n):
        m.tube([P(k, r * .72, z), P(k, r, z + h)], .006, mt, sides=5)
        for q, zz in ((r * .72, z), (r, z + h), (r * .92, z + h * .72)):
            m.tube([P(k, q, zz), P(k + 1, q, zz)], .006, mt, sides=5)
        for q0, z0, q1, z1, g in ((r * .72, z, r * .92, z + h * .72, "glass_leaded"), (r * .92, z + h * .72, r, z + h, ("glass_ruby", "glass_amber")[k % 2])):
            m.add([P(k, q0, z0), P(k + 1, q0, z0), P(k + 1, q1, z1), P(k, q1, z1)], [(0, 1, 2, 3)], M[g])
        m.add([P(k, r * 1.05, z + h), P(k + 1, r * 1.05, z + h), P(k + 1, r * .30, z + h + .085), P(k, r * .30, z + h + .085)], [(0, 1, 2, 3)], mt)
        m.tube(scroll(P(k, r * 1.06, z + h + .014), (math.cos(a[k]), math.sin(a[k]), 0), (0, 0, 1), .020, 1.1), .003, mt, sides=5)
    m.lathe([(r * .30, .080), (r * .34, .095), (r * .18, .115), (.012, .150)], mt, (x, y, z + h), 12)
    m.lathe([(.001, -.040), (.012, -.030), (.008, -.014), (r * .70, 0), (r * .70, .008)], mt, (x, y, z), n)
    m.lathe([(.014, .008), (.014, .100), (.001, .102)], M["petal_cream"], (x, y, z), 10)
    m.lathe([(.003, .104), (.0085, .118), (.006, .130), (.001, .146)], M["flame"], (x, y, z), 9)
    return x, y, z + .13


def candle_bracket(w, x, z, metal="brass_old", mirror=True):
    """磨いた板を背にした、ろうそくの壁灯。灯の位置を返す"""
    m, M = w.m, w.M
    w.rect(x - .055, x + .055, z - .10, z + .20, 0, .010, metal, None, .004)
    if mirror:
        w.loops(x - .045, x + .045, z - .06, z + .17, [(0, .010), (.004, .016), (.012, .016), (.016, .012)], metal, cap="mirror")
    w.on()
    shell(w, x, z + .20, .055, .010, metal, 1.0)
    w.on()
    m.tube(catmull([(x, -.012, z - .05), (x, -.07, z - .085), (x, -.115, z - .05), (x, -.115, z - .02)], 6), .006, M[metal], sides=7)
    m.lathe([(.008, -.022), (.034, -.012), (.036, -.006), (.012, -.004), (.012, .018)], M[metal], (x, -.115, z), 16)
    m.lathe([(.0095, .016), (.0095, .105), (.001, .108)], M["petal_cream"], (x, -.115, z), 10)
    m.lathe([(.003, .108), (.0080, .122), (.0055, .134), (.001, .150)], M["flame"], (x, -.115, z), 9)
    m.world()
    return w.at(x, z + .14, .135)


# ------------------------------------------------------------------ 暖炉
def mouth(W=1.55, H=1.20):
    """hearth の焚き口の、煙突の出っ張りに開ける穴 (x0, x1, z0, z1)"""
    ox = W / 2 - .17 - .155 - .032
    return -ox - .015, ox + .015, 0, H - .30 - .08


def hearth(w, W=1.55, H=1.20, mat="wood_jac", tile="tile_bottle", fire=True, deep=.20, fender=True, slab="encaustic_brown", D=.15):
    """木彫りの炉棚と、タイルを張った鋳物の焚き口。w=煙突の出っ張りの正面（x=0 が中心）。deep=炉の奥行き（出っ張りより浅く）。火の位置を返す"""
    m, M = w.m, w.M
    h, pw = W / 2, .17
    wi, hi = h - pw, H - .30
    for s in (-1, 1):                                             # 柱形：台座・彫りの鏡板・柱頭の持ち送り
        a, b = sorted((s * h, s * wi))
        w.rect(a, b, 0, H - .055, 0, D, mat, None, .008)
        w.rect(a - .014, b + .014, 0, .15, 0, D + .022, mat, None, .008)
        w.panel(a + .030, b - .030, .20, H - .42, mat, D, .012, .016)
        c = Wall(m, M, w.at((a + b) / 2, H - .055, D), w.r, w.up)
        corbel(c, 0, 0, pw * .80, .27, .085, mat)
    w.rect(-wi, wi, hi, H - .055, 0, D, mat, None, .004)         # 横の帯：中央の貝殻と、左右の唐草
    w.panel(-wi + .02, wi - .02, hi + .035, H - .085, mat, D, .010, .014)
    shell(w, 0, hi + .075, .095, D - .004, mat)
    w.on()
    for s in (-1, 1):
        for k, x in enumerate(np.arange(.19, wi - .07, .125)):
            m.tube(scroll((s * x, -D - .002, hi + .125), (s, 0, 0), (0, 0, 1 if k % 2 else -1), .052, 1.3), np.linspace(.013, .005, 26), M[mat], sides=6, tint=1.3)
    m.world()
    w.strip(-h - .02, h + .02, H - .075, [(D, 0), (D + .014, .006), (D + .014, .016), (D + .060, .034), (D + .075, .036)], mat)
    w.rect(-h - .075, h + .075, H - .040, H, 0, D + .105, mat, None, .010)
    # 焚き口：左右のタイル、鋳物の枠とアーチ
    q = step(w, .045)
    tw = .155
    a = wi - tw
    for s in (-1, 1):
        glazed(q, *sorted((s * wi, s * a)), .0, hi, tile, tw - .003, tw - .003, bond=False, d=.010)
    w.loops(-a, a, -.02, hi, [(0, .050), (0, .072), (.010, .080), (.026, .074), (.034, .060)], "cast_iron")
    ox, ar = a - .032, min(.24, (a - .03) * .75)
    oz = hi - .10 - ar
    xs = np.linspace(-ox, ox, 25)
    zs = oz + ar * np.sqrt(np.clip(1 - (xs / ox) ** 2, 0, 1))
    w.on()
    I = M["cast_iron"]
    m.add([(x, -.058, z) for x, z in zip(xs, zs)] + [(x, -.058, hi - .02) for x in xs], [(k, k + 1, k + 26, k + 25) for k in range(24)], I)
    m.tube(np.stack([xs, np.full(25, -.062), zs], 1), .012, I, sides=6, tint=1.6)
    m.tube(np.stack([xs * 1.0, np.full(25, -.060), zs + .035], 1), .006, I, sides=6, tint=1.5)
    m.add([(x, -.058, z) for x, z in zip(xs, zs)] + [(x, deep - .02, z) for x, z in zip(xs, zs)], [(k, k + 25, k + 26, k + 1) for k in range(24)], M["soot"])
    m.world()
    shell(w, 0, oz + ar + .038, .050, .058, "cast_iron", 1.5)
    w.quad(-ox - .02, ox + .02, 0, oz + ar + .02, "soot", -deep + .02)
    for s in (-1, 1):
        w.on()
        m.add([(s * ox, -.058, 0), (s * ox, deep - .02, 0), (s * ox, deep - .02, oz + .01), (s * ox, -.058, oz + .01)][::s], [(0, 1, 2, 3)], M["soot"], 1.6)
        m.world()
    w.on()
    zt = .30
    for z in (.15, .20, .25, zt):                                 # 火格子
        m.tube(catmull([(-ox + .02, -.050, z), (-ox * .5, -.088, z), (0, -.098, z), (ox * .5, -.088, z), (ox - .02, -.050, z)], 5), .008, I, sides=6, tint=1.3)
    for s in (-1, 1):
        m.tube([(s * ox * .82, -.075, .02), (s * ox * .82, -.075, zt + .06)], .011, I, sides=7, tint=1.3)
        globe(m, (s * ox * .82, -.075, zt + .075), .020, M["brass_old"], 10)
    m.box((-ox + .02, -.05, .115), (ox - .02, deep - .05, .130), I, .8)
    g = np.random.default_rng(int(W * 100))
    for k in range(34):                                           # 石炭と、熾
        x, y = g.uniform(-ox * .86, ox * .86), g.uniform(-.055, deep - .07)
        z = .15 + g.uniform(0, .13) * (1 - abs(x / ox) ** 2)
        r = g.uniform(.026, .042)
        mt = "ember" if fire and g.random() < .55 else "soot"
        with local(m, (x, y, z), g.uniform(0, 360), g.uniform(-40, 40)):
            m.lathe([(.001, -r * .7), (r, -r * .3), (r * .9, r * .4), (.001, r * .7)], M[mt], seg=5, tint=g.uniform(.6, 1.2) if mt == "ember" else 2.2, smooth=False)
    m.world()
    # 床の炉石と、真鍮の炉格子
    f = Wall(m, M, w.at(0, .012, 0), w.r, -np.cross(w.up, w.r))
    w.rect(-h - .10, h + .10, 0, .010, 0, .60, "slab", .75, .003)
    f.quad(-h - .07, h + .07, .10, .57, slab, .0, uv=True)
    if fender:
        w.on()
        e = .50
        for z, r in ((.030, .012), (.150, .011)):
            m.tube(catmull([(-h + .02, -D - .05, z), (-h + .02, -e + .06, z), (-h + .08, -e, z), (0, -e, z), (h - .08, -e, z), (h - .02, -e + .06, z), (h - .02, -D - .05, z)], 4), r, M["brass_old"], sides=8)
        for k in range(17):
            x = -h + .08 + (W - .16) * k / 16
            m.tube([(x, -e, .03), (x, -e, .15)], .0045, M["brass_old"], sides=6)
        for s in (-1, 1):
            globe(m, (s * (h - .045), -e + .022, .178), .022, M["brass"], 10)
        m.world()
    return w.at(0, .34, .16)


def overmantel(w, W, z0, H, mat="wood_jac", D=.16, mirror="mirror", shelves=True):
    """炉棚の上の飾り棚：中央の鏡（または絵）、左右のろくろ挽きの柱と小棚、上に軒"""
    m, M = w.m, w.M
    h, k = W / 2, .24 if shelves else .09
    w.rect(-h, h, z0, z0 + H, 0, .030, mat, .85)
    w.rect(-h, h, z0, z0 + .045, 0, D * .8, mat, None, .006)
    a, z1 = h - k, z0 + H - .17
    w.loops(-a, a, z0 + .055, z1, [(0, .030), (0, .062), (.012, .070), (.030, .060), (.042, .045), (.055, .050), (.066, .036)], mat, cap=mirror, uv="unit")
    if shelves:
        for s in (-1, 1):
            u, v = sorted((s * a, s * h))
            hs = [z0 + .045, z0 + .045 + (z1 - z0) * .45, z1]
            for p, q in zip(hs, hs[1:]):
                w.panel(u + .025, v - .025, p + .05, q - .05, mat, .030, .010, .014, field="lincrusta")
                w.on()
                L = q - p - .024
                x = s * (h - .024)
                m.lathe([(.017, 0), (.017, .025), (.010, .035), (.016, L * .30), (.017, L * .45), (.009, L * .62), (.015, L * .66), (.009, L * .72), (.012, L - .04), (.017, L - .025), (.017, L)], M[mat], (x, -D * .72, p), 12)
                x = s * (a + .020)
                m.lathe([(.017, 0), (.017, .025), (.010, .035), (.016, L * .30), (.017, L * .45), (.009, L * .62), (.015, L * .66), (.009, L * .72), (.012, L - .04), (.017, L - .025), (.017, L)], M[mat], (x, -D * .72, p), 12)
                m.world()
                w.rect(u, v, q - .024, q, .0, D * .86, mat, None, .005)
    w.rect(-h, h, z1, z0 + H - .06, 0, D * .72, mat, None, .005)
    w.on()
    n = max(6, round(W / .085))
    for i in range(n):                                            # 軒の下の、縦みぞ
        x = -h + W * (i + .5) / n
        m.box((x - .022, -D * .72 - .010, z1 + .022), (x + .022, -D * .72 + .004, z0 + H - .072), M[mat], 1.12 if i % 2 else .75, .003)
    m.world()
    w.strip(-h - .02, h + .02, z0 + H - .06, [(D * .72, 0), (D * .72 + .016, .010), (D * .72 + .044, .034), (D * .72 + .060, .038), (D * .72 + .060, .056), (0, .060)], mat)


def garniture(m, M, x, y, z, seed=0, W=1.2):
    """炉棚の上の、時計と燭台とつぼ。奥行きは y が中心"""
    m.box((x - .13, y - .055, z), (x + .13, y + .055, z + .035), M["marble_black"], None, .005)
    m.box((x - .10, y - .045, z + .035), (x + .10, y + .045, z + .215), M["marble_black"], None, .006)
    m.box((x - .115, y - .052, z + .215), (x + .115, y + .052, z + .235), M["marble_black"], None, .005)
    m.lathe([(.055, 0), (.040, .025), (.012, .040), (.018, .058), (.001, .070)], M["brass_old"], (x, y, z + .235), 16)
    with local(m, (x, y - .046, z + .128), 0, 90):
        turned(m, [(.068, 0), (.070, .010), (.058, .012), (.056, .004)], M["brass_old"], seg=28)
        m.lathe([(.058, .003), (.001, .0035)], M["dial"], seg=28, tint=.85)
        for a, L in ((2.2, .030), (.7, .046)):
            m.beam((0, 0, .006), (math.sin(a) * L, math.cos(a) * L, .006), .004, .001, M["frame_black"])
    for s in (-1, 1):
        c = (x + s * W * .28, y, z)
        m.lathe([(.040, 0), (.042, .008), (.018, .018), (.010, .040), (.014, .10), (.009, .14), (.016, .155), (.024, .165), (.012, .170), (.012, .185)], M["brass_old"], c, 16)
        m.lathe([(.0100, .182), (.0100, .185 + .11 - .03 * (s > 0)), (.001, .19 + .11 - .03 * (s > 0))], M["petal_cream"], c, 10)
        c = (x + s * W * .43, y, z)
        m.lathe([(.028, 0), (.030, .010), (.022, .025), (.050, .085), (.052, .115), (.030, .165), (.022, .185), (.034, .205)], M[("tile_peacock", "tile_oxblood", "glaze")[seed % 3]], c, 20)


def stove(m, M, x, y, z, zc, H=1.05, r=.20):
    """円筒形の鋳物のストーブと、天井へ抜ける煙管"""
    I = M["cast_iron"]
    for k in range(3):
        a = .5 + k * 2 * math.pi / 3
        m.tube([(x + math.cos(a) * r * .8, y + math.sin(a) * r * .8, z + .16), (x + math.cos(a) * r * 1.1, y + math.sin(a) * r * 1.1, z)], [.020, .012], I, sides=7)
    m.lathe([(r * .9, .13), (r * 1.08, .15), (r * 1.08, .19), (r, .21), (r * 1.02, .40), (r * 1.10, .42), (r * 1.10, .45), (r, .47), (r * .97, H - .14), (r * 1.12, H - .12), (r * 1.14, H - .09), (r * .80, H - .04), (r * .55, H), (.001, H)], I, (x, y, z), 32)
    m.lathe([(.075, 0), (.075, .02), (.062, .03), (.062, zc - z - H), (.10, zc - z - H - .005)], I, (x, y, z + H - .005), 20)
    for h in (.35, .75):
        m.lathe([(.070, 0), (.070, .03)], I, (x, y, z + H + (zc - z - H) * h), 20, 1.4)
    with front(m, M, (x, y - r * .99, z)) as w:
        w.rect(-.085, .085, .48, .70, -.03, .020, "cast_iron", 1.25, .006)
        for k in range(5):
            w.rect(-.060, .060, .515 + k * .034, .532 + k * .034, .020, .0225, "ember")
        w.rect(-.080, .080, .235, .36, -.03, .018, "cast_iron", 1.15, .006)
        w.on()
        for zz in (.59, .30):
            globe(m, (.062, -.030, zz), .012, M["brass_old"], 8)
        m.world()


# ------------------------------------------------------------------ 家具
def wing_chair(m, M, mat="leather", wood="wood_maho", W=.78, D=.80, H=1.14):
    """背の高い、袖のついた椅子（正面 -Y）"""
    c = M[mat]
    h, d = W / 2, D / 2
    superbox(m, (0, -.03, .335), (W - .20, D - .16, .20), c, .25, nu=32, nv=12, crown=.35)
    m.box((-h + .06, -d + .09, .20), (h - .06, d - .12, .31), c, .75, .015)
    for s in (-1, 1):
        with local(m, (s * (h - .065), .0, 0), s * -3):
            superbox(m, (0, -.02, .40), (.12, D - .12, .38), c, .30, nu=26, nv=12)
            m.tube(catmull([(0, d - .10, .60), (0, .05, .605), (0, -d + .10, .60)], 5), .055, c, sides=12)
        with local(m, (s * (h - .075), d - .235, .84), s * -10, -8):
            superbox(m, (0, 0, 0), (.075, .30, .50), c, .45, nu=26, nv=14)
        cabriole(m, (s * (h - .09), -d + .12, .22), (s * (h - .05), -d + .04, 0), .032, .016, M[wood], .03, (s * .5, -1, 0))
        m.tube([(s * (h - .10), d - .14, .22), (s * (h - .08), d - .02, 0)], [.022, .014], M[wood], sides=8)
    with local(m, (0, d - .16, .32), 0, -10):
        superbox(m, (0, 0, .40), (W - .16, .17, .84), c, .28, nu=36, nv=16, crown=.15)
        for i in range(4):
            for k in range(3 + i % 2):
                globe(m, ((k - (2 + i % 2) / 2) * .16, -.086, .22 + i * .145), .010, c, 8)


def settle(m, M, L=1.5, H=1.45, D=.52, mat="wood_jac", cushion="leather_red"):
    """背の高い木の長椅子（炉ばたに置く。正面 -Y）"""
    b = M[mat]
    with front(m, M, (0, D / 2 - .05, 0)) as w:
        n = max(2, round(L / .42))
        w.rect(-L / 2, L / 2, .10, H, -.045, -.018, mat, .8)
        w.framed(-L / 2, L / 2, .46, H, [(-L / 2 + .04 + (L - .08) * i / n + .025, -L / 2 + .04 + (L - .08) * (i + 1) / n - .025, *z) for i in range(n) for z in ((.56, .98), (1.05, H - .10))], mat, .0, raised=False, w=.018)
        w.strip(-L / 2 - .02, L / 2 + .02, H, [(.0, 0), (.02, .008), (.05, .030), (.05, .045), (-.03, .050)], mat)
    for s in (-1, 1):
        x0, x1 = sorted((s * L / 2, s * (L / 2 - .045)))
        m.box((x0, -D / 2 + .02, 0), (x1, D / 2, .62), b, None, .008)
        m.box((x0, .05, .62), (x1, D / 2, H), b, None, .008)
        m.box((x0 - .012, -D / 2 - .01, .62), (x1 + .012, D / 2 - .06, .665), b, None, .010)
    m.box((-L / 2 + .04, -D / 2 + .03, .38), (L / 2 - .04, D / 2 - .06, .42), b, None, .006)
    with front(m, M, (0, -D / 2 + .05, 0)) as w:
        n = max(2, round(L / .5))
        w.framed(-L / 2 + .04, L / 2 - .04, .02, .385, [(-L / 2 + .04 + (L - .08) * i / n + .04, -L / 2 + .04 + (L - .08) * (i + 1) / n - .04, .09, .33) for i in range(n)], mat, .0, raised=False, w=.018)
    if cushion:
        superbox(m, (0, -.02, .455), (L - .11, D - .10, .085), M[cushion], .14, nu=44, nv=10, crown=.2)


def armillary(m, M, H=1.15, r=.26, stand="wood_jac"):
    """真鍮の天球儀"""
    b, B = M[stand], M["brass_old"]
    leg(m, b, 0, 0, H - r - .10, .045)
    for k in range(3):
        a = k * 2 * math.pi / 3 + .4
        d = np.array([math.cos(a), math.sin(a), 0])
        m.tube(catmull([d * .03 + (0, 0, .20), d * .14 + (0, 0, .13), d * .26 + (0, 0, .015)], 5), .018, b, sides=8)
    c = np.array([0, 0, H])
    t = np.linspace(0, 2 * np.pi, 57)
    ring = lambda u, v, q, w, k=1.0: m.tube(c + np.outer(np.cos(t) * q, u) + np.outer(np.sin(t) * q, v), w, B, sides=6, tint=k)
    ux, uy, uz = np.eye(3)
    ring(ux, uy, r * 1.12, .013)
    ring(uy, uz, r * 1.04, .010)
    n = unit((0, math.sin(math.radians(55)), math.cos(math.radians(55))))
    e1, e2 = ux, np.cross(n, ux)
    ring(e1, e2, r, .006)
    for f in (.42, -.42):
        q = math.sqrt(1 - f * f) * r
        m.tube(c + n * r * f + np.outer(np.cos(t) * q, e1) + np.outer(np.sin(t) * q, e2), .0045, B, sides=5)
    k = unit(n + e2 * .43)
    ring(e1, np.cross(k, e1), r * .985, .008, 1.2)
    for a in (0, math.pi / 2):
        v = e1 * math.cos(a) + e2 * math.sin(a)
        ring(v, n, r * .97, .0045)
    m.tube([c - n * r * 1.10, c + n * r * 1.10], .004, B, sides=6)
    globe(m, c, .035, M["globe_map"], 16)
    for s in (-1, 1):
        m.tube(catmull([(s * r * 1.12, 0, H), (s * r * .95, 0, H - r * .75), (s * r * .3, 0, H - r * 1.15), (0, 0, H - r * 1.18)], 6), .010, B, sides=7)


def chess(m, M, r=.32, H=.70, mat="wood_walnut", seed=1):
    """盤を象嵌した小卓と、指しかけの駒"""
    b = M[mat]
    m.box((-r, -r, H - .035), (r, r, H - .002), b, None, .008)
    m.add([(-r * .84, -r * .84, H), (r * .84, -r * .84, H), (r * .84, r * .84, H), (-r * .84, r * .84, H)], [(0, 1, 2, 3)], M["chessboard"], uv=np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]], float))
    m.box((-r + .03, -r + .03, H - .11), (r - .03, r - .03, H - .035), b, None, .005)
    m.lathe([(.055, .16), (.060, .20), (.034, .26), (.030, .40), (.050, .52), (.062, H - .11)], b, seg=18)
    for k in range(3):
        a = k * 2 * math.pi / 3 + .5
        d = np.array([math.cos(a), math.sin(a), 0])
        cabriole(m, d * .035 + (0, 0, .24), d * .29, .030, .016, b, .04, d)
    g = np.random.default_rng(seed)
    q = r * .84 / 4
    cells = g.permutation(64)[:19]
    for k, c in enumerate(cells):
        x, y = (c % 8 - 3.5) * q, (c // 8 - 3.5) * q
        h = g.choice([.045, .045, .058, .066, .080])
        m.lathe([(.016, 0), (.017, .005), (.009, .012), (.006, h * .55), (.011, h * .62), (.006, h * .68), (.010, h * .85), (.001, h)], M["ivory" if k % 2 else "piano_black"], (x, y, H + .0005), 10)


def washstand(w, x, W=.95, H=.80, D=.50, mat="wood_maho", top="marble_grey", mirror=True, tile="tile_bottle"):
    """大理石の天板に鉢を落とした、木の戸棚の洗面台。背に腰板のタイルと鏡"""
    m, M = w.m, w.M
    a, b = x - W / 2, x + W / 2
    w.rect(a + .01, b - .01, .06, H - .035, 0, D - .03, mat, .9)
    w.rect(a, b, 0, .075, 0, D - .02, mat, None, .006)
    f = step(w, D - .03)
    for i in range(2):
        p, q = a + .03 + (W - .06) * i / 2, a + .03 + (W - .06) * (i + 1) / 2
        f.rect(p + .006, q - .006, .10, H - .07, 0, .020, mat, None, .004)
        step(f, .020).panel(p + .05, q - .05, .15, H - .12, mat, .001, .014, .022)
        kx = q - .028 if i == 0 else p + .028
        f.on()
        globe(m, (kx, -.034, H * .52), .014, M["brass_old"], 10)
        m.world()
    # 天板：鉢の穴を残した大理石
    w.on()
    n, ra, rb, cy = 32, .185, .145, -D / 2 - .01
    t = (np.arange(n) + .5) * 2 * np.pi / n
    e = np.stack([x + np.cos(t) * ra, cy + np.sin(t) * rb, np.full(n, H)], 1)
    s = np.maximum(np.abs(np.cos(t)) / (W / 2 + .015), np.where(np.sin(t) > 0, np.sin(t) / -cy, -np.sin(t) / (D + .02 + cy)))
    o = np.stack([x + np.cos(t) / s, cy + np.sin(t) / s, np.full(n, H)], 1)
    B = M[top]
    m.add(np.concatenate([e, o]), [(k, n + k, n + (k + 1) % n, (k + 1) % n) for k in range(n)], B)
    for y0, y1, x0, x1 in ((-D - .02, -D - .02 + .001, a - .015, b + .015),):
        m.box((x0, y0, H - .035), (x1, y1 + .012, H - .0005), B, None, .004)
    for x0 in (a - .015, b + .003):
        m.box((x0, -D - .02, H - .035), (x0 + .012, 0, H - .0005), B)
    P = M["porcelain"]
    m.grid(np.stack([np.stack([x + np.cos(q) * ra * k, cy + np.sin(q) * rb * k, np.full(n + 1, H + z)], 1) for k, z in ((1.05, .006), (1.0, .004), (.97, -.02), (.80, -.09), (.45, -.135), (.05, -.14)) for q in (np.linspace(0, 2 * np.pi, n + 1),)]), P, None, True)
    for s_ in (-1, 1):
        c = (x + s_ * .10, -.085, H)
        m.lathe([(.022, 0), (.022, .008), (.012, .014), (.012, .070), (.018, .075), (.014, .10), (.001, .108)], M["brass_old"], c, 14)
        m.tube(catmull([(c[0], -.085, H + .06), (c[0], -.15, H + .078), (c[0], -.195, H + .055), (c[0], -.195, H + .035)], 5), .009, M["brass_old"], sides=8)
        for k in range(2):
            u = np.array([math.cos(k * math.pi / 2 + .5), math.sin(k * math.pi / 2 + .5), 0]) * .028
            m.tube([np.array(c) + u + (0, 0, .104), np.array(c) - u + (0, 0, .104)], .005, M["brass_old"], sides=6)
    m.lathe([(.034, 0), (.036, .012), (.026, .018), (.001, .016)], P, (b - .11, -.13, H), 16)
    m.world()
    w.rect(a - .015, b + .015, H, H + .11, 0, .024, top, None, .005)
    if mirror:
        z0 = H + .20
        w.rect(x - W * .40, x + W * .40, z0 - .03, z0 + .84, 0, .020, mat, .9, .004)
        w.loops(x - W * .36, x + W * .36, z0, z0 + .74, [(0, .02), (0, .040), (.012, .048), (.032, .040), (.040, .026)], mat, cap="mirror")
        w.strip(x - W * .42, x + W * .42, z0 + .78, [(.02, 0), (.05, .02), (.07, .045), (.07, .06), (0, .065)], mat)
        shell(w, x, z0 + .845, .075, .020, mat)


def water_closet(w, x, W=.86, H=.47, D=.58, mat="wood_maho"):
    """木の箱に納めた便器と、高い水槽と鎖"""
    m, M = w.m, w.M
    a, b = x - W / 2, x + W / 2
    w.rect(a, b, 0, H - .03, 0, D, mat, .9)
    f = step(w, D)
    f.framed(a, b, 0, H - .03, [(a + .06 + (W - .12) * i / 2 + .02, a + .06 + (W - .12) * (i + 1) / 2 - .02, .10, H - .09) for i in range(2)], mat, .012, raised=True, w=.022)
    w.rect(a - .015, b + .015, H - .03, H, 0, D + .03, mat, None, .010)
    w.on()
    t = np.linspace(0, 2 * np.pi, 41)
    c = -D / 2 - .03
    m.tube(np.stack([x + np.cos(t) * .150, c + np.sin(t) * .175, np.full(41, H + .010)], 1), .034, M[mat], sides=9, flat=.45, ref=(0, 0, 1))
    m.grid(np.stack([np.stack([x + np.cos(t) * .125 * k, c + np.sin(t) * .150 * k, np.full(41, H + z)], 1) for k, z in ((1, .003), (.9, .0025), (.05, .002))]), M["porcelain"], None, True)
    m.world()
    q = Wall(m, M, w.at(x, H + .02, .045), w.r, w.up)             # 上げたふた
    q.rect(-.21, .21, 0, .44, -.015, .012, mat, None, .010)
    q.panel(-.15, .15, .06, .38, mat, .012, .010, .018)
    w.rect(x - .26, x + .26, 1.72, 2.02, .03, .25, mat, None, .010)
    step(w, .25).panel(x - .21, x + .21, 1.77, 1.97, mat, .001, .012, .020)
    w.rect(x - .28, x + .28, 2.02, 2.05, .02, .28, mat, None, .006)
    w.on()
    for s in (-1, 1):
        m.tube(scroll((x + s * .17, -.12, 1.65), (0, -1, 0), (0, 0, 1), .06, 1.2), .008, M["iron_black"], sides=6)
    m.tube([(x + .12, -.085, 1.74), (x + .12, -.085, H)], .019, M["brass_old"], sides=10)
    m.tube([(x + .20, -.14, 1.72), (x + .20, -.14, 1.05)], .0025, M["brass_old"], sides=5)
    m.lathe([(.006, .09), (.013, .07), (.016, .03), (.010, 0), (.001, -.004)], M["porcelain"], (x + .20, -.14, .96), 12)
    m.world()


def boxed_tub(m, M, L=1.80, W=.86, H=.62, mat="wood_maho", water=True):
    """羽目板で囲った銅の浴槽（長い向きが X、蛇口は +X の端）"""
    for rz, p, a in ((0, (0, -W / 2, 0), L), (180, (0, W / 2, 0), L), (90, (L / 2, 0, 0), W), (-90, (-L / 2, 0, 0), W)):
        with front(m, M, p, rz) as w:
            n = max(2, round(a / .45))
            w.framed(-a / 2, a / 2, 0, H - .03, [(-a / 2 + .05 + (a - .10) * i / n + .025, -a / 2 + .05 + (a - .10) * (i + 1) / n - .025, .16, H - .10) for i in range(n)], mat, .0, w=.022)
            w.strip(-a / 2, a / 2, 0, [(.022, 0), (.022, .09), (.010, .11), (0, .115)], mat)
    t = np.linspace(0, 2 * np.pi, 65)
    pw = lambda v, e: np.sign(v) * np.abs(v) ** e
    k = lambda a, b, z, e=.55: np.stack([pw(np.cos(t), e) * a, pw(np.sin(t), e) * b, np.full(65, z)], 1)
    a, b = L / 2, W / 2
    o = k(1, 1, H, .001)                                          # ふちの幅広の板
    o[:, 0], o[:, 1] = np.clip(np.cos(t) * 9, -1, 1) * (a + .025), np.clip(np.sin(t) * 9, -1, 1) * (b + .025)
    s = np.maximum(np.abs(np.cos(t)) / (a + .025), np.abs(np.sin(t)) / (b + .025))
    o[:, 0], o[:, 1] = np.cos(t) / s, np.sin(t) / s
    m.grid(np.stack([o - (0, 0, .032), o, k(a - .115, b - .105, H + .001), k(a - .120, b - .110, H - .010)]), M[mat])
    m.grid(np.stack([k(a - .112, b - .102, H + .004), k(a - .125, b - .115, H + .010), k(a - .140, b - .130, H - .004), k(a - .175, b - .150, .34), k(a - .24, b - .19, .22), k(a - .34, b - .25, .185), k(.001, .001, .180)]), M["copper"], None, True)
    if water:
        m.add(k(a - .160, b - .142, .44)[:-1], [tuple(range(64))], M["water"])
    x = a - .055
    for s in (-1, 1):
        m.lathe([(.024, 0), (.024, .010), (.013, .018), (.013, .085), (.020, .092), (.001, .115)], M["brass_old"], (x, s * .11, H), 14)
        for q in range(2):
            u = np.array([math.cos(q * math.pi / 2 + .4), math.sin(q * math.pi / 2 + .4), 0]) * .036
            m.tube([np.array([x, s * .11, H + .10]) + u, np.array([x, s * .11, H + .10]) - u], .006, M["brass_old"], sides=6)
    m.tube(catmull([(x, 0, H), (x, 0, H + .11), (x - .05, 0, H + .16), (x - .13, 0, H + .13), (x - .15, 0, H + .07)], 6), .015, M["brass_old"], sides=10)


def hung(w, x0, x1, z0, z1, rail, frame="gilt", canvas="canvas_lake", W=.07, tint=None):
    """絵を掛ける長押から、2本の鎖で吊った額"""
    w.picture(x0, x1, z0, z1, frame, canvas, W, cap_tint=tint)
    m, M = w.m, w.M
    c = (x0 + x1) / 2
    w.on()
    for x in (x0 + (x1 - x0) * .18, x1 - (x1 - x0) * .18):
        m.tube([(x, -.020, z1 - .01), (c + (x - c) * .10, -.040, rail + .035)], .0028, M["brass_old"], sides=5)
    m.tube(catmull([(c, -.012, rail + .040), (c, -.052, rail + .050), (c, -.052, rail + .020)], 4), .005, M["brass_old"], sides=6)
    m.world()


def oval(w, x, z, rx, rz, canvas, frame="gilt"):
    """楕円の額"""
    m, M = w.m, w.M
    t = np.linspace(0, 2 * np.pi, 49)
    w.on()
    P = lambda k, d: np.stack([x + np.cos(t) * (rx + k), np.full(49, -d), z + np.sin(t) * (rz + k)], 1)
    m.grid(np.stack([P(.050, 0), P(.050, .020), P(.034, .038), P(.018, .030), P(.006, .036), P(-.004, .016)]), M[frame], None, True)
    q = P(-.002, .017)[:-1]
    m.add(q, [tuple(range(48))[::1]], M[canvas], uv=np.array([[(.5 + math.cos(a) * .5, .5 + math.sin(a) * .5) for a in t[:-1]]], float))
    m.world()
    shell(w, x, z + rz + .035, .055, .018, frame, 1.0)
