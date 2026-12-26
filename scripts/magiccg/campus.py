# -*- coding: utf-8 -*-
"""私立三咲高等学校：正門の石垣と表札、進入路、石張りの校舎、校庭。

寸法は参考画像の画素から割り出した。画像の立ち位置の足もとを (0, .9) とし、x=右（東）、y=前（北）で作って、
場所の座標（townmap.Site "school"）には x を OX ずらして置く。前の道の真ん中が y=0、歩道の奥のはしが y=7。
"""

import math

import numpy as np

from . import street
from . import townmap as tm
from .grove import WINTER
from .homes import Face, box_house, faces, roof, window
from .kit import catmull, unit
from .plants import grass_blades, leaf_quads
from .townkit import grate, inside, manhole, near, put, rampart, resample, sheet
from .world import smooth

SITE = tm.Site.all["school"]
OX = -10.0
X0, X1, Y0, Y1 = -101.3 - OX, 109.3 - OX, 7.0, 173.3      # 校地のはし
E = np.array([math.cos(math.radians(26.7)), math.sin(math.radians(26.7))])      # 校舎と奥の石垣の向き
EN = np.array([-E[1], E[0]])
P1, P2, P3, P4 = np.array([-.6, 7.1]), np.array([10.0, 15.2]), np.array([12.1, 16.9]), np.array([12.1, 16.9]) + E * 18.8
P5 = P4 + EN * 7.5                                        # 石垣は、ここで奥へ折れて土手になる
A0, LONG, DEEP, WING = np.array([18.2, 45.3]), 100.0, 40.0, 14.0      # 校舎の角、長さ、奥行き、棟の幅
ZB = 4.75                                                 # 校舎の1階の床

# 進入路の左右のはし（x, y）と高さ。門 → 石垣にそって上る → 右へ曲がり、校舎の右を回って裏庭へ
LEFT = catmull([(*P1, 0), (4.7, 11.15, 0), (*P2, .04), (*P3, .16), (21, 21.4, .72), (*P4, 1.15), (40, 30.4, 1.32), (54, 34.6, 1.5), (70, 38.6, 1.95), (87, 45.0, 2.9), (99, 53.5, 3.8), (107.5, 66, 4.6), (111.8, 80, 4.9), (110.2, 95, 4.95), (101, 107, 4.95)], 6)
RIGHT = catmull([(7.1, 7.2, 0), (8.6, 8.6, 0), (12.0, 11.3, .04), (14.2, 12.8, .16), (23.2, 17.0, .72), (31.0, 20.9, 1.15), (41.6, 25.4, 1.32), (55.2, 29.6, 1.5), (71.6, 33.6, 1.95), (89.6, 40.4, 2.9), (102.8, 49.6, 3.8), (112.4, 63.6, 4.6), (117.0, 79.6, 4.9), (115.0, 97.6, 4.95), (104.4, 111.2, 4.95)], 6)


FRONT = (7.17, 12.8, 17.5), (.70, 1.58, 2.30)             # 門の右の石垣の、上のはしの高さ


def upper(x, y):
    """石垣の上の、校地の高さ"""
    return 2.30 + 2.45 * smooth(8, 50, y) + .45 * smooth(60, 120, y)


def _road(x, y):
    """いちばん近い進入路の（はしからの距離、その高さ）"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    C, h = (LEFT + RIGHT) / 2, np.linalg.norm(LEFT[:, :2] - RIGHT[:, :2], axis=1) / 2
    d, z = np.full(x.shape, 1e9), np.zeros(x.shape)
    for i in range(len(C) - 1):
        a, b = C[i, :2], C[i + 1, :2]
        t = np.clip(((x - a[0]) * (b - a)[0] + (y - a[1]) * (b - a)[1]) / ((b - a) @ (b - a)), 0, 1)
        q = np.hypot(x - a[0] - t * (b - a)[0], y - a[1] - t * (b - a)[1]) - (h[i] + (h[i + 1] - h[i]) * t)
        k = q < d
        d, z = np.where(k, q, d), np.where(k, C[i, 2] + (C[i + 1, 2] - C[i, 2]) * t, z)
    return np.maximum(d, 0), z


def lower(x, y):
    """進入路と、その右の土手の高さ。左は石垣の上の高さへなじませる"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    d, z = _road(x, y)
    bank = np.interp(x, *FRONT) + 2.7 * smooth(14, 76, y)
    left = smooth(-3, 3, (x - P4[0]) * EN[0] + (y - P4[1]) * EN[1])            # 進入路の左がわか
    return z + smooth(.3, 6.5, d) * (np.where(left > .5, upper(x, y), bank) - z)


def ground(w):
    """校地の地面。石垣で切れるので、石垣の上と、進入路の側を別々に張る"""
    T, c = w.T, w.c["School"]
    up = [(X0, Y0), P1, P2, P3, P4, P5, P5 + (14, 9), (62, 52), (88, 66), (104, 82), (104, 100), (96, 116), (X1, 124), (X1, Y1), (X0, Y1)]
    lo = [P1, (7.1, 7.5), (X1, 7.5), (X1, 124), *up[11:3:-1], P4, P3, P2]

    def lawn(m):
        sheet(m, T["lawn"], up, upper, 3.0, [YARD, HOUSE], edge=1.5, skirt=0)
        sheet(m, T["lawn"], lo, lambda x, y: lower(x, y) - .10 * (_road(x, y)[0] <= 0), 1.6, edge=1.2, skirt=0)
    put("School_Lawn", c, SITE, lawn, 701, x=OX)

    def pave(m):
        f = np.linspace(0, 1, 7)[None, :, None]
        G = LEFT[:, None] * (1 - f) + RIGHT[:, None] * f
        G[..., 2] += .012
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff((LEFT + RIGHT)[:, :2] / 2, axis=0), axis=1))]
        uv = np.stack([np.broadcast_to(s[:, None], G.shape[:2]), np.broadcast_to(f[..., 0] * 5, G.shape[:2])], -1)
        k = 9                                             # 門の内がわだけ、大きな石敷き
        m.grid(G[k:], T["asphalt"], .62, uv=uv[k:])
        m.grid(G[:k + 1], T["slab_dark"], .74)
        for e, sg in ((LEFT, 1), (RIGHT, -1)):            # 両がわの溝
            t = unit(np.gradient(e[:, :2], axis=0))
            q = np.column_stack([e[:, :2] - sg * np.stack([-t[:, 1], t[:, 0]], 1) * .42, e[:, 2]])
            m.grid(np.stack([e, q][::sg], 1) + (0, 0, .02), T["gutter"], .8, uv=np.stack([np.stack([s, s * 0], 1), np.stack([s, s * 0 + .42], 1)][::sg], 1))
        manhole(m, T, (9.6, 12.6, .035))
        manhole(m, T, (12.9, 14.2, .17), .26)
        m.box((8.9, 11.9, .015), (14.4, 11.98, .03), T["gutter"], .5)
        # 前の道：低い縁石の歩道、コンクリートの側溝、つぎはぎの舗装
        a, b = tm.LOTS["school"][:, 0].min() - SITE.o[0] - OX + 2.7, tm.LOTS["school"][:, 0].max() - SITE.o[0] - OX - 2.7
        X = np.arange(a, b + .1, 3.0)
        strip = lambda y0, y1, z0, z1, mat, t: m.grid(np.stack([np.column_stack([X, np.full(len(X), y), np.full(len(X), z)]) for y, z in ((y1, z1), (y0, z0))], 1), T[mat], t, smooth=False, uv=np.stack([np.column_stack([X, np.full(len(X), y)]) for y in (y1, y0)], 1))
        strip(-.02, 3.98, .0, .0, "asphalt", .46)
        strip(3.98, 4.40, .004, .0, "conc", (.60, .62, .62))
        strip(4.40, 4.42, .0, .055, "black", 1.6)
        strip(4.42, 4.58, .055, .058, "conc", (.72, .74, .75))
        strip(4.58, 7.16, .056, .056, "slab_dark", .50)
        for x in np.arange(-24, 30, .6):                  # 縁石の目地
            m.box((x, 4.40, .03), (x + .012, 4.59, .0605), T["black"], 1.2)
        m.add([(P1[0], 7.05, .057), (7.1, 7.05, .057), (7.1, 7.42, .022), (P1[0], 7.42, .022)], [(0, 1, 2, 3)], T["slab_dark"], .62)
        for x0, x1, y0, y1, t in ((3.4, 9.6, 1.0, 3.2, .40), (-9.0, -3.5, .4, 2.6, .50), (14.0, 19.0, 1.6, 3.9, .52)):      # 舗装のつぎあて
            m.add([(x0, y0, .006), (x1, y0 + .3, .006), (x1 - .4, y1, .006), (x0 + .2, y1 - .2, .006)], [(0, 1, 2, 3)], T["asphalt"], t)
        grate(m, T, (1.0, 4.18), (1.9, 4.18), .012, .36)
    put("School_Drive", c, SITE, pave, 702, x=OX)
    put("School_Yard", c, SITE, lambda m: sheet(m, T["dirt"], YARD, upper, 6.0, lift=.02, edge=3.0), 703, x=OX)
    put("School_Forecourt", c, SITE, lambda m: sheet(m, T["lot"], COURT, upper, 4.0, lift=.03, edge=2.0), 704, x=OX)


def at(u, v):
    """校舎の角から、長い面にそって u、奥へ v の点"""
    return A0 + E * u + EN * v


HOUSE = [at(.6, .6), at(LONG - .6, .6), at(LONG - .6, DEEP - .6), at(.6, DEEP - .6)]
YARD = [(-84, 34), (-20, 34), (-14, 62), (-14, 146), (-84, 146)]
COURT = [at(4, -9), at(LONG - 6, -9), at(LONG - 6, -1.2), at(4, -1.2)]


# ------------------------------------------------------------------ 正門と石垣
def gate(w):
    T, c = w.T, w.c["School"]

    def walls(m):
        z = lambda P, k=0.0: upper(np.asarray(P)[:, 0], np.asarray(P)[:, 1]) + k
        P = resample([(X0, 7.1), P1], 4.0)
        rampart(m, P, -.4, np.full(len(P), 2.62), .5, T["rubble"], T["conc"], (1.12, 1.11, 1.02))
        P = resample([P1, P2], 1.3)
        rampart(m, P, -.4, np.linspace(2.62, 2.30, len(P)), .5, T["rubble"], T["conc"], (.80, .82, .84))
        P = resample([P3, P4], 1.5)
        rampart(m, P[:2], -.4, (2.72, 2.75), .5, T["rubble"], T["conc"], (1.22, 1.19, 1.08))
        rampart(m, P[1:], -.4, np.linspace(2.72, 3.10, len(P))[1:], .5, T["rubble"], T["conc"], (.86, .85, .88), s0=1.5)
        P = resample([P4, P5], 1.2)
        rampart(m, P, .5, np.linspace(3.10, 3.72, len(P)), .5, T["rubble"], T["conc"], .84)
        P = resample([(7.17, 7.3), (12.8, 7.3), (17.5, 7.3), (X1, 7.3)], 1.5)
        rampart(m, P, -.4, np.interp(P[:, 0], *FRONT), .42, T["rubble_white"], T["conc"], 1.0)
        for x, f, s in ((X0 + .05, upper, 1), (X1 - .05, lower, -1)):      # 両がわの道ぞい。奥へ行くほど低くなる
            P = resample([(x, Y0 + .1), (x, 104)][::-s], 4.0)
            g = SITE.height(P[:, 0] + OX, P[:, 1])
            t = f(P[:, 0], P[:, 1]) + .12
            rampart(m, P, g - .5, np.maximum(t, g + .35), .4, T["rubble"] if s > 0 else T["rubble_white"], T["conc"], .95)
        # 石垣の切れ目：半地下の物置の入口と、その上の円筒の格子
        d = unit(P3 - P2)
        n = np.array([-d[1], d[0]])
        J = P2 + d * 1.15
        m.wall(P2, J, -.4, 2.32, T["rubble"], (.70, .70, .72))
        m.box((*P2, 2.28), (*(P2 + (.6, .6)), 2.32), T["conc"], .7)
        a, b = J + n * 1.0, P3 + n * 1.0
        m.wall(J, a, -.3, 2.4, T["conc"], .45)
        m.wall(b, P3, -.3, 2.4, T["conc"], .7)
        m.wall(a, b, -.3, 2.4, T["black"], 1.0)
        m.poly([(*J, 2.20), (*P3, 2.20), (*b, 2.20), (*a, 2.20)][::-1], T["conc"], .4)
        m.wall(J, P3, 2.20, 2.40, T["conc"], .60)
        o = np.array([11.62, 16.95])
        for i in range(34):
            t = i * 2 * math.pi / 34
            e = np.array([math.cos(t), math.sin(t)])
            pts = [(*(o + e * .82), 2.3), (*(o + e * .82), 5.25), (*(o + e * .74), 5.55), (*(o + e * .45), 5.76), (*(o + e * .05), 5.84)]
            m.tube(pts, .020, T["steel"], 5, tint=(.80, .78, .84))
        for z in (2.50, 3.6, 5.25):
            m.tube([(*(o + np.array([math.cos(t), math.sin(t)]) * .82), z) for t in np.linspace(0, 2 * math.pi, 25)], .028, T["steel"], 5, tint=(.80, .78, .84))
        m.lathe([(0, 2.28), (.95, 2.28), (.95, 2.46), (.70, 2.46), (0, 2.44)], T["conc"], (*o, 0), 20, tint=.8)
        # 石の柱
        for x, y, h in ((7.66, 13.45, 1.80), (8.27, 13.75, 1.92), (8.95, 14.35, 1.72), (9.72, 15.0, 1.74)):
            m.frame((x, y, 0), (*E, 0))
            m.box((-.27, -.27, -.1), (.27, .27, .17), T["conc"], .74, .02)
            m.box((-.145, -.145, .1), (.145, .145, h), T["conc"], (.80, .86, .84), .022)
            m.box((-.10, -.10, h - .01), (.10, .10, h + .035), T["conc"], (.84, .90, .88), .02)
            m.world()
        m.box((6.30, 12.35, -.05), (6.62, 12.67, .19), T["conc"], .72, .02)
        m.rod((6.46, 12.51, .1), (6.46, 12.51, 1.05), .018, T["steel"], 6)
        m.frame((6.46, 12.48, 0), (.95, -.3, 0))
        m.box((-.14, -.015, .86), (.14, .012, 1.20), T["paint"], (.86, .87, .86), .006)
        for k in range(5):
            m.box((-.10, -.019, 1.13 - k * .05), (.10 - .02 * (k % 2), -.014, 1.145 - k * .05), T["paint"], (.35, .36, .38))
        m.world()
        # 右の門柱
        m.box((6.84, 7.14, -.1), (7.16, 7.46, 1.84), T["conc"], (.92, .98, .93), .018)
        m.box((6.88, 7.18, 1.83), (7.12, 7.42, 1.875), T["conc"], (.98, 1.02, .98), .02)
        m.box((6.78, 7.08, -.1), (7.22, 7.52, .10), T["conc"], .8, .015)
    put("School_Walls", c, SITE, walls, 711, x=OX)

    def plate(m):                                         # 表札の台：縦のみぞを切った石に、名前の板をはめる
        a, b = np.array([-.5, 6.7]), np.array([2.0, 7.9])
        L = math.dist(a, b)
        m.frame((*a, 0), (*(b - a) / L, 0))
        stone = (.86, .90, .92)
        m.box((0, .07, -.2), (L, .62, 1.38), T["conc"], tuple(np.array(stone) * .55))
        m.box((-.03, -.02, -.2), (.17, .62, 1.42), T["conc"], tuple(np.array(stone) * 1.12), .012)
        n = 13
        k = (L - .17) / n
        for i in range(n):                                # 溝で分かれた縦の石
            u = .17 + k * i
            t = m.jitter(.07, .02) * np.array(stone)
            m.box((u + .008, -.02, -.2), (u + k - .008, .12, .90), T["conc"], t, .008)
            m.box((u + .008, -.03, 1.28), (u + k - .008, .60, 1.42), T["conc"], t * 1.04, .008)
        m.box((.17, .04, .90), (L, .12, 1.28), T["conc"], tuple(np.array(stone) * .62))
        m.box((.50, .008, .925), (2.05, .06, 1.255), T["conc"], (1.02, 1.05, 1.03), .006)
        for a, b in ((0, 0), (.004, .002), (-.004, .002), (0, -.004), (0, .005)):      # 太い文字に見せる
            m.text("私立三咲高等学校", (1.275 + a, .006 - abs(a) * .1, 1.020 + b), (1, 0, 0), (0, 0, 1), .190, T["paint"], (.035, .04, .045), align=.5, wide=.98)
        m.world()
    put("School_Name", c, SITE, plate, 712, x=OX)

    def lamp(m):
        o = np.array([2.0, 8.75, 0])
        m.tube([o + (0, 0, z) for z in (0, .5, 5.05)], [.062, .058, .045], T["steel"], 10, tint=(.72, .78, .84))
        m.lathe([(.05, 4.98), (.09, 5.04), (.10, 5.08), (.05, 5.10)], T["steel_dark"], o, 12)
        lo, hi = .095, .155
        Q = lambda r, z: [o + (sx * r, sy * r, z) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        A, B = Q(lo, 5.10), Q(hi, 5.56)
        for i in range(4):
            j = (i + 1) % 4
            m.add([A[i], A[j], B[j], B[i]], [(0, 1, 2, 3)], T["paint"], (.74, .76, .79))
            m.rod(A[i], B[i], .014, T["steel_dark"], 5)
        m.box(o + (-.21, -.21, 5.56), o + (.21, .21, 5.595), T["steel_dark"], .9, .012)
        m.add([*Q(.20, 5.595), o + (0, 0, 5.68)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], T["steel_dark"], .9)
        m.rod(o + (0, 0, 5.68), o + (0, 0, 5.75), .02, T["steel_dark"], 6)
    put("School_Lamp", c, SITE, lamp, 713, x=OX)


def overhang(m, M, P, z, w, h, pals, dens, size=.05, drop=.35, tone=.42, seed_flowers=0):
    """石垣の上から、こぼれるように茂る植え込み。P=表のふちの線、z=ふちの高さ、w=奥行き、h=こんもりした高さ"""
    r = m.rng
    P = np.asarray(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    z, h, w = (np.broadcast_to(v, (len(P),)).astype(float) for v in (z, h, w))
    n = int(s[-1] * dens)
    u = r.random(n) * s[-1]
    x, y, zz, hh, ww = (np.interp(u, s, v) for v in (P[:, 0], P[:, 1], z, h, w))
    d = unit(np.gradient(P, axis=0))
    tx, ty = np.interp(u, s, d[:, 0]), np.interp(u, s, d[:, 1])
    q = r.random(n)
    lump = .72 + .28 * np.sin(u * 2.3 + 1.7 * np.sin(u * .71)) * np.cos(u * .93 + 2) + .18 * np.sin(u * 5.1)
    a = q * math.pi                                       # 断面は、手前に垂れて上でふくらむ弓なり
    v = (.5 - .5 * np.cos(a)) * ww * 1.05 - .16
    top = np.sin(np.clip(a, .12, 3.0)) ** .55 * hh * lump
    hang = np.where(q < .16, -drop * r.random(n) ** 1.6 * lump, 0)
    p = np.column_stack([x - ty * v, y + tx * v, zz + top * r.uniform(.72, 1.05, n) + hang]) + r.normal(0, .035, (n, 3))
    N = unit(np.column_stack([ty * np.cos(a), -tx * np.cos(a), .35 + np.sin(a)]) + r.normal(0, .25, (n, 3)))
    k = (np.sin(u * .55 + 4 * np.sin(u * .13)) + r.normal(0, .55, n)) * .5 + .5
    i = np.clip((k * len(pals)).astype(int), 0, len(pals) - 1)
    tn = tone + .30 * np.sin(a) - .12 + .18 * (lump - .8) + r.normal(0, .15, n)
    for j, pal in enumerate(pals):
        g = i == j
        leaf_quads(m, M[pal], p[g], unit(N[g] + r.normal(0, .6, (g.sum(), 3))), size * r.uniform(.6, 1.5, g.sum()), tn[g], shade_nrm=N[g])
    if seed_flowers:                                      # 小さな白い花
        g = r.choice(n, min(n, seed_flowers), replace=False)
        leaf_quads(m, m.white, p[g] + N[g] * .03, N[g], np.full(len(g), .035), np.ones(len(g)))


def planting(w):
    T, M, c, W = w.T, w.M, w.c["School"], w.grove()
    k = .5 if w.draft else 1.0
    line = lambda a, b, st=.5: resample([a, b], st)

    def banks(m):
        m.white = T["paint"]
        over = ("leaf_deep", "leaf_olive", "leaf_bush", "leaf_green")
        dry = ("leaf_ochre", "leaf_dry", "leaf_rust", "leaf_olive")
        P = line((-15, 7.15), (-.7, 7.15))
        top = np.interp(P[:, 0], (-15, -4, -2.3, -1.4, -.7), (1.3, 1.45, 1.30, .92, .58))
        overhang(m, M, P, 2.62, 2.0, top, ("leaf_deep", "leaf_olive", "leaf_ochre", "leaf_dry", "leaf_ochre"), 3600 * k, .050, .42, .50, 520)
        P = line((-60, 7.15), (-15, 7.15), 1.0)
        overhang(m, M, P, 2.62, 1.7, .70, over, 420 * k, .12, .35, .40)
        P = line((X0 + .6, 7.15), (-60, 7.15), 2.0)
        overhang(m, M, P, 2.62, 1.6, .65, over, 160 * k, .19, .30, .40)
        P = line((-.6, 7.1), P2)
        overhang(m, M, P, np.linspace(2.62, 2.30, len(P)), 1.9, np.linspace(.55, 1.15, len(P)), ("leaf_deep", "leaf_olive", "leaf_deep", "leaf_ochre", "leaf_dry"), 3000 * k, .050, .28, .36, 90)
        P = line(P3, P3 + E * 4.6)
        overhang(m, M, P, np.linspace(2.72, 2.82, len(P)), 1.6, 1.0, ("leaf_ochre", "leaf_dry", "leaf_gold"), 2300 * k, .055, .24, .50)
        P = line(P3 + E * 4.4, P4)
        overhang(m, M, P, np.linspace(2.82, 3.10, len(P)), 1.6, .75, ("leaf_deep", "leaf_ochre", "leaf_deep", "leaf_rust"), 1100 * k, .065, .22, .38)
        P = line((7.3, 7.28), (31, 7.28))
        overhang(m, M, P, np.interp(P[:, 0], *FRONT), np.interp(P[:, 0], (7.2, 8, 9.5, 12), (.25, .5, 1.0, 1.6)), np.interp(P[:, 0], (7.2, 8.4, 12.8, 16), (.20, .45, .90, .85)), dry, 2500 * k, .050, .18, .50, 160)
        P = line((31, 7.28), (X1 - .6, 7.28), 2.0)
        overhang(m, M, P, 2.30, 1.3, .6, dry, 260 * k, .15, .2, .44)
        for x, f, s in ((X0 + .4, upper, -1), (X1 - .4, lower, 1)):
            P = line((x, 12), (x, 168), 3.0)[::s]
            overhang(m, M, P, np.maximum(f(P[:, 0], P[:, 1]) + .1, SITE.height(P[:, 0] + OX, P[:, 1]) + .3), 1.3, .85, over, 150 * k, .19, .15, .40)
    put("School_Banks", c, SITE, banks, 721, x=OX)

    def grass(m):                                         # 石垣の上の、穂の出た高い草と、足もとの草
        r = m.rng
        for x0, x1, n, h0, h1 in ((-5.5, -1.3, 70, 1.5, 2.3), (-12, -5.5, 60, 1.5, 2.3), (-30, -12, 70, 1.4, 2.2)):
            for x in r.uniform(x0, x1, n):
                y = r.uniform(7.6, 9.8)
                g = int(110 * k)
                q = np.column_stack([x + r.normal(0, .10, g), y + r.normal(0, .10, g), np.full(g, 2.45)])
                h = r.uniform(h0, h1) * float(np.interp(x, (-2.6, -1.3), (1.0, .55)))
                grass_blades(m, M["leaf_dry" if r.random() < .6 else "leaf_ochre"], q, h, .013, .55, (.45, 1.0), .75)
        for a, b, n in (((-14, 7.02), (-.7, 7.02), 130), ((-.4, 7.1), (9.9, 15.05), 90), ((12.3, 16.9), P4, 80), ((7.3, 7.22), (30, 7.22), 120), ((-.35, 6.68), (1.9, 7.76), 26)):
            a, b = np.asarray(a, float), np.asarray(b, float)
            t = r.random(n)
            for p in a + (b - a) * t[:, None]:
                g = int(r.integers(5, 16))
                q = np.column_stack([p[0] + r.normal(0, .05, g), p[1] - .02 + r.normal(0, .018, g), np.full(g, .0) + (_road(*p)[1] if p[1] > 8 else .04)])
                grass_blades(m, M["leaf_olive" if r.random() < .5 else "leaf_dry"], q, r.uniform(.06, .22), .010, .5, (.3, .9), .5)
        n = int(1500 * k)                                 # 門のまわりの落ち葉
        p = np.column_stack([r.uniform(-12, 14, n), r.uniform(4.6, 16, n)])
        ok = (p[:, 1] < 7) | (_road(p[:, 0], p[:, 1])[0] <= 0)
        p = p[ok]
        z = np.where(p[:, 1] < 7.2, .068, _road(p[:, 0], p[:, 1])[1] + .025)
        leaf_quads(m, M["leaf_rust"], np.column_stack([p, z]), unit(r.normal(0, .15, (len(p), 3)) + (0, 0, 1)), r.uniform(.03, .065, len(p)), r.uniform(.2, .9, len(p)))
    put("School_Grass", c, SITE, grass, 722, x=OX)

    # 木。前のほうは画像の位置、残りは校地のまわりへ
    near_ = [("rust_0", -8.6, 21.6, 1.05), ("rust_0", -5.0, 24.0, 1.15), ("rust_2", -11.8, 19.4, 1.1), ("rust_0", -14.5, 24.5, 1.2), ("rust_2", -6.4, 18.0, .95), ("rust_1", -1.4, 27.6, 1.22), ("rust_1", 1.8, 26.0, 1.10),
             ("rust_2", -.2, 20.6, .92), ("rust_2", 2.6, 22.8, .84), ("rust_2", -2.8, 19.2, .86), ("yellow_1", 4.6, 27.2, .92), ("rust_1", 10.6, 29.4, .84), ("rust_0", 14.8, 28.4, .98), ("rust_1", 17.6, 30.5, .80),
             ("slim_0", 14.4, 10.0, 1.0), ("slim_1", 18.7, 11.8, 1.15), ("slim_0", 16.2, 9.4, .95), ("slim_1", 23.5, 11.0, 1.1), ("slim_0", 27.5, 14.5, .95), ("cherry_0", 38.0, 17.0, 1.0), ("cherry_1", 47.0, 21.0, 1.0),
             ("cherry_2", 55.0, 24.0, 1.1), ("cherry_0", 63.0, 23.0, 1.1), ("rust_1", 58.0, 14.0, .9), ("cherry_1", 72.0, 27.0, 1.1), ("maple_2", 52.0, 40.5, .9), ("cherry_2", 60.0, 43.5, 1.0), ("cherry_0", 67.0, 46.0, 1.0)]
    r = np.random.default_rng(723)
    P = [(k, x, y, s) for k, x, y, s in near_]
    keys, share = zip(*WINTER)
    share = np.array(share) / sum(share)
    for x, y in zip(r.uniform(X0 + 3, X1 - 3, 900), r.uniform(9.5, Y1 - 4, 900)):
        q = np.array([[x, y]])
        if min(np.hypot(x - a, y - b) for _, a, b, _ in P) < (4.6 if y < 34 else 6.0) or (-20 < x < 48 and y < 44):
            continue
        if inside(YARD, q)[0] or near(YARD, q)[0] < 2.5 or inside(HOUSE, q)[0] or near(HOUSE, q)[0] < 4.5 or _road(x, y)[0] < 1.8 or inside(COURT, q)[0]:
            continue
        if inside(GYM, q)[0] or near(GYM, q)[0] < 3:
            continue
        inner = X0 + 16 < x < X1 - 16 and 34 < y < Y1 - 16
        if inner and r.random() < .72:
            continue
        P.append((str(r.choice(keys, p=share)), x, y, r.uniform(.75, 1.15)))
    p = np.array([(x, y) for _, x, y, _ in P])
    on = near([P1, P2, P3, P4, P5], p, False)
    lo = (p[:, 0] - P4[0]) * EN[0] + (p[:, 1] - P4[1]) * EN[1] < 0
    lo &= (p[:, 1] < P1[1] + (p[:, 0] - P1[0]) * .764) & (on > 0)
    z = np.where(lo, lower(p[:, 0], p[:, 1]), upper(p[:, 0], p[:, 1]))
    far = _road(p[:, 0], p[:, 1])[0]
    z = np.where(~lo & (p[:, 0] > P4[0]) & (far < 6.5), lower(p[:, 0], p[:, 1]), z)
    X, Y = SITE.world(p[:, 0] + OX, p[:, 1])
    street.strew("School_Trees", c, W.c, np.column_stack([X, Y, SITE.z + z - .08]), [W[k] for k, *_ in P], r.uniform(0, 6.28, len(P)), np.array([s for *_, s in P]))


# ------------------------------------------------------------------ 校舎
def arch(m, T, f, u, z, w, h, mat, tint, out, k=8):
    """上が半円の窓ガラス"""
    a = np.linspace(0, math.pi, k + 1)
    r = w / 2
    P = [f.p(u - r, z, out), f.p(u + r, z, out), *(f.p(u + r * math.cos(t), z + h - r + r * math.sin(t), out) for t in a)]
    m.poly(P, T[mat], tint)


def bay(m, T, f, u0, w, z0, detail):
    """1区画ぶんの外壁：縦に3連の窓が3段。最上階は半円の窓"""
    r = m.rng
    c = u0 + w / 2
    st = (1.05, 1.04, 1.0)
    for i, (z, h, ww) in enumerate(((z0 + .95, 2.25, .98), (z0 + 5.0, 2.2, .98), (z0 + 8.75, 2.35, .96))):
        for j in (-1, 0, 1):
            u = c + j * 1.28
            cur = r.random() * .35
            if i < 2:
                f.pane(m, u - ww / 2, u + ww / 2, z, z + h, .02, T["pane"], (cur, r.random(), .5))
            else:
                arch(m, T, f, u, z, ww, h, "pane", (cur, r.random(), .5), .02)
            if not detail:
                continue
            for a, b in ((u - ww / 2 - .03, u - ww / 2 + .05), (u + ww / 2 - .05, u + ww / 2 + .03), (u - .03, u + .03)):
                f.box(m, a, b, z, z + h - (ww / 2 if i == 2 else 0), .02, .07, T["steel_dark"], .8)
            for q in (.0, .36, .70):
                f.box(m, u - ww / 2, u + ww / 2, z + h * q, z + h * q + .055, .02, .07, T["steel_dark"], .8)
        for j in (-1.5, -.5, .5, 1.5):                    # 窓のあいだの細い柱
            u = c + j * 1.28
            f.box(m, u - .13, u + .13, z - .1, z + h - (ww / 2 if i == 2 else -.12), 0, .17, T["ashlar"], st)
            if i == 2:
                f.box(m, u - .17, u + .17, z + h - ww / 2 - .10, z + h - ww / 2 + .06, 0, .21, T["ashlar"], st)
        if i == 2:                                        # 半円のふち
            for j in (-1, 0, 1):
                u = c + j * 1.28
                a = np.linspace(0, math.pi, 9 if detail else 6)
                pts = [f.p(u + (ww / 2 + .08) * math.cos(t), z + h - ww / 2 + (ww / 2 + .08) * math.sin(t), .08) for t in a]
                m.tube(pts, .085, T["ashlar"], 5, tint=st, smooth=False)
        else:
            f.box(m, c - 2.1, c + 2.1, z + h + .10, z + h + .34, 0, .20, T["ashlar"], st)
        f.box(m, c - 2.08, c + 2.08, z - .24, z - .08, 0, .26, T["ashlar"], st)
        if i:                                             # 窓の下のくぼんだ飾り板
            f.box(m, c - 1.85, c + 1.85, z - .98, z - .36, 0, .03, T["ashlar"], (.86, .84, .80))


def wing(m, T, x0, y0, x1, y1, show, detail=(), dy=4.98):
    """校舎の1棟。show=窓をつける面（0 前 1 右 2 後ろ 3 左）"""
    H = 12.1
    for i, f in enumerate(faces(x0, y0, x1, y1)):
        m.wall(f.a, f.p(f.L, 0)[:2], -2.4, H, T["ashlar"], (.80, .77, .74))
        if i not in show:
            continue
        n = max(1, round((f.L - .8) / dy))
        w = (f.L - .8) / n
        for j in range(n):
            bay(m, T, f, .4 + w * j, w, 0, i in detail)
        for j in range(n + 1):                            # 区画のあいだの柱形
            u = .4 + w * j
            f.box(m, u - .34, u + .34, -2.4, H - .5, 0, .24, T["ashlar"], (1.04, 1.02, .97))
            f.box(m, u - .42, u + .42, H - .85, H - .45, 0, .32, T["ashlar"], (1.06, 1.04, .99))
        for a, b, o, t in ((-2.4, .30, .34, .82), (4.02, 4.36, .36, 1.04), (8.0, 8.24, .30, 1.04), (H - .48, H - .10, .42, 1.06), (H - .12, H + .16, .72, 1.08), (H + .14, H + .34, .92, 1.0)):
            f.box(m, -o, f.L + o, a, b, 0, o, T["ashlar"], t)
        if i in detail:                                   # 軒の下に並ぶ持ち送り
            for u in np.arange(.2, f.L, .62):
                f.box(m, u - .10, u + .10, H - .34, H - .10, .40, .68, T["ashlar"], .92)


def house(w):
    T, c = w.T, w.c["School"]

    def main_(m):
        o = (*A0, ZB)
        m.frame(o, (*E, 0))
        wing(m, T, 0, 0, LONG, WING, (0, 2), (0,))
        wing(m, T, 0, WING, WING, DEEP, (1,))
        wing(m, T, LONG - WING, WING, LONG, DEEP, (3,))
        for f in (Face((0, DEEP), (0, 0)), Face((LONG, 0), (LONG, DEEP)), Face((WING, DEEP), (0, DEEP)), Face((LONG, DEEP), (LONG - WING, DEEP))):
            n = round((f.L - .8) / 4.98)
            k = (f.L - .8) / n
            for j in range(n):
                bay(m, T, f, .4 + k * j, k, 0, f.a[0] == 0)
            for j in range(n + 1):
                f.box(m, .4 + k * j - .34, .4 + k * j + .34, -2.4, 11.6, 0, .24, T["ashlar"], (1.04, 1.02, .97))
            for a, b, q, t in ((-2.4, .30, .34, .82), (4.02, 4.36, .36, 1.04), (8.0, 8.24, .30, 1.04), (11.62, 12.0, .42, 1.06), (11.98, 12.26, .72, 1.08), (12.24, 12.44, .92, 1.0)):
                f.box(m, -q, f.L + q, a, b, 0, q, T["ashlar"], t)
        slate = (.88, .80, .84)
        for a in ((0, 0, LONG, WING), (0, 0, WING, DEEP), (LONG - WING, 0, LONG, DEEP)):
            roof(m, T, *a, 12.62, "hip", .30, 1.0, "slate", gutter="ashlar", tint=slate, thick=.12)
        # 玄関：長い面の真ん中に、柱の立つ車寄せ
        x = LONG / 2
        m.box((x - 5, -3.6, 4.0), (x + 5, 0, 4.7), T["ashlar"], 1.05)
        m.box((x - 5.2, -3.8, 4.7), (x + 5.2, 0, 4.95), T["ashlar"], 1.08)
        for u in (-4.5, -1.7, 1.7, 4.5):
            m.box((x + u - .34, -3.5, 0), (x + u + .34, -2.8, 4.0), T["ashlar"], 1.02, .03)
        for i in range(3):
            m.box((x - 5.4 - i * .35, -4.0 - i * .35, -.3 - i * .15), (x + 5.4 + i * .35, 0, -i * .15 - .01), T["conc"], .95)
        for u in (-2.1, 0, 2.1):
            m.box((x + u - .85, -.12, .05), (x + u + .85, -.02, 2.7), T["fence_wood"], .55, .02)
        m.world()
    put("School_House", c, SITE, main_, 731, x=OX)


GYM = [at(16, 62), at(58, 62), at(58, 86), at(16, 86)]


def yard(w):
    """体育館、校庭の白線とゴール、進入路の奥の守衛所"""
    T, c = w.T, w.c["School"]

    def gym(m):
        m.frame((*at(16, 62), 5.15), (*E, 0))
        L, D, H = 42.0, 24.0, 7.6
        box_house(m, T, 0, 0, L, D, -1.5, H, "tile", (.80, .78, .76))
        a = np.linspace(0, math.pi, 13)
        y, z = D / 2 - (D / 2 + .5) * np.cos(a), H - .1 + 3.6 * np.sin(a)
        G = np.stack([np.column_stack([np.full(13, x), y, z]) for x in (-.6, L + .6)], 1)
        m.grid(G, T["metal_roof"], (.62, .74, .72), smooth=False, uv=np.stack([np.column_stack([np.full(13, x), a * 8]) for x in (0, L)], 1))
        for x, s in ((0, -1), (L, 1)):
            m.poly([(x, y[i], z[i]) for i in range(13)][::s], T["tile"], (.80, .78, .76))
        for f in faces(0, 0, L, D)[::2]:
            for u in np.arange(3, f.L - 2, 4.5):
                window(m, T, f, u, 4.6, 3.6, 1.7, "alu", "fix")
        f = faces(0, 0, L, D)[3]
        f.box(m, 9.5, 14.5, 0, 2.7, 0, .06, T["steel"], (.45, .55, .60))
        f.box(m, 8.7, 15.3, 3.0, 3.25, 0, 2.4, T["conc_white"], .95)
        m.world()
    put("School_Gym", c, SITE, gym, 741, x=OX)

    def field(m):
        z = lambda x, y: float(upper(x, y)) + .05
        cx, cy, a, b = -49.0, 90.0, 23.0, 33.0
        for i in range(5):                                # トラックの白線
            r = a + i * 1.0
            t = np.linspace(-math.pi / 2, math.pi / 2, 20)
            P = np.vstack([np.column_stack([cx + r * np.sin(t), cy + b / 2 + r * np.cos(t)]), np.column_stack([cx - r * np.sin(t), cy - b / 2 - r * np.cos(t)])])
            P = np.vstack([P, P[:1]])
            d = unit(np.gradient(P, axis=0))
            n = np.stack([-d[:, 1], d[:, 0]], 1) * .04
            q = resample(P, 3.0)
            d = unit(np.gradient(q, axis=0))
            n = np.stack([-d[:, 1], d[:, 0]], 1) * .05
            G = np.stack([np.column_stack([q + n, upper(*(q + n).T) + .045]), np.column_stack([q - n, upper(*(q - n).T) + .045])], 1)
            m.grid(G, T["line"], .9, smooth=False)
        for y, s in ((62.0, 1), (118.0, -1)):             # サッカーのゴール
            h = z(cx, y)
            for x in (cx - 3.66, cx + 3.66):
                m.rod((x, y, h), (x, y, h + 2.44), .06, T["white"], 8)
                m.rod((x, y, h + 2.44), (x, y - s * 1.6, h), .03, T["white"], 6)
            m.rod((cx - 3.66, y, h + 2.44), (cx + 3.66, y, h + 2.44), .06, T["white"], 8)
        for y in np.arange(38, 144, 7.0):                 # 道がわの高い網
            m.rod((-86.5, y, z(-86.5, y) - .3), (-86.5, y, z(-86.5, y) + 7.5), .06, T["green"], 6)
        for h in (.4, 4.0, 7.4):
            m.rod((-86.5, 38, z(-86.5, 38) + h), (-86.5, 143, z(-86.5, 143) + h), .03, T["green"], 5)
        # 朝礼台と鉄棒
        h = z(-24, 90)
        m.box((-25.5, 88.5, h + 1.0), (-22.8, 91.5, h + 1.12), T["steel"], .9)
        for x in (-25.3, -23.0):
            for y in (88.7, 91.3):
                m.rod((x, y, h - .1), (x, y, h + 1.0), .035, T["steel"], 6)
        for i in range(5):
            y = 122 + i * 2.0
            m.rod((-19, y, h - .1), (-19, y, h + 1.5 + (i % 2) * .3), .045, T["steel"], 6)
        for i in range(4):
            m.rod((-19, 122 + i * 2.0, h + 1.45 + .15 * (i % 2)), (-19, 124 + i * 2.0, h + 1.45 + .15 * (i % 2)), .022, T["steel"], 6)
    put("School_Field", c, SITE, field, 742, x=OX)

    def hut(m):                                           # 進入路の奥に見える、平屋根の小さな建物
        x, y = 45.6, 36.4
        z = float(lower(x, y - 2)) - .1
        m.frame((x, y, z), (math.cos(.45), math.sin(.45), 0))
        box_house(m, T, -2.6, -1.7, 2.6, 1.7, -1.0, 2.5, "conc_white", (.90, .88, .90))
        m.box((-3.1, -2.2, 2.5), (3.1, 2.2, 2.72), T["conc_white"], .95, .02)
        f = faces(-2.6, -1.7, 2.6, 1.7)
        for g in (f[0], f[2], f[3]):
            window(m, T, g, g.L / 2, 1.0, g.L * .66, 1.1, "alu")
        m.world()
    put("School_Hut", c, SITE, hut, 743, x=OX)


def school(w):
    ground(w)
    gate(w)
    house(w)
    yard(w)
    planting(w)
