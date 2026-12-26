# -*- coding: utf-8 -*-
"""公園・学校・並木の木：冬の裸木、葉の残った木、紅葉、常緑樹、刈り込んだ木。
近くで見る木なので、街並みの木（street.py）より細かく作る。"""

import math

import numpy as np

from .kit import Mesh, catmull, unit
from .plants import broadleaf, leaf_quads
from .street import Kit


def _tubes(m, mat, P, Q, sides, tint):
    """同じ点の数の枝をまとめて管にする。P:(n, k, 3) 折れ線、Q:(n, k) 太さ"""
    n, k = P.shape[:2]
    if not n:
        return
    t = unit(np.gradient(P, axis=1))
    mean = unit(P[:, -1] - P[:, 0])
    ref = unit(np.cross(mean, np.where(np.abs(mean[:, 2:]) < .9, (0, 0, 1.0), (1.0, 0, 0))))[:, None]
    u = unit(ref - t * (ref * t).sum(-1, keepdims=True))
    v = np.cross(t, u)
    a = np.arange(sides) * 2 * math.pi / sides
    V = P[:, :, None] + Q[:, :, None, None] * (u[:, :, None] * np.cos(a)[:, None] + v[:, :, None] * np.sin(a)[:, None])
    i = (np.arange(n)[:, None, None] * k + np.arange(k - 1)[None, :, None]) * sides
    s, e = np.arange(sides)[None, None], (np.arange(sides)[None, None] + 1) % sides
    F = np.stack([i + s, i + e, i + sides + e, i + sides + s], -1).reshape(-1, 4)
    m.add(V.reshape(-1, 3), F, mat, np.repeat(tint, (k - 1) * sides, 0), True)


def grow(m, mat, p, d, L, rad, depth, up=.10, bend=.16, keep=1.0, minr=.0025, fork=(2, 3), segs=5, spread=(.35, .85)):
    """枝分かれ。plants.grow_bare と同じ育ち方を、段ごとにまとめて作る（ずっと速い）"""
    r = m.rng
    p, d = np.atleast_2d(np.asarray(p, float)), unit(np.atleast_2d(np.asarray(d, float)))
    L, R = (np.broadcast_to(np.asarray(v, float), (len(p),)) for v in (L, rad))

    def turn(dd, k):
        ax = unit(np.cross(dd, r.normal(size=dd.shape)))
        a = r.uniform(*spread, len(dd))[:, None] * k
        return dd * np.cos(a) + ax * np.sin(a)

    for lv in range(depth, -1, -1):
        n = len(p)
        P, D = np.empty((n, segs + 1, 3)), np.empty((n, segs, 3))
        P[:, 0] = p
        for i in range(segs):
            d = unit(d + r.normal(0, bend, (n, 3)) + (0, 0, up))
            P[:, i + 1], D[:, i] = P[:, i] + d * (L / segs)[:, None], d
        Q = R[:, None] * (1 - .5 * np.arange(segs + 1) / segs)
        tint = (1 + r.uniform(-.12, .12, n))[:, None] * (1 + r.uniform(-.03, .03, n)[:, None] * (1, 0, -1))
        for lo, hi, sides in ((.08, 9, 9), (.03, .08, 6), (.009, .03, 4), (0, .009, 3)):
            g = (R > lo) & (R <= hi)
            _tubes(m, mat, P[g], Q[g], sides, tint[g])
        if not lv:
            return
        a, i = np.nonzero(r.random((n, segs - 1)) < .55 * keep)
        i = i + 1
        b = np.repeat(np.arange(n), r.integers(fork[0], fork[1] + 1, n))
        p = np.vstack([P[a, i + 1], P[b, -1]])
        d = np.vstack([turn(D[a, i], 1.15), turn(D[b, -1], .8)])
        L, R = np.r_[L[a] * r.uniform(.45, .75, len(a)), L[b] * r.uniform(.6, .85, len(b))], np.maximum(np.r_[Q[a, i + 1] * .5, Q[b, -1] * .78], minr)


def _trunk(m, T, H, r0, low, forks, wide, L, depth, up, bend, keep, spread, fork=(2, 2), mat="bark", minr=.006):
    """低い所で分かれた太い枝が広がる木。low=枝分かれの高さ（割合）、wide=枝の開き、L=主枝の長さ（割合）"""
    r = m.rng
    top = np.array([r.normal(0, .12), r.normal(0, .12), H * low])
    P = catmull([(0, 0, -.3), (0, 0, .22), top * (.4, .4, .5), top], 4)
    m.tube(P, np.interp(np.linspace(0, 1, len(P)), [0, .15, .6, 1], [r0 * 1.45, r0 * 1.1, r0 * .95, r0 * .92]), T[mat], 12)
    a = np.arange(forks) * 2 * math.pi / forks + r.uniform(-.4, .4, forks)
    k = r.uniform(*wide, forks)
    grow(m, T[mat], np.tile(top - (0, 0, .15), (forks, 1)), np.column_stack([np.cos(a) * k, np.sin(a) * k, np.ones(forks)]), H * L, r0 * .62, depth, up, bend, keep, minr, fork, 5, spread)


def keyaki(T, name, seed, H=13.0, r0=.30):
    """冬のけやき：ほうきのように広がる"""
    m = Mesh(seed)
    _trunk(m, T, H, r0, .21, 3, (.34, .58), .35, 5, .05, .13, .80, (.28, .70))
    return m.to_mesh(name)


def elm(T, name, seed, H=11.0, r0=.22):
    """低い所から細かく枝分かれした、冬の大木"""
    m = Mesh(seed)
    _trunk(m, T, H, r0, .20, 5, (.22, .95), .30, 6, .035, .14, .62, (.24, .62), minr=.005)
    return m.to_mesh(name)


def cherry(T, name, seed, H=6.5, r0=.24):
    """冬の桜：低く横に広がる"""
    m = Mesh(seed)
    _trunk(m, T, H, r0, .24, 4, (.75, 1.5), .42, 5, .035, .17, .85, (.30, .75))
    return m.to_mesh(name)


def slim(T, M, name, seed, H=12.0, r0=.13):
    """根もと近くで分かれて、細くまっすぐのびる木。黄色い葉がところどころに残る"""
    m = Mesh(seed)
    r = m.rng
    _trunk(m, T, H, r0, .20, 2, (.10, .42), .40, 5, .10, .10, .50, (.22, .55))
    V = np.vstack([v for v, _ in m.V])
    V = V[V[:, 2] > H * .40]
    q = 3000
    p = V[r.integers(0, len(V), q)] + r.normal(0, .07, (q, 3))
    k = r.random(q) < .6
    for g, pal in ((k, "leaf_gold"), (~k, "leaf_autumn")):
        leaf_quads(m, M[pal], p[g], unit(r.normal(0, 1, (g.sum(), 3)) + (0, 0, .4)), .115 * r.uniform(.6, 1.3, g.sum()), r.uniform(.5, 1, g.sum()), droop=.8)
    return m.to_mesh(name)


def leafy(T, M, name, seed, H, r0, pal, n, size, low=.25, wide=(.4, .8), pals=None):
    """葉がまばらに残った木"""
    m = Mesh(seed)
    r = m.rng
    _trunk(m, T, H, r0, low, 3, wide, .36, 5, .05, .15, .78, (.30, .75))
    V = np.vstack([v for v, _ in m.V])
    V = V[V[:, 2] > H * .36]
    for k, share in ((pal, 1.0), *((p, .35) for p in (pals or ()))):
        q = int(n * share)
        p = V[r.integers(0, len(V), q)] + r.normal(0, .13, (q, 3))
        leaf_quads(m, M[k], p, unit(r.normal(0, 1, (q, 3)) + (0, 0, .4)), size * r.uniform(.6, 1.3, q), .62 + .5 * (p[:, 2] / H - .3) + r.normal(0, .2, q), droop=.8)
    return m.to_mesh(name)


def topiary(m, M, T, c, prof, n, size, pals, tone=.55, lump=.07, wide=(1.0, 1.0)):
    """刈り込んだ木の葉。prof=[(高さ, 半径)…] を回した形の表面に、葉をすきまなく並べる。pals=[(葉の材質, 割合)]"""
    r = m.rng
    z, q = np.array(catmull([(a, b, 0) for a, b in prof], 6))[:, :2].T
    q = np.maximum(q, .01)
    ds = np.hypot(np.diff(z), np.diff(q))
    area = np.r_[0, np.cumsum(ds * (q[1:] + q[:-1]) / 2)]
    u = r.random(n) * area[-1]
    Z, Q = np.interp(u, area, z), np.interp(u, area, q)
    dz, dq = np.interp(u, area, np.gradient(z)), np.interp(u, area, np.gradient(q))
    a = r.uniform(0, 2 * math.pi, n)
    p1, p2, p3 = r.uniform(0, 6, 3)
    k = 1 + lump * (np.sin(3 * a + p1 + 2.1 * Z) + .8 * np.sin(5 * a - 3.3 * Z + p2) + .6 * np.sin(9 * a + 5 * Z + p3))
    N = unit(np.column_stack([np.cos(a) * dz, np.sin(a) * dz, -dq]))
    P = np.column_stack([np.cos(a) * Q * k * wide[0], np.sin(a) * Q * k * wide[1], Z]) + N * r.normal(-.015, .035, n)[:, None] + c
    t = tone + .22 * N[:, 2] + 1.6 * (k - 1) + r.normal(0, .15, n)
    i = np.searchsorted(np.cumsum([b for _, b in pals]) / sum(b for _, b in pals), r.random(n) * .9999)
    for j, (pal, _) in enumerate(pals):
        g = i == j
        leaf_quads(m, M[pal], P[g], unit(N[g] + r.normal(0, .55, (g.sum(), 3))), size * r.uniform(.6, 1.35, g.sum()), t[g], shade_nrm=unit(N[g] + r.normal(0, .15, (g.sum(), 3))))
    a = np.linspace(0, 2 * math.pi, 15)                   # 葉のすきまから見える、暗い中身
    G = np.stack([np.column_stack([np.cos(a) * b * .80 * wide[0], np.sin(a) * b * .80 * wide[1], np.full(15, h)]) + c for h, b in zip(z, q)], 0)
    m.grid(G, T["green"], .8)


def clip_hedge(m, M, T, a, b, w, z0, z1, n, size, pals, tone=.55, lump=.05):
    """刈り込んだ生け垣。角を丸めた断面（a→b、幅 w）。z0・z1 は両はしで変えてもよい"""
    r = m.rng
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = math.dist(a, b)
    t = (b - a) / L
    s = np.array([-t[1], t[0]])
    z0, z1 = np.broadcast_to(z0, (2,)).astype(float), np.broadcast_to(z1, (2,)).astype(float)
    H = float(np.mean(z1 - z0))
    e = lambda x: np.sign(x) * np.abs(x) ** .5

    def shape(u, f, k=1.0):                               # u=0〜1、f=断面の角度（0〜π）
        end = np.clip(np.minimum(u, 1 - u) * L / (w * .45), 0, 1)
        q = (1 - (1 - end) ** 3) ** .4 * .97 + .03
        y, h = e(np.cos(f)) * w / 2 * k * q, e(np.sin(f)) * H * k * (.75 + .25 * q)
        c = a + (b - a) * u[:, None]
        return np.column_stack([c + s * y[:, None], z0[0] + (z0[1] - z0[0]) * u + h * ((z1 - z0)[0] + ((z1 - z0)[1] - (z1 - z0)[0]) * u) / H])
    v = r.random(n) * (2 * H + w)                         # 側面と上面に、面積に合わせてまく
    y = np.where(v < H, 1.0, np.where(v < H + w, 1 - 2 * (v - H) / w, -1.0))
    h = np.where(v < H, v / H, np.where(v < H + w, 1.0, (2 * H + w - v) / H))
    f, u = np.arctan2(h ** 2, np.sign(y) * y ** 2), r.random(n)
    g = r.random(n) < min(.5, w / L)                      # はしの面
    u = np.where(g, np.where(r.random(n) < .5, r.random(n) * .12 * w / L, 1 - r.random(n) * .12 * w / L), u)
    p1, p2 = r.uniform(0, 6, 2)
    k = 1 + lump * (np.sin(u * L * 3.1 + p1 + 2 * f) + .8 * np.sin(u * L * 7.3 - 3 * f + p2))
    P = shape(u, f, k)
    N = np.column_stack([s * np.cos(f)[:, None] ** 3, np.sin(f) ** 3])
    N[:, :2] += np.outer(np.where(u < .5, -1, 1) * np.clip(1 - np.minimum(u, 1 - u) * L / (w * .3), 0, 1), t)
    N = unit(N + 1e-6)
    P = P + N * r.normal(-.01, .03, n)[:, None]
    tn = tone + .24 * N[:, 2] + .16 * (h - .5) + 1.6 * (k - 1) + r.normal(0, .14, n)
    i = np.searchsorted(np.cumsum([q for _, q in pals]) / sum(q for _, q in pals), r.random(n) * .9999)
    for j, (pal, _) in enumerate(pals):
        g = i == j
        leaf_quads(m, M[pal], P[g], unit(N[g] + r.normal(0, .55, (g.sum(), 3))), size * r.uniform(.6, 1.35, g.sum()), tn[g], shade_nrm=unit(N[g] + r.normal(0, .15, (g.sum(), 3))))
    f = np.linspace(0, math.pi, 11)
    m.grid(np.stack([shape(np.full(11, q), f, .92) for q in np.linspace(0, 1, max(6, int(L / .5)))], 0), T["green"], .8)


CLIP = {"round": [(.10, .10), (.25, .62), (.62, .95), (1.05, 1.0), (1.5, .80), (1.85, .42), (1.98, .05)],
        "column": [(.42, .12), (.55, .48), (1.0, .76), (1.7, .86), (2.5, .84), (3.1, .68), (3.5, .38), (3.68, .05)],
        "tier": [(.45, .10), (.62, .44), (1.05, .66), (1.55, .64), (1.86, .50), (2.1, .54), (2.6, .64), (3.05, .54), (3.4, .30), (3.6, .05)],
        "mound": [(-.05, .45), (.15, .60), (.4, .56), (.62, .34), (.70, .05)]}


def clipped(T, M, name, seed, kind, draft=False):
    """刈り込んだ木。round=丸、column=柱、tier=くびれのある柱、mound=低い玉"""
    m = Mesh(seed)
    n = {"round": 11000, "column": 17000, "tier": 15000, "mound": 3000}[kind] // (3 if draft else 1)
    tall = kind in ("column", "tier")
    topiary(m, M, T, np.zeros(3), CLIP[kind], n, .078 if tall else .060, (("leaf_deep", .55), ("leaf_green", .45)) if tall else (("leaf_olive", .6), ("leaf_green", .4)), .52, .06)
    if tall:
        for k in range(4):
            m.tube([(.05 * math.cos(k * 1.7), .05 * math.sin(k * 1.7), -.1), (.16 * math.cos(k * 1.7), .16 * math.sin(k * 1.7), .8)], .035, T["bark"], 6, tint=.7)
    return m.to_mesh(name)


def kit(T, M, draft=False):
    K = Kit("Town_Grove")
    s = 1.4 if draft else 1.0
    n = lambda a: int(a / s ** 2)
    for i in range(4):
        K.mesh("keyaki_%d" % i, keyaki(T, "Town_Keyaki_%d" % i, 620 + i, 13.0, (.30, .19, .27, .24)[i]))
    for i in range(2):
        K.mesh("elm_%d" % i, elm(T, "Town_Elm_%d" % i, 640 + i, (11.0, 9.5)[i], (.22, .19)[i]))
    for i in range(3):
        K.mesh("cherry_%d" % i, cherry(T, "Town_Cherry_%d" % i, 660 + i, (6.4, 7.2, 5.8)[i], (.24, .28, .19)[i]))
    for i, (H, r0, pal, q, pals) in enumerate(((9.5, .17, "leaf_autumn", 2600, None), (8.0, .14, "leaf_gold", 2200, ("leaf_autumn",)))):
        K.mesh("yellow_%d" % i, leafy(T, M, "Town_Yellow_Tree_%d" % i, 670 + i, H, r0, pal, n(q), .10 * s, pals=pals))
    for i, (H, r0, q) in enumerate(((8.2, .15, 5200), (10.5, .20, 2600), (6.8, .12, 6000))):
        K.mesh("rust_%d" % i, leafy(T, M, "Town_Rust_Tree_%d" % i, 675 + i, H, r0, "leaf_rust", n(q), .11 * s, pals=("leaf_ochre", "leaf_orange") if i != 1 else ("leaf_ochre",)))
    for i in range(2):
        K.mesh("slim_%d" % i, slim(T, M, "Town_Slim_Tree_%d" % i, 678 + i, (12.5, 11.5)[i], (.13, .11)[i]))
    for i, (H, R, pal) in enumerate(((7.5, 3.0, "leaf_orange"), (9.0, 3.6, "leaf_autumn"), (6.2, 2.7, "leaf_rust"))):
        K.mesh("maple_%d" % i, broadleaf(M, "Town_Maple_%d" % i, 680 + i, H, R, .26, n(26000), .125 * s, pal, 120, tr=.02 * H, top=.42, tone=1.0))
    for i, (H, R, pal) in enumerate(((10.5, 4.3, "leaf_deep"), (12.5, 4.8, "leaf_green"), (8.0, 3.4, "leaf_olive"))):
        K.mesh("ever_%d" % i, broadleaf(M, "Town_Evergreen_%d" % i, 690 + i, H, R, .26, n(42000), .15 * s, pal, 150, "bark", .02 * H, 1, .40, (.95, .80, .72)[i]))
    for i, (H, R, pal) in enumerate(((13.5, 5.2, "leaf_deep"), (15.0, 5.6, "leaf_olive"))):      # 枝下の高い常緑樹
        K.mesh("tall_%d" % i, broadleaf(M, "Town_Tall_Tree_%d" % i, 700 + i, H, R, .44, n(46000), .16 * s, pal, 160, "bark", .017 * H, 1, .32, (1.0, .66)[i]))
    K.mesh("holly", broadleaf(M, "Town_Holly", 695, 5.2, 1.95, .24, n(46000), .088 * s, "leaf_deep", 170, "bark", .075, 3, .30, 1.05))
    for k, key in enumerate(("round", "column", "tier", "mound")):
        K.mesh(key, clipped(T, M, "Town_Clipped_" + key.title(), 696 + k, key, draft))
    return K


# 遠くの木立にまぜる割合
WINTER = (("keyaki_0", .06), ("keyaki_1", .08), ("keyaki_2", .06), ("elm_0", .06), ("elm_1", .06), ("cherry_0", .12), ("cherry_1", .10), ("yellow_0", .06), ("yellow_1", .05), ("rust_0", .07), ("rust_1", .05), ("maple_0", .05), ("maple_1", .03), ("maple_2", .04), ("ever_0", .07), ("ever_1", .04), ("ever_2", .02))
