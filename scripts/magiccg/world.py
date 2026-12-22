# -*- coding: utf-8 -*-
"""2つの構図の組み立て。

Gate_View    : 門の正面から、森の丘の上の洋館を見上げる（参考画像1・3）
Mansion_View : 洋館の前庭（参考画像2）
洋館のメッシュは両方で共有し、門の構図では屋根を緑、煙突を砂色のレンガに差し替える。
"""

import math

import bpy
import numpy as np

from . import gate, mansion, scene
from . import materials as mt
from .kit import Mesh, catmull, collection, srgb, unit
from .plants import grass_blades, grow_bare, leaf_quads, puffs, scatter, seed_heads

F_GATE = gate.PX * gate.CAM_D
H0 = 1222.0                                             # 門の構図の地平線（px）


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def px_gate(x, y, z):
    """空間の点 → 参考画像1の画素"""
    d = np.asarray(y, float) + gate.CAM_D
    return 648 + F_GATE * np.asarray(x) / d, H0 - F_GATE * (np.asarray(z) - gate.EYE) / d, d


# ================================================================== 門の構図
# 参考画像1から求めた、洋館の向きと位置。元絵の洋館は望遠で見たように奥行きがつまって描かれているので、
# カメラから見た奥行きの方向だけ M_SQUASH 倍に縮める（横と高さの比はそのまま）
PHI = math.radians(17.9)
M_POS = np.array([2.60, 48.4, 17.05])                    # 洋館のローカル原点（テラスの床の高さ）
M_SCALE, M_SQUASH = .742, .20
M_ROT = PHI - math.pi / 2

PATH = catmull([(0, -1), (0, 3), (-.02, 8), (.12, 13), (.35, 18), (-.6, 22.5), (-6, 25.5), (-13, 29), (-17, 34),
                (-14, 40), (-8, 43)], 14)
RIDGE_PX = np.array([(-200, 420), (150, 390), (250, 345), (370, 275), (420, 232), (500, 195), (560, 165), (640, 130), (760, 105),
                     (860, 95), (940, 62), (1040, 42), (1200, 22), (1296, 8), (1500, -20)], float)


def path_dist(x, y):
    P = np.stack([np.ravel(x), np.ravel(y)], 1)
    out, arg = np.full(len(P), 1e9), np.zeros(len(P))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PATH, axis=0), axis=1))]
    for i in range(len(PATH) - 1):
        a, b = PATH[i], PATH[i + 1]
        t = np.clip(((P - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)
        d = np.linalg.norm(P - (a + (b - a) * t[:, None]), axis=1)
        k = d < out
        out[k], arg[k] = d[k], (s[i] + (s[i + 1] - s[i]) * t)[k]
    return out.reshape(np.shape(x)), arg.reshape(np.shape(x))


def hill(x, y):
    """門側の地形。門の奥でゆるく上り、途中から急な丘になって洋館の敷地へ続く"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    base = np.interp(y, [0, 3, 6.4, 9.4, 13.4, 18.4, 24, 31, 38, 43.5, 60, 95, 130],
                     [0, .08, .27, .65, 1.27, 2.2, 4.6, 9.0, 14.2, 17.4, 17.6, 20, 24])
    side = 1.1 * smooth(1.2, 5, np.abs(x)) * smooth(1.5, 9, y) * (1 - smooth(20, 34, y))
    wob = (.35 * np.sin(x * .55 + y * .3) + .25 * np.sin(x * .23 - y * .47)) * smooth(2.5, 10, y) * (1 - smooth(36, 43, y) * .9)
    left = 6.5 * smooth(-9, -26, x) * smooth(52, 74, y)
    h = base + side + wob + left
    d, s = path_dist(x, y)
    prof = np.interp(s, [0, 4, 7.4, 10.4, 14.4, 19.4, 24, 70], [0, .08, .27, .65, 1.27, 2.2, 3.1, 17.4])
    w = 1 - smooth(1.0, 3.4, d)
    h = h * (1 - w) + prof * w
    # 遠くの山：参考画像の稜線に合わせる
    px = 648 + F_GATE * x / np.maximum(y + gate.CAM_D, 1)
    top = gate.EYE + (H0 - np.interp(px, RIDGE_PX[:, 0], RIDGE_PX[:, 1])) / F_GATE * 268
    m = smooth(92, 262, y)
    return h * (1 - m) + (top - 7.0) * m


def ground_gate(M, coll):
    m = Mesh(seed=300)
    xs = np.r_[np.arange(-60, -9, 1.5), np.arange(-9, 9, .22), np.arange(9, 60.1, 1.5)]
    ys = np.r_[np.arange(.25, 24, .22), np.arange(24, 95, 1.2)]
    X, Y = np.meshgrid(xs, ys)
    Z = hill(X, Y)
    d, _ = path_dist(X, Y)
    road = np.clip(1.15 - d / 1.75, 0, 1)
    r = m.rng
    Z = Z + r.normal(0, .012, Z.shape) * (Y < 24)
    c = lambda A: ((A[:-1, :-1] + A[1:, 1:]) / 2).ravel()
    m.grid(np.stack([X, Y, Z], -1), M["soil"], np.stack([c(road), c(road), c(road)], 1))
    m.to_object("Ground_Hill", coll)
    m = Mesh(seed=301)                                    # 遠くの山
    a = np.linspace(-.62, .62, 90)
    y = np.linspace(88, 275, 40)
    A, Y = np.meshgrid(a, y)
    X = A * (Y + gate.CAM_D)
    m.grid(np.stack([X, Y, hill(X, Y)], -1), M["hill"])
    m.to_object("Ground_Mountain", coll)


# 洋館を隠さないための、木の高さの上限（画面の x ごとに、これより上へ出ない y px）
LIMIT_PX = np.array([(-100, 320), (60, 300), (200, 300), (300, 345), (400, 380), (450, 415), (560, 432), (640, 440), (700, 425),
                     (760, 365), (800, 310), (850, 262), (900, 215), (980, 170), (1400, 120)], float)


def max_height(x, y, z, spread=0.0):
    px, _, d = px_gate(x, y, z)
    lim = np.maximum.reduce([np.interp(px + s, LIMIT_PX[:, 0], LIMIT_PX[:, 1]) for s in (-spread, 0, spread)])
    return gate.EYE + (H0 - lim) / F_GATE * d - z


def forest_gate(M, lib, coll, draft):
    r = np.random.default_rng(310)
    k = .4 if draft else 1.0
    # ---- 左右の主役の木（門柱の後ろ） ----
    def at(name, key, px, top, y, rot=0.0, pal=None, wide=1.0):
        """画面の横位置 px・梢の高さ top（px）・奥行 y から植える"""
        x = (px - 648) / F_GATE * (y + gate.CAM_D)
        z = float(hill(x, y))
        return lib.put(name, coll, key, (x, y, z), gate.EYE + (H0 - top) / F_GATE * (y + gate.CAM_D) - z, rot, pal, wide)

    at("Tree_Hero_L", "heroL", 175, 262, 12.2, .4)
    at("Tree_Hero_R", "heroR", 1125, 128, 11.6, -.3, None, .98)
    at("Tree_Hero_R2", "heroL", 1390, 130, 14.5, 2.4, "gold", 1.05)
    at("Tree_Hero_L2", "heroR", -40, 330, 14.8, 1.9, "olive", .95)

    # ---- 小道の両わきの暗い林 ----
    c, h = lib.group("Woods_Set", [("broadA", "olive"), ("broadB", "deep"), ("broadC", "green"), ("broadA", "deep"), ("broadB", "orange"), ("broadC", "olive")])
    P, I, S, T = [], [], [], []
    more = np.stack([r.uniform(-9, 9, 70), r.uniform(16.5, 36, 70)], 1)
    more = more[path_dist(more[:, 0], more[:, 1])[0] > 1.1]
    spots = [(-2.6, 17), (-1.9, 20.5), (2.3, 17.5), (2.9, 20), (-4.6, 19), (-3.4, 23), (1.9, 23), (4.4, 23), (-6.4, 21.5), (.3, 26),
             (-1.6, 27), (3.0, 27.5), (5.8, 20), (7.2, 25), (-8.5, 25), (-5.4, 27.5), (1.4, 30), (-2.8, 31), (4.6, 31.5), (-6.8, 32),
             (6.8, 30.5), (-10.5, 21), (9.5, 21), (-11.5, 29), (10.5, 29)]
    for x, y in spots + [tuple(v) for v in more]:
        z = float(hill(x, y))
        H = min(float(max_height(x, y, z, 45)), 9.5) * r.uniform(.88, 1.0)
        if H < 1.8:
            continue
        i = int(r.choice(6, p=(.24, .20, .18, .14, .06, .18)))
        P.append((x, y, z)); I.append(i); T.append(r.uniform(0, 6.28))
        w = 1.0 if H > 6 else 1.25
        S.append(np.array([w, w, 1]) * H / h[i])
    scatter("Forest_Woods", coll, c, P, I, T, S)

    # ---- 林の奥に並ぶ細い幹 ----
    m = Mesh(seed=311)
    q = m.rng
    for px in np.r_[q.uniform(230, 1010, 30), q.uniform(640, 900, 16)]:
        y = q.uniform(17, 27)
        x = (px - 648) / F_GATE * (y + gate.CAM_D)
        if path_dist(np.array([x]), np.array([y]))[0][0] < 1.0:
            continue
        z = float(hill(x, y))
        H, rad = min(q.uniform(5, 8), float(max_height(x, y, z)) * .9), q.uniform(.05, .13)
        lean = q.normal(0, .25, 2)
        c = catmull([(x, y, z - .2), (x + lean[0] * .3 + q.normal(0, .06), y, z + H * .35), (x + lean[0], y + lean[1], z + H)], 6)
        m.tube(c, np.linspace(rad, rad * .55, len(c)), M["bark_blue"], 7, tint=m.jitter(.25), caps=False)
        for _ in range(q.integers(2, 6)):
            j = int(q.integers(4, len(c)))
            a = q.uniform(0, 6.28)
            grow_bare(m, M["bark_blue"], c[j], (math.cos(a), math.sin(a) * .4, .35), q.uniform(.5, 1.3), rad * .3, 1, .05, .15)
    m.to_object("Forest_Trunks", coll)

    # ---- 丘の斜面と洋館のまわり：低めの木と紅葉 ----
    c, h = lib.group("Slope_Set", [("smallA", "olive"), ("smallB", "gold"), ("smallA", "green"), ("smallB", "orange"), ("smallA", "rust"),
                                   ("smallB", "olive"), ("twig", None)])
    P, I, S, T = [], [], [], []
    n = int(900 * k)
    x, y = r.uniform(-17, 17, n), r.uniform(24, 47, n)
    d, _ = path_dist(x, y)
    z = hill(x, y)
    H = max_height(x, y, z, 14)
    lx, ly = to_mansion(x, y)
    for a, b, zz, hh, dd, u, v in zip(x, y, z, H, d, lx, ly):
        if hh < .7 or dd < 1.2:
            continue
        px = px_gate(a, b, zz)[0]
        w = np.array([.26, .16, .18, .12, .10, .12, .06])
        if 600 < px < 780:
            w = np.array([.18, .10, .14, .20, .20, .10, .08])
        if px > 790:
            w = np.array([.14, .14, .08, .28, .24, .06, .06])
        i = int(r.choice(7, p=w / w.sum()))
        t = min(hh * r.uniform(.72, 1.0), r.uniform(2.2, 4.8))
        P.append((a, b, zz)); I.append(i); T.append(r.uniform(0, 6.28))
        S.append(np.array([1.12, 1.12, 1]) * t / h[i])
    scatter("Forest_Slope", coll, c, P, I, T, S)
    # 塔の右に立つ紅葉、煙突の左の枝
    for j, (px, top, y, pal, key) in enumerate([(905, 215, 41, "orange", "smallA"), (980, 180, 43, "rust", "smallB"), (870, 290, 38, "rust", "smallB"),
                                                (850, 330, 35, "orange", "smallA"), (610, 446, 36, "orange", "smallA"), (545, 436, 37, "gold", "smallB"), (405, 365, 44, "rust", "smallB"), (770, 372, 35, "rust", "smallA"),
                                                (700, 440, 34, "rust", "smallB"), (1060, 140, 46, "orange", "smallA")]):
        x = (px - 648) / F_GATE * (y + gate.CAM_D)
        z = float(hill(x, y))
        H = gate.EYE + (H0 - top) / F_GATE * (y + gate.CAM_D) - z
        lib.put("Tree_Autumn_%d" % j, coll, key, (x, y, z), H, r.uniform(0, 6), pal, .8 if H > 5 else 1.1)
    for j, (px, top, y) in enumerate([(455, 330, 40), (620, 372, 38), (655, 380, 37), (800, 290, 38), (835, 250, 41), (430, 300, 47), (395, 320, 42)]):
        x = (px - 648) / F_GATE * (y + gate.CAM_D)
        z = float(hill(x, y))
        lib.put("Twig_%d" % j, coll, "twig", (x, y, z), gate.EYE + (H0 - top) / F_GATE * (y + gate.CAM_D) - z, r.uniform(0, 6))

    # ---- 左上：霞んだ木立 ----
    c, h = lib.group("Haze_Set", [("broadA", "ochre"), ("broadB", "orange"), ("broadC", "ochre"), ("coniferA", None), ("broadA", "olive"),
                                  ("bareA", None)])
    P, I, S, T = [], [], [], []
    for px, top, y, i in [(20, 60, 60, 0), (70, 95, 66, 1), (-30, 80, 63, 2), (130, 175, 64, 1), (175, 215, 70, 2), (225, 200, 66, 0),
                          (60, 180, 56, 2), (0, 170, 55, 0), (110, 230, 55, 4), (190, 270, 57, 1), (250, 265, 60, 2), (300, 125, 72, 3),
                          (270, 195, 74, 3), (335, 235, 76, 3), (345, 280, 66, 0), (290, 260, 62, 5), (385, 318, 72, 1), (400, 330, 80, 2),
                          (45, 60, 72, 5), (150, 210, 74, 5), (330, 300, 58, 5)]:
        x = (px - 648) / F_GATE * (y + gate.CAM_D)
        z = float(hill(x, y))
        H = gate.EYE + (H0 - top) / F_GATE * (y + gate.CAM_D) - z
        P.append((x, y, z)); I.append(i); T.append(r.uniform(0, 6.28))
        S.append(np.array([1.0, 1.0, 1]) * H / h[i])
    scatter("Forest_Haze_Left", coll, c, P, I, T, S)

    # ---- 遠くの山の森 ----
    c, h = lib.group("Mountain_Set", [("farA", "ochre"), ("farB", "ochre"), ("farA", "violet"), ("farB", "olive"), ("farC", "olive"),
                                      ("farA", "rust"), ("farC", "conifer")])
    n = int(3600 * (.5 if draft else 1))
    a, y = r.uniform(-.17, .36, n), 98 + 168 * r.random(n) ** .8
    x = a * (y + gate.CAM_D)
    z = hill(x, y)
    k_ = max(1, n // 24)                                    # 稜線に立つ針葉樹
    y[:k_] = r.uniform(258, 268, k_)
    x[:k_] = a[:k_] * (y[:k_] + gate.CAM_D)
    z[:k_] = hill(x[:k_], y[:k_])
    # 色は斜面のまとまりごとに変える（紫がかった谷・黄土色の尾根）
    q = np.sin(x * .07 + 1.3) + np.sin(y * .06 + x * .03) + r.normal(0, .5, n)
    I = np.where(q > .9, 2, np.where(q < -1.1, 6, r.choice([0, 1, 0, 1, 3, 4, 5, 6], n)))
    I[:k_] = r.choice([4, 4, 6, 0], k_)
    H = r.uniform(5.5, 9.5, n)
    scatter("Forest_Mountain", coll, c, np.stack([x, y, z], 1), I, r.uniform(0, 6.28, n), (H / h[I])[:, None] * np.array([[1.0, 1.0, 1]]))


def to_mansion(x, y):
    """世界座標 → 洋館のローカル座標"""
    dx, dy = np.asarray(x) - M_POS[0], np.asarray(y) - M_POS[1]
    dx, dy = dx / M_SCALE, dy / (M_SCALE * M_SQUASH)
    c, s = math.cos(-M_ROT), math.sin(-M_ROT)
    return c * dx - s * dy, s * dx + c * dy


def undergrowth_gate(M, lib, coll, draft):
    """門の奥の下草と低木。日の当たる所は明るい黄緑、奥は暗い"""
    k = .4 if draft else 1.0
    r = np.random.default_rng(320)
    n = int(620 * (.6 if draft else 1))
    y = 1.0 + 24 * r.random(n) ** 1.35
    s = r.choice((-1, 1), n)
    x = np.where(s < 0, 0, .1) + s * (1.15 + .02 * y + np.abs(r.normal(0, 2.1, n)) + .12 * (y > 14))
    far = r.random(n) < .34                                # 林の奥の茂み
    y[far] = r.uniform(18, 30, far.sum())
    x[far] = r.uniform(-6.5, 7.5, far.sum())
    d, _ = path_dist(x, y)
    keep = d > 1.16
    x, y, d = x[keep], y[keep], d[keep]
    size = r.uniform(.5, 1.15, len(x)) * np.clip(.5 + (d - 1.1) * .45, .45, 1.2)
    size = size * np.where(y > 15, 1.45, 1.0)               # 奥は背の高い茂みで林の足元をふさぐ
    sun = np.exp(-(((x + 2.0) / 1.7) ** 2 + ((y - 6.5) / 5) ** 2)) + .8 * np.exp(-(((x + 1.3) / .8) ** 2 + ((y - 12) / 4) ** 2)) \
        + .45 * np.exp(-(((x - 2.6) / 1.2) ** 2 + ((y - 5) / 3) ** 2)) + r.normal(0, .08, len(x))
    c, h = lib.group("Shrub_Set", [(a, p) for p in ("deep", "green", "bush") for a in ("shrubA", "shrubB")])
    I = np.where(sun > .55, 4, np.where(sun > .26, 2, 0)) + r.integers(0, 2, len(x))
    scatter("Undergrowth_Shrubs", coll, c, np.stack([x, y, hill(x, y) - .03], 1), I, r.uniform(0, 6.28, len(x)),
            (size / h[I])[:, None] * np.array([[1.15, 1.15, 1]]))
    m = Mesh(seed=321)
    r = m.rng
    n = int(26000 * k)
    y = .7 + 20 * r.random(n) ** 1.6
    s = r.choice((-1, 1), n)
    x = s * (.80 + np.abs(r.normal(0, .8, n)) + .015 * y)
    d, _ = path_dist(x, y)
    q = d > .82 + r.normal(0, .1, n)
    x, y = x[q], y[q]
    P = np.stack([x, y, hill(x, y) - .02], 1)
    lit = np.exp(-(((x + 1.6) / 1.2) ** 2 + ((y - 9) / 6) ** 2)) > .35
    grass_blades(m, M["leaf_bush"], P[lit], r.uniform(.07, .22, lit.sum()), .009, .7, tone=(.35, 1.0))
    grass_blades(m, M["leaf_green"], P[~lit], r.uniform(.07, .24, (~lit).sum()), .009, .7, tone=(.15, .85))
    m.to_object("Undergrowth_Grass", coll)
    # 道の落ち葉
    m = Mesh(seed=322)
    r = m.rng
    n = int(2600 * k)
    y = .6 + 16 * r.random(n) ** 1.4
    x = r.choice((-1, 1), n) * (1.0 - np.abs(r.normal(0, .33, n)))
    P = np.stack([x, y, hill(x, y) + .015], 1)
    leaf_quads(m, M["leaf_rust"], P, unit(np.array([0, 0, 1.0]) + r.normal(0, .25, (n, 3))), r.uniform(.03, .06, n), r.uniform(.2, .9, n))
    m.to_object("Path_Leaves", coll)


def overhead_canopy(M, coll, draft):
    """画面の外（門の上）に張り出した枝葉。小道に木漏れ日を落とすためのもの"""
    m = Mesh(seed=330)
    r = m.rng
    n = 420
    C = np.stack([r.uniform(-4.4, 4.4, n), -5.2 + 21.5 * r.random(n) ** .72, np.zeros(n)], 1)
    C[:, 2] = 6.6 + .52 * np.maximum(C[:, 1], 0) + r.uniform(0, 1.0, n)
    C = C[~((C[:, 0] > 1.2) & (C[:, 1] < 2.4))]            # 右手前の紅葉の枝には影を落とさない
    puffs(m, M["leaf_olive"], C, r.uniform(.25, .75, len(C)), 60, .21, squash=.45)
    ob = m.to_object("Canopy_Overhead", coll)
    ob.visible_camera = False
    return ob


def autumn_branch(M, coll):
    """右手前に差し込む紅葉の枝（参考画像1）"""
    m = Mesh(seed=340)
    r = m.rng
    dep = 8.4
    at = lambda px, py, d=dep: gate.screen_point(px, py, d)
    P, big = [], []
    for pts in ([(1420, 700), (1330, 640), (1250, 600), (1185, 560), (1160, 520)], [(1330, 640), (1270, 700), (1210, 740), (1175, 770)],
                [(1400, 560), (1310, 520), (1250, 480), (1228, 440)], [(1310, 520), (1240, 540), (1190, 600), (1130, 640)],
                [(1420, 760), (1330, 740), (1270, 760), (1240, 800)], [(1390, 450), (1300, 440), (1262, 420)],
                [(1250, 600), (1200, 640), (1160, 690), (1120, 700)], [(1420, 620), (1340, 590), (1290, 560), (1270, 520)]):
        c = catmull([at(x, y, dep + r.uniform(-.25, .25)) for x, y in pts], 8)
        m.tube(c, np.linspace(.016, .004, len(c)), M["bark"], 5, caps=False)
        for q in c[3:]:
            for _ in range(r.integers(1, 6)):
                e = q + r.normal(0, .16, 3)
                m.tube([q, e], [.003, .0015], M["bark"], 3, caps=False)
                P.append(e)
    P = np.array(P)
    n = len(P)
    gate.put_leaves(m, "big", M["leaf_autumn"], P, np.array([0, -1, .5]) + r.normal(0, .6, (n, 3)),
                    np.array([0, 0, -1.0]) + r.normal(0, .7, (n, 3)), r.uniform(.032, .062, n),
                    np.stack([np.clip(r.normal(.68, .22, n), 0, 1), r.random(n), r.random(n)], 1))
    m.to_object("Autumn_Branch", coll)


def card(M, coll, name, mat, center, w, h, face=None):
    """カメラを向いた霧の板"""
    m = Mesh()
    c = np.asarray(center, float)
    n = np.array([0, -1.0, 0]) if face is None else unit(np.asarray(face, float) - c)
    n[2] = 0
    x = unit(np.cross((0, 0, 1.0), n))
    q = [c - x * w / 2 - (0, 0, h / 2), c + x * w / 2 - (0, 0, h / 2), c + x * w / 2 + (0, 0, h / 2), c - x * w / 2 + (0, 0, h / 2)]
    m.poly(q, M[mat], uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
    ob = m.to_object(name, coll)
    ob.visible_shadow = False
    return ob


def gate_view(M, lib, draft=False):
    s = scene.new_scene("Gate_View")
    top = {n: collection("Gate_" + n, s) for n in ("Entrance", "Ground", "Forest", "Mansion", "Light")}
    gate.build(M, top["Entrance"])
    ground_gate(M, top["Ground"])
    forest_gate(M, lib, top["Forest"], draft)
    undergrowth_gate(M, lib, top["Forest"], draft)
    overhead_canopy(M, top["Forest"], draft)
    autumn_branch(M, top["Forest"])

    root = bpy.data.objects.new("Mansion_Root_Hill", None)
    root.location, root.scale = M_POS, (M_SCALE, M_SCALE * M_SQUASH, M_SCALE)
    turn = bpy.data.objects.new("Mansion_Turn_Hill", None)
    turn.parent, turn.rotation_euler = root, (0, 0, M_ROT)
    for e in (root, turn):
        top["Mansion"].objects.link(e)
    swap = {"Mansion_Slate": M["slate_green"], "Mansion_Brick": M["brick_sand"], "Mansion_Mortar": M["mortar_sand"]}
    for ob in mansion_objects(M):
        if ob.name.startswith(("Mansion_Chimney_Back", "Mansion_Ivy")):       # 参考画像1には写っていない煙突と蔦
            continue
        c = ob.copy()
        c.name = ob.name + "_Hill"
        c.parent = turn
        top["Mansion"].objects.link(c)
        for sl in c.material_slots:
            new = swap.get(sl.material.name)
            if new:
                sl.link = "OBJECT"
                sl.material = new

    L = top["Light"]
    for i, (px, py, d, w, h, mat) in enumerate([(730, 905, 23.5, 4.2, 3.6, "mist_blue"), (770, 640, 29, 5, 8, "mist_blue"), (560, 960, 22.5, 6, 2.6, "mist_blue")]):
        card(M, L, "Mist_%d" % i, mat, gate.screen_point(px, py, d), w, h)
    s.world = mt.sky_world("Sky_Gate", srgb("#A9DEEB"), srgb("#DDF1F5"), (1, 1, 1), srgb("#8E92B4"), .42, "cumulus")
    scene.haze(s, srgb("#D2CAC4"), .0040, 45, .66)
    scene.sun(L, "Sun_Gate", (.22, -.70, .70), 4.6, (1.0, .93, .80), 1.0)
    scene.area(L, "Light_Woods", (.8, 17.0, 5.6), (1.0, 27, 6.0), 6.0, 150, srgb("#A9C6C8"))      # 林の奥に差す青い光
    scene.camera(s, L, "Camera_Gate", (0, -gate.CAM_D, gate.EYE), (0, 1), F_GATE, (1296, 1856), (648, H0))
    scene.render_settings(s)
    return s


# ================================================================== 洋館の前庭
PHI2 = math.radians(39)
VD = np.array([-math.cos(PHI2), math.sin(PHI2)])          # 視線の向き
VR = np.array([math.sin(PHI2), math.cos(PHI2)])           # 画面の右
F2, H2 = 2300.0, 965.0
CAM2 = np.array([*(-(27.9 * VD + 2.365 * VR)), -.65])
_cache = []


def mansion_objects(M):
    if not _cache or _cache[0][0] is not M:
        c = bpy.data.collections.new("Mansion_Master")
        obs = mansion.build(M, c) + [mansion.terrace(M, c)]
        _cache[:] = [(M, obs, c)]
    return _cache[0][1]


def at2(px, py, dep):
    """参考画像2の画素 → カメラから奥行 dep の点（洋館のローカル座標）"""
    p = CAM2[:2] + VD * dep + VR * (px - 1000) / F2 * dep
    return np.array([p[0], p[1], CAM2[2] - (py - H2) / F2 * dep])


PAVED = np.array([(-2.4, -5.8), (1.9, -5.8), (2.9, -6.9), (4.6, -8.6), (9.8, -10.8), (13.1, -12.2), (26, -19.5), (26, -26), (7.9, -15.4), (5.2, -13.6),
                  (-3, -13.4), (-24.6, -14.1), (-105.8, -16.5), (-49.6, -8.4), (-19.6, -8.2), (-8.3, -7.8), (-2.7, -7.8)])


def inside(poly, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    c = np.zeros(x.shape, bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = *poly[i], *poly[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            c ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
        j = i
    return c


def court_h(x, y):
    """前庭の地面。右手は少し盛り上がる"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = -1.3 + .04 * np.sin(x * .5) * np.cos(y * .43)
    z = z - np.clip(-7.2 - y, 0, 14) * .075                # 手前へゆるく下る（石畳の面が見えるように）
    z = z + .45 * smooth(8, 13, x) * smooth(-11.5, -7, y)
    return z + 2.5 * smooth(-34, -60, x) + 4 * smooth(16, 45, y)


def ground_court(M, coll, draft):
    m = Mesh(seed=400)
    X, Y = np.meshgrid(np.r_[np.arange(-90, -30, 3.0), np.arange(-30, 26, .5), np.arange(26, 60, 3.0)],
                       np.r_[np.arange(-46, -24, 2.0), np.arange(-24, 12, .5), np.arange(12, 95, 3.0)])
    Z = court_h(X, Y)
    p = inside(PAVED, X, Y)
    Z = Z - .004 * p                                        # 目地の土は石の上面のすぐ下まで
    c = lambda A: ((A[:-1, :-1] + A[1:, 1:]) / 2.0).ravel()
    t = c(p.astype(float)) * .1
    m.grid(np.stack([X, Y, Z], -1), M["soil_dry"], np.stack([t, t, t], 1))
    m.to_object("Court_Ground", coll)
    # 石畳：欠けたり傾いたりした平石
    m = Mesh(seed=401)
    r = m.rng
    a = math.radians(43)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    b = -40.0
    while b < 40:
        d = r.uniform(.55, .85)
        x = -50 + r.uniform(0, .5)
        while x < 34:
            w = r.uniform(.42, .78)
            c0 = u * (x + w / 2) + v * (b + d / 2)
            rel = c0 - CAM2[:2]
            dep = rel @ VD
            if dep > 3 and abs(rel @ VR) < dep * .5 + 2 and inside(PAVED, *c0) and r.random() > .035:
                z = float(court_h(*c0)) + r.normal(0, .004)
                tl = r.normal(0, .008, 2)
                gx = float(court_h(c0[0] + .3, c0[1]) - court_h(c0[0] - .3, c0[1])) / .6
                gy = float(court_h(c0[0], c0[1] + .3) - court_h(c0[0], c0[1] - .3)) / .6
                nz = unit(np.array([tl[0] - gx, tl[1] - gy, 1.0]))    # 地面の傾きに沿わせる
                m.frame((*c0, z), unit(np.array([*u, 0]) - nz * (nz[:2] @ u)), zaxis=nz)
                g, gv = .026 + abs(r.normal(0, .010)), .062 + abs(r.normal(0, .015))    # 目地の半分の幅
                m.box((-w / 2 + g, -d / 2 + gv, -.12), (w / 2 - g, d / 2 - gv, .022), M["court_pave"], m.jitter(.2, .06), bevel=.014)
            x += w
        b += d
    m.world()
    m.to_object("Court_Pavement", coll)


def grass_court(M, coll, draft):
    """前庭の枯れ色の草むら"""
    k = .3 if draft else 1.0
    m = Mesh(seed=410)
    r = m.rng
    n = int(190000 * k)
    # カメラに近いほど密に
    dep = 5.0 + 32 * r.random(n) ** 1.5
    x_ = r.uniform(-.50, .50, n) * dep
    p = CAM2[:2] + VD * dep[:, None] + VR * x_[:, None]
    x, y = p[:, 0], p[:, 1]
    grow = np.array([(-26, -6.0), (6.8, -6.0), (6.8, 10), (-26, 10)])
    out = ~inside(PAVED, x + r.normal(0, .16, n), y + r.normal(0, .16, n)) & ~inside(grow, x, y)
    patch = np.sin(x * 1.3 + 2) * np.sin(y * 1.1) + .6 * np.sin(x * .5 - y * .7) + r.normal(0, .5, n)
    x, y, dep, patch = x[out], y[out], dep[out], patch[out]
    near_left = (x_[out] < 0) & (dep < 14)
    h = np.where(near_left, r.uniform(.10, .30, len(x)), r.uniform(.20, .66, len(x)) * (1 + .38 * np.clip(patch, -1.2, 1)))
    # 石畳のきわは低く
    edge = inside(PAVED * 1.0, x - .45, y - .45) | inside(PAVED, x + .45, y + .45) | inside(PAVED, x - .45, y + .3)
    h = np.where(edge, h * .5, h)
    P = np.stack([x, y, court_h(x, y) - .02], 1)
    green = near_left | (r.random(len(x)) < .16)
    dark = ~green & (r.random(len(x)) < .45 - .25 * patch)
    lite = ~green & ~dark
    for sel, seg in ((dep < 13, 3), (dep >= 13, 2)):
        for mask, mat, tone in ((dark, "leaf_dry", (.0, .5)), (lite, "leaf_dry", (.35, 1.0)), (green, "leaf_olive", (.35, 1.0))):
            q = mask & sel
            grass_blades(m, M[mat], P[q], h[q], .011, .42, tone, seg=seg)
    q = r.choice(np.where(~green & (h > .5))[0], int(420 * k), replace=False)
    seed_heads(m, M["leaf_dry"], P[q], h[q] * 1.45)
    m.to_object("Court_Grass", coll)
    # テラスの縁と窓の前の草、目地の草
    m = Mesh(seed=411)
    r = m.rng
    n = int(26000 * k)
    x = r.uniform(-24, 6.6, n)
    clump = np.sin(x * 2.1) + np.sin(x * .9 + 1) + r.normal(0, .7, n)
    y = -5.5 + 2.6 * r.random(n) ** 1.4
    q = (clump > -.3) & ~((x > -2.5) & (x < 1.9) & (y < -4))
    x, y, clump = x[q], y[q], clump[q]
    P = np.stack([x, y, np.full(len(x), -.04)], 1)
    grass_blades(m, M["leaf_dry"], P, r.uniform(.14, .40, len(x)) * np.clip(.8 + .3 * clump, .5, 1.6), .011, .45, (.3, 1.0), seg=2)
    n = int(9000 * k)
    y = r.uniform(-5.6, 3, n)
    x = 4.6 + np.maximum(0, y + 3.4) * .5 + r.random(n) * 2.0
    P = np.stack([np.minimum(x, 6.65), y, np.full(n, -.04)], 1)
    grass_blades(m, M["leaf_dry"], P, r.uniform(.15, .5, n), .011, .45, (.3, 1.0), seg=2)
    n = int(15000 * k)
    dep = 4.5 + 22 * r.random(n) ** 1.3
    p = CAM2[:2] + VD * dep[:, None] + VR * (r.uniform(-.5, .5, n) * dep)[:, None]
    q = inside(PAVED, p[:, 0], p[:, 1]) & (np.sin(p[:, 0] * 2.3) + np.sin(p[:, 1] * 3.1) + r.normal(0, .8, n) > .6)
    P = np.stack([p[q, 0], p[q, 1], court_h(p[q, 0], p[q, 1]) - .01], 1)
    grass_blades(m, M["leaf_olive"], P, r.uniform(.03, .10, q.sum()), .012, .7, (.3, .95), seg=2)
    n = int(1500 * k)
    p = np.stack([r.uniform(-4, 20, n), r.uniform(-20, -7, n)], 1)
    P = np.stack([p[:, 0], p[:, 1], court_h(p[:, 0], p[:, 1]) + .05], 1)
    leaf_quads(m, M["leaf_rust"], P, unit(np.array([0, 0, 1.]) + r.normal(0, .3, (n, 3))), r.uniform(.04, .08, n), r.uniform(.3, .9, n))
    m.to_object("Terrace_Grass", coll)


def dark_tree(M, coll):
    """右手前の黒い裸木（参考画像2の幹と太枝の形をなぞる）"""
    m = Mesh(seed=420)
    r = m.rng
    bark = M["bark_dark"]
    dep = 13.5
    s = dep / F2

    def trace(pts, sub=3, d0=dep, dz=.5):
        c = np.array([(*at2(x, y, d0 + dz * math.sin(i * 1.7 + x)), w * s / 2) for i, (x, y, w) in enumerate(pts)])
        c = catmull(c, 6)
        c[:, :3] += r.normal(0, .012, (len(c), 3))
        m.tube(c[:, :3], np.maximum(c[:, 3] * r.uniform(.92, 1.1, len(c)), .004), bark, 9, tint=m.jitter(.1), caps=False)
        for i in range(4, len(c) - 1, 2):
            if c[i, 3] < .085 and r.random() < .75:
                d = unit(c[i + 1, :3] - c[i - 1, :3])
                ax = unit(np.cross(d, r.normal(size=3)))
                a = r.uniform(.4, .95)
                grow_bare(m, bark, c[i, :3], d * math.cos(a) + ax * math.sin(a), r.uniform(.8, 1.7), c[i, 3] * .5, sub, .08, .15)

    trace([(1802, 1010, 52), (1795, 800, 40), (1782, 640, 34), (1772, 500, 30), (1764, 420, 28), (1730, 330, 21), (1690, 230, 16),
           (1650, 130, 12), (1600, 30, 9), (1560, -60, 7)])
    trace([(1764, 420, 24), (1815, 340, 18), (1842, 240, 15), (1836, 140, 12), (1805, 40, 9), (1785, -40, 7)])
    trace([(1890, 1010, 84), (1864, 860, 64), (1850, 700, 50), (1850, 560, 43), (1834, 440, 36), (1800, 330, 26), (1755, 210, 20), (1712, 90, 14),
           (1680, -20, 10)], d0=dep - .6)
    trace([(1834, 440, 30), (1862, 350, 24), (1850, 250, 20), (1822, 160, 16), (1790, 60, 12), (1770, -40, 9)], d0=dep - .6)
    trace([(1862, 350, 22), (1905, 260, 16), (1925, 170, 13), (1920, 60, 10), (1935, -30, 8)], d0=dep - .6)
    trace([(1850, 330, 26), (1905, 430, 22), (1965, 520, 20), (2060, 600, 18)], d0=dep - .3)
    trace([(1780, -40, 22), (1830, 60, 21), (1890, 130, 19), (1950, 170, 18), (2040, 230, 16)], d0=9.5, dz=.2)
    trace([(1950, -60, 12), (1978, 20, 10), (2010, 80, 8)], d0=9.5, dz=.1)
    m.to_object("Tree_Dark_R", coll)


def forest_court(M, lib, coll, draft):
    r = np.random.default_rng(430)

    def stand(name, key, px, top, dep, pal=None, wide=1.0, base=None):
        p = at2(px, top, dep)
        z = float(court_h(p[0], p[1])) if base is None else base
        return lib.put(name, coll, key, (p[0], p[1], z), p[2] - z, r.uniform(0, 6.28), pal, wide)

    for i, (px, top, dep, key) in enumerate([(108, 112, 46, "coniferA"), (15, 200, 40, "coniferB"), (690, 150, 78, "coniferA"), (1912, 45, 40, "coniferA"),
                                             (2010, 160, 34, "coniferB"), (-60, 90, 44, "coniferA"), (60, 330, 60, "coniferB"), (1985, 60, 52, "coniferB")]):
        stand("Conifer_%d" % i, key, px, top, dep)
    keys = ("bareA", "bareB", "bareC")
    # 建物の後ろの裸木（奥ほど小さく密に）
    j = 0
    for lo, hi, t0, t1, dep, n in ((130, 420, 175, 260, 62, 9), (200, 420, 200, 320, 52, 6), (560, 700, 190, 300, 72, 4), (940, 1130, 185, 260, 66, 6),
                                   (1430, 1800, 220, 300, 50, 10), (1500, 1960, 190, 330, 42, 7), (0, 180, 260, 420, 55, 6)):
        for px in np.linspace(lo, hi, n):
            stand("Bare_Back_%02d" % j, keys[j % 3], px + r.uniform(-14, 14), r.uniform(t0, t1), dep + r.uniform(-5, 5), wide=r.uniform(1.0, 1.3))
            j += 1
    # 左の黒い木
    for i, (px, top, dep, w) in enumerate([(178, 120, 31, .8), (120, 230, 33, .85), (40, 200, 28, .9)]):
        stand("Bare_Left_%d" % i, keys[i % 3], px, top, dep, wide=w)
    # 右端の細い枝の茂み
    for i, (px, top, dep) in enumerate([(1935, 520, 14, ), (1985, 560, 13), (1890, 640, 16), (1770, 690, 18), (1960, 640, 11.5), (1840, 760, 13.5)]):
        stand("Thicket_%d" % i, "twig", px, top, dep, wide=1.0)
    # 画面の外の裸木：石畳と壁に枝の影を落とす
    for i, (x, y, H) in enumerate([(4, -23, 11), (-3, -22, 13), (9, -25, 10), (-12, -20, 17), (0, -27, 16), (1, -19, 9), (7, -21, 9)]):
        ob = lib.put("Shadow_Tree_%d" % i, coll, keys[i % 3], (x, y, -1.3), H, r.uniform(0, 6.28), None, 1.35)
        ob.visible_camera = False
    # 左の生け垣
    m = Mesh(seed=431)
    n = 60
    C = np.array([at2(px, 0, 34)[:2] for px in np.linspace(-60, 300, n)])
    C = np.column_stack([C + m.rng.normal(0, .5, C.shape), np.full(n, -.75) + m.rng.normal(0, .12, n)])
    puffs(m, M["leaf_violet"], C, m.rng.uniform(.45, .75, n), 260 if not draft else 90, .11, base=.34, lift=.28)
    m.to_object("Hedge_Left", coll)


def mansion_view(M, lib, draft=False):
    s = scene.new_scene("Mansion_View")
    top = {n: collection("Court_" + n, s) for n in ("Mansion", "Ground", "Forest", "Light")}
    for ob in mansion_objects(M):
        top["Mansion"].objects.link(ob)
    ground_court(M, top["Ground"], draft)
    grass_court(M, top["Ground"], draft)
    forest_court(M, lib, top["Forest"], draft)
    dark_tree(M, top["Forest"])
    L = top["Light"]
    for i, (px, py, d, w, h, mat) in enumerate([(1960, 700, 12, 6.0, 7, "mist_violet"), (1990, 420, 11.5, 5.5, 5, "mist_violet"), (1880, 780, 11, 5, 5, "mist_violet"), (-60, 700, 28, 8, 9, "mist_violet"),
                                                (790, 985, 22.5, 4.5, 3.2, "mist_violet"), (1560, 560, 19, 9, 8, "mist_violet"), (1640, 960, 14, 6, 2.6, "mist_violet"),
                                                (1150, 150, 60, 30, 14, "glow"), (850, 180, 60, 18, 12, "glow")]):
        card(M, L, "Mist_Court_%d" % i, mat, at2(px, py, d), w, h, CAM2)
    s.world = mt.sky_world("Sky_Court", srgb("#8FC4E2"), srgb("#D3E8F1"), (1, 1, 1), srgb("#857CA8"), .34, "cirrus")
    scene.haze(s, srgb("#75708A"), .0075, 26, .60)
    scene.sun(L, "Sun_Court", (-.60, -1, .92), 5.4, (1.0, .90, .72), .7)
    scene.camera(s, L, "Camera_Mansion", CAM2, VD, F2, (2000, 1200), (1000, H2))
    scene.render_settings(s)
    return s
