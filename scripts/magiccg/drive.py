# -*- coding: utf-8 -*-
"""合体版の、門から洋館までの部分：丘の地形・坂道・門と石塀・森・後ろの山。

門・坂道・森の向きは、門のイメージ画像（1296×1856）に合わせた。画像の洋館は、右ななめ前（正面から VIEW 度まわり込んだ所）から
見上げた形なので、門をその方向の丘のふもとに置く。洋館と前庭（house.py, estate.py）は動かさない。
画像は望遠で見たように奥行きがつまっているので、カメラは門から CAM だけ離し、レンズを長くしている。

この部分の座標は門が基準：x=門に向かって右、y=門から洋館の方へ。to_world() で洋館の座標になる。
門のモデル（gate.py）と木（plants.py）は、門の構図（Gate_View）と同じものを使う。
"""

import math

import bpy
import numpy as np

from . import gate, mansion, world
from .kit import Mesh, catmull, unit
from .plants import grass_blades, grow_bare, leaf_quads, puffs, scatter, seed_heads
from .world import smooth

VIEW = 56.0                                               # 洋館の正面から、門のある方向までの角度（右まわり）
FAR = 126.5                                               # 門から、ホールの切妻の正面まで
SIDE = 2.25                                               # 門の真ん中の線から、切妻が左へずれる長さ
CAM, EYE_H = 10.5, 1.65                                   # 門の前のカメラ：門からの距離と目の高さ
F_PX = gate.PX * CAM                                      # 画像の画素で測った焦点距離
H0 = 1222 + (1.5 - EYE_H) * gate.PX                       # 画像の中の地平線
DEEP = CAM / gate.CAM_D                                   # 門の構図に対する、奥行きののび

_a = math.radians(VIEW)
AX, AY = np.array([math.cos(_a), math.sin(_a)]), np.array([-math.sin(_a), math.cos(_a)])           # x・y の向き
GATE = np.array([0, -.35]) - AY * FAR + AX * SIDE          # 門の中心（洋館の座標）

DROP = 20.86                                              # 前庭から門までの高低差
LEVEL = mansion.COURT - .84                               # 前庭の端の高さ
GATE_Z = LEVEL - DROP
RISE = np.array([(-400, 0), (0, 0), (5, .08), (10, .3), (15, .7), (21, 1.35), (29, 2.5), (37, 4.6), (47, 8.2), (57, 12.0), (67, 15.2), (75, 17.5), (81, 19.2), (86, 20.2),
                 (92, DROP), (400, DROP)])                # 門からの距離と、斜面の高さ
TOP = 82.0                                                # ここから先は前庭
WALL = 14.0                                               # 門柱から続く石塀の長さ
OPEN = 0                                                  # 門の扉の開き（度）。画像に合わせて閉めてある
EYE = np.array([0.0, -CAM, GATE_Z + EYE_H])               # 門の前に立つ人の目
SUN = np.array([-.45, -.80, .72])                         # 門と森だけに当てる日の向き。洋館の日差しより、門の正面にまわしてある

PATH = catmull([(0, .05), (0, 8), (0, 17), (.5, 25), (-1, 32), (-8, 38), (-19, 43), (-28, 48.5), (-31, 54), (-26, 58.5), (-13, 59.5), (4, 61),
                (18, 63.5), (24.5, 68), (20, 73), (9, 75), (1.5, 78.5), (-1.8, 86)], 8)
HALF = .86                                                # 坂道の半分の幅
LANE = catmull([(-118, -7), (-70, -11), (-35, -10.6), (-12, -8.9), (12, -8.9), (35, -10.6), (70, -14), (118, -12)], 10)      # 門の前を横切る道
# 画像の画素で、木がこれより上へ出てはいけない高さ（洋館を隠さないため）
LIMIT = np.array([(-1500, 20), (-500, 180), (-100, 300), (200, 300), (300, 345), (400, 395), (450, 430), (560, 452), (640, 458), (700, 445), (760, 385), (800, 325), (850, 270),
                  (900, 220), (980, 170), (1400, 110), (2300, 0)], float)
RIDGE = np.array([(-2400, 900), (-900, 760), (-200, 560), (150, 440), (250, 380), (370, 300), (420, 255), (500, 205), (560, 172), (640, 135), (760, 108), (860, 95), (940, 62),
                  (1040, 42), (1200, 22), (1296, 8), (1500, -20), (1900, 60), (2600, 420), (3400, 800)], float)          # 後ろの山の稜線
PEAK = 420.0                                              # カメラから稜線まで


# ------------------------------------------------------------------ 座標
def to_world(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return GATE[0] + x * AX[0] + y * AY[0], GATE[1] + x * AX[1] + y * AY[1]


def to_local(x, y):
    x, y = np.asarray(x, float) - GATE[0], np.asarray(y, float) - GATE[1]
    return x * AX[0] + y * AX[1], x * AY[0] + y * AY[1]


def at(px, dep, py=None):
    """画像の画素と、カメラからの奥行き → x, y（py を渡すと高さも）"""
    x, y = (px - 648) / F_PX * dep, dep - CAM
    return (x, y) if py is None else (x, y, EYE[2] + (H0 - py) / F_PX * dep)


# ------------------------------------------------------------------ 地形
def near(line, x, y, reach=8.0):
    """道からの距離と、道の始まりからの長さ。reach より遠い所は大きな値"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    P = np.stack([x.ravel(), y.ravel()], 1)
    d, s = np.full(len(P), 1e9), np.zeros(len(P))
    lo, hi = line.min(0) - reach, line.max(0) + reach
    k = np.where(((P > lo) & (P < hi)).all(1))[0]
    Q = P[k]
    t0 = 0.0
    dk, sk = d[k], s[k]
    for a, b in zip(line[:-1], line[1:]):
        L = math.dist(a, b)
        t = np.clip(((Q - a) @ (b - a)) / (L * L), 0, 1)
        e = np.linalg.norm(Q - (a + (b - a) * t[:, None]), axis=1)
        q = e < dk
        dk[q], sk[q] = e[q], t0 + t[q] * L
        t0 += L
    d[k], s[k] = dk, sk
    return d.reshape(x.shape), s.reshape(x.shape)


_ry = np.arange(-60, 160, .5)
_k = np.hanning(17)
_rz = np.convolve(np.pad(np.interp(_ry, RISE[:, 0], RISE[:, 1]), 8, mode="edge"), _k / _k.sum(), "valid")


OUTSIDE = None                                            # 町のシーンでは、丘の外側の地形をつなぐ関数を入れる（townmap.outside）
ROADS = []                                                # 町のシーンで足す道： (点の列, 半分の幅)。木をよける


def wild(x, y, outside=True):
    """道をならす前の地形。洋館のまわりは平らで、門の方へ丘を下る。洋館の奥・左右・門の向こうの遠くは高くなる"""
    X, Y = to_world(x, y)
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = mansion.COURT + .04 * np.sin(X * .5) * np.cos(Y * .43)
    z = z - np.clip(-9.8 - Y, 0, 14) * .06
    z = z + 3.5 * smooth(24, 62, Y) * smooth(60, 100, y) + 2.6 * smooth(34, 72, np.abs(X)) * smooth(80, 120, y)
    z = z + (np.interp(y, _ry, _rz) - DROP)
    on = smooth(20, 40, y) * (1 - smooth(70, 80, y))
    z = z + (.38 * np.sin(x * .31 + y * .17) + .22 * np.sin(x * .13 - y * .41)) * on
    z = z + 24 * smooth(30, 98, -y) + 7 * smooth(60, 118, np.abs(x)) * (1 - smooth(50, 90, y))
    return OUTSIDE(x, y, z) if OUTSIDE and outside else z


def profile():
    """坂道の高さ：道に沿った地形と、一定の勾配との間をとる（急な所は切り通しになる）"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PATH, axis=0), axis=1))]
    t = np.arange(0, s[-1], .5)
    p = np.stack([np.interp(t, s, PATH[:, i]) for i in (0, 1)], 1)
    z = wild(p[:, 0], p[:, 1])
    k = np.hanning(43)
    z = np.convolve(np.pad(z, 21, mode="edge"), k / k.sum(), "valid")
    z[t < 9] = np.minimum(z[t < 9], GATE_Z + .035 * t[t < 9])
    z[0] = GATE_Z
    z = np.maximum.accumulate(z)
    a, b = np.searchsorted(t, 24), np.searchsorted(t, t[-1] - 9)      # 林に入ってから前庭に着くまでを、ほぼ一定の勾配にする
    u = np.clip((t - t[a]) / (t[b] - t[a]), 0, 1)
    even = z[a] + (z[b] - z[a]) * (.8 * u + .2 * u * u * (3 - 2 * u))
    w = .85 * smooth(24, 36, t) * (1 - smooth(t[-1] - 16, t[-1] - 7, t))
    z = np.convolve(np.pad(z * (1 - w) + even * w, 10, mode="edge"), np.hanning(21) / np.hanning(21).sum(), "valid")
    z[0] = GATE_Z
    return t, p, np.maximum.accumulate(z)


PS, PP, PZ = profile()


def ground(x, y):
    """仕上がりの地面の高さ（門の座標）"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    z = wild(x, y)
    if np.min(y) > TOP + 8:
        return z
    d, s = near(PATH, x, y)
    w = (1 - smooth(1.5, 5.5, d)) * (1 - smooth(TOP - 1, TOP + 4, y))
    z = z * (1 - w) + np.interp(s, PS, PZ) * w
    g = np.hypot(np.maximum(np.abs(x) - WALL - 2, 0), np.maximum(np.abs(y) - 2.2, 0))       # 門と塀の足元は水平
    w = 1 - smooth(0, 3.5, g)
    z = z * (1 - w) + (GATE_Z - .02) * w
    g = np.hypot(np.maximum(np.abs(x) - 5.4, 0), np.maximum(np.abs(y + 3.6) - 4.1, 0))      # 門の前の石畳の下
    w = 1 - smooth(0, 1.2, g)
    return z * (1 - w) + (GATE_Z - .06) * w


def height(X, Y):
    """仕上がりの地面の高さ（洋館の座標）"""
    return ground(*to_local(X, Y))


def blocked(x, y, pad=0.0):
    """草や木を植えてはいけない所（道・門の前の石畳・石塀）"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d, e = near(PATH, x, y)[0], near(LANE, x, y)[0]
    yard = (np.abs(x) < 5.3 + pad) & (y > -7.7 - pad) & (y < .5)
    wall = (np.abs(x) < WALL + 2.2 + pad) & (np.abs(y - .15) < .55 + pad)
    eye = (np.abs(x) < 2.2 + pad) & (y > -CAM - 2.5 - pad) & (y < 0)
    town = np.zeros(np.shape(d), bool)
    for line, half in ROADS:
        town |= near(line, x, y)[0] < half + pad
    return (d < HALF + .03 + pad) | (e < 1.9 + pad) | yard | wall | eye | town


def sight(x, y, z, R=2.0):
    """門の前から洋館が見えるための、木の高さの上限"""
    d = np.maximum(np.asarray(y, float) + CAM, 1.0)
    px, R = 648 + F_PX * np.asarray(x, float) / d, F_PX * R / d
    lim = np.maximum.reduce([np.interp(px + k * R, LIMIT[:, 0], LIMIT[:, 1]) for k in (-1, 0, 1)])
    return EYE[2] + (H0 - lim) / F_PX * d - z


# ------------------------------------------------------------------ 道
def strip(m, mat, line, zs, half, r):
    """土の道。両端は地面の下へもぐらせて、ふちを隠す"""
    off = np.array([-1.22, -1.0, -.62, -.2, .2, .62, 1.0, 1.22]) * half
    dz = np.array([-.16, .0, .035, .03, .03, .035, .0, -.16])
    tone = np.array([.86, .92, .96, .88, .96, .92, .86])
    t = np.gradient(line, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    wob = 1 + .10 * np.sin(np.arange(len(line)) * .37) + r.normal(0, .03, len(line))
    P = line[:, None, :] + n[:, None, :] * (off[None, :] * wob[:, None])[..., None]
    Z = np.asarray(zs)[:, None] + dz[None, :] + r.normal(0, .008, P.shape[:2])
    c = np.clip(np.repeat(tone[None, :], len(line) - 1, 0) + r.normal(0, .05, (len(line) - 1, 7)), 0, 1).ravel()
    m.grid(np.concatenate([P, Z[..., None]], -1), mat, np.stack([c, c, c], 1))


def road(M, coll):
    m = Mesh(seed=700)
    strip(m, M["soil"], PP, PZ - .07 * (1 - smooth(.1, .7, PS)), HALF, m.rng)      # 始まりは石畳の下へもぐらせる
    m.to_object("Drive_Path", coll)
    m = Mesh(seed=701)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(LANE, axis=0), axis=1))]
    t = np.arange(0, s[-1], .8)
    p = np.stack([np.interp(t, s, LANE[:, i]) for i in (0, 1)], 1)
    z = ground(p[:, 0], p[:, 1])
    k = np.hanning(9)
    strip(m, M["soil"], p, np.convolve(np.pad(z, 4, mode="edge"), k / k.sum(), "valid"), 2.0, m.rng)
    m.to_object("Drive_Lane", coll)


# ------------------------------------------------------------------ 門
def wall_back(M, coll, side):
    """石塀の裏（洋館側）の石積みと蔦、端の柱。道を下りるときに見える"""
    m = Mesh(seed=710 + side)
    r = m.rng
    x0 = side * (gate.PILLAR_X + gate.PILLAR_H2 - .01)
    z = 0.0
    while z < 1.98:
        x = -r.uniform(0, .2)
        while x < WALL:
            w = r.uniform(.24, .34)
            a, b = max(x, 0), min(x + w, WALL)
            if b - a > .03:
                xa, xb = sorted((x0 + side * (a + .003), x0 + side * (b - .003)))
                m.box((xa, .30, z + .003), (xb, .345 + r.uniform(-.005, .005), min(z + .105, 2.0) - .003), M["wall_dark"], m.jitter(.2, .05), bevel=.004)
            x += w
        z += .105
    xe = x0 + side * (WALL + .22)
    m.box((xe - .27, -.10, -.3), (xe + .27, .44, 2.16), M["stone"], .85, bevel=.012)
    m.box((xe - .34, -.17, 2.16), (xe + .34, .51, 2.26), M["stone"], .7, bevel=.012)
    m.to_object("Wall_Back_" + "LR"[side > 0], coll)
    m = Mesh(seed=712 + side)
    r = m.rng
    for x in np.arange(.1, WALL, .16):
        if math.sin(x * 1.1 + side) + r.normal(0, .4) < -.2:
            continue
        zz = np.arange(2.06 + r.uniform(0, .1), max(.05, r.normal(.9, .5)), -.1)
        if len(zz) < 3:
            continue
        xx = x0 + side * (x + np.cumsum(r.normal(0, .02, len(zz))))
        gate.ivy_strand(m, M, np.stack([xx, np.full(len(zz), .39), zz], 1), (0, 1, 0), dens=13, stem=x < 3, size=(.07, .12), lift=.03)
    m.to_object("Wall_Back_Ivy_" + "LR"[side > 0], coll)


def gateway(M, coll):
    """門柱・外灯・鉄の扉・蔦・石塀・石畳と、手前の葉。門の構図と同じものを、丘のふもとへ移す"""
    root = bpy.data.objects.new("Gate_Root", None)
    root.empty_display_size = .5
    coll.objects.link(root)
    for s in (-1, 1):
        p = gate.pillar(M, coll, s)
        gate.lamp(M, coll, p, s)
        gate.door(M, coll, p, s).rotation_euler.z = math.radians(-s * OPEN)
        gate.ivy_pillar(M, coll, p, s)
        gate.side_wall(M, coll, s, WALL)
        wall_back(M, coll, s)
    gate.pavement(M, coll)
    # 画面の手前の葉と右の紅葉の枝。画像の同じ画素に来るように、カメラが下がったぶん奥へ置いて大きさを直す
    for ob, dep, new in ((gate.foreground_leaves(M, coll), 3.1, CAM - 1.2), (world.autumn_branch(M, coll) or bpy.data.objects["Autumn_Branch"], 8.4, CAM + 2.2)):
        k = new / dep * (gate.PX * gate.CAM_D) / F_PX
        ob.scale = (k, 1, k)
        ob.location = (0, (new - CAM) - (dep - gate.CAM_D), EYE_H - (1222 - H0) / F_PX * new - 1.5 * k)
        ob.visible_shadow = True
    m = Mesh(seed=716)                                     # 紅葉の枝が生えている木
    r = m.rng
    o = np.array(bpy.data.objects["Autumn_Branch"].location)
    base = np.array([3.35, 2.75, -.1])
    fork = base + (-.05, -.15, 2.0)
    c = catmull([base, base + (.05, -.05, 1.0), fork], 6)
    m.tube(c, np.linspace(.075, .05, len(c)), M["bark"], 8, caps=False)
    for px, py in ((1420, 700), (1400, 560), (1420, 760), (1390, 450), (1420, 620)):
        e = gate.screen_point(px, py, 8.4) * (bpy.data.objects["Autumn_Branch"].scale) + o
        c = catmull([fork, (fork + e) / 2 + (r.normal(0, .06), r.normal(0, .06), .08), e], 6)
        m.tube(c, np.linspace(.035, .016, len(c)), M["bark"], 6, caps=False)
    for _ in range(9):
        a = r.uniform(-1.2, 1.9)
        grow_bare(m, M["bark"], fork + (0, 0, r.uniform(-.2, .3)), (math.cos(a), math.sin(a), r.uniform(.6, 1.6)), r.uniform(.8, 1.7), .022, 2, .05, .15)
    m.to_object("Autumn_Tree", coll)
    for ob in coll.objects:
        if ob is not root and ob.parent is None:
            ob.parent = root
    root.location = (0, 0, GATE_Z)


# ------------------------------------------------------------------ 森
class Planter:
    """重なりと道をよけながら、植える場所を決める"""

    def __init__(self, seed):
        self.r, self.xy = np.random.default_rng(seed), np.zeros((0, 2))

    def spots(self, n, x, y, gap, pad, tries=14):
        out = []
        c = np.stack([self.r.uniform(*x, n * tries), self.r.uniform(*y, n * tries)], 1)
        c = c[~blocked(c[:, 0], c[:, 1], pad)]
        for p in c:
            if len(out) >= n:
                break
            if len(self.xy) and np.min(((self.xy - p) ** 2).sum(1)) < gap * gap:
                continue
            out.append(p)
            self.xy = np.vstack([self.xy, p])
        return np.array(out).reshape(-1, 2)


def plant(name, coll, group, P, I, H, rot, wide=1.0, land=None):
    c, h = group
    P, I, H = np.asarray(P, float), np.asarray(I, int), np.asarray(H, float)
    z = (land or ground)(P[:, 0], P[:, 1]) - .06
    k = H / h[I]
    scatter(name, coll, c, np.stack([P[:, 0], P[:, 1], z], 1), I, rot, np.stack([k * wide, k * wide, k], 1))


def room(x, y):
    """道に枝葉が張り出さない、木の高さの上限"""
    return np.maximum(near(PATH, x, y, 9.0)[0] - HALF - .15, 0) / .36


def forest(M, lib, coll, draft):
    q = Planter(720)
    r = q.r

    def one(name, key, px, top, dep, rot, pal=None, wide=1.0):
        """画像の横位置 px・梢の高さ top・門の構図での奥行き dep から植える"""
        x, y, z = at(px, dep * DEEP, top)
        g = float(ground(x, y))
        if z - g > room(x, y) * 1.25:
            print("道に張り出すので植えない木：", name, "高さ %.1f 上限 %.1f" % (z - g, room(x, y)))
            return
        lib.put(name, coll, key, (x, y, g - .1), max(z - g, 1.5), rot, pal, wide)
        q.xy = np.vstack([q.xy, (x, y)])

    # ---- 左右の大きな木。画像の、左の黄緑の木と、右の明るい黄色の木 ----
    one("Drive_Hero_L", "heroL", 175, 262, 18.8, .4, "gold")
    one("Drive_Hero_R", "heroR", 1125, 128, 18.2, -.3, None, .98)
    one("Drive_Hero_R2", "heroL", 1390, 130, 21.1, 2.4, "gold", 1.05)
    one("Drive_Hero_L2", "heroR", -40, 330, 21.4, 1.9, "olive", .95)
    one("Drive_Hero_L3", "heroR", -520, 240, 19.6, .9)
    one("Drive_Hero_L4", "heroL", -930, 190, 22.5, 2.2, "olive")
    one("Drive_Hero_R3", "heroR", 1800, 150, 19.8, 1.2, "olive")
    one("Drive_Hero_R4", "heroL", 2200, 120, 22.0, 3.0)
    # ---- 丘の上の紅葉。塔の右、煙突の左、切妻の下 ----
    for j, (px, top, dep, pal, key) in enumerate([(905, 215, 47.6, "orange", "smallA"), (980, 180, 49.6, "rust", "smallB"), (870, 300, 41.6, "rust", "smallB"), (850, 345, 41.6, "orange", "smallA"),
                                                  (610, 462, 42.6, "orange", "smallA"), (545, 455, 41.0, "gold", "smallB"), (405, 385, 50.6, "rust", "smallB"), (770, 392, 41.6, "rust", "smallA"),
                                                  (700, 455, 40.6, "rust", "smallB"), (1060, 150, 49.4, "orange", "smallA")]):
        one("Drive_Autumn_%d" % j, key, px, top, dep, r.uniform(0, 6), pal, .95)
    for j, (px, top, dep) in enumerate([(455, 365, 46.6), (620, 418, 41.2), (655, 420, 41.0), (800, 310, 41.4), (835, 275, 47.6), (395, 345, 48.6)]):
        one("Drive_Twig_%d" % j, "twig", px, top, dep, r.uniform(0, 6))
    # ---- 斜面をうめる木。奥行きはカメラからの距離。下のほうほど暗い緑 ----
    for j, (key, pal, px, top, dep) in enumerate([
            ("broadA", "olive", 520, 500, 64), ("smallA", "olive", 590, 505, 62), ("broadC", "green", 680, 515, 63), ("smallB", "orange", 745, 480, 65), ("broadA", "deep", 560, 590, 56),
            ("broadB", "olive", 640, 610, 55), ("broadC", "green", 725, 590, 57), ("smallA", "rust", 705, 560, 60), ("broadB", "deep", 800, 560, 58), ("broadA", "olive", 465, 560, 60),
            ("broadB", "deep", 600, 700, 50), ("broadA", "deep", 690, 715, 49), ("broadC", "deep", 525, 690, 51), ("broadB", "deep", 785, 690, 50), ("broadC", "olive", 430, 660, 53),
            ("broadB", "deep", 560, 650, 53), ("broadA", "green", 640, 660, 52.5), ("broadC", "deep", 700, 645, 54), ("broadB", "deep", 748, 640, 53), ("broadA", "olive", 500, 620, 57),
            ("broadB", "deep", 545, 790, 46.5), ("broadA", "deep", 712, 800, 46), ("broadC", "green", 780, 800, 44), ("broadB", "deep", 835, 760, 45), ("broadA", "deep", 640, 770, 47.5),
            ("smallA", "rust", 418, 328, 84), ("smallB", "olive", 475, 408, 82), ("smallA", "gold", 530, 436, 80), ("smallB", "rust", 580, 442, 83), ("smallA", "orange", 630, 446, 80),
            ("smallB", "olive", 680, 440, 82), ("smallA", "orange", 730, 418, 81), ("smallB", "rust", 780, 372, 82), ("smallA", "orange", 838, 330, 82), ("smallB", "rust", 892, 225, 82),
            ("smallA", "orange", 928, 88, 80), ("broadA", "ochre", 958, 105, 77), ("smallB", "rust", 1010, 84, 80), ("broadC", "gold", 1070, 70, 76),
            ("broadA", "ochre", 60, 120, 80.5), ("bareB", None, 130, 60, 80), ("smallA", "rust", -10, 70, 81), ("smallB", "orange", 215, 190, 74), ("smallA", "rust", 300, 290, 78)]):
        one("Drive_Fill_%02d" % j, key, px, top, dep / DEEP, r.uniform(0, 6), pal, 1.1)
    # ---- 道の両わきと斜面の林 ----
    woods = lib.group("Drive_Woods_Set", [("broadA", "olive"), ("broadB", "deep"), ("broadC", "green"), ("broadA", "deep"), ("broadB", "orange"), ("broadC", "gold"),
                                          ("coniferA", None), ("bareB", None), ("broadA", "ochre")])
    old = [(-2.6, 17), (-1.9, 20.5), (2.3, 17.5), (2.9, 20), (-4.6, 19), (-3.4, 23), (1.9, 23), (4.4, 23), (-6.4, 21.5), (.3, 26), (-1.6, 27), (3.0, 27.5), (5.8, 20), (7.2, 25),
           (-8.5, 25), (-5.4, 27.5), (1.4, 30), (-2.8, 31), (4.6, 31.5), (-6.8, 32), (6.8, 30.5), (-10.5, 21), (9.5, 21), (-11.5, 29), (10.5, 29)]      # 門の構図の林
    c = np.array([(x, (y + gate.CAM_D) * DEEP - CAM) for x, y in old])
    c = c[~blocked(c[:, 0], c[:, 1], .9)]
    q.xy = np.vstack([q.xy, c])
    p = np.vstack([c, q.spots(70, (-26, 26), (24, 74), 2.9, 1.2), q.spots(170, (-66, 66), (3, 79), 3.9, 1.8)])
    px = 648 + F_PX * p[:, 0] / (p[:, 1] + CAM)
    p = p[(p[:, 1] > 25) | (px < -150) | (px > 1450)]      # 門のすぐ奥は、左右の大きな木が見えるように空ける
    z = ground(p[:, 0], p[:, 1])
    H = np.minimum(np.minimum(sight(p[:, 0], p[:, 1], z, 1.6), 11.5) * r.uniform(.82, 1.0, len(p)), room(p[:, 0], p[:, 1]))
    px, R = 648 + F_PX * p[:, 0] / (p[:, 1] + CAM), F_PX * .36 * H / (p[:, 1] + CAM)
    k = (H > 3.2) & ~((p[:, 1] < 44) & (px + R > 470) & (px - R < 800))      # 画像の真ん中は、奥の斜面が見えるように空ける
    pale = p[:, 1] > 52                                    # 上のほうは黄土色や紅葉、下は濃い緑
    I = np.where(pale, r.choice(9, len(p), p=(.16, .04, .06, .05, .18, .18, .08, .07, .18)), r.choice(9, len(p), p=(.24, .20, .18, .14, .06, .10, .03, .02, .03)))
    wide = np.where(H < 6, 1.2, 1.0)
    plant("Drive_Woods", coll, woods, p[k], I[k], H[k], r.uniform(0, 6.28, k.sum()), wide[k])
    # ---- 斜面の低い木と紅葉 ----
    small = lib.group("Drive_Slope_Set", [("smallA", "olive"), ("smallB", "gold"), ("smallA", "green"), ("smallB", "orange"), ("smallA", "rust"), ("smallB", "olive"), ("twig", None)])
    p = np.vstack([q.spots(330, (-24, 24), (28, 81), 1.45, .75), q.spots(260, (-56, 56), (4, 80), 1.9, .75)])
    z = ground(p[:, 0], p[:, 1])
    H = np.minimum(sight(p[:, 0], p[:, 1], z, .9) * r.uniform(.84, 1.0, len(p)), r.uniform(2.2, 4.9, len(p)))
    H = np.minimum(H, room(p[:, 0], p[:, 1]))
    k = H > .7
    I = np.where(p[:, 1] < 30, r.choice((0, 1, 2, 5), len(p)), r.choice(7, len(p), p=(.24, .16, .14, .16, .12, .13, .05)))       # 紅葉は坂の上のほうだけ
    plant("Drive_Slope", coll, small, p[k], I[k], H[k], r.uniform(0, 6.28, k.sum()), 1.12)
    # ---- 林の奥に並ぶ細い幹 ----
    m = Mesh(seed=721)
    g = m.rng
    for px in g.uniform(230, 1010, 18):
        x, y = at(px, g.uniform(23.6, 33.6) * DEEP)
        if blocked(x, y, .2):
            continue
        z = float(ground(x, y))
        top = EYE[2] + (H0 - g.uniform(790, 900)) / F_PX * (y + CAM)       # 梢は木の葉の中に隠れる高さまで
        H, rad = max(top - z, 1.2), g.uniform(.04, .09)
        lean = g.normal(0, .25, 2)
        c = catmull([(x, y, z - .2), (x + lean[0] * .3 + g.normal(0, .06), y, z + H * .35), (x + lean[0], y + lean[1], z + H)], 6)
        m.tube(c, np.linspace(rad, rad * .25, len(c)), M["bark_blue"], 7, tint=m.jitter(.25), caps=False)
        for _ in range(g.integers(2, 6)):
            a = g.uniform(0, 6.28)
            grow_bare(m, M["bark_blue"], c[int(g.integers(4, len(c)))], (math.cos(a), math.sin(a), .35), g.uniform(.5, 1.3), rad * .3, 1, .05, .15)
    m.to_object("Drive_Trunks", coll)
    # ---- 門の前の道の、向かい側の林と塀の外 ----
    p = np.vstack([q.spots(110, (-84, 84), (-36, -15.5), 4.2, 1.5), q.spots(14, (-46, -19), (-7, 1), 3.6, .8), q.spots(14, (19, 46), (-7, 1), 3.6, .8)])
    H = r.uniform(8, 13, len(p))
    plant("Drive_Woods_South", coll, woods, p, r.choice(9, len(p), p=(.2, .12, .15, .12, .1, .13, .12, .06, 0)), H, r.uniform(0, 6.28, len(p)))
    # ---- 門の向こうの遠い丘と、斜面の左右の遠く ----
    far = lib.group("Drive_Far_Set", [("farA", "ochre"), ("farB", "gold"), ("farA", "violet"), ("farB", "ochre"), ("farC", "olive"), ("farA", "orange"), ("farC", "conifer")])
    n = 480 if draft else 1000
    p = np.stack([r.uniform(-150, 150, n), r.uniform(-124, -36, n)], 1)
    e = np.stack([r.choice((-1, 1), n // 3) * r.uniform(68, 130, n // 3), r.uniform(-36, 62, n // 3)], 1)
    p = np.vstack([p[~blocked(p[:, 0], p[:, 1], 2.5)], e[~blocked(e[:, 0], e[:, 1], 2.5)]])
    plant("Drive_Far", coll, far, p, r.integers(0, 7, len(p)), r.uniform(7, 11.5, len(p)), r.uniform(0, 6.28, len(p)), 1.1)
    # ---- 洋館の後ろの山 ----
    n = 2400 if draft else 5200
    dep = 235 + (PEAK - 240) * r.random(n) ** .8
    x = (r.uniform(-900, 2700, n) - 648) / F_PX * dep
    e = n // 22                                            # 稜線に立つ針葉樹
    dep[:e] = r.uniform(PEAK - 14, PEAK - 3, e)
    x[:e] = (r.uniform(-900, 2700, e) - 648) / F_PX * dep[:e]
    y = dep - CAM
    v = np.sin(x * .13 + 1.3) + np.sin(y * .09 + x * .05) + r.normal(0, .5, n)       # 色は斜面のまとまりごとに変える（紫がかった谷と、黄土色の尾根）
    I = np.where(v > 1.75, 2, np.where(v < -1.7, 6, r.choice([0, 1, 0, 3, 3, 4, 5, 5], n)))
    I[:e] = r.choice([4, 4, 6, 0], e)
    plant("Drive_Mountain_Trees", coll, far, np.stack([x, y], 1), I, r.uniform(6, 10.5, n), r.uniform(0, 6.28, n), 1.0, mountain)


def mountain(x, y):
    """後ろの山の高さ。稜線が画像の位置に来るようにする"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dep = y + CAM
    px = 648 + F_PX * x / np.maximum(dep, 1)
    top = EYE[2] + (H0 - np.interp(px, RIDGE[:, 0], RIDGE[:, 1])) / F_PX * PEAK - 7.0
    m = smooth(215, PEAK - 6, dep)
    return (LEVEL + 1.0) * (1 - m) + np.maximum(top, LEVEL + 1.0) * m


def mountain_ground(M, coll):
    m = Mesh(seed=705)
    X, Y = np.meshgrid(np.linspace(-1, 1, 110), np.linspace(200, PEAK + 20, 46))
    X = X * 330
    m.grid(np.stack([X, Y, mountain(X, Y) - .4], -1), M["hill"])
    m.to_object("Drive_Mountain", coll)


def mist(M, coll):
    """林の奥の、青くかすんだ空気。道が左へ曲がった先に置き、道は横切らせない"""
    for i, (px, py, dep, w, h) in enumerate([(768, 905, 43.6, 4.0, 4.2), (780, 650, 47, 5.4, 8.2), (772, 965, 45, 4.4, 2.8), (735, 860, 48, 6.0, 5.0)]):
        world.card(M, coll, "Drive_Mist_%d" % i, "mist_blue", at(px, dep, py), w, h)


def canopy(M, coll):
    """道に木漏れ日を落とす枝葉。影だけを使い、カメラには写さない"""
    m = Mesh(seed=722)
    r = m.rng
    n = 200
    p = np.stack([r.normal(0, 1.5, n), 4.5 + 27 * r.random(n) ** .9], 1)       # 影を落とす場所
    h = r.uniform(6.0, 8.5, n)
    C = np.column_stack([p, ground(p[:, 0], p[:, 1])]) + SUN / SUN[2] * h[:, None]
    puffs(m, M["leaf_olive"], C, r.uniform(.25, .62, n), 42, .20, squash=.45)
    ob = m.to_object("Drive_Canopy", coll)
    ob.visible_camera = False


def undergrowth(M, lib, coll, land, draft):
    """道ばたの低木と草、落ち葉。草と落ち葉は、地面と同じ明るさになるように land（門のコレクション）へ入れる"""
    k = .35 if draft else 1.0
    r = np.random.default_rng(730)

    def beside(n, spread, start=1.05, upto=1.0):
        """道に沿ってばらまく点と、門からの割合"""
        i = r.integers(4, int((len(PP) - 26) * upto), n)
        t = np.gradient(PP, axis=0)[i]
        t /= np.linalg.norm(t, axis=1)[:, None]
        d = r.choice((-1, 1), n) * (start + np.abs(r.normal(0, spread, n)))
        p = PP[i] + np.stack([t[:, 1], -t[:, 0]], 1) * d[:, None] + r.normal(0, .2, (n, 2))
        q = ~blocked(p[:, 0], p[:, 1], -.12)
        return p[q], (i / len(PP))[q]

    shrubs = lib.group("Drive_Shrub_Set", [(a, p) for p in ("deep", "green", "bush") for a in ("shrubA", "shrubB")])
    p, s = beside(int(760 * max(k, .6)), 2.0, 1.45, .93)
    w = np.stack([r.uniform(-44, 44, 1100), r.uniform(2, 74, 1100)], 1)
    w = w[~blocked(w[:, 0], w[:, 1], .6)][:int(900 * max(k, .6))]
    o = np.stack([r.choice((-1, 1), 90) * r.uniform(6.2, 40, 90), r.uniform(-6.6, -.9, 90)], 1)           # 塀の外の足元
    o = o[~blocked(o[:, 0], o[:, 1], .25)]
    f = np.stack([r.choice((-1, 1), 150) * r.uniform(1.75, 6.5, 150), r.uniform(1.6, 17, 150)], 1)         # 門のすぐ奥の、明るい緑の茂み
    p, s = np.vstack([p, w, o, f]), np.r_[s, np.clip(w[:, 1] / 80, 0, 1), np.zeros(len(o) + len(f))]
    d = near(PATH, p[:, 0], p[:, 1])[0]
    H = r.uniform(.5, 1.2, len(p)) * np.clip(.55 + (d - 1.2) * .35, .45, 1.25)
    H[-len(f):] = r.uniform(.6, 1.0, len(f)) * np.clip(.7 + (d[-len(f):] - 1.6) * .3, .7, 1.4)
    H = np.minimum(H, np.maximum(sight(p[:, 0], p[:, 1], ground(p[:, 0], p[:, 1]), .5), .3))
    k_ = (p[:, 1] < 70) | (r.random(len(p)) < .30)          # 坂の上は草地にして、茂みはまばらに
    p, H = p[k_], np.where(p[:, 1] > 70, np.minimum(H, .55), H)[k_]
    tone = np.sin(p[:, 0] * .55 + 1) + np.sin(p[:, 1] * .4) + r.normal(0, .5, len(p)) + 1.1 * (1 - smooth(9, 20, p[:, 1]))
    plant("Drive_Shrubs", coll, shrubs, p, np.where(tone > .7, 4, np.where(tone > -.5, 2, 0)) + r.integers(0, 2, len(p)), H, r.uniform(0, 6.28, len(p)), 1.15)

    m = Mesh(seed=731)                                     # 道ばたの草。門の近くは緑、坂の上へ行くほど前庭と同じ枯れ草
    r2 = m.rng
    p, s = beside(int(62000 * k), .95, HALF - .18, 1.0)
    P = np.column_stack([p, ground(p[:, 0], p[:, 1]) - .02])
    dry = r2.random(len(p)) < smooth(.35, .85, s)
    lit = r2.random(len(p)) < .45
    for q, mat, h, tone in ((~dry & lit, "leaf_bush", (.08, .26), (.35, 1.0)), (~dry & ~lit, "leaf_green", (.08, .28), (.15, .85)), (dry & lit, "leaf_dry", (.14, .42), (.3, 1.0)),
                            (dry & ~lit, "leaf_olive", (.12, .36), (.3, 1.0))):
        grass_blades(m, M[mat], P[q], r2.uniform(*h, q.sum()), .011, .6, tone, seg=2)
    n = int(16000 * k)                                     # 道のふちを隠す短い草
    i = r2.integers(4, len(PP) - 26, n)
    t = np.gradient(PP, axis=0)[i]
    t /= np.linalg.norm(t, axis=1)[:, None]
    p = PP[i] + np.stack([t[:, 1], -t[:, 0]], 1) * (r2.choice((-1, 1), n) * r2.normal(HALF + .03, .09, n))[:, None] + t * r2.uniform(-.25, .25, n)[:, None]
    P = np.column_stack([p, ground(p[:, 0], p[:, 1]) - .01])
    dry = r2.random(n) < smooth(.35, .85, i / len(PP))
    grass_blades(m, M["leaf_green"], P[~dry], r2.uniform(.05, .15, (~dry).sum()), .010, .8, (.25, .95), seg=2)
    grass_blades(m, M["leaf_dry"], P[dry], r2.uniform(.07, .20, dry.sum()), .010, .8, (.3, 1.0), seg=2)
    m.to_object("Drive_Path_Grass", land)
    m = Mesh(seed=732)                                     # 斜面の草
    r2 = m.rng
    n = int(170000 * k)
    x, y = r2.normal(-2, 20, n), r2.uniform(1, 88, n)
    q = ~blocked(x, y, .1)
    x, y = x[q], y[q]
    P = np.stack([x, y, ground(x, y) - .02], 1)
    pat = np.sin(x * .9 + 2) * np.sin(y * .8) + r2.normal(0, .5, len(x))
    h = r2.uniform(.16, .50, len(x)) * (1 + .35 * np.clip(pat, -1.2, 1))
    g = r2.random(len(x)) < np.where(y > 62, .30, .55)
    grass_blades(m, M["leaf_dry"], P[~g], h[~g], .014, .45, (.15, 1.0), seg=2)
    grass_blades(m, M["leaf_olive"], P[g], h[g], .014, .45, (.25, .95), seg=2)
    i = r2.choice(np.where(~g & (h > .4))[0], int(260 * k), replace=False)
    seed_heads(m, M["leaf_dry"], P[i], h[i] * 1.4)
    m.to_object("Drive_Slope_Grass", land)
    m = Mesh(seed=733)                                     # 落ち葉：道の上と林の下
    r2 = m.rng
    n = int(5200 * k)
    i = (r2.random(n) ** 1.25 * (len(PP) - 30)).astype(int) + 2
    t = np.gradient(PP, axis=0)[i]
    t /= np.linalg.norm(t, axis=1)[:, None]
    d = r2.choice((-1, 1), n) * (HALF + .08 - np.abs(r2.normal(0, .42, n)))
    p = PP[i] + np.stack([t[:, 1], -t[:, 0]], 1) * d[:, None]
    P = np.column_stack([p, PZ[i] + .055])
    leaf_quads(m, M["leaf_rust"], P, unit(np.array([0, 0, 1.]) + r2.normal(0, .25, (n, 3))), r2.uniform(.03, .065, n), r2.uniform(.2, .9, n))
    n = int(26000 * k)
    p = np.stack([r2.uniform(-34, 32, n), r2.uniform(1, 70, n)], 1)
    p = p[~blocked(p[:, 0], p[:, 1])]
    P = np.column_stack([p, ground(p[:, 0], p[:, 1]) + .03])
    leaf_quads(m, M["leaf_rust"], P, unit(np.array([0, 0, 1.]) + r2.normal(0, .35, (len(p), 3))), r2.uniform(.04, .08, len(p)), r2.uniform(.1, .8, len(p)))
    m.to_object("Drive_Leaves", land)


def build(M, lib, coll_gate, coll_wood, draft=False):
    gateway(M, coll_gate)                                  # 門の部品だけを Gate_Root にまとめるので、道より先に作る
    road(M, coll_gate)
    forest(M, lib, coll_wood, draft)
    mountain_ground(M, coll_wood)
    mist(M, coll_wood)
    canopy(M, coll_wood)
    undergrowth(M, lib, coll_wood, coll_gate, draft)
    root = bpy.data.objects.new("Drive_Root", None)        # 門の座標で作った物を、まとめて洋館の座標へ置く
    root.location, root.rotation_euler = (*GATE, 0), (0, 0, _a)
    coll_gate.objects.link(root)
    for c in (coll_gate, coll_wood):
        for ob in c.objects:
            if ob is not root and ob.parent is None:
                ob.parent = root
    slope = np.abs(np.gradient(PZ, PS)).max()
    print("門から前庭まで：道のり %.0f m、高低差 %.1f m、いちばん急な所で %.0f%%" % (PS[-1], PZ[-1] - PZ[0], slope * 100))
