# -*- coding: utf-8 -*-
"""三咲市の地図データ：道・施設の位置、地形の高さ、街区の割りつけ。

位置は地図の画像（2000×1417）の画素で書き、px() で長さに直す。縮尺は地図のとおり 208.5 px = 1 km。
座標は門が原点、x=東、y=北、単位は m。z は洋館のシーンと同じ高さ（前庭が -1.3、門が -23）。
洋館から門までは今までの模型（drive.py）をそのまま使い、その外側の地形へなめらかにつなぐ。

街区は、大きな四角を主な道の線で切り分け、残りを細い道で割って作る（どの街区も凸多角形になる）。
地図にない細い道・高さ・建物の並びは、すべて推定。
"""

import math

import numpy as np

from . import drive
from .kit import catmull, unit
from .world import smooth

S = 1000 / 208.5                                          # 1画素の長さ（m）
GATE_PX = (467, 542)


def px(x, y=None):
    """地図の画素 → m"""
    p = np.asarray(x if y is None else np.stack([x, y], -1), float)
    return np.stack([(p[..., 0] - GATE_PX[0]) * S, (GATE_PX[1] - p[..., 1]) * S], -1)


PLACES = {k: px(*v) for k, v in {
    "mansion": (358, 300), "gate": GATE_PX, "old_school": (633, 417), "school": (750, 517), "reien": (1083, 350), "park": (984, 684), "hill_park": (358, 817), "church": (250, 833),
    "shops": (875, 875), "slope": (517, 968), "apartment": (633, 1033), "main": (1208, 933), "aquarium": (1375, 817), "station": (1541, 1033), "tsukiji": (1708, 583), "amusement": (1817, 383)}.items()}

# ------------------------------------------------------------------ 主な道： 点（画素）、道の半幅、歩道の幅
MAIN = {
    "R1": ([(435, 710)], 2.9, 0),                         # 白犬塚の坂。上のほうは SLOPE_ROAD でつなぐ
    "R2": ([(435, 710), (633, 818), (875, 875), (1208, 933), (1475, 975), (1541, 985)], 7.6, 3.0),
    "R3": ([(633, 818), (633, 630), (750, 517), (960, 517), (1208, 633), (1541, 745)], 7.0, 2.6),
    "R4": ([(1541, 1096), (1541, 745), (1708, 583), (1817, 435)], 8.0, 3.4),
    "R5": ([(875, 875), (875, 748)], 5.6, 2.0),
    "R5b": ([(1068, 567.5), (1006, 606)], 4.6, 1.4),
    "R6": ([(435, 710), (386, 737)], 4.6, 1.4),
    "R7": ([(250, 833), (250, 1043), (633, 1085), (1208, 1085)], 5.6, 2.0),
}
# 門の前の道の右はし → 坂を下りて、R1・R2・R6 の交差点へ
SLOPE_ROAD = np.vstack([catmull([(112.5, 37.4), (140, 47), (170, 48), (198, 36), (216, 12), (222, -20), (216, -60), (200, -105), (178, -155), (150, -212), (120, -270)], 8), px(435, 710)])
TOP_STRAIGHT = np.array([120., -270.])                    # 坂道のまっすぐな所の上のはし
RAIL = px([(-250, 1141), (2250, 1110)])
RIVER = px([(-400, 1269), (0, 1235), (583, 1185), (1168, 1227), (2000, 1168), (2500, 1132)])
RIVER_W = 34.0                                            # 水面の半幅

# 洋館の座標との関係。地図の「洋館 → 門」の向きを、模型の向きに重ねる
_v = math.atan2(GATE_PX[1] - 300, 358 - GATE_PX[0])       # 門から洋館の方への向き（地図の座標）
TURN = math.radians(drive.VIEW + 90) - _v                 # 地図の座標を洋館の座標へ回す角度
_c, _s = math.sin(_v), -math.cos(_v)


def to_gate(x, y):
    """地図の座標 → 門の座標（u=門に向かって右、v=洋館の方）"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return x * _c + y * _s, -x * _s + y * _c


def from_gate(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return u * _c - v * _s, u * _s + v * _c


# ------------------------------------------------------------------ なめらかな乱数
_T = np.random.default_rng(9).random((256, 256))


def noise(x, y, size, seed=0):
    """大きさ size（m）の、なめらかなむら（-1〜1）"""
    x, y = np.asarray(x, float) / size + seed * 17.3, np.asarray(y, float) / size + seed * 9.1
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    f, g = x - i, y - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)
    a = lambda p, q: _T[(i + p) & 255, (j + q) & 255]
    return 2 * ((a(0, 0) * (1 - f) + a(1, 0) * f) * (1 - g) + (a(0, 1) * (1 - f) + a(1, 1) * f) * g) - 1


def dice(x, y, k=0):
    """場所で決まる乱数（0〜1）。町の一部を直しても、ほかの所の家並みが変わらないようにする"""
    i, j = np.round(np.asarray(x, float) * 10).astype(np.int64), np.round(np.asarray(y, float) * 10).astype(np.int64)
    h = (i * 73856093) ^ (j * 19349663) ^ (int(k) * 83492791 + 12345)
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 668265263) & 0xFFFFFFFF
    return ((h ^ (h >> 15)) & 0xFFFFFF) / float(0x1000000)


def rng_at(c, k=0):
    """場所で決まる乱数の列"""
    return np.random.default_rng([int(round(c[0] * 10)) + 10 ** 6, int(round(c[1] * 10)) + 10 ** 6, k])


def rough(x, y, size, octaves=4, seed=0, keep=.5):
    return sum(noise(x, y, size / 2 ** k, seed + k) * keep ** k for k in range(octaves))


# ------------------------------------------------------------------ 地形
BASE = -70.0                                              # 坂の下の町の高さ


def _bump(x, y, c, rx, ry, p=2.0):
    """なめらかな丘（中心で 1、縁で 0）"""
    q = np.hypot((np.asarray(x, float) - c[0]) / rx, (np.asarray(y, float) - c[1]) / ry)
    return np.clip(1 - q, 0, 1) ** p * (1 + p * np.clip(q, 0, 1))


HILL_PARK = PLACES["hill_park"]
_ba, _bb = np.array([222., -20.]), TOP_STRAIGHT           # 坂道の上のほう。東の側は急に落ちて、町が見わたせる
_bd = unit(_bb - _ba)


def bluff(x, y):
    """坂道の東側で、山のすそを町の高さまで急に下げる割合"""
    x, y = np.asarray(x, float) - _ba[0], np.asarray(y, float) - _ba[1]
    t, w = x * _bd[0] + y * _bd[1], -x * _bd[1] + y * _bd[0]
    return smooth(5, 84, w) * smooth(-210, -40, t) * (1 - smooth(200, 330, t))


def plain(x, y):
    """町の平らな所と、それを囲む丘・山"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = BASE + .0030 * (np.clip(y, -3400, 300) + 800) + .8 * noise(x, y, 420, 1) + .0004 * np.clip(x - 3000, 0, 4000)
    # 北西の山（地図の等高線の楕円）。門のあたりで -23 になる
    q = np.hypot((x - PLACES["mansion"][0]) / (500 * S), (y - PLACES["mansion"][1]) / (400 * S))
    m = np.clip(1 - q, 0, 1)
    z = z + 270 * m ** 1.74 * (1 + .16 * rough(x, y, 520, 4, 3) * smooth(.36, .6, m)) * (1 - .93 * bluff(x, y))
    # 丘の公園と、坂道の住宅地の丘
    z = z + 34 * _bump(x, y, HILL_PARK, 820, 640) + 15 * _bump(x, y, px(462, 985), 330, 420) + 82 * _bump(x, y, px(590, 958), 600, 640)
    # 北と北東の低い山、東のはずれの丘
    n = smooth(350, 1500, y - 420 * smooth(900, 2200, x) + 300 * noise(x, y, 900, 5))
    z = z + n * (42 + 60 * smooth(900, 3200, y) + 34 * rough(x, y, 700, 4, 6)) * smooth(300, 1500, x)
    z = z + smooth(6900, 8600, x) * (45 + 30 * rough(x, y, 800, 4, 7))
    # 西のはずれ
    z = z + smooth(-1900, -3400, x) * (60 + 40 * rough(x, y, 800, 4, 8)) * smooth(-3000, -1200, y)
    # 川の向こうの低い丘
    z = z + smooth(-3900, -6000, y) * (26 + 30 * rough(x, y, 900, 4, 9))
    return z


# 遠くの山： 町の真ん中からの向き（度、東から左まわり）と、稜線の高さ。丘の上から見て、左右に山があって真ん中が空く
CENTER = np.array([2600., -1500.])
FAR_RIDGE = np.array([(-180, 420), (-150, 560), (-125, 610), (-108, 640), (-90, 700), (-74, 780), (-62, 760), (-52, 560), (-44, 250), (-37, 120), (-29, 110), (-22, 280), (-13, 620), (-3, 820), (10, 790),
                      (30, 560), (60, 430), (90, 470), (130, 560), (160, 470), (180, 420)], float)


def far(x, y):
    """町を囲む遠くの山"""
    d = np.hypot(x - CENTER[0], (y - CENTER[1]) * 1.12)
    a = np.degrees(np.arctan2(y - CENTER[1], x - CENTER[0]))
    top = np.interp(a, FAR_RIDGE[:, 0], FAR_RIDGE[:, 1])
    k = smooth(5600, 9800, d + 500 * noise(x, y, 1700, 11))
    ridge = 1 - np.abs(rough(x, y, 1500, 5, 12, .55)) * .75
    return k * top * (.42 + .75 * ridge)


def road_near(x, y, reach):
    """坂道（SLOPE_ROAD）からの距離と道のり。reach より遠い所は大きな値"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    shape, x, y = x.shape, x.ravel(), y.ravel()
    d, s = np.full(x.shape, 1e9), np.zeros(x.shape)
    lo, hi = SLOPE_ROAD.min(0) - reach, SLOPE_ROAD.max(0) + reach
    k = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
    if k.any():                                           # 30 m おきの点で、遠い所を先にはぶく
        p, q = x[k], y[k]
        e = np.full(p.shape, np.inf)
        for a in road_at(np.arange(0, SLOPE_LEN + 30, 30.0))[0]:
            e = np.minimum(e, (p - a[0]) ** 2 + (q - a[1]) ** 2)
        k[k] = e < (reach + 16) ** 2
        d[k], s[k] = drive.near(SLOPE_ROAD, x[k], y[k], reach)
    return d.reshape(shape), s.reshape(shape)


def carve(z, x, y, inner, outer):
    """坂道に沿って、道の高さへならす"""
    d, t = road_near(x, y, outer)
    w = 1 - smooth(inner, outer, d)
    return np.where(d < outer, z * (1 - w) + np.interp(t, SLOPE_S, SLOPE_Z) * w, z)


_len = np.r_[0, np.cumsum(np.linalg.norm(np.diff(SLOPE_ROAD, axis=0), axis=1))]
SLOPE_LEN = _len[-1]
SLOPE_S = np.arange(0, SLOPE_LEN + 4, 4.0)
_bend = _len[-2]                                          # カーブが終わって、まっすぐな坂になる所
# 坂の高さ。段々になった坂で、急な所とゆるい所がくり返す
_z = np.interp(SLOPE_S, [0, 60, 150, 260, 400, _bend, _bend + 70, _bend + 140, _bend + 170, _bend + 202, _bend + 235, _bend + 262, _bend + 292, _bend + 330, _bend + 420, _bend + 520, SLOPE_LEN + 4],
               [-23.0, -24.0, -28.2, -33.8, -39.6, -41.0, -43.4, -45.6, -47.4, -52.4, -57.0, -60.0, -61.7, -63.4, -66.6, -68.6, -69.4])
_k = np.hanning(11)
SLOPE_Z = np.convolve(np.pad(_z, 5, mode="edge"), _k / _k.sum(), "valid")


def road_at(s):
    """坂道の上の点と、下る向き"""
    p = np.stack([np.interp(s, _len, SLOPE_ROAD[:, i]) for i in (0, 1)], -1)
    q = np.stack([np.interp(np.asarray(s) + .5, _len, SLOPE_ROAD[:, i]) for i in (0, 1)], -1)
    return p, unit(q - p)


# ------------------------------------------------------------------ 作り込む場所
class Site:
    """参考画像に合わせて作り込む場所。(ox, oy) を原点、heading（度、東から左まわり）を前（+y）とする座標で作る。
    rect=(x0, x1, y0, y1) が場所の広さ、land(x, y) が原点からの高さ。まわりの地形へは margin の幅でつなぐ"""
    all = {}

    def __init__(self, name, origin, heading, rect, base=None, land=None, margin=40.0, cut=True, soft=None):
        self.name, self.o, self.a = name, np.asarray(origin, float), math.radians(heading)
        self.rect, self.margin, self.land, self.cut = rect, margin, land or (lambda x, y: np.zeros(np.shape(x))), cut
        self.Y = np.array([math.cos(self.a), math.sin(self.a)])
        self.X = np.array([self.Y[1], -self.Y[0]])
        self.z = base
        self.soft = soft or rect                          # ここまでは land のとおり、外は margin でなじませる
        self.reach = float(np.hypot(np.abs(self.soft[:2]).max(), np.abs(self.soft[2:]).max())) + margin
        Site.all[name] = self

    def local(self, x, y):
        x, y = np.asarray(x, float) - self.o[0], np.asarray(y, float) - self.o[1]
        return x * self.X[0] + y * self.X[1], x * self.Y[0] + y * self.Y[1]

    def world(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return self.o[0] + x * self.X[0] + y * self.Y[0], self.o[1] + x * self.X[1] + y * self.Y[1]

    def corners(self):
        x0, x1, y0, y1 = self.rect
        return np.stack(self.world(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1])), 1)

    def weight(self, u, v):
        x0, x1, y0, y1 = self.soft
        d = np.hypot(np.maximum(np.maximum(x0 - u, u - x1), 0), np.maximum(np.maximum(y0 - v, v - y1), 0))
        return 1 - smooth(0, self.margin, d)

    def height(self, x, y):
        """場所の座標での、地面の高さ（原点の高さが 0）"""
        return height(*self.world(x, y)) - self.z


def _table(pts, k=9):
    """折れ線の高さを、角を丸めて返す関数にする"""
    p = np.asarray(pts, float)
    t = np.arange(p[0, 0], p[-1, 0] + .5, .5)
    h = np.hanning(k + 2)[1:-1]
    v = np.convolve(np.pad(np.interp(t, p[:, 0], p[:, 1]), k // 2, mode="edge"), h / h.sum(), "valid")
    return lambda y: np.interp(y, t, v)


# 白犬塚の坂（雨の画像）。坂を上る向き。手前の上り → いったん平らになる → また上る
_p, _d = road_at(_bend + 262)
RAIN_PROFILE = _table([(-60, -3.4), (-30, -1.7), (0, 0), (10, .75), (26, 3.0), (28, 2.95), (31, 2.68), (33.5, 2.85), (36, 3.4), (46, 5.1), (60, 7.6), (92, 12.6), (120, 14.6)], 5)
Site("rain", _p, math.degrees(math.atan2(-_d[1], -_d[0])), (-26, 26, -22, 86), None, lambda x, y: RAIN_PROFILE(y), 34, soft=(-26, 26, -30, 90))
# 坂道の住宅地。手前の丘から谷へ下り、向かいの斜面を上る。東を向く
SLOPE_PROFILE = _table([(-60, 6.0), (-20, 2.2), (0, 0), (14, -2.4), (52, -9.6), (62, -10.4), (72, -9.4), (130, 1.8), (205, 17.5), (230, 21.5), (300, 41), (380, 57), (460, 66)], 25)


def _slope_land(x, y):
    return SLOPE_PROFILE(np.asarray(y) + .06 * np.asarray(x)) + 1.2 * noise(x, y, 60, 21) * smooth(70, 160, y) * smooth(8, 40, np.abs(x))


Site("slope", px(478, 966), 4.0, (-72, 72, -36, 316), -61.0, _slope_land, 200, soft=(-80, 80, -44, 300))
# 町を見わたす階段の上。坂道のとちゅうの谷側で、南東を向く
VISTA_S = 215.0
_p, _d = road_at(VISTA_S)
VISTA_PROFILE = _table([(-8, 0), (.2, 0), (56, -34.2), (70, -34.6)], 3)
Site("vista", _p + np.array([-_d[1], _d[0]]) * 4.6, -33.0, (-5, 5, -2, 60), None, lambda x, y: VISTA_PROFILE(y), 22, cut=False, soft=(-15, 8, -1.5, 62))
# 商店街のある大通りと、その裏の繁華街。どちらも西を向く
Site("main", px(1204, 932.3), 170.1, (-37, 37, -26, 430), None, None, 30)
Site("downtown", px(1196, 912), 170.1, (-20, 20, -16, 172), None, None, 20)
# 私立三咲高等学校。前の道（R3）の真ん中が y=0、北を向く。まわりの道は北へ上り、校地は石垣の上（campus.py）
def _school_land(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return 5.2 * smooth(6, 95, y)


Site("school", px(752, 517) + (92, 0), 90.0, (-104, 112, 0, 176), None, _school_land, 45, soft=(-100, 108, 8, 172))

# 三咲中央公園の北の入口（前の歩道は西へのびる）と、園内の石畳の道
Site("park_gate", PLACES["park"] + (190.0, 91 * S - 3.7), 208.0, (-30, 50, -20, 60), None, None, 60, cut=False)
Site("park_path", PLACES["park"] + (-395.0, 60.0), 70.0, (-45, 45, -20, 90), None, None, 60, cut=False)

# 地図に印のある場所。正面は -y、奥が +y。敷地は平らにならす（landmarks.py・funfair.py）
FUNFAIR = px(1817, 368.1)
for _name, _at, _dir, _deep, _wide, _soft in (("church", (-1101.5, -1366), 180, 45, 62, 12), ("station", px(1541, 1081), 270, 330, 230, 14), ("aquarium", PLACES["aquarium"], 81, 120, 150, 10), ("tsukiji", PLACES["tsukiji"] + (105, -40), 0, 150, 130, 14),
                               ("apartment", PLACES["apartment"], 90, 40, 46, 28), ("arcade", px(875, 875) + (70, 62), 79, 74, 60, 8), ("old_school", PLACES["old_school"], 90, 90, 120, 40), ("reien", PLACES["reien"], 90, 170, 240, 40), ("amusement", FUNFAIR, 90, 592, 592, 70)):
    Site(_name, _at, _dir, (-_wide / 2, _wide / 2, -_deep / 2, _deep / 2), None, None, _soft, cut=False)


def _origin_z():
    for s in Site.all.values():
        if s.z is None:
            s.z = float(_ground(s.o[0], s.o[1], sites=False)) - float(s.land(0.0, 0.0))


def _ground(x, y, sites=True):
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = plain(x, y) + far(x, y)
    z = carve(z, x, y, 9.0, 70.0)
    if not x.size:
        return z
    lo, hi = np.array([x.min(), y.min()]), np.array([x.max(), y.max()])
    for s in Site.all.values() if sites else ():
        if np.linalg.norm(np.maximum(np.maximum(lo - s.o, s.o - hi), 0)) > s.reach:
            continue
        w = s.weight(*s.local(x, y))
        if np.max(w) > 0:
            z = z * (1 - w) + (s.z + s.land(*s.local(x, y))) * w
            if s.name == "vista":                         # 階段の手前の坂道は、道の高さのまま
                z = np.where(w > 0, carve(z, x, y, 3.3, 4.9), z)
    d = drive.near(RIVER, x, y, 190.0)[0]                 # 川と土手
    bed = BASE + .0030 * (-3300 + 800) - 6.0
    z = np.where(d < 190, np.where(d < 95, bed + 5.0 * smooth(RIVER_W - 2, RIVER_W + 14, d) + 3.4 * smooth(RIVER_W + 32, RIVER_W + 48, d), z) * (1 - smooth(95, 190, d)) + z * smooth(95, 190, d), z)
    return z


def estate_weight(u, v):
    """洋館のまわりの模型（門の座標）を使う割合。1=drive.py の地形、0=町の地形"""
    front = 1 - smooth(16, 74, -v)
    side = 1 - smooth(72, 150, np.abs(u) - 90 * smooth(20, 120, v) - 150 * smooth(190, 330, v))
    back = 1 - smooth(440, 640, v)
    return front * side * back


def height(x, y):
    """仕上がりの地面の高さ（地図の座標）"""
    if np.size(x) == 0:
        return np.zeros(np.shape(x))
    z = _ground(x, y)
    u, v = to_gate(x, y)
    w = estate_weight(u, v)
    if np.max(w) > 0:
        near = np.maximum(drive.wild(u, v, None), np.where(v < 205, -99.0, drive.mountain(u, v)))      # 洋館の奥は、裏山が地面から立ち上がる
        z = z * (1 - w) + near * w
        k = smooth(0, .2, w)                              # 道のわきの形は、洋館の模型の側だけ細かくなじませる
        z = z * (1 - k) + carve(z, x, y, 4.0, 26.0) * k
    return z


def outside(u, v, z):
    """drive.py の地形の外側を、町の地形につなぐ（drive.OUTSIDE に渡す）"""
    w, z, x, y = np.broadcast_arrays(estate_weight(u, v), z, *from_gate(u, v))
    g, k, q = np.array(z, float), smooth(0, .2, w), w < 1
    if q.any():
        g[q] = z[q] * w[q] + _ground(x[q], y[q]) * (1 - w[q])
    d, s = road_near(x, y, 12.0)                          # 坂道の下は、路面より上に出ないように沈める
    return g * (1 - k) + carve(g, x, y, 4.0, 26.0) * k - .25 * (1 - smooth(3.4, 9.0, d)) * smooth(0, 14, s)


_origin_z()


# ------------------------------------------------------------------ 街区
HW_SITE = 2.7                                             # 作り込む場所のまわりの道の半幅
# 坂道の住宅地の中の道（場所の座標）：真ん中の坂の線と、横切る道、裏の道
SLOPE_AXIS = np.array([(1.3, -36), (1.3, 62), (.3, 134), (-3.4, 196), (-3.9, 236), (-3.9, 280), (-3.9, 316)])
SLOPE_TOP = 236.0                                         # 坂はここで突き当たりになり、その上は家が並ぶ
SLOPE_HALF = 3.1
ROOT = px([(60, 1262), (1975, 1262), (1975, 430), (60, 430)])
# 町の北のはし（画素）。これより上は山と林
EDGE = np.array([(0, 700), (100, 650), (250, 596), (380, 588), (440, 582), (500, 560), (560, 520), (620, 486), (700, 455), (800, 440), (960, 446), (1100, 462), (1208, 486), (1300, 560), (1400, 590),
                 (1541, 600), (1640, 560), (1760, 600), (1900, 660), (2000, 700)], float)


def octagon(c, a, b, k=.44):
    x, y = c
    return np.array([(x - a, y - b * k), (x - a * k, y - b), (x + a * k, y - b), (x + a, y - b * k), (x + a, y + b * k), (x + a * k, y + b), (x - a * k, y + b), (x - a, y + b * k)])


def box(c, w, d, turn=0.0):
    a = math.radians(turn)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return np.array([np.asarray(c) + u * i * w / 2 + v * j * d / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


# 決まった使い道の土地（凸多角形）
LOTS = {
    "park": octagon(PLACES["park"], 141 * S, 91 * S), "hill_park": octagon(HILL_PARK, 116 * S, 78 * S), "station": box(px(1541, 1081), 230, 330), "aquarium": box(PLACES["aquarium"], 150, 120, -9),
    "tsukiji": box(PLACES["tsukiji"] + (105, -40), 150, 130, 0), "apartment": box(PLACES["apartment"], 46, 40, 0),
    "church": box(PLACES["church"] + (-46, 30), 74, 62, 0), "arcade": box(px(875, 875) + (70, 62), 60, 74, -11), "old_school": box(PLACES["old_school"], 120, 90, 0), "reien": box(PLACES["reien"], 240, 170, 0), "amusement": box(FUNFAIR, 592, 592, 0),
    "terrace": box(Site.all["vista"].world(3, 92), 46, 30, -33 - 90), "terrace2": box(Site.all["vista"].world(38, 112), 44, 30, -33 - 90),
    **{k: s.corners() for k, s in Site.all.items() if s.cut},
}

# 町から離れた場所への道：線、半幅、路面。旧校舎へは山道、礼園女学院へは一本道
TRAILS = {
    "reien": (catmull([(2937, 398), (2938, 470), (2950, 600), (2958, 720), (2954, 838)], 12), 2.7, "asphalt"),
    "old_school": (catmull([(1283, 388), (1262, 425), (1190, 455), (1090, 470), (980, 478), (890, 505), (825, 535), (796, 562)], 10), 1.5, "dirt"),
    "amusement": (catmull([(6464, 499), (6474, 518), (6475, 545)], 5), 9.0, "asphalt"),
}
WILD_LOTS = ("old_school", "reien", "amusement")          # まわりが野山の敷地
# 三咲丘の公園の中を通って、合田教会の前まで来る道（R7 のはし）。ここは公園の芝生をぬく
CHURCH_ROAD = np.array([(-1047.1, -1514), (-1034.9, -1514), (-1034.9, -1371.9), (-1039.9, -1361.9), (-1050, -1357.9), (-1081, -1357.9), (-1081, -1374.1), (-1056, -1374.1), (-1049.1, -1380), (-1047.1, -1392)], float)


def area(P):
    x, y = P[:, 0], P[:, 1]
    return .5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def cut(P, W, a, n, hw):
    """凸多角形 P を、点 a を通り n に垂直な線で2つに分ける。W=辺ごとの道の半幅、hw=新しい道の半幅"""
    s = (P - a) @ n
    if s.min() > -1.0 or s.max() < 1.0:
        return None
    out = []
    k = len(P)
    for g in (1, -1):
        Q, V = [], []
        for i in range(k):
            j = (i + 1) % k
            p, q = g * s[i], g * s[j]
            if p >= 0:
                Q.append(P[i])
                V.append(W[i])
            if (p >= 0) != (q >= 0):
                Q.append(P[i] + (P[j] - P[i]) * (p / (p - q)))
                V.append(hw if p >= 0 else W[i])
        Q, V = np.array(Q), np.array(V)
        keep = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1) > .05
        out.append((Q[keep], V[keep]))
    return out


def inset(P, D):
    """辺ごとに D だけ内側へ縮めた多角形"""
    k = len(P)
    t = unit(np.roll(P, -1, 0) - P)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    out = np.empty_like(P)
    for i in range(k):
        h = i - 1
        c = t[h][0] * t[i][1] - t[h][1] * t[i][0]
        if abs(c) < .03:
            out[i] = P[i] + n[i] * max(D[h], D[i])
        else:
            a, b = P[i] + n[h] * D[h], P[i] + n[i] * D[i]
            out[i] = a + t[h] * (((b - a)[0] * t[i][1] - (b - a)[1] * t[i][0]) / c)
    return out


def _overlap(P, Q):
    """凸多角形どうしが重なるか（少しだけ触れているのは数えない）"""
    for A in (P, Q):
        e = np.roll(A, -1, 0) - A
        for n in unit(np.stack([-e[:, 1], e[:, 0]], 1)):
            a, b = P @ n, Q @ n
            if a.max() < b.min() + 1 or b.max() < a.min() + 1:
                return False
    return True


def within(Q, p, pad=0.0):
    """凸多角形（左まわり）の中か"""
    e = unit(np.roll(Q, -1, 0) - Q)
    d = [e[i][0] * (p[..., 1] - Q[i][1]) - e[i][1] * (p[..., 0] - Q[i][0]) for i in range(len(Q))]
    return np.min(d, axis=0) > pad


def dist(line, p):
    """折れ線までの距離。p は (n, 2)"""
    p = np.atleast_2d(p)
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.clip(((p[:, None] - a) * d).sum(-1) / (d * d).sum(-1), 0, 1)
    return np.sqrt((((a + d * t[..., None]) - p[:, None]) ** 2).sum(-1)).min(1)


def main_road(p):
    """点 p（n, 2）が乗っている主な道の名前"""
    out = np.full(len(p), None, object)
    for k, (pts, _, _) in MAIN.items():
        out[dist(SLOPE_ROAD if k == "R1" else px(pts), p) < 1.5] = k
    return out


class Block:
    """街区。P=まわりの道の真ん中を通る多角形、W=辺ごとの道の半幅（溝・歩道を含む）、R=溝・歩道の幅、use=使い道"""

    def __init__(self, P, W, use, lot, main):
        self.P, self.use, self.lot, self.main = P, use, lot, list(main)
        self.c = P.mean(0)
        mid = (P + np.roll(P, -1, 0)) / 2
        self.W = np.array([MAIN[m][1] if m else w for m, w in zip(self.main, W)])
        self.R = np.array([MAIN[m][2] or .45 if m else .42 for m in self.main])
        if lot:                                           # 場所の中を通る道は、場所のほうで作る
            Q = LOTS[lot]
            self.W = np.where(within(Q, mid, 2.0), 0.0, self.W)
        while True:
            self.Q, e = inset(self.P, self.W), np.roll(self.P, -1, 0) - self.P
            turned = np.einsum("ij,ij->i", np.roll(self.Q, -1, 0) - self.Q, e) <= 0
            self.ok = area(self.Q) > 40 and not turned.any()
            if self.ok or lot or len(self.P) < 4 or not turned.any() or not self._skip(int(np.argmin(np.where(turned, np.linalg.norm(e, axis=1), np.inf)))):
                break

    def _skip(self, i):
        """縮めると裏返る短い辺をはぶき、両どなりの辺を延ばして角にする。角が遠くなる時は、何もしないで False"""
        a, b, c, d = (self.P[(i + j) % len(self.P)] for j in (-1, 0, 1, 2))
        u, v = unit(b - a), unit(c - d)
        k = u[0] * v[1] - u[1] * v[0]
        if abs(k) < .05:
            return False
        p = b + u * (((c - b)[0] * v[1] - (c - b)[1] * v[0]) / k)
        if np.linalg.norm(p - (b + c) / 2) > 14:
            return False
        P = self.P.copy()
        P[(i + 1) % len(P)] = p
        self.P, self.W, self.R = (np.delete(q, i, 0) for q in (P, self.W, self.R))
        del self.main[i]
        return True


FOOT = (420.0, -190.0, 380.0)                             # 眺めの足もとの範囲（中心と半径）
_STEEP = []


def steep_at(x, y):
    """眺めの足もとの、地面の傾き（10 m ますの表から引く）"""
    if not _STEEP:
        g = np.arange(-FOOT[2] - 20, FOOT[2] + 21, 10.0)
        Z = height(*np.meshgrid(FOOT[0] + g, FOOT[1] + g, indexing="ij"))
        _STEEP.append(np.hypot(*np.gradient(Z, 10.0)))
    i, j = (np.clip(np.round((np.asarray(v) - o + FOOT[2] + 20) / 10).astype(int), 0, len(_STEEP[0]) - 1) for v, o in ((x, FOOT[0]), (y, FOOT[1])))
    return _STEEP[0][i, j]


def zone(c):
    """その場所の町のようす"""
    x, y = GATE_PX[0] + c[0] / S, GATE_PX[1] - c[1] / S
    if math.hypot(c[0] - FOOT[0], c[1] - FOOT[1]) < FOOT[2]:            # 眺めの足もとは、急な斜面を除いて家を並べる
        return "wood" if steep_at(*c) > .13 or c[0] < 190 else "house"
    if y < np.interp(x, EDGE[:, 0], EDGE[:, 1]):
        return "wood"
    if c[1] - np.interp(c[0], RIVER[:, 0], RIVER[:, 1]) < 74:
        return "river"
    n = noise(c[0], c[1], 260, 31)
    if x > 1246:                                          # 社木
        q = np.hypot((x - 1560) / 330, (y - 890) / 250)
        if q + .16 * n < 1:
            return "city"
        return "wood" if (x > 1900 or q > 1.5 + .3 * n) else "house"
    edge = min(y - np.interp(x, EDGE[:, 0], EDGE[:, 1]), 1215 - y, (x - 60) * 1.0)
    if edge < 34 + 42 * (n + .4) and x < 1100:
        return "field"
    q = min(float(dist(px(MAIN["R2"][0]), c)[0]) / 95, np.hypot(x - 875, y - 875) / 42)
    if x > 1090 and np.hypot((x - 1215) / 130, (y - 920) / 90) < 1:
        return "city"
    return "shop" if q < 1 and x > 640 else "house"


SIZE = {"house": (92, 36.5), "shop": (92, 42), "city": (104, 62), "field": (150, 74), "wood": (260, 200), "river": (300, 200)}


def divide(P, W, r, out):
    c = P.mean(0)
    kind = zone(c)
    L, B = SIZE[kind]
    e = np.roll(P, -1, 0) - P
    l = np.linalg.norm(e, axis=1)
    t = e[int(np.argmax(l))] / l.max()
    n = np.array([-t[1], t[0]])
    pa, pb = P @ t, P @ n
    a, b = np.ptp(pa), np.ptp(pb)
    if kind in ("wood", "river") and max(a, b) > 420:     # 種類の境目で切りたいので、大きいうちは細かく見る
        L, B = 200, 200
    if kind == "wood" and math.hypot(c[0] - FOOT[0], c[1] - FOOT[1]) < FOOT[2] + 60:
        L, B = 92, 60                                     # 眺めの足もとは、斜面のきわまで家を並べる
    na, nb = int(round(a / L)), int(round(b / B))
    if (na < 2 and nb < 2) or area(P) < L * B * .8:
        out.append((P, W, kind))
        return
    m = max(a, b)
    hw = 4.3 if m > 430 else 3.1 if m > 210 else 2.45
    j = np.radians(r.normal(0, 2.2 if m > 300 else .5))
    if na >= 2 and (nb < 2 or a / L > b / B * .8):
        k, d, q = na, t, pa
    else:
        k, d, q = nb, n, pb
    f = (k // 2 + (r.integers(0, 2) if k % 2 else 0)) / k + r.normal(0, .012)
    d = np.array([d[0] * math.cos(j) - d[1] * math.sin(j), d[0] * math.sin(j) + d[1] * math.cos(j)])
    o = c + (q.min() + f * np.ptp(q) - c @ (t if q is pa else n)) * (t if q is pa else n)
    two = cut(P, W, o, d, hw)
    if two is None:
        out.append((P, W, kind))
        return
    for A, V in two:
        divide(A, V, r, out)


def blocks(seed=5):
    """町じゅうの街区を作る"""
    r = np.random.default_rng(seed)
    cells = [(ROOT, np.full(4, 4.3), None)]

    def slice_(a, b, hw, only=None):
        """線分 a-b が通るますだけを、その線で切る"""
        nonlocal cells
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = unit(b - a)
        n = np.array([-t[1], t[0]])
        new = []
        for P, W, lot in cells:
            ts = np.linspace(.004, .996, 160)[:, None]
            hit = lot is None and np.any(within(P, a + (b - a) * ts, .5)) and (only is None or _overlap(P, only))
            two = cut(P, W, a, n, hw) if hit else None
            new += [(P, W, lot)] if two is None else [(q, w, None) for q, w in two]
        cells = new

    rail = RAIL[0], RAIL[1]
    n = np.array([0, 8.5])
    for d in (n, -n):                                     # 線路の両わき
        slice_(rail[0] + d, rail[1] + d, HW_SITE)
    for k in ("R2", "R3", "R4", "R7", "R5", "R5b", "R6"):
        pts = px(MAIN[k][0])
        for a, b in zip(pts[:-1], pts[1:]):
            slice_(a, b, 4.3)
    d = np.array([-_bd[1], _bd[0]]) * 40                  # 坂道のまっすぐな所の始まりで区切り、道が林の奥へのびないようにする
    slice_(TOP_STRAIGHT - d, TOP_STRAIGHT + d, HW_SITE)
    slice_(TOP_STRAIGHT, px(435, 710), 4.3)
    for name, Q in LOTS.items():
        if area(Q) < 0:
            Q = LOTS[name] = Q[::-1]
        k = len(Q)
        order = [1, 3, 0, 2] if k == 4 else range(k)
        for i in order:
            slice_(Q[i], Q[(i + 1) % k], HW_SITE, Q)
        if name == "slope":                               # 坂道の住宅地は、中も街区に分ける
            w = lambda *p: np.array(Site.all["slope"].world(*p))
            for v in SLOPE_AXIS[1:-1, 1]:
                slice_(w(-71.9, v), w(71.9, v), 2.6, Q)
            for a, b in zip(SLOPE_AXIS[:-1], SLOPE_AXIS[1:]):
                if b[1] <= SLOPE_TOP:
                    slice_(w(*a), w(*b), SLOPE_HALF, Q)
            for u in (-37.0, 38.0):
                slice_(w(u, -35.9), w(u, 315.9), 2.5, Q)
        cells = [(P, W, name if lot is None and within(Q, P.mean(0), 1.0) else lot) for P, W, lot in cells]
    s = np.arange(0, _bend, 3.0)
    p, d = road_at(s)
    way = np.vstack([p + np.stack([-d[:, 1], d[:, 0]], 1) * o for o in (-5, 0, 5)])

    def kept(Q, kind):
        """土手にかかる街区は作らない。門から下りる坂道が通りぬける所は、林のまま残す"""
        if np.min(Q[:, 1] - np.interp(Q[:, 0], RIVER[:, 0], RIVER[:, 1])) < 100:
            return "river"
        return "wood" if within(Q, way, 0.0).any() else kind
    out = []
    for P, W, lot in cells:
        if lot == "slope":
            out.append((P, W, "house", None))
        elif lot:
            out.append((P, W, "lot", lot))
        elif abs(P.mean(0)[1] - np.interp(P.mean(0)[0], RAIL[:, 0], RAIL[:, 1])) < 3 and np.ptp(P[:, 1]) < 80:
            out.append((P, np.zeros(len(P)), "rail", None))
        else:
            got = []
            divide(P, W, r, got)
            out += [(Q, w, kept(Q, kind), None) for Q, w, kind in got]
    n = np.cumsum([0] + [len(o[0]) for o in out])
    main = main_road(np.vstack([(P + np.roll(P, -1, 0)) / 2 for P, *_ in out]))
    return [Block(*o, main[a:b]) for o, a, b in zip(out, n[:-1], n[1:])]
