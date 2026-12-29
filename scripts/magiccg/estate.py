# -*- coding: utf-8 -*-
"""合体版のシーン「House」：洋館（house.py）・内観の部屋・敷地・門からの坂道（drive.py）・昼の光・見て回るためのカメラ。

外観の2つの構図とちがい、特定のカメラに合わせず、敷地のどこから見ても成り立つように作る。
部屋の光は、本物の窓から入る日差しと空に、窓ぎわの補助の光を足している。
"""

import math

import bpy
import numpy as np

from . import back, drive, east2, hall, house, interior, kitchen, living, mansion, parts, rooms, scene, upstairs, west1, west2, west3
from . import materials as mt
from .kit import Mesh, collection, srgb, unit
from . import plan as pl
from .plants import grass_blades, leaf_quads, seed_heads
from .world import inside

F2, F3, FB = hall.F2, hall.F3, upstairs.FB
PLACES = (("Rooms_1F_West", west1), ("Rooms_Back", back), ("Rooms_2F_West", west2), ("Rooms_2F_East", east2), ("Rooms_3F_West", west3))     # イメージ画像のない部屋
FRONT_EDGE = -8.6                                         # テラスの正面
STEPS = (-1.9, 1.9)
CORNER = 21.6

PAVED = np.array([(-2.3, -8.3), (2.3, -8.3), (3.0, -10.6), (8.0, -13.6), (20.0, -17.0), (36.5, -21.6), (37.5, -28.4), (18.0, -23.6), (6.0, -19.6), (-4.0, -18.4),
                  (-24.0, -19.4), (-60.0, -24.0), (-60.0, -17.0), (-24.0, -14.0), (-7.0, -13.0), (-3.0, -10.6)], float)
FOOT = (house.LEFT[0] - .4, CORNER, FRONT_EDGE, house.NORTH + .4)    # 建物とテラスの範囲

# 見て回るカメラ： 位置、向き（+Y から左へ何度）、焦点距離（px）、地平線の高さ（px）。画像の大きさは SIZE（書いてない所は 1600×960）
SIZE = {"gate": (1296, 1856)}                             # 門のイメージ画像と同じ縦長


def _drive(x, y, turn, h=1.55):
    """坂道の途中のカメラ。x, y と turn は門の座標（turn=0 で洋館の方を向く）"""
    return (*(float(v) for v in drive.to_world(x, y)), float(drive.ground(x, y)) + h), drive.VIEW + turn


VIEWS = {
    "gate": (*_drive(0, -drive.CAM, 0, drive.EYE_H), drive.F_PX, drive.H0),
    "path": (*_drive(.1, 6.0, 2.0), 1150, 560),
    "arrival": (*_drive(.6, 80.0, 4.0), 1000, 610),
    "front": ((31.0, -29.5, -.75), 37.0, 1500, 790),
    "approach": ((1.6, -21.5, -.55), 4.0, 1350, 760),
    "door": ((.55, -8.9, 1.55), 3.0, 1050, 560),
    "hall": ((1.63, -.30, 1.70), 16.2, 1100, 440),
    "hall_back": ((0, 11.0, 1.45), 180.0, 1150, 640),
    "passage": ((-1.75, 11.35, F2 + 1.55), 14.0, 720, 480),
    "corridor": ((12.3, 14.17, F2 + 1.45), 90.0, 1350, 545),
    "bedroom": ((9.83, 13.15, FB + 1.40), 202.0, 1250, 380),
    "landing": ((-7.85, 11.35, F3 + 1.50), 221.0, 930, 470),
    "living": ((4.10, 6.97, 1.35), 248.5, 1000, 470),
    "kitchen": ((11.02, 8.75, 1.50), 31.0, 880, 455),
    "kitchen_window": ((12.55, 14.55, 1.50), 128.0, 860, 440),
    "kitchen_door": ((18.9, 14.9, .45), 103.0, 1000, 560),
    "sunroom": ((13.0, 9.9, 1.55), 222.0, 850, 500),
    "dining": ((-4.50, 11.79, 1.55), 152.0, 800, 470),
    "library": ((-9.25, 7.35, 1.55), 38.0, 800, 480),
    "music": ((-17.42, 10.25, 1.55), 207.0, 800, 480),
    "washroom": ((-17.42, 12.86, 1.55), 252.0, 760, 520),
    "back_passage": ((-18.60, 15.05, 1.50), 265.0, 900, 500),
    "pantry": ((3.80, 9.64, 1.55), 294.0, 780, 480),
    "guest": ((-3.75, 7.48, F2 + 1.55), 74.0, 800, 470),
    "billiard": ((-9.15, 7.15, F2 + 1.55), 53.0, 800, 500),
    "bathroom": ((-15.23, 12.37, F2 + 1.55), 130.0, 780, 520),
    "dressing": ((-15.57, 5.72, F2 + 1.55), 30.0, 780, 500),
    "linen": ((6.72, 8.37, FB + 1.55), 32.0, 760, 480),
    "sewing": ((7.02, 6.20, pl.SEWING[2] + 1.50), 122.0, 760, 480),
    "link": ((14.62, 14.72, F2 + 1.50), 168.0, 760, 500),
    "master": ((14.10, 5.20, FB + 1.55), 318.0, 780, 480),
    "porch": ((12.65, 3.90, 4.12 + 1.50), 49.0, 760, 500),
    "study": ((-9.25, 7.25, F3 + 1.60), 42.0, 780, 480),
    "atelier": ((-15.0, 4.40, F3 + 1.60), 22.0, 780, 480),
    "attic": ((-5.20, 4.75, pl.FA + 1.55), 358.0, 760, 480),
    "tower": ((-2.85, 10.95, pl.FT + 1.55), 119.0, 720, 520),
    "stairtop": ((4.35, 12.22, pl.FS + 1.55), 202.0, 760, 480),
    "garret": ((4.35, 4.30, pl.FS + 1.50), 327.0, 760, 480),
    "drying": ((12.65, 9.12, pl.FS + 1.55), 68.0, 780, 480),
    "balcony": ((-13.70, 6.00, F3 + 1.55), 262.0, 800, 520),
    "east": ((20.5, 24.0, 1.2), 146.0, 950, 700),
    "west": ((-30.5, -13.5, 1.0), 317.0, 1350, 740),
    "back": ((-22.0, 41.0, 1.2), 207.0, 1350, 740),
}


# ------------------------------------------------------------------ 地面
def ground_h(x, y):
    """地面の高さ。建物のまわりは平らで、右ななめ前は丘のふもとの門まで下り、奥と左右の遠くは丘になる"""
    return drive.height(x, y)


def grow_area(x, y, pad=.0):
    """草や木を植えてよい所（建物とテラスの外で、石畳でない）"""
    a, b, c, d = FOOT
    house_ = (x > a - pad) & (x < b + pad) & (y > c - pad) & (y < d + pad)
    return ~house_ & ~inside(PAVED, x, y) & ~drive.blocked(*drive.to_local(x, y), pad)


def ground(M, coll, land):
    # 洋館のまわりと、坂道の通る所を細かくする
    ax = np.r_[np.arange(-140, -40, 4.0), np.arange(-40, 16, .8), np.arange(16, 134, .55), np.arange(134, 290, 4.0)]
    ay = np.r_[np.arange(-256, -112, 4.0), np.arange(-112, -14, .55), np.arange(-14, 32, .8), np.arange(32, 170, 4.0)]
    GX, GY = np.meshgrid(ax, ay)
    p = inside(PAVED, GX, GY)
    c = lambda A: ((A[:-1, :-1] + A[1:, 1:]) / 2.0).ravel()
    t = c(p.astype(float)) * .1
    P = np.stack([GX, GY, ground_h(GX, GY)], -1).reshape(-1, 3)
    i = np.arange(GX.size).reshape(GX.shape)
    Q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    slope = drive.to_local(*P[Q].mean(1)[:, :2].T)[1] < 78                 # 坂道の斜面は、日の当たり方を分けるため別の物にする
    for name, c, k in (("Estate_Ground", coll, ~slope), ("Drive_Ground", land, slope)):
        n = np.full(len(P), -1)
        u = np.unique(Q[k])
        n[u] = np.arange(len(u))
        m = Mesh(seed=600)
        m.add(P[u], n[Q[k]], M["soil_dry"], np.stack([t, t, t], 1)[k], smooth=True)
        m.to_object(name, c)

    m = Mesh(seed=601)                                     # 石畳
    r = m.rng
    a = math.radians(38)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    b = -60.0
    while b < 60:
        d = r.uniform(.55, .85)
        x = -60 + r.uniform(0, .5)
        while x < 40:
            w = r.uniform(.42, .78)
            c0 = u * (x + w / 2) + v * (b + d / 2)
            if abs(c0[0]) < 46 and inside(PAVED, *c0) and r.random() > .03:
                z = float(ground_h(*c0)) + r.normal(0, .004)
                gx = float(ground_h(c0[0] + .3, c0[1]) - ground_h(c0[0] - .3, c0[1])) / .6
                gy = float(ground_h(c0[0], c0[1] + .3) - ground_h(c0[0], c0[1] - .3)) / .6
                tl = r.normal(0, .008, 2)
                nz = unit(np.array([tl[0] - gx, tl[1] - gy, 1.0]))
                m.frame((*c0, z), unit(np.array([*u, 0]) - nz * (nz[:2] @ u)), zaxis=nz)
                g, gv = .024 + abs(r.normal(0, .008)), .040 + abs(r.normal(0, .012))
                m.box((-w / 2 + g, -d / 2 + gv, -.12), (w / 2 - g, d / 2 - gv, .022), M["court_pave"], m.jitter(.2, .06), bevel=.014)
            x += w
        b += d
    m.world()
    m.to_object("Estate_Pavement", coll)


def grass(M, coll, draft):
    k = .3 if draft else 1.0
    m = Mesh(seed=610)
    r = m.rng
    n = int(330000 * k)
    # 石畳と建物の近くほど密に
    x = np.r_[r.normal(6, 17, n // 2), r.uniform(-38, 44, n - n // 2)]
    y = np.r_[r.normal(-15, 7, n // 2), r.uniform(-40, 36, n - n // 2)]
    q = grow_area(x + r.normal(0, .12, n), y + r.normal(0, .12, n))
    x, y = x[q], y[q]
    patch = np.sin(x * 1.3 + 2) * np.sin(y * 1.1) + .6 * np.sin(x * .5 - y * .7) + r.normal(0, .5, len(x))
    h = r.uniform(.16, .50, len(x)) * (1 + .40 * np.clip(patch, -1.2, 1))
    edge = inside(PAVED, x - .5, y - .5) | inside(PAVED, x + .5, y + .5) | inside(PAVED, x - .5, y + .5) | inside(PAVED, x + .5, y - .5)
    h = np.where(edge, h * .45, h)
    P = np.stack([x, y, ground_h(x, y) - .02], 1)
    green = r.random(len(x)) < .30
    dark = ~green & (r.random(len(x)) < .45 - .25 * patch)
    for mask, mat, tone in ((dark, "leaf_dry", (.0, .5)), (~green & ~dark, "leaf_dry", (.35, 1.0)), (green, "leaf_olive", (.30, 1.0))):
        grass_blades(m, M[mat], P[mask], h[mask], .013, .42, tone, seg=2)
    s = r.choice(np.where(~green & (h > .42))[0], int(420 * k), replace=False)
    seed_heads(m, M["leaf_dry"], P[s], h[s] * 1.45)
    # テラスの上の草（玄関の前と建物の中は空ける）
    n = int(26000 * k)
    x = r.uniform(house.LEFT[0], CORNER - .5, n)
    y = FRONT_EDGE + .5 + 3.2 * r.random(n) ** 1.3
    clump = np.sin(x * 2.1) + np.sin(x * .9 + 1) + r.normal(0, .7, n)
    q = (clump > -.3) & (np.abs(x) > 2.1) & ~((x > -11) & (x < 3.4) & (y > house.PORCH_Y - .9))
    P = np.stack([x[q], y[q], np.full(q.sum(), -.04)], 1)
    grass_blades(m, M["leaf_dry"], P, r.uniform(.12, .36, q.sum()) * np.clip(.8 + .3 * clump[q], .5, 1.6), .012, .45, (.3, 1.0), seg=2)
    m.to_object("Estate_Grass", coll)
    m = Mesh(seed=611)                                     # 石畳の落ち葉
    n = int(1500 * k)
    p = np.stack([r.uniform(-20, 30, n), r.uniform(-24, -9, n)], 1)
    P = np.stack([p[:, 0], p[:, 1], ground_h(p[:, 0], p[:, 1]) + .05], 1)
    leaf_quads(m, M["leaf_rust"], P, unit(np.array([0, 0, 1.]) + r.normal(0, .3, (n, 3))), r.uniform(.04, .08, n), r.uniform(.3, .9, n))
    m.to_object("Estate_Leaves", coll)


def trees(lib, coll):
    """敷地を囲む針葉樹と裸木。正面から玄関までと、門から洋館までの見通しは空ける"""
    r = np.random.default_rng(620)
    placed = []

    def put(name, key, x, y, H, wide=1.0):
        rot = r.uniform(0, 6.28)
        placed.append((x, y))
        u, v = drive.to_local(x, y)
        if v < 84 or drive.blocked(u, v, 2.5):             # ここから先は坂道の森（drive.py）
            return
        lib.put(name, coll, key, (x, y, float(ground_h(x, y)) - .1), H, rot, None, wide)

    def hides(x, y):
        """外のカメラと建物の間をふさぐか"""
        for k in ("front", "approach", "back"):
            (cx, cy, _), yaw = VIEWS[k][:2]
            d = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])
            v = np.array([x - cx, y - cy])
            if -8 < v @ d < 30 and abs(v @ np.array([d[1], -d[0]])) < 8 + .62 * max(v @ d, 0):
                return True
        return False

    in_yard = lambda x, y: (FOOT[0] - 5 < x < FOOT[1] + 5 and FOOT[2] - 5 < y < FOOT[3] + 5) or bool(inside(PAVED, x, y))
    keys = ("bareA", "bareB", "bareC")
    for i, (key, x, y, H) in enumerate([("bareA", 24.5, -13.5, 13), ("bareC", 27.5, -9.0, 14), ("bareB", -24.5, -11.5, 15), ("bareA", -28.0, -6.0, 17), ("coniferA", -31.0, 1.0, 21),
                                        ("coniferB", -27.5, 8.5, 19), ("coniferA", 29.5, 9.0, 20), ("coniferB", 26.5, 18.0, 18)]):
        put("Estate_Tree_%d" % i, key, x, y, H, 1.1)
    i = tries = 0
    while i < 74 and tries < 4000:                         # 奥と左右の林
        tries += 1
        a, d = r.uniform(0, 2 * math.pi), r.uniform(33, 74)
        x, y = 2 + d * math.cos(a), 6 + d * math.sin(a)
        if y < -14 and -34 < x < 60:                       # 正面は開けておく
            continue
        if hides(x, y) or in_yard(x, y) or any((x - p) ** 2 + (y - q) ** 2 < 14 for p, q in placed):
            continue
        tall = r.random() < .42
        put("Estate_Wood_%02d" % i, ("coniferA", "coniferB")[i % 2] if tall else keys[i % 3], x, y, r.uniform(15, 24) if tall else r.uniform(11, 18), r.uniform(.95, 1.25))
        i += 1
    for i in range(80):                                    # 地平線をふさぐ遠くの林
        a, d = 2 * math.pi * (i + r.uniform(-.4, .4)) / 80, r.uniform(84, 108)
        put("Estate_Far_%02d" % i, ("coniferA", "coniferB", "bareA", "coniferB", "bareC")[i % 5], 2 + d * math.cos(a), 6 + d * math.sin(a), r.uniform(15, 25), r.uniform(1.0, 1.3))
    for i, (x, y) in enumerate([(23.2, -11.2), (23.0, -5.0), (22.8, 3.0), (-21.5, -9.6), (24.2, -16.0), (-20.8, 17.6), (15.0, 17.8)]):
        put("Estate_Thicket_%d" % i, "twig", x, y, r.uniform(1.8, 3.0))


# ------------------------------------------------------------------ 光
def lights(L, woods):
    """太陽と、窓ぎわの補助の光。woods=門（坂道の地面を含む）と森のコレクション"""
    P = interior.panel
    sun = interior.sunlight(L, "Sun", (-.42, -1.0, .80), 4.3, (1.0, .90, .74), .6)
    a, b, c = drive.SUN                                    # 門と森は、門の前から見て明るくなる向きの日を当てる
    side = lambda name, power: interior.sunlight(L, name, (*(a * drive.AX + b * drive.AY), c), power, (1.0, .92, .76), .8)
    for ob, parts_, state in ((sun, woods, "EXCLUDE"), (side("Sun_Gate", 4.0), woods[:1], "INCLUDE"), (side("Sun_Forest", 7.5), woods[1:], "INCLUDE")):
        g = bpy.data.collections.new(ob.name + "_Receivers")
        for k in parts_:
            g.children.link(k)
        for q in g.collection_children:
            q.light_linking.link_state = state
        ob.light_linking.receiver_collection = g
    interior.only(side("Sun_Mountain", 9.0), "Drive_Mountain", "Drive_Mountain_Trees")      # 後ろの山は、かすんだ明るい色に見せる
    # 玄関・ホール
    P(L, "Fill_Porch", (0, -3.35, 3.3), (0, -3.35, 0), (1.6, 1.6), 24, "#F4F0F6")
    P(L, "Fill_Hall_Front", (0, .10, 5.2), (0, 9, 2.5), (4.8, 2.7), 130, "#F4F4FF", 170)
    P(L, "Fill_Hall_Sky", (0, 6.2, 7.28), (0, 6.2, 0), (2.9, 10.2), 210, "#F0F0FF", 170)
    P(L, "Fill_Hall_Stairs", (0, 10.4, 7.2), (.6, 12.6, 5.0), (2.8, 1.4), 46, "#FFF6F2", 150)
    P(L, "Fill_Fireplace", (0, 12.95, 2.9), (0, 14.5, 1.0), (2.6, .5), 15, "#CED6EC", 170)
    # 3階ホール
    P(L, "Fill_Well", (hall.WELL[1] - .10, 8.0, F3 + 2.2), (-6.5, 8.0, F3 + .8), (5.6, 1.7), 190, "#F2F2FF", 170)
    P(L, "Fill_Landing_North", (-5.9, upstairs.LN - .10, F3 + 2.1), (-5.9, 9.0, F3 + .8), (4.6, 1.2), 60, "#F0F2FF", 170)
    # 2階の廊下・寝室
    for i, x in enumerate(upstairs.WINDOWS):
        P(L, "Fill_Corridor_%d" % i, (x, upstairs.CY1 - .06, F2 + 2.1), (x, upstairs.CY0, F2 + 1.0), (1.6, 2.0), 60, "#F6F6FF", 170)
    P(L, "Fill_Bedroom", (11.25, 7.02, FB + 1.70), (11.35, 11.1, FB + .7), (1.0, 1.9), 52, "#FFFEF5", 170)
    P(L, "Fill_Bedroom_Room", (10.85, 10.3, FB + 2.8), (10.75, 10.1, FB), (2.4, 2.4), 44, "#F4F4FF", 150)
    # イメージ画像のない部屋（west1.py など）：窓ぎわの光と、灯
    for name, p, to, size, power, color in rooms.LIGHTS:
        P(L, "Fill_" + name, p, to, size, power, color, 160)
    lit = {}                                                # 部屋ごとに、灯の光と、その光を当てない器具
    for name, p, power, color, lamp in rooms.BULBS:
        ob = interior.bulb(L, name, p, power, color, .05, False)
        if lamp:
            a = lit.setdefault(name.rsplit("_", 2)[0], ([], set()))
            a[0].append(ob)
            a[1].add(lamp)
    for obs, lamps in lit.values():
        interior.spare(obs, *sorted(lamps))
    x, y, z = house.PORCH_LAMP
    interior.spare(interior.bulb(L, "Lamp_Kitchen_Door", (x, y, z + .20), 45, "#FFDDB0", .06, False), "House_Porch_Lamp")
    # リビング・サンルーム
    for i, x in enumerate((5.51, 7.85, 10.19)):
        P(L, "Fill_Living_%d" % i, (x, living.Y0 + .42, 1.7), (x, 8, .9), (1.3, 1.8), 46, "#FFF8EE", 170)
    # 台所。北と東の窓から入る空の光と、つり下げた灯
    a, b, z0, z1 = kitchen.WIN_N
    ob = P(L, "Fill_Kitchen_North", ((a + b) / 2, kitchen.Y1 - .12, (z0 + z1) / 2), ((a + b) / 2, 10.0, .7), (b - a - .1, z1 - z0 - .1), 125, "#F4F6FF", 170)
    interior.spare(ob, "House_Walls")                      # 東の窓から外へ抜けた光が、外壁に当たらないように
    a, b, z0, z1 = kitchen.WIN_E
    P(L, "Fill_Kitchen_East", (kitchen.X1 - .12, (a + b) / 2, (z0 + z1) / 2), (9.0, 11.6, .6), (b - a, z1 - z0), 36, "#FFF6E8", 170)
    P(L, "Fill_Kitchen_Ceiling", (9.8, 11.4, 2.2), (9.8, 11.4, 3.2), (3.0, 4.5), 16, "#FFEED6", 170)
    for i, y in enumerate(kitchen.LAMPS):
        interior.spare(interior.bulb(L, "Lamp_Kitchen_%d" % i, (kitchen.TABLE[0], y, 1.93), 14, "#FFDDB0", .05, False), "Kitchen_Lamps")
    x, y = living.at(4.30, 2.05)
    interior.spare(interior.bulb(L, "Chandelier_Living", (x, y, 2.02), 90, "#FFDEC2", .10), "Living_Chandelier")
    ob = interior.spare(P(L, "Fill_Living_Ceiling", (x, y, 2.55), (x, y, 3.6), (2.2, 2.2), 28, "#FFEEE2", 160), "Living_Chandelier")
    ob.data.cycles.max_bounces = 0
    P(L, "Fill_SunRoom", (16.0, 6.4, 3.2), (16.0, 6.4, 0), (5.0, 6.0), 70, "#F4F6FF", 170)


def cameras(s, L):
    out = {}
    for k, (loc, yaw, f, hy) in VIEWS.items():
        a = math.radians(yaw)
        w, h = SIZE.get(k, (1600, 960))
        ob = scene.camera(s, L, "House_" + k.title().replace("_", ""), loc, (-math.sin(a), math.cos(a)), f, (w, h), (w / 2, hy))
        ob["size"] = (w, h)
        ob.data.clip_start, ob.data.clip_end = .05, 1000
        out[k] = ob
    use(s, out["gate"])
    return out


def use(s, cam):
    """カメラを選び、画像の縦横をそのカメラに合わせる"""
    s.camera = cam
    s.render.resolution_x, s.render.resolution_y = cam["size"]


# ------------------------------------------------------------------ 組み立て
def build(M, I, lib, draft=False):
    """M=外観の材質、I=内観の材質"""
    s = scene.new_scene("House")
    top = {n: collection("House_" + n, s) for n in ("Rooms", "Shell", "Doors", "Ground", "Trees", "Gate", "Forest", "Light")}
    pane = house.see_through(I)
    rooms.begin()
    parts.OPEN.update(house.OPENINGS)
    try:
        made = list(interior.build_rooms(I).values())
        for name, k in PLACES:
            c = bpy.data.collections.new(name)
            k.build(I, c)
            made.append(c)
    finally:
        parts.OPEN.clear()
    for c in made:
        top["Rooms"].children.link(c)
    bad = house.check(made)
    print("部屋が外側からはみ出していないかの確認：", bad or "問題なし")
    house.shell(M, I, top["Shell"], pane)
    house.sun_room(M, I, top["Shell"], pane)
    house.doors(I, top["Doors"], pane)
    mansion.terrace(M, top["Ground"], None, house.LEFT[0] - 1.2, FRONT_EDGE, CORNER, STEPS, 21.0, (house.PORCH_Y, 12.1, 4.3), (12.6, CORNER - house.EAST)).name = "Estate_Terrace"
    grass(M, top["Ground"], draft)
    trees(lib, top["Trees"])
    drive.build(M, lib, top["Gate"], top["Forest"], draft)
    ground(M, top["Ground"], top["Gate"])
    lights(top["Light"], (top["Gate"], top["Forest"]))
    for k, v in {**interior.OFF, "lamps": .32}.items():
        s[k] = [float(x) for x in v] if np.ndim(v) else float(v)
    s.world = mt.sky_world("Sky_House", srgb("#8FC4E2"), srgb("#D3E8F1"), (1, 1, 1), srgb("#9AA0C8"), .55, "cirrus")
    scene.haze(s, srgb("#C2B8BE"), .0036, 34, .42)
    cams = cameras(s, top["Light"])
    interior.cycles(s, 160)
    interior.develop(s, (1.0, .22, .55))
    return s, cams, bad
