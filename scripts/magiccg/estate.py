# -*- coding: utf-8 -*-
"""合体版のシーン「House」：洋館（house.py）・内観の部屋・敷地・昼の光・見て回るためのカメラ。

外観の2つの構図とちがい、特定のカメラに合わせず、敷地のどこから見ても成り立つように作る。
部屋の光は、本物の窓から入る日差しと空に、窓ぎわの補助の光を足している。
"""

import math

import numpy as np

from . import hall, house, interior, living, mansion, parts, scene, upstairs
from . import materials as mt
from .kit import Mesh, collection, srgb, unit
from .plants import grass_blades, leaf_quads, seed_heads
from .world import inside, smooth

F2 = hall.F2
FRONT_EDGE = -8.6                                         # テラスの正面
STEPS = (-1.9, 1.9)
CORNER = 21.6

PAVED = np.array([(-2.3, -8.3), (2.3, -8.3), (3.0, -10.6), (8.0, -13.6), (20.0, -17.0), (46.0, -24.0), (46.0, -31.0), (18.0, -23.6), (6.0, -19.6), (-4.0, -18.4),
                  (-24.0, -19.4), (-60.0, -24.0), (-60.0, -17.0), (-24.0, -14.0), (-7.0, -13.0), (-3.0, -10.6)], float)
FOOT = (house.LEFT[0] - .4, CORNER, FRONT_EDGE, house.NORTH + .4)    # 建物とテラスの範囲

# 見て回るカメラ： 位置、向き（+Y から左へ何度）、焦点距離（横1600 px での px）、地平線の高さ（px）
VIEWS = {
    "front": ((31.0, -29.5, -.75), 37.0, 1500, 790),
    "approach": ((1.6, -21.5, -.55), 4.0, 1350, 760),
    "door": ((.55, -8.9, 1.55), 3.0, 1050, 560),
    "hall": ((1.63, -.30, 1.70), 16.2, 1100, 440),
    "hall_back": ((0, 11.0, 1.45), 180.0, 1150, 640),
    "landing": ((-7.85, 11.35, F2 + 1.50), 221.0, 930, 470),
    "corridor": ((12.3, 14.17, F2 + 1.45), 90.0, 1350, 545),
    "bedroom": ((-11.92, 13.03, F2 + 1.40), 202.0, 1250, 380),
    "living": ((4.10, 6.97, 1.35), 248.5, 1000, 470),
    "sunroom": ((13.0, 9.9, 1.55), 222.0, 850, 500),
    "back": ((-22.0, 41.0, 1.2), 207.0, 1350, 740),
}


# ------------------------------------------------------------------ 地面
def ground_h(x, y):
    """地面の高さ。建物のまわりは平らで、正面はゆるく下り、奥と左右の遠くは丘になる"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = mansion.COURT + .04 * np.sin(x * .5) * np.cos(y * .43)
    z = z - np.clip(-9.8 - y, 0, 14) * .06
    z = z + 3.5 * smooth(24, 62, y) + 2.6 * smooth(34, 72, np.abs(x)) - 1.2 * smooth(-40, -80, y)
    return z


def grow_area(x, y, pad=.0):
    """草や木を植えてよい所（建物とテラスの外で、石畳でない）"""
    a, b, c, d = FOOT
    house_ = (x > a - pad) & (x < b + pad) & (y > c - pad) & (y < d + pad)
    return ~house_ & ~inside(PAVED, x, y)


def ground(M, coll):
    m = Mesh(seed=600)
    ax = np.r_[np.arange(-120, -40, 4.0), np.arange(-40, 48, .8), np.arange(48, 121, 4.0)]
    ay = np.r_[np.arange(-110, -36, 4.0), np.arange(-36, 32, .8), np.arange(32, 121, 4.0)]
    GX, GY = np.meshgrid(ax, ay)
    p = inside(PAVED, GX, GY)
    c = lambda A: ((A[:-1, :-1] + A[1:, 1:]) / 2.0).ravel()
    t = c(p.astype(float)) * .1
    m.grid(np.stack([GX, GY, ground_h(GX, GY)], -1), M["soil_dry"], np.stack([t, t, t], 1))
    m.to_object("Estate_Ground", coll)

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
    """敷地を囲む針葉樹と裸木。正面から玄関までの見通しは空ける"""
    r = np.random.default_rng(620)
    placed = []

    def put(name, key, x, y, H, wide=1.0):
        lib.put(name, coll, key, (x, y, float(ground_h(x, y)) - .1), H, r.uniform(0, 6.28), None, wide)
        placed.append((x, y))

    def hides(x, y):
        """外のカメラと建物の間をふさぐか"""
        for k in ("front", "approach", "back"):
            (cx, cy, _), yaw = VIEWS[k][:2]
            d = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])
            v = np.array([x - cx, y - cy])
            if -8 < v @ d < 30 and abs(v @ np.array([d[1], -d[0]])) < 8 + .62 * max(v @ d, 0):
                return True
        return False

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
        if hides(x, y) or not grow_area(np.array([x]), np.array([y]), 5.0)[0] or any((x - p) ** 2 + (y - q) ** 2 < 14 for p, q in placed):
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
def lights(L):
    """太陽と、窓ぎわの補助の光"""
    P = interior.panel
    interior.sunlight(L, "Sun", (-.42, -1.0, .80), 4.3, (1.0, .90, .74), .6)
    # 玄関・ホール
    P(L, "Fill_Porch", (0, -3.35, 3.3), (0, -3.35, 0), (1.6, 1.6), 24, "#F4F0F6")
    P(L, "Fill_Hall_Front", (0, .10, 5.2), (0, 9, 2.5), (4.8, 2.7), 130, "#F4F4FF", 170)
    P(L, "Fill_Hall_Sky", (0, 6.2, 7.28), (0, 6.2, 0), (2.9, 10.2), 210, "#F0F0FF", 170)
    P(L, "Fill_Hall_Stairs", (0, 10.4, 7.2), (.6, 12.6, 5.0), (2.8, 1.4), 46, "#FFF6F2", 150)
    P(L, "Fill_Fireplace", (0, 12.95, 2.9), (0, 14.5, 1.0), (2.6, .5), 15, "#CED6EC", 170)
    # 2階
    P(L, "Fill_Well", (hall.WELL[1] - .10, 8.0, F2 + 2.2), (-6.5, 8.0, F2 + .8), (5.6, 1.7), 190, "#F2F2FF", 170)
    for i, x in enumerate(upstairs.WINDOWS):
        P(L, "Fill_Corridor_%d" % i, (x, upstairs.CY1 - .06, F2 + 2.1), (x, upstairs.CY0, F2 + 1.0), (1.6, 2.0), 60, "#F6F6FF", 170)
    P(L, "Fill_Bedroom", (-10.5, 6.90, F2 + 1.70), (-10.4, 11.0, F2 + .7), (1.0, 1.9), 52, "#FFFEF5", 170)
    P(L, "Fill_Bedroom_Room", (-10.9, 10.2, F2 + 2.8), (-11.0, 10.0, F2), (2.4, 2.4), 44, "#F4F4FF", 150)
    # リビング・サンルーム
    for i, x in enumerate((5.51, 7.85, 10.19)):
        P(L, "Fill_Living_%d" % i, (x, living.Y0 + .42, 1.7), (x, 8, .9), (1.3, 1.8), 46, "#FFF8EE", 170)
    x, y = living.at(4.30, 2.05)
    interior.spare(interior.bulb(L, "Chandelier_Living", (x, y, 2.02), 90, "#FFDEC2", .10), "Living_Chandelier")
    ob = interior.spare(P(L, "Fill_Living_Ceiling", (x, y, 2.55), (x, y, 3.6), (2.2, 2.2), 28, "#FFEEE2", 160), "Living_Chandelier")
    ob.data.cycles.max_bounces = 0
    P(L, "Fill_SunRoom", (16.0, 6.4, 3.2), (16.0, 6.4, 0), (5.0, 6.0), 70, "#F4F6FF", 170)


def cameras(s, L):
    out = {}
    for k, (loc, yaw, f, hy) in VIEWS.items():
        a = math.radians(yaw)
        ob = scene.camera(s, L, "House_" + k.title().replace("_", ""), loc, (-math.sin(a), math.cos(a)), f, (1600, 960), (800, hy))
        ob.data.clip_start, ob.data.clip_end = .05, 1000
        out[k] = ob
    s.camera = out["front"]
    return out


# ------------------------------------------------------------------ 組み立て
def build(M, I, lib, draft=False):
    """M=外観の材質、I=内観の材質"""
    s = scene.new_scene("House")
    top = {n: collection("House_" + n, s) for n in ("Rooms", "Shell", "Doors", "Ground", "Trees", "Light")}
    pane = house.see_through(I)
    parts.OPEN.update(house.OPENINGS)
    try:
        rooms = interior.build_rooms(I)
    finally:
        parts.OPEN.clear()
    for c in rooms.values():
        top["Rooms"].children.link(c)
    bad = house.check(rooms.values())
    print("部屋が外側からはみ出していないかの確認：", bad or "問題なし")
    house.shell(M, top["Shell"], pane)
    house.sun_room(M, I, top["Shell"], pane)
    house.doors(I, top["Doors"], pane)
    mansion.terrace(M, top["Ground"], None, house.LEFT[0] - 1.2, FRONT_EDGE, CORNER, STEPS, 21.0, (house.PORCH_Y, 12.1, 4.3), (12.6, CORNER - house.EAST)).name = "Estate_Terrace"
    ground(M, top["Ground"])
    grass(M, top["Ground"], draft)
    trees(lib, top["Trees"])
    lights(top["Light"])
    for k, v in {**interior.OFF, "lamps": .32}.items():
        s[k] = [float(x) for x in v] if np.ndim(v) else float(v)
    s.world = mt.sky_world("Sky_House", srgb("#8FC4E2"), srgb("#D3E8F1"), (1, 1, 1), srgb("#9AA0C8"), .55, "cirrus")
    scene.haze(s, srgb("#A8A6BC"), .0050, 34, .60)
    cams = cameras(s, top["Light"])
    interior.cycles(s, 160)
    interior.develop(s, (1.0, .22, .55))
    return s, cams, bad
