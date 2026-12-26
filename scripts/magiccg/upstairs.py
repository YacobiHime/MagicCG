# -*- coding: utf-8 -*-
"""2階の廊下（参考画像5）と寝室（参考画像6）、3階のホール（モデルにした西洋館の2階ホールにならった部屋）。

階段の2つ目の角が2階の床の高さで、短い通路（hall.passage）が廊下のほぼ中央につながる。
廊下は東西（X方向）に走り、奥（+Y）側に窓が並ぶ。寝室は、廊下の右の奥（正面側）の部屋で、床が1段高い。
3本目の階段は、3階ホールの東の端に着く。3階ホールの北の窓は、2階の廊下の屋根ごしに外を向く。
"""

import math

import numpy as np

from . import furniture as fu
from .hall import CEIL, F2, F3, HX, PASS, PASS_H, R, WELL, Y3, rug
from .kit import Mesh
from .parts import HANDRAIL, OPEN, Wall, bar, bowl_lamp, bracket_iron, corbel, curtain, newel, sweep

CY0, CY1 = PASS[3], 15.45                # 廊下の、手前と奥の壁（y）
CX0, CX1 = -19.0, 13.0                   # 廊下の両端（x）
CH = 3.72                                # 天井の高さ
LX0, LX1, LY0, LY1 = -8.6, -HX, WELL[2], 11.75       # 3階ホール。LY1=奥の窓辺の手前の梁
LN = CY0 - .15                           # 3階ホールの奥（窓）の壁（y）
BED = (7.85, 12.90, 6.98, CY0 - .15)     # 寝室（x0, x1, y0, y1）
BED_DOOR = (9.70, 10.52)                 # 寝室の扉（x）。参考画像5の左手前の扉
JIB = (4.76, 5.46)                       # リネン室へ入る、腰板にまぎれた扉（x）。合体版だけにある
PORCH_DOOR = (7.98, 8.72, 4.12, 6.12)    # 寝室の南の壁から、ガラス屋根のポーチへ出る扉（x0, x1, z0, z1）。合体版だけにある
NORTH_WINDOWS = (-7.60, -5.90, -4.20)    # 3階ホールの奥の窓の中心（x）
FB = F2 + R                              # 寝室の床。下のリビングの天井をよけて、廊下より1段高い


def clip(poly, x0, x1, y0, y1):
    """多角形を長方形で切り抜く"""
    for ax, lim, s in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
        out = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            a, b = s * (p[ax] - lim), s * (q[ax] - lim)
            if a >= 0:
                out.append(p)
            if a * b < 0:
                k = a / (a - b)
                out.append((p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k))
        poly = out
        if len(poly) < 3:
            return None
    return poly


def herringbone(m, mat, x0, x1, y0, y1, z, w=.075, n=6, gap=.0015):
    """矢羽張りの床。板1枚ずつを45°回して並べ、部屋の形に切り抜く"""
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    R = math.hypot(x1 - x0, y1 - y0) / 2 / w + 2 * n
    for r in range(-int(R), int(R) + 1):
        for k in range(-int(R / n) - 1, int(R / n) + 2):
            for a, b, p, q in ((r + 2 * n * k, r, n, 1), (r - 1 + 2 * n * k, r, 1, n)):
                if abs(a) > R + n or abs(b) > R + n:
                    continue
                g = gap / w
                box = [(a + g, b + g), (a + p - g, b + g), (a + p - g, b + q - g), (a + g, b + q - g)]
                poly = clip([(cx + w * (u * c - v * s), cy + w * (u * s + v * c)) for u, v in box], x0, x1, y0, y1)
                if poly:
                    t = m.jitter(.16, .06)
                    m.add([(u, v, z) for u, v in poly], [list(range(len(poly)))], mat, t * (.88 if p > q else 1.06))


def pilaster(w, x, h, W=.6, d=.10, mat="wood_cor", flutes=5, base=.95, cap=.14):
    """縦みぞのある付け柱。cap=柱頭の高さ（0 なら無し）"""
    a, b = x - W / 2, x + W / 2
    w.rect(a, b, 0, h, 0, d, mat, None, .006)
    w.rect(a - .02, b + .02, 0, base, 0, d + .025, mat, None, .008)
    w.rect(a - .03, b + .03, base - .06, base, 0, d + .045, mat, None, .008)
    w.rect(a - .03, b + .03, 0, .18, 0, d + .04, mat, None, .008)
    if cap:
        w.rect(a - .02, b + .02, h - cap, h, 0, d + .03, mat, None, .008)
    for k in range(flutes):
        c = a + W * (k + 1) / (flutes + 1)
        w.rect(c - W * .055, c + W * .055, base + .08, h - cap - .08, d, d + .012, mat, None, .006)


CROWN2 = [(0, -.36), (.030, -.36), (.030, -.325), (.012, -.315), (.012, -.235), (.032, -.215), (.045, -.18), (.10, -.095), (.15, -.055), (.15, -.03), (.175, -.03), (.175, 0)]


# ------------------------------------------------------------------ 廊下
WINDOWS = [10.1 - 3.5 * k for k in range(9)]


def corridor(M, coll):
    m = Mesh(seed=300)
    D = "wood_cor"
    m.box((CX0, CY0, F2 - .05), (CX1, CY1, F2), M["carpet_cor"])
    m.box((CX0, CY0, F2 + CH), (CX1, CY1, F2 + CH + .1), M["ceiling_cor"])
    h = CH - .32
    # 手前の壁（扉の並ぶ側）。壁の座標は x=-X
    n = Wall(m, M, (0, CY0, F2), (-1, 0, 0))
    doors = [BED_DOOR, (-7.95, -7.05), (-11.60, -10.70), (-15.45, -14.55)]
    pa, pb = -PASS[1], -PASS[0]                                  # 階段からの通路の出口
    n.fill(-CX1, -CX0, 0, CH, "plaster_cor", [(-b, -a, 0, 2.22) for a, b in doors] + [(pa, pb, 0, PASS_H)] + ([(-JIB[1], -JIB[0], 0, 2.22)] if "jib" in OPEN else []))
    for a, b in doors:
        n.door(-b, -a, 0, 2.22, "wood_cor_door", rows=((.22, 1.10), (1.26, None)), w=.13, recess=.03, kr=.040, key={BED_DOOR[0]: "bedroom", -7.95: "guest", -11.60: "billiard", -15.45: "bath"}[a])
    piers = [10.89, 7.90, 4.40, .90, -5.55, -9.25, -12.75, -16.60]
    solid = sorted([(-b - .16, -a + .16) for a, b in doors] + [(pa - .19, pb + .19)] + [(-x - .32, -x + .32) for x in piers])
    if "jib" in OPEN:
        solid = sorted(solid + [(-JIB[1], -JIB[0])])
        n.reveal(-JIB[1], -JIB[0], 0, 2.22, OPEN["jib"], D, bottom=False)
        n.rect(-JIB[0], -4.72, 0, .95, 0, .03, D)
    x = -CX1
    for a, b in solid + [(-CX0, -CX0)]:                          # 腰板
        if a - x > .25:
            n.wainscot(x, a, .95, max(1, int(round((a - x) / .75))), D, d=.03, base=.16)
        x = b
    for x in piers:
        pilaster(n, -x, h)
        if x < 9:
            bracket_iron(n, -x, 2.22)
    for a, b in ((pa - .17, pa), (pb, pb + .17)):                # 通路の出口の両脇と上の枠
        n.rect(a, b, 0, PASS_H + .06, 0, .06, D, None, .006)
        n.rect(a - .02, b + .02, 0, .95, 0, .08, D, None, .008)
    n.rect(pa - .19, pb + .19, PASS_H, PASS_H + .10, 0, .08, D, None, .006)
    # 奥の壁（窓の側）。x=X
    f = Wall(m, M, (0, CY1, F2), (1, 0, 0))
    z0, z1, W = 1.02, 3.15, .875
    f.fill(CX0, CX1, 0, CH, "plaster_cor_dark", [(c - W, c + W, z0, z1) for c in WINDOWS])
    for c in WINDOWS:
        a, b = c - W, c + W
        f.reveal(a, b, z0, z1, .20, "paint_sill")
        f.quad(a, b, z0, z1, "win_cor", -.185)
        f.sash(a, b, z0, z1, 3, 3, "paint_sash", .045, .070, -.105, .05)
        f.rect(a - .10, b + .10, z0 - .05, z0, -.02, .085, "paint_sill", None, .008)
    f.wainscot(CX0, CX1, .97, 42, D, d=.03, base=.16)
    for k in range(10):
        x = 11.85 - 3.5 * k
        if CX0 + .3 < x < CX1 - .3:
            if x - .10 > PASS[0] and x - .10 < PASS[1]:          # 通路の正面：玄関ホールから見える細い柱と、帯
                pilaster(f, -2.71, 2.92, .33, .06, flutes=3, cap=0)
                f.strip(WINDOWS[4] + W + .02, WINDOWS[3] - W - .02, 2.90, [(0, 0), (.070, .008), (.078, .03), (.078, .05), (.060, .06), (.060, .15), (.074, .16), (.080, .19), (.070, .21), (0, .22)], D)
                continue
            pilaster(f, x - .10, h, .56, .06)
            bracket_iron(f, x - .26, 2.12)
    for c in WINDOWS:
        fu.radiator(f, c - .70, c - .02, .90, .15, "radiator_white" if c == WINDOWS[0] else "radiator", .04, .08, .085, square=True)
    # 両端
    e = Wall(m, M, (CX0, 0, F2), (0, 1, 0))
    e.fill(CY0, CY1, 0, CH, "plaster_cor")
    e.wainscot(CY0, CY1, .95, 3, D, d=.03, base=.16)
    e.picture(14.05, 14.85, 1.35, 2.35, "gilt", "canvas_lake")
    g = Wall(m, M, (CX1, 0, F2), (0, -1, 0))
    g.fill(-CY1, -CY0, 0, CH, "plaster_cor", [(-14.95, -13.95, 0, 2.22)])
    g.door(-14.95, -13.95, 0, 2.22, "wood_cor_door", w=.15, key="link")
    sweep(m, [(CX0, CY0, F2 + CH), (CX1, CY0, F2 + CH), (CX1, CY1, F2 + CH), (CX0, CY1, F2 + CH)], CROWN2, M[D], closed=True)
    m.to_object("Corridor_Walls", coll)

    m = Mesh(seed=301)
    k = 0
    while 12.80 - 3.45 * k > CX0 + .5:
        x = 12.80 - 3.45 * k
        front = k == 4                                           # 通路の前の灯。玄関ホールから見える（参考画像1）
        bowl_lamp(m, M, -1.63 if front else x, 14.50, F2 + CH, .56 if front else .64, .18)
        k += 1
    m.to_object("Corridor_Lamps", coll)
    m = Mesh(seed=302)
    n.m = m
    n.picture(-6.72, -5.42, 1.12, 2.42, "bronze", "canvas_hall", .08, .06)
    n.picture(3.95, 4.95, 1.20, 2.10, "gilt", "canvas_lake", .07, .05)
    n.picture(-.10, 1.00, 1.20, 2.20, "gilt", "canvas_coast", .07, .05)
    n.picture(13.45, 14.25, 1.25, 2.25, "gilt", "canvas_coast", .07, .05)
    for x, w in ((6.66 if "jib" in OPEN else 6.05, 1.55), (2.65, 1.5), (-.75, 1.5), (-13.70, 1.2)):
        fu.place(m, x, CY0 + .22, 90, F2)
        fu.chest(m, M, w, .30, .48)
    fu.place(m, 8.72, CY0 + .26, 90, F2, .78)
    fu.plant_stand(m, M, 1.0)
    fu.place(m, CX0 + .24, 14.45, 0, F2)
    fu.console(m, M, .95, .38, .80, "wood_side")
    fu.bouquet(m, M, .80, 5)
    m.world()
    m.to_object("Corridor_Furniture", coll)


# ------------------------------------------------------------------ 3階ホールと、階段の吹き抜けの上半分
def pierced_rail(m, M, a, b, h=1.0, mat="wood_hall2"):
    """角穴を並べた透かし板の手すり。a→b は床の上の線（右手の側が室内）"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    w = Wall(m, M, a, b - a)
    p, s = .250, .062
    n = max(1, int(L / p))
    p = L / n
    holes = []
    for k in range(n):
        for q in (-1, 1):
            x = p * (k + .5) + q * .047
            for z in (.735, .245) + ((.641, .339) if k % 2 else ()):
                holes.append((x - s / 2, x + s / 2, z - s / 2, z + s / 2))
    w.fill(0, L, .10, .87, mat, holes, 0)
    w.fill(0, L, .10, .87, mat, holes, -.034)
    for q in holes:
        w.reveal(*q, .034, mat)
    for k in range(n + 1):                                       # 板の継ぎ目の押さえ
        w.rect(max(p * k - .012, 0), min(p * k + .012, L), .10, .87, -.046, .012, mat, None, .004)
    w.rect(0, L, .03, .12, -.062, .028, mat, None, .008)
    w.rect(0, L, .85, .90, -.055, .021, mat, None, .006)
    up = np.array([0, 0, 1.0])
    off = np.cross(up, unit3(b - a)) * .017
    bar(m, a + off + up * h, b + off + up * h, HANDRAIL, M[mat])


def unit3(v):
    return v / np.linalg.norm(v)


def window(w, a, b, c, d, mat):
    """3階ホールの上げ下げ窓：額縁・見込み・桟・窓台"""
    w.reveal(a, b, c, d, .16, mat)
    w.quad(a, b, c, d, "win_well", -.15)
    w.sash(a, b, c, d, 2, [.62, .81], mat, .035, .06, -.08, .045)
    w.casing(a, b, c, d, mat, .10, .03, foot=False)
    w.rect(a - .13, b + .13, c - .06, c, 0, .08, mat, None, .008)


def landing(M, coll):
    m = Mesh(seed=310)
    W, P, PL = "wood_hall2", "wood_panel", "plaster"
    m.box((LX0, LY0, F3 - .30), (LX1 - .02, LN, F3 - .004), M["joint"])
    herringbone(m, M["herringbone"], LX0, LX1, LY0, LN, F3)
    m.box((-HX - .01, LY0, F3 - .30), (-1.80, Y3 + .02, F3 - .004), M["joint"])
    herringbone(m, M["herringbone"], -HX, -1.86, LY0, Y3, F3)
    m.to_object("Landing_Floor", coll)

    m = Mesh(seed=311)
    top = CH
    kw = dict(d=.03, base=.17, field=P, rail=.17)
    # 西の壁：8枚鏡板の扉が2つ
    w = Wall(m, M, (LX0, 0, F3), (0, 1, 0))
    doors = [(5.25, 6.15), (10.35, 11.25)]
    w.fill(LY0, LN, 0, top, PL, [(a, b, 0, 2.15) for a, b in doors])
    x = LY0
    for a, b in doors + [(LN, LN)]:
        e = a - .13 if a < LN else a
        w.wainscot(x, e, 1.20, max(1, int(round((e - x) / .42))), W, **kw)
        x = b + .13
    for a, b in doors:
        w.door(a, b, 0, 2.15, W, rows=((.18, .62), (.72, 1.16), (1.26, 1.62), (1.72, None)), w=.12, d_case=.045, key="balcony" if a < 8 else "study")
    # 南の壁：手すりの突き当たりの角に、欄間付きの扉
    s = Wall(m, M, (0, LY0, F3), (-1, 0, 0))
    da, db, dh, tr = 3.82, 4.70, 2.08, .42
    s.fill(-WELL[1], -LX0, -.40, top, PL, [(da, db, 0, dh + tr + .06)])
    s.door(da, db, 0, dh, W, rows=((.18, .62), (.72, 1.16), (1.26, 1.62), (1.72, None)), w=.12, transom=tr, d_case=.045, key="balcony_s")
    if "balcony_s" not in OPEN:
        s.quad(da, db, 0, dh + tr + .06, "wood_dark", -.12)
    s.wainscot(1.86, da - .13, 1.20, 4, W, **kw)
    s.wainscot(db + .13, -LX0, 1.20, 9, W, **kw)
    Wall(m, M, (0, LY0 - .10, 0), (1, 0, 0)).fill(-HX, -1.69, F3 - .40, CEIL + .02, PL)      # ホールの側から見える裏面
    # 東の壁（吹き抜けの奥）
    e = Wall(m, M, (LX1 - .102, 0, F3), (0, -1, 0))
    e.fill(-LN, -WELL[3], 0, top, PL)
    e.wainscot(-LN, -WELL[3], 1.20, 4, W, **kw)
    # 北の壁：2階の廊下の屋根ごしに外を向く窓が3つ
    nn = Wall(m, M, (0, LN, F3), (1, 0, 0))
    north = [(c - .62, c + .62, 1.50, 2.80) for c in NORTH_WINDOWS]
    nn.fill(LX0, LX1, 0, top, PL, north)
    nn.wainscot(LX0, LX1 - .102, 1.20, 12, W, **kw)
    for q in north:
        window(nn, *q, W)
    # 梁と、溝の付いた持ち送り
    zb = 2.92
    m.box((LX0, LY1, F3 + zb), (LX1, LY1 + .32, F3 + top), M[PL])
    for y, r in ((LY1, (1, 0, 0)), (LY1 + .32, (-1, 0, 0))):
        q = Wall(m, M, (0, y, F3), r)
        a, b = sorted((LX0 * r[0], LX1 * r[0]))
        q.strip(a, b, zb, [(0, 0), (.02, .005), (.02, .035), (.008, .045), (.008, .07), (0, .078)], PL)
        q.strip(a, b, zb + .30, [(0, 0), (.018, .008), (.018, .028), (0, .036)], PL)
    for q, c in ((w, LY1 + .16), (e, -LY1 - .16)):
        corbel(q, c, zb, .22, .62, .30, PL)
        q.rect(c - .11, c + .11, 1.20, zb - .60, 0, .035, PL, None, .006)
    # 吹き抜けの上半分：天窓の屋根に面した大きな窓
    r = Wall(m, M, (WELL[1], 0, 0), (0, -1, 0))
    win = [(-c - .62, -c + .62, CEIL + .42, F3 + 3.29) for c in (5.55, 8.02, 10.50)]
    r.fill(-WELL[3], -WELL[2], CEIL, F3 + top, PL, win)
    for q in win:
        window(r, *q, W)
    r.strip(-WELL[3], -WELL[2], CEIL - .02, [(0, 0), (.03, .01), (.03, .06), (.01, .08), (0, .09)], W)
    q = Wall(m, M, (0, WELL[3], 0), (1, 0, 0))
    q.fill(-HX, WELL[1], CEIL - .02, F3 + top, PL)
    q.strip(-HX, WELL[1], CEIL - .02, [(0, 0), (.03, .01), (.03, .06), (.01, .08), (0, .09)], W)
    m.box((-HX - .10, WELL[3], F3 - .02), (-HX - .002, LN, F3 + top), M[PL])
    # 天井：段の付いた回り縁と、繰形の枠
    c = Wall(m, M, (0, 0, F3 + top), (1, 0, 0), up=(0, -1, 0))
    c.fill(LX0, WELL[1], -LN, -LY0, PL)
    cove = [(0, -.42), (.03, -.42), (.03, -.38), (.015, -.37), (.015, -.30), (.06, -.27), (.06, -.23), (.12, -.17), (.19, -.13), (.19, -.10), (.27, -.10), (.27, -.05), (.34, -.05), (.34, 0)]
    sweep(m, [(LX0, LY0, F3 + top), (WELL[1], LY0, F3 + top), (WELL[1], LY1, F3 + top), (LX0, LY1, F3 + top)], cove, M[PL], closed=True)
    line = [(0, 0), (.006, .022), (.030, .030), (.048, .022), (.054, 0)]
    for o in (.55, .75):
        c.loops(LX0 + o, WELL[1] - o, -LY1 + o, -LY0 - o, line, PL)
    m.lathe([(.34, 0), (.34, -.012), (.30, -.025), (.27, -.016), (.20, -.02), (.17, -.045), (.10, -.05), (.07, -.03), (.001, -.03)], M[PL], (-5.6, 8.1, F3 + top), seg=48)
    m.to_object("Landing_Walls", coll)

    m = Mesh(seed=312)
    y0, y1 = Y3 + .05, WELL[3] - .10
    pierced_rail(m, M, (LX1 + .02, y1, F3), (LX1 + .02, y0, F3))
    m.box((LX1 - .06, y0 - .1, F3 - .05), (LX1 + .09, WELL[3], F3 + .025), M[W], None, .008)
    newel(m, M, LX1 + .02, y0 - .06, F3, F3 + 1.30, .085, W)
    newel(m, M, LX1 + .02, WELL[3] - .07, F3, F3 + 1.30, .085, W)
    m.to_object("Landing_Railing", coll)

    m = Mesh(seed=313)
    s.m = w.m = m
    fu.place(m, -6.75, LY0 + .42, 90, F3)
    fu.bench(m, M, 2.2, W)
    for y, cl in ((7.15, "brocade"), (8.15, "cushion_g"), (9.15, "brocade")):
        fu.place(m, LX0 + .50, y, 0, F3)
        fu.armchair_arts(m, M, .70, .72, "wood_mid", cl)
    fu.place(m, -5.90, LN - .24, -90, F3)                        # 窓辺の小卓と花
    fu.console(m, M, 1.10, .38, .80, "wood_mid")
    fu.bouquet(m, M, .80, 7)
    m.world()
    s.picture(5.15, 6.15, 1.55, 2.30, "gilt", "canvas_lake")
    s.picture(7.05, 7.75, 1.50, 2.45, "gilt", "canvas_coast")
    w.picture(7.65, 8.65, 1.60, 2.35, "gilt", "canvas_lake")
    rug(m, M, -7.10, -4.35, 6.05, 10.17, "rug_red", F3)
    fu.chandelier(m, M, -5.6, 8.1, F3 + CH - .03, .98, (6,), (.40,), (-.02,), .095, "iron_black", "glass_shade", (-.75,))
    m.to_object("Landing_Furniture", coll)


# ------------------------------------------------------------------ 寝室
def bedroom(M, coll):
    x0, x1, y0, y1 = BED
    H = 3.0
    m = Mesh(seed=320)
    m.box((x0, y0, FB - .05), (x1, y1, FB - .003), M["joint"])
    n = 34                                                       # 床板（窓に向かって張る）
    for k in range(n):
        a, b = x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n
        cut = [y0] + sorted(y0 + (y1 - y0) * v for v in m.rng.uniform(.1, .9, 2)) + [y1]
        for c, d in zip(cut, cut[1:]):
            m.add([(b - .0015, c, FB), (b - .0015, d - .002, FB), (a + .0015, d - .002, FB), (a + .0015, c, FB)], [(0, 1, 2, 3)], M["wood_floor"], m.jitter(.13, .04))
    m.to_object("Bedroom_Floor", coll)
    m = Mesh(seed=321)
    P, D = "plaster_bed", "wood_cab"
    base = [(.022, 0), (.022, .11), (.014, .13), (0, .14)]
    e = Wall(m, M, (x1, 0, FB), (0, -1, 0))                        # 東（ベッドの脇。作り付けの戸棚）
    e.fill(-y1, -y0, 0, H, P)
    e.strip(-y1, -y0, 0, base, "wood_dark")
    s = Wall(m, M, (0, y0, FB), (-1, 0, 0))                        # 南（窓）
    wa, wb, wz0, wz1 = -11.765, -10.726, .62, 2.70               # 窓。壁の座標は x=-X
    pd = [(-PORCH_DOOR[1], -PORCH_DOOR[0], PORCH_DOOR[2] - FB, PORCH_DOOR[3] - FB)] if "porch" in OPEN else []
    s.fill(-x1, -x0, 0, H, P, [(wa, wb, wz0, wz1)] + pd)
    for a, b, c, d in pd:                                        # ポーチへ出る扉。床が高いので、踏み段を1つ置く
        s.casing(a, b, c, d, D, .08, .025, foot=False)
        s.reveal(a, b, c, d, OPEN["porch"], D)
        s.rect(a - .10, b + .10, 0, .19, 0, .30, D, None, .010)
        s.rect(a - .08, b + .08, .19, c, 0, .026, D)
    s.strip(-x1, -x0, 0, base, "wood_dark")
    w = Wall(m, M, (x0, 0, FB), (0, 1, 0))
    w.fill(y0, y1, 0, H, P)
    w.strip(y0, y1, 0, base, "wood_dark")
    q = Wall(m, M, (0, y1, FB), (1, 0, 0))
    q.fill(x0, x1, 0, H, P, [(*BED_DOOR, 0, 2.22 - R)])
    q.door(*BED_DOOR, 0, 2.22 - R, D, w=.11, key="bedroom_in")
    q.strip(x0, BED_DOOR[0] - .13, 0, base, "wood_dark")
    q.strip(BED_DOOR[1] + .13, x1, 0, base, "wood_dark")
    m.box((x0, y0, FB + H), (x1, y1, FB + H + .1), M[P])
    sweep(m, [(x0, y0, FB + H), (x1, y0, FB + H), (x1, y1, FB + H), (x0, y1, FB + H)], [(0, -.10), (.02, -.10), (.03, -.06), (.08, -.02), (.08, 0)], M[P], closed=True)
    # 両開きの窓：下は木の腰、上はガラス
    s.reveal(wa, wb, wz0, wz1, .16, D)
    s.quad(wa, wb, wz0, wz1, "win_bed", -.15)
    s.rect(wa, wb, wz0, .80, -.13, -.03, D, None, .006)
    s.rect(wa - .06, wb + .06, wz0 - .05, wz0 + .02, 0, .05, D, None, .008)
    s.casing(wa, wb, wz0, wz1, D, .07, .02, foot=False)
    mid = (wa + wb) / 2
    for a, b in ((wa, mid - .012), (mid + .012, wb)):
        s.sash(a, b, .80, wz1, 1, [.32, .62], D, .022, .058, -.05, .045)
    s.rect(mid - .032, mid + .032, .80, wz1, -.09, -.02, D, None, .008)
    s.rect(mid - .008, mid + .008, 1.05, 1.62, -.02, .0, "brass", None, .003)                  # 上げ落としの錠
    s.rect(mid - .02, mid + .05, 1.28, 1.31, -.02, .015, "brass", None, .003)
    m.to_object("Bedroom_Walls", coll)

    m = Mesh(seed=322)
    yc = y0 + .13                                                # カーテン
    curtain(m, M, (-wa + .28, yc, FB), (-mid + .02, yc, FB), FB + .50, FB + 2.86, "curtain_green", 9, .032, (FB + 1.34, 0, .30), 1, seed=2)
    curtain(m, M, (-wb - .30, yc, FB), (-mid - .02, yc, FB), FB + .44, FB + 2.86, "curtain_green", 9, .032, (FB + 1.34, 0, .30), -1, seed=5)
    m.tube([(-wa + .42, yc, FB + 2.88), (-wb - .42, yc, FB + 2.88)], .016, M["brass_old"], sides=8)
    for x, sg in ((-wa + .15, 1), (-wb - .17, -1)):
        a = np.linspace(0, 2 * np.pi, 21)
        m.tube(np.stack([x + np.cos(a) * .115, yc + np.sin(a) * .065, FB + 1.34 + .02 * np.cos(a) * sg], 1), .016, M["curtain_green"], sides=6)
    m.to_object("Bedroom_Curtains", coll)

    m = Mesh(seed=323)
    e.m = s.m = m
    fu.cabinet_doors(e, -9.85, -8.55, .81, 1.86, D)
    fu.place(m, 12.24, 9.71, 90, FB)
    fu.brass_bed(m, M)
    m.to_object("Bedroom_Bed", coll)
    m = Mesh(seed=324)
    fu.place(m, 12.24, 9.71, 90, FB)
    fu.bedspread(m, M)
    m.world()
    m.to_object("Bedroom_Bedspread", coll)
    m = Mesh(seed=325)
    fu.place(m, 11.03, 8.35, 20, FB)
    fu.round_table(m, M)
    fu.place(m, 10.58, 9.62, 24, FB, .86)
    fu.bentwood_chair(m, M)
    m.world()
    s.m = m
    fu.radiator(s, -10.55, -9.00, .62, .20, "radiator_plum", .05, .09, .112, square=True)
    s.rect(-10.63, -8.89, .63, .665, 0, .30, "wood_dark", None, .006)
    s.rect(-10.67, -8.85, 0, .05, 0, .33, "wood_dark", None, .006)
    m.to_object("Bedroom_Furniture", coll)
