# -*- coding: utf-8 -*-
"""リビング（参考画像7）。玄関ホールの右どなり（外から正面を見て、玄関の右側）。

元絵のカメラの真下を (EX, EY) とし、そこから奥（+X）への距離を a、右（-Y）への距離を s として寸法を読んでいる。
"""

import math

import numpy as np

from . import furniture as fu
from .hall import DOOR_H, DOOR_R, HX
from .kit import Mesh
from .parts import OPEN, Wall, corbel, curtain, fringe, sweep

EX, EY = 4.10, 6.97
X0, X1, Y0, Y1 = HX + .20, 11.77, 1.50, 8.00
H = 3.60                                 # 天井（回り縁の上）
KITCHEN = (10.35, 11.25)                 # 台所への扉（x）。北の壁の奥
FRENCH = (EY - .46, EY + .20, EY + .86)  # サンルームへのガラス扉（y）。手前の端・合わせ目・奥の端
W, WD = "wood_liv", "wood_liv_dark"
at = lambda a, s: (EX + a, EY - s)


def fluted(w, x0, x1, h, d=.13, n=6, mat=W):
    """縦みぞの柱形：台座と柱頭"""
    k = (x1 - x0)
    w.rect(x0, x1, 0, h, 0, d, mat, None, .006)
    w.rect(x0 - .025, x1 + .025, 0, .36, 0, d + .03, mat, None, .008)
    w.rect(x0 - .04, x1 + .04, 0, .16, 0, d + .05, mat, None, .010)
    w.rect(x0 - .012, x1 + .012, .36, .40, 0, d + .015, mat, None, .006)
    w.rect(x0 - .015, x1 + .015, h - .30, h - .27, 0, d + .018, mat, None, .006)
    w.rect(x0 - .025, x1 + .025, h - .06, h, 0, d + .035, mat, None, .008)
    w.rect(x0 + k * .05, x1 - k * .05, .45, h - .35, d, d + .002, mat, .42)                  # みぞの底は暗く
    for i in range(n):
        c = x0 + k * (i + .75) / (n + .5)
        w.rect(c - k * .055, c + k * .055, .46, h - .36, d, d + .030, mat, None, .008)


def cornice(m, M, pts):
    """歯飾りの付いた太い回り縁"""
    z = H
    sweep(m, [(x, y, z) for x, y in pts], [(0, -.46), (.05, -.46), (.06, -.44), (.06, -.42), (.035, -.40), (.035, -.36), (.075, -.35), (.075, -.115), (.10, -.105),
                                           (.16, -.09), (.20, -.06), (.24, -.05), (.24, -.02), (.28, -.02), (.28, 0)], M[WD], closed=True)
    n = len(pts)
    for i in range(n):                                           # 歯飾り
        a, b = np.array(pts[i], float), np.array(pts[(i + 1) % n], float)
        L = np.linalg.norm(b - a)
        t = (b - a) / L
        k = int(round((L - .3) / .215))
        m.frame((*a, z), xaxis=(*t, 0))
        for j in range(k):
            c = .15 + (L - .3) * (j + .5) / k
            m.box((c - .072, .07, -.315), (c + .072, .155, -.15), M[W], m.jitter(.08), .006)
            m.box((c - .045, .15, -.29), (c + .045, .163, -.175), M[WD], None, .003)
        m.world()


def papered(w, x0, x1, holes=(), z0=.70, z1=H - .40):
    """壁紙を張った壁"""
    xs = sorted({x0, x1, *[min(max(v, x0), x1) for h in holes for v in h[:2]]})
    for a, b in zip(xs, xs[1:]):
        zs = [z0] + sorted(v for h in holes if h[0] <= (a + b) / 2 <= h[1] for v in h[2:4]) + [z1]
        for c, d in zip(zs[::2], zs[1::2]):
            if d - c > .01:
                w.quad(a, b, c, d, "wallpaper", uv=True)


def shell(M, coll):
    m = Mesh(seed=400)
    m.add([(X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0)], [(0, 1, 2, 3)], M["rug_living"], uv=np.array([[(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)]]))
    m.to_object("Living_Carpet", coll)

    m = Mesh(seed=401)
    top = H - .42
    wain = dict(d=.025, base=.15, cap=.05)
    # 東の壁（元絵の正面）。壁の座標 x=s
    e = Wall(m, M, (X1, EY, 0), (0, -1, 0))
    s0, s1 = EY - Y1, EY - Y0                                    # -1.03 〜 5.47
    e.fill(s0, s1, 0, H, W, [(-.91, .51, 0, 2.50)], -.02)
    papered(e, s0, .67, [(-1.03, .67, .70, 2.62)])
    e.rect(s0, -.91, 0, 2.62, 0, .03, W, None, .004)
    e.rect(.51, .67, 0, 2.62, 0, .03, W, None, .004)
    e.rect(s0, .67, 2.50, 2.62, 0, .045, W, None, .008)
    french_door(e, -.91, .51, 2.02, 2.50)
    fluted(e, .67, 1.33, top)
    fluted(e, 3.36, 3.96, top)
    e.rect(1.33, 3.36, 0, top, 0, .03, W)                         # 3枚の大きな鏡板
    e.framed(1.33, 3.36, .12, top - .04, [(1.39, 1.78, .78, top - .10), (1.86, 2.76, .78, top - .10), (2.84, 3.30, .78, top - .10),
                                          (1.39, 1.78, .20, .66), (1.86, 2.76, .20, .66), (2.84, 3.30, .20, .66)], W, .035, deep=.03, w=.06)
    papered(e, 3.96, 5.44)
    e.wainscot(3.96, s1, .73, 2, W, **wain)
    band(e, 3.96, 5.44)
    # 南の壁（窓）。壁の座標 x=-a（部屋の中から見て右が手前）
    s = Wall(m, M, (EX, Y0, 0), (-1, 0, 0))
    wins = [(5.29, 6.89), (2.95, 4.55), (.61, 2.21)]
    wz0, wz1 = .52, 2.74
    s.fill(-(X1 - EX), -(X0 - EX), 0, H, W, [(-b, -a, wz0, wz1) for a, b in wins], -.02)
    for a, b in wins:
        window(s, -b, -a, wz0, wz1)
        s.rect(-b, -a, wz1, top, 0, .02, W)
        s.wainscot(-b, -a, wz0, 2, W, d=.02, base=.15, cap=.05)
    for a, b in ((6.95, 7.62), (4.55, 5.29), (2.21, 2.95), (-.13, .61)):
        fluted(s, -b, -a, top, .20, 6)
    # 北の壁（暖炉と、奥に台所への扉）。壁の座標 x=a
    n = Wall(m, M, (EX, Y1, 0), (1, 0, 0))
    a0, a1 = X0 - EX, X1 - EX
    ka, kb = KITCHEN[0] - EX, KITCHEN[1] - EX
    n.fill(a0, a1, 0, H, W, [(ka, kb, 0, DOOR_H)], -.02)
    fluted(n, .62, 1.16, top)
    fluted(n, 3.44, 3.98, top)
    papered(n, a0, .62)
    papered(n, 3.98, a1, [(ka - .12, kb + .12, .70, DOOR_H + .14)])
    band(n, a0, .62)
    band(n, 3.98, a1)
    n.wainscot(a0, .62, .73, 2, W, **wain)
    n.wainscot(3.98, ka - .13, .73, 3, W, **wain)
    n.wainscot(kb + .13, a1, .73, 1, W, **wain)
    n.door(ka, kb, 0, DOOR_H, W, w=.12, recess=.06, knob="l", key="living_kitchen")
    # 西の壁（玄関ホールへの扉）。壁の座標 x=y
    w = Wall(m, M, (X0, 0, 0), (0, 1, 0))
    da, db = DOOR_R
    w.fill(Y0, Y1, 0, H, W, [(da, db, 0, DOOR_H)], -.02)
    papered(w, Y0, Y1, [(da - .12, db + .12, .70, DOOR_H + .14)])
    band(w, Y0, da - .13)
    w.door(da, db, 0, DOOR_H, W, w=.12, recess=.06, key="living_in")
    w.wainscot(Y0, da - .13, .73, 6, W, **wain)
    w.wainscot(db + .13, Y1, .73, 1, W, **wain)
    cornice(m, M, [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)])
    m.to_object("Living_Walls", coll)

    # 天井：額縁の並ぶ縁と、斜めに張った羽目板、中央の白い鏡天井
    m = Mesh(seed=402)
    c = Wall(m, M, (0, 0, H), (1, 0, 0), up=(0, -1, 0))
    o = 1.05
    C, F = "wood_liv_ceil", "wood_liv_frame"
    c.fill(X0, X1, -Y1, -Y0, F, [(X0 + o, X1 - o, -Y1 + o, -Y0 - o)])
    prof = [(0, 0), (.010, .018), (.035, .018), (.05, .006), (.055, 0)]
    for x0, x1, z0, z1, k in ((X0 + .36, X1 - .36, -Y1 + .36, -Y1 + o - .12, 4), (X0 + .36, X1 - .36, -Y0 - o + .12, -Y0 - .36, 4)):
        for i in range(k):
            a, b = x0 + (x1 - x0) * i / k + .05, x0 + (x1 - x0) * (i + 1) / k - .05
            c.loops(a, b, z0, z1, prof, F, cap=F)
    for x0, x1 in ((X0 + .36, X0 + o - .12), (X1 - o + .12, X1 - .36)):
        for i in range(2):
            L0, L1 = -Y1 + o + .05, -Y0 - o - .05
            c.loops(x0, x1, L0 + (L1 - L0) * i / 2 + .04, L0 + (L1 - L0) * (i + 1) / 2 - .04, prof, F, cap=F)
    ax0, ax1, az0, az1 = X0 + o, X1 - o, -Y1 + o, -Y0 - o
    up = -.16                                                    # 羽目板は枠より高い所に張る
    c.loops(ax0 - .07, ax1 + .07, az0 - .07, az1 + .07, [(0, 0), (.01, .045), (.05, .055), (.09, .045), (.10, up - .02)], F)
    i0 = 1.15
    q = [(ax0, az0), (ax1, az0), (ax1, az1), (ax0, az1)]
    r = [(ax0 + i0, az0 + i0), (ax1 - i0, az0 + i0), (ax1 - i0, az1 - i0), (ax0 + i0, az1 - i0)]
    for i in range(4):
        j = (i + 1) % 4
        c.poly([q[i], q[j], r[j], r[i]], C, up)
    c.loops(r[0][0] - .06, r[1][0] + .06, r[0][1] - .06, r[2][1] + .06, [(0, up), (.01, up + .05), (.05, up + .06), (.09, up + .04), (.10, up - .10), (.30, up - .20)], F, cap="plaster")
    m.to_object("Living_Ceiling", coll)


def band(w, x0, x1):
    """壁紙の途中の太い長押"""
    w.rect(x0, x1, 2.36, 2.56, 0, .022, W, None, .004)
    w.strip(x0, x1, 2.54, [(.022, 0), (.05, .012), (.05, .04), (0, .05)], W)
    w.strip(x0, x1, 2.34, [(0, 0), (.032, .008), (.032, .03), (.022, .04)], W)


def french_door(w, x0, x1, h, top):
    """格子ガラスの両開き扉と、小さな手すり子の並ぶ欄間。動かせる扉を別に置くとき（parts.OPEN に登録があるとき）は扉板を作らない"""
    m, M = w.m, w.M
    w.rect(x0, x0 + .05, 0, top, -.10, .02, W, None, .006)
    w.rect(x1 - .05, x1, 0, top, -.10, .02, W, None, .006)
    w.rect(x0, x1, h, h + .09, -.10, .02, W, None, .008)
    w.rect(x0, x1, top - .05, top, -.10, .02, W, None, .008)
    w.quad(x0, x1, h, top, "win_door_liv", -.095)
    n = 17
    w.on()
    za, zb = h + .09, top - .05
    for k in range(n):                                           # ろくろ挽きの小さな手すり子
        x = x0 + .05 + (x1 - x0 - .10) * (k + .5) / n
        L = zb - za
        m.lathe([(.016, 0), (.016, L * .10), (.007, L * .16), (.015, L * .34), (.018, L * .45), (.010, L * .62), (.006, L * .74), (.013, L * .82), (.016, L * .90), (.016, L)], M[W], (x, .045, za), seg=10, tint=1.25)
    m.world()
    mid = (x0 + x1) / 2
    w.rect(x0, x1, -.02, .008, -.10, 0, WD)                      # くつずり
    if "living_sun" in OPEN:
        return
    w.rect(mid - .02, mid + .02, 0, h, -.092, -.075, W)          # 合わせ目の奥をふさぐ
    for a, b, k in ((x0 + .05, mid - .004, "r"), (mid + .004, x1 - .05, "l")):
        w.quad(a, b, 0, h, "win_door_liv", -.095)
        w.sash(a, b, 0, h, 2, [.215, .41, .605, .80], W, .030, .095, -.035, .045)
        w.rect(a + .02, b - .02, 0, .25, -.07, -.032, W, None, .005)
        kx = b - .045 if k == "r" else a + .045
        w.rect(kx - .014, kx + .014, .90, 1.13, -.035, -.026, "brass", None, .003)
        w.rect(kx - .008, kx + .008, .94, 1.09, -.01, .005, "brass", None, .003)
        for z in (.95, 1.08):
            w.rect(kx - .008, kx + .008, z - .008, z + .008, -.035, 0, "brass")


def window(w, x0, x1, z0, z1):
    """両開きの格子窓と、赤いカーテン・金房のバランス"""
    m, M = w.m, w.M
    w.reveal(x0, x1, z0, z1, .14, WD)
    w.quad(x0, x1, z0, z1, "win_liv", -.135)
    mid = (x0 + x1) / 2
    for a, b in ((x0 + .02, mid - .004), (mid + .004, x1 - .02)):
        w.sash(a, b, z0, z1, 2, [.27, .53, .79], WD, .026, .065, -.04, .05)
    w.rect(mid - .035, mid + .035, z0, z1, -.05, -.015, WD, None, .008)
    w.rect(x0 - .03, x1 + .03, z0 - .02, z0 + .03, 0, .10, W, None, .010)
    y = .15
    a, b = w.at(x0 + .02, 0, y), w.at(x1 - .02, 0, y)
    m0 = w.at(mid, 0, y)
    d = (b - a) / np.linalg.norm(b - a)
    zt = 1.30
    curtain(m, M, a - d * .02, m0 + d * .05, .06, 2.86, "curtain_red", 9, .036, (zt, 0, .26), -1, seed=int(abs(x0) * 10))
    curtain(m, M, b + d * .02, m0 - d * .05, .06, 2.86, "curtain_red", 9, .036, (zt, 0, .26), 1, seed=int(abs(x1) * 10) + 3)
    for p, q in ((a, 1), (b, -1)):
        c = p + d * q * .10
        t = np.linspace(0, 2 * np.pi, 19)
        n = np.array([-d[1], d[0], 0])
        m.tube([c + d * math.cos(k) * .115 + n * math.sin(k) * .06 + np.array([0, 0, zt]) for k in t], .011, M["cord"], sides=6)
    # 上の飾り布（バランス）と金の房
    v0, v1 = w.at(x0 - .02, 0, .26), w.at(x1 + .02, 0, .26)
    xs = np.linspace(0, 1, 61)
    P = np.stack([np.stack([v0 + (v1 - v0) * k + np.array([0, 0, z]) - np.cross(w.up, w.r) * (.010 * math.sin(k * 40) + .006 * math.sin(k * 91)) for k in xs]) for z in np.linspace(3.16, 2.78, 5)])
    m.grid(P, M["curtain_red_plain"], None, True, uv=np.stack(np.meshgrid(xs * 1.6, np.linspace(0, .4, 5)), -1))
    for s_ in (x0 - .02, x1 + .02):
        w.rect(s_ - .006, s_ + .006, 2.78, 3.16, 0, .26, "curtain_red_plain")
    fringe(m, M, v0, v1, 2.80, .115, "fringe", .024, 1)


def fireplace(M, coll):
    """木の暖炉棚（元絵の左端に棚の角だけ見える）"""
    m = Mesh(seed=410)
    n = Wall(m, M, (EX + 2.30, Y1, 0), (1, 0, 0))
    h = .90
    D = WD
    d = .60
    n.rect(-.94, .94, .90, H, 0, .56, D)                        # 天井までの煙突の出っ張り
    n.framed(-.94, .94, 1.0, H - .46, [(-.86, .86, 1.12, H - .56)], D, .565, deep=.03, w=.06)
    for a, b in ((-h, -.52), (.52, h)):
        n.rect(a, b, 0, .92, 0, d, D, None, .008)
        n.framed(a + .03, b - .03, .16, .84, [(a + .07, b - .07, .22, .78)], D, d + .004, deep=.018, w=.03)
        n.rect(a - .02, b + .02, 0, .12, 0, d + .03, D, None, .008)
        for x in (a + .10, b - .10):
            corbel(n, x, .92, .10, .20, d + .09, D)
    n.rect(-h, h, .72, .92, 0, d, D, None, .006)
    n.rect(-h - .04, h + .04, .90, .94, 0, d + .06, D, None, .008)
    n.rect(-h - .08, h + .08, .94, .96, 0, d + .09, D, None, .006)
    n.rect(-h - .10, h + .10, .96, 1.00, 0, d + .115, D, None, .010)
    n.rect(-.52, .52, 0, .72, .0, .06, "soot")
    n.rect(-.52, -.40, 0, .72, .06, d - .02, "marble", .8)
    n.rect(.40, .52, 0, .72, .06, d - .02, "marble", .8)
    n.rect(-.40, .40, .60, .72, .06, d - .02, "marble", .8)
    n.rect(-h - .10, h + .10, 0, .03, d, d + .42, "marble", .7, .006)
    f = Wall(m, M, (EX + 2.30, Y1 - .57, 0), (1, 0, 0))
    fu.carved_frame(m, M, f, -.36, .36, 1.35, 2.45, .08, D, "mirror")
    m.to_object("Living_Fireplace", coll)


def furniture(M, coll):
    m = Mesh(seed=420)
    fu.place(m, *at(7.36, 2.32), 180)
    fu.tv_stand(m, M)
    fu.place(m, *at(7.28, 2.30), 180, .59)
    fu.tv_set(m, M, 1.02, .87, .56)
    m.world()
    m.to_object("Living_TV", coll)
    m = Mesh(seed=421)
    fu.place(m, *at(4.30, 2.05), -90)
    fu.low_table(m, M)
    m.world()
    m.to_object("Living_Table", coll)
    for i, (a, s, f, k, w, d, h) in enumerate(((3.81, .69, -90, 1, .84, .72, .765), (2.97, 2.12, -6, 1, .90, .80, .665), (4.78, 3.75, 112, 3, 1.80, .84, .81))):
        m = Mesh(seed=430 + i)
        fu.place(m, *at(a, s), f)
        fu.rococo_seat(m, M, w, d, k, h)
        m.world()
        m.to_object("Living_%s" % ("Sofa" if k > 1 else "Armchair_%d" % (i + 1)), coll)
    m = Mesh(seed=440)
    fu.chandelier(m, M, *at(4.30, 2.05), H + .30, 1.60, (6, 6), (.350, .225), (.10, -.09), .082, "pewter", "tulip_warm", (-.35, -.55))
    m.to_object("Living_Chandelier", coll)
    m = Mesh(seed=441)
    fu.place(m, *at(3.98, -.45), -90)
    fu.floor_lamp(m, M)
    m.world()
    m.to_object("Living_Floor_Lamp", coll)
    m = Mesh(seed=442)
    e = Wall(m, M, (X1, EY, 0), (0, -1, 0))
    fu.octagon(e, 4.52, 1.42, .50)
    n = Wall(m, M, (EX, Y1, 0), (1, 0, 0))
    n.picture(4.55, 5.65, 1.10, 1.95, "gilt", "canvas_lake", .08, .05)
    m.to_object("Living_Pictures", coll)


def build(M, coll):
    shell(M, coll)
    fireplace(M, coll)
    furniture(M, coll)
