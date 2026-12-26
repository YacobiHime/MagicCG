# -*- coding: utf-8 -*-
"""玄関ホール：吹き抜け・階段・暖炉の間・玄関（風除室）。

寸法は参考画像1（夜のホール）の消失点と床の正方形タイルから割り出している。
座標は内観ぜんぶで共通： ホールの中心線が x=0、正面の大窓の壁が y=0、奥が +Y、右（リビング側）が +X、1階の床が z=0。
外観の洋館（mansion.py）では、大きな切妻の中心 x=-13.4 がこの x=0 に当たる。
"""

import math

import numpy as np

from . import furniture as fu
from .kit import Mesh, catmull
from . import parts
from .parts import Wall, balustrade, board, bowl_lamp, bracket_pair, corbel, flight, newel, scroll, soffit, sweep

HX = 3.2                       # ホールの半幅
BACK = 12.6                    # 吹き抜けの奥の壁
ALC = 14.6                     # 暖炉のある奥まりの壁
CEIL = 7.30                    # 吹き抜けの天井
R = .178                       # 蹴上げ
Z1, F2, F3 = 11 * R, 20 * R, 36 * R      # 1つ目の角 1.958 / 2つ目の角＝2階の床 3.56 / 3階の床 6.408
WELL = (-HX, -1.69, 4.4, 11.65)          # 3階へ抜ける天井の開口（x0, x1, y0, y1）
PASS, PASS_H = (-HX, -1.43, BACK, 13.45), 3.00       # 2つ目の角から廊下へ抜ける短い通路（x0, x1, y0, y1）と、その出口の高さ
SKY = (-1.50, 1.48, .42, 11.4)           # 天窓
Y3 = 11.1 - 15 * .27           # 3本目の階段を上りきる位置（y）
DOOR_L, DOOR_R = (5.22, 6.38), (5.98, 7.14)          # 左右の壁の扉（y の範囲）。右がリビング
DOOR_H = 2.05
SCREEN, FRONT = -1.5, -5.1     # ガラスの間仕切り、玄関扉
SIDE_X = 2.30                            # 風除室の左右の壁（x）


# ------------------------------------------------------------------ 共通の小物
def tiles(m, mat, x0, x1, y0, y1, sx, sy, px, py, tint, z=0.0, gap=.003):
    """床のタイルを1枚ずつ。tint(i, j)=色の倍率"""
    V, F, T = [], [], []
    for i in range(math.floor((x0 - px) / sx), math.ceil((x1 - px) / sx)):
        a, b = max(px + i * sx + gap / 2, x0), min(px + (i + 1) * sx - gap / 2, x1)
        for j in range(math.floor((y0 - py) / sy), math.ceil((y1 - py) / sy)):
            c, d = max(py + j * sy + gap / 2, y0), min(py + (j + 1) * sy - gap / 2, y1)
            t = tint(i, j)
            if b - a < .004 or d - c < .004 or t is None:
                continue
            k = len(V)
            q = [(a, c, z), (b, c, z), (b, d, z), (a, d, z)]
            V += q if (i + j) % 2 else q[1:] + q[:1]              # 木目の向きを1枚おきに変える
            F.append((k, k + 1, k + 2, k + 3))
            T.append(np.broadcast_to(t, 3))
    m.add(V, F, mat, np.array(T))


def pier(m, M, x0, x1, y0, y1, z0, z1, mat="wood", base=.44, cap=.32, frame=True, out=.028):
    """台座と柱頭の付いた角柱"""
    v = h = M[mat]
    m.box((x0, y0, z0), (x1, y1, z1), v)
    if base:
        m.box((x0 - out, y0 - out, z0), (x1 + out, y1 + out, z0 + base - .06), v, None, .006)
        for a, b, o in ((base - .06, base - .035, out + .012), (base - .035, base - .02, out * .5), (base - .02, base, out * .25 + .004)):
            m.box((x0 - o, y0 - o, z0 + a), (x1 + o, y1 + o, z0 + b), h, None, .004)
    if cap:
        for a, b, o in ((cap, cap - .018, .012), (cap * .16, 0, out), (cap * .28, cap * .16, out * .55)):
            m.box((x0 - o, y0 - o, z1 - a), (x1 + o, y1 + o, z1 - b), h, None, .004)
    if frame:                                                    # 手前と左右の面の縁取り
        za, zb = z0 + (base or .02) + .05, z1 - (cap or .02) - .05
        for w, a, b in ((Wall(m, M, ((x0 + x1) / 2, y0, 0), (1, 0, 0)), x0 - (x0 + x1) / 2, (x1 - x0) / 2),
                        (Wall(m, M, (x1, (y0 + y1) / 2, 0), (0, 1, 0)), (y0 - y1) / 2, (y1 - y0) / 2),
                        (Wall(m, M, (x0, (y0 + y1) / 2, 0), (0, -1, 0)), (y0 - y1) / 2, (y1 - y0) / 2)):
            if b - a > .16:
                w.loops(a + .035, b - .035, za, zb, [(0, 0), (.004, .006), (.018, .006), (.022, 0)], mat, shade=(1, .8, .7))


def rug(m, M, x0, x1, y0, y1, mat, z=0.0, t=.012):
    m.box((x0, y0, z), (x1, y1, z + t - .001), M[mat], .6)
    m.add([(x0, y0, z + t), (x1, y0, z + t), (x1, y1, z + t), (x0, y1, z + t)], [(0, 1, 2, 3)], M[mat], uv=np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]], float))


CROWN = [(0, -.45), (.028, -.45), (.034, -.43), (.034, -.40), (.016, -.385), (.020, -.35), (.055, -.30), (.13, -.22), (.21, -.16), (.25, -.145), (.25, -.115),
         (.31, -.085), (.34, -.05), (.34, -.03), (.37, -.03), (.37, 0)]          # 太い回り縁
RAIL2 = [(0, -.012), (.012, -.012), (.016, -.004), (.016, .008), (.006, .014), (.006, .040), (.016, .046), (.016, .060), (.010, .066), (0, .066)]   # 二重線の長押
RAIL1 = RAIL2[:4] + [(.006, .016), (0, .016)]


# ------------------------------------------------------------------ 吹き抜けの壁・床・天井
def shell(M, coll):
    m = Mesh(seed=200)
    rng = m.rng
    # 床：正方形の寄木タイルの市松
    m.box((-HX, SCREEN - .05, -.06), (HX, ALC, -.004), M["joint"])

    def tone(i, j):
        k, w = rng.uniform(.88, 1.10), rng.uniform(-.10, .10)
        c = (1, 1, 1) if (i + j) % 2 else (.78, .64, .55)
        return k * c[0] * (1 + w * .5), k * c[1], k * c[2] * (1 - w)
    tiles(m, M["parquet"], -HX, HX, SCREEN, ALC, .462, .462, -.065, 4.67 - .462 * 20, tone)
    m.to_object("Hall_Floor", coll)

    m = Mesh(seed=201)
    P = "plaster"
    # 左右の壁。壁の座標は、左が x=y、右が x=-y
    for sx, right, door, pil in ((-1, (0, 1, 0), DOOR_L, (3.85, 4.98, 6.84)), (1, (0, -1, 0), DOOR_R, (3.85, 5.42, 7.56))):
        w = Wall(m, M, (sx * HX, 0, 0), right)
        L = lambda a, b: tuple(sorted((-sx * a, -sx * b)))
        da, db = L(*door)
        a, b = L(0, BACK)
        holes = [(da, db, 0, DOOR_H)]
        if sx < 0:
            holes.append((*L(WELL[2], WELL[3]), F3, CEIL))       # 3階ホールへの開口
        w.fill(a, b, 0, CEIL, P, holes)
        a, b = L(BACK, ALC)
        w.fill(a, b, 0, 3.26, P)
        a, b = L(SCREEN, 0)
        # 柱形と持ち送り
        for y in pil:
            p, q = L(y - .15, y + .15)
            w.rect(p, q, .17, F3 - .4 if sx < 0 and y > WELL[2] else CEIL - .45, 0, .05, P, None, .004)
            corbel(w, -sx * y, 2.52, .16, .46, .19, P)
        # 二重線の長押：柱形のところで手前へ回り込む
        for z, prof in ((.72, RAIL1), (2.08, RAIL1), (2.23, RAIL1), (3.29, RAIL2), (3.64, RAIL2)):
            for y0, y1 in ((0, door[0] - .16), (door[1] + .16, BACK)) if z < 2.0 else ((0, BACK),):
                if sx > 0 and z < 2.0:
                    y1 = min(y1, 8.35)
                pts = [(y0, 0)]
                for y in pil:
                    if y0 < y - .16 and y + .16 < y1:
                        pts += [(y - .15, 0), (y - .15, .05), (y + .15, .05), (y + .15, 0)]
                pts.append((y1, 0))
                P3 = [(sx * (HX - d), y, z) for y, d in pts]
                sweep(m, P3 if sx > 0 else P3[::-1], prof, M[P])
        # 幅木
        for y0, y1 in ((.55, door[0] - .13), (door[1] + .13, 8.3 if sx > 0 else BACK - .4)):
            p, q = L(y0, y1)
            w.strip(p, q, 0, [(.024, 0), (.024, .125), (.018, .145), (.008, .155), (.008, .17), (0, .175)], "wood_dark")
        for y in pil:
            p, q = L(y - .17, y + .17)
            if not (sx > 0 and y > 8.3):
                w.rect(p, q, 0, .17, 0, .075, "wood_dark", None, .006)
        # 扉・三角のペディメント
        w.door(da, db, 0, DOOR_H, "wood_door", knob="r" if sx < 0 else "l", case=False, recess=.10, key="living" if sx > 0 else "hall_left")
        xm = (da + db) / 2
        w.rect(xm - .40, xm + .40, 2.28, 2.34, 0, .09, P, None, .006)
        w.rect(xm - .38, xm + .38, 2.22, 2.28, 0, .055, P, None, .006)
        w.on()
        m.prism([(xm - .43, 0, 2.34), (xm + .43, 0, 2.34), (xm + .43, 0, 2.365), (xm, 0, 2.53), (xm - .43, 0, 2.365)], (0, -.065, 0), M[P])
        for s in (-1, 1):
            m.beam((xm + s * .46, -.052, 2.365), (xm, -.052, 2.545), .104, .030, M[P], up=(0, 0, 1))
        m.world()
        w.rect(xm - .46, xm + .46, 2.335, 2.365, 0, .105, P, None, .006)
        # 天井の回り縁
        z = CEIL
        if sx > 0:
            sweep(m, [(HX, 0, z), (HX, BACK, z)], CROWN, M["wood_ceil"])
        else:
            sweep(m, [(-HX, WELL[2], z), (-HX, 0, z)], CROWN, M["wood_ceil"])
            sweep(m, [(-HX, BACK, z), (-HX, WELL[3], z)], CROWN, M["wood_ceil"])
    # 奥の壁（吹き抜け側）。左端は廊下への短い通路に開く
    b = Wall(m, M, (0, BACK, 0), (1, 0, 0))
    b.fill(PASS[1], HX, 3.26, CEIL, P)
    b.poly([(-.2, 3.27), (1.70, 1.55), (HX, 1.55), (HX, 3.27)], P)
    sweep(m, [(HX, BACK, 3.29), (-.98, BACK, 3.29)], RAIL2, M[P])
    sweep(m, [(HX, BACK, 3.64), (-.98, BACK, 3.64)], RAIL2, M[P])
    for x0, x1 in ((-1.43, -.98), (1.00, 1.46), (2.80, HX)):
        b.rect(x0, x1, 1.9 if x0 > 2 else 3.0, CEIL - .45, 0, .10, "wood")
        for z, h, d in ((4.17, .04, .125), (4.40, .05, .125), (6.53, .03, .12), (6.80, .06, .135)):
            b.rect(x0 - .012, x1 + .012, z, z + h, 0, d, "wood", None, .006)
        b.rect(x0 - .006, x1 + .006, 3.0, 4.17, 0, .115, "wood")
    pier(m, M, 1.02, 1.48, BACK - .02, BACK + .40, 0, 3.30, "wood", base=.44, cap=.05, frame=False)
    b.rect(-HX, HX, CEIL - .47, CEIL, 0, .085, "wood")                                   # 鏡板の並ぶ帯
    b.strip(-HX, HX, CEIL - .49, [(.085, 0), (.11, .01), (.11, .04), (.09, .055)], "wood")
    b.strip(-HX, HX, CEIL - .06, [(.085, 0), (.12, .02), (.14, .06)], "wood")
    for x0, x1 in ((-2.95, -1.50), (-.90, .92), (1.54, 2.74)):
        b.loops(x0, x1, CEIL - .39, CEIL - .10, [(0, .085), (.004, .095), (.022, .097), (.034, .072)], "wood", cap="wood", shade=(1, 1.1, .4))
    m.to_object("Hall_Walls", coll)

    # 天井：格子天井と天窓
    m = Mesh(seed=202)
    c = Wall(m, M, (0, 0, CEIL), (1, 0, 0), up=(0, -1, 0))        # 見上げ。z=-y
    c.fill(-HX, HX, -BACK, 0, "wood_ceil", [(SKY[0], SKY[1], -SKY[3], -SKY[2]), (WELL[0], WELL[1], -WELL[3], -WELL[2])])
    fr = [(0, 0), (.012, .032), (.018, .037), (.05, .035), (.062, .02), (.09, .018), (.10, .004)]
    for x0, x1, ys in ((1.68, 2.74, (11.65, 8.45, 5.2, 1.95)), (-2.74, -1.68, (4.1, 1.95))):
        for a, bb in zip(ys, ys[1:]):
            c.loops(x0, x1, -a + .03, -bb - .03, fr, "wood_ceil", cap="wood_diag", shade=(1.2, 1.2, 1.1, .4, .8, .4))
    o = .075
    prof = [(0, 0), (.01, .04), (.055, .045), (o - .004, .03), (o, 0)]
    c.loops(SKY[0] - o, SKY[1] + o, -SKY[3] - o, -SKY[2] + o, prof, "wood_ceil")
    sweep(m, [(WELL[0], WELL[2] - o, CEIL), (WELL[1] + o, WELL[2] - o, CEIL), (WELL[1] + o, WELL[3] + o, CEIL), (WELL[0], WELL[3] + o, CEIL)],
          [(i, -d) for i, d in prof], M["wood_ceil"])            # 吹き抜けの縁は、壁のない3方だけ
    zs = CEIL + .20
    c.reveal(SKY[0], SKY[1], -SKY[3], -SKY[2], .22, "wood_ceil")
    c.quad(SKY[0], SKY[1], -SKY[3], -SKY[2], "win_sky", -.215)
    Wall(m, M, (0, SKY[3] - .004, 0), (1, 0, 0)).quad(SKY[0] + .05, SKY[1] - .05, CEIL + .03, zs - .03, "win_sky")     # 奥の見込みが光を受けて白い
    n, k = 24, 61
    ir = M["sash_dark"]
    for i in range(1, n):
        x = SKY[0] + (SKY[1] - SKY[0]) * i / n
        big = i % 8 == 0
        m.box((x - (.030 if big else .008), SKY[2], zs - (.05 if big else .014)), (x + (.030 if big else .008), SKY[3], zs + .01), ir)
    for j in range(1, k):
        y = SKY[2] + (SKY[3] - SKY[2]) * j / k
        big = j % 20 == 0
        m.box((SKY[0], y - (.030 if big else .009), zs - (.05 if big else .014)), (SKY[1], y + (.030 if big else .009), zs + .01), ir)
    m.to_object("Hall_Ceiling", coll)


# ------------------------------------------------------------------ 階段
def stairs(M, coll):
    m = Mesh(seed=210)
    W = H = M["wood"]
    xo = 1.70                                                    # 1本目の手すり側
    # 1本目：右の壁沿いに奥へ。一番下の段だけ広い
    m.box((xo - .10, 8.30, 0), (HX, 8.72, R - .036), H)
    m.box((xo - .125, 8.275, R - .036), (HX, 8.72, R), H, None, .008)
    flight(m, M, (xo, 8.40, 0), (0, 1, 0), (1, 0, 0), 11, R, .26, HX - xo)
    m.box((xo - .02, 11.0, Z1 - .32), (HX, BACK, Z1), H, None, .006)
    p1 = lambda y: R * ((y - 8.40) / .26 + 1)
    a, b = (xo + .03, 8.66, p1(8.66)), (xo + .03, 11.0, p1(11.0))
    string(m, M, a, b, -.42, .06)
    balustrade(m, M, a, b, 1.10, .06)
    s = Wall(m, M, (xo + .012, 0, 0), (0, -1, 0))                 # 側面の羽目板
    s.poly([(-11.2, 0), (-8.66, 0), (-8.66, max(p1(8.66) - .4, .02)), (-11.0, p1(11.0) - .4), (-11.2, p1(11.0) - .4)], "wood_dark")
    s.strip(-11.2, -8.68, 0, [(.03, 0), (.03, .13), (.02, .15), (0, .16)], "wood")
    s.poly([(-10.95, .24), (-9.35, .24), (-9.35, p1(9.35) - .50), (-10.95, p1(10.95) - .50)], "wood", .008)
    r = Wall(m, M, (0, 11.12, 0), (1, 0, 0))
    r.fill(1.58, HX, 0, 1.62, "wood_dark")
    r.loops(1.60, 1.98, .2, 1.5, [(0, 0), (.006, .01), (.02, .008), (.03, -.006)], "wood_dark")
    r.rect(1.56, 1.66, 0, 1.95, 0, .06, "wood")
    # 2本目：奥の壁沿いに左へ
    t2 = .2238
    flight(m, M, (1.64, 11.1, Z1), (-1, 0, 0), (0, 1, 0), 9, R, t2, BACK - 11.1)
    p2 = lambda x: Z1 + R * ((1.64 - x) / t2 + 1)
    a, b = (1.655, 11.12, p2(1.655)), (-.165, 11.12, p2(-.165))
    string(m, M, a, b, -.46, .05)
    balustrade(m, M, a, b, .95, .05)
    w2 = BACK - 11.1
    q0, q1 = np.array([1.70, BACK, p2(1.70) - .456]), np.array([-.20, BACK, p2(-.20) - .456])
    sf = Wall(m, M, q0, (0, -1, 0), up=q1 - q0)                   # 裏板（下向き）
    Ls = np.linalg.norm(q1 - q0)
    sf.quad(0, w2, 0, Ls, "wood_dark")
    for x in (.10, .16, .26, .42, w2 - .20):                      # 手前の縁からの距離
        sf.rect(w2 - x - .035, w2 - x, 0, Ls, 0, .02, "wood", None, .006)
    # 奥の踊り場
    m.box((-HX, 11.1, F2 - .34), (-.20, BACK + .02, F2), H)
    m.box((-HX, 11.06, F2 - .37), (-.17, 11.14, F2 + .03), H, None, .006)
    f = Wall(m, M, (0, 11.06, 0), (1, 0, 0))
    f.strip(-1.82, -.16, F2 - .01, [(0, 0), (.016, .008), (.024, .022), (.024, .040), (0, .046)], "wood")
    f.strip(-1.82, -.16, F2 - .37, [(.0, 0), (.018, .004), (.018, .022), (.008, .032), (0, .034)], "wood")
    f.loops(-1.66, -.36, F2 - .30, F2 - .05, [(0, 0), (.005, .010), (.014, .010), (.02, .002)], "wood")
    u = Wall(m, M, (0, 0, F2 - .371), (1, 0, 0), up=(0, -1, 0))
    u.framed(-HX, -.2, -BACK, -11.1, [(-HX + .1 + k * .72, -HX + .72 + k * .72, -BACK + .15, -11.1 - .15) for k in range(4)], "wood_dark", 0, deep=.025, w=.035)
    a, b = (-1.72, 11.12, F2), (-.395, 11.12, F2)
    balustrade(m, M, a, b, .985, .03)
    # 3本目：左の壁沿いに手前へ、3階まで
    flight(m, M, (-1.82, 11.1, F2), (0, -1, 0), (-1, 0, 0), 16, R, .27, HX - 1.82)
    p3 = lambda y: F2 + R * ((11.1 - y) / .27 + 1)
    a, b = (-1.82, 10.99, p3(10.99)), (-1.82, Y3 + .02, p3(Y3 + .02))
    string(m, M, a, (-1.82, Y3 - .27, p3(Y3 - .27)), -.55, .05)
    balustrade(m, M, a, (-1.82, Y3 + .1, p3(Y3 + .1)), .95, .05, .14)
    zl = lambda y: F2 - .37 + (11.1 - y) * R / .27
    yk = 11.1 - (F3 - .37 - F2 + .37) * .27 / R                  # 裏板が3階の床裏にぶつかる位置
    w3 = HX - 1.80
    soffit(m, M, (-HX, 11.1, zl(11.1)), (-HX, yk, F3 - .37), (1, 0, 0), w3, [(.44, 1.80), (1.92, 3.27), (3.39, 4.74)])
    g = Wall(m, M, (0, 0, F3 - .37), (1, 0, 0), up=(0, -1, 0))
    c = lambda k: (-HX + .1 + k * (w3 - .1) / 3, -HX + (k + 1) * (w3 - .1) / 3)
    rows = [(-yk + .06, -yk + 1.20), (-yk + 1.32, -WELL[2] - .1)]
    g.framed(-HX, -HX + w3, -yk, -WELL[2], [(*c(k), a, b) for k in range(3) for a, b in rows], "wood", 0, deep=.03, w=.04)
    # 3階の床の先（吹き抜けに張り出した部分）
    m.box((-HX, WELL[2], F3 - .36), (-1.78, Y3, F3 - .02), H)
    e = Wall(m, M, (-1.785, 0, 0), (0, 1, 0))
    m.box((-1.86, WELL[2], F3 - .37), (-1.78, Y3 - .1, F3 + .03), H, None, .006)
    e.strip(WELL[2], Y3 - .1, F3 - .01, [(0, 0), (.016, .008), (.024, .022), (.024, .040), (0, .046)], "wood")
    balustrade(m, M, (-1.82, Y3 - .22, F3), (-1.82, WELL[2] + .1, F3), .985, .03)
    # 親柱
    newel(m, M, 1.77, 8.55, R, 1.605)
    newel(m, M, 1.77, 11.1, 0, 3.395)
    newel(m, M, -.28, 11.1, F2 - .40, 4.917, drop=True)
    newel(m, M, -1.82, 11.1, F2 - .37, 4.917)
    newel(m, M, -1.82, Y3 - .10, F3 - .40, F3 + 1.357, drop=True)
    # 踊り場を支える柱（柱頭に唐草）
    pier(m, M, -2.23, -1.81, 11.14, 11.56, 0, F2 - .37, base=.44, cap=.22)
    w = Wall(m, M, (-2.02, 11.14, 0), (1, 0, 0))
    w.on()
    for s_ in (-1, 1):
        for k, (x, z, rr) in enumerate(((.05, 3.085, .042), (.135, 3.085, .034))):
            m.tube(scroll((s_ * x, -.02, z), (s_, 0, 0), (0, 0, 1 if k == 0 else -1), rr, 1.3), .0065, W, sides=6)
        m.tube(catmull([(s_ * .01, -.018, 3.05), (s_ * .05, -.028, 3.13), (s_ * .10, -.018, 3.06), (s_ * .17, -.02, 3.12)], 7), .006, W, sides=6)
    m.world()
    m.to_object("Hall_Stairs", coll)


def string(m, M, a, b, lo, hi):
    """段を隠す側板：上端の押さえ、下端の繰形、面の縁取り"""
    H = M["wood"]
    a, b = np.asarray(a, float), np.asarray(b, float)
    board(m, a, b, lo, hi, .07, H)
    for z0, z1, th, k in ((hi - .012, hi + .022, .115, 1.3), (hi - .035, hi - .012, .092, .7), (lo, lo + .035, .095, 1.2), (lo + .05, lo + .062, .082, 1), (hi - .085, hi - .073, .080, 1),
                          (lo + .16, lo + .172, .078, 1)):
        board(m, a, b, z0, z1, th, H, k)


# ------------------------------------------------------------------ 暖炉の間（階段の下の奥まり）
def alcove(M, coll):
    m = Mesh(seed=220)
    b = Wall(m, M, (0, ALC, 0), (1, 0, 0))
    b.fill(-HX, HX, 0, 3.26, "plaster")
    m.box((-HX, BACK + .02, 3.26), (HX, ALC, 3.5), M["wood_dark"])
    m.box((-HX, BACK - .02, 2.98), (-.25, BACK + .22, 3.30), M["wood"], .9)              # 上の壁を受ける梁
    b.strip(-HX, HX, 3.14, [(0, 0), (.02, .01), (.03, .05), (.05, .08), (.05, .12)], "plaster")
    b.strip(-HX, -1.05, 0, [(.02, 0), (.02, .14), (.012, .16), (0, .17)], "wood_dark")
    b.strip(1.0, HX, 0, [(.02, 0), (.02, .14), (.012, .16), (0, .17)], "wood_dark")
    for x0, x1 in ((-HX, -2.88), (-1.40, -.98), (1.20, 1.70)):
        pier(m, M, x0, x1, ALC - .10, ALC, 0, 3.14, "wood", base=.40, cap=.22, frame=False, out=.02)
    pier(m, M, -HX, -2.79, BACK - .38, BACK + .05, 0, 3.0, "wood", base=.42, cap=.2, frame=False)
    # 煙突の出っ張り
    y = ALC - .26
    c = Wall(m, M, (0, y, 0), (1, 0, 0))
    c.fill(-.98, .97, 0, 3.26, "plaster", [(-.51, .51, 0, .66)])
    for x, r in ((-.98, (0, -1, 0)), (.97, (0, 1, 0))):
        Wall(m, M, (x, (y + ALC) / 2, 0), r).fill(-.13, .13, 0, 3.26, "plaster")
    for x0, x1 in ((-.98, -.68), (.66, .97)):
        c.rect(x0, x1, 1.1, 3.14, 0, .035, "plaster", None, .004)
    c.loops(-.64, .62, 1.16, 3.08, [(0, 0), (.006, .012), (.022, .012), (.028, 0)], "plaster")
    c.strip(-1.0, .99, 3.14, [(0, 0), (.045, .01), (.055, .05), (.075, .08), (.075, .12)], "plaster")
    m.to_object("Hall_Alcove", coll)
    m = Mesh(seed=221)
    c.m = b.m = m
    fu.fireplace(m, M, c)
    fu.carved_frame(m, M, c, -.585, .545, 1.27, 2.64, .185)
    k = Wall(m, M, (0, ALC - .10, 0), (1, 0, 0))
    bracket_pair(k, -1.19, 1.66)
    bracket_pair(k, 1.235, 1.66)
    fu.place(m, -1.62, ALC - .24)
    fu.console(m, M)
    fu.bouquet(m, M, .70, H=.33, r=.15, n=12, tall=1.6)
    m.world()
    m.to_object("Hall_Fireplace", coll)
    m = Mesh(seed=222)
    rug(m, M, -1.40, 1.02, 11.80, 13.70, "rug_hall")
    m.to_object("Hall_Rug", coll)


def passage(M, coll):
    """2つ目の角（2階の床の高さ）から廊下へ抜ける、短い通路。奥に見えるのは廊下の窓側の壁"""
    m = Mesh(seed=225)
    x0, x1, y0, y1 = PASS
    top = 7.20                                                   # 手前の鏡板の帯に隠れる高さ
    m.box((x0, y0, F2 - .05), (x1, y1, F2), M["carpet_cor"])
    m.box((x0, y0 - .03, F2 - .03), (x1, y0 + .05, F2 + .006), M["wood"], None, .004)      # 床の見切り
    for x, r, a, b in ((x0, (0, 1, 0), y0, y1), (x1, (0, -1, 0), -y1, -y0)):
        w = Wall(m, M, (x, 0, 0), r)
        w.fill(a, b, F2, top, "plaster")
        w.strip(a, b, F2, [(.024, 0), (.024, .125), (.018, .145), (.008, .155), (.008, .17), (0, .175)], "wood_dark")
    m.box((x0, y0, top), (x1, y1, top + .1), M["plaster"])
    m.box((x0, y1 - .10, F2 + PASS_H), (x1, y1 - .004, top + .05), M["plaster"])           # 廊下への開口の上の壁
    m.to_object("Hall_Passage", coll)


# ------------------------------------------------------------------ 正面側：大窓・柱・間仕切り・風除室・玄関扉
def front(M, coll):
    m = Mesh(seed=230)
    D = "wood_dark"
    f = Wall(m, M, (0, 0, 0), (-1, 0, 0))                         # 振り返って見る壁。x=-X
    win = [(k * .994 - .38, k * .994 + .38, 3.88, 6.60) for k in range(-2, 3)]
    f.fill(-HX, HX, 3.27, CEIL, "wood_front", win)
    for x0, x1, z0, z1 in win:
        f.reveal(x0, x1, z0, z1, .20, "wood_front")
        f.quad(x0, x1, z0, z1, "win_hall", -.18)
        f.rect(x0, x1, z0 - .05, z0, 0, .06, "wood_front", None, .008)
        f.loops(x0 - .055, x1 + .055, z0 - .05, z1 + .055, [(0, 0), (.006, .03), (.04, .03), (.055, .008)], "wood_front")
        for a, b, c, d in ((x0, x0 + .03, z0, z1), (x1 - .03, x1, z0, z1), (x0, x1, z0, z0 + .03), (x0, x1, z1 - .03, z1)):
            f.rect(a, b, c, d, -.17, -.13, "wood_front")
    for k in range(-2, 2):                                       # 窓の間の付け柱
        x = (k + .5) * .994
        f.rect(x - .045, x + .045, 3.7, 6.72, 0, .05, "wood_front", None, .008)
    for s in (-1, 1):
        a, b = sorted((s * 2.50, s * 3.16))
        f.rect(a, b, 3.66, 6.80, 0, .10, "wood_front", None, .006)
        f.loops(a + .06, b - .06, 3.95, 6.60, [(0, .10), (.008, .112), (.024, .110), (.034, .09)], "wood_front", cap="wood_front")
    f.rect(-HX, HX, CEIL - .50, CEIL, 0, .12, "wood", .8)
    f.strip(-HX, HX, CEIL - .50, [(.12, 0), (.16, .02), (.16, .06), (.13, .08), (.15, .30), (.24, .38), (.28, .42), (.28, .50)], "wood", .8)
    # 窓の下の太い梁
    f.rect(-HX, HX, 3.27, 3.64, -.3, .14, "wood")
    f.strip(-HX, HX, 3.56, [(.14, 0), (.19, .02), (.20, .05), (.20, .08), (.16, .10), (0, .11)], "wood")
    f.strip(-HX, HX, 3.36, [(.14, 0), (.158, .006), (.158, .024), (.14, .03)], "wood")
    f.strip(-HX, HX, 3.27, [(.14, 0), (.165, .006), (.165, .03), (.14, .036)], "wood")
    for s in (-1, 1):
        a, b = sorted((s * 2.545, s * HX))
        pier(m, M, a, b, .0, .55, 0, 3.27, "wood", base=.52, cap=.20)
        f.fill(*sorted((s * 2.50, s * (HX + .3))), 0, 3.4, D, d=-.02)                       # 柱の裏のすき間をふさぐ
    # 間仕切りまでの奥まり
    for s, r in ((-1, (0, 1, 0)), (1, (0, -1, 0))):
        w = Wall(m, M, (s * 2.515, 0, 0), r)
        a, b = sorted((-s * SCREEN, 0))
        w.fill(a, b, 0, 3.45, "plaster_lav")
        w.wainscot(a, b, .68, 2, D, d=.02, base=.14)
        a, b = sorted((s * 1.85, s * 2.53))
        pier(m, M, a, b, SCREEN, SCREEN + .07, 0, 3.45, D, base=.46, cap=.18)
    m.box((-2.56, SCREEN, 3.45), (2.56, .1, 3.6), M[D])
    # ガラスの間仕切り
    g = Wall(m, M, (0, SCREEN, 0), (-1, 0, 0))
    side = [(s * a, s * b) for s in (-1, 1) for a, b in ((1.03, 1.645),)]
    panes = [(*sorted(p), z0, z1) for p in side for z0, z1 in ((.15, 1.13), (1.31, 2.40), (2.70, 3.22))]
    panes += [(*sorted((s * .12, s * .79)), 2.70, 3.22) for s in (-1, 1)]
    holes = panes + [(-.91, .91, 0, 2.56)]
    g.fill(-1.86, 1.86, 0, 3.46, D, holes)
    g.fill(-1.86, 1.86, 0, 3.46, D, holes, d=-.10)
    for h in holes:
        g.reveal(*h, .10, D, bottom=h[2] > .01)
    for x0, x1, z0, z1 in panes:
        g.loops(x0 - .03, x1 + .03, z0 - .03, z1 + .03, [(0, 0), (.004, .014), (.018, .014), (.030, -.012)], D)
        g.quad(x0, x1, z0, z1, "glass_pane", -.05)
        if z1 < 2.6:
            etched(g, x0 + .035, x1 - .035, z0 + .035, z1 - .035, -.046)
    for x0, x1 in ((-.95, -.91), (.91, .95)):
        g.rect(x0, x1, 0, 2.56, 0, .02, D, None, .006)
    g.rect(-.95, .95, 2.56, 2.60, 0, .02, D, None, .006)
    m.to_object("Entrance_Screen", coll)

    # 風除室
    m = Mesh(seed=231)
    X = SIDE_X
    rng = m.rng
    m.box((-X, FRONT, -.06), (X, SCREEN, -.004), M["joint"])
    tone = lambda k: lambda i, j: rng.uniform(.9, 1.06) if (i + j) % 2 == k else None
    for k, mat in enumerate(("tile_white", "tile_black")):
        tiles(m, M[mat], -X, X, FRONT, SCREEN - .005, .29, .29, -.145, SCREEN - .29 * 20, tone(k))
    for s, r in ((-1, (0, 1, 0)), (1, (0, -1, 0))):
        w = Wall(m, M, (s * X, 0, 0), r)
        a, b = sorted((-s * FRONT, -s * SCREEN))
        d0, d1 = sorted((-s * -3.95, -s * -3.05))
        w.fill(a, b, 0, 3.5, "plaster_lav", [(d0, d1, 0, 2.05)])
        w.door(d0, d1, 0, 2.05, D, w=.10, key="side_l" if s < 0 else "side_r")
        w.wainscot(a, d0 - .11, .68, 2, D, d=.02, base=.14)
        w.wainscot(d1 + .11, b, .68, 2, D, d=.02, base=.14)
    m.box((-X, FRONT, 3.5), (X, SCREEN, 3.6), M["plaster"])
    for y in (-2.35, -4.35):                                     # 天井の梁
        m.box((-X, y - .09, 3.38), (X, y + .09, 3.5), M["plaster"], None, .012)
    for x in (-1.05, 1.05):
        m.box((x - .09, FRONT, 3.38), (x + .09, SCREEN - .05, 3.5), M["plaster"], None, .012)
    k = Wall(m, M, (0, SCREEN - .10, 0), (1, 0, 0))
    for s in (-1, 1):
        k.fill(*sorted((s * 1.86, s * X)), 0, 3.5, "plaster_lav")
    dome(m, M, 0, -3.35, 3.5, .74)
    # 玄関扉
    w = Wall(m, M, (0, FRONT, 0), (-1, 0, 0))
    W2, Hd, rf, zf = 1.125, 2.20, .86, 2.38
    w.fill(-1.42, 1.42, 0, 3.5, D, [(-W2, W2, 0, Hd), (-rf - .05, rf + .05, zf, zf + rf + .05)])
    for s in (-1, 1):
        w.fill(*sorted((s * 1.42, s * X)), 0, 3.5, "plaster_lav", tint=.30)
        w.rect(*sorted((s * 1.38, s * 1.46)), 0, 3.5, 0, .03, D, None, .006)
    w.casing(-W2, W2, 0, Hd, D, .10, .04)
    w.reveal(-W2, W2, 0, Hd, .06, D, bottom=False)
    w.rect(-W2, W2, -.02, .010, -.09, 0, D)                      # くつずり
    a = np.linspace(0, math.pi, 33)
    w.on()
    V = [(-math.cos(q) * rf, 0, zf + math.sin(q) * rf) for q in a] + [(-(rf + .05) if q < math.pi / 4 else (rf + .05) if q > 3 * math.pi / 4 else -math.cos(q) / max(math.sin(q), .7) * (rf + .05) * .999, 0,
                                                                       zf + (rf + .05) * min(1, math.sin(q) / max(abs(math.cos(q)), 1e-6))) for q in a]
    m.add(V, [(i, i + 1, i + 34, i + 33) for i in range(32)], M[D])
    m.world()
    fanlight(w, 0, zf, rf)
    w.quad(-rf - .05, rf + .05, zf, zf + rf + .05, "win_door", -.10)
    if "front" not in parts.OPEN:
        for s in (-1, 1):
            front_leaf(w, s)
        w.rect(-.02, .02, 0, Hd, -.05, -.03, D, None, .006)
    m.to_object("Entrance_Porch", coll)
    m = Mesh(seed=232)
    fu.place(m, -1.55, -2.55, 25)
    fu.porch_chair(m, M)
    fu.place(m, 1.55, -2.65, 160)
    fu.porch_chair(m, M)
    m.world()
    m.to_object("Entrance_Chairs", coll)


def front_leaf(w, s, W2=1.125, Hd=2.20, D="wood_dark"):
    """玄関扉の片側。s=-1/1 で壁の座標の左右。室内の面が d=-.05、ガラスが d=-.10"""
    x0, x1 = sorted((s * .006, s * W2))
    gx = sorted((s * .20, s * 1.035))
    gz = (1.13, 2.06)
    pn = (*sorted((s * .17, s * 1.0)), .23, .86)
    w.fill(x0, x1, 0, Hd, D, [(*gx, *gz), pn], d=-.05)
    w.panel(*pn, D, -.05, .02, .035)
    w.loops(gx[0] - .035, gx[1] + .035, gz[0] - .035, gz[1] + .035, [(0, -.05), (.004, -.03), (.020, -.03), (.035, -.06)], D)
    w.quad(gx[0] - .03, gx[1] + .03, gz[0] - .03, gz[1] + .03, "win_door", -.10)
    ring_grid(w, *gx, *gz, 4, 4)
    w.knob(s * .075, .98, -.05)


def etched(w, x0, x1, z0, z1, d, mat="etch"):
    """ガラスの縁の、切り欠きのある飾り線"""
    c, e = .055, .006
    p = [(x0 + c, z0), (x1 - c, z0), (x1 - c, z0 + c * .5), (x1 - c * .5, z0 + c * .5), (x1 - c * .5, z0 + c), (x1, z0 + c), (x1, z1 - c), (x1 - c * .5, z1 - c),
         (x1 - c * .5, z1 - c * .5), (x1 - c, z1 - c * .5), (x1 - c, z1), (x0 + c, z1), (x0 + c, z1 - c * .5), (x0 + c * .5, z1 - c * .5), (x0 + c * .5, z1 - c),
         (x0, z1 - c), (x0, z0 + c), (x0 + c * .5, z0 + c), (x0 + c * .5, z0 + c * .5), (x0 + c, z0 + c * .5)]
    for (a, b), (c_, d_) in zip(p, p[1:] + p[:1]):
        w.rect(min(a, c_) - e / 2, max(a, c_) + e / 2, min(b, d_) - e / 2, max(b, d_) + e / 2, d, d + .002, mat)
    n = int((z1 - z0) / .16)
    for k in range(1, n):                                        # 縁の小さな刻み
        z = z0 + (z1 - z0) * k / n
        for x, s in ((x0, 1), (x1, -1)):
            a, b = sorted((x, x + s * .022))
            w.rect(a, b, z - .012, z + .012, d, d + .002, mat)


def ring_grid(w, x0, x1, z0, z1, nx, nz, mat="iron_black"):
    """玄関扉の、丸の並ぶ格子"""
    m, mt = w.m, w._m(mat)
    cx, cz = (x1 - x0) / nx, (z1 - z0) / nz
    a = np.linspace(0, 2 * np.pi, 25)
    w.on()
    for i in range(nx):
        for j in range(nz):
            c = np.array([x0 + cx * (i + .5), 0, z0 + cz * (j + .5)])
            m.tube(np.stack([c[0] + np.cos(a) * cx * .425, np.full(25, .075), c[2] + np.sin(a) * cz * .425], 1), .0175, mt, sides=6)
    for i in range(nx + 1):
        for j in range(nz + 1):
            c = (x0 + cx * i, z0 + cz * j)
            m.tube(np.stack([c[0] + np.cos(a[::3]) * .026, np.full(9, .075), c[1] + np.sin(a[::3]) * .026], 1), .0115, mt, sides=5)
    for i in range(nx + 1):
        for j in range(nz):
            m.tube([(x0 + cx * i, .075, z0 + cz * j + .026), (x0 + cx * i, .075, z0 + cz * (j + 1) - .026)], .006, mt, sides=5)
    for j in range(nz + 1):
        for i in range(nx):
            m.tube([(x0 + cx * i + .026, .075, z0 + cz * j), (x0 + cx * (i + 1) - .026, .075, z0 + cz * j)], .006, mt, sides=5)
    m.world()


def fanlight(w, x, z, r, mat="iron_black"):
    """半円の透かし窓：花びらの放射と、丸の並ぶ縁"""
    m, mt = w.m, w._m(mat)
    P = lambda q, a, d=.075: (x - math.cos(a) * q, d, z + math.sin(a) * q)
    arc = np.linspace(0, math.pi, 37)
    w.on()
    for q, t in ((r * .975, .024), (r * .80, .014), (r * .60, .014), (r * .565, .008), (r * .15, .018), (r * .07, .012)):
        m.tube([P(q, a) for a in arc], t, mt, sides=6)
    m.tube([P(r, 0), P(r, math.pi)], .018, mt, sides=6)
    th = np.linspace(0, 2 * np.pi, 17)

    def petal(a, q0, q1, wd, t):
        pts = []
        for h in th:
            q = (q0 + q1) / 2 - math.cos(h) * (q1 - q0) / 2
            pts.append(P(q, a + math.sin(h) * wd * (.55 + .45 * (q - q0) / (q1 - q0)) / q))
        m.tube(pts, t, mt, sides=5)
    n = 15
    for k in range(n):
        petal(math.pi * (k + .5) / n, r * .17, r * .555, r * .052, .0105)
    n = 21
    for k in range(n):
        petal(math.pi * (k + .5) / n, r * .615, r * .785, r * .038, .0095)
    n = 19
    for k in range(n):
        a0 = math.pi * (k + .5) / n
        c = P(r * .893, a0)
        m.tube([(c[0] + math.cos(h) * r * .068, c[1], c[2] + math.sin(h) * r * .068) for h in th], .0125, mt, sides=5)
    m.world()


def dome(m, M, x, y, zc, r):
    """風除室の天井の、溝のあるガラスの丸い灯"""
    seg, n = 72, 9
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = []
    for i in range(n):
        f = i / (n - 1) * math.pi / 2 * .98
        rr = r * math.cos(f) * (1 + .03 * np.cos(ang * 18))
        V.append(np.stack([x + rr * np.cos(ang), y + rr * np.sin(ang), zc - .03 - r * .36 * math.sin(f) * (1 + .05 * np.cos(ang * 18))], 1))
    m.add(np.concatenate(V), [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(n - 1) for j in range(seg)], M["glass_dome"], np.tile(.62 + .38 * np.cos((ang + np.pi / seg) * 18), n - 1), True)
    m.lathe([(r * 1.06, -.05), (r * 1.08, -.03), (r * 1.06, 0), (r * .96, 0), (r * .98, -.05), (r * 1.06, -.05)], M["brass_old"], (x, y, zc), seg=48)
    m.lathe([(.001, -.05), (.018, -.04), (.012, -.02), (.03, -.012), (.03, 0)], M["brass_old"], (x, y, zc - .03 - r * .37), seg=14)


# ------------------------------------------------------------------ 置き家具
def props(M, coll):
    m = Mesh(seed=240)
    fu.place(m, -HX + .06, 8.64, 0)
    fu.longcase_clock(m, M)
    m.world()
    m.to_object("Hall_Clock", coll)
    m = Mesh(seed=241)
    w = Wall(m, M, (-HX, 0, 0), (0, 1, 0))
    fu.radiator(w, 10.45, 11.65, .86, .24, "radiator", .05)
    m.box((-HX + .02, 10.33, 0), (-HX + .36, 11.78, .012), M["marble"], .5)
    m.to_object("Hall_Radiator", coll)
    m = Mesh(seed=242)
    w.m = m
    w.picture(1.18, 2.12, .58, 1.74, "gilt", "canvas_coast")
    w.picture(2.50, 3.18, 1.06, 1.90, "frame_black", "canvas_hall")
    q = Wall(m, M, (HX, 0, 0), (0, -1, 0))
    q.picture(-1.98, -1.02, .98, 1.80, "gilt", "canvas_lake")
    m.to_object("Hall_Pictures", coll)


def day_props(M, coll):
    """昼のホールだけに置く小卓（参考画像3）"""
    m = Mesh(seed=245)
    fu.place(m, 1.40, 7.78, -80)
    fu.side_table(m, M)
    m.world()
    m.to_object("Hall_Side_Table", coll)


def build(M, coll):
    shell(M, coll)
    stairs(M, coll)
    alcove(M, coll)
    front(M, coll)
    props(M, coll)
