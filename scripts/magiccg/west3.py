# -*- coding: utf-8 -*-
"""3階の西と、その上：書斎・画室・屋根裏の物置・塔の部屋（イメージ画像がないので、建物に合わせた推定）。

3階ホールの奥の扉から書斎へ入り、その先の左の棟が画室。書斎の奥の階段が大屋根の裏の物置へ、
物置の中のらせん階段が、四方に窓のある塔の部屋へ続く。3階ホールのほかの2つの扉は、外のバルコニーへ出る。
"""

import math

import numpy as np

from . import furniture as fu
from . import house as hs
from . import period as pd
from . import plan as pl
from . import props as pr
from . import rooms
from .back import guard, kitchen_table
from .kitchen import crock, local
from .parts import Wall
from .rooms import FOUR, Room, boards, leaf, planks, split, under, well

ROWS = ((.18, .62), (.72, 1.16), (1.26, 1.62), (1.72, None))                    # 3階ホールの扉と同じ割り付け
UNDER = .35                                                                     # 屋根の面から、部屋の側の天井までの厚さ


def study(M, coll):
    """書斎：黒い樫の羽目板と格天井に、くすんだ緑のダマスク。暖炉の前の袖椅子と、大きな机。奥に屋根裏への階段"""
    r = Room(M, coll, "Study", pl.STUDY, 1200)
    W = r.pelmet = "wood_jac"
    r.rose = None
    r.door(r.E, *pl.D_STUDY, W, 2.15)
    r.door(r.W, *pl.D_ATELIER, W, 2.05, .30)
    leaf("Door_Study", "x", r.x1, *pl.D_STUDY, r.z, 2.15, -1, "a", (W, "wood_hall2"), ROWS, 86)
    leaf("Door_Atelier", "x", pl.ATELIER[0][1], *pl.D_ATELIER, r.z, 2.05, -1, "a", ("wood_oak", W), FOUR, 86)
    r.window(r.S, *pl.WIN_STUDY[0], W, 2, (.34, .68), drape="curtain_moss", lead=(.68, 1))
    r.window(r.N, *pl.WIN_REAR3[0], W, 2, (.5,), sill=.05, lead=(0, 1))
    dado = dict(h=1.10, mat=W, pitch=.42, tiers=2)
    b = r.breast(r.W, 9.96, 11.80, .32, "paper_study", None, W, W, pd.mouth(1.54, 1.20), dado, 1.54)
    r.finish("paper_study", dado, None, floor=boards(M, "floor_old", r, "y", .17), trim=W, papered=True, ceil="plaster_ceil", hole=pl.WELL3)
    pd.overdoor(r.W.w, *r.W.span(*pl.D_ATELIER), 2.05, W, False)
    m = r.m
    well(m, M, pl.WELL3, r.z + r.H, pl.FA, M["plaster_buff"], W)
    xa, n, t = pl.STAIR3
    pr.stair(m, M, (xa, r.y1 - .02, r.z), (-1, 0, 0), (0, -1, 0), n, (pl.FA - r.z) / n, t, .88, W, .88, string=W, top=.66)
    r.save("Stairs")
    pd.coffer(r, 4, 4, W, "ceil_gilt", .16, .16, area=(r.x0, r.x1, r.y0, pl.WELL3[2] - .08))
    r.save("Ceiling")
    m = b.m = r.m
    p = pd.hearth(b, 1.54, 1.20, W, "tile_bottle", slab="encaustic_brown")
    pd.overmantel(b, 1.54, 1.20, 1.55, W, mirror="canvas_hall")
    b.on()
    pd.garniture(m, M, 0, -.15, 1.245, 1, 1.4)
    m.world()
    r.save("Fireplace")
    r.glow(p, 7, None, "#FF8A3C")
    m = r.m
    w, e, s = r.W.w, r.E.w, r.S.w
    pr.bookcase(w, 9.18, 9.94, 2.75, .32, W, 1, seed=21)
    pr.bookcase(e, *r.E.span(7.05, 10.15), 2.75, .34, W, 3, seed=22)
    pr.bookcase(s, *r.S.span(-13.85, -11.75), 2.75, .34, W, 2, seed=23)
    r.save("Bookcases")
    m = r.m
    fu.place(m, -11.00, 9.00, 90, r.z)
    pr.desk(m, M, 1.85, .92, .77, W, "leather_green")
    r.oil(m, -.62, .02, .77, .50, shade="oil_shade_green", dome=True)
    pr.papers(m, M, .05, .10, .772, 6, 31)
    pr.inkwell(m, M, .42, -.12, .772)
    pr.pile(m, M, .70, .05, .77, 5, 32, 15)
    pr.pile(m, M, -.25, -.26, .77, 2, 33, 70)
    fu.place(m, -11.00, 8.02, 90, r.z)
    pr.dining_chair(m, M, W, "leather_red", True)
    r.put(m, "Desk")
    m = r.mesh(2)
    for y, f in ((9.62, 140), (11.70, 214)):
        fu.place(m, -12.35, y, f, r.z)
        pd.wing_chair(m, M, "leather_red", W)
    fu.place(m, -9.95, 11.35, -150, r.z)
    pr.globe_stand(m, M)
    fu.place(m, -12.95, 7.95, 0, r.z)
    pr.pile(m, M, -.25, .1, 0, 6, 41, 12)
    pr.pile(m, M, .05, .05, 0, 4, 42, -20)
    fu.place(m, -13.68, 7.45, 0, r.z)
    fu.console(m, M, .42, .42, .74, W)
    r.oil(m, 0, 0, .74, .46)
    r.put(m, "Chairs")
    m = r.mesh(3)
    w.m = e.m = m
    e.picture(*r.E.span(11.6, 12.25), 1.45, 2.15, "gilt", "canvas_gent", .06)
    r.put(m, "Pictures")
    r.rug(-12.85, -9.45, 7.75, 10.35, "rug_lib", True)
    r.lamps([("gas5", -11.4, 9.55, 1.0)], 100)
    r.fill(34)


def atelier(M, coll):
    """画室：左の棟の3階。三方に窓のある、梁の太い部屋。壁いっぱいに額を掛け、鋳物のストーブを置く。奥は一段高い小上がり（下が2階の廊下）"""
    r = Room(M, coll, "Atelier", pl.ATELIER, 1220)
    W, B = "wood_oak", "wood_jac"
    yd, zd = pl.DAIS
    r.door(r.E, *pl.D_ATELIER, W, 2.05, .30)
    for q in pl.WIN_WING3:
        r.window(r.S, *q, W, 2, (.34, .68), light=.5, lead=(.68, 1))
    for q in pl.WIN_WEST3:
        r.window(r.W, *q, W, 2, (.34, .68), light=.35, lead=(.68, 1))
    for q in pl.WIN_NORTH3:
        r.window(r.N, *q, W, 2, (.5,), light=.5)
    h = zd - r.z
    for sd in (r.W, r.E):                                                        # 小上がりの下には壁を作らない
        sd.doors.append((*sd.span(yd, r.y1), -.1, h - .02))
    r.N.doors.append((*r.N.span(r.x0, r.x1), -.1, h - .02))
    r.finish("plaster_olive", dict(h=.92, mat=W, pitch=.46), None, W, floor=lambda m: planks(m, M["floor_scrub"], r.x0, r.x1, r.y0, yd, r.z, "y", .18), trim=W, ceil="boards_dark")
    pd.beams(r, 8, "x", B, .24, .19)
    r.save("Beams")
    m = r.m
    planks(m, M["floor_scrub"], r.x0, r.x1, yd - .03, r.y1, zd, "x", .17)
    m.box((r.x0, yd - .03, r.z), (r.x1, yd, zd - .012), M[B], .9)
    m.box((r.x0, yd - .055, zd - .10), (r.x1, yd - .028, zd + .004), M[W], None, .006)
    n, w_, t = 6, 1.10, .26
    xa = r.x1 - .12
    pr.stair(m, M, (xa, yd - .03 - (n - 1) * t, r.z), (0, 1, 0), (-1, 0, 0), n, h / n, t, w_, W, w_, string=W, top=.98)
    guard(m, M, (xa - w_ - .06, yd + .02), (r.x0 + .05, yd + .02), zd)
    r.save("Dais")
    m = r.m
    fu.place(m, -17.05, 7.15, -35, r.z)
    pr.easel(m, M)
    fu.place(m, -16.35, 5.15, -120, r.z)
    pr.easel(m, M, 1.75, "canvas_birch", .50, .68, .80)
    fu.place(m, -16.55, 6.25, 130, r.z)
    pr.stool(m, M, .17, .52, W)
    r.save("Easels")
    m = r.m
    pr.canvases(r.E.w, -10.6, 5, 2)
    pr.canvases(r.E.w, -6.3, 4, 5)
    fu.place(m, -18.55, 7.75, 0, r.z)                                            # 絵の具の台
    kitchen_table(m, M, 1.5, .62, .80)
    g = np.random.default_rng(8)
    cols = ("book_r", "book_y", "book_navy", "book_green", "petal_cream", "book_rust", "book_teal", "book_black", "petal_yellow")
    for k in range(18):
        with local(m, (g.uniform(-.65, .15), g.uniform(-.22, .22), .812), g.uniform(0, 360)):
            m.tube([(0, 0, 0), (.055, 0, 0)], [.011, .009], M["tin"], sides=8)
            m.tube([(.055, 0, 0), (.066, 0, 0)], .007, M[cols[k % 9]], sides=8)
            m.box((.008, -.0115, -.004), (.04, .0115, .0117), M[cols[k % 9]])
    a = np.linspace(0, 2 * np.pi, 33)[:-1]                                       # パレット
    m.add(np.stack([.44 + .17 * np.cos(a) * (1 + .12 * np.cos(a)), .02 + .12 * np.sin(a), np.full(32, .812)], 1), [tuple(range(32))], M["wood_oak"], 1.2)
    for k in range(8):
        q = .4 + k * .62
        m.lathe([(.014, 0), (.012, .006), (.001, .009)], M[cols[k]], (.44 + .12 * math.cos(q), .02 + .08 * math.sin(q), .8125), 10)
    crock(m, M, .62, .16, .80, .055, .13)
    for k in range(9):
        q, l = g.uniform(0, 6.28), g.uniform(.14, .22)
        p = np.array([.62, .16, .84])
        d = np.array([math.cos(q) * .22, math.sin(q) * .22, 1])
        m.tube([p, p + d * l], .0035, M["wood_oak"], sides=5)
        m.tube([p + d * l, p + d * (l + .03)], [.006, .002], M["leather"], sides=6)
    fu.place(m, -15.15, 10.9, 200, r.z)                                          # 胸像の台
    m.box((-.20, -.20, 0), (.20, .20, .10), M[B], None, .010)
    m.lathe([(.15, .10), (.16, .13), (.125, .17), (.115, .82), (.15, .88), (.17, .94)], M[B], seg=24)
    m.box((-.18, -.18, .94), (.18, .18, 1.0), M[B], None, .010)
    pr.bust(m, M, 1.0)
    fu.place(m, -18.52, 11.05, 0, r.z)
    pd.stove(m, M, 0, 0, 0, r.H)
    m.box((-.40, -.45, 0), (.40, .40, .012), M["tile_brick"])                    # ストーブの下の敷石
    r.save("Tools")
    m = r.m
    fu.place(m, -17.05, 10.35, -60, r.z)                                         # モデルの椅子と衝立
    fu.rococo_seat(m, M, .86, .80, mat="velvet_red", wood="wood_maho")
    fu.place(m, -17.35, 12.15, -60, r.z)
    pr.screen(m, M, 3, .62, 1.75, B, "tapestry", 26)
    fu.place(m, -17.6, 14.65, 90, zd)                                            # 小上がりの寝椅子
    pr.bed(m, M, .82, 1.85, W, "quilt_blue", .72, .60, .46, seed=9)
    fu.place(m, -15.3, 14.95, -90, zd)
    fu.round_table(m, M, .30, .58)
    m.world()
    r.save("Furniture")
    m = r.m
    e, s = r.E.w, r.S.w
    P = (("moor", .05, 0, 1.0, .66), ("herb", .78, 0, .42, .58), ("coast", .08, .80, .62, .44), ("lady", .82, .72, .50, .66), ("birch", 1.42, .06, .60, .84), ("hall", 1.42, 1.04, .72, .46))
    for y, k in ((12.02, 0), (7.72, 1)):                                          # 壁いっぱいの額
        for j, (c, u, v, a, b) in enumerate(P):
            c = c if not k else ("lake", "herb2", "cut", "gent", "woman", "map")[j]
            e.picture(-y + u, -y + u + a, 1.40 + v, 1.40 + v + b, ("gilt", "wood_carved", "wood_black", "gilt", "wood_carved", "gilt")[(j + k) % 6], "canvas_" + c, .055)
    s.picture(16.52, 17.08, 1.45, 2.15, "gilt", "canvas_woman", .06)
    r.save("Pictures")
    r.rug(-18.2, -15.6, 9.4, 11.6, "rug_hall", True)
    r.lamps([("oil", -16.8, 6.4, 1.15), ("oil", -16.8, 10.4, 1.15), ("oil", -16.8, 14.5, .75)], 32)
    r.fill(15, (3.0, 7.0))


def attic(M, coll):
    """屋根裏の物置：大屋根の裏の、梁と垂木の見える空間。古い家具やかばんが置いてある"""
    r = Room(M, coll, "Attic", pl.ATTIC, 1240)
    gl, gr, gy = pl.GABLE
    B, D = "wood_attic_boards", "wood_attic"
    main, rear = (lambda y: hs.front(y) - UNDER), (lambda y: hs.rear(y) - UNDER)
    cc, cs, cap = hs.CC, hs.CS, hs.CAP - UNDER
    tw = pl.TOWER
    m, z, ry = r.m, r.z, hs.RIDGE_Y
    # 床
    f = r.mesh(1)
    for q in split(r.x0, r.x1, r.y0, r.y1, pl.WELL3) + [(gl, gr, gy, r.y0)]:
        f.poly([(q[0], q[2], z - .006), (q[1], q[2], z - .006), (q[1], q[3], z - .006), (q[0], q[3], z - .006)], M["joint"])
        planks(f, M[D], *q, z, "x", .18, .16)
    r.put(f, "Floor")
    # 天井：前と後ろの斜面と、手前の切妻の2面。塔の下は空けておく
    rect = lambda a, b, c, d: [(a, c), (b, c), (b, d), (a, d)]
    G = [(lambda x, y: cap + cs * (x - cc), rect(gl, cc, gy, ry), (-cs, .75, cap - cs * cc - (main(0)))),
         (lambda x, y: cap - cs * (x - cc), rect(cc, gr, gy, ry), (cs, .75, cap + cs * cc - (main(0))))]
    P = [(lambda x, y: rear(y), rect(r.x0, r.x1, ry, r.y1)), (lambda x, y: main(y), rect(r.x0, gl, r.y0, ry)), (lambda x, y: main(y), rect(gr, r.x1, r.y0, ry))]
    for fn, q, (nx, ny, d) in G:
        P.append((fn, hs.cut(q, nx, ny, d)))
        P.append((lambda x, y: main(y), hs.cut(hs.cut(q, -nx, -ny, -d), 0, -1, -r.y0)))
    for fn, q in P:
        for p in hs.minus(q, tw) if q else ():
            m.poly([(x, y, fn(x, y)) for x, y in p[::-1]], M[B], m.jitter(.05))
    # 壁
    prof = [(r.y0, main(r.y0) - z), (ry, main(ry) - z), (r.y1, rear(r.y1) - z)]
    under(r.W.w, r.W.a, r.W.b, prof, B)
    under(r.E.w, r.E.a, r.E.b, sorted((-y, h) for y, h in prof), B)
    r.N.w.fill(r.N.a, r.N.b, 0, rear(r.y1) - z, B)
    h = main(r.y0) - z
    r.S.w.fill(*r.S.span(r.x0, gl), 0, h, B)
    r.S.w.fill(*r.S.span(gr, r.x1), 0, h, B)
    for x, o in ((gl, (0, 1, 0)), (gr, (0, -1, 0))):
        Wall(m, M, (x, 0, z), o).fill(*sorted((gy * o[1], r.y0 * o[1])), 0, cap - cs * abs(x - cc) - z, B)
    s = Wall(m, M, (0, gy, z), (-1, 0, 0))
    a, b, c, d = pl.WIN_GABLE
    under(s, -gr, -gl, [(-gr, cap - cs * abs(gr - cc) - z), (-cc, cap - z), (-gl, cap - cs * abs(gl - cc) - z)], B, [(-b, -a, c - z, d - z)])
    s.reveal(-b, -a, c - z, d - z, .20, D)
    s.quad(-b, -a, c - z, d - z, "win_kit", -.185)
    s.casing(-b, -a, c - z, d - z, D, .08, .025, foot=False)
    s.sash(-b, -a, c - z, d - z, 3, 3, D, .022, .045, -.10, .04)
    rooms.LIGHTS.append(("Attic_Window", ((a + b) / 2, gy + .12, (c + d) / 2), ((a + b) / 2, 8, z), (b - a, d - c), 40, "#F6F6FF"))
    # 塔の足もと：斜めの天井から塔の床の裏まで
    zb = pl.FT - .20
    x0, x1, y0, y1 = tw
    for q in split(*tw, pl.WELL_T):
        m.poly([(q[0], q[3], zb), (q[1], q[3], zb), (q[1], q[2], zb), (q[0], q[2], zb)], M[B], .8)
    well(m, M, pl.WELL_T, zb, pl.FT, M[B], D)
    yc = min(1.15 + (zb + UNDER - 6.5) / .75, y1)                               # 斜面と塔の床の裏が同じ高さになる所
    top = lambda x, y: max(main(y) if y < ry else rear(y), cap - cs * abs(x - cc) if gl < x < gr and y < ry else -9)
    for x in (x0, x1):
        ys = sorted({y0, y1, ry, yc, *np.linspace(y0, y1, 25)})
        for p, q in zip(ys, ys[1:]):
            m.poly([(x, p, zb), (x, q, zb), (x, q, top(x + (.001 if x == x0 else -.001), q)), (x, p, top(x + (.001 if x == x0 else -.001), p))], M[B], .9)
    for y in (y0, y1):
        xs = sorted({x0, x1, cc, *np.linspace(x0, x1, 25)})
        for p, q in zip(xs, xs[1:]):
            m.poly([(p, y, zb), (q, y, zb), (q, y, top(q, y)), (p, y, top(p, y))], M[B], .9)
    r.save("Walls")
    # 垂木・つなぎ梁・棟木
    m = r.m
    t0, t1 = tw[0] - .1, tw[1] + .1
    for x in np.arange(r.x0 + .30, r.x1, .98):
        j = m.jitter(.12, .04)
        if t0 < x < t1:
            continue
        v = 1.15 + (max(cap - cs * abs(x - cc), 0) + UNDER - 6.5) / .75 if gl < x < gr else r.y0
        v = max(v, r.y0)
        m.beam((x, v, main(v) - .06), (x, ry, main(ry) - .06), .09, .14, M[D], j)
        m.beam((x, r.y1, rear(r.y1) - .06), (x, ry, rear(ry) - .06), .09, .14, M[D], j)
        ya, yb = 1.15 + (z + 2.38 + UNDER - 6.5) / .75, hs.NORTH - (z + 2.38 + UNDER - 10.5) / .75
        if not gl - .1 < x < gr + .1:
            m.beam((x, ya, z + 2.32), (x, min(yb, r.y1), z + 2.32), .08, .16, M[D], j)
    for a, b in ((r.x0, t0), (t1, r.x1)):
        m.beam((a, ry, main(ry) - .13), (b, ry, main(ry) - .13), .12, .22, M[D])
    for y in np.arange(gy + .35, 8.0, .95):
        for o in (-1, 1):
            m.beam((cc + o * (cc - gl if o < 0 else gr - cc), y, z + .93), (cc, y, cap - .07), .09, .13, M[D], m.jitter(.12, .04), up=(o, 0, 1))
        w_ = (cap - z - 2.38) / cs
        m.beam((cc - w_ - .05, y, z + 2.32), (cc + w_ + .05, y, z + 2.32), .08, .16, M[D], m.jitter(.12, .04))
    r.save("Rafters")
    m = r.m
    a, b, c, d = pl.WELL3
    guard(m, M, (a + .62, c - .03), (b + .02, c - .03), z)
    guard(m, M, (b + .02, c + .02), (b + .02, d - .03), z, False)
    cx, cy, rad = pl.SPIRAL
    pr.spiral(m, M, (cx, cy), z, pl.FT, rad, 90, 1.0, 1)
    r.save("Stairs")
    m = r.m
    P = lambda x, y, f_=-90: fu.place(m, x, y, f_, z)
    g = np.random.default_rng(12)
    for x, y, f_, kw in ((-12.9, 9.0, -70, {}), (-12.2, 8.6, -100, dict(dome=False, seed=3)), (-3.4, 5.5, 160, dict(seed=5)), (-2.35, 12.7, -90, dict(dome=False, W=.8, seed=8))):
        P(x, y, f_)
        pr.trunk(m, M, **kw)
    P(-12.9, 9.0, -70)
    with local(m, (.02, .0, .53), 9):
        pr.trunk(m, M, .66, .42, .24, dome=False, seed=9)
    for x, y, s_ in ((-10.4, 8.75, (.7, .5, .45)), (-9.65, 8.70, (.55, .45, .40)), (-10.1, 8.75, None), (-2.3, 9.2, (.62, .5, .5)), (-6.9, 5.1, (.6, .5, .45))):
        P(x, y, -90 + g.uniform(-14, 14))
        if s_:
            pr.crate(m, M, *s_, open_=x == -6.9)
        else:
            with local(m, (0, 0, .47)):
                pr.crate(m, M, .5, .4, .32)
    r.save("Trunks")
    m = r.m
    P(-8.3, 12.35)                                                               # 白い布を掛けた家具
    pr.draped(m, M, 1.7, .70, .45, 3, back=.45)
    P(-6.7, 12.45, -80)
    pr.draped(m, M, .62, .60, .46, 5, back=.45)
    P(-2.5, 7.9 + .55, 180)
    pr.draped(m, M, .70, .9, .74, 8)
    P(-13.45, 9.95, 0)
    pr.draped(m, M, 1.0, .45, 1.25, 11)
    m.world()
    for k, (y, h_) in enumerate(((8.15, .10), (8.36, .10), (8.255, .275))):
        pr.rolled(m, M, (-8.95, y, z + h_), (-7.0 - .12 * k, y, z + h_), .095, ("rug_red", "rug_hall", "runner")[k])
    r.save("Draped")
    m = r.m
    P(-6.3, 6.4, -50)
    pr.rocking_horse(m, M)
    P(-3.55, 6.65, 200)
    pr.dress_form(m, M)
    P(-11.95, 11.75, 0)
    fu.bentwood_chair(m, M)
    P(-7.1, 7.1, 20)
    fu.console(m, M, .6, .4, .62, "wood_oak")
    with local(m, (0, 0, .62)):
        pr.birdcage(m, M)
    P(-3.2, 7.35, 0)
    pr.globe_stand(m, M, .20, .92)
    r.save("Things")
    m = r.m
    r.W.w.m = r.N.w.m = m
    pr.canvases(r.W.w, 11.0, 3, 4, ("canvas_lake", "canvas_moor", "canvas_hall"))
    pr.canvases(r.N.w, -4.2, 5, 6, ("canvas_coast", "canvas_map", "canvas_birch", "canvas_lake"))
    r.save("Canvases")
    r.H = 2.24
    r.lamps([("lantern", -11.4, 10.7, .42), ("lantern", -7.9, 10.7, .42), ("lantern", cc, 6.6, .42)], 40)
    r.glow((-2.9, 10.6, z + 2.0), 8)


def tower(M, coll):
    """塔の部屋：四方に鉛の桟の窓がある、星を見る部屋。藍色の天井に、金で黄道の星座を描く"""
    r = Room(M, coll, "Tower", pl.TOWER_ROOM, 1260)
    W = "wood_jac"
    x0, x1, y0, y1 = pl.TOWER
    a, b, c, d = pl.WIN_TOWER
    for s, p, q in ((r.S, x0 + a, x0 + b), (r.E, y0 + a, y0 + b), (r.N, x1 - b, x1 - a), (r.W, y1 - b, y1 - a)):
        r.window(s, p, q, c, d, W, 2, (.5,), light=.6, sill=.12, lead=(.5, 1))
    r.floor_hole = pl.WELL_T
    r.finish("plaster_olive", dict(h=.86, mat=W, pitch=.40, tiers=2), pd.LOW, W, floor=boards(M, "floor_old", r, "y", .15), trim=W, ceil=None)
    m, q = r.m, pd.lid(r)
    q.quad(r.x0, r.x1, -r.y1, -r.y0, "zodiac", 0, uv="unit")
    hx, hy = pl.WELL_T[1] + .02, pl.WELL_T[3] + .02
    guard(m, M, (hx, r.y0 + .04), (hx, hy), r.z)
    guard(m, M, (pl.SPIRAL[0] - .04, hy), (r.x0 + .04, hy), r.z)
    r.save("Railing")
    m = r.m
    fu.place(m, -3.10, 9.35, 0, r.z)
    pr.telescope(m, M, 1.12, 1.1, 28)
    fu.place(m, -2.84, 10.30, 180, r.z)
    fu.console(m, M, .62, .44, .74, W)
    pr.pile(m, M, .16, .06, .74, 3, 51)
    r.oil(m, -.18, .06, .74, .42, 4)
    pr.papers(m, M, .10, -.10, .742, 2, 8)
    fu.place(m, -2.92, 10.95, 180, r.z)
    pd.armillary(m, M)
    fu.place(m, -3.55, 10.35, 90, r.z)
    pr.stool(m, M, .17, .46, W, "velvet_moss", 4)
    m.world()
    pr.bookcase(r.N.w, -5.35, -4.78, 1.5, .24, W, 1, base=0, seed=61, cornice=False, n=4)
    fu.octagon(r.E.w, -8.88, 1.72, .28, "brass_old", "canvas_stars")
    r.save("Furniture")
    r.lamps([("lantern", -3.45, 9.65, .62)], 14)
    r.fill(2)


def balcony(M, coll):
    """小さいバルコニーへ出る扉の、上のガラスの欄間（扉板と外の床は house.py）"""
    m = rooms.Mesh(seed=1280)
    s = Wall(m, M, (0, pl.upstairs.LY0, pl.F3), (-1, 0, 0))
    a, b = pl.D_SOUTH
    s.rect(-b, -a, 2.08, 2.14, -.30, -.02, "wood_hall2", None, .006)
    s.quad(-b, -a, 2.14, 2.56, "win_kit", -.20)
    s.sash(-b, -a, 2.14, 2.56, 3, 1, "wood_hall2", .026, .045, -.14, .045)
    m.world()
    m.to_object("Balcony_Transom", coll)


def build(M, coll):
    study(M, coll)
    atelier(M, coll)
    attic(M, coll)
    tower(M, coll)
    balcony(M, coll)
