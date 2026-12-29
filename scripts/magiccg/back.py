# -*- coding: utf-8 -*-
"""裏方の部屋：配膳室・裏階段・リネン室・屋根裏部屋・物干し部屋（イメージ画像がないので、建物に合わせた推定）。

配膳室は台所の西隣で、1階の裏廊下からも、ホールの暖炉の裏の通路を抜けて入れる。裏階段がリネン室を通って屋根裏へ上がり、
リネン室からは、腰板にまぎれた扉で2階の廊下に出られる。どの部屋も飾りの少ない、使用人の仕事場と寝室。
"""

import numpy as np

from . import furniture as fu
from . import period as pd
from . import plan as pl
from . import props as pr
from . import rooms
from .kitchen import basket, crock, cupboard, herbs, jar, local, plate, pot, shelf, teapot, worktop
from .parts import Wall, balustrade
from .rooms import FOUR, Room, boards, checker, leaf, split, well
from .west1 import hooks

W = "wood_oak"


def guard(m, M, a, b, z, post=True):
    """床の穴のまわりの手すり"""
    a, b = np.array([*a, z], float), np.array([*b, z], float)
    balustrade(m, M, a, b, .92, .03, .13, W, .030)
    for p in (a, b) if post else ():
        m.box(p + (-.042, -.042, 0), p + (.042, .042, 1.0), M[W], None, .008)
        m.lathe([(.028, 1.0), (.050, 1.012), (.050, 1.03), (.028, 1.045), (.044, 1.08), (.001, 1.12)], M[W], p, 14)


def rack(w, x0, x1, zs, D, mat=W, seed=0, fill=pr.linens, top=None):
    """棚板と縦の板だけの、作り付けの棚"""
    n = max(1, round((x1 - x0) / 1.0))
    H = top or zs[-1] + .34
    for k in range(n + 1):
        x = x0 + (x1 - x0) * k / n
        w.rect(x - .015, x + .015, 0, H, 0, D, mat, None, .003)
    w.rect(x0 - .02, x1 + .02, H, H + .03, 0, D + .02, mat, None, .005)
    for j, z in enumerate(zs):
        for k in range(n):
            a, b = x0 + (x1 - x0) * k / n + .015, x0 + (x1 - x0) * (k + 1) / n - .015
            w.rect(a, b, z - .024, z, 0, D - .01, mat, w.m.jitter(.05), .003)
            h = (zs[j + 1] if j + 1 < len(zs) else H) - z - .06
            if fill is pr.linens:
                fill(w, a, b, z, D, seed * 50 + j * 7 + k, h)
            elif fill:
                fill(w, a, b, z, D, seed * 50 + j * 7 + k)


def pantry(M, coll):
    """配膳室：食器と銀器をしまい、台所からの皿を整える部屋。左の壁に裏階段"""
    (x0, x1), (y0, y1), z, H = pl.PANTRY
    nx, ny = pl.NOOK
    r = Room(M, coll, "Pantry", pl.PANTRY, 900, [(x0, y0), (x1, y0), (x1, y1), (nx, y1), (nx, ny), (x0, ny)])
    S, E, N, NW, NS, Wd = r.sides
    G = "wood_drab"
    r.door(E, *pl.D_KITCHEN, G)
    r.door(NW, *pl.D_SLIP, G, 2.0, .05, .045)
    r.window(N, *pl.WIN_NORTH1[6], G, 2, (.5,), sill=.07)
    r.window(N, *pl.WIN_NORTH1[7], G, 2, (.36, .70), sill=.07)
    leaf("Door_Pantry", "x", 7.50, *pl.D_KITCHEN, 0, 2.05, 1, "b", ("wood_kit", G), FOUR, 84)
    r.finish("plaster_buff", dict(h=1.22, mat=G, pitch=.40), None, G, floor=lambda m: (checker(m, M, x0, x1, y0, y1, 0, ("tile_brick", "tile_black")), checker(m, M, nx, x0, ny, y1, 0, ("tile_brick", "tile_black"))),
             ceil=None, trim=G)
    m = r.m
    for a, b, c, d in split(x0, x1, y0, y1, pl.WELL1) + [(nx, x0, ny, y1)]:
        m.poly([(a, d, H), (b, d, H), (b, c, H), (a, c, H)], M["boards_buff"], .97)
    well(m, M, pl.WELL1, H, pl.FB, M["plaster_buff"], W)
    ya, n, t = pl.STAIR1
    pr.stair(m, M, (x0 + .02, ya, 0), (0, -1, 0), (1, 0, 0), n, pl.FB / n, t, .95, W, .95, string=G, top=.60)
    r.save("Stairs")

    m = r.m
    e, s, nn = E.w, S.w, N.w
    pr.vitrine(e, *E.span(9.85, 11.35), 2.30, .38, G, 11)
    a, b = E.span(11.55, 14.75)
    cupboard(e, a, b, 0, .86, .50, [(1, "top+door"), (.8, "draw4"), (1, "top+door")], G)
    worktop(e, a, b, .53)
    for z_ in (1.45, 1.82, 2.19):
        shelf(e, a + .1, b - .1, z_, .24)
    r.save("Cupboards")
    m = r.m
    e.on()
    g = m.rng
    for j, z_ in enumerate((1.45, 1.82, 2.19)):
        x = a + .22
        while x < b - .25:
            k = g.integers(4)
            if k == 0:
                for i in range(int(g.integers(4, 9))):
                    with local(m, (x, -.12, z_ + i * .009)):
                        plate(m, M, .098, "porcelain", (.70, .30, .28))
            elif k == 1:
                teapot(m, M, x, -.12, z_, .070, float(g.uniform(-60, 60)), "silver" if j == 1 else "porcelain")
            elif k == 2:
                jar(m, M, x, -.12, z_, .046, .15, ("flour", .7), "tin")
            else:
                crock(m, M, x, -.12, z_, .055, .16)
            x += .24
    pr.tureen(m, M, a + .45, -.27, .90, .13)
    pot(m, M, a + 1.05, -.27, .90, .12, .14, "silver")
    pr.tea_set(m, M, b - .45, -.27, .90)
    m.world()
    r.save("Dishes")
    m = r.m
    fu.place(m, 5.85, 12.6, 0)
    kitchen_table(m, M, 1.5, .78)
    m.lathe([(.19, 0), (.20, .008), (.19, .012), (.001, .010)], M["silver"], (-.35, 0, .78), 36)
    for k in range(4):
        pr.wine_glass(m, M, -.35 + .09 * (k % 2) - .04, .09 * (k // 2) - .04, .79)
    with local(m, (.10, .06, 0)):
        pr.candelabra(m, M, .78, .30, 3)
    pr.pile(m, M, .50, .05, .78, 2, 4, 10)
    m.box((.32, -.24, .78), (.62, -.02, .783), M["linen_plain"])
    for k in range(6):
        m.box((.35 + k * .04, -.21, .783), (.362 + k * .04, -.04, .787), M["silver"], None, .001)
    fu.place(m, 6.72, 15.05, -90)
    basket(m, M, 0, 0, 0, .22, .20)
    fu.place(m, 3.95, 9.55, 0)                                            # 階段の下の物入れ
    for k, (x, y, w_, h) in enumerate(((0, 0, .60, .45), (.02, .75, .55, .38), (0, 1.45, .50, .42))):
        with local(m, (y, x, 0), g.uniform(-4, 4)):
            pr.crate(m, M, w_, .48, h, open_=k == 1)
    with local(m, (.04, .02, .455), 8):
        pr.crate(m, M, .52, .42, .34)
    m.world()
    r.save("Table")
    m = r.m
    hooks(s, *S.span(4.75, 6.95), 1.65, 7, 4, ("linen_plain", None, "dress_a", "linen_plain", None, "dress_c", None))
    fu.radiator(nn, *N.span(5.95, 7.05), .72, .15, "radiator", .05)
    herbs(m, M, 5.0, 14.9, H - .02, .30, 3)
    r.save("Hooks")
    r.lamps([("oil", 5.85, 12.6, 1.20), ("oil", 5.85, 9.6, 1.10), ("lantern", 3.0, 15.10, .85)], 28)
    r.fill(8, (2.0, 4.5))


def kitchen_table(m, M, L=1.5, D=.78, H=.78, mat=W):
    """白木の作業机（長い向きが X）"""
    m.box((-L / 2, -D / 2, H - .04), (L / 2, D / 2, H), M["wood_top"], None, .006)
    m.box((-L / 2 + .06, -D / 2 + .06, H - .15), (L / 2 - .06, D / 2 - .06, H - .04), M[mat], None, .004)
    for x in (-L / 2 + .10, L / 2 - .10):
        for y in (-D / 2 + .10, D / 2 - .10):
            pr.leg(m, M[mat], x, y, H - .10, .040)


def linen(M, coll):
    """リネン室：裏階段の途中の、敷布や掛け布をしまう部屋。腰板にまぎれた扉で2階の廊下へ出る"""
    r = Room(M, coll, "Linen", pl.LINEN, 920)
    G = "wood_drab"
    h = pl.F2 + 2.22 - pl.FB
    r.door(r.N, *pl.D_JIB, G, h, .075, .09)
    r.floor_hole = pl.WELL1
    up = pl.SEWING[2] - r.z
    r.door(r.S, *pl.D_SEWING, G, z=up)
    r.finish("plaster_buff", dict(h=1.10, mat=G, pitch=.40), None, G, floor=boards(M, "floor_scrub", r, "y", .16), hole=pl.WELL2, trim=G, ceil="boards_buff")
    m = r.m
    well(m, M, pl.WELL2, r.z + r.H, pl.FS, M["plaster_buff"], W)
    ya, n, t = pl.STAIR2
    pr.stair(m, M, (r.x0 + .02, ya, r.z), (0, -1, 0), (1, 0, 0), n, (pl.FS - pl.FB) / n, t, .95, W, .95, string=G, top=.62)
    a, b = pl.D_SEWING
    m.box((a - .08, r.y0, r.z), (b + .08, r.y0 + .29, r.z + up / 2), M[W], None, .010)        # 裁縫室へ上がる段
    x = pl.WELL1[1] + .02
    guard(m, M, (x, pl.WELL1[2] + .04), (x, pl.WELL1[3] + .02), r.z)
    r.save("Stairs")
    m = r.m
    e, s = r.E.w, r.S.w
    for a, b, k in ((8.15, 9.95, 3), (11.35, 13.15, 3)):                          # 樫の戸棚と、その間の開いた棚
        pr.armoire(e, *r.E.span(a, b), 2.30, .50, W, k)
    rack(e, *r.E.span(10.02, 11.28), (.12, .55, .95, 1.35, 1.75), .46, W, 1, top=2.12)
    pr.armoire(s, *r.S.span(3.65, 6.15), 2.30, .46, W, 4)
    r.save("Shelves")
    m = r.m
    fu.place(m, 5.95, 11.2, 0, r.z)
    kitchen_table(m, M, 1.6, .74, .84)
    m.box((-.78, -.33, .84), (.20, .33, .862), M["linen_plain"], None, .006)              # アイロン台の布
    with local(m, (-.42, .02, .862), 18):
        iron(m, M)
    for k in range(5):
        with local(m, (.48, .0, .84 + k * .036), m.rng.uniform(-3, 3)):
            m.box((-.17, -.24, 0), (.17, .24, .034), M[("sheet", "linen", "linen_plain")[k % 3]], None, .012)
    fu.place(m, 5.1, 12.75, -90, r.z)
    basket(m, M, 0, 0, 0, .25, .28)
    fu.superbox(m, (0, 0, .27), (.38, .38, .14), M["linen_plain"], .7, nu=24, nv=10, crown=.4)
    r.put(m, "Table")
    r.m = r.mesh(9)
    r.lamps([("oil", 5.95, 11.2, .85), ("oil", 5.6, 8.6, .80)], 30)
    r.fill(9)


def sewing(M, coll):
    """裁縫室：リネン室の手前の小部屋。高い窓の下にミシン、まん中に裁ち台"""
    r = Room(M, coll, "Sewing", pl.SEWING, 940)
    G = "wood_drab"
    r.door(r.N, *pl.D_SEWING, G)
    leaf("Door_Sewing", "y", r.y1, *pl.D_SEWING, r.z, 2.05, -1, "b", (G, G), FOUR, 86)
    r.window(r.S, *pl.WIN_SEWING, G, 2, (.5,), sill=.08)
    r.finish("paper_garret", dict(h=.92, mat=G, pitch=.40), None, G, floor=boards(M, "floor_scrub", r, "x", .16), papered=True, trim=G, ceil="boards_buff")
    m = r.m
    w, e, s = r.W.w, r.E.w, r.S.w
    rack(w, *r.W.span(5.0, 6.0), (.12, .55, .95, 1.35, 1.75), .40, W, 11, top=2.12)
    pr.armoire(w, *r.W.span(6.02, 6.82), 2.12, .42, W, 1)
    for k in range(6):                                                           # 壁に掛けた、色とりどりの糸巻き
        s.rect(-6.85, -5.45, 1.22 + k * .13, 1.235 + k * .13, 0, .07, W, None, .003)
        for j in range(16):
            c = ("book_r", "book_y", "book_navy", "book_green", "petal_cream", "book_rust", "book_teal", "book_black", "velvet_rose")[(j * 5 + k * 3) % 9]
            p = s.at(-6.80 + j * .087, 1.235 + k * .13, .036)
            m.lathe([(.020, 0), (.020, .006), (.013, .009), (.013, .056), (.020, .059), (.020, .065)], M[W], p, 10)
            m.lathe([(.017, .009), (.0185, .032), (.017, .056)], M[c], p, 12)
    for q in ((-6.90, -6.85), (-5.45, -5.40)):
        s.rect(*q, 1.16, 1.98, 0, .075, W, None, .004)
    r.save("Shelves")
    m = r.m
    fu.place(m, 4.30, 3.95, 90, r.z)
    pr.sewing_machine(m, M)
    fu.place(m, 4.30, 4.55, 0, r.z)
    pr.stool(m, M, .17, .46)
    fu.place(m, 5.55, 5.25, 0, r.z)
    kitchen_table(m, M, 1.7, .85, .86)
    for a, b, c, mat, h in ((-.80, .10, 9, "velvet_blue", .004), (-.30, .55, -14, "curtain_rose", .008)):       # 裁ちかけの布
        with local(m, ((a + b) / 2, 0, .86), c):
            m.box((-(b - a) / 2, -.30, 0), ((b - a) / 2, .28, h), M[mat], None, .002)
    for k, mat in enumerate(("quilt_blue", "curtain_wine", "dress_c")):          # 巻いた布
        pr.rolled(m, M, (.62 + .09 * k, -.36, .91), (.62 + .09 * k, .34, .91), .042, mat)
    with local(m, (.30, -.24, .872), 35):                                        # 裁ちばさみ
        for t in (-1, 1):
            m.beam((t * .004, .01, 0), (-t * .006, .15, 0), .018, .004, M["tin"])
            a = np.linspace(0, 2 * np.pi, 15)
            m.tube(np.stack([t * .028 + np.cos(a) * .020, -.045 + np.sin(a) * .032, np.zeros(15)], 1), .004, M["cast_iron"], sides=6)
            m.beam((0, .01, 0), (t * .020, -.018, 0), .009, .005, M["cast_iron"])
    r.save("Table")
    m = r.m
    fu.place(m, 6.95, 4.05, 215, r.z)
    pr.dress_form(m, M)
    fu.place(m, 6.90, 4.95, 180, r.z)
    pr.cheval(m, M, mat=W)
    fu.place(m, 3.95, 4.00 + .72, 0, r.z)
    basket(m, M, -.18, .42, 0, .20, .26)
    e.m = m
    m.world()
    e.picture(*r.E.span(5.55, 6.05), 1.40, 1.90, "wood_oak", "canvas_birch", .03)
    r.save("Things")
    r.rug(4.85, 6.35, 3.75, 4.65, "rug_hall", True)
    r.lamps([("oil", 5.55, 5.25, .62)], 28)
    r.fill(6, (2.2, 2.0))


def iron(m, M):
    """炭火のアイロン"""
    m.prism([(-.055, .09, 0), (-.05, -.03, 0), (0, -.11, 0), (.05, -.03, 0), (.055, .09, 0)][::-1], (0, 0, .055), M["cast_iron"])
    for y in (-.05, .07):
        m.tube([(0, y, .05), (0, y, .11)], .005, M["cast_iron"], sides=6)
    m.tube([(0, -.065, .115), (0, .085, .115)], .012, M["wood_oak"], sides=9)


def stairtop(M, coll):
    """裏階段の上がり口"""
    r = Room(M, coll, "Attic_Landing", pl.STAIRTOP, 940)
    G = "wood_drab"
    r.door(r.S, *pl.D_GARRET, G, 1.98, .10, .08)
    r.door(r.E, *pl.D_DRYING, G, 1.98, .10, .08)
    r.window(r.N, *pl.WIN_REAR3[1], G, 2, (.5,), case=.08, sill=.07)
    leaf("Door_Garret", "y", r.y0 - .20, *pl.D_GARRET, r.z, 1.98, -1, "b", (G, G), FOUR, 86)
    leaf("Door_Drying", "x", r.x1 + .20, *pl.D_DRYING, r.z, 1.98, 1, "a", (G, G), FOUR, 86)
    r.floor_hole = pl.WELL2
    r.finish("plaster_attic", dict(h=1.05, mat=G, pitch=.40), None, G, floor=boards(M, "floor_scrub", r, "y", .17), trim=G, ceil="boards_buff")
    m = r.m
    x = pl.WELL2[1] + .02
    guard(m, M, (x, pl.WELL2[2] + .04), (x, pl.WELL2[3] + .02), r.z)
    guard(m, M, (x - .05, pl.WELL2[3] + .02), (r.x0 + .03, pl.WELL2[3] + .02), r.z, False)
    fu.place(m, 7.0, 12.55, 180, r.z)
    fu.chest(m, M, 1.1, .46, .55, G)
    fu.place(m, 6.95, 9.05, 180, r.z)
    fu.bentwood_chair(m, M)
    fu.place(m, 5.4, 12.95, -90, r.z)
    fu.console(m, M, .8, .38, .78, W)
    pr.lantern(m, M, .2, 0, .78)
    m.lathe([(.11, 0), (.12, .01), (.16, .10), (.165, .11), (.155, .11), (.11, .02), (.001, .02)], M["porcelain"], (-.15, .02, .78), 28)
    m.world()
    r.S.w.picture(*r.S.span(5.2, 5.9), 1.25, 1.80, "wood_oak", "canvas_birch", .035)
    r.candle(r.E.w, -11.75, 1.50)
    r.save("Furniture")
    r.lamps([("lantern", 5.7, 10.5, .70)], 26)
    r.fill(6)


def garret(M, coll):
    """屋根裏部屋：住み込みの使用人の寝室。斜めの天井に、屋根窓が2つ"""
    r = Room(M, coll, "Garret", pl.GARRET, 960)
    G = "wood_drab"
    yf, hw, zc, ww, za, zb = pl.DORMER
    r.door(r.N, *pl.D_GARRET, G, 1.98, .10, .08)
    k = .75
    top = lambda y: 6.5 + k * (y - 1.15) - .35 - r.z                         # 大屋根の裏（house.front から .35 下）
    y2 = 1.15 + (r.z + r.H + .35 - 6.5) / k
    ye = 1.15 + (zc + .35 - 6.5) / k                                         # 屋根窓の天井が、斜めの天井に当たる所
    slope = [(r.y0, top(r.y0)), (y2, r.H), (r.y1, r.H)]
    nich = [(c - hw, c + hw, r.y0, ye) for c in pl.DORMERS]
    r.finish("paper_garret", None, None, G, floor=boards(M, "floor_scrub", r, "x", .17), papered=True, ceil="plaster_attic", trim=G, slope=slope, niches=nich)
    m = r.m
    s = Wall(m, M, (0, r.y0, 0), (-1, 0, 0))
    z0 = r.z + top(r.y0)
    for c in pl.DORMERS:
        s.fill(-c - hw, -c + hw, z0, zc, "plaster_attic", [(-c - ww, -c + ww, za, zb)])
        s.reveal(-c - ww, -c + ww, za, zb, .16, G)
        s.quad(-c - ww, -c + ww, za, zb, "win_kit", -.145)
        s.casing(-c - ww, -c + ww, za, zb, G, .06, .02, foot=False)
        s.sash(-c - ww, -c + ww, za, zb, 4, 2, G, .020, .04, -.08, .035)
        m.poly([(c - hw, ye, zc), (c + hw, ye, zc), (c + hw, r.y0, zc), (c - hw, r.y0, zc)], M["plaster_attic"], .97)
        for x, o in ((c - hw, 1), (c + hw, -1)):
            m.poly([(x, r.y0, z0), (x, ye, zc), (x, r.y0, zc)][::o], M["plaster_attic"], .97)
        rooms.LIGHTS.append(("Garret_%d" % len(rooms.LIGHTS), (c, r.y0 + .10, (za + zb) / 2), (c, r.y0 + 2, za - .8), (.85, .52), 22, "#F6F6FF"))
    r.save("Dormers")
    m = r.m
    fu.place(m, 6.90, 6.35, -90, r.z)
    pr.bed(m, M, .90, 1.95, W, "quilt_red", 1.05, .62, .52, seed=4)
    r.save("Bed")
    m = r.m
    fu.place(m, 5.67, 4.28, 90, r.z)                                          # 窓の間の小机
    fu.console(m, M, .70, .42, .74, W)
    pr.flowers(m, M, -.18, .02, .74, "petal_yellow", 4, "stoneware", 6)
    pr.pile(m, M, .16, .02, .74, 3, 7)
    fu.place(m, 5.67, 4.92, 90, r.z)
    fu.bentwood_chair(m, M)
    fu.place(m, 6.05, 7.62, -90, r.z)
    fu.console(m, M, .50, .40, .60, W)
    pr.lantern(m, M, 0, 0, .60)
    r.W.w.m = r.N.w.m = m
    m.world()
    pr.armoire(r.W.w, 5.95, 7.05, 1.95, .50, W)
    r.N.w.picture(5.0, 5.45, 1.35, 1.75, "wood_oak", "canvas_coast", .03)
    fu.place(m, 5.5, 7.70, -90, r.z)
    pr.trunk(m, M, .78, .44, .42, dome=False, seed=3)
    r.save("Furniture")
    r.rug(4.75, 6.15, 5.4, 6.9, "rug_hall")
    r.lamps([("oil", 5.4, 6.6, .62)], 22)
    r.fill(5, (2.2, 1.4))


def drying(M, coll):
    """物干し部屋：雨の日の洗濯物を干す、屋根裏の広い部屋"""
    r = Room(M, coll, "Drying_Room", pl.DRYING, 980)
    G = "wood_drab"
    r.door(r.W, *pl.D_DRYING, G, 1.98, .10, .08)
    for q in pl.WIN_REAR3[2:]:
        r.window(r.N, *q, G, 2, (.5,), case=.08, sill=.07)
    r.finish("plaster_attic", dict(h=1.05, mat=G, pitch=.40), None, G, floor=boards(M, "floor_scrub", r, "x", .17), trim=G, ceil="wood_attic_boards")
    m = r.m
    for y in np.arange(r.y0 + .6, r.y1, 1.25):                                 # 梁
        m.box((r.x0, y - .07, r.z + r.H - .20), (r.x1, y + .07, r.z + r.H - .001), M["wood_attic"], m.jitter(.1), .012)
    for x in (r.x0, r.x1):
        for y in np.arange(r.y0 + .6, r.y1, 1.25):
            sx = 1 if x == r.x0 else -1
            if sx > 0 and pl.D_DRYING[0] - .15 < y < pl.D_DRYING[1] + .15:      # 戸口の前には立てない
                continue
            m.box((x, y - .06, r.z), (x + sx * .06, y + .06, r.z + r.H - .20), M["wood_attic"], m.jitter(.1), .008)
    r.save("Beams")
    m = r.m
    z = r.z + 2.12
    A = lambda y: ((r.x0 + .06, y, z), (r.x1 - .06, y, z))
    pr.wash_line(m, M, *A(8.35), [(.55, 2.35, 1.45, "sheet"), (2.55, 3.05, .55, "linen_plain"), (3.15, 4.75, 1.35, "quilt_blue")], 1)
    pr.wash_line(m, M, *A(11.95), [(.45, 1.0, .75, "linen"), (1.10, 1.6, .65, "linen_plain"), (1.75, 3.45, 1.40, "sheet"), (3.7, 4.2, .60, "quilt_red")], 2)
    r.save("Wash_Line")
    m = r.m
    fu.place(m, 10.5, 10.1, 0, r.z)
    kitchen_table(m, M, 1.7, .80, .84)
    for k in range(4):
        with local(m, (-.5, 0, .84 + k * .04), m.rng.uniform(-4, 4)):
            m.box((-.2, -.27, 0), (.2, .27, .038), M[("sheet", "linen", "quilt_blue")[k % 3]], None, .013)
    with local(m, (.35, .08, .84), 160):
        iron(m, M)
    fu.place(m, 11.9, 9.0, 0, r.z)
    basket(m, M, 0, 0, 0, .27, .26)
    fu.superbox(m, (0, 0, .25), (.42, .42, .16), M["linen_plain"], .7, nu=24, nv=10, crown=.4)
    fu.place(m, 9.0, 10.6, 0, r.z)
    basket(m, M, 0, 0, 0, .24, .22)
    fu.place(m, 12.62, 12.3, 180, r.z)
    m.lathe([(.27, 0), (.28, .02), (.31, .42), (.325, .44), (.305, .44), (.27, .05), (.001, .04)], M["tin"], (0, 0, 0), 36)       # 金だらい
    fu.place(m, 12.50, 10.15, -90, r.z)                                        # 湯を沸かし、アイロンを温めるストーブ
    pd.stove(m, M, 0, 0, 0, r.H, .92, .19)
    m.box((-.40, -.45, 0), (.40, .40, .012), M["tile_brick"])
    pot(m, M, 0, .0, .92, .12, .15, "copper")
    fu.place(m, 12.45, 7.35, 150, r.z)
    pr.trunk(m, M, seed=2)
    fu.place(m, 8.15, 7.30, -20, r.z)
    pr.crate(m, M, .7, .5, .5)
    m.world()
    r.save("Furniture")
    r.lamps([("oil", 10.3, 10.1, .60)], 36)
    r.fill(9)


def build(M, coll):
    pantry(M, coll)
    linen(M, coll)
    sewing(M, coll)
    stairtop(M, coll)
    garret(M, coll)
    drying(M, coll)
