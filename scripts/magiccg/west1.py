# -*- coding: utf-8 -*-
"""1階の西：食堂・図書室・音楽室・洗面所・裏廊下（イメージ画像がないので、建物に合わせた推定）。

ホールの左の扉の先が食堂。列柱の廊へ出るガラス扉と、外の煙突につながる暖炉がある。
食堂の奥が図書室、その先の左の棟が音楽室。北側の裏廊下は、使用人が台所から食事を運ぶ道で、洗面所と、ホールの暖炉の裏を抜ける細い通路につながる。
"""

from . import furniture as fu
from . import period as pd
from . import plan as pl
from . import props as pr
from .kitchen import basket, local
from .parts import bracket_iron, globe
from .period import LOW
from .rooms import Room, boards, encaustic, french, leaf, parquet

DEEP = pd.DEEP


def dining(M, coll):
    """食堂：深紅のダマスクの壁紙に、マホガニーの腰羽目と格天井。木彫りの暖炉と、10人がけの食卓"""
    r = Room(M, coll, "Dining", pl.DINING, 800)
    W = "wood_maho"
    x0, x1, y0, y1 = r.x0, r.x1, r.y0, r.y1
    r.pelmet, r.rose = W, None
    r.door(r.E, *pl.hall.DOOR_L, W)
    r.door(r.W, *pl.D_LIB, W)
    r.door(r.N, *pl.D_DINING_N, W, 2.10)
    french(r, r.S, *pl.FRENCH[:2], 2.12, pl.FRENCH[3], W, "Door_Dining_Garden", y0 - .235, -1)
    leaf("Door_Hall_Left", "x", x1, *pl.hall.DOOR_L, 0, 2.05, -1, "a", (W, "wood_door"))
    leaf("Door_Dining_Library", "x", x0 - .20, *pl.D_LIB, 0, 2.05, -1, "b", ("wood_jac", W))
    mid = sum(pl.D_DINING_N) / 2
    leaf("Door_Dining_Passage_1", "y", y1 + .20, pl.D_DINING_N[0], mid, 0, 2.10, 1, "a", ("wood_oak", W))
    leaf("Door_Dining_Passage_2", "y", y1 + .20, mid, pl.D_DINING_N[1], 0, 2.10, 1, "b", ("wood_oak", W))
    dado, fr = dict(h=.98, mat=W, pitch=.56, rail=.16, field="lincrusta"), ("frieze_gold", 2.46)
    b = r.breast(r.S, -8.56, -6.68, .30, "paper_dining", DEEP, W, W, pd.mouth(1.60, 1.24), dado, 1.60, fr)
    r.finish("paper_dining", dado, DEEP, floor=parquet(M, r), papered=True, trim=W, ceil=None, frieze=fr)
    r.drapes(r.S, *r.S.span(*pl.FRENCH[:2]), 0, 2.72, "curtain_wine")
    for s, d, h in ((r.E, pl.hall.DOOR_L, 2.05), (r.W, pl.D_LIB, 2.05), (r.N, pl.D_DINING_N, 2.10)):
        pd.overdoor(s.w, *s.span(*d), h, W, False)
    pd.dentils(r, W)
    r.save("Trim")
    pd.coffer(r, 4, 7, W, "ceil_gilt")
    r.save("Ceiling")

    m = r.m
    b.m = m
    p = pd.hearth(b, 1.60, 1.24, W, "tile_oxblood", slab="encaustic_brown")
    pd.overmantel(b, 1.60, 1.24, 1.42, W)
    b.on()
    pd.garniture(m, M, 0, -.15, 1.285, 0, 1.5)
    m.world()
    r.save("Fireplace")
    r.glow(p, 7, None, "#FF8A3C")

    m = r.mesh(1)
    fu.place(m, -6.0, 9.2, -90)
    pr.dining_table(m, M)
    z = .75
    m.box((-.24, -2.0, z), (.24, 2.0, z + .003), M["linen_plain"])
    for k in range(4):
        y = -1.53 + k * 1.02
        pr.setting(m, M, -.40, y, z, -90)
        pr.setting(m, M, .40, y, z, 90)
    pr.setting(m, M, 0, -1.98, z, 0)
    pr.setting(m, M, 0, 1.98, z, 180)
    for y in (-1.02, 1.02):
        with local(m, (0, y, 0)):
            pr.candelabra(m, M, z + .003, .40, 4)
    pr.tureen(m, M, 0, -.45, z + .003)
    with local(m, (0, .12, 0)):
        fu.bouquet(m, M, z + .003, 6, "petal_cream", 12, "silver", .18, .16)
    r.put(m, "Table")
    m = r.mesh(2)
    for k in range(4):
        for s in (-1, 1):
            fu.place(m, -6.0 + s * .93, 9.2 - 1.53 + k * 1.02 + m.rng.uniform(-.02, .02), 180 if s > 0 else 0)
            pr.dining_chair(m, M)
    for s in (-1, 1):
        fu.place(m, -6.0, 9.2 + s * 2.52, -90 if s > 0 else 90)
        pr.dining_chair(m, M, arms=True)
    r.put(m, "Chairs")
    r.rug(-7.62, -4.38, 6.35, 12.05, "rug_dining")

    m = r.mesh(3)
    e, n, w = r.E.w, r.N.w, r.W.w
    for q in (e, n, w):
        q.m = m
    a, c = r.E.span(8.0, 10.6)
    pr.sideboard(e, a, c, .54, .96, W, back=.80)
    e.on()
    pr.tureen(m, M, a + .42, -.30, .96, .14)
    for k in range(3):
        pr.decanter(m, M, c - .30 - k * .14, -.25 - .06 * (k % 2), .96, .25 - .02 * k, ("tea", "soup", "tea")[k])
    for k in range(4):
        pr.wine_glass(m, M, c - .78 - k * .085, -.22 - .08 * (k % 2), .96)
    with local(m, ((a + c) / 2, -.27, 0)):
        pr.candelabra(m, M, .96, .36, 4)
    m.world()
    pr.vitrine(n, -8.45, -7.02, 2.30, .40, W, 3)
    r.put(m, "Sideboard")
    m = r.mesh(4)
    fu.place(m, -4.35, y1 - .03, -90)
    fu.longcase_clock(m, M, mat="wood_red")
    fu.place(m, x0 + .24, 7.35, 0)
    fu.console(m, M, .95, .40, .80, W)
    fu.bouquet(m, M, .80, 9, "petal_yellow", 9, "tile_peacock", .20, .13)
    r.put(m, "Clock")
    m = r.mesh(5)
    for q in (e, n, w):
        q.m = m
    pd.hung(w, 6.70, 8.00, 1.42, 2.32, 2.46, canvas="canvas_lake", W=.09)
    pd.hung(w, 11.35, 12.15, 1.22, 2.26, 2.46, canvas="canvas_gent", W=.10)
    pd.hung(e, -12.75, -11.95, 1.22, 2.26, 2.46, canvas="canvas_lady", W=.10)
    pd.bell_pull(w, 5.55)                                                       # 使用人を呼ぶ引き紐（裏廊下と台所の鈴につながる）
    r.put(m, "Pictures")
    for q, x in ((w, 8.60), (w, 11.02), (e, -11.35), (e, -7.55)):
        r.bracket(q, x, 1.80, 2, 6)
    r.lamps([("gas6", -6.0, 9.2, 1.0)], 140)
    r.fill(46)


def library(M, coll):
    """図書室：黒い樫の羽目板と、緑と金の型押しの革紙。漆喰の組み紐の天井、暖炉、壁いっぱいの本棚と梯子"""
    r = Room(M, coll, "Library", pl.LIBRARY, 820)
    W = "wood_jac"
    r.pelmet = W
    r.door(r.E, *pl.D_LIB, W)
    r.door(r.W, *pl.D_MUSIC, W)
    r.door(r.N, *pl.D_LIB_N, W)
    for q in pl.WIN_LIB:
        r.window(r.S, *q, W, 3, (.34, .68), drape="curtain_moss", lead=(.68, 1))
    leaf("Door_Library_Music", "x", r.x0 - .20, *pl.D_MUSIC, 0, 2.05, -1, "a", ("wood_walnut", W))
    leaf("Door_Library_Passage", "y", r.y1 + .20, *pl.D_LIB_N, 0, 2.05, 1, "b", ("wood_oak", W))
    dado = dict(h=1.10, mat=W, pitch=.42, tiers=2)
    b = r.breast(r.W, 10.35, 12.25, .36, "paper_leather_green", DEEP, W, W, pd.mouth(1.60, 1.24), dado, 1.60)
    r.finish("paper_leather_green", dado, DEEP, floor=boards(M, "floor_old", r, "x", .18), trim=W, papered=True, ceil="plaster_ceil")
    for s, d in ((r.E, pl.D_LIB), (r.W, pl.D_MUSIC), (r.N, pl.D_LIB_N)):
        pd.overdoor(s.w, *s.span(*d), 2.05, W, False)
    pd.dentils(r, W)
    r.save("Trim")
    pd.strapwork(r, 1.12)
    r.save("Ceiling")
    m = b.m = r.m
    p = pd.hearth(b, 1.60, 1.24, W, "tile_bottle", slab="encaustic_red")
    pd.overmantel(b, 1.60, 1.24, 1.42, W, mirror="canvas_moor")
    b.on()
    pd.garniture(m, M, 0, -.15, 1.285, 1, 1.5)
    m.world()
    r.save("Fireplace")
    r.glow(p, 8, None, "#FF8A3C")

    m = r.m
    H = 2.72
    w, n, e, s = r.W.w, r.N.w, r.E.w, r.S.w
    pr.bookcase(w, 6.95, 8.14, H, .34, W, 1, seed=1)
    pr.bookcase(w, 9.46, 10.33, H, .34, W, 1, seed=2)
    pr.bookcase(w, 12.27, 13.18, H, .34, W, 1, seed=6)
    pr.bookcase(n, r.x0 + .36, -10.24, H, .34, W, 4, seed=3)
    pr.bookcase(e, -9.14, -6.95, H, .34, W, 2, seed=4)
    pr.bookcase(e, -13.18, -10.46, H, .34, W, 3, seed=5)
    r.save("Bookcases")
    m = r.m
    pr.ladder(n, -11.5, 2.18, .34, W)
    pr.ladder(e, -12.4, 2.18, .34, W)
    a, c = r.S.span(-11.96, -11.14)
    pd.hung(s, a + .06, c - .06, 1.32, 2.28, 2.62, "wood_carved", "canvas_woman", .08)
    r.save("Ladders")

    m = r.mesh(1)
    fu.place(m, -10.85, 8.10, 90)                                         # 窓を背にした、大きな机
    pr.desk(m, M, 1.9, .95, .77, W)
    for x in (-.62, .66):
        r.oil(m, x, .05, .77, .50, shade="oil_shade_green", dome=True)
    pr.pile(m, M, -.82, -.24, .77, 4, 1, 20)
    pr.pile(m, M, .22, -.26, .77, 2, 2, 80)
    pr.papers(m, M, .0, .16, .772, 4, 3)
    pr.inkwell(m, M, .30, .20, .772)
    fu.place(m, -10.85, 7.32, 90)
    pr.dining_chair(m, M, W, "leather_green", True)
    r.put(m, "Desk")
    m = r.mesh(2)
    for y, f in ((10.35, 148), (12.25, 212)):
        fu.place(m, -12.30, y, f)
        pd.wing_chair(m, M, "leather_green", W)
    fu.place(m, -11.95, 11.30, 180)
    pr.tea_table(m, M, .32, .58)
    pr.tea_set(m, M, .02, .04, .58)
    r.put(m, "Chairs")
    m = r.mesh(3)
    fu.place(m, -13.35, 7.35, -45)
    pr.globe_stand(m, M)
    r.put(m, "Globe")
    r.rug(-13.30, -10.55, 10.05, 12.55, "rug_lib", True)
    r.rug(-12.45, -9.25, 7.35, 9.10, "rug_lib", True)
    r.lamps([("gas3", -11.6, 9.4, .80), ("gas3", -11.6, 12.2, .80)], 34)
    r.fill(11)


def music(M, coll):
    """音楽室：左の棟の1階。青緑のダマスクと胡桃の木に、灰色の大理石の暖炉と金の鏡。紫檀のグランドピアノとハープ"""
    r = Room(M, coll, "Music", pl.MUSIC, 840)
    W = "wood_walnut"
    r.pelmet = W
    r.door(r.E, *pl.D_MUSIC, W)
    for q in pl.WIN_WING1:
        r.window(r.S, *q, W, 2, (.34, .68), drape="curtain_blue")
    for q in pl.WIN_WEST1[:2]:
        r.window(r.W, *q, W, 2, (.34, .68), drape="curtain_blue")
    dado, fr = dict(h=.82, mat=W, pitch=.56), ("frieze_gold", 2.50)
    b = r.breast(r.N, -17.90, -16.00, .30, "paper_music", DEEP, W, W, (-.44, .44, 0, .68), dado, 1.76, fr)
    r.finish("paper_music", dado, DEEP, W, floor=parquet(M, r), papered=True, trim=W, ceil="plaster_ceil", frieze=fr)
    pd.overdoor(r.E.w, *r.E.span(*pl.D_MUSIC), 2.05, W, False)
    r.save("Trim")
    pd.strapwork(r, 1.10)
    r.save("Ceiling")
    m = b.m = r.m
    fu.fireplace(m, M, b, 1.70, 1.10, "marble_grey")
    fu.carved_frame(m, M, b, -.62, .62, 1.18, 2.44, .11, "gilt", "mirror")
    b.on()
    pd.garniture(m, M, 0, -.19, 1.10, 0, 1.45)
    m.world()
    r.save("Fireplace")
    m = r.mesh(1)
    fu.place(m, -17.35, 6.10, 0)
    pr.grand_piano(m, M)
    r.put(m, "Piano")
    m = r.mesh(2)
    fu.place(m, -15.93, 6.10, 0)
    pr.piano_bench(m, M, cloth="velvet_blue")
    fu.place(m, -15.35, 4.85, 35)
    pr.harp(m, M)
    fu.place(m, -16.05, 4.62, 70)
    pr.stool(m, M, .18, .47, "wood_walnut", "velvet_blue", 4)
    fu.place(m, -18.35, 4.65, 50)
    pr.music_stand(m, M)
    r.put(m, "Harp")
    m = r.mesh(3)
    fu.place(m, -16.95, 7.72, 90)
    fu.rococo_seat(m, M, 1.95, .80, 3, mat="velvet_blue", wood=W)
    for x, y, f in ((-18.35, 9.30, 15), (-15.45, 9.75, 190)):
        fu.place(m, x, y, f)
        fu.rococo_seat(m, M, .78, .74, mat="velvet_blue", wood=W)
    r.put(m, "Seats")
    m = r.mesh(4)
    n, e, s = r.N.w, r.E.w, r.S.w
    for q in (n, e, s):
        q.m = m
    fu.place(m, r.x1 - .25, 7.55, 180)
    fu.console(m, M, .80, .42, .76, W)
    pr.gramophone(m, M, .76)
    pd.oval(n, -18.45, 1.62, .22, .29, "canvas_woman")
    pd.oval(n, -15.30, 1.62, .22, .29, "canvas_cut")
    a, c = r.E.span(5.15, 6.75)
    pd.hung(e, a, c, 1.32, 2.32, 2.50, canvas="canvas_lake", W=.09)
    r.put(m, "Pictures")
    for q, x in ((n, -18.10), (n, -15.72), (e, -4.62)):
        r.bracket(q, x, 1.78, 2)
    r.rug(-18.35, -15.35, 7.20, 9.75, "rug_music", True)
    r.lamps([("gas5", -16.95, 7.3, .85)], 34)
    r.fill(6)


def wash(M, coll):
    """洗面所：瓶色の帯を通したクリーム色のタイルと、象嵌タイルの床。マホガニーの仕切りの奥に、箱に納めた便器"""
    r = Room(M, coll, "Washroom", pl.WASH, 860)
    W = "wood_maho"
    r.door(r.N, *pl.D_WASH, W)
    r.window(r.W, *pl.WIN_WEST1[2], W, 2, (.5,), sill=.07, lead=(0, 1))
    leaf("Door_Washroom", "y", r.y1, *pl.D_WASH, 0, 2.05, -1, "b", (W, "wood_oak"), SIX4)
    r.finish("plaster_buff", dict(h=1.45, tile="tile_cream", band="tile_bottle"), pd.LOW, "tile_bottle", floor=lambda m: encaustic(m, M, r.x0, r.x1, r.y0, r.y1, 0, "encaustic_brown"), trim=W, ceil="boards_buff")
    m = r.m
    xp = -17.42                                                        # 便所との仕切り
    for x, o in ((xp - .035, (0, -1, 0)), (xp + .035, (0, 1, 0))):
        w = pd.Wall(m, M, (x, 0, 0), o)
        a, b = sorted((r.y0 * o[1], 12.45 * o[1]))
        w.framed(a, b, .0, 2.02, [(a + (b - a) * k / 3 + .06, a + (b - a) * (k + 1) / 3 - .06, *z) for k in range(3) for z in ((.16, .92), (1.06, 1.90))], W, .0, w=.024)
        w.strip(a, b, 0, [(.018, 0), (.018, .10), (0, .125)], W)
    m.box((xp - .06, r.y0, 2.02), (xp + .06, 12.47, 2.08), M[W], None, .008)
    m.lathe([(.048, 0), (.050, 2.06), (.062, 2.09), (.040, 2.12), (.055, 2.17), (.030, 2.23), (.001, 2.25)], M[W], (xp, 12.45, 0), 14)
    s, w = r.S.w, r.W.w
    pd.water_closet(s, 18.22)
    pd.washstand(s, 15.42, .98)
    pd.washstand(s, 16.52, .98)
    pr.towel_rail(r.E.w, *r.E.span(11.75, 12.75), 1.25, 2, 5)
    for x in (14.80, 15.97, 17.12):
        r.bracket(s, x, 1.88, R=.13)
    m.lathe([(.14, 0), (.15, .02), (.17, .28), (.175, .30), (.165, .30), (.15, .04), (.001, .03)], M["basket"], (-14.88, 12.95, 0), 26)
    r.save("Fittings")
    r.lamps([("oil", -18.2, 12.6, .75)], 9)
    r.fill(5)


SIX4 = ((.22, .92), (1.04, None))


def passage(M, coll):
    """裏廊下：北の窓が並ぶ、使用人の通り道。梁の見える天井に角灯を下げ、壁に呼び鈴の並んだ板"""
    r = Room(M, coll, "Back_Passage", pl.PASSAGE1, 880)
    W = "wood_oak"
    for d, h in ((pl.D_WASH, 2.05), (pl.D_LIB_N, 2.05), (pl.D_DINING_N, 2.10)):
        r.door(r.S, *d, W, h)
    r.door(r.E, *pl.D_SLIP, W, 2.0, .05, .045)
    for q in pl.WIN_NORTH1[:5]:
        r.window(r.N, *q, W, 2, (.36, .70), light=.25)
    r.finish("plaster_buff", dict(h=1.15, mat=W, pitch=.44), None, W, floor=boards(M, "floor_old", r, "x", .17), trim=W, ceil="plaster_ceil")
    pd.beams(r, 11, "y", W, .15, .15, corbels=False)
    r.save("Beams")
    m = r.m
    n, s = r.N.w, r.S.w
    for c in (-16.15, -12.65, -9.15):                                      # 窓の間の放熱器
        fu.radiator(n, c - .75, c + .75, .74, .15, "radiator", .06)
    for x, c in ((-16.15, "canvas_moor"), (-12.65, "canvas_map"), (-9.15, "canvas_coast"), (-5.65, "canvas_hall")):
        n.picture(x - .48, x + .48, 1.42, 2.16, "wood_carved" if c != "canvas_map" else "wood_black", c, .045)
    bells(s, *r.S.span(-8.75, -7.05), 2.02)
    hooks(s, *r.S.span(-13.9, -11.6), 1.62)
    r.save("Fittings")
    m = r.mesh(1)
    fu.place(m, -12.75, r.y0 + .33, 90)
    pd.settle(m, M, 1.9, 1.12, .50, W, None)
    fu.place(m, -7.9, r.y0 + .24, 90)
    fu.console(m, M, 1.1, .38, .82, W)
    pr.lantern(m, M, -.36, .02, .82, False)
    basket(m, M, .28, 0, .82, .17, .12)
    fu.place(m, r.x0 + .30, 14.6, 0)
    fu.chest(m, M, 1.1, .42, .52, W)
    fu.place(m, -4.2, r.y0 + .30, 90)
    m.lathe([(.12, 0), (.13, .02), (.15, .50), (.165, .52), (.155, .52), (.14, .04), (.001, .03)], M["brass_old"], (0, 0, 0), 26)      # 傘立て
    for k, (a, b) in enumerate(((.05, .03), (-.06, .02), (.02, -.07))):
        m.tube([(a * .5, b * .5, .04), (a * 1.6, b * 1.6, .86)], [.012, .016], M[("dress_a", "book_black", "dress_c")[k]], sides=8)
        m.tube([(a * 1.6, b * 1.6, .86), (a * 1.7, b * 1.7, .93), (a * 1.7 + .03, b * 1.7, .97), (a * 1.7 + .07, b * 1.7, .95)], .009, M["wood_oak"], sides=7)
    r.put(m, "Furniture")
    r.rug(-18.2, -4.0, 14.18, 15.02, "runner", True)
    r.lamps([("lantern", x, 14.6, .85) for x in (-16.15, -11.2, -5.65)], 9)
    r.fill(6, (12, .9))
    slip(M, coll)


def bells(w, x0, x1, z, n=9):
    """使用人を呼ぶ鈴の並んだ板"""
    m, M = w.m, w.M
    w.rect(x0, x1, z - .10, z + .32, 0, .022, "wood_dark", None, .006)
    w.strip(x0 - .02, x1 + .02, z + .32, [(.022, 0), (.05, .02), (.05, .035), (0, .04)], "wood_dark")
    w.on()
    for k in range(n):
        x = x0 + (x1 - x0) * (k + .5) / n
        m.box((x - .055, -.026, z - .08), (x + .055, -.022, z - .045), M["paper"], .95, .001)
        P = [(x - .025, -.03, z + .24), (x, -.075, z + .28), (x + .035, -.085, z + .22), (x + .03, -.080, z + .14)]
        m.tube(P, .0035, M["brass_pale"], sides=5)
        m.lathe([(.034, 0), (.030, .006), (.022, .030), (.014, .046), (.004, .052), (.004, .062)], M["brass"], (x + .03, -.080, z + .075), 18)
        globe(m, (x + .03, -.080, z + .072), .008, M["iron_black"], 8)
    m.tube([(x0 + .04, -.028, z + .29), (x1 - .04, -.028, z + .29)], .003, M["copper"], sides=5)
    m.world()


def hooks(w, x0, x1, z, n=8, seed=2, coats=("dress_b", None, "dress_a", None, None, "linen_plain", "dress_c", None)):
    """外套掛け"""
    m, M = w.m, w.M
    w.rect(x0, x1, z - .06, z + .06, 0, .024, "wood_oak", None, .006)
    for k in range(n):
        x = x0 + (x1 - x0) * (k + .5) / n
        w.on()
        m.tube([(x, -.024, z + .03), (x, -.075, z + .035), (x, -.09, z + .065)], .006, M["brass_old"], sides=6)
        m.tube([(x, -.024, z - .02), (x, -.055, z - .045), (x, -.075, z - .015)], .006, M["brass_old"], sides=6)
        if coats[k % len(coats)]:
            pr.garment(m, M, x, -.12, z + .055, coats[k % len(coats)], 1.02, .34, 0, seed + k)
        m.world()


def slip(M, coll):
    """ホールの暖炉の裏を抜ける細い通路。配膳室へ出る"""
    r = Room(M, coll, "Slip", pl.SLIP, 900)
    W = "wood_oak"
    r.door(r.W, *pl.D_SLIP, W, 2.0, .05, .045)
    r.door(r.E, *pl.D_SLIP, W, 2.0, .05, .045)
    r.window(r.N, *pl.WIN_NORTH1[5], W, 2, (.5,), case=.08, sill=.05)
    leaf("Door_Slip", "x", r.x0, *pl.D_SLIP, 0, 2.0, 1, "a", (W, W), SIX4, 88)
    r.finish("plaster_buff", dict(h=1.15, mat=W, pitch=.44), LOW, W, floor=boards(M, "floor_old", r, "x", .17), trim=W, ceil="plaster_ceil")
    for x in (-2.35, 1.15):
        bracket_iron(r.N.w, x, 2.02)
    r.S.w.picture(.35, 1.0, 1.35, 1.95, "wood_black", "canvas_map", .03)
    r.save("Lamps")
    for x in (-2.35, 1.15):
        r.glow((x, r.y1 - .225, 1.72), 9, "Lamps")


def build(M, coll):
    dining(M, coll)
    library(M, coll)
    music(M, coll)
    wash(M, coll)
    passage(M, coll)
