# -*- coding: utf-8 -*-
"""1階の西：食堂・図書室・音楽室・洗面所・裏廊下（イメージ画像がないので、建物に合わせた推定）。

ホールの左の扉の先が食堂。列柱の廊へ出るガラス扉と、外の煙突につながる暖炉がある。
食堂の奥が図書室、その先の左の棟が音楽室。北側の裏廊下は、使用人が台所から食事を運ぶ道で、洗面所と、ホールの暖炉の裏を抜ける細い通路につながる。
"""

from . import furniture as fu
from . import plan as pl
from . import props as pr
from .kitchen import basket, local
from .parts import bracket_iron, bracket_pair, globe
from .rooms import CORNICE, COVE, Room, boards, checker, french, leaf, parquet


def dining(M, coll):
    """食堂：深い緑の壁紙、暗い赤の木、10人がけの食卓"""
    r = Room(M, coll, "Dining", pl.DINING, 800)
    W = "wood_maho"
    x0, x1, y0, y1 = r.x0, r.x1, r.y0, r.y1
    r.door(r.E, *pl.hall.DOOR_L, W)
    r.door(r.W, *pl.D_LIB, W)
    r.door(r.N, *pl.D_DINING_N, W, 2.10)
    french(r, r.S, *pl.FRENCH[:2], 2.12, pl.FRENCH[3], W, "Door_Dining_Garden", y0 - .235, -1)
    leaf("Door_Hall_Left", "x", x1, *pl.hall.DOOR_L, 0, 2.05, -1, "a", (W, "wood_door"))
    leaf("Door_Dining_Library", "x", x0 - .20, *pl.D_LIB, 0, 2.05, -1, "b", ("wood_lib", W))
    mid = sum(pl.D_DINING_N) / 2
    leaf("Door_Dining_Passage_1", "y", y1 + .20, pl.D_DINING_N[0], mid, 0, 2.10, 1, "a", ("wood_oak", W))
    leaf("Door_Dining_Passage_2", "y", y1 + .20, mid, pl.D_DINING_N[1], 0, 2.10, 1, "b", ("wood_oak", W))
    b = r.breast(r.S, -8.52, -6.72, .22, "paper_dining", CORNICE, W, W)
    r.finish("paper_dining", dict(h=.92, mat=W, pitch=.62), CORNICE, floor=parquet(M, r), papered=True, trim=W)
    r.drapes(r.S, *r.S.span(*pl.FRENCH[:2]), 0, 2.72, "curtain_wine")

    m = r.m
    b.m = m
    fu.fireplace(m, M, b, 1.56, 1.10)
    fu.carved_frame(m, M, b, -.56, .56, 1.26, 2.52, .10, "gilt", "mirror")
    for x in (-.62, .62):
        b.on()
        with local(m, (x, -.17, 0)):
            pr.candelabra(m, M, 1.10, .30, 3, "brass")
        m.world()
    b.on()
    m.lathe([(.07, 0), (.075, .012), (.03, .03), (.055, .10), (.10, .17), (.10, .19), (.04, .24), (.03, .25)], M["porcelain"], (0, -.19, 1.10), 28)
    r.save("Fireplace")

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
            pr.candelabra(m, M, z + .003, .34, 4)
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
    pr.sideboard(e, a, c, .54, .96, W, back=.62)
    e.on()
    pr.tureen(m, M, a + .42, -.30, .96, .14)
    for k in range(3):
        pr.decanter(m, M, c - .30 - k * .14, -.25 - .06 * (k % 2), .96, .25 - .02 * k, ("tea", "soup", "tea")[k])
    for k in range(4):
        pr.wine_glass(m, M, c - .78 - k * .085, -.22 - .08 * (k % 2), .96)
    with local(m, ((a + c) / 2, -.27, 0)):
        pr.candelabra(m, M, .96, .30, 4)
    m.world()
    pr.vitrine(n, -8.45, -6.95, 2.30, .40, W, 3)
    r.put(m, "Sideboard")
    m = r.mesh(4)
    fu.place(m, -4.35, y1 - .03, -90)
    fu.longcase_clock(m, M, mat="wood_red")
    fu.place(m, x0 + .24, 7.35, 0)
    fu.console(m, M, .95, .40, .80, W)
    fu.bouquet(m, M, .80, 9, "petal_yellow", 9, "porcelain", .20, .13)
    r.put(m, "Clock")
    m = r.mesh(5)
    for q in (e, n, w):
        q.m = m
    w.picture(6.55, 8.15, 1.52, 2.62, canvas="canvas_lake", w=.09)
    w.picture(11.2, 12.6, 1.45, 2.45, canvas="canvas_moor", w=.08)
    e.picture(-12.75, -11.55, 1.40, 2.35, canvas="canvas_coast", w=.08)
    a, c = r.E.span(7.15, 7.75)
    e.picture(a, c, 1.45, 2.25, canvas="canvas_birch", w=.06)
    for q, x in ((w, 8.72), (w, 10.80), (e, -11.10), (e, -7.62)):
        bracket_pair(q, x, 2.12 if x > 0 else 2.52)
    r.put(m, "Pictures")
    r.chandelier(-6.0, 9.2, 1.05, 75)
    r.glow((-7.62, y0 + .60, 1.55), 8)
    r.fill(45)


def library(M, coll):
    """図書室：壁いっぱいの本棚と梯子、窓ぎわの机、地球儀"""
    r = Room(M, coll, "Library", pl.LIBRARY, 820)
    W = "wood_lib"
    r.door(r.E, *pl.D_LIB, W)
    r.door(r.W, *pl.D_MUSIC, W)
    r.door(r.N, *pl.D_LIB_N, W)
    for q in pl.WIN_LIB:
        r.window(r.S, *q, W, 3, (.34, .68), drape="curtain_green")
    leaf("Door_Library_Music", "x", r.x0 - .20, *pl.D_MUSIC, 0, 2.05, -1, "a", ("wood_white", W))
    leaf("Door_Library_Passage", "y", r.y1 + .20, *pl.D_LIB_N, 0, 2.05, 1, "b", ("wood_oak", W))
    r.finish("plaster_sage", dict(h=.80, mat=W, pitch=.55), CORNICE, floor=boards(M, "wood_floor", r, "x", .16), trim=W)

    m = r.m
    H = 2.72
    w, n, e, s = r.W.w, r.N.w, r.E.w, r.S.w
    pr.bookcase(w, 6.95, 8.14, H, .34, W, 1, seed=1)
    pr.bookcase(w, 9.46, 13.18, H, .34, W, 4, seed=2)
    pr.bookcase(n, r.x0 + .36, -10.24, H, .34, W, 4, seed=3)
    pr.bookcase(e, -9.14, -6.95, H, .34, W, 2, seed=4)
    pr.bookcase(e, -13.18, -10.46, H, .34, W, 3, seed=5)
    r.save("Bookcases")
    m = r.m
    pr.ladder(w, 11.9, 2.18, .34, W)
    pr.ladder(e, -12.4, 2.18, .34, W)
    for x in (-12.75, -10.35):
        fu.radiator(s, *r.S.span(x - .55, x + .55), .66, .16, "radiator", .05, square=True)
    s.picture(*r.S.span(-11.98, -11.12), 1.25, 2.35, "wood_carved", "canvas_hall", .07)
    r.save("Ladders")

    m = r.mesh(1)
    fu.place(m, -11.55, 11.35, -90)                                       # 大きな読書机
    pr.desk(m, M, 1.9, .95, .77, W)
    pr.table_lamp(m, M, -.55, .05, .77)
    pr.table_lamp(m, M, .62, .05, .77)
    pr.pile(m, M, -.78, -.22, .77, 4, 1, 20)
    pr.pile(m, M, .22, -.26, .77, 2, 2, 80)
    pr.papers(m, M, .0, .16, .772, 4, 3)
    pr.inkwell(m, M, .30, .20, .772)
    fu.place(m, -11.5, 12.25, -90)
    pr.dining_chair(m, M, W, "leather_green", True)
    fu.place(m, -11.95, 10.45, 90)
    pr.dining_chair(m, M, W, "leather_green")
    r.put(m, "Desk")
    m = r.mesh(2)
    fu.place(m, -12.95, 8.55, 28)
    pr.club_chair(m, M)
    fu.place(m, -10.45, 8.55, 152)
    pr.club_chair(m, M)
    fu.place(m, -11.72, 8.15, -90)
    pr.tea_table(m, M, .34, .58)
    pr.tea_set(m, M, .02, .02, .58)
    fu.place(m, -13.55, 7.55, -60)
    fu.floor_lamp(m, M, 1.62, .15, "brass_old")
    r.put(m, "Chairs")
    m = r.mesh(3)
    fu.place(m, -10.0, 7.35, -90)
    pr.globe_stand(m, M)
    r.put(m, "Globe")
    r.rug(-13.55, -9.75, 7.55, 10.05, "rug_lib", True)
    r.rug(-13.3, -9.8, 10.55, 12.75, "rug_lib", True)
    r.lamps([("globe", -11.6, 8.6, .75), ("globe", -11.6, 11.3, .75)], 34)
    r.glow((-11.55 + .55, 11.30, 1.02), 5, "Desk")
    r.glow((-11.55 - .62, 11.30, 1.02), 5, "Desk")
    r.fill(18)


def music(M, coll):
    """音楽室：左の棟の1階。明るい灰青の壁紙に、グランドピアノとハープ"""
    r = Room(M, coll, "Music", pl.MUSIC, 840)
    W = "wood_white"
    r.door(r.E, *pl.D_MUSIC, W)
    for q in pl.WIN_WING1:
        r.window(r.S, *q, W, 2, (.34, .68), drape="curtain_blue")
    for q in pl.WIN_WEST1[:2]:
        r.window(r.W, *q, W, 2, (.34, .68), drape="curtain_blue")
    r.finish("paper_music", dict(h=.78, mat=W, pitch=.60), CORNICE, W, floor=parquet(M, r), papered=True, trim=W)
    m = r.mesh(1)
    fu.place(m, -17.35, 6.55, 0)
    pr.grand_piano(m, M)
    r.put(m, "Piano")
    m = r.mesh(2)
    fu.place(m, -15.93, 6.55, 0)
    pr.piano_bench(m, M, cloth="velvet_blue")
    fu.place(m, -15.35, 4.95, 35)
    pr.harp(m, M)
    fu.place(m, -16.05, 4.70, 70)
    pr.stool(m, M, .18, .47, "wood_gold", "velvet_blue", 4)
    fu.place(m, -18.35, 4.75, 50)
    pr.music_stand(m, M)
    r.put(m, "Harp")
    m = r.mesh(3)
    fu.place(m, -16.95, 9.85, -90)
    fu.rococo_seat(m, M, 1.95, .80, 3, mat="velvet_blue")
    for x, f in ((-18.45, -55), (-15.30, -120)):
        fu.place(m, x, 9.35 if f > -90 else 7.75, f)
        fu.rococo_seat(m, M, .78, .74, mat="velvet_blue")
    r.put(m, "Seats")
    m = r.mesh(4)
    n, e, s = r.N.w, r.E.w, r.S.w
    for q in (n, e, s):
        q.m = m
    fu.place(m, r.x1 - .25, 10.02, 180)
    fu.console(m, M, .80, .42, .76, "wood_gold")
    pr.gramophone(m, M, .76)
    fu.carved_frame(m, M, n, -17.65, -16.25, 1.30, 2.55, .10, "gilt", "mirror")
    n.picture(-18.75, -18.05, 1.35, 2.25, canvas="canvas_birch", w=.055)
    a, c = r.E.span(5.6, 7.3)
    e.picture(a, c, 1.35, 2.40, canvas="canvas_lake", w=.08)
    for q, x in ((n, -15.75), (n, -17.92), (e, -4.75), (e, -7.75)):
        bracket_pair(q, x, 1.98)
    for x in (-17.9, -15.7):
        fu.radiator(s, *r.S.span(x - .45, x + .45), .62, .15, "radiator_white", .05, square=True)
    r.put(m, "Pictures")
    r.rug(-18.55, -15.05, 5.05, 9.2, "rug_music")
    r.chandelier(-16.8, 7.5, .95, 34, n=(4, 5), glass="tulip_warm", metal="brass")
    r.fill(16)


def wash(M, coll):
    """洗面所：白いタイルに青い帯。奥に便所"""
    r = Room(M, coll, "Washroom", pl.WASH, 860)
    W = "wood_white"
    r.door(r.N, *pl.D_WASH, W)
    r.window(r.W, *pl.WIN_WEST1[2], W, 2, (.5,), sill=.07)
    leaf("Door_Washroom", "y", r.y1, *pl.D_WASH, 0, 2.05, -1, "b", (W, "wood_oak"), SIX4)
    r.finish("plaster_kit", dict(h=1.45, tile="tile_wall", band="tile_blue"), COVE, "tile_blue", floor=lambda m: checker(m, M, r.x0, r.x1, r.y0, r.y1, 0), trim=W)
    m = r.m
    xp = -17.42                                                        # 便所との仕切り
    for x in (xp - .035, xp + .035):
        m.box((min(x, xp), r.y0, .10), (max(x, xp), 12.45, 2.05), M[W], .97)
    for a, b in ((.10, .24), (1.02, 1.14), (1.96, 2.10)):
        m.box((xp - .05, r.y0, a), (xp + .05, 12.45, b), M[W], None, .004)
    for y in (10.86, 11.65, 12.42):
        m.box((xp - .056, y - .06, 0), (xp + .056, y + .06, 2.14), M[W], None, .006)
    s, w = r.S.w, r.W.w
    pr.toilet(s, 18.28)
    pr.basin(s, 15.95, mirror="wood_white")
    pr.basin(s, 16.75, mirror="wood_white")
    pr.towel_rail(r.E.w, *r.E.span(11.35, 12.35), 1.30, 2, 5)
    fu.radiator(w, 11.85, 12.55, .70, .13, "radiator_white", .05)
    for x in (15.95, 16.75):
        s.on()
        globe(m, (x, -.12, 2.08), .055, M["globe"], 20)
        m.tube([(x, 0, 2.18), (x, -.12, 2.18), (x, -.12, 2.12)], .008, M["brass"], sides=8)
        m.world()
    m.lathe([(.14, 0), (.15, .02), (.17, .28), (.175, .30), (.165, .30), (.15, .04), (.001, .03)], M["basket"], (-14.95, 11.05, 0), 26)
    r.save("Fittings")
    r.lamps([("globe", -16.0, 12.2, .55), ("globe", -18.2, 12.6, .55)], 16)
    r.fill(8)


SIX4 = ((.22, .92), (1.04, None))


def passage(M, coll):
    """裏廊下：北の窓が並ぶ、使用人の通り道。壁に呼び鈴の並んだ板"""
    r = Room(M, coll, "Back_Passage", pl.PASSAGE1, 880)
    W = "wood_oak"
    for d, h in ((pl.D_WASH, 2.05), (pl.D_LIB_N, 2.05), (pl.D_DINING_N, 2.10)):
        r.door(r.S, *d, W, h)
    r.door(r.E, *pl.D_SLIP, W, 2.0, .05, .045)
    for q in pl.WIN_NORTH1[:5]:
        r.window(r.N, *q, W, 2, (.36, .70))
    r.finish("plaster_warm", dict(h=1.05, mat=W, pitch=.52), COVE, W, floor=boards(M, "wood_oak", r, "x", .13), trim=W)
    m = r.m
    n, s = r.N.w, r.S.w
    for c in (-16.15, -12.65, -9.15):                                      # 窓の間の腰掛けと放熱器
        fu.radiator(n, c - .75, c + .75, .74, .15, "radiator", .06)
    for x, c in ((-16.15, "canvas_moor"), (-12.65, "canvas_map"), (-9.15, "canvas_coast"), (-5.65, "canvas_hall")):
        n.picture(x - .48, x + .48, 1.42, 2.16, "wood_carved" if c != "canvas_map" else "wood_black", c, .045)
    bells(s, *r.S.span(-8.75, -7.05), 2.02)
    hooks(s, *r.S.span(-13.9, -11.6), 1.62)
    r.save("Fittings")
    m = r.mesh(1)
    fu.place(m, -12.75, r.y0 + .30, 90)
    fu.bench(m, M, 1.9, W)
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
    r.lamps([("bowl", x, 14.6, .62) for x in (-16.15, -11.2, -5.65)], 15)
    r.fill(14, (12, .9))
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
    r.finish("plaster_warm", dict(h=1.05, mat=W, pitch=.50), COVE, W, floor=boards(M, "wood_oak", r, "x", .115), trim=W)
    m = r.m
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
