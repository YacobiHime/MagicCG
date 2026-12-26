# -*- coding: utf-8 -*-
"""2階の西：客間・撞球室・浴室・衣装部屋（廊下の正面側の3つの扉の先。イメージ画像がないので、建物に合わせた推定）。

3階の床がすぐ上にあるので、どの部屋も天井は低め（2.5m）。左の棟は、廊下側が浴室、正面側が衣装部屋。
"""

import numpy as np

from . import furniture as fu
from . import plan as pl
from . import props as pr
from .kitchen import local
from .parts import bracket_pair
from .rooms import COVE, Room, boards, checker, leaf, parquet
from .west1 import SIX4

ROWS = ((.22, 1.10), (1.26, None))                                             # 2階の廊下の扉と同じ割り付け


def cor_door(r, name, d, mat, hinge="b", angle=86):
    """2階の廊下へ出る扉"""
    r.door(r.N, *d, mat, 2.22, .075, .10)
    leaf(name, "y", r.y1, *d, r.z, 2.22, -1, hinge, (mat, "wood_cor_door"), ROWS, angle)


def guest(M, coll):
    """客間：青い縦縞の壁紙と、天蓋のある寝台"""
    r = Room(M, coll, "Guest", pl.GUEST, 1000)
    W = "wood_maho"
    cor_door(r, "Door_Guest", pl.D_GUEST, W)
    for q in pl.WIN_LAND2:
        r.window(r.S, *q, "wood_white", 2, (.36, .70), drape="curtain_blue")
    b = r.breast(r.S, -8.52, -6.78, .20, "paper_guest", None, "wood_white", "wood_white")
    r.finish("paper_guest", None, COVE, "wood_white", floor=boards(M, "wood_floor", r, "y", .15), papered=True, trim="wood_white")
    m = r.mesh(1)
    b.m = m
    fu.fireplace(m, M, b, 1.40, 1.02)
    b.picture(-.50, .50, 1.20, 1.98, "gilt", "canvas_coast", .07)
    b.on()
    for x in (-.52, .52):
        with local(m, (x, -.17, 0)):
            pr.candle(m, M, 0, 0, 1.06, .17)
            m.lathe([(.045, 0), (.048, .006), (.016, .015), (.012, .03), (.016, .04)], M["brass"], (0, 0, 1.02), 18)
    m.world()
    r.put(m, "Fireplace")
    m = r.mesh(2)
    fu.place(m, -7.42, 9.05, 0, r.z)
    pr.bed(m, M, 1.35, 2.05, W, "quilt_blue", 1.25, .78, .60, 2, "curtain_blue", 3)
    r.put(m, "Bed")
    m = r.mesh(3)
    for y in (7.98, 10.12):
        fu.place(m, -8.33, y, 0, r.z)
        fu.console(m, M, .46, .40, .64, W)
    pr.table_lamp(m, M, 0, 0, .64, .40, "enamel_white")
    fu.place(m, -8.33, 7.98, 0, r.z)
    pr.pile(m, M, .05, 0, .64, 3, 5)
    fu.place(m, -4.55, 5.85, -145, r.z)
    fu.armchair_arts(m, M, .72, .74, "wood_mid", "brocade")
    fu.place(m, -6.25, 5.95, -35, r.z)
    fu.armchair_arts(m, M, .72, .74, "wood_mid", "brocade")
    fu.place(m, -5.42, 5.65, -90, r.z)
    pr.tea_table(m, M, .30, .58)
    pr.flowers(m, M, 0, 0, .58, "petal_white", 8)
    r.put(m, "Seats")
    m = r.mesh(4)
    e, w, n = r.E.w, r.W.w, r.N.w
    for q in (e, w, n):
        q.m = m
    pr.armoire(e, *r.E.span(9.6, 11.4), 2.12, .58, W, 3, True)
    fu.place(m, r.x1 - .30, 7.55, 180, r.z)
    pr.desk(m, M, 1.15, .56, .76, W, "leather_red")
    fu.place(m, r.x1 - .92, 7.55, 0, r.z)
    fu.bentwood_chair(m, M)
    fu.place(m, -7.95, 11.35, 20, r.z)
    pr.trunk(m, M, .85, .48, .46, seed=5)
    fu.place(m, -5.9, 12.75, -90, r.z)
    pr.screen(m, M, 3, .58, 1.70, "wood_maho", "paper_music", 24)
    r.put(m, "Wardrobe")
    m = r.mesh(5)
    for q in (e, w, n):
        q.m = m
    a, c = r.E.span(7.05, 8.05)
    e.picture(a, c, 1.25, 1.95, canvas="canvas_lake", w=.06)
    w.picture(6.35, 7.25, 1.25, 1.90, canvas="canvas_birch", w=.05)
    for x in (-5.0, -9.05):
        bracket_pair(e, x, 1.88)
    bracket_pair(w, 11.2, 1.88)
    r.put(m, "Pictures")
    r.rug(-6.35, -4.05, 7.2, 10.8, "rug_music")
    r.lamps([("bowl", -5.5, 8.6, .50), ("bowl", -6.0, 11.7, .50)], 26)
    r.glow((-8.33, 10.12, r.z + .98), 4, "Seats")
    r.fill(16)


def billiard(M, coll):
    """撞球室：暗い赤の縦縞と、緑の笠の灯"""
    r = Room(M, coll, "Billiard", pl.BILLIARD, 1020)
    W = "wood_lib"
    cor_door(r, "Door_Billiard", pl.D_BILLIARD, W, "a")
    for q in pl.WIN_BIL:
        r.window(r.S, *q, W, 2, (.36, .70), drape="curtain_wine")
    r.finish("paper_billiard", dict(h=.90, mat=W, pitch=.56), COVE, floor=parquet(M, r), papered=True, trim=W)
    m = r.mesh(1)
    fu.place(m, -11.4, 10.15, -90, r.z)
    pr.billiard_table(m, M)
    r.put(m, "Table")
    m = r.mesh(2)
    pr.billiard_lamp(m, M, -11.4, 10.15, r.z + r.H, .72)
    r.put(m, "Table_Lamp")
    for k in range(3):
        r.glow((-11.4 + (k - 1) * .525, 10.15, r.z + r.H - .72 + .01), 17, "Table_Lamp")
    m = r.mesh(3)
    e, w, n, s = r.E.w, r.W.w, r.N.w, r.S.w
    for q in (e, w, n, s):
        q.m = m
    pr.cue_rack(w, 10.15, 7, W)
    n.rect(-13.35, -12.35, 1.25, 1.85, 0, .03, W, None, .006)                    # 点数盤
    n.quad(-13.29, -12.41, 1.31, 1.79, "soot", .032)
    for j in range(2):
        n.rect(-13.25, -12.45, 1.42 + j * .20, 1.43 + j * .20, .032, .045, "brass")
        for k in range(10):
            n.rect(-13.22 + k * .045 + (.32 if k > 3 + 3 * j else 0), -13.19 + k * .045 + (.32 if k > 3 + 3 * j else 0), 1.40 + j * .20, 1.45 + j * .20, .036, .060, "ivory" if j else "book_r", None, .004)
    a, c = r.E.span(9.25, 11.05)
    pr.sideboard(e, a, c, .46, .92, W, ((1, "door"), (1, "door")), .0)
    e.on()
    for k in range(4):
        pr.decanter(m, M, a + .30 + k * .15, -.20 - .05 * (k % 2), .92, .24 - .015 * k, ("tea", "soup", "tea", "soup")[k])
    for k in range(5):
        pr.wine_glass(m, M, c - .30 - k * .09, -.18 - .07 * (k % 2), .92, .09, .030)
    m.world()
    e.picture(a + .15, c - .15, 1.22, 2.02, canvas="canvas_moor", w=.07)
    w.picture(7.6, 8.7, 1.25, 1.95, canvas="canvas_hall", w=.06)
    a, c = r.E.span(7.5, 8.5)
    e.picture(a, c, 1.25, 1.95, "wood_black", "canvas_map", .04)
    r.put(m, "Fittings")
    m = r.mesh(4)
    for x, f in ((-13.25, 40), (-9.55, 140)):
        fu.place(m, x, 7.75, f, r.z)
        pr.club_chair(m, M, "leather_green")
    fu.place(m, -11.4, 7.45, -90, r.z)
    pr.tea_table(m, M, .32, .56)
    pr.decanter(m, M, .08, .03, .56)
    pr.wine_glass(m, M, -.08, -.04, .56, .09, .030)
    m.lathe([(.05, 0), (.055, .012), (.045, .014), (.001, .008)], M["glaze"], (-.06, .12, .56), 20)
    fu.place(m, -13.55, 12.4, 0, r.z)
    fu.bench(m, M, 1.5, W)
    r.put(m, "Seats")
    r.rug(-13.15, -9.65, 8.9, 11.4, "rug_dining", True)
    r.lamps([("bowl", -11.4, 7.9, .48), ("bowl", -11.2, 12.5, .48)], 15)
    r.fill(14)


def bath(M, coll):
    """浴室：猫脚の浴槽。壁は白いタイルに緑の帯"""
    r = Room(M, coll, "Bathroom", pl.BATH, 1040)
    W = "wood_white"
    cor_door(r, "Door_Bathroom", pl.D_BATH, W)
    r.door(r.S, *pl.D_DRESS, W)
    leaf("Door_Dressing", "y", r.y0 - .20, *pl.D_DRESS, r.z, 2.05, -1, "a", (W, W), SIX4, 86)
    r.window(r.W, *pl.WIN_WEST2[1], W, 2, (.5,), sill=.07)
    r.finish("plaster_blue", dict(h=1.30, tile="tile_wall", band="tile_green"), COVE, "tile_green", floor=lambda m: checker(m, M, r.x0, r.x1, r.y0, r.y1, r.z, ("tile_white", "tile_green"), .22), trim=W)
    m = r.mesh(1)
    fu.place(m, -18.35, 11.35, 0, r.z)
    pr.tub(m, M)
    r.put(m, "Tub")
    m = r.mesh(2)
    for q in (r.E.w, r.S.w, r.W.w, r.N.w):
        q.m = m
    for y in (10.15, 11.15):
        pr.basin(r.E.w, -y, .84, mirror="wood_white")
    pr.toilet(r.S.w, 18.05)
    pr.towel_rail(r.S.w, *r.S.span(-17.45, -16.65), 1.12, 1, 3)
    pr.towel_rail(r.N.w, *r.N.span(-18.4, -17.3), 1.15, 2, 6)
    fu.radiator(r.N.w, *r.N.span(-16.75, -15.85), .68, .14, "radiator_white", .05)
    r.put(m, "Fittings")
    m = r.mesh(3)
    fu.place(m, -17.25, 12.75, -90, r.z)
    pr.stool(m, M, .18, .46, "wood_white")
    fu.superbox(m, (0, 0, .50), (.26, .20, .07), M["linen_plain"], .5, nu=24, nv=10)
    fu.place(m, -14.52, 12.35, 180, r.z)                                      # 籐の洗濯かご
    m.lathe([(.18, 0), (.19, .02), (.215, .52), (.225, .54), (.225, .56), (.12, .60), (.001, .605)], M["basket"], (0, 0, 0), 30)
    fu.place(m, -17.35, 11.35, 0, r.z)
    m.box((-.45, -.30, .001), (.45, .30, .014), M["linen_plain"], None, .005)
    r.put(m, "Stool")
    r.lamps([("globe", -16.6, 11.2, .42)], 34)
    r.fill(14)


def dressing(M, coll):
    """衣装部屋：掛けた服と帽子の箱、姿見と化粧台"""
    r = Room(M, coll, "Dressing", pl.DRESSING, 1060)
    W = "wood_white"
    r.door(r.N, *pl.D_DRESS, W)
    for q in pl.WIN_WING2:
        r.window(r.S, *q, W, 2, (.36, .70), drape="curtain_rose")
    r.window(r.W, *pl.WIN_WEST2[0], W, 2, (.36, .70), drape="curtain_rose")
    r.finish("paper_master", None, COVE, W, floor=boards(M, "wood_floor", r, "x", .15), papered=True, trim=W)
    m = r.mesh(1)
    e, w, n = r.E.w, r.W.w, r.N.w
    for q in (e, w, n):
        q.m = m
    a, c = r.E.span(4.35, 8.45)
    for x in np.linspace(a, c, 5):                                             # 服を掛ける、扉のない棚
        e.rect(x - .02, x + .02, 0, 2.12, 0, .56, W, None, .004)
    e.rect(a - .02, c + .02, 2.12, 2.16, 0, .60, W, None, .006)
    e.rect(a, c, 1.78, 1.80, .02, .55, W, None, .003)
    e.rect(a, c, .16, .19, .02, .55, W, None, .003)
    e.on()
    m.tube([(a, -.29, 1.68), (c, -.29, 1.68)], .013, M["brass"], sides=9)
    r.put(m, "Closet")
    m = r.mesh(2)
    e.m = m
    e.on()
    g = m.rng
    x = a + .12
    mats = ("dress_a", "dress_d", "dress_c", "dress_b", "velvet_blue", "dress_d", "velvet_rose", "dress_a", "velvet_red")
    k = 0
    while x < c - .08:
        if min(abs(x - v) for v in np.linspace(a, c, 5)) > .07 and k % 7 != 5:
            pr.garment(m, M, x, -.29, 1.665, mats[int(g.integers(len(mats)))], float(g.uniform(.85, 1.32)), .38, 90 + float(g.uniform(-12, 12)), k)
        x += .135
        k += 1
    for j, x in enumerate(np.linspace(a + .35, c - .35, 7)):
        if j % 3 != 2:
            pr.hatbox(m, M, x, -.28, 1.802, .15 + .02 * (j % 2), .15 + .03 * (j % 3), ("paper_guest", "paper_music", "paper_garret")[j % 3], ("book_wine", "book_navy", "book_green")[j % 3])
    for j, x in enumerate(np.linspace(a + .25, c - .25, 9)):                   # 靴
        for s in (-1, 1):
            y = -.30
            fu.superbox(m, (x + s * .05, y, .19 + .03), (.075, .23, .06), M["leather" if j % 2 else "glaze"], .7, nu=18, nv=8)
            fu.superbox(m, (x + s * .05, y + .07, .19 + .06), (.07, .09, .09), M["leather" if j % 2 else "glaze"], .8, nu=16, nv=8)
    m.world()
    r.put(m, "Clothes")
    m = r.mesh(3)
    fu.place(m, -16.85, 4.42, 90, r.z)
    pr.vanity(m, M, mat=W)
    fu.place(m, -16.85, 5.05, 90, r.z)
    pr.stool(m, M, .18, .43, W, "velvet_rose", 4)
    fu.place(m, -18.35, 8.15, -40, r.z)
    pr.cheval(m, M, mat=W)
    fu.place(m, -17.35, 7.35, -70, r.z)
    fu.rococo_seat(m, M, .82, .76, mat="velvet_rose")
    r.put(m, "Vanity")
    m = r.mesh(4)
    n.m = m
    n.picture(-18.4, -17.5, 1.25, 1.95, canvas="canvas_birch", w=.05)
    r.put(m, "Picture")
    r.rug(-18.3, -15.7, 5.3, 7.8, "rug_master", True)
    r.lamps([("bowl", -17.0, 6.6, .48)], 34)
    r.fill(12)


def build(M, coll):
    guest(M, coll)
    billiard(M, coll)
    bath(M, coll)
    dressing(M, coll)
