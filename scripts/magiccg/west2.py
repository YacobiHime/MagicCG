# -*- coding: utf-8 -*-
"""2階の西：客間・撞球室・浴室・衣装部屋（廊下の正面側の3つの扉の先。イメージ画像がないので、建物に合わせた推定）。

3階の床がすぐ上にあるので、どの部屋も天井は低め（2.5m）。左の棟は、廊下側が浴室、正面側が衣装部屋。
"""

from . import furniture as fu
from . import period as pd
from . import plan as pl
from . import props as pr
from .kitchen import local
from .period import LOW
from .rooms import Room, boards, encaustic, leaf, parquet
from .west1 import SIX4

ROWS = ((.22, 1.10), (1.26, None))                                             # 2階の廊下の扉と同じ割り付け


def cor_door(r, name, d, mat, hinge="b", angle=86):
    """2階の廊下へ出る扉"""
    r.door(r.N, *d, mat, 2.22, .075, .10)
    leaf(name, "y", r.y1, *d, r.z, 2.22, -1, hinge, (mat, "wood_cor_door"), ROWS, angle)


def guest(M, coll):
    """客間：枝葉の木版の壁紙と、4本柱に幕を下げた寝台、タイルを張った小さな暖炉"""
    r = Room(M, coll, "Guest", pl.GUEST, 1000)
    W = r.pelmet = "wood_walnut"
    cor_door(r, "Door_Guest", pl.D_GUEST, W)
    for q in pl.WIN_LAND2:
        r.window(r.S, *q, W, 2, (.36, .70), drape="curtain_moss")
    dado = dict(h=.80, mat=W, pitch=.52)
    b = r.breast(r.S, -8.54, -6.70, .28, "paper_guest", LOW, W, W, pd.mouth(1.46, 1.10), dado, 1.46)
    r.finish("paper_guest", dado, LOW, W, floor=boards(M, "floor_old", r, "y", .18), papered=True, trim=W, ceil="plaster_ceil")
    m = b.m = r.mesh(1)
    p = pd.hearth(b, 1.46, 1.10, W, "tile_peacock", slab="encaustic_blue")
    pd.overmantel(b, 1.46, 1.10, 1.12, W)
    b.on()
    pd.garniture(m, M, 0, -.15, 1.145, 0, 1.35)
    m.world()
    r.put(m, "Fireplace")
    r.glow(p, 5, None, "#FF8A3C")
    m = r.mesh(2)
    fu.place(m, -7.42, 9.05, 0, r.z)
    pr.bed(m, M, 1.35, 2.05, W, "quilt_crewel", 1.25, .78, .60, 2, "curtain_moss", 3)
    r.put(m, "Bed")
    m = r.mesh(3)
    for y in (7.98, 10.12):
        fu.place(m, -8.33, y, 0, r.z)
        fu.console(m, M, .46, .40, .64, W)
    r.oil(m, 0, 0, .64, .46, 4)
    fu.place(m, -8.33, 7.98, 0, r.z)
    pr.pile(m, M, .05, 0, .64, 3, 5)
    fu.place(m, -4.45, 6.00, -150, r.z)
    fu.armchair_arts(m, M, .72, .74, W, "tapestry")
    fu.place(m, -6.15, 6.35, -25, r.z)
    fu.armchair_arts(m, M, .72, .74, W, "tapestry")
    fu.place(m, -5.32, 5.75, -90, r.z)
    pr.tea_table(m, M, .30, .58)
    pr.flowers(m, M, 0, 0, .58, "petal_white", 8)
    r.put(m, "Seats")
    m = r.mesh(4)
    e, w, n = r.E.w, r.W.w, r.N.w
    for q in (e, w, n):
        q.m = m
    pr.armoire(e, *r.E.span(9.6, 11.4), 2.10, .58, W, 3, True)
    fu.place(m, r.x1 - .30, 7.55, 180, r.z)
    pr.desk(m, M, 1.15, .56, .76, W, "leather_green")
    r.oil(m, -.40, .08, .76, .40, 3)
    pr.papers(m, M, .12, .02, .762, 3, 9)
    fu.place(m, r.x1 - .92, 7.55, 0, r.z)
    pr.dining_chair(m, M, W, "leather_green")
    fu.place(m, -7.95, 11.35, 20, r.z)
    pr.trunk(m, M, .85, .48, .46, seed=5)
    fu.place(m, -5.9, 12.75, -90, r.z)
    pr.screen(m, M, 3, .58, 1.70, W, "paper_dressing", 24)
    r.put(m, "Wardrobe")
    m = r.mesh(5)
    for q in (e, w, n):
        q.m = m
    a, c = r.E.span(7.05, 8.05)
    e.picture(a, c, 1.35, 2.00, canvas="canvas_lake", w=.06)
    for y, k in ((6.30, "canvas_herb"), (6.95, "canvas_herb2")):
        w.picture(y - .24, y + .24, 1.22, 1.86, "wood_black", k, .035)
    pd.oval(w, 11.75, 1.55, .21, .28, "canvas_lady")
    r.put(m, "Pictures")
    for q, x in ((e, -5.0), (e, -9.05), (w, 11.2)):
        r.bracket(q, x, 1.62)
    r.rug(-6.45, -4.05, 7.2, 10.8, "rug_music")
    r.lamps([("gas4", -5.45, 9.4, .44)], 30)
    r.fill(15)


def billiard(M, coll):
    """撞球室：黒い樫の高い羽目板の上に、金の唐草を型押しした革紙。暖炉の両脇に、背の高い長椅子を向かい合わせる"""
    r = Room(M, coll, "Billiard", pl.BILLIARD, 1020)
    W = r.pelmet = "wood_jac"
    cor_door(r, "Door_Billiard", pl.D_BILLIARD, W, "a")
    for q in pl.WIN_BIL:
        r.window(r.S, *q, W, 2, (.36, .70), drape="curtain_wine", lead=(.70, 1))
    dado = dict(h=1.22, mat=W, pitch=.42, tiers=2)
    b = r.breast(r.W, 9.42, 11.28, .30, "paper_leather", LOW, W, W, pd.mouth(1.50, 1.14), dado, 1.50)
    r.finish("paper_leather", dado, LOW, floor=parquet(M, r), papered=True, trim=W, ceil=None)
    pd.coffer(r, 4, 5, W, "ceil_gilt", .085, .12, False)
    r.save("Ceiling")
    m = b.m = r.mesh(9)
    p = pd.hearth(b, 1.50, 1.14, W, "tile_oxblood", slab="encaustic_red")
    pd.overmantel(b, 1.50, 1.14, 1.10, W, mirror="canvas_hall")
    b.on()
    pd.garniture(m, M, 0, -.15, 1.185, 1, 1.4)
    m.world()
    for y, f in ((8.98, 90), (11.72, -90)):
        fu.place(m, -13.30, y, f, r.z)
        pd.settle(m, M, 1.25, 1.42, .52, W)
    r.put(m, "Inglenook")
    r.glow(p, 7, None, "#FF8A3C")
    xt, yt = -11.05, 10.10
    m = r.mesh(1)
    fu.place(m, xt, yt, 0, r.z)
    pr.billiard_table(m, M)
    r.put(m, "Table")
    m = r.mesh(2)
    with local(m, (xt, yt, 0), 90):
        pr.billiard_lamp(m, M, 0, 0, r.z + r.H, .66)
    r.put(m, "Table_Lamp")
    for k in range(3):
        r.glow((xt, yt + (k - 1) * .525, r.z + r.H - .66 + .01), 15, "Table_Lamp")
    m = r.mesh(3)
    e, w, n, s = r.E.w, r.W.w, r.N.w, r.S.w
    for q in (e, w, n, s):
        q.m = m
    pr.cue_rack(n, -13.20, 7, W)
    x = -10.35                                                                   # 点数盤
    n.rect(x, x + 1.05, 1.38, 1.98, 0, .07, W, None, .006)
    n.quad(x + .06, x + .99, 1.44, 1.92, "soot", .072)
    for j in range(2):
        n.rect(x + .10, x + .95, 1.55 + j * .20, 1.56 + j * .20, .072, .085, "brass_old")
        for k in range(10):
            u = x + .13 + k * .045 + (.32 if k > 3 + 3 * j else 0)
            n.rect(u, u + .03, 1.53 + j * .20, 1.58 + j * .20, .076, .100, "ivory" if j else "book_r", None, .004)
    a, c = r.E.span(9.25, 11.05)
    pr.sideboard(e, a, c, .46, .92, W, ((1, "door"), (1, "door")), .0)
    e.on()
    for k in range(4):
        pr.decanter(m, M, a + .30 + k * .15, -.20 - .05 * (k % 2), .92, .24 - .015 * k, ("tea", "soup", "tea", "soup")[k])
    for k in range(5):
        pr.wine_glass(m, M, c - .30 - k * .09, -.18 - .07 * (k % 2), .92, .09, .030)
    m.world()
    e.picture(a + .30, c - .30, 1.36, 2.06, canvas="canvas_moor", w=.08)
    a, c = r.E.span(7.35, 8.35)
    e.picture(a, c, 1.36, 2.02, "wood_black", "canvas_map", .04)
    e.picture(*r.E.span(11.95, 12.55), 1.32, 2.08, "gilt", "canvas_gent", .07)
    r.put(m, "Fittings")
    for q, x in ((e, -8.80), (e, -11.50), (w, 7.75)):
        r.bracket(q, x, 1.66, 1, 4)
    m = r.mesh(4)
    for x, f in ((-12.80, 48), (-9.60, 138)):
        fu.place(m, x, 7.62, f, r.z)
        pd.wing_chair(m, M, "leather_red", W)
    fu.place(m, -11.55, 7.30, -90, r.z)
    pr.tea_table(m, M, .30, .56)
    pr.decanter(m, M, .08, .03, .56)
    pr.wine_glass(m, M, -.08, -.04, .56, .09, .030)
    m.lathe([(.05, 0), (.055, .012), (.045, .014), (.001, .008)], M["glaze"], (-.06, .12, .56), 20)
    r.put(m, "Seats")
    r.rug(xt - 1.15, xt + 1.15, yt - 1.80, yt + 1.80, "rug_dining")
    r.fill(20)


def bath(M, coll):
    """浴室：マホガニーで囲った銅の浴槽と、大理石の洗面台。床は象嵌タイル"""
    r = Room(M, coll, "Bathroom", pl.BATH, 1040)
    W = "wood_maho"
    cor_door(r, "Door_Bathroom", pl.D_BATH, W)
    r.door(r.S, *pl.D_DRESS, W)
    leaf("Door_Dressing", "y", r.y0 - .20, *pl.D_DRESS, r.z, 2.05, -1, "a", ("wood_walnut", W), SIX4, 86)
    r.window(r.W, *pl.WIN_WEST2[1], W, 2, (.5,), sill=.07, lead=(0, 1))
    r.finish("paper_dressing", dict(h=1.30, tile="tile_cream", band="tile_peacock"), LOW, "tile_peacock", floor=lambda m: encaustic(m, M, r.x0, r.x1, r.y0, r.y1, r.z, "encaustic_blue", ("tile_peacock", "tile_cream", "tile_oxblood")),
             papered=True, trim=W, ceil="boards_buff")
    m = r.mesh(1)
    fu.place(m, -18.53, 11.20, 0, r.z)
    pd.boxed_tub(m, M)
    r.put(m, "Tub")
    m = r.mesh(2)
    for q in (r.E.w, r.S.w, r.W.w, r.N.w):
        q.m = m
    for y in (10.02, 11.32):
        pd.washstand(r.E.w, -y, .98)
    pd.water_closet(r.S.w, 18.05)
    pr.towel_rail(r.S.w, *r.S.span(-17.35, -16.70), 1.05, 1, 3)
    pr.towel_rail(r.N.w, *r.N.span(-18.7, -17.6), 1.08, 2, 6)
    fu.radiator(r.N.w, *r.N.span(-16.95, -16.05), .68, .14, "radiator", .05)
    r.put(m, "Fittings")
    for x in (-9.40, -10.67, -11.94):
        r.bracket(r.E.w, x, 1.66, R=.13)
    m = r.mesh(3)
    fu.place(m, -17.25, 12.75, -90, r.z)
    pr.stool(m, M, .18, .46, W)
    fu.superbox(m, (0, 0, .50), (.26, .20, .07), M["linen_plain"], .5, nu=24, nv=10)
    fu.place(m, -14.50, 12.45, 180, r.z)                                      # 籐の洗濯かご
    m.lathe([(.18, 0), (.19, .02), (.215, .52), (.225, .54), (.225, .56), (.12, .60), (.001, .605)], M["basket"], (0, 0, 0), 30)
    fu.place(m, -17.55, 11.25, 0, r.z)
    m.box((-.45, -.30, .001), (.45, .30, .014), M["linen_plain"], None, .005)
    r.put(m, "Stool")
    r.lamps([("gas3", -16.6, 11.2, .44)], 20)
    r.fill(6)


def dressing(M, coll):
    """衣装部屋：鏡のついた胡桃の衣装だんすが並ぶ。姿見と化粧台、衝立"""
    r = Room(M, coll, "Dressing", pl.DRESSING, 1060)
    W = r.pelmet = "wood_walnut"
    r.door(r.N, *pl.D_DRESS, W)
    for q in pl.WIN_WING2:
        r.window(r.S, *q, W, 2, (.36, .70), drape="curtain_wine")
    r.window(r.W, *pl.WIN_WEST2[0], W, 2, (.36, .70), drape="curtain_wine")
    r.finish("paper_dressing", dict(h=.80, mat=W, pitch=.52), LOW, W, floor=boards(M, "floor_old", r, "x", .18), papered=True, trim=W, ceil="plaster_ceil")
    m = r.mesh(1)
    e, w, n = r.E.w, r.W.w, r.N.w
    for q in (e, w, n):
        q.m = m
    for a, c in ((4.30, 6.30), (6.42, 8.42)):
        pr.armoire(e, *r.E.span(a, c), 2.06, .60, W, 3, True)
    r.put(m, "Wardrobes")
    m = r.mesh(2)
    e.m = m
    a, c = r.E.span(4.30, 8.42)
    e.on()
    for j, x in enumerate((a + .45, a + .95, c - 1.55, c - .50)):              # たんすの上の帽子の箱
        pr.hatbox(m, M, x, -.30, 2.06, .15 + .02 * (j % 2), .15 + .03 * (j % 3), ("paper_guest", "paper_music", "paper_garret")[j % 3], ("book_wine", "book_navy", "book_green")[j % 3])
    m.world()
    fu.place(m, -18.45, 8.30, -40, r.z)                                        # 衝立と、掛けた服
    pr.screen(m, M, 3, .55, 1.68, W, "tapestry", 28)
    fu.place(m, -17.45, 8.28, -100, r.z)
    pr.dress_form(m, M)
    r.put(m, "Clothes")
    m = r.mesh(3)
    fu.place(m, -16.85, 4.42, 90, r.z)
    pr.vanity(m, M, mat=W)
    fu.place(m, -16.85, 5.05, 90, r.z)
    pr.stool(m, M, .18, .43, W, "velvet_moss", 4)
    fu.place(m, -18.40, 5.05, 20, r.z)
    pr.cheval(m, M, mat=W)
    fu.place(m, -17.75, 7.20, -40, r.z)
    fu.rococo_seat(m, M, .82, .76, mat="velvet_moss", wood=W)
    r.put(m, "Vanity")
    m = r.mesh(4)
    n.m = w.m = m
    pd.oval(n, -15.10, 1.52, .20, .27, "canvas_cut")
    pd.oval(w, 7.75, 1.52, .20, .27, "canvas_woman")
    r.put(m, "Picture")
    for q, x in ((n, -16.85), (w, 5.15)):
        r.bracket(q, x, 1.66)
    r.rug(-18.3, -15.7, 5.4, 7.7, "rug_master", True)
    r.lamps([("gas3", -16.9, 6.5, .44)], 26)
    r.fill(6)


def build(M, coll):
    guest(M, coll)
    billiard(M, coll)
    bath(M, coll)
    dressing(M, coll)
