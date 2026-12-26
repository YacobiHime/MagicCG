# -*- coding: utf-8 -*-
"""2階の東：渡り廊下と主寝室（廊下の突き当たりの扉の先。サンルームの上）。イメージ画像がないので、建物に合わせた推定。

渡り廊下は台所の勝手口の上に張り出し、下を2本の柱で受ける（勝手口の雨よけにもなる）。主寝室の南東の角は、外の形のとおり斜めに切れて、大きな窓が付く。
"""

from . import furniture as fu
from . import plan as pl
from . import props as pr
from .kitchen import local
from .parts import bracket_pair
from .rooms import CORNICE, COVE, Room, boards, leaf
from .west2 import ROWS


def link(M, coll):
    """渡り廊下：窓の多い、腰掛けのある小部屋"""
    r = Room(M, coll, "Link", pl.LINK, 1100)
    W = "wood_cor"
    r.door(r.W, *pl.D_LINK, W, 2.22, .175, .13)
    r.door(r.S, *pl.D_MASTER, W, pl.FB - pl.F2 + 2.05, .20, .11)
    for q in pl.WIN_LINK_E:
        r.window(r.E, *q, W, 2, (.36, .70), light=.22)
    r.window(r.N, *pl.WIN_LINK_N[0], W, 2, (.36, .70), light=.4)
    leaf("Door_Link", "x", r.x0 - .02, *pl.D_LINK, r.z, 2.22, 1, "b", (W, "wood_cor_door"), ROWS, 88)
    r.finish("plaster_cor", dict(h=.95, mat=W, pitch=.55, field=None), COVE, W, floor=boards(M, "wood_oak", r, "y", .12), trim=W)
    m = r.m
    a, b = pl.D_MASTER
    m.box((a, r.y0 - .20, r.z), (b, r.y0 + .28, pl.FB + .002), M[W], None, .008)            # 主寝室へ上がる段
    m.box((a, r.y0 - .40, r.z), (b, r.y0 - .19, pl.FB), M[W])
    fu.place(m, r.x1 - .30, 13.80, 180, r.z)
    fu.chest(m, M, 1.5, .42, .44, W)
    fu.superbox(m, (0, 0, .48), (1.44, .40, .09), M["velvet"], .16, nu=32, nv=10, crown=.2)
    for x in (-.52, .50):
        with local(m, (x, .04, .60), 8 if x < 0 else -10, 14):
            fu.superbox(m, (0, 0, 0), (.36, .13, .34), M["cushion_g" if x < 0 else "brocade"], .5, nu=28, nv=14)
    for x, y in ((r.x1 - .30, r.y1 - .30), (r.x1 - .28, r.y0 + .28)):
        fu.place(m, x, y, 0, r.z)
        fu.plant_stand(m, M, .82, int(x * 10))
    m.world()
    r.save("Furniture")
    r.rug(13.75, 14.65, 12.6, 15.2, "rug_hall")
    r.lamps([("bowl", 14.1, 13.75, .52)], 9)
    r.fill(3)


def master(M, coll):
    """主寝室：淡い紅の壁紙と、天蓋の付いた広い寝台。斜めの角に大きな窓"""
    (x0, x1), (y0, y1), z, H = pl.MASTER
    (xa, ya), (xb, yb) = pl.MASTER_CUT
    r = Room(M, coll, "Master", pl.MASTER, 1120, [(x0, y0), (xa, ya), (xb, yb), (x1, y1), (x0, y1)])
    S, D, E, N, Wd = r.sides
    W = "wood_white"
    r.door(N, *pl.D_MASTER, W, 2.05, .21)
    leaf("Door_Master", "y", y1, *pl.D_MASTER, z, 2.05, -1, "a", (W, "wood_cor_door"), ROWS, 88)
    # 窓。plan の範囲は外壁の面に沿った長さなので、部屋の側の座標に直す
    a, b, c, d = pl.WIN_MASTER[0][0]
    r.window(S, 13.40 + a, 13.40 + b, c, d, W, 2, (.68,), drape="curtain_rose")
    a, b, c, d = pl.WIN_MASTER[1][0]
    k = 3.0547                                                                 # 外壁の斜めの面の始まりから、部屋の角まで
    r.window(D, k - b, k - a, c, d, W, 2, (.36, .70), split=2, drape="curtain_rose")
    for a, b, c, d in pl.WIN_MASTER[2]:
        r.window(E, 6.60 + a, 6.60 + b, c, d, W, 2 if b - a < 1.3 else 3, (.36, .70), drape="curtain_rose")
    r.finish("paper_master", dict(h=.72, mat=W, pitch=.58), CORNICE, W, floor=lambda m: floor(m, M, r), papered=True, trim=W)
    m = r.mesh(1)
    fu.place(m, 14.80, 8.15, 0, z)
    pr.bed(m, M, 1.70, 2.10, "wood_maho", "quilt_rose", 1.35, .80, .62, 2, "curtain_rose", 6)
    r.put(m, "Bed")
    m = r.mesh(2)
    for y in (6.88, 9.42):
        fu.place(m, x0 + .26, y, 0, z)
        fu.console(m, M, .48, .42, .66, "wood_maho")
        pr.table_lamp(m, M, 0, 0, .66, .42, "enamel_white")
    fu.place(m, 17.35, 6.15, 135, z)
    pr.vanity(m, M, 1.15, .46, .74, "wood_maho")
    fu.place(m, 16.88, 6.62, 135, z)
    pr.stool(m, M, .19, .44, "wood_maho", "velvet_rose", 4)
    fu.place(m, 18.05, 9.05, 200, z)
    fu.rococo_seat(m, M, .84, .78, mat="velvet_rose")
    fu.place(m, 17.75, 10.75, 160, z)
    fu.rococo_seat(m, M, .84, .78, mat="velvet_rose")
    fu.place(m, 17.10, 9.95, -90, z)
    pr.tea_table(m, M, .33, .58)
    pr.tea_set(m, M, 0, 0, .58)
    r.put(m, "Furniture")
    m = r.mesh(3)
    n, w, s = N.w, Wd.w, S.w
    for q in (n, w, s):
        q.m = m
    pr.armoire(n, 15.10, 16.95, 2.20, .58, "wood_maho", 3, True)
    fu.place(m, 14.30, 5.05, 90, z)
    fu.console(m, M, .85, .40, .78, "wood_maho")
    fu.bouquet(m, M, .78, 12, "petal_cream", 11, "porcelain", .20, .14)
    m.world()
    w.picture(7.55, 8.75, 1.72, 2.62, canvas="canvas_lake", w=.08)
    w.picture(10.15, 11.05, 1.30, 2.20, canvas="canvas_birch", w=.06)
    w.picture(5.15, 6.15, 1.35, 2.15, canvas="canvas_coast", w=.06)
    for x in (6.62, 9.68):
        bracket_pair(w, x, 1.95)
    r.put(m, "Pictures")
    r.rug(15.2, 18.1, 7.1, 10.9, "rug_master")
    r.chandelier(16.2, 8.6, .95, 44, n=(4, 5), metal="brass")
    for y in (6.88, 9.42):
        r.glow((x0 + .26, y, z + 1.0), 4, "Furniture")
    r.fill(18)


def floor(m, M, r):
    """床板。斜めの角は、板をななめに切る"""
    (xa, ya), (xb, yb) = pl.MASTER_CUT
    n = 36
    for k in range(n):
        a, b = r.x0 + (r.x1 - r.x0) * k / n + .0015, r.x0 + (r.x1 - r.x0) * (k + 1) / n - .0015
        f = lambda x: ya + max(0.0, x - xa)
        cut = sorted(m.rng.uniform(r.y0 + 2.2, r.y1 - .6, 2))
        for i, (c, d) in enumerate(zip([None, *cut], [*cut, r.y1])):
            q = [(a, f(a) if c is None else c, r.z), (b, f(b) if c is None else c, r.z), (b, d - .002, r.z), (a, d - .002, r.z)]
            m.poly(q, M["wood_floor"], m.jitter(.13, .04))


def porch(M, coll):
    """寝室の窓の外の、ガラス屋根のポーチの家具（床と壁は house.py）。鉢植えと、庭を見る長椅子"""
    r = Room(M, coll, "Porch", ((7.55, 13.00), (3.55, 6.63), 4.12, 3.0), 1140)
    m = r.mesh(1)
    for x, y, h in ((8.0, 3.95, 1.0), (8.35, 4.45, .70), (12.6, 6.2, .95), (12.65, 5.5, .66), (9.35, 3.90, .80)):
        fu.place(m, x, y, 0, r.z)
        fu.plant_stand(m, M, h, int(x * 7 + y))
    fu.place(m, 12.15, 4.35, 110, r.z)
    fu.porch_chair(m, M)
    fu.place(m, 10.15, 4.45, 60, r.z)
    fu.porch_chair(m, M)
    fu.place(m, 11.15, 4.20, -90, r.z)
    pr.tea_table(m, M, .32, .60)
    pr.tea_set(m, M, 0, 0, .60)
    fu.place(m, 9.6, 6.28, -90, r.z)
    fu.bench(m, M, 1.7, "wood_oak")
    r.put(m, "Furniture")


def build(M, coll):
    link(M, coll)
    master(M, coll)
    porch(M, coll)
