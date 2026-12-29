# -*- coding: utf-8 -*-
"""2階の東：渡り廊下と主寝室（廊下の突き当たりの扉の先。サンルームの上）。イメージ画像がないので、建物に合わせた推定。

渡り廊下は台所の勝手口の上に張り出し、下を2本の柱で受ける（勝手口の雨よけにもなる）。主寝室の南東の角は、外の形のとおり斜めに切れて、大きな窓が付く。
"""

from . import furniture as fu
from . import period as pd
from . import plan as pl
from . import props as pr
from .kitchen import local
from .period import LOW
from .rooms import Room, boards, leaf
from .west2 import ROWS


def link(M, coll):
    """渡り廊下：鉛の桟のガラス窓に囲まれた、腰掛けのある小部屋"""
    r = Room(M, coll, "Link", pl.LINK, 1100)
    W = "wood_cor"
    r.door(r.W, *pl.D_LINK, W, 2.22, .175, .13)
    r.door(r.S, *pl.D_MASTER, W, pl.FB - pl.F2 + 2.05, .20, .11)
    for q in pl.WIN_LINK_E:
        r.window(r.E, *q, W, 2, (.36, .70), light=.22, lead=(0, 1))
    r.window(r.N, *pl.WIN_LINK_N[0], W, 2, (.36, .70), light=.4, lead=(0, 1))
    leaf("Door_Link", "x", r.x0 - .02, *pl.D_LINK, r.z, 2.22, 1, "b", (W, "wood_cor_door"), ROWS, 88)
    r.finish("plaster_cor", dict(h=.95, mat=W, pitch=.40), LOW, W, floor=boards(M, "floor_old", r, "y", .16), trim=W, ceil="plaster_ceil")
    pd.beams(r, 3, "x", W, .12, .13, corbels=False)
    r.save("Beams")
    m = r.m
    a, b = pl.D_MASTER
    m.box((a, r.y0 - .20, r.z), (b, r.y0 + .28, pl.FB + .002), M[W], None, .008)            # 主寝室へ上がる段
    m.box((a, r.y0 - .40, r.z), (b, r.y0 - .19, pl.FB), M[W])
    fu.place(m, r.x1 - .30, 13.80, 180, r.z)
    fu.chest(m, M, 1.5, .42, .44, W)
    fu.superbox(m, (0, 0, .48), (1.44, .40, .09), M["velvet_moss"], .16, nu=32, nv=10, crown=.2)
    for x in (-.52, .50):
        with local(m, (x, .04, .60), 8 if x < 0 else -10, 14):
            fu.superbox(m, (0, 0, 0), (.36, .13, .34), M["tapestry" if x < 0 else "velvet_rose"], .5, nu=28, nv=14)
    for x, y in ((r.x1 - .30, r.y1 - .30), (r.x1 - .28, r.y0 + .28)):
        fu.place(m, x, y, 0, r.z)
        fu.plant_stand(m, M, .82, int(x * 10))
    m.world()
    r.save("Furniture")
    r.rug(13.75, 14.65, 12.6, 15.2, "rug_hall")
    r.lamps([("lantern", 14.1, 13.75, .52)], 11)
    r.fill(3)


def master(M, coll):
    """主寝室：屋敷の女主人の部屋（有珠の母親の部屋と推定）。暗い葡萄色のダマスクと胡桃の木に、天蓋の寝台、暖炉、大きな丸い鏡、チェスの卓"""
    (x0, x1), (y0, y1), z, H = pl.MASTER
    (xa, ya), (xb, yb) = pl.MASTER_CUT
    r = Room(M, coll, "Master", pl.MASTER, 1120, [(x0, y0), (xa, ya), (xb, yb), (x1, y1), (x0, y1)])
    S, D, E, N, Wd = r.sides
    W = r.pelmet = "wood_walnut"
    r.door(N, *pl.D_MASTER, W, 2.05, .21)
    leaf("Door_Master", "y", y1, *pl.D_MASTER, z, 2.05, -1, "b", (W, "wood_cor_door"), ROWS, 88)
    # 窓。plan の範囲は外壁の面に沿った長さなので、部屋の側の座標に直す
    a, b, c, d = pl.WIN_MASTER[0][0]
    r.window(S, 13.40 + a, 13.40 + b, c, d, W, 2, (.68,), drape="curtain_rose", lead=(.68, 1))
    a, b, c, d = pl.WIN_MASTER[1][0]
    k = 3.0547                                                                 # 外壁の斜めの面の始まりから、部屋の角まで
    r.window(D, k - b, k - a, c, d, W, 2, (.36, .70), split=2, drape="curtain_rose", lead=(.70, 1))
    for a, b, c, d in pl.WIN_MASTER[2]:
        r.window(E, 6.60 + a, 6.60 + b, c, d, W, 2 if b - a < 1.3 else 3, (.36, .70), drape="curtain_rose", lead=(.70, 1))
    dado = dict(h=.80, mat=W, pitch=.50)
    br = r.breast(N, 15.05, 16.85, .28, "paper_master", LOW, W, W, pd.mouth(1.46, 1.12), dado, 1.46)
    r.finish("paper_master", dado, LOW, W, floor=lambda m: floor(m, M, r), papered=True, trim=W, ceil="plaster_ceil")
    m = br.m = r.mesh(9)
    p = pd.hearth(br, 1.46, 1.12, W, "tile_amber", slab="encaustic_brown")
    pd.overmantel(br, 1.46, 1.12, 1.36, W)
    br.on()
    pd.garniture(m, M, 0, -.15, 1.165, 0, 1.35)
    m.world()
    r.put(m, "Fireplace")
    r.glow(p, 6, None, "#FF8A3C")
    m = r.mesh(1)
    fu.place(m, 14.80, 8.15, 0, z)
    pr.bed(m, M, 1.70, 2.10, W, "quilt_rose", 1.35, .80, .62, 2, "curtain_rose", 6)
    r.put(m, "Bed")
    m = r.mesh(2)
    for y in (6.88, 9.42):
        fu.place(m, x0 + .26, y, 0, z)
        fu.console(m, M, .48, .42, .66, W)
        r.oil(m, 0, 0, .66, .46)
    fu.place(m, 17.35, 6.15, 135, z)
    pr.vanity(m, M, 1.15, .46, .74, W)
    fu.place(m, 16.88, 6.62, 135, z)
    pr.stool(m, M, .19, .44, W, "velvet_rose", 4)
    for y, f in ((9.75, 90), (8.15, -90)):                                       # チェスの卓を挟む椅子
        fu.place(m, 17.75, y, f + 180, z)
        fu.rococo_seat(m, M, .78, .74, mat="velvet_rose", wood=W)
    fu.place(m, 17.75, 8.95, 0, z)
    pd.chess(m, M)
    fu.place(m, 15.05, 10.62, 0, z)
    pr.tea_table(m, M, .30, .60)
    pr.tea_set(m, M, 0, 0, .60)
    r.put(m, "Furniture")
    m = r.mesh(3)
    n, w, s = N.w, Wd.w, S.w
    for q in (n, w, s):
        q.m = m
    pr.armoire(n, 17.05, 18.70, 2.20, .58, W, 3, True)
    fu.place(m, 14.30, 5.05, 90, z)
    fu.console(m, M, .85, .40, .78, W)
    fu.bouquet(m, M, .78, 12, "petal_cream", 11, "porcelain", .20, .14)
    m.world()
    pd.round_mirror(w, 10.62, 1.72, .50, "gilt")
    pd.oval(w, 5.55, 1.72, .27, .35, "canvas_lady")
    pd.oval(w, 6.55, 1.78, .17, .23, "canvas_cut")
    r.put(m, "Pictures")
    for q, x in ((w, 6.10), (w, 9.72)):
        r.bracket(q, x, 1.85, 2, 6)
    r.rug(15.75, 18.35, 7.1, 10.3, "rug_master")
    r.lamps([("gas5", 16.35, 8.4, .66)], 44)
    r.fill(9)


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
            m.poly(q, M["floor_old"], m.jitter(.13, .04))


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
