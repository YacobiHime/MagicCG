# -*- coding: utf-8 -*-
"""合体版だけの部屋に置く家具と小物：食卓・本棚・ピアノ・浴槽・撞球台・寝台・画架・望遠鏡など。

置き家具は furniture.place で座標系を移してから、床の中心を原点・正面を -Y として作る（furniture.py と同じ）。
壁に付くものは parts.Wall の座標系（x=右、z=上、d=部屋の側）で作る。
"""

import math
from contextlib import contextmanager

import numpy as np

from .furniture import cabriole, round_table, superbox
from .kit import catmull, unit
from .kitchen import cup, cupboard, leaf, local, plate, pull, turned
from .parts import Wall, balustrade, flight, globe, scroll, tulip

BOOKS = ("book_navy", "book_green", "book_wine", "book_tan", "book_black", "book_cream", "book_rust", "book_teal", "book_r", "book_y", "book_g", "book_tan", "book_wine", "book_green")


@contextmanager
def front(m, M, p=(0, 0, 0), rz=0.0):
    """置き家具の座標系の点 p に、手前（-Y）を向いた Wall を立てる。使い終わると座標系を元に戻す"""
    R, T = m.R.copy(), m.T.copy()
    a = math.radians(rz)
    try:
        yield Wall(m, M, T + R @ np.asarray(p, float), R @ np.array([math.cos(a), math.sin(a), 0]))
    finally:
        m.R, m.T = R, T


def leg(m, mat, x, y, H, r=.030, tint=None):
    """ろくろ挽きの脚"""
    m.lathe([(r * .55, 0), (r * .80, .02), (r * .62, .05), (r * .55, .07), (r * .80, H * .35), (r, H * .62), (r * .70, H * .72), (r * 1.05, H * .76), (r * .70, H * .80), (r * 1.1, H * .84), (r * 1.1, H)],
            mat, (x, y, 0), 16, tint)


# ------------------------------------------------------------------ 食堂
def dining_table(m, M, L=4.4, W=1.25, H=.75, mat="wood_maho"):
    """長い食卓（長い向きが Y）。太い脚が3対"""
    b = M[mat]
    m.box((-W / 2, -L / 2, H - .035), (W / 2, L / 2, H), b, 1.1, .012)
    m.box((-W / 2 + .03, -L / 2 + .03, H - .05), (W / 2 - .03, L / 2 - .03, H - .035), b, .7)
    m.box((-W / 2 + .09, -L / 2 + .09, H - .15), (W / 2 - .09, L / 2 - .09, H - .05), b, None, .006)
    for y in (-L / 2 + .22, 0, L / 2 - .22):
        for x in (-W / 2 + .17, W / 2 - .17):
            leg(m, b, x, y, H - .14, .062)
        m.box((-W / 2 + .17, y - .025, .16), (W / 2 - .17, y + .025, .21), b, None, .006)
    m.box((-.03, -L / 2 + .22, .165), (.03, L / 2 - .22, .205), b, None, .006)


def dining_chair(m, M, mat="wood_maho", cloth="leather_red", arms=False):
    """背の高い食堂の椅子（背が +Y）"""
    b, z = M[mat], .47
    for s in (-1, 1):
        leg(m, b, s * .20, -.19, z - .04, .026)
        m.tube(catmull([(s * .185, .23, 0), (s * .19, .19, .25), (s * .19, .19, z), (s * .185, .22, .80), (s * .175, .27, 1.10)], 5), .019, b, sides=8)
        m.beam((s * .20, -.19, z - .07), (s * .19, .19, z - .07), .024, .06, b)
        m.beam((s * .20, -.19, .16), (s * .188, .20, .16), .018, .022, b)
        globe(m, (s * .175, .272, 1.115), .022, b, 10)
        if arms:
            m.tube(catmull([(s * .20, .20, .72), (s * .235, .02, .70), (s * .235, -.16, .69), (s * .22, -.19, .64), (s * .215, -.16, .58), (s * .21, -.12, z)], 5), .017, b, sides=8)
    m.beam((-.20, -.19, z - .07), (.20, -.19, z - .07), .06, .024, b, up=(0, 1, 0))
    m.beam((-.19, .19, z - .07), (.19, .19, z - .07), .06, .024, b, up=(0, 1, 0))
    superbox(m, (0, -.01, z - .005), (.45, .44, .085), M[cloth], .2, nu=24, nv=10, crown=.3)
    m.beam((-.175, .266, 1.075), (.175, .266, 1.075), .055, .022, b, up=(0, 1, 0))
    m.beam((-.185, .205, .60), (.185, .205, .60), .035, .020, b, up=(0, 1, 0))
    R, T = m.R.copy(), m.T.copy()
    m.frame(T + R @ np.array([0, .228, .83]), xaxis=R[:, 0], zaxis=R @ unit((0, .155, 1.0)))
    superbox(m, (0, .0, .0), (.315, .055, .42), M[cloth], .18, nu=24, nv=10)
    m.R, m.T = R, T


def wine_glass(m, M, x, y, z, h=.16, r=.032):
    turned(m, [(.001, .002), (.030, .002), (.030, .004), (.004, .010), (.0035, h * .48), (.012, h * .53), (r, h * .72), (r * .92, h)], M["glass_jar"], (x, y, z), 16)


def setting(m, M, x, y, z, turn=0.0):
    """1人分の皿・ナイフとフォーク・グラス・ナプキン。turn=座る人の向き（0 で -Y の側に座る）"""
    with local(m, (x, y, z), turn):
        with local(m, (0, 0, .001)):
            plate(m, M, .135, "porcelain", (.70, .30, .28))
        with local(m, (0, 0, .020)):
            plate(m, M, .095, "porcelain", (.70, .30, .28))
        for k, (px, w, l) in enumerate(((-.175, .016, .19), (-.200, .014, .16), (.170, .014, .21), (.192, .012, .17), (.212, .020, .15))):
            m.box((px - w * .25, -.10, .001), (px + w * .25, -.10 + l * .62, .004), M["silver"])
            m.box((px - w * .5, -.10 + l * .60, .001), (px + w * .5, -.10 + l, .005), M["silver"], None, .001)
        wine_glass(m, M, .165, .165, 0)
        wine_glass(m, M, .095, .195, 0, .13, .026)
        m.add([(-.045, -.045, .040), (.045, -.045, .040), (.0, .03, .110)], [(0, 1, 2)], M["linen_plain"])
        m.add([(-.045, -.045, .040), (.0, .03, .110), (-.03, .05, .040)], [(0, 1, 2)], M["linen_plain"], .85)
        m.add([(.045, -.045, .040), (.03, .05, .040), (.0, .03, .110)], [(0, 1, 2)], M["linen_plain"], .92)


def candle(m, M, x, y, z, h=.16, r=.011):
    m.lathe([(r, 0), (r, h), (r * .7, h + .003), (.001, h + .001)], M["petal_cream"], (x, y, z), 10)
    m.lathe([(.001, 0), (.0055, .010), (.0045, .020), (.001, .036)], M["bulb_warm"], (x, y, z + h + .006), 8)


def candelabra(m, M, z, H=.36, arms=4, metal="silver"):
    """枝付きの燭台"""
    mt = M[metal]
    m.lathe([(.075, 0), (.078, .008), (.060, .020), (.022, .035), (.014, .06), (.022, .09), (.012, .12), (.010, H * .62), (.020, H * .66), (.012, H * .72), (.010, H - .03), (.026, H - .02), (.022, H)], mt, (0, 0, z), 20)
    candle(m, M, 0, 0, z + H)
    for k in range(arms):
        a = 2 * math.pi * k / arms + .4
        d = np.array([math.cos(a), math.sin(a), 0])
        c = np.array([0, 0, z + H * .66])
        P = catmull([c, c + d * .05 - (0, 0, .025), c + d * .12 - (0, 0, .010), c + d * .145 + (0, 0, .04)], 6)
        m.tube(P, .006, mt, sides=7)
        m.lathe([(.008, 0), (.026, .008), (.024, .012), (.014, .016), (.014, .03)], mt, P[-1], 14)
        candle(m, M, *(P[-1] + (0, 0, .025)), .13)


def sideboard(w, x0, x1, D=.52, H=.94, mat="wood_maho", bays=((1, "top+door"), (1.2, "draw3"), (1, "top+door")), back=0.0, inner="mirror"):
    """食器をしまう低い戸棚。back>0 で、その高さの鏡板を後ろに立てる"""
    cupboard(w, x0, x1, 0, H - .035, D, list(bays), mat, .10)
    w.rect(x0 - .03, x1 + .03, H - .035, H, 0, D + .035, mat, 1.1, .010)
    if back:
        w.rect(x0, x1, H, H + back, 0, .03, mat, None, .006)
        n = 3
        for k in range(n):
            a, b = x0 + (x1 - x0) * k / n + .05, x0 + (x1 - x0) * (k + 1) / n - .05
            w.loops(a, b, H + .07, H + back - .10, [(0, .03), (.004, .040), (.022, .040), (.030, .031)], mat, cap=inner if k == 1 else mat)
        w.strip(x0 - .02, x1 + .02, H + back - .03, [(.03, 0), (.05, .02), (.09, .05), (.09, .07), (0, .075)], mat)


def vitrine(w, x0, x1, H=2.15, D=.42, mat="wood_maho", seed=0, base=.72):
    """ガラス戸の食器棚"""
    from .kitchen import teapot
    g = np.random.default_rng(seed)
    m, M = w.m, w.M
    cupboard(w, x0, x1, 0, base, D + .06, [(1, "door")] * max(1, round((x1 - x0) / .85)), mat, .10)
    w.rect(x0 - .02, x1 + .02, base, base + .03, 0, D + .085, mat, None, .008)
    w.rect(x0, x1, base + .03, H, 0, .02, mat, .7)
    for a, b in ((x0, x0 + .035), (x1 - .035, x1)):
        w.rect(a, b, base + .03, H, 0, D, mat, None, .004)
    zs = np.linspace(base + .03, H - .06, 5 if H > 2 else 4)
    for j, z in enumerate(zs[:-1]):
        if j:
            w.rect(x0 + .035, x1 - .035, z - .018, z, .02, D - .03, mat, None, .003)
        w.on()
        x = x0 + .16
        while x < x1 - .12:
            k = (j + int(x * 7)) % 4
            if k == 0:
                with local(m, (x, -.05, z + .125), 0, 78):
                    plate(m, M, .115, "porcelain", (.70, .30, .28))
                x += .13
            if k <= 1:
                cup(m, M, x, -.22, z, turn=g.uniform(-60, 60), band=(.70, .30, .28))
            elif k == 2:
                teapot(m, M, x, -.18, z, .062, g.uniform(-40, 40))
                x += .06
            else:
                for i in range(6):
                    with local(m, (x, -.19, z + i * .009)):
                        plate(m, M, .085, "porcelain", (.70, .30, .28))
            x += .19
        m.world()
    n = max(2, round((x1 - x0) / .46))
    L = (x1 - x0) / n
    for k in range(n):
        a, b = x0 + L * k + .004, x0 + L * (k + 1) - .004
        for p in ((a, a + .045, base + .04, H - .02), (b - .045, b, base + .04, H - .02), (a + .045, b - .045, base + .04, base + .10), (a + .045, b - .045, H - .08, H - .02)):
            w.rect(*p, D - .022, D, mat, None, .003)
        w.quad(a + .045, b - .045, base + .10, H - .08, "glass_clock", D - .012)
        pull(w, b - .022 if k % 2 == 0 else a + .022, (base + H) / 2, D, .010)
    w.rect(x0, x1, H - .02, H, 0, D, mat)
    w.strip(x0 - .01, x1 + .01, H - .01, [(D + .004, 0), (D + .02, .02), (D + .06, .06), (D + .07, .08), (D + .07, .10), (0, .10)], mat)


def tureen(m, M, x, y, z, r=.13):
    """ふた付きの深い鉢"""
    with local(m, (x, y, z)):
        m.lathe([(r * .5, 0), (r * .55, .012), (r * .35, .03), (r * .85, .06), (r, .12), (r * 1.02, .125), (r * .9, .145), (r * .45, .185), (.012, .195), (.018, .21), (.001, .225)], M["porcelain"], seg=32)
        for s in (-1, 1):
            m.tube([(s * r * .97, -.03, .10), (s * r * 1.25, -.02, .11), (s * r * 1.25, .02, .11), (s * r * .97, .03, .10)], .008, M["porcelain"], sides=7)


# ------------------------------------------------------------------ 本と棚
def books(w, x0, x1, z, hmax, D, seed=0, d0=.03, full=.94):
    """棚1段分の本。背の高さ・厚み・色をばらばらに、何冊かは倒したり横に積んだりする"""
    g = np.random.default_rng(seed)
    x = x0 + .008
    m, col = w.m, None
    w.on()
    while x < x1 - .05:
        k = g.random()
        if k < 1 - full:                                       # すき間
            x += g.uniform(.05, .16)
            continue
        if k < .10 + 1 - full and x1 - x > .30:                # 横に積む
            zz, L = z, g.uniform(.19, .24)
            for _ in range(g.integers(2, 5)):
                t = g.uniform(.022, .045)
                if zz + t > z + hmax - .02:
                    break
                o = g.uniform(0, .02)
                m.box((x + o, -D + .02, zz), (x + o + L, -d0 - .01, zz + t - .002), w._m(BOOKS[g.integers(len(BOOKS))]), g.uniform(.75, 1.2))
                zz += t
            x += L + .035
            continue
        n = int(g.integers(2, 9))                              # 同じ装丁のひとそろい
        col = w._m(BOOKS[g.integers(len(BOOKS))])
        h, t, dp, tone = hmax * g.uniform(.66, .93), g.uniform(.020, .048), g.uniform(.72, .92), g.uniform(.75, 1.2)
        for _ in range(n):
            tt = t * g.uniform(.9, 1.1)
            if x + tt > x1 - .008:
                x = x1
                break
            hh, y0 = h * g.uniform(.985, 1.0), -(D * dp) + g.uniform(0, .006)
            m.box((x + .0008, y0, z), (x + tt - .0008, -d0, z + hh), col, tone * g.uniform(.93, 1.07))
            m.box((x - .0002, y0 - .0010, z + hh * .80), (x + tt + .0002, y0 + .004, z + hh * .815), M_gilt(w))
            m.box((x - .0002, y0 - .0010, z + hh * .16), (x + tt + .0002, y0 + .004, z + hh * .175), M_gilt(w))
            m.box((x + .003, y0 + .006, z + hh - .0015), (x + tt - .003, -d0 - .004, z + hh + .0006), w._m("paper"), .8)
            x += tt
        x += g.uniform(0, .012)
    m.world()


def M_gilt(w):
    return w._m("gilt")


def bookcase(w, x0, x1, H, D=.32, mat="wood_lib", bays=None, base=.78, seed=0, cornice=True, full=.95, n=None, d2=None):
    """作り付けの本棚。下は戸棚（base=0 で全部棚）、上は棚板と本。d2=上の棚の奥行き"""
    k = bays or max(1, round((x1 - x0) / .92))
    d2 = d2 or D - (.05 if base else 0)
    top = H - (.14 if cornice else .03)
    W = (x1 - x0) / k
    w.rect(x0, x1, 0, top, 0, .018, mat, .62)
    if base:
        cupboard(w, x0, x1, 0, base, D, [(1, "door")] * k, mat, .10)
        w.rect(x0 - .012, x1 + .012, base, base + .028, 0, D + .025, mat, None, .006)
    z0 = base + .028 if base else .10
    if not base:
        w.rect(x0, x1, 0, .10, 0, D - .02, mat, .8)
    for i in range(k + 1):
        x = x0 + W * i
        a, b = max(x0, x - .022), min(x1, x + .022)
        if i == 0:
            b = x0 + .036
        elif i == k:
            a = x1 - .036
        w.rect(a, b, z0, top, 0, d2, mat, None, .003)
        w.rect(a - .008, b + .008, z0, top, d2, d2 + .012, mat, None, .004)
    n = n or max(2, round((top - z0) / .33))
    for i in range(k):
        a, b = x0 + W * i + .03, x0 + W * (i + 1) - .03
        zs = [z0 + (top - .03 - z0) * (j / n) ** 1.06 for j in range(n + 1)]
        for j in range(n):
            if j:
                w.rect(a, b, zs[j] - .022, zs[j], 0, d2 - .012, w._m(mat), None, .002)
            books(w, a + .004, b - .004, zs[j] + .001, zs[j + 1] - zs[j] - .03, d2 - .03, seed * 100 + i * 10 + j, .02, full)
    w.rect(x0, x1, top - .035, top, 0, d2 + .012, mat, None, .004)
    if cornice:
        w.rect(x0, x1, top, H, 0, d2 + .010, mat)
        w.strip(x0 - .01, x1 + .01, top, [(d2 + .012, 0), (d2 + .022, .010), (d2 + .022, .03), (d2 + .045, .06), (d2 + .085, .105), (d2 + .095, .12), (d2 + .095, .14), (0, .14)], mat)


def ladder(w, x, H, D, mat="wood_lib", lean=.34, W=.42):
    """本棚に立てかけた、上に棒で掛ける梯子"""
    m, b = w.m, w._m(mat)
    w.on()
    m.tube([(x - 1.2, -D - .06, H), (x + 1.2, -D - .06, H)], .011, w._m("brass"), sides=8)
    n = int(H / .27)
    for s in (-1, 1):
        m.beam((x + s * W / 2, -D - .10 - lean, 0), (x + s * W / 2, -D - .085, H + .05), .055, .024, b, up=(1, 0, 0))
        m.tube([(x + s * W / 2, -D - .085, H + .02), (x + s * W / 2, -D - .03, H + .03), (x + s * W / 2, -D - .035, H - .02)], .007, w._m("brass"), sides=6)
    for k in range(1, n + 1):
        t = k * .27 / H
        y = -D - .10 - lean * (1 - t) - .0
        m.box((x - W / 2, y - .045, k * .27 - .012), (x + W / 2, y + .045, k * .27 + .012), b, None, .004)
    m.world()


def desk(m, M, W=1.55, D=.80, H=.76, mat="wood_lib", top="leather_green"):
    """両袖の机（座る側が +Y）"""
    b = M[mat]
    for s in (-1, 1):
        x0, x1 = sorted((s * W / 2, s * (W / 2 - .42)))
        m.box((x0, -D / 2 + .02, .06), (x1, D / 2 - .02, H - .04), b, .9)
        m.box((x0 - .012, -D / 2 + .01, 0), (x1 + .012, D / 2 - .01, .07), b, None, .006)
        with front(m, M, (0, -D / 2 + .02, 0)) as w:
            w.panel(x0 + .04, x1 - .04, .12, H - .10, mat, .001, .012, .02)
        with front(m, M, (0, D / 2 - .02, 0), 180) as w:
            for k in range(3):
                a, c = .10 + k * .20, .285 + k * .20
                leaf(w, -x1 + .02, -x0 - .02, a, c, .0, mat, knob=[(-(x0 + x1) / 2, (a + c) / 2)])
    m.box((-W / 2 + .42, D / 2 - .10, H - .16), (W / 2 - .42, D / 2 - .03, H - .04), b)
    m.box((-W / 2 + .42, -D / 2 + .05, .18), (W / 2 - .42, -D / 2 + .075, H - .04), b)
    m.box((-W / 2 - .03, -D / 2 - .02, H - .04), (W / 2 + .03, D / 2 + .02, H), b, None, .010)
    m.box((-W / 2 + .06, -D / 2 + .07, H), (W / 2 - .06, D / 2 - .07, H + .0015), M[top])


def table_lamp(m, M, x, y, z, H=.42, shade="enamel_green", metal="brass"):
    """笠のある机の灯"""
    c = (x, y, z)
    m.lathe([(.075, 0), (.078, .008), (.060, .018), (.020, .030), (.012, .05), (.018, .10), (.010, .14), (.009, H - .12), (.020, H - .11), (.014, H - .06)], M[metal], c, 20)
    turned(m, [(.055, H), (.060, H - .004), (.120, H - .095), (.150, H - .125), (.153, H - .135), (.147, H - .130), (.055, H - .012)], M[shade], c, 32)
    globe(m, (x, y, z + H - .085), .030, M["bulb_warm"], 12)


def papers(m, M, x, y, z, n=5, seed=0, size=(.21, .29)):
    g = np.random.default_rng(seed)
    for k in range(n):
        with local(m, (x + g.uniform(-.05, .05), y + g.uniform(-.05, .05), z + .0008 * (k + 1)), g.uniform(-22, 22)):
            m.poly([(-size[0] / 2, -size[1] / 2, 0), (size[0] / 2, -size[1] / 2, 0), (size[0] / 2, size[1] / 2, 0), (-size[0] / 2, size[1] / 2, 0)], M["paper"], g.uniform(.95, 1.2))


def pile(m, M, x, y, z, n=4, seed=0, turn=0.0):
    """平積みの本"""
    g = np.random.default_rng(seed)
    for _ in range(n):
        t, a, b = g.uniform(.022, .05), g.uniform(.14, .19), g.uniform(.20, .26)
        with local(m, (x, y, z), turn + g.uniform(-14, 14)):
            mt, k = M[BOOKS[g.integers(len(BOOKS))]], g.uniform(.8, 1.2)
            m.box((-a / 2, -b / 2, 0), (a / 2, b / 2, .003), mt, k)
            m.box((-a / 2, -b / 2, t - .003), (a / 2, b / 2, t), mt, k)
            m.box((-a / 2, -b / 2, .0), (-a / 2 + .004, b / 2, t), mt, k)
            m.box((-a / 2 + .004, -b / 2 + .004, .003), (a / 2 - .005, b / 2 - .004, t - .003), M["paper"])
        z += t


def inkwell(m, M, x, y, z):
    m.box((x - .09, y - .05, z), (x + .09, y + .05, z + .018), M["marble"], .5, .004)
    m.lathe([(.022, 0), (.024, .03), (.014, .038), (.014, .044)], M["glass_dark"], (x - .035, y, z + .018), 16)
    m.tube([(x + .03, y, z + .02), (x + .085, y + .03, z + .20)], [.002, .004], M["petal_cream"], sides=5)


def globe_stand(m, M, r=.24, H=1.02, mat="wood_lib"):
    """床置きの地球儀"""
    b, c = M[mat], np.array([0, 0, H - r * .75])
    a = np.linspace(0, 2 * np.pi, 49)
    t = np.linspace(-np.pi / 2, np.pi / 2, 25)
    tilt = math.radians(23)
    with local(m, c, 30, tilt * 57.3):
        P = np.stack([np.cos(t)[:, None] * np.cos(a)[None] * r, np.cos(t)[:, None] * np.sin(a)[None] * r, np.repeat(np.sin(t)[:, None] * r, 49, 1)], -1)
        m.grid(P, M["globe_map"], None, True, uv=np.stack(np.meshgrid(a / (2 * np.pi), (t / np.pi) + .5), -1))
        q = np.linspace(-np.pi / 2, np.pi / 2, 25)
        m.tube(np.stack([np.cos(q) * r * 1.07, np.zeros(25), np.sin(q) * r * 1.07], 1), .007, M["brass"], sides=6)
        m.tube(np.stack([-np.cos(q) * r * 1.07, np.zeros(25), np.sin(q) * r * 1.07], 1), .007, M["brass"], sides=6)
    m.lathe([(r * 1.10, -.016), (r * 1.34, -.016), (r * 1.36, 0), (r * 1.34, .012), (r * 1.10, .012), (r * 1.10, -.016)], b, c, 40)
    for k in range(4):
        q = k * math.pi / 2 + .785
        d = np.array([math.cos(q), math.sin(q), 0])
        m.tube(catmull([c + d * r * 1.24 - (0, 0, .01), d * r * 1.26 + (0, 0, H * .45), d * r * 1.05 + (0, 0, .16), d * r * 1.38 + (0, 0, .02)], 7), .017, b, sides=8)
    for k in range(2):
        q = k * math.pi / 2 + .785
        d = np.array([math.cos(q), math.sin(q), 0]) * r * 1.07
        m.beam(d + (0, 0, .17), -d + (0, 0, .17), .022, .030, b)


# ------------------------------------------------------------------ 音楽室
def grand_piano(m, M, mat="piano_black", L=2.05, W=1.48):
    """グランドピアノ（鍵盤の側が -Y、低音側が -X）。ふたを開けてある"""
    b = M[mat]
    y0 = -L / 2
    edge = [(W / 2, y0 + .28), (W / 2, y0 + .75), (W / 2 - .05, y0 + 1.02), (W / 2 - .26, y0 + 1.28), (W / 2 - .52, y0 + 1.52), (W / 2 - .72, y0 + 1.82), (W / 2 - .95, y0 + L - .03), (-W / 2 + .22, y0 + L), (-W / 2 + .03, y0 + L - .10)]
    P = catmull([(x, y, 0) for x, y in edge], 5)[:, :2]
    out = [(-W / 2, y0 + .28), *map(tuple, P), (-W / 2, y0 + L - .22)]
    z0, z1 = .62, .97
    n = len(out)
    V = [(x, y, z) for z in (z0, z1) for x, y in out]
    m.add(V, [(k, (k + 1) % n, (k + 1) % n + n, k + n) for k in range(n)], b)
    m.poly([(x, y, z0) for x, y in out[::-1]], b)
    cx, cy = np.mean(out, 0)
    inner = [(cx + (x - cx) * .955, cy + (y - cy) * .965) for x, y in out]
    m.add([(x, y, z1) for x, y in out] + [(x, y, z1) for x, y in inner], [(k, (k + 1) % n, (k + 1) % n + n, k + n) for k in range(n)], b)
    m.add([(x, y, z1) for x, y in inner] + [(x, y, z1 - .13) for x, y in inner], [(k, (k + 1) % n, (k + 1) % n + n, k + n) for k in range(n)], b, .8)
    m.poly([(x, y, z1 - .13) for x, y in inner], M["wood_gold"], .9)                      # 響板
    m.poly([(cx + (x - cx) * .86, cy + (y - cy) * .90, z1 - .10) for x, y in out], M["brass_old"], .55)       # 鉄骨
    for k in range(44):                                                                   # 弦
        x = -W / 2 + .12 + k * (W - .24) / 43
        ys = [y for (x_, y), (x2, y2) in zip(inner, inner[1:] + inner[:1]) for y in [y + (y2 - y) * ((x - x_) / (x2 - x_ + 1e-9))] if min(x_, x2) <= x <= max(x_, x2)]
        if len(ys) > 1:
            m.tube([(x, y0 + .42, z1 - .055), (x, max(ys) - .10, z1 - .055)], .0016, M["brass_pale"] if k > 12 else M["copper"], sides=4)
    # ふた。左の縁を軸に開き、棒で支える
    a = math.radians(33)
    with local(m, (-W / 2, 0, z1 + .012), 0):
        R = np.array([[math.cos(a), 0], [math.sin(a), 0]])
        lid = [(x + W / 2 + .01, y) for x, y in out]
        top = [(x * R[0, 0], y, x * R[1, 0]) for x, y in lid]
        m.prism(top, (math.sin(a) * .018, 0, -math.cos(a) * .018), b)
    m.tube([(W / 2 - .10, y0 + .62, z1 - .02), (-W / 2 + (W - .14) * math.cos(a), y0 + .66, z1 + (W - .14) * math.sin(a))], .009, b, sides=6)
    # 鍵盤
    for s in (-1, 1):
        m.box((s * W / 2, y0, .60), (s * (W / 2 - .065), y0 + .30, .82), b, None, .012)
    m.box((-W / 2, y0, .60), (W / 2, y0 + .30, .665), b, None, .010)
    m.box((-W / 2 + .06, y0 + .20, .66), (W / 2 - .06, y0 + .30, .97), b)
    nk, x0, k0 = 52, -W / 2 + .10, (W - .20) / 52
    for k in range(nk):
        m.box((x0 + k * k0 + .0007, y0 + .035, .672), (x0 + (k + 1) * k0 - .0007, y0 + .20, .712), M["ivory"], m.jitter(.03, .01), .001)
        if (k + 5) % 7 in (0, 1, 3, 4, 5) and k < nk - 1:
            m.box((x0 + (k + 1) * k0 - .006, y0 + .095, .70), (x0 + (k + 1) * k0 + .006, y0 + .20, .724), M["glaze"], None, .002)
    m.box((-W / 2 + .066, y0 + .196, .712), (W / 2 - .066, y0 + .202, .718), M["cushion_g"])
    # 譜面台と楽譜
    m.beam((-.36, y0 + .40, z1 + .01), (.36, y0 + .40, z1 + .01), .05, .016, b)
    m.prism([(-.35, y0 + .40, z1 + .015), (.35, y0 + .40, z1 + .015), (.35, y0 + .47, z1 + .25), (-.35, y0 + .47, z1 + .25)], (0, .012, 0), b)
    for x in (-.115, .115):
        m.add([(x - .11, y0 + .393, z1 + .02), (x + .11, y0 + .393, z1 + .02), (x + .11, y0 + .462, z1 + .295), (x - .11, y0 + .462, z1 + .295)], [(0, 1, 2, 3)], M["sheet_music"], uv=np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]], float))
    for x, y in ((-W / 2 + .13, y0 + .34), (W / 2 - .13, y0 + .34), (-W / 2 + .30, y0 + L - .32)):
        m.lathe([(.022, .05), (.030, .07), (.030, .12), (.042, .18), (.052, .40), (.060, .52), (.045, .55), (.066, .58), (.066, .62)], b, (x, y, 0), 12)
        m.lathe([(.001, 0), (.024, .006), (.026, .026), (.020, .044), (.010, .05)], M["brass"], (x, y, 0), 12)
    m.box((-.10, y0 + .30, .10), (.10, y0 + .36, .155), b, None, .006)
    for x in (-.075, .075):
        m.tube([(x, y0 + .34, .15), (x * .6, y0 + .40, .62)], .010, b, sides=7)
    for x in (-.055, 0, .055):
        m.box((x - .012, y0 + .22, .045), (x + .012, y0 + .32, .058), M["brass"], None, .005)
        m.tube([(x, y0 + .32, .055), (x, y0 + .33, .11)], .004, M["brass"], sides=5)


def piano_bench(m, M, mat="piano_black", W=.72, cloth="velvet_red"):
    b = M[mat]
    for x in (-W / 2 + .04, W / 2 - .04):
        for y in (-.14, .14):
            leg(m, b, x, y, .40, .026)
    m.box((-W / 2, -.18, .40), (W / 2, .18, .45), b, None, .008)
    superbox(m, (0, 0, .475), (W - .03, .33, .08), M[cloth], .2, nu=28, nv=10, crown=.2)


def gramophone(m, M, z):
    """朝顔のらっぱの付いた蓄音機"""
    b = M["wood_oak"]
    m.box((-.19, -.19, z), (.19, .19, z + .03), b, None, .008)
    m.box((-.17, -.17, z + .03), (.17, .17, z + .17), b, None, .005)
    m.box((-.18, -.18, z + .17), (.18, .18, z + .19), b, None, .006)
    m.lathe([(.125, 0), (.125, .008), (.001, .008)], M["glaze"], (0, -.01, z + .20), 32)
    m.lathe([(.125, 0), (.128, .006), (.125, .012)], M["silver"], (0, -.01, z + .188), 32)
    m.lathe([(.035, 0), (.035, .001), (.001, .001)], M["book_r"], (0, -.01, z + .2085), 20)
    m.tube([(.17, 0, z + .10), (.23, 0, z + .10), (.23, 0, z + .05), (.26, 0, z + .05)], .006, M["silver"], sides=7)
    P = catmull([(.10, .05, z + .23), (.13, .15, z + .25), (.08, .22, z + .34), (-.01, .17, z + .47), (-.06, .02, z + .56), (-.10, -.18, z + .62)], 7)
    n = len(P)
    r = .012 + .20 * np.linspace(0, 1, n) ** 3.0
    T = unit(np.gradient(P, axis=0))
    A = unit(np.cross(T, (.3, .2, 1.0)))
    B = np.cross(T, A)
    a = np.linspace(0, 2 * np.pi, 41)
    k = 1 + .07 * np.linspace(0, 1, n)[:, None] ** 4 * np.cos(a * 9)
    G = P[:, None] + (r[:, None] * k)[..., None] * (np.cos(a)[None, :, None] * A[:, None] + np.sin(a)[None, :, None] * B[:, None])
    m.grid(G, M["brass"], None, True)
    m.tube([(.10, .05, z + .23), (.03, -.02, z + .225), (.02, -.05, z + .21)], .008, M["silver"], sides=7)


def music_stand(m, M, H=1.18, mat="brass_old"):
    b = M[mat]
    m.lathe([(.012, .06), (.012, H - .2), (.016, H - .19), (.010, H - .10)], b, seg=10)
    for k in range(3):
        q = k * 2 * math.pi / 3 + .5
        d = np.array([math.cos(q), math.sin(q), 0])
        m.tube(catmull([(0, 0, .22), d * .10 + (0, 0, .16), d * .22 + (0, 0, .05), d * .27 + (0, 0, .008)], 5), .009, b, sides=7)
    c, u = np.array([0, .0, H - .12]), unit((0, .32, .95))
    p = lambda x, t: c + np.array([x, 0, 0]) + u * t
    for t in (0, .13, .27):
        m.tube([p(-.21, t), p(.21, t)], .005, b, sides=6)
    for x in (-.21, -.07, .07, .21):
        m.tube([p(x, 0), p(x, .27)], .004, b, sides=6)
    m.box((-.21, -.05, H - .125), (.21, .005, H - .118), b)
    for x in (-.105, .105):
        m.add([p(x - .10, .006) + (0, -.008, 0), p(x + .10, .006) + (0, -.008, 0), p(x + .10, .27) + (0, -.008, 0), p(x - .10, .27) + (0, -.008, 0)], [(0, 1, 2, 3)], M["sheet_music"], uv=np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]], float))


def harp(m, M, H=1.72):
    """ハープ（弦の面が X-Z）"""
    g, z = M["wood_gold"], np.array([0, 0, 1.0])
    m.lathe([(.16, 0), (.17, .02), (.15, .06), (.09, .10), (.07, .14)], g, seg=8)
    m.lathe([(.045, .10), (.050, .16), (.034, .22), (.030, .5), (.030, H - .22), (.044, H - .18), (.034, H - .12), (.055, H - .05), (.060, H), (.02, H + .02)], g, (-.36, 0, 0), 16)
    m.tube(catmull([(-.33, 0, .10), (-.15, 0, .07), (.05, 0, .08)], 5), .05, g, sides=8)
    B = catmull([(.02, 0, .10), (.16, 0, .55), (.30, 0, 1.00), (.42, 0, 1.38)], 6)
    m.tube(B, np.linspace(.115, .045, len(B)), g, sides=10, flat=.6, ref=(0, 1, 0))
    N = catmull([(-.36, 0, H - .06), (-.20, 0, H - .02), (.0, 0, H - .22), (.20, 0, H - .30), (.36, 0, H - .22), (.42, 0, 1.38)], 8)
    m.tube(N, .032, g, sides=9)
    m.tube(scroll((-.36, 0, H + .02), (1, 0, 0), z, .06, 1.3), .012, g, sides=6)
    for k in range(30):
        t = (k + 1) / 32
        a = B[int(t * (len(B) - 1))] * (1 - 0) + 0
        i = t * (len(B) - 1)
        a = B[int(i)] + (B[min(int(i) + 1, len(B) - 1)] - B[int(i)]) * (i % 1)
        x = a[0] - .10 - .20 * (1 - t)
        j = int(np.argmin(np.abs(N[:, 0] - x)))
        m.tube([a, (x, 0, N[j, 2] - .03)], .0013, M["ivory"] if k % 7 else M["book_r"], sides=4)


# ------------------------------------------------------------------ 水まわり
def tap(m, M, x, y, z, reach=.12, metal="brass"):
    """立ち水栓が2つ"""
    for s in (-1, 1):
        c = (x + s * .09, y, z)
        m.lathe([(.022, 0), (.022, .008), (.012, .014), (.012, .07), (.018, .075), (.014, .10), (.020, .105), (.001, .112)], M[metal], c, 14)
        m.tube(catmull([(c[0], y, z + .06), (c[0], y - reach * .55, z + .078), (c[0], y - reach, z + .055), (c[0], y - reach, z + .035)], 5), .009, M[metal], sides=8)
        m.tube([(c[0] - .032, y, z + .108), (c[0] + .032, y, z + .108)], .005, M["porcelain"], sides=6)


def basin(w, x, H=.82, W=.62, D=.50, mirror=True):
    """陶器の洗面台と、上の鏡"""
    m, M, P = w.m, w.M, w.M["porcelain"]
    w.on()
    c = np.array([x, -D / 2 - .02, 0])
    m.lathe([(.13, 0), (.135, .015), (.105, .05), (.080, .12), (.075, .45), (.095, .62), (.13, H - .12)], P, c + (0, .06, 0), 24)
    a = np.linspace(0, 2 * np.pi, 49)
    pw = lambda v, e: np.sign(v) * np.abs(v) ** e
    o = lambda k, e: np.stack([pw(np.cos(a), e) * W / 2 * k, pw(np.sin(a), e) * D / 2 * k], 1)
    ring = [(o(.30, .9), H - .17), (o(.80, .7), H - .15), (o(.97, .42), H - .06), (o(1.0, .36), H - .01), (o(.985, .36), H)]
    dish = [(o(.965, .36), H), (o(.80, .75) - (0, .02), H - .008), (o(.74, .85) - (0, .02), H - .05), (o(.52, 1) - (0, .02), H - .13), (o(.10, 1) - (0, .02), H - .145), (o(.001, 1) - (0, .02), H - .145)]
    m.grid(np.stack([np.concatenate([p + c[:2], np.full((49, 1), z)], 1) for p, z in ring + dish]), P, None, True)
    m.lathe([(.020, 0), (.018, .004), (.001, .002)], M["silver"], c + (0, -.02, H - .146), 14)
    m.world()
    w.rect(x - W / 2, x + W / 2, H - .02, H + .075, 0, .035, "porcelain", None, .008)
    w.on()
    tap(m, M, x, -.075, H - .005)
    m.lathe([(.032, 0), (.034, .012), (.024, .018), (.001, .016)], M["porcelain"], (x + W * .36, -.09, H), 16)
    m.world()
    if mirror:
        w.loops(x - .27, x + .27, H + .30, H + 1.06, [(0, 0), (0, .022), (.012, .030), (.030, .024), (.036, .010)], "wood_white" if mirror is True else mirror, cap="mirror")


def toilet(w, x):
    """高い水槽と鎖の付いた、昔の水洗便器"""
    m, M, P = w.m, w.M, w.M["porcelain"]
    w.on()
    c = np.array([x, -.40, 0])
    m.lathe([(.12, 0), (.125, .02), (.095, .06), (.085, .16), (.12, .26), (.175, .34), (.19, .385), (.19, .40), (.165, .40), (.14, .34), (.06, .22), (.001, .20)], P, c, 32)
    m.box((x - .09, -.30, .10), (x + .09, -.06, .34), P, None, .03)
    a = np.linspace(0, 2 * np.pi, 41)
    m.tube(np.stack([x + np.cos(a) * .165, -.40 + np.sin(a) * .185, np.full(41, .415)], 1), .024, M["wood_maho"], sides=8, flat=.55, ref=(0, 0, 1))
    t = np.linspace(0, 1, 9)
    m.grid(np.stack([np.stack([x + np.cos(a) * .185 * k, -.155 + .035 * np.ones(41) * 0, .63 + np.sin(a) * .20 * k], 1) for k in t]), M["wood_maho"], None, True)
    m.world()
    w.rect(x - .24, x + .24, 1.92, 2.22, .03, .24, "wood_maho", None, .010)
    w.rect(x - .26, x + .26, 2.22, 2.25, .02, .26, "wood_maho", None, .006)
    w.on()
    for s in (-1, 1):
        m.tube(scroll((x + s * .17, -.12, 1.86), (0, -1, 0), (0, 0, 1), .06, 1.2), .008, M["iron_black"], sides=6)
    m.tube([(x, -.10, 1.94), (x, -.10, .40)], .021, M["brass"], sides=10)
    m.tube([(x + .19, -.14, 1.92), (x + .19, -.14, 1.22)], .0025, M["brass"], sides=5)
    m.lathe([(.006, .09), (.013, .07), (.016, .03), (.010, 0), (.001, -.004)], P, (x + .19, -.14, 1.13), 12)
    m.lathe([(.05, 0), (.05, .10), (.020, .10), (.020, 0)], M["linen_plain"], (x + .34, -.075, .72), 20)
    m.world()


def tub(m, M, L=1.72, W=.76, H=.60, water=True):
    """猫脚の浴槽（長い向きが X、蛇口は +X の端）"""
    a = np.linspace(0, 2 * np.pi, 65)
    pw = lambda v, e: np.sign(v) * np.abs(v) ** e
    o = lambda k, z, s=0.0: np.stack([pw(np.cos(a), .72) * (L / 2 * k - s), pw(np.sin(a), .72) * (W / 2 * k - s), np.full(65, z) + (np.where(np.cos(a) < 0, .06, 0) * np.abs(np.cos(a)) ** 2 if z > H - .05 else 0)], 1)
    m.grid(np.stack([o(.10, .15), o(.66, .15), o(.80, .19), o(.88, .30), o(.94, .45), o(.985, H - .02)]), M["enamel_cream"], None, True)
    m.grid(np.stack([o(.955, H - .012), o(.90, .45), o(.84, .30), o(.74, .215), o(.55, .19), o(.001, .185)]), M["enamel_white"], None, True)
    m.tube(o(.975, H - .004), .020, M["enamel_white"], sides=9)
    if water:
        q = o(.895, .43)[:-1]
        m.add(q, [tuple(range(64))], M["water"])
    for sx in (-1, 1):
        for sy in (-1, 1):
            d = unit((sx * .6, sy, 0))
            cabriole(m, (sx * L * .30, sy * W * .27, .20), (sx * L * .33, sy * W * .37, 0), .035, .020, M["brass_old"], .03, d)
    x = L / 2 - .02
    for s in (-1, 1):
        m.tube([(x + .04, s * .07, 0), (x + .04, s * .07, H + .10)], .010, M["brass"], sides=8)
        m.lathe([(.020, 0), (.022, .02), (.012, .03)], M["brass"], (x + .04, s * .07, H + .09), 12)
        m.tube([(x + .04, s * .07 - .03, H + .125), (x + .04, s * .07 + .03, H + .125)], .006, M["porcelain"], sides=6)
    m.tube([(x + .04, -.07, H + .06), (x + .04, .07, H + .06)], .012, M["brass"], sides=8)
    m.tube(catmull([(x + .04, 0, H + .06), (x - .04, 0, H + .10), (x - .12, 0, H + .08), (x - .13, 0, H + .04)], 5), .013, M["brass"], sides=9)


def towel_rail(w, x0, x1, z, towels=2, seed=0, mats=("linen_plain", "linen")):
    """壁の棒に掛けたタオル"""
    m, M = w.m, w.M
    g = np.random.default_rng(seed)
    w.on()
    m.tube([(x0, -.07, z), (x1, -.07, z)], .009, M["brass"], sides=8)
    for x in (x0 + .02, x1 - .02):
        m.tube([(x, 0, z), (x, -.07, z)], .010, M["brass"], sides=8)
        m.lathe([(.024, 0), (.024, .006)], M["brass"], (x, -.003, z - .003), 12)
    W = (x1 - x0 - .08) / towels
    for k in range(towels):
        a, b = x0 + .04 + W * k + .02, x0 + .04 + W * (k + 1) - .02
        L0, L1 = g.uniform(.42, .55), g.uniform(.25, .36)
        u = np.linspace(a, b, 13)
        rows = [(-.058, z - L1), (-.055, z - .02), (-.070, z + .012), (-.084, z - .02), (-.090, z - L0 * .5), (-.092, z - L0)]
        P = np.stack([np.stack([u, np.full(13, y) + .004 * np.sin(u * 60 + r), np.full(13, zz)], 1) for r, (y, zz) in enumerate(rows)])
        m.grid(P, M[mats[k % len(mats)]], None, True, uv=np.stack(np.meshgrid(u, np.linspace(0, .9, 6)), -1))
    m.world()


# ------------------------------------------------------------------ 寝室・衣装
def bed(m, M, W=1.0, L=2.05, mat="wood_maho", cover="quilt_blue", Hh=1.10, Hf=.62, z=.56, pillows=1, canopy=None, seed=1, sheet="sheet"):
    """木の寝台。足もとが -Y、枕が +Y、中心が原点。canopy=布の材質 で、4本柱の天蓋付き"""
    b, h, l = M[mat], W / 2, L / 2
    g = np.random.default_rng(seed)
    for y, H, sg in ((-l, Hf, -1), (l, Hh, 1)):
        for s in (-1, 1):
            if canopy:
                m.lathe([(.035, 0), (.045, .02), (.045, .50), (.052, .52), (.040, .55), (.030, .62), (.040, .95), (.046, 1.10), (.030, 1.16), (.026, 1.7), (.030, 1.98), (.040, 2.0), (.040, 2.06)], b, (s * (h + .035), y, 0), 14)
            else:
                m.lathe([(.022, 0), (.032, .02), (.032, H - .10), (.040, H - .09), (.040, H - .07), (.026, H - .06), (.036, H - .03), (.028, H), (.001, H + .008)], b, (s * (h + .02), y, 0), 14)
        with front(m, M, (0, y + (-.018 if sg < 0 else -.022), 0)) as w:
            w.framed(-h, h, .22, H - .10, [(-h + .07 + k * (W - .07) / 2, -h + (k + 1) * (W - .07) / 2, .30, H - .20) for k in range(2)], mat, .0, deep=.014, w=.024)
        with front(m, M, (0, y + (.022 if sg < 0 else .018), 0), 180) as w:
            w.framed(-h, h, .22, H - .10, [(-h + .07 + k * (W - .07) / 2, -h + (k + 1) * (W - .07) / 2, .30, H - .20) for k in range(2)], mat, .0, deep=.014, w=.024)
        m.box((-h, y - .030, H - .115), (h, y + .030, H - .075), b, None, .008)
    for s in (-1, 1):
        m.box((s * h - .018, -l, .24), (s * h + .018, l, .38), b, None, .006)
    superbox(m, (0, 0, z - .13), (W - .03, L - .07, .24), M[sheet], .10, nu=40, nv=12)
    # 掛け布：両脇に垂れ、枕の手前で折り返す
    nu, nv = 61, 46
    drop = z - .20
    S = np.linspace(-h - drop, h + drop, nu)
    Y = np.linspace(-l + .04, l - .52, nv)
    X, YY = np.meshgrid(S, Y)
    over = np.clip(np.abs(X) - h, 0, None)
    P = np.stack([np.sign(X) * (np.minimum(np.abs(X), h) + .044 + .016 * np.sin(YY * 17 + np.sign(X)) * np.clip(over / drop, 0, 1)), YY, z + .035 - over + .010 * np.sin(X * 6 + YY * 4) + .008 * np.sin(YY * 9 - X * 3)
                  - .035 * np.clip(np.abs(X) / h, 0, 1) ** 6], -1)
    P[0, :, 2] -= .03
    m.grid(P, M[cover], None, True, uv=np.stack([X, YY], -1))
    e = P[0].copy()                                               # 足もとの垂れ
    k = np.abs(S) <= h + .001
    m.grid(np.stack([e[k], e[k] * (1, 1, 0) + (0, -.005, z - .16)]), M[cover], None, True, uv=np.stack([np.stack([S[k], np.zeros(k.sum())], 1), np.stack([S[k], np.full(k.sum(), .17)], 1)]))
    e = P[-1]                                                     # 折り返した敷布
    Q = np.stack([e + (0, .02, -.004), e + (0, -.02, .016), e + (0, -.24, .014)])
    Q[..., 2] = np.where(np.abs(X[:3]) > h, Q[..., 2], Q[..., 2])
    m.grid(Q, M[sheet], None, True)
    for i in range(pillows):
        x = (i - (pillows - 1) / 2) * (W / pillows)
        with local(m, (x, l - .27, z + .075), g.uniform(-4, 4), 14):
            superbox(m, (0, 0, 0), (min(.62, W / pillows - .06), .40, .15), M[sheet], .42, nu=36, nv=14, crown=.2)
    if canopy:
        zt = 2.04
        for a, c in (((-h - .035, -l), (h + .035, -l)), ((-h - .035, l), (h + .035, l)), ((-h - .035, -l), (-h - .035, l)), ((h + .035, -l), (h + .035, l))):
            m.beam((*a, zt), (*c, zt), .055, .055, b)
        for a, c, sg in (((-h - .035, -l, 0), (h + .035, -l, 0), 1), ((h + .035, -l, 0), (h + .035, l, 0), 1), ((h + .035, l, 0), (-h - .035, l, 0), 1), ((-h - .035, l, 0), (-h - .035, -l, 0), 1)):
            valance(m, M, a, c, zt - .02, .26, canopy)
        m.poly([(-h, -l, zt + .02), (h, -l, zt + .02), (h, l, zt + .02), (-h, l, zt + .02)], M[canopy], .8)
        for s in (-1, 1):
            for y0, y1 in ((l - .02, l - .36),):
                hang(m, M, (s * (h + .05), y0, 0), (s * (h + .05), y1, 0), .12, zt - .06, canopy, 5, .022, seed + s)
        hang(m, M, (-h, l + .055, 0), (h, l + .055, 0), .60, zt - .03, canopy, 14, .012, seed + 5)


def hang(m, M, a, b, z0, z1, mat, folds=6, amp=.025, seed=0, nz=9):
    """まっすぐ垂れた、ひだのある布（今の座標系）"""
    g = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    n = np.array([t[1], -t[0], 0])
    L = np.linalg.norm(b - a)
    u = np.linspace(0, 1, folds * 7 + 1)
    ph = u * folds * 2 * np.pi + .7 * np.sin(u * 5 + g.uniform(0, 6))
    P = np.stack([a + np.outer(u * L, t) + np.outer(amp * (.5 + .5 * k) * (np.sin(ph) + .3 * np.sin(2 * ph + 1 + k)), n) + np.array([0, 0, z1 + (z0 - z1) * k]) for k in np.linspace(0, 1, nz)])
    m.grid(P, M[mat], None, True, uv=np.stack(np.meshgrid(u * L * 1.5, np.linspace(z1, z0, nz)), -1))


def valance(m, M, a, b, z, h, mat):
    """波形のすそのある、短い飾り布"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    t = unit(b - a)
    n = np.array([t[1], -t[0], 0])
    k = max(2, round(L / .26))
    u = np.linspace(0, 1, k * 12 + 1)
    s = np.abs(np.sin(u * k * np.pi))
    P = np.stack([a + np.outer(u * L, t) + np.outer(.03 + .010 * np.sin(u * k * 6 * np.pi) * q, n) + np.stack([np.zeros_like(u), np.zeros_like(u), z - h * q * (.72 + .28 * s)], 1) for q in (0, .5, 1)])
    m.grid(P, M[mat], None, True, uv=np.stack(np.meshgrid(u * L * 1.5, (0, .15, .3)), -1))


def armoire(w, x0, x1, H=2.10, D=.58, mat="wood_maho", doors=2, mirror=False):
    """衣装だんす"""
    w.rect(x0, x1, .10, H - .10, 0, D, mat, .9)
    w.rect(x0 - .015, x1 + .015, 0, .13, 0, D + .02, mat, None, .008)
    s = Wall(w.m, w.M, w.at(0, 0, D), w.r, w.up)
    L = (x1 - x0) / doors
    for k in range(doors):
        a, b = x0 + L * k + .02, x0 + L * (k + 1) - .02
        s.rect(a, b, .42, H - .16, 0, .022, mat, None, .004)
        f = Wall(w.m, w.M, s.at(0, 0, .023), w.r, w.up)
        if mirror and k == (doors - 1) // 2:
            f.loops(a + .06, b - .06, .52, H - .26, [(0, 0), (.006, .010), (.022, .010), (.030, .0)], mat, cap="mirror")
        else:
            f.panel(a + .07, b - .07, .52, 1.10, mat, .001, .014, .026)
            f.panel(a + .07, b - .07, 1.20, H - .26, mat, .001, .014, .026)
        kx = b - .03 if k % 2 == 0 else a + .03
        f.rect(kx - .008, kx + .008, 1.08, 1.22, 0, .012, "brass_old", None, .003)
        pull(f, kx, 1.12, .01, .013, "brass_old")
        leaf(s, a, b, .16, .39, 0, mat, knob=[(a + (b - a) * .25, .275), (a + (b - a) * .75, .275)])
    w.strip(x0 - .02, x1 + .02, H - .12, [(D + .004, 0), (D + .02, .012), (D + .02, .03), (D + .05, .07), (D + .075, .095), (D + .075, .12), (0, .12)], mat)
    w.rect(x0 - .01, x1 + .01, H - .12, H - .02, 0, D, mat)


def garment(m, M, x, y, z, mat, L=1.0, W=.40, turn=0.0, seed=0):
    """衣紋掛けに掛けた服。z=掛ける棒の高さ、幅の向きが X"""
    g = np.random.default_rng(seed)
    with local(m, (x, y, z), turn):
        m.tube([(0, 0, .0), (.012, 0, .012), (0, 0, .024), (-.010, 0, .012)], .002, M["silver"], sides=4)
        m.tube(catmull([(-W * .5, 0, -.12), (-W * .2, 0, -.065), (0, 0, -.045), (W * .2, 0, -.065), (W * .5, 0, -.12)], 4), .008, M["wood_oak"], sides=6)
        a = np.linspace(0, 2 * np.pi, 41)
        f = g.integers(5, 9)
        R = []
        for t in np.linspace(0, 1, 9):
            hw = W * np.interp(t, [0, .06, .14, .42, 1], [.18, .42, .50, .40, .56])
            hd = np.interp(t, [0, .1, .42, 1], [.035, .055, .05, .085])
            fold = 1 + .20 * np.clip(t - .42, 0, 1) * np.cos(a * f + seed)
            R.append(np.stack([np.cos(a) * hw * fold, np.sin(a) * hd * fold, np.full(41, -.055 - t * L)], 1))
        m.grid(np.stack(R), M[mat], g.uniform(.8, 1.2), True)


def vanity(m, M, W=1.10, D=.46, H=.74, mat="wood_maho"):
    """三面鏡の化粧台（正面 -Y）"""
    b = M[mat]
    m.box((-W / 2, -D / 2, H - .03), (W / 2, D / 2, H), b, None, .008)
    m.box((-W / 2 + .02, -D / 2 + .02, H - .17), (W / 2 - .02, D / 2, H - .03), b)
    with front(m, M, (0, -D / 2 + .02, 0)) as w:
        for k in range(3):
            a, c = -W / 2 + .035 + k * (W - .07) / 3, -W / 2 + .035 + (k + 1) * (W - .07) / 3
            leaf(w, a + .006, c - .006, H - .16, H - .04, 0, mat, knob=[((a + c) / 2, H - .10)])
    for sx in (-1, 1):
        for sy in (-1, 1):
            cabriole(m, (sx * (W / 2 - .06), sy * (D / 2 - .05), H - .16), (sx * (W / 2 - .02), sy * (D / 2 - .02), 0), .030, .015, b, .03, (sx, sy, 0))
    for rz, x, y, w0, h1 in ((0, 0, D / 2 - .05, .46, .72), (-32, -.37, D / 2 - .115, .28, .60), (32, .37, D / 2 - .115, .28, .60)):
        with front(m, M, (x, y, H), rz) as w:
            w.rect(-w0 / 2, w0 / 2, .03, h1, -.02, 0, mat, None, .004)
            w.loops(-w0 / 2, w0 / 2, .03, h1, [(0, 0), (.004, .012), (.022, .012), (.030, .002)], mat, cap="mirror")
    g = np.random.default_rng(5)
    for k, (x, y, r, h) in enumerate(((-.42, -.05, .020, .10), (-.36, -.12, .016, .07), (.38, -.08, .024, .08), (.30, -.13, .014, .12), (.44, .02, .018, .09))):
        m.lathe([(r, 0), (r * 1.05, h * .5), (r * .35, h * .72), (r * .35, h * .82), (r * .55, h * .86), (r * .5, h), (.001, h * 1.03)], M[("glass_jar", "porcelain", "brass", "glass_jar", "silver")[k]], (x, y, H), 14, g.uniform(.8, 1.1))
    m.box((-.12, -.17, H), (.12, -.05, H + .012), M["silver"], None, .004)


def tea_table(m, M, r=.34, H=.58, mat="wood_red"):
    """彫刻のある丸テーブル（天板をもう1枚重ねて、面の重なりを避ける）"""
    round_table(m, M, r, H - .006, mat)
    m.lathe([(r * .94, H - .0085), (r * .95, H - .005), (r * .94, H), (.001, H)], M[mat], seg=56)


def screen(m, M, n=3, W=.62, H=1.72, mat="wood_black", cloth="paper_music", angle=32):
    """折りたたみの衝立（中心が原点）"""
    a = math.radians(angle)
    x, y = -n * W * math.cos(a) / 2, 0.0
    for k in range(n):
        sg = 1 if k % 2 == 0 else -1
        with local(m, (x, y, 0), sg * angle):
            for p, q in (((0, -.012, .04), (.035, .012, H)), ((W - .035, -.012, .04), (W, .012, H)), ((.035, -.012, .10), (W - .035, .012, .15)), ((.035, -.012, H - .05), (W - .035, .012, H))):
                m.box(p, q, M[mat], None, .004)
            for yy, o in ((-.006, 1), (.006, -1)):
                V = [(.035, yy, .15), (W - .035, yy, .15), (W - .035, yy, H - .05), (.035, yy, H - .05)][::o]
                m.add(V, [(0, 1, 2, 3)], M[cloth], uv=np.array([[(v[0] + k * W, v[2]) for v in V]]))
        x, y = x + W * math.cos(a), y + sg * W * math.sin(a)


def cheval(m, M, H=1.62, W=.56, mat="wood_maho"):
    """床に置く姿見（正面 -Y）"""
    b = M[mat]
    for s in (-1, 1):
        m.lathe([(.020, .05), (.024, .30), (.017, .34), (.017, 1.0), (.024, 1.05), (.017, 1.10), (.022, 1.22), (.001, 1.26)], b, (s * (W / 2 + .045), 0, 0), 14)
        for t in (-1, 1):
            m.tube(catmull([(s * (W / 2 + .045), 0, .16), (s * (W / 2 + .045), t * .12, .12), (s * (W / 2 + .045), t * .25, .02)], 5), .016, b, sides=8)
    m.beam((-W / 2 - .04, 0, .22), (W / 2 + .04, 0, .22), .03, .035, b)
    with local(m, (0, 0, .26), 0, -7):
        with front(m, M, (0, -.014, 0)) as w:
            w.rect(-W / 2, W / 2, 0, H - .26, -.028, 0, mat, None, .004)
            w.loops(-W / 2, W / 2, 0, H - .26, [(0, 0), (.006, .014), (.030, .014), (.042, .002)], mat, cap="mirror")


def hatbox(m, M, x, y, z, r=.17, h=.16, mat="paper_guest", band="book_wine"):
    m.lathe([(r, 0), (r, h * .72)], M[mat], (x, y, z), 32)
    m.lathe([(r + .006, h * .66), (r + .006, h), (.001, h)], M[mat], (x, y, z), 32, .92)
    turned(m, [(r + .0075, h * .74), (r + .0075, h * .84)], M[band], (x, y, z), 32)


def stool(m, M, r=.17, H=.45, mat="wood_oak", cushion=None, legs=3):
    """丸い腰掛け"""
    b = M[mat]
    m.lathe([(r * .9, H - .035), (r, H - .028), (r, H - .008), (r * .94, H), (.001, H - .004)], b, seg=28)
    for k in range(legs):
        q = 2 * math.pi * k / legs + .4
        d = np.array([math.cos(q), math.sin(q), 0])
        m.tube([d * r * .60 + (0, 0, H - .03), d * r * 1.05], [.016, .012], b, sides=8)
        e = np.array([math.cos(q + 2 * math.pi / legs), math.sin(q + 2 * math.pi / legs), 0])
        m.tube([d * r * .85 + (0, 0, H * .40), e * r * .85 + (0, 0, H * .40)], .008, b, sides=6)
    if cushion:
        superbox(m, (0, 0, H + .02), (r * 1.95, r * 1.95, .07), M[cushion], .8, nu=28, nv=10)


def linens(w, x0, x1, z, D, seed=0, h=.26, mats=("sheet", "linen_plain", "linen", "sheet", "quilt_blue")):
    """棚に畳んで重ねた布"""
    g = np.random.default_rng(seed)
    x = x0 + .03
    w.on()
    while x < x1 - .20:
        W, zz, top = g.uniform(.24, .34), z, z + g.uniform(.5, 1.0) * h
        W = min(W, x1 - x - .02)
        mt = mats[g.integers(len(mats))]
        while zz < top - .03:
            t = g.uniform(.030, .050)
            o = g.uniform(-.006, .006, 2)
            w.m.box((x + o[0], -D + .03 + o[1], zz), (x + W + o[0], -.04, zz + t - .002), w._m(mt), g.uniform(.92, 1.06), .013)
            zz += t
        x += W + g.uniform(.02, .05)
    w.m.world()


# ------------------------------------------------------------------ 撞球室・書斎
def billiard_table(m, M, L=2.65, W=1.45, H=.82, mat="wood_maho"):
    """撞球台（長い向きが X）"""
    b, f = M[mat], M["felt_green"]
    m.box((-L / 2 + .02, -W / 2 + .02, H - .20), (L / 2 - .02, W / 2 - .02, H - .045), b, None, .010)
    m.box((-L / 2 + .11, -W / 2 + .11, H - .05), (L / 2 - .11, W / 2 - .11, H - .042), f)
    c = .072
    for s in (-1, 1):                                            # 縁とクッション。角と中央はポケットの分だけ空ける
        for a, e in ((-L / 2 + .14, -.07), (.07, L / 2 - .14)):
            m.box((a, s * (W / 2 - .115), H - .045), (e, s * (W / 2), H), b, None, .008)
            m.box((a, s * (W / 2 - .115), H - .045), (e, s * (W / 2 - .165), H - .008), f, .85, .010)
        m.box((s * (L / 2 - .115), -W / 2 + .14, H - .045), (s * (L / 2), W / 2 - .14, H), b, None, .008)
        m.box((s * (L / 2 - .115), -W / 2 + .14, H - .045), (s * (L / 2 - .165), W / 2 - .14, H - .008), f, .85, .010)
    a = np.linspace(0, 2 * np.pi, 17)
    for x, y in [(sx * (L / 2 - .085), sy * (W / 2 - .085)) for sx in (-1, 1) for sy in (-1, 1)] + [(0, sy * (W / 2 - .055)) for sy in (-1, 1)]:
        m.lathe([(c, H - .002), (c * .9, H - .06), (c * .7, H - .14), (.001, H - .17)], M["glaze"], (x, y, 0), 18)
        m.tube(np.stack([x + np.cos(a) * (c + .008), y + np.sin(a) * (c + .008), np.full(17, H - .002)], 1), .012, M["brass"], sides=7)
    for x in (-L / 2 + .24, L / 2 - .24):
        for y in (-W / 2 + .20, W / 2 - .20):
            m.lathe([(.055, 0), (.060, .02), (.045, .05), (.040, .08), (.070, .30), (.078, .42), (.050, .48), (.075, .51), (.055, .54), (.075, .57), (.075, H - .20)], b, (x, y, 0), 20)
    g = np.random.default_rng(3)
    cols = ("ivory", "book_y", "book_r", "book_navy", "book_green", "book_wine", "book_rust", "glaze")
    for k in range(9):
        x, y = (-.72, .05) if k == 0 else (g.uniform(-.2, 1.05), g.uniform(-.48, .48))
        globe(m, (x, y, H - .042 + .028), .028, M[cols[k % 8]], 16)
    cue(m, M, (-1.15, -.30, H + .018), (.18, .34, H + .012))


def cue(m, M, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m.tube([a, a + (b - a) * .32], [.0145, .012], M["wood_black"], sides=9)
    m.tube([a + (b - a) * .32, b - (b - a) * .012], [.012, .0062], M["wood_gold"], sides=9)
    m.tube([b - (b - a) * .012, b], .0062, M["ivory"], sides=9)


def cue_rack(w, x, n=6, mat="wood_maho"):
    """壁のキュー立て"""
    W = n * .085 + .06
    for z, d in ((.28, .11), (1.22, .10)):
        w.rect(x - W / 2, x + W / 2, z - .02, z + .02, 0, d, mat, None, .006)
    w.rect(x - W / 2, x + W / 2, .22, 1.40, 0, .016, mat, .9, .004)
    w.strip(x - W / 2, x + W / 2, 1.38, [(.016, 0), (.05, .03), (.05, .05), (0, .055)], mat)
    w.on()
    for k in range(n):
        if k == 2:
            continue
        cx = x - W / 2 + .07 + k * .085
        cue(w.m, w.M, (cx, -.065, .30), (cx, -.055, 1.72))
    w.m.world()


def billiard_lamp(m, M, x, y, zc, drop, L=1.5, n=3):
    """撞球台の上の、笠が並ぶ灯（長い向きが X）"""
    z = zc - drop
    for s in (-1, 1):
        m.tube([(x + s * L * .30, y, zc), (x + s * L * .30, y, z + .26)], .006, M["brass"], sides=7)
        m.lathe([(.04, 0), (.04, -.010), (.010, -.03)], M["brass"], (x + s * L * .30, y, zc), 16)
    m.tube([(x - L / 2, y, z + .26), (x + L / 2, y, z + .26)], .012, M["brass"], sides=8)
    for k in range(n):
        c = (x + (k - (n - 1) / 2) * L / n * 1.05, y, z)
        m.tube([(c[0], y, z + .26), (c[0], y, z + .16)], .008, M["brass"], sides=7)
        turned(m, [(.030, .17), (.050, .16), (.150, .05), (.205, 0), (.205, -.008), (.198, -.004)], M["enamel_green"], c, 36)
        turned(m, [(.198, -.004), (.145, .044), (.045, .150), (.001, .155)], M["enamel_white"], c, 36)
        globe(m, (c[0], y, z + .05), .034, M["bulb_warm"], 12)


def decanter(m, M, x, y, z, H=.22, fill="tea"):
    m.lathe([(.040, 0), (.045, .01), (.048, H * .35), (.030, H * .58), (.014, H * .68), (.013, H * .84), (.020, H * .87)], M["glass_jar"], (x, y, z), 20)
    m.lathe([(.036, .006), (.043, .012), (.044, H * .30), (.001, H * .30)], M[fill], (x, y, z), 16)
    m.lathe([(.010, H * .85), (.020, H * .90), (.022, H * .96), (.012, H), (.001, H)], M["glass_jar"], (x, y, z), 12)


def club_chair(m, M, mat="leather", W=.86, D=.86):
    """革張りの、どっしりした一人掛け"""
    c = M[mat]
    m.box((-W / 2 + .05, -D / 2 + .06, .08), (W / 2 - .05, D / 2 - .06, .26), c, .75, .02)
    superbox(m, (0, -.06, .36), (W - .32, D - .20, .22), c, .22, nu=32, nv=12, crown=.35)
    for s in (-1, 1):
        superbox(m, (s * (W / 2 - .09), -.03, .34), (.19, D - .08, .54), c, .30, nu=32, nv=12)
        m.lathe([(.028, 0), (.034, .02), (.030, .08)], M["wood_black"], (s * (W / 2 - .10), -D / 2 + .12, 0), 12)
        m.lathe([(.028, 0), (.034, .02), (.030, .08)], M["wood_black"], (s * (W / 2 - .10), D / 2 - .12, 0), 12)
    with local(m, (0, D / 2 - .15, .30), 0, -9):
        superbox(m, (0, 0, .28), (W - .04, .24, .66), c, .30, nu=32, nv=12)
        for i in range(2):
            for k in range(3):
                globe(m, ((k - 1) * .19, -.115, .28 + i * .16), .011, c, 8)


def trunk(m, M, W=.95, D=.52, H=.52, mat="leather", dome=True, seed=0):
    """帯金の付いた旅行かばん"""
    g = np.random.default_rng(seed)
    b, k = M[mat], g.uniform(.7, 1.15)
    h = H * (.72 if dome else .80)
    m.box((-W / 2, -D / 2, .02), (W / 2, D / 2, h), b, k, .010)
    if dome:
        a = np.linspace(0, math.pi, 13)
        P = np.stack([np.stack([np.full(13, x), -np.cos(a) * D / 2, h + .012 + np.sin(a) * (H - h)], 1) for x in (-W / 2, W / 2)])
        m.grid(P, b, k, True)
        for i in (0, 1):
            m.poly(P[i][::1 if i else -1], b, k)
    else:
        m.box((-W / 2, -D / 2, h + .008), (W / 2, D / 2, H), b, k, .012)
    for x in (-W / 2 + .06, 0, W / 2 - .06) if W > .7 else (-W / 2 + .06, W / 2 - .06):
        if dome:
            a = np.linspace(0, math.pi, 13)
            m.grid(np.stack([np.stack([np.full(13, x + e), -np.cos(a) * (D / 2 + .005), h + .012 + np.sin(a) * (H - h + .005)], 1) for e in (-.022, .022)]), M["wood_oak"], .8, True)
        else:
            m.box((x - .022, -D / 2 - .005, h), (x + .022, D / 2 + .005, H + .005), M["wood_oak"], .8)
        m.box((x - .022, -D / 2 - .005, .015), (x + .022, D / 2 + .005, h), M["wood_oak"], .8)
    for z in (.05, h - .035):
        m.box((-W / 2 - .003, -D / 2 - .003, z), (W / 2 + .003, D / 2 + .003, z + .03), M["brass_old"], .7)
    m.box((-.045, -D / 2 - .016, h - .06), (.045, -D / 2, h + .03), M["brass_old"], None, .004)
    for s in (-1, 1):
        m.tube(catmull([(s * (W / 2 + .004), -.08, h * .62), (s * (W / 2 + .045), -.05, h * .54), (s * (W / 2 + .045), .05, h * .54), (s * (W / 2 + .004), .08, h * .62)], 5), .011, M["leather"], sides=7)


def crate(m, M, W=.62, D=.46, H=.42, mat="wood_attic", n=3, open_=False):
    """板を打った木箱"""
    b = M[mat]
    m.box((-W / 2 + .015, -D / 2 + .015, .01), (W / 2 - .015, D / 2 - .015, H - (.10 if open_ else .012)), b, .45)
    for k in range(n):
        z0, z1 = H * k / n + .004, H * (k + 1) / n - .004
        for s in (-1, 1):
            m.box((-W / 2, s * D / 2 - .009, z0), (W / 2, s * D / 2 + .009, z1), b, m.jitter(.15, .04), .002)
            m.box((s * W / 2 - .009, -D / 2, z0), (s * W / 2 + .009, D / 2, z1), b, m.jitter(.15, .04), .002)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.box((sx * (W / 2 - .03) - .03, sy * (D / 2 + .012) - .008, 0), (sx * (W / 2 - .03) + .03, sy * (D / 2 + .012) + .008, H), b, m.jitter(.12, .03), .002)
    if not open_:
        for k in range(4):
            m.box((-W / 2, -D / 2 + D * k / 4 + .003, H - .012), (W / 2, -D / 2 + D * (k + 1) / 4 - .003, H + .006), b, m.jitter(.15, .04), .002)


# ------------------------------------------------------------------ 画室・屋根裏・塔
def easel(m, M, H=1.85, pic="canvas_moor", W=.70, h=.54, z=.86, mat="wood_oak"):
    """画架と描きかけの絵（正面 -Y）"""
    b = M[mat]
    for s in (-1, 1):
        m.beam((s * .30, -.10, 0), (s * .06, .12, H), .022, .045, b, up=(1, 0, 0))
    m.beam((0, .62, 0), (0, .13, H - .10), .022, .045, b, up=(1, 0, 0))
    m.beam((-.25, -.065, .35), (.25, -.065, .35), .05, .020, b, up=(0, 1, 0))
    m.box((-W / 2 + .04, -.085, z - .045), (W / 2 - .04, .02, z - .015), b, None, .004)
    R, T = m.R.copy(), m.T.copy()
    m.frame(T + R @ np.array([0, -.035, z - .012]), xaxis=R[:, 0], zaxis=R @ unit((0, .12, 1.0)))
    m.box((-W / 2, 0, 0), (W / 2, .022, h), M["canvas_plain"])
    m.add([(-W / 2, -.001, 0), (W / 2, -.001, 0), (W / 2, -.001, h), (-W / 2, -.001, h)], [(0, 1, 2, 3)], M[pic], uv=np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]], float))
    m.R, m.T = R, T


def canvases(w, x, n=4, seed=0, pics=("canvas_plain", "canvas_birch", "canvas_plain", "canvas_moor", "canvas_plain", "canvas_coast")):
    """壁に立てかけた画布"""
    g = np.random.default_rng(seed)
    m = w.m
    for k in range(n):
        W, h, o = g.uniform(.45, .85), g.uniform(.55, 1.05), g.uniform(-.18, .18)
        d = .06 + .07 * (n - k)
        w.on()
        R, T = m.R.copy(), m.T.copy()
        m.frame(T + R @ np.array([x + o, -d - .10, .004]), xaxis=R[:, 0], zaxis=R @ unit((0, .10 + .02 * k, 1.0)))
        back = k < n - 1 and g.random() < .5
        m.box((-W / 2, 0, 0), (W / 2, .02, h), M_(w, "wood_oak" if back else "canvas_plain"), .9)
        p = pics[(k + seed) % len(pics)]
        m.add([(-W / 2, -.001, 0), (W / 2, -.001, 0), (W / 2, -.001, h), (-W / 2, -.001, h)], [(0, 1, 2, 3)], M_(w, p), uv=np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]], float))
        if back:
            for a, b, c, e in ((-W / 2, W / 2, 0, .05), (-W / 2, W / 2, h - .05, h), (-W / 2, -W / 2 + .05, 0, h), (W / 2 - .05, W / 2, 0, h)):
                m.box((a, -.018, c), (b, -.001, e), M_(w, "wood_oak"))
        m.world()


def M_(w, k):
    return w.M[k]


def bust(m, M, z, s=1.0):
    """石こうの胸像"""
    c = M["marble"]
    with local(m, (0, 0, z), 0, 0, s):
        m.lathe([(.075, 0), (.080, .015), (.055, .035), (.045, .06), (.060, .075)], c, seg=20)
        superbox(m, (0, .0, .15), (.34, .17, .17), c, .75, nu=28, nv=14)
        m.lathe([(.052, .20), (.044, .25), (.048, .31)], c, (0, -.005, 0), 16)
        superbox(m, (0, -.012, .385), (.150, .190, .215), c, .92, nu=28, nv=16)
        superbox(m, (0, .022, .420), (.168, .185, .175), c, .95, .93, nu=24, nv=12)
        superbox(m, (0, -.112, .375), (.026, .035, .055), c, .8, nu=12, nv=8)
        superbox(m, (0, -.092, .318), (.055, .030, .018), c, .8, nu=12, nv=8)


def telescope(m, M, H=1.30, L=1.25, up=32, metal="brass"):
    """三脚の上の真鍮の望遠鏡（-Y の空を向く）"""
    for k in range(3):
        q = k * 2 * math.pi / 3 + math.pi / 2
        d = np.array([math.cos(q), math.sin(q), 0])
        m.beam(d * .05 + (0, 0, H - .10), d * .46, .028, .045, M["wood_maho"], up=(0, 0, 1))
        e = np.array([math.cos(q + 2.094), math.sin(q + 2.094), 0])
        m.tube([d * .25 + (0, 0, H * .42), e * .25 + (0, 0, H * .42)], .005, M[metal], sides=6)
    m.lathe([(.055, H - .14), (.060, H - .12), (.050, H - .08), (.020, H - .06), (.020, H), (.035, H + .01), (.030, H + .04)], M[metal], seg=18)
    a = math.radians(up)
    d = np.array([0, -math.cos(a), math.sin(a)])
    c = np.array([0, 0, H + .07])
    prof = [(-.48, .018), (-.46, .030), (-.42, .030), (-.42, .022), (-.30, .022), (-.30, .032), (-.12, .032), (-.12, .044), (-.09, .044), (-.09, .040), (.62, .040), (.62, .050), (.76, .050), (.76, .044), (.77, .040)]
    m.tube([c + d * t for t, _ in prof], [r for _, r in prof], M[metal], sides=24, smooth=False)
    m.tube([c + d * .40 + (0, 0, .062), c + d * .02 + (0, 0, .062)], .012, M[metal], sides=10)
    for t in (.06, .36):
        m.tube([c + d * t, c + d * t + (0, 0, .06)], .006, M[metal], sides=6)


def rocking_horse(m, M):
    """木馬（頭が -Y）"""
    b, c = M["wood_oak"], M["petal_cream"]
    for s in (-1, 1):
        m.tube(catmull([(s * .15, -.48, .16), (s * .15, -.25, .04), (s * .15, 0, .015), (s * .15, .25, .04), (s * .15, .48, .16)], 6), .018, M["book_r"], sides=8)
        for y, d in ((-.20, -.10), (.20, .10)):
            m.tube([(s * .09, y, .50), (s * .145, y + d, .06)], [.035, .018], c, sides=8)
    for y in (-.32, .32):
        m.beam((-.15, y, .075), (.15, y, .075), .05, .02, b)
    superbox(m, (0, 0, .56), (.23, .62, .25), c, .85, nu=28, nv=14)
    m.tube(catmull([(0, -.22, .60), (0, -.34, .76), (0, -.38, .88)], 6), [.105, .10, .095, .09, .085, .08, .075, .07, .07, .07, .068, .066, .06], c, sides=12)
    superbox(m, (0, -.44, .90), (.12, .27, .13), c, .8, nu=22, nv=12)
    for s in (-1, 1):
        m.lathe([(.022, 0), (.016, .04), (.001, .075)], c, (s * .04, -.36, .95), 8)
        globe(m, (s * .056, -.44, .925), .011, M["glaze"], 8)
    m.tube(catmull([(0, -.33, .99), (0, -.26, .86), (0, -.22, .68)], 6), [.02, .03, .035, .035, .035, .035, .03, .03, .03, .028, .025, .02, .012], M["book_rust"], sides=7, flat=.6)
    m.tube(catmull([(0, .28, .62), (0, .40, .56), (0, .42, .36)], 6), [.012, .03, .035, .035, .035, .035, .03, .03, .03, .028, .02, .015, .006], M["book_rust"], sides=7)
    superbox(m, (0, .02, .69), (.245, .24, .05), M["leather_red"], .6, nu=20, nv=8)


def birdcage(m, M, r=.19, H=.52, metal="brass_old"):
    mt = M[metal]
    m.lathe([(r + .012, 0), (r + .012, .03), (r, .035), (.001, .03)], M["wood_oak"], seg=28)
    for k in range(20):
        a = k * math.pi / 10
        d = np.array([math.cos(a), math.sin(a), 0])
        m.tube(catmull([d * r + (0, 0, .03), d * r + (0, 0, H * .60), d * r * .72 + (0, 0, H * .86), (0, 0, H)], 5), .0022, mt, sides=4)
    a = np.linspace(0, 2 * np.pi, 29)
    for z in (H * .30, H * .60):
        m.tube(np.stack([np.cos(a) * r, np.sin(a) * r, np.full(29, z)], 1), .003, mt, sides=5)
    m.tube(np.stack([np.cos(a) * .03, np.zeros(29), H + .03 + np.sin(a) * .03], 1), .003, mt, sides=5)
    m.tube([(-r * .8, 0, H * .32), (r * .8, 0, H * .32)], .006, M["wood_oak"], sides=6)


def dress_form(m, M, mat="linen"):
    """仕立て用の人台"""
    a = np.linspace(0, 2 * np.pi, 33)
    R = [(.045, .055, 1.50), (.05, .055, 1.44), (.10, .06, 1.42), (.185, .095, 1.36), (.18, .12, 1.22), (.135, .10, 1.04), (.17, .13, .90), (.18, .14, .80), (.17, .13, .78)]
    m.grid(np.stack([np.stack([np.cos(a) * w, np.sin(a) * d, np.full(33, z)], 1) for w, d, z in R]), M[mat], None, True)
    m.lathe([(.05, 0), (.05, .01), (.012, .03), (.018, .06), (.001, .065)], M["wood_oak"], (0, 0, 1.50), 16)
    m.lathe([(.022, .10), (.016, .30), (.024, .50), (.016, .78)], M["wood_oak"], seg=12)
    for k in range(3):
        q = k * 2 * math.pi / 3
        d = np.array([math.cos(q), math.sin(q), 0])
        m.tube(catmull([(0, 0, .20), d * .12 + (0, 0, .14), d * .24 + (0, 0, .015)], 5), .014, M["wood_oak"], sides=7)


def draped(m, M, W, D, H, seed=0, mat="linen_plain", back=0.0):
    """白い布を掛けた家具。back>0 で背もたれのふくらみ"""
    g = np.random.default_rng(seed)
    n = 45
    a = .30 + H * .45
    u, v = np.meshgrid(np.linspace(-W / 2 - a, W / 2 + a, n), np.linspace(-D / 2 - a, D / 2 + a, n))
    ox, oy = np.clip(np.abs(u) - W / 2, 0, None), np.clip(np.abs(v) - D / 2, 0, None)
    o = np.maximum(ox, oy) + .25 * np.minimum(ox, oy)
    top = H + back * np.clip((v - D * .12) / (D * .15), 0, 1)
    k = np.clip(o / a, 0, 1)
    ang = np.arctan2(v, u)
    z = np.maximum(top * (1 - np.clip(o * 1.0 / np.maximum(top, .1) * 1.35, 0, 1) ** .8) + .012 * np.sin(u * 7 + seed) * (1 - k), .006 + .008 * np.abs(np.sin(ang * 9)))
    s = .10 + .05 * np.sin(ang * 11 + seed) + .03 * np.sin(ang * 23 + g.uniform(0, 6))
    x = np.sign(u) * (np.minimum(np.abs(u), W / 2) + ox * s * 1.7)
    y = np.sign(v) * (np.minimum(np.abs(v), D / 2) + oy * s * 1.7)
    m.grid(np.stack([x, y, z], -1), M[mat], None, True)


def wash_line(m, M, a, b, items, seed=0, sag=.06):
    """物干しの綱と、干した布。items=[(始まり, 終わり, 丈, 材質), ...]（綱に沿った長さ）"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    t = unit(b - a)
    n = np.array([-t[1], t[0], 0])
    at = lambda s: a + t * s - np.array([0, 0, 1.0]) * sag * 4 * (s / L) * (1 - s / L)
    m.tube([at(s) for s in np.linspace(0, L, 15)], .004, M["cord"], sides=5)
    g = np.random.default_rng(seed)
    for s0, s1, h, mat in items:
        u = np.linspace(s0, s1, 25)
        ph = g.uniform(0, 6)
        P = []
        for k in np.linspace(-.18, 1, 13):
            off = .012 * np.sign(k + 1e-6) + .035 * max(k, 0) * np.sin(u * 5 + ph + 1.5 * k) + .012 * max(k, 0) * np.sin(u * 19 + ph)
            P.append(np.stack([at(s) + n * o - np.array([0, 0, abs(k) * h]) for s, o in zip(u, off)]))
        m.grid(np.stack(P), M[mat], None, True, uv=np.stack(np.meshgrid(u, np.linspace(0, h * 1.18, 13)), -1))
        for s in np.linspace(s0 + .05, s1 - .05, 3):
            p = at(s)
            m.box(p - (.006, .010, .03), p + (.006, .010, .02), M["wood_oak"], g.uniform(.9, 1.2))


def sewing_machine(m, M):
    """鉄の足踏み台のミシン"""
    b, I = M["wood_oak"], M["iron_black"]
    m.box((-.46, -.22, .72), (.46, .22, .75), b, None, .006)
    for s in (-1, 1):
        x = s * .36
        for y in (-.17, .17):
            m.tube(catmull([(x, y, 0), (x, y * .8, .12), (x, y * .35, .36), (x, y * .8, .60), (x, y, .72)], 5), .011, I, sides=7)
        m.tube([(x, -.18, .10), (x, .18, .10)], .010, I, sides=7)
        for z in (.27, .47):
            m.tube(scroll((x, 0, z), (0, s, 0), (0, 0, 1), .085, 1.4), .007, I, sides=6)
    m.tube([(-.36, .12, .20), (.36, .12, .20)], .010, I, sides=7)
    m.box((-.17, -.14, .105), (.17, .13, .122), I, 1.4, .004)
    a = np.linspace(0, 2 * np.pi, 29)
    m.tube(np.stack([np.full(29, .30), np.cos(a) * .15, .30 + np.sin(a) * .15], 1), .010, I, sides=7)
    G = M["glaze"]
    m.box((-.22, -.09, .75), (.22, .09, .785), G, None, .008)
    m.box((.10, -.045, .785), (.19, .045, 1.00), G, None, .020)
    m.tube(catmull([(.15, 0, .98), (.05, 0, 1.03), (-.10, 0, 1.03), (-.17, 0, 1.00)], 5), .040, G, sides=12)
    m.box((-.205, -.035, .86), (-.140, .035, 1.04), G, None, .012)
    m.tube([(-.172, 0, .86), (-.172, 0, .79)], .004, M["silver"], sides=6)
    m.tube(np.stack([np.full(29, .215), np.cos(a) * .058, .955 + np.sin(a) * .058], 1), .011, M["silver"], sides=7)
    for x in (-.14, .16):
        m.box((x - .07, -.0905, .757), (x + .05, -.0900, .775), M["gilt"])
    m.lathe([(.013, 0), (.013, .035), (.005, .036), (.005, .05)], M["book_r"], (.06, 0, 1.06), 12)


def lantern(m, M, x, y, z, lit=True):
    """手さげの石油ランプ"""
    c, I = (x, y, z), M["brass_old"]
    m.lathe([(.070, 0), (.075, .01), (.070, .045), (.030, .060), (.040, .070), (.040, .085)], I, c, 22)
    m.lathe([(.038, .085), (.055, .12), (.052, .16), (.036, .20)], M["glass_jar"], c, 20)
    m.lathe([(.040, .20), (.046, .215), (.030, .235), (.034, .25), (.010, .262), (.001, .262)], I, c, 20)
    if lit:
        m.lathe([(.001, .095), (.010, .11), (.008, .125), (.001, .15)], M["bulb_warm"], c, 10)
    for s in (-1, 1):
        m.tube([(x + s * .066, y, z + .04), (x + s * .072, y, z + .22), (x + s * .036, y, z + .235)], .004, I, sides=6)
    a = np.linspace(0, math.pi, 13)
    m.tube(np.stack([x + np.cos(a) * .070, np.full(13, y), z + .22 + np.sin(a) * .11], 1), .003, I, sides=5)


# ------------------------------------------------------------------ 階段
def stair(m, M, p, run, side, n, r, t, w, mat="wood_oak", rail=None, wall=None, string="wood_dark", top=.62):
    """まっすぐな階段。p=最初の蹴上げの下の角、run=上る向き、side=幅の向き。rail=手すりを付ける幅の位置（0 か w）、top=上の床に出たあとの手すりを止める割合"""
    p, run, side = (np.asarray(v, float) for v in (p, run, side))
    flight(m, M, p, run, side, n, r, t, w, mat)
    a = p + np.array([0, 0, r])
    b = p + run * (n - 1) * t + np.array([0, 0, n * r])
    for s in (.0, w):                                             # 側板
        u = side * (s + (-.018 if s == 0 else .018))
        m.beam(a + u - (0, 0, .13), b + u - (0, 0, .13), .036, .30, M[string])
    m.add([p + side * s + run * x + (0, 0, z) for s, x, z in ((0, .0, -.0), (w, .0, -.0), (w, (n - 1) * t, (n - 1) * r - .02), (0, (n - 1) * t, (n - 1) * r - .02))], [(3, 2, 1, 0)], M[string], .8)       # 裏板
    if rail is not None:
        u = side * (rail + (.018 if rail else -.018))
        e = a + (b - a) * top
        balustrade(m, M, a + u + run * .02, e + u, .92, .03, .13, string, .030)
        for q, h in ((a + u, 1.02),):
            m.box(q + (-.045, -.045, -r), q + (.045, .045, h), M[string], None, .008)
            m.lathe([(.030, h), (.055, h + .015), (.055, h + .035), (.030, h + .05), (.050, h + .085), (.001, h + .125)], M[string], q, 16)


def spiral(m, M, c, z0, z1, r=.72, a0=0.0, turn=1.0, sign=1, mat="wood_oak", iron="iron_black", n=None):
    """鉄のらせん階段。c=(x, y)、a0=踏み始めの角度（度）、turn=回る量（周）"""
    n = n or round((z1 - z0) / .19)
    h = (z1 - z0) / n
    I = M[iron]
    m.lathe([(.045, 0), (.045, .02), (.032, .03), (.032, z1 - z0 + .98), (.045, z1 - z0 + 1.0), (.03, z1 - z0 + 1.05), (.001, z1 - z0 + 1.07)], I, (*c, z0), 14)
    da = 2 * math.pi * turn / n * sign
    A = lambda k: math.radians(a0) + da * k
    P = lambda a, q, z: np.array([c[0] + math.cos(a) * q, c[1] + math.sin(a) * q, z])
    for k in range(n):
        z = z0 + h * (k + 1)
        a, b = A(k) - da * .08, A(k + 1)
        arc = [P(a + (b - a) * j / 4, r, 0) for j in range(5)]
        pts = [P(a, .03, 0), *arc, P(b, .03, 0)]
        if sign < 0:
            pts = pts[::-1]
        m.prism([(p[0], p[1], z - .035) for p in pts], (0, 0, .035), M[mat], m.jitter(.08, .02))
        q = A(k + .5)
        m.tube([P(q, .03, z - .10), P(q, r - .02, z - .045)], .010, I, sides=6)
        m.tube([P(q, r - .025, z - .04), P(q, r - .025, z + .90)], .007, I, sides=6)
    rail = [P(A(k), r - .025, z0 + h * (k + .5) + .92) for k in np.linspace(.5, n - .5 + .4, 60)]
    m.tube(rail, .019, M["brass_old"], sides=9)
    return A(n)


def shelf_things(w, x0, x1, z, D, seed=0):
    """棚に並べた、びん・箱・壺などの雑多なもの"""
    g = np.random.default_rng(seed)
    x = x0 + .05
    w.on()
    m, M = w.m, w.M
    while x < x1 - .08:
        k, s = g.integers(5), g.uniform(.8, 1.2)
        c = (x + .05 * s, -D * .5, z)
        if k == 0:
            m.lathe([(.035 * s, 0), (.042 * s, .04), (.030 * s, .10 * s), (.018, .13 * s), (.022, .15 * s)], M[("stoneware", "enamel_green", "porcelain")[g.integers(3)]], c, 18)
        elif k == 1:
            m.box((x, -D * .8, z), (x + .13 * s, -D * .2, z + .09 * s), M[("wood_oak", "leather", "book_teal")[g.integers(3)]], None, .004)
        elif k == 2:
            m.lathe([(.032 * s, 0), (.034 * s, .10 * s), (.014, .13 * s), (.014, .16 * s)], M["glass_jar"], c, 16)
        elif k == 3:
            m.world()
            books(w, x, min(x + .16, x1), z, .22, D, int(g.integers(999)), .02, 1.0)
            w.on()
            x += .06
        else:
            globe(m, (c[0], c[1], z + .045), .045, M[("globe_map", "brass_old")[g.integers(2)]], 14)
        x += .13 * s + g.uniform(.03, .10)
    m.world()


def rolled(m, M, a, b, r=.09, mat="rug_red"):
    """巻いた絨毯"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    u = unit(np.cross(t, (0, 0, 1.0)))
    v = np.cross(u, t)
    q = np.linspace(0, 2 * np.pi, 21)
    P = np.stack([p + np.outer(np.cos(q) * r, u) + np.outer(np.sin(q) * r, v) for p in (a, b)])
    L = np.linalg.norm(b - a)
    m.grid(P, M[mat], None, True, uv=np.stack(np.meshgrid(q / 6.28, (0, L)), -1))
    for p, s in ((a, -1), (b, 1)):
        k = np.linspace(0, 3.2 * 2 * np.pi, 60)
        rr = r * (1 - k / k[-1] * .92)
        m.add(p + np.outer(np.cos(q[:-1]) * r, u) + np.outer(np.sin(q[:-1]) * r, v), [tuple(range(20))[::s]], M["linen_plain"], .6)
        m.tube(p + t * s * .002 + np.outer(np.cos(k) * rr, u) + np.outer(np.sin(k) * rr, v), .004, M["book_wine"], sides=4)


def tea_set(m, M, x, y, z):
    from .kitchen import teapot
    m.lathe([(.17, 0), (.175, .006), (.165, .010), (.001, .008)], M["silver"], (x, y, z), 32)
    teapot(m, M, x, y + .04, z + .010, .062, 20)
    cup(m, M, x - .09, y - .05, z + .010, tea=True)
    cup(m, M, x + .10, y - .05, z + .010, tea=True, turn=50)


def flowers(m, M, x, y, z, mat="petal_cream", seed=2, vase="porcelain", n=9):
    """小さな花瓶"""
    g = np.random.default_rng(seed)
    c = np.array([x, y, z])
    m.lathe([(.035, 0), (.048, .03), (.045, .08), (.022, .13), (.028, .15)], M[vase], c, 20)
    for i in range(n):
        a, k = g.uniform(0, 6.28), math.sqrt(g.uniform(.05, 1))
        top = c + (math.cos(a) * .10 * k, math.sin(a) * .10 * k, .24 + .07 * (1 - k) + g.uniform(0, .03))
        m.tube([c + (0, 0, .13), c + (0, 0, .18) + (top - c) * (.3, .3, 0), top], .002, M["stem"], sides=4)
        ax = unit(top - c - (0, 0, .10))
        for q in (1.0, .6):
            tulip(m, top, ax, .030 * q, .028, M[mat], 5)
        d = unit((math.cos(a + 1), math.sin(a + 1), .1))
        s = unit(np.cross(d, (0, 0, 1)))
        p = c + (0, 0, .19)
        m.add([p, p + d * .04 + s * .015, p + d * .085, p + d * .04 - s * .015], [(0, 1, 2, 3)], M["leaf_in"], g.uniform(.6, 1.2))
