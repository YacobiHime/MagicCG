# -*- coding: utf-8 -*-
"""門：石の門柱・外灯・鉄門・蔦・石畳・手前の葉。

寸法は参考画像（1296×1856）から採った。少女の身長163cmを物差しに、門の位置で 365 px = 1 m。
原点 = 門の中心・地面。手前が -Y、右が +X。
"""

import math

import numpy as np

from .kit import Mesh, catmull, unit

PX = 365.0                    # 門の位置での 1 m あたりのピクセル
EYE = 1.5                     # 目の高さ
CAM_D = 6.6                   # カメラから門まで
PILLAR_X, PILLAR_H2 = 1.366, 0.2175      # 門柱の中心と、幅の半分
SHAFT_TOP, CAP_TOP = 2.21, 2.355
LEAF_W = 1.118                # 片扉の幅
Y_FACE = -PILLAR_H2


# ------------------------------------------------------------------ 門柱
def pillar(M, coll, side):
    m = Mesh(seed=10 + side)
    st, h = M["stone"], PILLAR_H2
    m.box((-h + .006, -h + .006, 0), (h - .006, h - .006, SHAFT_TOP), M["stone_joint"])
    # 台石
    m.box((-h - .02, -h - .02, 0), (h + .02, h + .02, .2), st, m.jitter(.05), bevel=.008)
    g = .0022
    zs = np.linspace(.2, 2.03, 14)
    for k, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
        cuts = [.5] if k % 2 else [.25, .75]
        e = [0, *cuts, 1]
        for a, b in zip(e[:-1], e[1:]):
            x0, x1 = -h + 2 * h * a, -h + 2 * h * b
            for s in (-1, 1):                    # 前後の面
                j = m.rng.uniform(-.0015, .0015)
                m.box((x0 + g, s * h - s * .07, z0 + g), (x1 - g, s * (h + j), z1 - g), st,
                      m.jitter(.06, .02), bevel=.004)
                m.box((s * h - s * .07, max(x0, -h + .072) + g, z0 + g), (s * (h + j), min(x1, h - .072) - g, z1 - g),
                      st, m.jitter(.06, .02), bevel=.004)
    # 首まわり：細い帯 → 1段の石 → 細い帯
    m.box((-h - .013, -h - .013, 2.03), (h + .013, h + .013, 2.052), st, m.jitter(.03), bevel=.004)
    for s in (-1, 1):
        m.box((min(0, s * (h + .002)) + g, -h - .002, 2.052), (max(0, s * (h + .002)) - g, h + .002, 2.185), st,
              m.jitter(.05), bevel=.004)
    m.box((-h - .013, -h - .013, 2.185), (h + .013, h + .013, 2.203), st, m.jitter(.03), bevel=.004)
    # 笠石：反った持ち送り → 薄い板2枚
    m.lathe([(h, 2.2), (h + .010, 2.215), (h + .028, 2.232), (h + .054, 2.262), (h + .062, 2.27)], st,
            tint=(.86, .82, .78), square=True)
    m.box((-h - .064, -h - .064, 2.268), (h + .064, h + .064, 2.298), st, m.jitter(.03), bevel=.005)
    m.box((-h - .072, -h - .072, 2.300), (h + .072, h + .072, 2.322), st, (.62, .56, .5), bevel=.006)
    m.box((-h - .092, -h - .092, 2.324), (h + .092, h + .092, CAP_TOP), st, m.jitter(.03), bevel=.005)
    # 蝶番の受け
    for z in (.32, 1.72):
        for dz in (-.05, .05):
            m.tube([(-side * (h - .02), .02, z + dz), (-side * (h + .024), .02, z + dz)], .009, M["iron"], 8)
        m.lathe([(.006, z - .1), (.011, z - .095), (.011, z - .02), (.007, z - .015), (.007, z + .015), (.011, z + .02),
                 (.011, z + .095), (.004, z + .115)], M["iron"], center=(-side * (h + .02), .02, 0), seg=10)
    return m.to_object("Gate_Pillar_" + "LR"[side > 0], coll, location=(side * PILLAR_X, 0, 0))


def lamp(M, coll, par, side):
    """四角い外灯。高さ約42 cm"""
    m = Mesh(seed=20 + side)
    mt = M["lamp_metal"]
    m.box((-.083, -.083, 0), (.083, .083, .03), mt, .8, bevel=.004)
    m.lathe([(.068, .03), (.066, .042), (.05, .05), (.04, .064), (.037, .08), (.041, .095), (.054, .104), (.056, .114),
             (.05, .118)], mt, square=True)
    b, t, z0, z1 = .05, .083, .118, .262
    m.lathe([(b, z0), (t, z1)], M["lamp_glass"], square=True)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.beam((sx * b, sy * b, z0), (sx * t, sy * t, z1), .010, .010, mt)
    for r, z in ((b, z0 + .004), (t, z1)):
        for s in (-1, 1):
            m.beam((-r, s * r, z), (r, s * r, z), .012, .012, mt)
            m.beam((s * r, -r, z), (s * r, r, z), .012, .012, mt)
    # 反りのある屋根と玉飾り
    m.lathe([(.108, z1 + .002), (.111, z1 + .01), (.098, z1 + .02), (.078, z1 + .036), (.058, z1 + .06), (.04, z1 + .092),
             (.029, z1 + .104), (.023, z1 + .106)], mt, square=True)
    m.lathe([(.012, z1 + .1), (.022, z1 + .112), (.024, z1 + .122), (.017, z1 + .134), (.007, z1 + .15), (0.001, z1 + .162)],
            mt, seg=10)
    m.lathe([(.001, .165), (.022, .172), (.034, .19), (.037, .205), (.033, .221), (.018, .235), (.001, .24)], M["bulb"],
            seg=14)
    m.lathe([(.014, .118), (.014, .168)], mt, seg=8)
    ob = m.to_object("Lamp_" + "LR"[side > 0], coll, par, (0, -.12, CAP_TOP))
    ob.scale = (.87, .87, 1.08)
    return ob


# ------------------------------------------------------------------ 鉄門
def _px(x, y, ox=0.0, oy=0.0):
    """参考画像の門の拡大図の座標（1500分の440倍）→ 扉のローカル座標（u: 蝶番から中央へ、z: 高さ）"""
    return (x - 52.0) * .29333 / PX + .0, (1770 - (oy + y * .29333)) / PX


def T(pts):
    return [_px(x, y, 0, 940) for x, y in pts]


def B(pts):
    return [_px(x, y, 0, 1370) for x, y in pts]


def spiral(cx, cy, r0, r1, a0, a1, n=26):
    a = np.linspace(math.radians(a0), math.radians(a1), n)
    r = np.linspace(r0, r1, n) ** 1.0
    return [(cx + q * math.cos(w), cy - q * math.sin(w)) for q, w in zip(r, a)]


def s_scroll(c1, r1, c2, r2):
    """上枠に載るS字の渦巻き。左の渦は下から、右の渦は上から巻き込む（拡大図の座標）"""
    a = spiral(*c1, r1 * .16, r1, 620, 270)             # 左：目から外へ、底で抜ける
    b = spiral(*c2, r2, r2 * .16, 90, -260)             # 右：頂上から目へ
    p0, p1 = np.array(a[-1]), np.array(b[0])
    k = abs(p1[0] - p0[0]) * .62
    t = np.linspace(0, 1, 12)[1:-1, None]
    q0, q1 = p0 + (k, 0), p1 - (k, 0)
    mid = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * q0 + 3 * (1 - t) * t ** 2 * q1 + t ** 3 * p1
    return a + [tuple(v) for v in mid] + b


# 上枠の下の唐草（左半分のパネル。拡大図の座標をなぞったもの）
FILIGREE = [
    [(612, 500), (600, 455), (618, 410), (662, 390), (705, 402), (717, 435), (697, 458), (674, 446), (684, 428)],
    [(612, 470), (640, 482), (668, 470), (676, 446)],
    [(482, 522), (492, 482), (530, 460), (566, 474), (598, 500)],
    [(496, 492), (520, 514), (556, 512), (560, 486), (540, 480)],
    [(346, 610), (348, 545), (374, 505), (415, 492), (450, 505), (458, 538), (434, 556), (412, 540), (424, 524)],
    [(450, 508), (474, 522), (478, 548), (452, 566), (426, 588), (414, 622), (424, 655), (452, 660), (472, 640)],
    [(346, 602), (352, 652), (380, 690), (424, 714), (470, 706)],
    [(352, 650), (372, 662), (392, 684), (380, 704), (362, 692)], [(358, 700), (362, 730), (372, 756)],
    [(116, 628), (110, 580), (130, 545), (166, 540), (184, 562), (180, 592), (214, 622)],
    [(170, 560), (186, 540), (206, 536)],
    [(216, 622), (240, 668), (278, 700), (312, 712), (340, 694)], [(214, 640), (262, 660), (300, 640)],
    [(112, 650), (140, 632), (180, 634), (206, 662), (204, 698), (170, 716), (132, 706), (118, 684)],
    [(204, 662), (182, 660), (168, 676), (182, 690)],
    [(108, 746), (150, 734), (192, 742), (214, 782)], [(116, 790), (134, 812), (160, 806), (166, 780), (150, 770)],
    [(478, 620), (512, 618), (540, 640), (546, 674), (524, 704), (490, 708)],
    [(546, 690), (566, 676), (588, 690), (584, 712), (560, 712), (552, 694)],
    [(482, 716), (520, 730), (546, 758), (540, 790), (514, 800), (496, 784), (508, 768)],
    [(650, 748), (688, 772), (714, 806), (716, 850), (694, 884), (656, 892), (630, 868), (634, 836), (654, 830)],
]
RINGS = [(636, 556, 62), (283, 588, 62), (652, 664, 38), (664, 726, 30)]
LEAFLETS = [(700, 520, 24, 60), (560, 545, 22, 120), (300, 640, 22, 200), (690, 604, 20, -40), (620, 700, 16, 180)]


def door(M, coll, par, side):
    """片扉。原点 = 蝶番側の縦辺。u は蝶番→中央"""
    m = Mesh(seed=30 + side)
    ir = M["iron"]
    sx = -side

    def P(u, z, y=0.0):
        return np.array([sx * u, y, z])

    def line(pts, r=.0052, flat=1.0, n=6, sm=6, sides=6):
        q = catmull(pts, sm) if sm else np.asarray(pts, float)
        m.tube([P(u, z) for u, z in q], r, ir, sides, flat=flat, ref=(0, 1, 0))

    def ribbon(pts, w0, w1, depth=.013):
        """平鋼の渦巻き：幅が目に向かって細くなる"""
        q = np.asarray(pts, float)
        n = len(q)
        e = np.minimum(np.arange(n), np.arange(n)[::-1]) / (n / 2)
        w = w1 + (w0 - w1) * np.clip(e * 1.7, 0, 1)
        w[:3] = w[-3:] = w1 * 1.9                       # 渦の目の玉
        V = np.array([P(u, z) for u, z in q])
        m.tube(V, w / 2, ir, 8, flat=depth / w.mean(), ref=(0, 1, 0))

    def mirror(pts, c=748.5):
        return [(2 * c - x, y) for x, y in pts]

    def stile(xa, xb, z0, z1, d=.034):
        (u0, _), (u1, _) = _px(xa, 0), _px(xb, 0)
        a, b = P(u0, z0, -d / 2), P(u1, z1, d / 2)
        m.box(a, b, ir, bevel=.004)

    z_out, z_mid = _px(0, 383, 0, 940)[1], _px(0, 233, 0, 940)[1]
    stile(52, 105, .012, z_out)
    stile(722, 775, .305, z_mid)
    stile(1390, 1442, .012, z_out)

    def rail(ya, yb, base, d=.026, x0=100, x1=1395):
        z0, z1 = _px(0, yb, 0, base)[1], _px(0, ya, 0, base)[1]
        m.box(P(_px(x0, 0)[0], z0, -d / 2), P(_px(x1, 0)[0], z1, d / 2), ir, bevel=.002)

    rail(1290, 1334, 1370, .03)
    rail(960, 986, 1370)
    rail(61, 70, 1370, .012)
    rail(219, 227, 1370, .012)

    # 上枠：中央の柱へせり上がる弓なりの帯
    arch = [(100, 514), (220, 503), (345, 482), (450, 450), (545, 415), (640, 372), (725, 326)]
    A = catmull(arch, 8)
    for pts in (A, np.array(mirror(A))):
        q = np.array([P(*_px(x, y, 0, 940)) for x, y in pts])
        m.tube(q, .0118, ir, 4, flat=1.25, ref=(0, 1, 0), smooth=False)

    def arch_y(x):
        x = x if x <= 748.5 else 1497 - x
        return float(np.interp(x, A[:, 0], A[:, 1]))

    # 上枠に載るS字の渦巻き
    for args in (((176, 430), 66, (322, 420), 58), ((520, 350), 62, (650, 296), 66)):
        q = s_scroll(*args)
        for pts in (q, mirror(q)):
            ribbon(T(pts), .0135, .007)

    # 槍先
    def finial(x, y_base, y_tip, big=1.0):
        u, z0 = _px(x, y_base, 0, 940)
        z1 = _px(x, y_tip, 0, 940)[1]
        h = z1 - z0
        r = .0128 * big
        prof = [(r * .8, 0), (r * 1.15, .05), (r * 1.2, .1), (r * .72, .15), (r * 1.3, .2), (r * 1.42, .27), (r * 1.1, .34),
                (r * .6, .38), (r * .66, .42), (r * 1.05, .47), (r * .98, .56), (r * .62, .72), (r * .3, .88), (r * .04, 1)]
        m.lathe([(a, b * h) for a, b in prof], ir, center=P(u, z0), seg=12)

    finial(78, 385, 185)
    finial(748, 235, 52, 1.12)
    finial(1416, 385, 195)
    for x in (413, 1084):
        finial(x, arch_y(x) - 4, arch_y(x) - 204, .95)

    # 縦格子と節
    bars = [217, 345, 473, 600, 890, 1018, 1147, 1272]
    for x in bars:
        u = _px(x, 0)[0]
        top = _px(x, max(arch_y(x) + 80, 600) if x in (217, 1272) else arch_y(x) + 60, 0, 940)[1]
        m.tube([P(u, .31), P(u, top)], .0062, ir, 8)
        m.tube([P(u, .31), P(u, .49)], .0085, ir, 8)
        for z, r in ((1.107, .0095), (1.367, .0095), (1.427, .0095), (.505, .0125)):
            m.lathe([(.006, z - .010), (r, z - .006), (r * 1.08, z), (r, z + .006), (.006, z + .010)], ir, center=P(u, 0),
                    seg=10)

    # 唐草
    for pts in FILIGREE:
        for q in (pts, mirror(pts)):
            c = catmull(T(q), 7)
            w = np.interp(np.linspace(0, 1, len(c)), [0, .12, .6, 1], [.0035, .0052, .0056, .0032])
            m.tube([P(u, z) for u, z in c], w, ir, 6, ref=(0, 1, 0))
    for x, y, r in RINGS:
        q = [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28)]
        for p in (q, mirror(q)):
            line(T(p), .0056, sm=0)
    for x, y, L, a in LEAFLETS:                       # 渦の途中の小さな葉飾り
        a = math.radians(a)
        q = [(x, y), (x + L * .5 * math.cos(a + .4), y - L * .5 * math.sin(a + .4)), (x + L * math.cos(a), y - L * math.sin(a))]
        for p in (q, mirror(q)):
            c = catmull(T(p), 4)
            m.tube([P(u, z) for u, z in c], np.interp(np.linspace(0, 1, len(c)), [0, .4, 1], [.002, .0075, .001]), ir, 6,
                   flat=.5, ref=(0, 1, 0))

    # 帯：菱形・輪・十字
    gaps = [155, 281, 409, 537, 664, 830, 954, 1083, 1210, 1335]
    for x in gaps:
        w = 40
        line(B([(x, 68), (x, 222)]), .0035, sm=0)
        line(B([(x - 60, 148), (x + 60, 148)]), .0035, sm=0)
        line(B([(x - w, 148), (x, 104), (x + w, 148), (x, 192), (x - w, 148)]), .0044, sm=0)
        line(B([(x + 27 * math.cos(a), 148 + 27 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)]), .0034, sm=0)

    # 竪琴形：1本おきの格子から左右にふくらむ曲線と、上で交差する渦
    def clip(pts, lo, hi):
        return [(min(max(x, lo), hi), y) for x, y in pts]

    for xb in (217, 473, 1018, 1272):
        lo, hi = (100, 726) if xb < 748 else (772, 1394)
        for s in (-1, 1):
            q = [(xb + s * 6, 700), (xb + s * 26, 672), (xb + s * 78, 630), (xb + s * 108, 575), (xb + s * 92, 520),
                 (xb + s * 48, 460), (xb + s * 18, 405), (xb + s * 14, 350), (xb + s * 38, 300), (xb + s * 80, 262),
                 (xb + s * 128, 248)]
            line(B(clip(q, lo, hi)), .0052)
            q = [(xb + s * 34, 268), (xb + s * 30, 250), (xb + s * 14, 254), (xb + s * 20, 290), (xb + s * 62, 335),
                 (xb + s * 104, 372), (xb + s * 118, 404), (xb + s * 100, 430), (xb + s * 74, 424), (xb + s * 70, 400),
                 (xb + s * 88, 396)]
            line(B(clip(q, lo, hi)), .0050)
    # 節の下：格子の間で交差する曲線
    for lo, hi, bs in ((100, 726, bars[:4]), (772, 1394, bars[4:])):
        e = [lo - 26, *bs, hi + 26]
        for a, b in zip(e[:-1], e[1:]):
            for p, q in ((a, b), (b, a)):
                s = 1 if q > p else -1
                w = abs(q - p)
                c = [(p + s * 8, 752), (p + s * w * .16, 800), (p + s * w * .5, 866), (p + s * w * .84, 910),
                     (p + s * (w - 10), 958)]
                line(B(clip(c, lo, hi)), .0055)

    # 下のパネル：八つ葉の輪郭と、中央の花形の板
    for x0, x1 in ((105, 526), (535, 962), (972, 1392)):
        cx, cy, hx, hy = (x0 + x1) / 2, 1138, (x1 - x0) / 2, 150
        m.box(P(_px(x1 + 1, 0)[0], .06, -.01), P(_px(x1 + 10, 0)[0], .305, .01), ir)
        lobes = []
        for (dx, dy, r, a0) in ((62, -88, 58, 90), (-62, -88, 58, 90), (62, 88, 58, -90), (-62, 88, 58, -90),
                                (134, -54, 50, 0), (134, 54, 50, 0), (-134, -54, 50, 180), (-134, 54, 50, 180)):
            a = np.radians(np.linspace(a0 - 128, a0 + 128, 22))
            lobes.append([(cx + dx + r * math.cos(w), cy + dy - r * math.sin(w)) for w in a])
        for q in lobes:
            line(B(q), .0056, sm=0)
        for s in (-1, 1):
            for t in (-1, 1):                       # 四隅の唐草
                q = [(cx + s * hx, cy + t * 60), (cx + s * (hx - 22), cy + t * 92), (cx + s * (hx - 60), cy + t * 100),
                     (cx + s * (hx - 78), cy + t * 128), (cx + s * (hx - 96), cy + t * hy)]
                line(B(q), .0046)
                q = [(cx + s * (hx - 2), cy + t * 128), (cx + s * (hx - 28), cy + t * 118), (cx + s * (hx - 34), cy + t * hy)]
                line(B(q), .0042)
        a = np.linspace(0, 2 * math.pi, 145)
        off = np.degrees(np.abs((a + math.pi / 4) % (math.pi / 2) - math.pi / 4))     # 縦横の軸からの角度
        ro = np.interp(off, [0, 7, 14, 21, 29, 38, 45], [116, 97, 108, 84, 62, 58, 54])   # 矢じり形の切れ込み
        ri = 44 / (np.abs(np.cos(a)) + np.abs(np.sin(a)))
        for yy in (-.006, .006):
            G = np.array([[P(*_px(cx + r * math.cos(w) * k, cy + r * math.sin(w) * .92, 0, 1370), yy)
                           for w, r in zip(a, rr)] for rr, k in ((ri, 1.12), (ro, 1.05))])
            m.grid(G, ir, smooth=False)
        for rr, k in ((ri, 1.12), (ro, 1.05)):
            line(B([(cx + r * math.cos(w) * k, cy + r * math.sin(w) * .92) for w, r in zip(a, rr)]), .0062, sm=0)

    # 閂（かんぬき）
    u0, u1 = _px(1140, 0)[0], _px(1440, 0)[0]
    m.box(P(u0, _px(0, 366, 0, 1370)[1], -.03), P(u1, _px(0, 326, 0, 1370)[1], -.014), ir, bevel=.003)
    return m.to_object("Gate_Door_" + "LR"[side > 0], coll, par, (-side * (PILLAR_X - 1.1249), 0, 0))


# ------------------------------------------------------------------ 葉の形
def leaf_shape(kind="ivy"):
    """葉1枚：付け根が原点、先が -Z、表が -Y。中央の葉脈で軽く折れる。(頂点, 面, UV)"""
    if kind == "ivy":
        out = [(.0, .03), (.22, -.08), (.44, .01), (.56, .20), (.55, .42), (.41, .64), (.17, .86), (.0, 1.0)]
    else:
        out = [(.0, .0), (.08, .07), (.165, .2), (.21, .36), (.20, .53), (.145, .72), (.065, .89), (.0, 1.0)]
    out = np.array(out)
    n = len(out)
    curl = lambda v: .16 * np.sin(np.pi * np.clip(v, 0, 1)) - .22 * np.clip(v, 0, 1) ** 2
    V, UV = [], []
    for v in out[:, 1]:                                  # 中心線
        V.append((0, -curl(v), -v)); UV.append((.5, v))
    for s in (1, -1):
        for x, v in out[1:-1]:
            V.append((s * x, -curl(v) - .20 * x, -v)); UV.append((.5 + s * x, v))
    F = []
    for k, s in enumerate((1, -1)):
        off = n + k * (n - 2)
        e = [0] + [off + i for i in range(n - 2)] + [n - 1]
        for i in range(n - 1):
            a, b, c, d = i, i + 1, e[i + 1], e[i]
            q = [a, b, c, c] if i == 0 else ([a, b, b, d] if i == n - 2 else [a, b, c, d])
            q = list(dict.fromkeys(q))
            if len(q) == 3:
                q = [q[0], q[1], q[2], q[2]]
            F.append(q if s > 0 else q[::-1])
    # 三角と四角を分ける
    tri = np.array([list(dict.fromkeys(f)) for f in F if len(set(f)) == 3])
    quad = np.array([f for f in F if len(set(f)) == 4])
    return np.array(V), quad, tri, np.array(UV)


def put_leaves(m, kind, mat, pos, nrm, down, size, tint):
    """葉をまとめて置く。nrm=表の向き down=葉先の向き。kind="mini" は遠目用の軽い葉"""
    if kind == "mini":
        Y = -unit(nrm)
        Z = -unit(down)
        Z = unit(Z - Y * (Z * Y).sum(1, keepdims=True))
        V = np.array([(0, 0, 0), (.42, .1, -.35), (0, 0, -1.0), (-.42, .1, -.35)])
        m.stamp(V, [(0, 3, 2, 1)], pos, np.cross(Y, Z), Y, Z, size, mat, tint, smooth=True)
        return
    V, Q, Tr, UV = leaf_shape(kind)
    Y = -unit(nrm)
    Z = -unit(down)
    Z = unit(Z - Y * (Z * Y).sum(1, keepdims=True))
    X = np.cross(Y, Z)
    m.stamp(V, Q, pos, X, Y, Z, size, mat, tint, UV, smooth=True)
    m.stamp(V, Tr, pos, X, Y, Z, size, mat, tint, UV, smooth=True)


def ivy_strand(m, M, pts, nrm, dens=26, size=(.040, .070), spread=.045, stem=True, lift=.012):
    """蔦の1本。pts: 茎の点列（3D） nrm: 壁の外向き"""
    r = m.rng
    c = catmull(pts, 8)
    nrm = np.asarray(nrm, float)
    side = unit(np.cross(nrm, (0, 0, 1.0)))
    if stem:
        m.tube(c + nrm * .006, .0032, M["ivy_stem"], 5)
    L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
    n = max(3, int(L * dens))
    t = np.sort(r.uniform(0, len(c) - 1.001, n))
    i = t.astype(int)
    p = c[i] + (c[i + 1] - c[i]) * (t - i)[:, None]
    p = p + side * r.normal(0, spread, n)[:, None] + nrm * (lift + r.uniform(0, .03, n))[:, None]
    p[:, 2] += r.normal(0, .02, n)
    N = unit(nrm + r.normal(0, .33, (n, 3)) + np.array([0, 0, .25]))
    D = unit(np.array([0, 0, -1.0]) + side * r.normal(0, .55, n)[:, None])
    put_leaves(m, "ivy", M["ivy"], p, N, D, r.uniform(*size, n),
               np.stack([r.beta(1.6, 1.3, n), r.random(n) ** 1.6, r.random(n)], 1))


def ivy_pillar(M, coll, par, side):
    """門柱の蔦。左右で垂れ方が違う（参考画像どおり、外側に寄せる）"""
    m = Mesh(seed=40 + side)
    r, h = m.rng, PILLAR_H2
    f = (0, -1, 0)
    y = -h - .004
    o = side                                            # 外向きの符号

    def strand(u0, z0, z1, wob=.02, **k):
        """u: -1=内側の角 〜 +1=外側の角"""
        zz = np.arange(z0, z1, -.09)
        u = u0 * h + np.cumsum(r.normal(0, wob, len(zz))) * .5
        ivy_strand(m, M, np.stack([o * np.clip(u, -h, h + .03), np.full(len(zz), y), zz], 1), f, **k)

    if side < 0:
        for u in np.linspace(-.85, 1.0, 10):             # 首まわりを覆う
            strand(u, 2.2, 1.98 + r.uniform(-.06, .08), dens=24, size=(.045, .075))
        strand(-.42, 2.02, 1.66, dens=30, spread=.03)
        for u, z in ((.42, .72), (.12, .66), (.62, 1.35), (.28, .95)):
            strand(u, 2.05, z, dens=19, spread=.032, wob=.03)
        strand(.98, 2.1, 1.0, dens=16)
    else:
        for u in np.linspace(-.1, 1.05, 8):
            strand(u, 2.30, 2.0 + r.uniform(-.08, .05), dens=24, size=(.04, .072))
        for u, z in ((.25, .52), (.46, .66), (.6, 1.1)):
            strand(u, 2.15, z, dens=20, spread=.036, wob=.03)
        zz = np.linspace(2.0, .5, 14)                    # 斜めに内側へ下りる枝
        ivy_strand(m, M, np.stack([o * h * np.interp(zz, [.5, 1.1, 2.0], [-.25, .3, .5]), np.full(14, y), zz], 1), f,
                   dens=24)
    # 笠石に掛かる葉
    n = 46
    u = np.abs(r.normal(.75 if side > 0 else 1.0, .4, n))
    p = np.stack([o * h * np.clip(u, -1, 1.7), np.full(n, -h - .12), r.uniform(2.2, 2.39, n)], 1)
    keep = r.random(n) < (1.0 if side > 0 else .25)
    p = p[keep]
    n = len(p)
    put_leaves(m, "ivy", M["ivy"], p, np.array([0, -1, .4]) + r.normal(0, .4, (n, 3)),
               np.array([0, 0, -1.]) + r.normal(0, .6, (n, 3)), r.uniform(.04, .07, n),
               np.stack([r.uniform(.4, 1, n), r.random(n) ** 2, r.random(n)], 1))
    return m.to_object("Ivy_Pillar_" + "LR"[side > 0], coll, par)


def side_wall(M, coll, side, length=9.0):
    """門柱から続く、蔦におおわれた石塀"""
    m = Mesh(seed=50 + side)
    r = m.rng
    x0 = side * (PILLAR_X + PILLAR_H2 - .01)
    x1 = x0 + side * length
    yf, H = .02, 2.06
    m.box((min(x0, x1), yf + .015, 0), (max(x0, x1), yf + .30, H - .06), M["stone_joint"])
    m.box((min(x0, x1), yf - .04, H - .06), (max(x0, x1), yf + .36, H), M["stone"], .7, bevel=.01)
    z, k = 0.0, 0
    while z < H - .08:
        x = -r.uniform(0, .2)
        while x < length:
            w = r.uniform(.24, .34)
            a, b = max(x, 0), min(x + w, length)
            if b - a > .03:
                m.box((x0 + side * (a + .003), yf + r.uniform(-.004, .006), z + .003),
                      (x0 + side * (b - .003), yf + .05, min(z + .105, H - .06) - .003), M["wall_dark"], m.jitter(.2, .05),
                      bevel=.004)
            x += w
        z += .105
        k += 1
    ob = m.to_object("Wall_" + "LR"[side > 0], coll)
    m = Mesh(seed=52 + side)
    r = m.rng
    for x in np.arange(.03, length, .075):
        dens = 24 if x < 2 else 13
        top = H + r.uniform(-.02, .14)
        zz = np.arange(top, max(.05, r.normal(.45, .35)), -.1)
        if len(zz) < 3:
            continue
        xx = x0 + side * (x + np.cumsum(r.normal(0, .02, len(zz))))
        ivy_strand(m, M, np.stack([xx, np.full(len(zz), yf - .03), zz], 1), (0, -1, 0), dens=dens, stem=x < 2,
                   size=(.045, .08) if x < 2 else (.08, .13), lift=.03)
    m.to_object("Wall_Ivy_" + "LR"[side > 0], coll)
    return ob


# ------------------------------------------------------------------ 石畳
def pavement(M, coll):
    m = Mesh(seed=60)
    r = m.rng
    y0, y1, hw = -7.5, .32, 5.2
    m.box((-hw, y0, -.12), (hw, y1, .0), M["pave_joint"])
    y, k = y1, 0
    while y > y0:
        d = r.uniform(.11, .155)
        x = -hw - r.uniform(0, .3)
        while x < hw:
            w = r.uniform(.28, .5)
            a, b = max(x, -hw), min(x + w, hw)
            if b - a > .05:
                top = .012 + r.uniform(-.003, .003)
                m.box((a + .004, max(y - d, y0) + .004, -.03), (b - .004, y - .004, top), M["pave"], m.jitter(.13, .04),
                      bevel=.005)
            x += w
        y -= d
        k += 1
    ob = m.to_object("Pavement_Front", coll)
    # 落ち葉
    m = Mesh(seed=61)
    r = m.rng
    n = 420
    p = np.stack([r.uniform(-2.2, 2.2, n), -np.abs(r.normal(0, .8, n)) + .15, np.full(n, .02)], 1)
    a = r.uniform(0, 2 * np.pi, n)
    put_leaves(m, "big", M["leaf_orange"], p, np.array([0, 0, 1.]) + r.normal(0, .25, (n, 3)),
               np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1), r.uniform(.018, .045, n),
               np.stack([r.uniform(.25, .95, n), r.random(n), r.random(n)], 1))
    m.to_object("Fallen_Leaves", coll)
    return ob


def screen_point(px, py, depth):
    """参考画像の画素 → カメラから depth の距離にある空間の点"""
    f = PX * CAM_D
    return np.array([(px - 648) / f * depth, depth - CAM_D, EYE - (py - 1222) / f * depth])


def foreground_leaves(M, coll):
    """画面の左右下に入り込む、手前の大きな葉（参考画像1。画像3の構図では隠してよい）"""
    m = Mesh(seed=70)
    r = m.rng
    # 枝先（画素x, y）と、そこから放射状に開く葉の向き（度。0=右、90=上）
    tips_l = [(222, 1648, 5), (188, 1752, -30), (118, 1580, 60), (52, 1664, 100), (90, 1750, 20), (35, 1560, 80),
              (140, 1672, 30), (30, 1770, 0), (142, 1822, -20), (62, 1830, 40), (18, 1490, 85), (172, 1618, 60),
              (84, 1520, 70), (20, 1620, 60), (110, 1700, 50), (10, 1700, 90), (100, 1850, 60), (190, 1850, 40)]
    tips_r = [(1212, 1482, 150), (1268, 1545, 110), (1196, 1705, 200), (1262, 1660, 150), (1148, 1790, 190), (1248, 1610, 120),
              (1290, 1735, 120), (1206, 1800, 170), (1150, 1845, 170), (1285, 1480, 130), (1240, 1760, 140),
              (1290, 1820, 120), (1230, 1850, 150), (1285, 1640, 90)]
    P0, D, S, N, TT = [], [], [], [], []

    def put(a, b, dep, t):
        p, q = screen_point(*a, dep), screen_point(*b, dep + r.uniform(-.035, .02))
        P0.append(p)
        D.append(q - p)
        S.append(np.linalg.norm(q - p))
        N.append(np.array([r.normal(0, .45), -1, r.uniform(.1, 1.2)]))
        TT.append((t, r.random() ** 3 * .5, r.random()))

    for x, y, a0 in tips_l + tips_r:
        dep = r.uniform(2.9, 3.2)
        for k in range(r.integers(4, 7)):
            a = math.radians(a0 + r.normal(0, 62))
            L = r.uniform(52, 100)
            put((x + 6 * math.cos(a), y - 6 * math.sin(a)), (x + L * math.cos(a), y - L * .85 * math.sin(a) + 10), dep,
                r.uniform(.45, 1.0))
    for side in (-1, 1):                                    # 奥の暗い葉で隙間を埋める
        for _ in range(230):
            u, v = r.random() ** 1.3, r.random()
            x = 215 * u if side < 0 else 1296 - 150 * u
            top = (1500 + 1.05 * x) if side < 0 else (1500 + 1.7 * (1296 - x))
            y = top + 40 + (1930 - top) * v
            a = r.uniform(0, 2 * math.pi)
            L = r.uniform(50, 85)
            put((x, y), (x + L * math.cos(a), y + L * .8 * math.sin(a)), r.uniform(3.25, 3.7), r.uniform(.0, .42))
    put_leaves(m, "big", M["bigleaf"], np.array(P0), np.array(N), np.array(D), np.array(S), np.array(TT))
    for x0, y0, x1, y1 in ((60, 1990, 190, 1700), (30, 1990, 60, 1580), (110, 1990, 170, 1650), (1290, 1990, 1200, 1720),
                           (1310, 1900, 1270, 1500), (1250, 1990, 1190, 1770)):
        a, b = screen_point(x0, y0, 3.1), screen_point(x1, y1, 3.0)
        m.tube(catmull([a, (a + b) / 2 + (r.normal(0, .03), 0, .02), b], 6), .005, M["ivy_stem"], 6)
    ob = m.to_object("Foreground_Leaves", coll)
    ob.visible_shadow = False
    return ob


def build(M, coll):
    for s in (-1, 1):
        p = pillar(M, coll, s)
        lamp(M, coll, p, s)
        door(M, coll, p, s)
        ivy_pillar(M, coll, p, s)
        side_wall(M, coll, s)
    pavement(M, coll)
    foreground_leaves(M, coll)
