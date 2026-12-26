# -*- coding: utf-8 -*-
"""三咲中央公園と、三咲丘の公園。

北の入口（石段と車止め）と石畳の園路は、参考画像の画素から割り出した寸法で作る（場所の座標 x=右、y=前、画像の立ち位置が原点）。
そのほかの園路・池・広場は推定。木立の場所は、地図の濃い緑の丸に合わせた。
"""

import math

import numpy as np

from . import street
from . import townmap as tm
from .grove import CLIP, WINTER, clip_hedge, grow, topiary
from .kit import catmull, unit
from .plants import grass_blades, leaf_quads
from .townkit import inside, make, manhole, near, pole, put, rampart, resample, sheet
from .world import smooth

GATE, PATH = tm.Site.all["park_gate"], tm.Site.all["park_path"]
C0, C1 = tm.PLACES["park"], tm.PLACES["hill_park"]
Q0, Q1 = (tm.inset(tm.LOTS[k], np.full(8, tm.HW_SITE)) for k in ("park", "hill_park"))
LIFT, RISE = .10, 1.7                                     # 道から敷地までの段差、公園の中が前の歩道より高い分


def depth(Q, x, y):
    """凸多角形 Q のふちから、どれだけ内がわか"""
    e = unit(np.roll(Q, -1, 0) - Q)
    return np.min([e[i][0] * (y - Q[i][1]) - e[i][1] * (x - Q[i][0]) for i in range(len(Q))], axis=0)


# ------------------------------------------------------------------ 北の入口の寸法（画像の立ち位置から）
A0, SE, SU = np.array([-2.83, 13.1]), np.array([.643, .766]), np.array([-.766, .643])      # 石段の左下の角、段の線の向き、上る向き
STEPS, TREAD = 12, .592
RUN = STEPS * TREAD
WD, WN = np.array([.469, .883]), np.array([-.883, .469])  # 歩道の向きと、公園の側


def st(s, q):
    """石段の座標：段の線にそって s、上る向きに q"""
    return A0 + SE * s + SU * q


def walk(s, t):
    """歩道の座標：歩道にそって s、公園の側へ t"""
    return WD * s + WN * t


def rise(x, y):
    """公園の地面が、前の歩道より高い分（地図の座標）"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    z = RISE * smooth(3.5, 12, depth(Q0, x, y))
    u, v = GATE.local(x, y)
    s, q = (u - A0[0]) * SE[0] + (v - A0[1]) * SE[1], (u - A0[0]) * SU[0] + (v - A0[1]) * SU[1]
    k = smooth(-26, -12, s) * (1 - smooth(18.4, 19.2, s)) * (1 - smooth(30, 60, np.abs(q)))
    return z * (1 - k) + RISE * np.clip(q / RUN, 0, 1) * k


def top(x, y):
    """三咲中央公園の、仕上がりの地面の高さ（地図の座標）"""
    return tm.height(x, y) + LIFT + rise(x, y)


def hill(x, y):
    """三咲丘の公園の地面の高さ"""
    return tm.height(x, y) + LIFT


# 園路（公園の真ん中からの位置）。輪の始まりと終わりは、石畳の画像の場所につながる
_rel = lambda S, c, *P: [tuple(np.array(S.world(*p)) - c) for p in P]
LOOP = catmull([*_rel(PATH, C0, (14.6, 62.5), (30, 68.5)), (-308, 124), (-270, 146), (-215, 188), (-150, 225), (-40, 248), (80, 256), (148, 262), (250, 240), (345, 180), (415, 70), (425, -55), (365, -165), (250, -236), (100, -262),
                (-60, -258), (-200, -232), (-320, -168), (-398, -75), (-410, -5), *_rel(PATH, C0, (1.8, -14), (1.0, -3))], 8)
_line = lambda *P: catmull(P, 8)
_top = [tuple(np.array(GATE.world(*st(s, RUN + .1))) - C0) for s in (4.6, 14.7)]
WALKS = [("Loop", LOOP, 3.0, "park_stone"),
         ("North", _line(_top[0], (166, 395), (158, 340), (148, 262)), 3.3, "paver"), ("North_B", _line(_top[1], (159, 408), (164, 386)), 3.3, "paver"),
         ("Bed", _line(*_rel(PATH, C0, (15.8, 4.93), (24, 4.6)), (-340, 50), (-270, 30), (-190, 10), (-84, 10)), 3.3, "park_stone"),
         ("East", _line((-36, 10), (80, -5), (180, -20), (300, -34), (424, -46)), 2.6, "paver"), ("Mid_N", _line((-60, 34), (-52, 130), (-34, 249)), 2.4, "paver"), ("Mid_S", _line((-60, -14), (-55, -120), (-60, -258)), 2.4, "paver"),
         ("West_Gate", _line((-673, 0), (-600, 4), (-500, -4), (-410, -10)), 3.0, "paver"), ("South_Gate", _line((-50, -433), (-54, -340), (-60, -258)), 3.0, "paver"), ("East_Gate", _line((673, -20), (560, -28), (425, -50)), 3.0, "paver"),
         ("SW_Gate", _line((-516, -291), (-486, -240), (-440, -170), (-398, -75)), 3.6, "paver")]
PLAZA, PLAZA_R = np.array([-60.0, 10.0]), 25.0
_a = np.linspace(0, 2 * math.pi, 49)[:-1]
POND = np.column_stack([218 + (92 + 12 * np.sin(2 * _a + 1) + 9 * np.sin(3 * _a)) * np.cos(_a), 96 + (58 + 8 * np.sin(3 * _a + 2) + 6 * np.cos(2 * _a)) * np.sin(_a)])
# 地図の濃い緑の丸（画素の位置と半径）：木立にする
_m = lambda ox, oy, k, L: np.array([(ox + x / k, oy + y / k, r / k) for x, y, r in L])
GROVES0 = _m(720, 540, 3, [(624, 231, 35), (720, 289, 37), (748, 318, 36), (761, 355, 34), (841, 321, 29), (890, 345, 29), (961, 293, 40), (1031, 294, 31), (1070, 351, 21), (452, 356, 44), (575, 388, 30), (411, 503, 28), (526, 508, 31), (620, 540, 42),
                           (665, 540, 42), (570, 577, 33), (822, 480, 32), (888, 505, 42), (928, 540, 20), (1000, 540, 40), (993, 568, 44), (1092, 551, 43), (646, 690, 35), (696, 661, 21)])
GROVES1 = _m(180, 720, 4, [(552, 175, 41), (676, 250, 41), (848, 145, 50), (815, 187, 49), (1008, 186, 54), (815, 272, 38), (700, 290, 40), (770, 320, 34), (975, 310, 40), (1040, 305, 36), (760, 480, 45), (822, 495, 61), (958, 503, 34), (402, 529, 38),
                           (513, 658, 34), (785, 682, 51), (890, 637, 41), (1095, 636, 60), (1030, 670, 37), (250, 420, 58)])


# ------------------------------------------------------------------ 共通の部品
def path(m, T, c, line, half, mat, zf, skip=None, lift=.05, curb=True):
    """園路。line は公園の真ん中（c）からの位置、zf=地面の高さ。skip(x, y) の所には縁石を置かない"""
    P = resample(line, 3.0) + c
    t = unit(np.gradient(P, axis=0))
    P, t = np.vstack([P[0] - t[0] * .3, P, P[-1] + t[-1] * .3]), np.vstack([t[0], t, t[-1]])
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.array([1, 1, .5, 0, -.5, -1, -1]) * half
    G = P[:, None] + n[:, None] * q[:, None]
    z = zf(G[..., 0], G[..., 1]) + lift                   # 横の傾きも地面にそわせる
    z[:, [0, -1]] -= .30                                  # 両わきの側面
    z[[0, -1]] -= .12                                     # 両はしは、となりの舗装の下へもぐらせる
    m.grid(np.dstack([G, z]), T[mat], smooth=False, uv=np.dstack(np.broadcast_arrays(s[:, None], q)))
    if not curb:
        return
    P, t, n, s = P[1:-1], t[1:-1], n[1:-1], s[1:-1]
    for sg in (1, -1):
        E = P + n * sg * (half + .08)
        z0 = zf(*E.T)
        ok = np.ones(len(P), bool) if skip is None else ~skip(*E.T)
        ok = ok[:-1] & ok[1:]
        i = np.where(ok)[0]
        k = len(i)
        side = lambda p, zp: np.column_stack([P + n * sg * p, z0 + zp])
        a, b = half, half + .15
        for A, B in ((side(a, 0), side(a, .15)), (side(a, .15), side(b, .15)), (side(b, .15), side(b, -.30))):
            V = np.stack([A[i], A[i + 1], B[i + 1], B[i]], 1)[:, ::sg]
            uv = np.stack([np.stack([s[i], s[i] * 0], 1), np.stack([s[i + 1], s[i] * 0], 1), np.stack([s[i + 1], s[i] * 0 + .15], 1), np.stack([s[i], s[i] * 0 + .15], 1)], 1)[:, ::sg]
            m.add(V.reshape(-1, 3), np.arange(k * 4).reshape(-1, 4), T["curb"], .9, uv=uv)
        cut = np.stack([side(a, -.05), side(b, -.05), side(b, .15), side(a, .15)], 1)          # とぎれる所の切り口
        on = np.r_[False, ok, False]
        for e, d in ((np.where(on[1:] & ~on[:-1])[0], -sg), (np.where(on[:-1] & ~on[1:])[0], sg)):
            m.add(cut[e][:, ::d].reshape(-1, 3), np.arange(len(e) * 4).reshape(-1, 4), T["curb"], .85)


def bench(m, T, wood=(.62, .50, .40)):
    """背もたれのあるベンチ。前が -y"""
    for x in (-.78, .78):
        m.beam((x, -.20, 0), (x, -.18, .42), .05, .05, T["steel_dark"])
        m.beam((x, .20, 0), (x, .30, .86), .05, .05, T["steel_dark"])
        m.beam((x, -.24, .41), (x, .24, .39), .05, .05, T["steel_dark"])
    for i in range(5):
        m.box((-.95, -.25 + i * .095, .42), (.95, -.25 + i * .095 + .075, .455), T["fence_wood"], np.array(wood) * m.rng.uniform(.88, 1.1), .008)
    for i in range(4):
        z = .54 + i * .095
        y = .235 + (z - .42) * .2
        m.box((-.95, y - .035, z), (.95, y - .008, z + .075), T["fence_wood"], np.array(wood) * m.rng.uniform(.88, 1.1), .008)


def lamp(m, T, H=4.2, arms=2):
    """園内の街灯。細い柱の上で腕が開く"""
    m.tube([(0, 0, z) for z in (0, .4, H * .72)], (.065, .055, .045), T["steel_dark"], 8, tint=(1.5, 1.35, 1.25))
    for s in (1, -1)[:arms]:
        P = catmull([(0, 0, H * .70), (s * .10, 0, H * .80), (s * .42, 0, H * .93), (s * .78, 0, H)], 5)
        m.tube(P, .028, T["steel_dark"], 6, tint=(1.5, 1.35, 1.25))
        m.box((s * .52, -.10, H - .02), (s * 1.02, .10, H + .06), T["steel_dark"], (1.7, 1.55, 1.45), .02)
        m.box((s * .56, -.08, H - .035), (s * .98, .08, H - .018), T["paint"], (.85, .84, .80))
    m.lathe([(0, 0), (.12, 0), (.12, .05), (.07, .10)], T["steel_dark"], (0, 0, 0), 10, tint=1.4)


def litter(m, M, P, z, size=(.04, .09), pals=("leaf_dry", "leaf_rust", "leaf_ochre"), tone=(.42, 1.0)):
    """地面に散る落ち葉"""
    r = m.rng
    k = r.integers(0, len(pals), len(P))
    z = np.broadcast_to(z, (len(P),))
    for i, pal in enumerate(pals):
        g = k == i
        n = int(g.sum())
        leaf_quads(m, M[pal], np.column_stack([P[g], z[g] + r.uniform(.004, .03, n)]), unit(r.normal(0, .38, (n, 3)) + (0, 0, 1)), r.uniform(*size, n), r.uniform(*tone, n))


def stones(m, mat, P, z0, z1, th, tint=1.0, rough=.022):
    """自然な石を積んだ低い壁。P=表の線（進む向きの右が表）、z0・z1=下と上のはしの高さ。上のはしを、石ごとに少しでこぼこさせる"""
    r = m.rng
    P = np.asarray(P, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    z0, z1 = np.broadcast_to(z0, (len(P),)), np.broadcast_to(z1, (len(P),))
    u = [0.0]
    while u[-1] < L[-1] - .25:                            # 石の幅ごとに区切る
        u.append(min(u[-1] + r.uniform(.26, .50), L[-1]))
    u = np.array(u)
    at = lambda c, v: np.interp(c, L, v)
    for a, b in zip(u[:-1], u[1:]):
        p, q = (np.array([at(c, P[:, i]) for i in (0, 1)]) for c in (a, b))
        d = unit(q - p)
        n = np.array([-d[1], d[0]])
        o, h = r.uniform(-rough, rough), r.uniform(-rough, rough) * 1.2
        rampart(m, [p + n * o, q + n * o], (at(a, z0), at(b, z0)), (at(a, z1) + h, at(b, z1) + h), th, mat, mat, m.jitter(.08, .02) * tint, a)


# ------------------------------------------------------------------ 北の入口（石段と車止め）
STRIP = 3.35                                              # 歩道のはしから、広場の石畳まで
HOLE = [walk(1.5, STRIP), walk(21, STRIP), walk(32, STRIP + .2), st(18.55, -.9), st(18.55, RUN + .1), st(2.2, RUN + .1), np.array([-2.9, 13.2]), np.array([-2.72, 12.3]), np.array([-6.7, 12.3]), np.array([-12.0, 13.6]), np.array([-12.0, 9.95]), np.array([-7.5, 8.9]), np.array([-2.25, 7.7])]
BED1 = [(-2.25, 2.9), (-2.25, 7.7), (-7.5, 8.9), (-9.6, 4.0), tuple(walk(-6.2, STRIP))]


def gate(w):
    T, M, c, G = w.T, w.M, w.c["Park"], w.grove()
    S = GATE

    def floor(m):
        front = [HOLE[0], HOLE[1], HOLE[2], st(18.5, -.95), st(11.1, -.66), st(6.95, .02), st(0, 0), (-2.72, 12.3), (-2.25, 11.9), HOLE[12]]
        sheet(m, T["crazy"], front, lambda x, y: x * 0 + .002, 2.0, tint=(1.02, .99, .93))
        side = [(-2.25, 7.7), (-2.25, 11.9), (-2.72, 12.3), (-6.7, 12.3), (-12, 13.6), (-12, 9.95), (-7.5, 8.9)]
        sheet(m, T["paver"], side, lambda x, y: RISE * .8 * smooth(-6.8, -12, x), .9, tint=.62)
        P = resample([(-7.5, 8.9), (-12, 9.95), (-12, 13.6)], .9)            # 芝生とのさかいの石
        z = np.maximum(RISE * .8 * smooth(-6.8, -12, P[:, 0]), rise(*np.array([S.world(*p) for p in P]).T)) + .08
        for i in range(len(P) - 1):
            t = unit(P[i + 1] - P[i]) * .006
            n = np.array([-t[1], t[0]]) * 15
            q = [(*p, -.3) for p in (P[i] + t + n, P[i] + t - n, P[i + 1] - t - n, P[i + 1] - t + n)]
            m.prism(q, (0, 0, float(z[i] + z[i + 1]) / 2 + .3), T["curb"], m.jitter(.06) * .9)
        for x, y0, y1 in ((-2.08, 4.4, 11.7),):           # 排水のみぞ
            for y in np.arange(y0, y1, .5):
                m.box((x - .09, y + .006, -.02), (x + .09, y + .494, .012), T["conc"], m.jitter(.08) * .72, .006)
                m.box((x - .012, y + .04, .010), (x + .012, y + .46, .0135), T["black"])
        m.box((-2.30, 6.95, -.01), (-1.62, 7.75, .014), T["conc"], .50, .01)
        for k in range(9):
            m.box((-2.24, 7.01 + k * .078, .012), (-1.68, 7.045 + k * .078, .018), T["steel_dark"], 1.2)
        m.box((-2.32, 3.55, -.02), (-1.45, 4.75, .010), T["conc"], .80, .01)
        manhole(m, T, (-1.92, 4.15, .012), .31)
    put("Park_Gate_Plaza", c, S, floor, 801, z=LIFT)

    def walkway(m):                                       # 前の歩道（公園の北の辺ぞい）
        e = np.array([walk(s, 0) for s in np.r_[np.arange(-105, 485, 5.0)]])
        s = np.arange(-105, 485, 5.0)
        band = lambda a, b, mat, t, z=.02: m.grid(np.stack([np.column_stack([e + WN * q, np.full(len(e), z)]) for q in (b, a)], 1), T[mat], t, smooth=False, uv=np.stack([np.column_stack([s, np.full(len(s), q)]) for q in (b, a)], 1))
        band(-.95, 3.05, "asphalt", (.90, .98, .87))
        band(3.05, STRIP + .02, "conc", (.80, .77, .72), .024)
        band(-1.0, -.86, "curb", 1.0, .05)
        for s0, s1 in ((9.4, 14.6),):                     # コンクリートを打ちなおした所
            m.add([(*walk(s0, -.86), .026), (*walk(s1, -.86), .026), (*walk(s1 + .5, 3.05), .026), (*walk(s0 + .7, 3.05), .026)], [(0, 1, 2, 3)], T["conc"], (.74, .72, .70))
        manhole(m, T, (*walk(9.5, .85), .030))
        # 車止め：逆さの U 字の管
        d = unit(np.array([.518, .855]))
        q = np.array([d[1], -d[0]])
        for k in range(-3, 31):
            o = np.array([-1.24, 3.53]) + d * 1.2 * k
            a = np.linspace(0, math.pi, 13)
            H, R = .83, .245
            pts = [(*(o - q * R), -.05), (*(o - q * R), H - R), *((*(o - q * R * math.cos(t)), H - R + R * math.sin(t)) for t in a[1:-1]), (*(o + q * R), H - R), (*(o + q * R), -.05)]
            m.tube(pts, .0245, T["steel"], 10, tint=(1.02, 1.0, 1.0))
            for g in (-R, R):
                m.lathe([(.05, 0), (.05, .012), (.025, .014)], T["steel"], (*(o + q * g), .0), 10, tint=.8)
    put("Park_Gate_Walk", c, S, walkway, 802, z=LIFT)

    def stairs(m):
        lite, edge = (1.24, 1.17, 1.10), (1.26, 1.19, 1.11)
        for s0, s1 in ((0.0, 7.33), (10.72, 18.88)):
            for i in range(STEPS):
                q = i * TREAD - (.75 if s0 > 5 else 0) * (1 - i / STEPS)
                a = s0 + (2.25 * q / RUN if s0 < 5 else 0)
                z = RISE * (i + 1) / STEPS
                P = [st(a, q), st(s1, q), st(s1, q + TREAD * 1.7), st(a, q + TREAD * 1.7)]
                m.prism([(*p, z - .16) for p in P], (0, 0, .16), T["conc"], m.jitter(.05) * lite)
                P = [st(a, q - .025), st(s1, q - .025), st(s1, q + .07), st(a, q + .07)]
                m.prism([(*p, z - .05) for p in P], (0, 0, .054), T["conc"], m.jitter(.05) * edge)
        # 石積みの袖壁。段にそって上る
        W = T["rubble_white"]
        q = np.linspace(-.1, RUN + .2, 5)
        up = RISE * np.clip(q / RUN, 0, 1)
        lit, sh = (1.06, 1.02, .95), (.90, .87, .85)
        stones(m, W, [st(7.30, v) for v in q[::-1]], up[::-1] - .15, up[::-1] + .40, .40, tint=lit)
        stones(m, W, [st(6.92, -.12), st(11.2, -.72)], -.05, .44, .42, tint=lit)
        stones(m, W, [st(10.75, v) for v in q], up - .15, up + .36, .36, tint=lit)
        stones(m, W, [st(18.85, v) for v in q[::-1]], up[::-1] - .15, up[::-1] + .48, .45, tint=lit)
        P = np.array([st(18.45, -.95), walk(33, 4.35), walk(40, 4.15), walk(60, 4.1)])
        stones(m, W, P, -.05, .50, .42, tint=lit)
        # 左の植えます（奥）：石垣と、はしの大きな石
        stones(m, W, [(-12.2, 13.7), (-6.7, 12.3), (-3.45, 12.3)], -.05, (1.75, .56, .56), .42, tint=sh)
        m.box((-3.45, 12.22, -.05), (-2.66, 13.1, .60), W, np.array(sh) * 1.08, .07)
        stones(m, W, [st(-.05, 0), st(1.05, RUN * .5), st(2.2, RUN + .1)][::-1], (1.55, .7, -.1), (RISE + .3, 1.2, .55), .4, tint=sh)
        # 低い手すり
        for x in (-6.0, -4.55, -3.05):
            m.rod((x, 11.2, 0), (x, 11.2, .44), .022, T["steel_dark"], 8, tint=1.5)
        m.tube([(-6.6, 11.2, .44), (-3.05, 11.2, .44), (-2.92, 11.2, .36)], .024, T["steel_dark"], 8, tint=1.5)
        # 左手前の植えます：厚い石の縁
        r = m.rng
        P = np.vstack([BED1, BED1[:1]])
        for a, b in zip(P[:-1], P[1:]):
            L = math.dist(a, b)
            t = unit(b - a)
            n = np.array([-t[1], t[0]])
            k = max(1, int(round(L / 1.45)))
            for i in range(k):
                m.frame((*(a + t * L * i / k), 0), (*t, 0), (*n, 0))
                m.box((.008, -.0, -.05), (L / k - .008, .80 + r.uniform(-.05, .03), .38 + r.uniform(-.012, .012)), T["rock"], m.jitter(.12) * (.74, .72, .74), .05)
        m.world()
    put("Park_Gate_Stone", c, S, stairs, 803, z=LIFT)

    def soil(m):                                          # 植え込みの土と落ち葉
        r = m.rng
        A = np.array(BED1)
        cc = A.mean(0)
        In = cc + (A - cc) * .80
        sheet(m, T["yard"], In, lambda x, y: x * 0 + .335 + .02 * np.sin(x * 3) * np.cos(y * 2.6), .6, tint=(.62, .50, .40), skirt=0)
        Is = np.array([st(7.2, .2), st(10.9, -.3), st(10.9, RUN + .1), st(7.2, RUN + .1)])
        f = lambda x, y: RISE * np.clip(((x - A0[0]) * SU[0] + (y - A0[1]) * SU[1]) / RUN, .15, 1) + .06
        sheet(m, T["yard"], Is, f, .6, tint=(.78, .60, .46), skirt=0)
        m.prism([(*st(*p), RISE - .4) for p in ((7.95, RUN + .04), (11.3, RUN + .04), (11.3, RUN + .20), (7.95, RUN + .20))], (0, 0, .50), T["curb"], .9)
        for Q, zf, n in ((In, lambda x, y: x * 0 + .35, 2600), (Is, f, 2600)):
            p = r.uniform(Q.min(0), Q.max(0), (n * 2, 2))
            p = p[inside(Q, p)]
            litter(m, M, p, zf(p[:, 0], p[:, 1]), (.035, .075), ("leaf_rust", "leaf_ochre", "leaf_dry"))
        n = 260                                           # 石畳のところどころにも
        p = np.column_stack([r.uniform(-2, 8, n), r.uniform(4, 22, n)])
        p = p[inside(np.array(HOLE), p)]
        litter(m, M, p, .006, (.03, .06))
    put("Park_Gate_Soil", c, S, soil, 804, z=LIFT)

    def green(m):                                         # 刈り込んだ生け垣と、丸い低木
        k = .5 if w.draft else 1.0
        mix = (("leaf_green", .45), ("leaf_olive", .55))
        H = lambda a, b, wd, z0, z1, n, sz=.060, tn=.66: clip_hedge(m, M, T, a, b, wd, z0, z1, int(n * k), sz, mix, tn)
        H((1.05, 22.75), (4.35, 22.35), 1.6, .40, 1.66, 17000)
        H((-2.4, 26.6), (1.2, 25.0), 1.2, (1.35, .95), (2.15, 1.85), 9000)
        H((-5.0, 28.2), (-2.3, 27.0), 1.2, 1.6, 2.35, 6000)
        H((-10.6, 23.6), (-6.4, 25.6), 1.1, 1.65, 2.25, 6000)
        clip_hedge(m, M, T, (-19.0, 21.5), (-9.4, 21.0), 1.6, 1.6, 2.9, int(9000 * k), .10, (("leaf_deep", 1.0),), .34, .12)
        H((2.6, 33.0), (8.4, 34.2), 1.4, (1.6, .9), (2.65, 2.25), 12000)
        H((8.0, 31.9), (14.7, 37.4), 1.5, (.8, .45), (2.1, 1.85), 15000)
        topiary(m, M, T, np.array([-4.03, 13.15, .28]), CLIP["round"], int(15000 * k), .055, (("leaf_olive", .75), ("leaf_green", .25)), .68, .05, (.93, .90))
        topiary(m, M, T, np.array([15.9, 38.6, .3]), CLIP["round"], int(5000 * k), .07, mix, .62)
        H(walk(47, 4.9), walk(84, 4.9), 1.1, .4, 1.6, 9000, .11)
    put("Park_Gate_Hedges", c, S, green, 805, z=LIFT)

    def plane(m):                                         # 右手前のプラタナス。まだらにはげた白い幹、こぶ、切り戻した枝
        r = m.rng
        P = catmull([(3.24, 5.10, -.2), (3.21, 5.12, .25), (3.17, 5.15, 1.4), (3.22, 5.18, 2.9), (3.19, 5.20, 4.4), (3.25, 5.23, 5.6)], 14)
        rad = np.interp(np.linspace(0, 1, len(P)), (0, .07, .16, .4, 1), (.36, .29, .235, .215, .15)) * (1 + .05 * np.sin(np.linspace(0, 40, len(P))))
        dark = np.interp(P[:-1, 2], (.05, .8), (.50, .92))
        m.tube(P, rad, T["bark_plane"], 26, tint=np.repeat(dark, 26)[:, None] * (1.0, .98, .96))
        for z, a, u in ((.62, 4.1, .15), (.95, 3.5, .10), (1.38, 4.5, .11), (1.80, 3.7, .10), (2.12, 4.9, .09), (2.45, 4.0, .12), (2.85, 3.4, .09), (3.15, 4.6, .11), (3.6, 4.0, .10)):
            n = np.array([math.cos(a), math.sin(a), 0])   # 枝を落としたあとのこぶ
            c0 = np.array([np.interp(z, P[:, 2], P[:, i]) for i in (0, 1, 2)])
            m.frame(c0 + n * (np.interp(z, P[:, 2], rad) - .03), (-n[1], n[0], 0), None, n)
            m.lathe([(x * u, y * u) for x, y in ((1.5, .05), (1.1, .34), (.75, .46), (.5, .44))], T["bark_plane"], (0, 0, 0), 14, tint=(.60, .55, .49))
            m.lathe([(x * u, y * u) for x, y in ((.5, .44), (.28, .30), (0, .26))], T["bark"], (0, 0, 0), 12, tint=.55)
        m.world()
        for i in range(7):
            a = i * .9 + r.uniform(0, .4)
            q = P[-1 - (i % 3) * 8]
            grow(m, T["bark_plane"], q, (math.cos(a), math.sin(a), .75), 1.5, .075, 3, .06, .12, .5, .008, (2, 2), 5, (.3, .7))
        V = np.vstack([v for v, _ in m.V])
        V = V[V[:, 2] > 4.8]
        q = V[r.integers(0, len(V), 260)] + r.normal(0, .1, (260, 3))
        leaf_quads(m, M["leaf_ochre"], q, unit(r.normal(0, 1, (260, 3)) + (0, 0, .4)), r.uniform(.10, .2, 260), r.uniform(.4, .9, 260), droop=.8)
        # 植えますの白い縁石、支えの杭、根もとの草
        E = np.array([(2.28, 4.98), (2.78, 6.05), (3.60, 6.72), (4.5, 6.9), (4.7, 3.9), (2.95, 4.36)])
        for a, b in zip(E, np.roll(E, -1, 0)):
            m.beam((*a, .06), (*(b + unit(b - a) * .05), .06), .12, .16, T["conc"], (1.12, 1.10, 1.06))
        cc = E.mean(0)
        sheet(m, T["yard"], cc + (E - cc) * .94, lambda x, y: x * 0 + .075, .5, tint=(.7, .62, .46), skirt=0)
        g = r.uniform(E.min(0), E.max(0), (2600, 2))
        g = g[inside(cc + (E - cc) * .9, g)]
        grass_blades(m, M["leaf_olive"], np.column_stack([g, np.full(len(g), .07)]), r.uniform(.04, .13, len(g)), .010, .5, (.3, .9), .5)
        m.tube([(2.73, 5.06, 0), (2.76, 5.06, 1.08)], .044, T["fence_wood"], 10, tint=(1.7, 1.75, 1.7))
        m.tube([(3.7, 5.65, 0), (3.7, 5.65, 1.08)], .044, T["fence_wood"], 10, tint=(1.3, 1.2, 1.05))
        m.tube([(2.68, 5.02, .93), (3.0, 5.42, .92), (3.8, 5.70, .95)], .036, T["fence_wood"], 8, tint=(1.0, .95, .9))
        m.tube([(2.70, 5.02, .92), (2.98, 4.92, .94), (3.3, 4.90, .95)], .012, T["black"], 6)
    put("Park_Gate_Plane_Tree", c, S, plane, 806, z=LIFT)

    def lamps(m):
        m.frame((-.32, 24.2, RISE), (1, 0, 0))
        lamp(m, T, 4.15)
        m.world()
        pole(m, T, 9.3, 17.1, 0, 10.5, 2, True, .3)
        for s0 in np.arange(34, 80, 2.0):                 # 奥の車道ぎわのさく
            a, b = walk(s0, -.72), walk(s0 + 2, -.72)
            for z in (.35, .55, .75):
                m.rod((*a, z), (*b, z), .022, T["steel_dark"], 5, tint=1.6)
            m.rod((*a, 0), (*a, .80), .035, T["steel_dark"], 6, tint=1.6)
    put("Park_Gate_Things", c, S, lamps, 807, z=LIFT)

    z = lambda x, y: float(rise(*S.world(x, y))) + LIFT
    for i, (k, x, y, s, a) in enumerate((("holly", -3.95, 6.25, 1.05, .4), ("holly", -5.7, 10.9, 1.05, 2.0), ("holly", -7.6, 14.6, 1.1, 1.1), ("holly", -10.2, 11.0, 1.15, 3.0), ("holly", -4.9, 1.5, 1.15, 1.4), ("holly", -7.4, -1.6, 1.25, 2.6),
                                         ("ever_0", -13.0, 8.2, .95, .8), ("ever_1", -17.5, 13.5, .9, 2.0), ("ever_2", -11.0, 19.0, .95, .2), ("ever_0", -14.5, 25.0, .9, 1.4), ("ever_1", -21.0, 22.0, .95, .2), ("ever_2", -19.0, 31.0, 1.1, 2.9), ("elm_0", -4.35, 27.4, 1.0, .6), ("elm_1", -9.9, 39.5, 1.35, 2.2),
                                         ("maple_2", -1.75, 26.4, .70, .3), ("maple_0", 1.75, 26.3, .66, 1.2), ("ever_1", 4.6, 36.5, .92, .2), ("ever_0", 8.0, 36.0, .98, 1.8), ("ever_1", 10.6, 40.0, .92, 2.4), ("maple_2", 14.2, 40.5, 1.62, 1.0),
                                         ("ever_0", 6.4, 43.0, 1.05, 3.1), ("ever_2", 1.0, 41.0, .95, .9), ("ever_1", 15.6, 47.0, .95, .9), ("rust_1", -7.4, 36.0, .8, .9), ("yellow_1", -6.6, 46.0, .8, 1.9), ("keyaki_1", 0.4, 45.5, .85, .5),
                                         ("maple_0", -12.4, 52.0, .8, 0), ("keyaki_3", -17.5, 36.0, .9, .3), ("rust_0", -13.6, 30.0, .8, .3), ("ever_2", -15.0, 20.0, .9, .3), ("cherry_0", -20.0, 27.0, 1.0, .7))):
        zz = .36 + LIFT if y < 7 else z(x, y)
        G.copy(k, "Park_Gate_Tree_%02d_%s" % (i, k), c, S, x, y, zz, a, s)


# ------------------------------------------------------------------ 石畳の園路
CL = [(-2.0, -6), (-2.3, 0), (-2.5, 2.5), (-2.9, 4.73), (-4.2, 7.6), (-6.4, 12.3), (-8.2, 17.8), (-10.2, 27), (-10.8, 35.6), (-9.0, 44.4), (-3.9, 53.2), (4.9, 61.2), (14.2, 65.7)]      # 左の縁石
CR = [(15.8, 8.27), (12, 8.2), (8, 8.1), (5.17, 8.08), (3.11, 8.65), (1.28, 10.7), (-.6, 15.2), (-2.5, 21), (-3.7, 26.7), (-4.6, 33.3), (-3.4, 41), (1.0, 48.0), (8.0, 55.0), (16.8, 60.2)]      # 右の縁石
MID = catmull([(1.0, -6), (.9, -1), (.2, 4.5), (-2.6, 12.0), (-4.6, 17.2), (-6.9, 27), (-7.7, 34.6), (-6.2, 42.6), (-1.4, 50.6), (6.4, 58.2), (15.5, 62.9), (24, 66.4)], 8)


def bed(w):
    """石畳の道が左へ曲がる所"""
    T, M, c, G = w.T, w.M, w.c["Park"], w.grove()
    S, Z = PATH, LIFT + RISE
    L, R = catmull(CL, 6), catmull(CR, 6)

    def pave(m):
        def uv_sheet(ring, z):
            sheet(m, T["park_stone"], ring, lambda x, y: x * 0 + z, 1.1, edge=1.0, skirt=.30)
            f, mat, t, sm, _ = m.F.pop()
            V = m.V[-1][0][:, :2]
            d, s = near_arc(MID, V)
            k = np.column_stack([s, d])
            m.F.append((f, mat, t, sm, k[f - (m.nv - len(V))]))
        i = np.clip((L[:, 1] - 2) / 16, 0, 1)
        n = lambda P: np.stack([-unit(np.gradient(P, axis=0))[:, 1], unit(np.gradient(P, axis=0))[:, 0]], 1)
        a = L - n(L) * ((1.25 - 1.0 * i) * np.clip((L[:, 1] + 5) / 7, 0, 1))[:, None]      # 縁石と石のあいだは、落ち葉のたまった土
        b = R + n(R) * (np.interp(R[:, 1], (8, 11, 24), (.42, .62, .30)) * np.clip((15.8 - R[:, 0]) / 5, 0, 1))[:, None]
        uv_sheet([*a, *b[::-1], (15.8, 1.63), (9.5, -.6), (5.0, -3.5), (4.0, -6)], .035)
    put("Park_Path_Stones", c, S, pave, 811, z=Z)

    def curbs(m):
        for P, sg in ((L, 1), (R, -1)):
            Q = resample(P, .8)
            t = unit(np.gradient(Q, axis=0))
            n = np.stack([-t[:, 1], t[:, 0]], 1) * sg
            for i in range(len(Q) - 1):
                k = m.jitter(.07, .02) * (.98, .98, .98)
                a, b = Q[i] + t[i] * .006, Q[i + 1] - t[i + 1] * .006
                v = [(*a, -.05), (*b, -.05), (*(b + n[i + 1] * .15), -.05), (*(a + n[i] * .15), -.05)]
                m.prism(v if sg > 0 else v[::-1], (0, 0, .175), T["curb"], k)
    put("Park_Path_Curbs", c, S, curbs, 812, z=Z)

    def leaves(m):
        r = m.rng
        k = .4 if w.draft else 1.0
        LP, RP = np.array(L), np.array(R)
        pinks = ("leaf_rust", "leaf_dry", "leaf_ochre", "leaf_rust")

        def band(P, side, lo, hi, n, sz, ymax, z):
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            u = r.random(int(n * 4)) * s[-1]
            q = np.column_stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])])
            t = unit(np.gradient(P, axis=0))
            t = np.column_stack([np.interp(u, s, t[:, 0]), np.interp(u, s, t[:, 1])])
            o = lo + (hi - lo) * r.random(len(u)) ** 1.6
            q = q + np.column_stack([-t[:, 1], t[:, 0]]) * (o * side)[:, None]
            g = (q[:, 1] < ymax) & (q[:, 1] > 1.5) & (r.random(len(u)) < 9 / np.maximum(q[:, 1], 5))
            litter(m, M, q[g][:int(n)], z, sz, pinks)
        band(LP, -1, .0, 1.35, 9000 * k, (.05, .11), 22, .012)            # 左の縁石の内がわ
        band(LP, 1, .16, 7.0, 15000 * k, (.05, .11), 26, .010)            # 左の芝生
        band(RP, 1, .0, .75, 5000 * k, (.05, .10), 20, .012)              # 右の縁石の手前
        band(RP, -1, .16, 2.6, 9000 * k, (.05, .11), 22, .012)            # 低木の足もと
        n = int(500 * k)
        p = np.column_stack([r.uniform(-6, 6, n), r.uniform(3.5, 22, n)])
        d, _ = near_arc(MID, p)
        litter(m, M, p[np.abs(d) < 3.2], .045, (.035, .075), pinks)
        p = np.column_stack([r.uniform(-4, 28, 9000), r.uniform(10, 40, 9000)])
        rr = np.array([p[:, 0] > np.interp(p[:, 1], RP[::-1, 1] if RP[0, 1] > RP[-1, 1] else RP[:, 1], RP[:, 0] if RP[0, 1] < RP[-1, 1] else RP[::-1, 0]) + 1.0])[0]
        litter(m, M, p[rr][:int(5000 * k)], .012, (.08, .16), pinks)
        q = np.column_stack([r.uniform(-20, -6, int(9000 * k)), r.uniform(8, 34, int(9000 * k)), np.full(int(9000 * k), .0)])
        q = q[q[:, 0] < np.interp(q[:, 1], LP[:, 1][:60], LP[:, 0][:60]) - .3]
        grass_blades(m, M["leaf_dry"], q, r.uniform(.03, .10, len(q)), .012, .5, (.4, 1.0), .5, seg=2)
    put("Park_Path_Leaves", c, S, leaves, 813, z=Z)

    def camellia(m):
        r = m.rng
        k = .4 if w.draft else 1.0
        for i, (x, y, a, h) in enumerate(((-.2, 21.0, 1.0, 1.02), (.55, 19.0, 1.05, 1.06), (1.25, 17.0, 1.05, 1.08), (2.1, 15.2, 1.05, 1.08), (3.0, 13.9, 1.0, 1.06), (4.3, 13.1, 1.0, 1.02), (-1.0, 19.8, .86, .98), (-.35, 17.9, .96, 1.04), (.25, 16.1, 1.0, 1.08), (.95, 14.6, 1.02, 1.08), (1.75, 13.4, 1.04, 1.12), (2.65, 12.6, 1.02, 1.08), (3.60, 12.15, .98, 1.06), (5.25, 10.95, .92, .98), (7.05, 11.75, .96, 1.06), (8.6, 12.0, 1.0, 1.04), (10.2, 12.2, 1.0, 1.05), (12.0, 12.5, 1.0, 1.0), (7.9, 13.2, 1.0, 1.04), (9.6, 13.5, 1.0, 1.05), (11.4, 13.7, 1.0, 1.05))):
            n = int((5200 if y < 16 else 3400) * k)
            prof = [(-.02, .30), (.10, .74), (.35, .98), (.62, 1.0), (.84, .82), (.97, .46), (1.02, .05)]
            topiary(m, M, T, np.array([x, y, 0]), [(u * h, v * a) for u, v in prof], int(n * 1.5), .080, (("leaf_deep", .75), ("leaf_green", .25)), .60, .13)
            for _ in range(5 if y < 16 else 2):           # 赤い花
                t, e = r.uniform(3.4, 6.0), r.uniform(.1, .9)
                p = np.array([x + a * 1.02 * math.cos(t) * math.cos(e), y + a * 1.02 * math.sin(t) * math.cos(e), h * .5 + h * .56 * math.sin(e)])
                for _ in range(6):
                    q = r.normal(0, 1, 3)
                    leaf_quads(m, T["paint"], (p + q * .016)[None], unit(p - (x, y, h * .4) + q * .5)[None], np.array([.055]), np.array([.72]))
                    f, mat, _, sm, u = m.F.pop()
                    m.F.append((f, mat, np.tile((.70, .06, .10), (len(f), 1)), sm, u))
    put("Park_Path_Camellias", c, S, camellia, 814, z=Z)

    def branch(m):                                        # 左上から手前へのびる枝
        r = m.rng
        P = catmull([(-6.4, 7.0, 2.2), (-5.2, 7.1, 2.72), (-4.0, 7.15, 3.15), (-3.0, 7.2, 3.42), (-2.0, 7.25, 3.40), (-1.0, 7.2, 3.36), (.1, 7.1, 3.58)], 5)
        rad = np.interp(np.linspace(0, 1, len(P)), (0, .4, 1), (.085, .045, .010))
        m.tube(P, rad, T["bark"], 9, tint=.40)
        for i in range(4, len(P) - 1, 2):
            for up in (.9, -.1)[:1 + (i % 4 == 0)]:
                d = unit(P[i + 1] - P[i]) + (0, r.normal(0, .5), up * r.uniform(.4, 1.0))
                grow(m, T["bark"], P[i], d, r.uniform(.55, .95), rad[i] * .55, 3, .07, .17, .8, .0028, (2, 2), 5, (.3, .75))
        for k, (n, lo, hi) in {"leaf_autumn": (900, (-6.2, 6.5, 3.3), (-3.2, 8.6, 5.0)), "leaf_olive": (2200, (-6.6, 7.4, 3.0), (-2.6, 9.6, 5.2)), "leaf_ochre": (700, (-6.4, 6.6, 2.9), (-3.6, 8.4, 4.4))}.items():
            q = r.uniform(lo, hi, (n, 3))
            q = q[np.sin(q[:, 0] * 2.4 + q[:, 2] * 1.9) + np.cos(q[:, 1] * 2.1 - q[:, 2] * 2.7) > -.15]
            leaf_quads(m, M[k], q, unit(r.normal(0, .8, q.shape) + (0, 0, .5)), r.uniform(.05, .10, len(q)), r.uniform(.25, .95, len(q)), droop=.7)
    put("Park_Path_Branch", c, S, branch, 815, z=Z)

    def things(m):
        for x, y, a in ((-11.6, 24.4, 1.10), (-12.6, 27.0, 1.10)):
            m.frame((x, y, 0), (math.cos(a), math.sin(a), 0))
            bench(m, T)
        m.world()
        m.tube(catmull([(-12.4, 32, 0), (-12.4, 32, 6.2), (-12.25, 32, 7.4), (-11.8, 31.8, 8.1)], 6), (.085), T["steel_dark"], 8, tint=(1.5, 1.2, 1.15))
        m.box((-11.9, 31.6, 8.06), (-11.2, 31.9, 8.16), T["steel_dark"], 1.5, .02)
        m.box((-3.75, 6.4, -.02), (-3.2, 7.5, .06), T["conc"], .7, .02)
    put("Park_Path_Things", c, S, things, 816, z=Z)

    rows = [("column", 1.72, 16.3, 1.02, .3), ("tier", 4.95, 13.4, 1.0, 1.0), ("round", .40, 18.6, 1.42, 0), ("ever_2", 6.6, 30.5, .54, .5),
            ("tall_0", 5.15, 17.6, 1.0, .4), ("tall_1", 2.5, 25.0, 1.06, 1.4), ("tall_0", -1.6, 33.0, .95, 2.6), ("tall_1", 7.6, 33.0, 1.0, .2), ("ever_1", 2.4, 41.0, 1.05, 1.0),
            ("elm_1", 7.95, 17.4, .88, 2.0), ("elm_0", 13.8, 25.0, .95, 1.0), ("maple_1", 11.6, 24.0, 1.22, .3), ("maple_1", 17.4, 21.0, 1.20, 1.2), ("maple_1", 17.0, 30.0, 1.25, 2.2),
            ("maple_2", 13.0, 52.0, 1.35, .3), ("maple_2", 19.0, 57.0, 1.4, 2.3), ("maple_2", 25.5, 50.0, 1.3, 1.3), ("maple_2", 31.0, 58.0, 1.4, .8), ("maple_0", 24.0, 66.0, 1.3, .8), ("maple_2", 38.0, 52.0, 1.3, .1), ("maple_2", 9.0, 71.0, 1.4, 2.0),
            ("cherry_0", -13.0, 22.8, 1.30, .5), ("keyaki_2", -15.4, 29.2, .82, 1.0), ("yellow_1", -14.0, 32.8, .92, 2.0), ("maple_1", -18.4, 28.0, .85, 2.0), ("ever_0", -19.6, 21.0, 1.0, .1), ("ever_1", -23.0, 30.0, 1.0, .9), ("holly", -6.7, 5.6, 1.2, .5), ("ever_0", -10.2, 10.0, .95, .5), ("ever_2", -11.2, 14.6, 1.05, 1.5), ("ever_0", -15.5, 18.6, .95, 1.3),
            ("elm_1", -13.4, 40.6, .92, .8), ("elm_0", -12.1, 41.8, .78, 2.0), ("cherry_1", -13.0, 48.0, 1.15, .3), ("elm_1", -9.6, 53.0, .95, 1.6), ("elm_0", -4.6, 61.0, .85, .2), ("cherry_2", -16.0, 55.0, 1.2, 1.0), ("cherry_0", 3.0, 68.0, 1.1, 1.0),
            ("tall_0", -20.0, 44.0, 1.05, 1.2), ("tall_1", -24.0, 52.0, 1.1, .2), ("tall_0", -17.0, 63.0, 1.15, 2.2), ("tall_1", -9.0, 70.0, 1.2, 1.7), ("tall_0", 0, 78.0, 1.2, .6), ("ever_1", -14.0, 77.0, 1.35, .6), ("ever_1", 7.0, 82.0, 1.35, 1.6), ("tall_1", 15.0, 76.0, 1.15, .4),
            *((("elm_0", "tall_1", "keyaki_2", "ever_1", "tall_0", "elm_1", "rust_0")[i % 7], -44 + (i * 7.3) % 47, 58 + (i * 11.9) % 46, 1.15 + .3 * ((i * 5) % 4) / 4, i * 1.3) for i in range(46)), ("rust_1", -18.0, 36.0, .9, .4), ("cherry_2", -21.0, 38.0, 1.2, 1.4), ("keyaki_3", -27.0, 40.0, .9, 2.4), ("ever_2", -28.0, 24.0, 1.1, 2.4), ("keyaki_0", -26.0, 16.0, .9, 1.4), ("ever_1", -31.0, 34.0, 1.1, 1.4)]
    street.strew("Park_Path_Trees", c, G.c, np.array([(*S.world(x, y), S.z + Z - .06) for _, x, y, _, _ in rows]), [G[k] for k, *_ in rows], [S.a - math.pi / 2 + a for *_, a in rows], [s for *_, s, _ in rows])


def near_arc(line, p):
    """点 p の、線からの（左が + の距離、線の始まりからの長さ）"""
    line, p = np.asarray(line, float), np.asarray(p, float)
    best, d, s, t0 = np.full(len(p), 1e9), np.zeros(len(p)), np.zeros(len(p)), 0.0
    for a, b in zip(line[:-1], line[1:]):
        L = math.dist(a, b)
        e = (b - a) / L
        t = np.clip((p - a) @ e, 0, L)
        q = p - a - t[:, None] * e
        r = np.linalg.norm(q, axis=1)
        k = r < best
        best[k], s[k] = r[k], t0 + t[k]
        d[k] = (r * np.where(e[0] * q[:, 1] - e[1] * q[:, 0] >= 0, 1, -1))[k]
        t0 += L
    return d, s


# ------------------------------------------------------------------ 公園の全体
def plant(w, name, Q, zf, groves, clear, n_open, seed, belt=16.0):
    """木立・まばらな木・ふちの木の帯。clear(x, y, 余裕) の所はよける"""
    G, r = w.grove(), np.random.default_rng(seed)
    keys, share = zip(*WINTER)
    share = np.array(share) / sum(share)
    P = []
    for gx, gy, gr in groves:
        o, R = tm.px(gx, gy), gr * tm.S
        n = int(math.pi * R * R / 62)
        a, q = r.uniform(0, 2 * math.pi, n), R * np.sqrt(r.random(n))
        P.append(o + np.column_stack([np.cos(a) * q, np.sin(a) * q]))
    lo, hi = Q.min(0), Q.max(0)
    P.append(r.uniform(lo, hi, (n_open, 2)))
    e = r.uniform(lo, hi, (n_open * 14, 2))
    d = depth(Q, *e.T)
    P.append(e[(d > 3) & (d < belt)][:int(n_open * 1.6)])
    P = np.vstack(P)
    P = P[(depth(Q, *P.T) > 3.0) & ~clear(P[:, 0], P[:, 1], 1.6)]
    keep = np.ones(len(P), bool)                          # 近すぎる木をはぶく
    cell = {}
    for i, (x, y) in enumerate(P):
        k = int(x // 5.5), int(y // 5.5)
        if any((x - a) ** 2 + (y - b) ** 2 < 30 for u in (-1, 0, 1) for v in (-1, 0, 1) for a, b in cell.get((k[0] + u, k[1] + v), ())):
            keep[i] = False
        else:
            cell.setdefault(k, []).append((x, y))
    P = P[keep]
    v = tm.noise(P[:, 0], P[:, 1], 90, seed)              # 同じ種類がまとまって生える
    pick = r.choice(len(keys), len(P), p=share)
    ever = np.array([i for i, k in enumerate(keys) if k.startswith("ever")])
    pick = np.where((v > .15) & (r.random(len(P)) < .7), r.choice(ever, len(P)), pick)
    ids = np.array([G[k] for k in keys])[pick]
    street.strew("Park_Trees_" + name, w.c["Park"], G.c, np.column_stack([P, zf(*P.T) - .08]), ids, r.uniform(0, 6.28, len(P)), r.uniform(.75, 1.2, len(P)), .35)
    return len(P) + woods(w, name, Q, zf, clear, cell, seed + 1)


# 木立の奥にまぜる割合。葉のある木が多い
DEEP = (("ever_0", .24), ("ever_1", .20), ("ever_2", .13), ("tall_0", .07), ("tall_1", .05), ("rust_0", .05), ("rust_1", .04), ("yellow_1", .05), ("maple_1", .04), ("maple_2", .05), ("keyaki_1", .04), ("elm_0", .04))


def woods(w, name, Q, zf, clear, cell, seed, step=8.5):
    """芝生の間の、こんもりした林。参考画像に写る向きには植えない"""
    G, r = w.grove(), np.random.default_rng(seed)
    x, y = (q.ravel() for q in np.meshgrid(*(np.arange(a, b, step) for a, b in zip(Q.min(0), Q.max(0)))))
    x, y = x + r.uniform(-.42, .42, len(x)) * step, y + r.uniform(-.42, .42, len(x)) * step
    k = (depth(Q, x, y) > 5.0) & (tm.noise(x, y, 105, seed) + .5 * tm.noise(x, y, 42, seed + 1) > .02) & ~clear(x, y, 3.0)
    for S in (GATE, PATH):
        u, v = S.local(x, y)
        k &= ~((v > -20) & (v < 270) & (np.abs(u) < 34 + .75 * np.maximum(v, 0)))
    k[k] = [not any((a - p) ** 2 + (b - q) ** 2 < 30 for u in (-1, 0, 1) for v in (-1, 0, 1) for a, b in cell.get((int(p // 5.5) + u, int(q // 5.5) + v), ())) for p, q in zip(x[k], y[k])]
    keys, share = zip(*DEEP)
    ids = np.array([G[i] for i in keys])[r.choice(len(keys), k.sum(), p=np.array(share) / sum(share))]
    street.strew("Park_Woods_" + name, w.c["Park"], G.c, np.column_stack([x[k], y[k], zf(x[k], y[k]) - .08]), ids, r.uniform(0, 6.28, k.sum()), r.uniform(.75, 1.15, k.sum()), .35)
    return int(k.sum())


def furniture(w):
    if not hasattr(w, "F"):
        T = w.T
        K = w.F = street.Kit("Town_Park_Kit")
        K.add("bench", lambda m: bench(m, T), 851)
        K.add("lamp", lambda m: lamp(m, T), 852)

        def hedge(m):
            m.hedge((-1.3, 0), (1.3, 0), .8, 0, .95, w.M["leaf_green"], 130 if w.draft else 260, .10, .6, T["green"])
        K.add("hedge", hedge, 853)
    return w.F


def along(line, step, off, start=0.0):
    """線にそって step ごとに、横へ off ずらした点と、線の向き"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    u = np.arange(start, s[-1], step)
    p = np.column_stack([np.interp(u, s, line[:, i]) for i in (0, 1)])
    t = unit(np.column_stack([np.interp(u, s, g) for g in unit(np.gradient(line, axis=0)).T]))
    return p + np.column_stack([-t[:, 1], t[:, 0]]) * off, np.arctan2(t[:, 1], t[:, 0])


def dress(w, name, c, zf, walks, clear, Q, gaps=()):
    """園路ぞいのベンチと街灯、ふちの生け垣。gaps=生け垣をあける所"""
    K = furniture(w)
    P, I, A = [], [], []
    for _, line, half, _ in walks:
        for key, step, off, start, turn in (("lamp", 26.0, half + .7, 9.0, math.pi / 2), ("bench", 52.0, half + .95, 22.0, 0.0), ("bench", 52.0, -half - .95, 48.0, math.pi)):
            p, a = along(line, step, off, start)
            p = p + c
            ok = ~clear(p[:, 0], p[:, 1], 0.0)
            P.append(p[ok])
            A.append(a[ok] + turn)
            I.append(np.full(ok.sum(), K[key]))
    P, I, A = np.vstack(P), np.concatenate(I), np.concatenate(A)
    street.strew("Park_Furniture_" + name, w.c["Park"], K.c, np.column_stack([P, zf(*P.T) + .02]), I, A)
    R = tm.inset(Q, np.full(len(Q), 1.2))                 # ふちの生け垣。入口はあけておく
    p, a = along(resample(np.vstack([R, R[:1]]), 2.55), 2.55, 0.0)
    ends = np.array([q + c for _, l, _, _ in walks for q in (l[0], l[-1])] + [np.array(g, float) for g in gaps])
    ok = np.min(np.linalg.norm(p[:, None] - ends[None], axis=2), axis=1) > 6.5
    if name == "Central":                                 # 北の辺は、歩道の奥に石積みと生け垣がある
        ok &= p[:, 1] < C0[1] + 429
    street.strew("Park_Hedge_" + name, w.c["Park"], K.c, np.column_stack([p[ok], zf(*p[ok].T) - .05]), K["hedge"], a[ok])


def on_walks(walks, c, x, y, pad):
    p = np.column_stack([np.ravel(x), np.ravel(y)]) - c
    hit = np.zeros(len(p), bool)
    for _, line, half, _ in walks:
        q = resample(line, 6.0)
        lo, hi = q.min(0) - 8, q.max(0) + 8
        k = np.where(((p > lo) & (p < hi)).all(1))[0]
        if len(k):
            hit[k] |= near(q, p[k], False) < half + pad
    return hit.reshape(np.shape(x))


def central(w):
    """三咲中央公園"""
    T, c = w.T, w.c["Park"]
    pond, plaza = POND + C0, PLAZA + C0

    def clear(x, y, pad):
        x, y = np.asarray(x, float), np.asarray(y, float)
        u, v = GATE.local(x, y)
        hit = (np.abs(u - 2) < 23 + pad) & (v > -14) & (v < 54 + pad)
        u, v = PATH.local(x, y)
        hit |= (u > -33 - pad) & (u < 40 + pad) & (v > -8 - pad) & (v < 84 + pad)
        hit |= np.hypot(x - plaza[0], y - plaza[1]) < PLAZA_R + 3 + pad
        p = np.column_stack([x.ravel(), y.ravel()])
        hit |= (inside(pond, p) | (near(pond, p) < 4 + pad)).reshape(x.shape)
        return hit | on_walks(WALKS, C0, x, y, pad)

    def lawn(m):
        hole = np.array([GATE.world(*p) for p in HOLE])
        sheet(m, T["park_lawn"], Q0, top, 7.0, [hole, pond], edge=4.0, more=slopes(WALKS, C0, Q0))
    make("Park_Lawn", c, lawn, 821)

    def walks(m):
        def skip(line):
            others = [q for q in WALKS if q[1] is not line]

            def f(x, y):
                u, v = PATH.local(x, y)
                at = np.column_stack([u, v])
                ring = np.array([*CL, *CR[::-1], (15.8, 1.63), (4.0, -6)])
                return on_walks(others, C0, x, y, .1) | inside(ring, at) | (np.hypot(x - plaza[0], y - plaza[1]) < PLAZA_R + .2)
            return f
        for i, (_, line, half, mat) in enumerate(WALKS):
            path(m, T, C0, line, half, mat, top, skip(line), .05 + .006 * (i % 4))
    make("Park_Walks", c, walks, 822)

    def water(m):
        z = float(np.min(top(*pond.T)))
        n = len(pond)
        t = unit(np.roll(pond, -1, 0) - np.roll(pond, 1, 0))
        s = np.stack([t[:, 1], -t[:, 0]], 1)              # 外向き
        q = np.r_[np.arange(n), 0]
        ring = lambda o, h: np.column_stack([pond + s * o, np.broadcast_to(h, (n,))])[q]
        a = top(*(pond + s * .3).T)
        for A, B, mat in ((ring(.35, a - .1), ring(.35, a + .14), "rock"), (ring(.35, a + .14), ring(-.25, a + .12), "rock"), (ring(-.25, a + .12), ring(-.5, z - 1.4), "rock")):
            m.grid(np.stack([B, A], 1), T[mat], .85, smooth=False)
        sheet(m, T["water"], pond, lambda x, y: x * 0 + z - .45, 14.0, skirt=0)
        o = np.array([206.0, 100.0]) + C0                 # 小さな島
        a = np.linspace(0, 2 * math.pi, 25)
        G = np.stack([np.column_stack([o[0] + np.cos(a) * k * 13 * (1 + .12 * np.sin(3 * a)), o[1] + np.sin(a) * k * 9, np.full(25, z - .9 + h)]) for k, h in ((1.12, -.6), (1.0, .45), (.8, 1.0), (.4, 1.5), (0, 1.7))], 1)
        m.grid(G[::-1], T["park_lawn"], .9)
    make("Park_Pond", c, water, 823)
    w.grove().copy("ever_2", "Park_Island_Tree", c, tm.Site.all["park_gate"], 0, 0).location = (*(C0 + (206, 100)), float(np.min(top(*pond.T))) + .6)

    def square(m):                                        # 真ん中の丸い広場と噴水
        z = float(top(*plaza))
        a = np.linspace(0, 2 * math.pi, 65)
        rr = np.array([PLAZA_R, 18, 12, 4])
        G = np.stack([np.column_stack([plaza[0] + np.cos(a) * k, plaza[1] + np.sin(a) * k, top(plaza[0] + np.cos(a) * k, plaza[1] + np.sin(a) * k) * (k > 20) + z * (k <= 20) + .075]) for k in rr], 1)
        m.grid(G[::-1], T["paver"], smooth=False, uv=np.stack([np.column_stack([a * 18, np.full(65, k)]) for k in rr], 1)[::-1])
        m.lathe([(4.6, 0), (4.6, .50), (4.55, .55), (4.15, .55), (4.1, .50), (4.1, .20)], T["conc"], (*plaza, z), 48, tint=1.05, smooth=False)
        m.lathe([(4.1, .36), (0, .36)][::-1], T["water"], (*plaza, z), 48)
        m.lathe([(.5, 0), (.45, 1.0), (.9, 1.25), (1.5, 1.35), (1.5, 1.45), (.2, 1.4), (.16, 1.9), (.5, 2.0), (.5, 2.06), (0, 2.1)], T["conc"], (*plaza, z), 24, tint=1.05)
    make("Park_Square", c, square, 824)

    def shelter(m):                                       # 池のほとりの、あずまや
        o = np.array([110.0, 150.0]) + C0
        m.frame((*o, float(top(*o)) + .02), (math.cos(.5), math.sin(.5), 0))
        m.box((-3, -3, -.3), (3, 3, .16), T["conc"], .95, .02)
        for x in (-2.3, 2.3):
            for y in (-2.3, 2.3):
                m.box((x - .09, y - .09, .1), (x + .09, y + .09, 2.7), T["fence_wood"], (.7, .55, .45), .01)
        for i in range(4):
            q = [np.array(p) for p in ((-3.5, -3.5), (3.5, -3.5), (3.5, 3.5), (-3.5, 3.5))]
            a, b = q[i], q[(i + 1) % 4]
            m.add([(*a, 2.62), (*b, 2.62), (0, 0, 4.3)], [(0, 1, 2)], T["metal_roof"], (.55, .62, .60), uv=[[(0, 0), (7, 0), (3.5, 3.9)]])
            m.add([(*a, 2.60), (*b, 2.60), (0, 0, 4.2)], [(2, 1, 0)], T["fence_wood"], (.6, .48, .4))
        for y in (-1.9, 1.9):
            m.box((-1.9, y - .2, .5), (1.9, y + .2, .56), T["fence_wood"], (.75, .6, .48), .01)
            for x in (-1.5, 1.5):
                m.box((x - .05, y - .15, .1), (x + .05, y + .15, .5), T["fence_wood"], (.6, .48, .4))
        m.world()
    make("Park_Shelter", c, shelter, 825)
    gate(w)
    bed(w)
    dress(w, "Central", C0, top, WALKS, lambda x, y, p: site_only(x, y), Q0)
    return plant(w, "Central", Q0, top, GROVES0, clear, 420, 831)


def slopes(walks, c, Q):
    """公園のふちの斜面で、園路の下になる点。芝生をここだけ細かくして、道が埋もれたり浮いたりしないようにする"""
    out = []
    for _, line, half, _ in walks:
        p = resample(line, 1.5) + c
        t = unit(np.gradient(p, axis=0))
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        d = depth(Q, *p.T)
        for q in (-half - .4, -half / 2, 0, half / 2, half + .4):
            out.append((p + n * q)[(d > .5) & (d < 15)])
    return np.vstack(out)


def site_only(x, y):
    u, v = GATE.local(x, y)
    hit = (np.abs(u - 2) < 22) & (v > -14) & (v < 40)
    u, v = PATH.local(x, y)
    return hit | (u > -30) & (u < 40) & (v > -10) & (v < 80) | (np.hypot(x - C0[0] - PLAZA[0], y - C0[1] - PLAZA[1]) < PLAZA_R)


# ------------------------------------------------------------------ 三咲丘の公園
DECK = np.array([46.0, 26.0])                             # 展望台（丘のいちばん上から、町の側へ少し寄った所）
WALKS1 = [("Ring", _line((-330, -20), (-270, 130), (-120, 210), (60, 214), (230, 170), (338, 40), (320, -110), (190, -205), (0, -226), (-190, -196), (-310, -110), (-330, -20)), 2.6, "asphalt"),
          ("Up", _line((60, -226), (92, -150), (20, -104), (-70, -84), (-104, -10), (-60, 56), (10, 66), (40, 40)), 2.2, "asphalt"),
          ("East", _line((553, 20), (450, 34), (338, 40)), 2.6, "asphalt"), ("West", _line((-553, -20), (-440, -24), (-330, -20)), 2.6, "asphalt"), ("South", _line((10, -371), (4, -300), (0, -226)), 2.6, "asphalt"), ("North", _line((-20, 371), (-30, 290), (-30, 214)), 2.6, "asphalt")]


def lookout(w):
    T, c = w.T, w.c["Park"]
    o = DECK + C1

    def clear(x, y, pad):
        p = np.column_stack([np.ravel(x), np.ravel(y)])
        return on_walks(WALKS1, C1, x, y, pad) | (np.hypot(x - o[0], y - o[1]) < 17 + pad) | (inside(tm.CHURCH_ROAD, p) | (near(tm.CHURCH_ROAD, p) < 1 + pad)).reshape(np.shape(x))
    make("Hill_Park_Lawn", c, lambda m: sheet(m, T["park_lawn"], Q1, hill, 7.0, [tm.CHURCH_ROAD], edge=4.0), 841)

    def walks(m):
        for i, (_, line, half, mat) in enumerate(WALKS1):
            others = [q for q in WALKS1 if q[1] is not line]
            path(m, T, C1, line, half, mat, hill, lambda x, y: on_walks(others, C1, x, y, .1), .05 + .006 * (i % 4))
    make("Hill_Park_Walks", c, walks, 842)

    def deck(m):                                          # 展望台：東南の町を見わたす、手すりつきの広場
        z = float(hill(*o)) + .9
        m.frame((*o, z), (math.cos(-.5), math.sin(-.5), 0))
        a = np.linspace(-1.9, 1.9, 21)
        E = np.column_stack([8.5 * np.cos(a), 10.0 * np.sin(a)])
        m.prism([(*p, -2.6) for p in E], (0, 0, 2.6), T["conc"], .95)
        m.poly([(*p, .012) for p in E], T["flag"], uv=E)
        m.box((-4.4, -3.2, -.62), (-2.5, 3.2, -.31), T["conc"], .95)
        m.box((-3.7, -3.2, -.4), (-2.2, 3.2, -.01), T["conc"], 1.0)
        for i in range(20):
            p, q = E[i], E[i + 1]
            m.rod((*p, 0), (*p, 1.1), .03, T["steel"], 6)
            for h in (.35, .6, .85, 1.1):
                m.rod((*p, h), (*q, h), .018 if h < 1 else .03, T["steel"], 5)
        for y in (-3.4, 3.4):                             # 望遠鏡
            m.rod((6.6, y, 0), (6.6, y, 1.2), .06, T["steel"], 8)
            m.tube([(6.25, y, 1.32), (6.95, y, 1.28)], .09, T["paint"], 10, tint=(.75, .76, .72))
        m.world()
    make("Hill_Park_Deck", c, deck, 843)
    dress(w, "Hill", C1, hill, WALKS1, lambda x, y, p: np.hypot(x - o[0], y - o[1]) < 12, Q1, [(-1045, -1505), (-1037, -1511), (-1078, -1370), (-1078, -1362)])
    K = furniture(w)
    p = np.array([(-1.0, 5.6), (-1.0, -5.6), (1.6, 7.0)])
    ca, sa = math.cos(-.5), math.sin(-.5)
    p = np.column_stack([o[0] + p[:, 0] * ca - p[:, 1] * sa, o[1] + p[:, 0] * sa + p[:, 1] * ca, np.full(3, float(hill(*o)) + .92)])
    street.strew("Hill_Park_Deck_Benches", c, K.c, p, K["bench"], -.5 + math.pi / 2)
    return plant(w, "Hill", Q1, hill, GROVES1, clear, 420, 845)


def parks(w):
    n = central(w), lookout(w)
    print("公園の木 %d・%d" % n)
