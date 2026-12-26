# -*- coding: utf-8 -*-
"""地図に印のある場所：合田教会・社木駅・水族館・槻司邸・アパート・商店街・旧校舎・礼園女学院。

参考画像がないので、形はすべて推定。場所ごとの座標（townmap.Site）で作り、正面は -y、奥が +y。
"""

import math

import numpy as np

from . import homes, street, uptown
from . import townmap as tm
from .grove import topiary
from .homes import Face, box_house, faces, fence_bar, flat_roof, roof, window
from .kit import catmull, srgb, unit
from .park import bench, lamp, litter
from .plants import grass_blades, leaf_quads
from .townkit import CARS, car, disc, make, near, place, pole, put, rampart, sheet, vending
from .world import smooth

LIFT = .10
ST = tm.Site.all
half = lambda r, n=40, a0=0.0, a1=2 * math.pi: np.linspace(a0, a1, n + 1)
oval = lambda x, y, a, b, n=48: np.column_stack([x + a * np.cos(half(1, n)[:-1]), y + b * np.sin(half(1, n)[:-1])])


# ------------------------------------------------------------------ 共通の部品
def lot(w, key, mat, holes=(), tint=None, step=12.0, ring=None):
    """敷地の地面"""
    Q = tm.LOTS[key] if ring is None else np.asarray(ring, float)
    Q = tm.inset(Q, np.full(len(Q), tm.HW_SITE))
    make("Town_Lot_" + key.title(), w.c["Ground"], lambda m: sheet(m, w.T[mat], Q, lambda x, y: tm.height(x, y) + LIFT, step, holes, tint=tint, back=.012))


def bank(w, key):
    """野山にある敷地のまわりの地面。細かい目で作り、敷地のふちにすきまができないようにする"""
    Q = tm.inset(tm.LOTS[key], np.full(4, tm.HW_SITE))
    B, A = [], []
    for i in range(4):
        a, b = Q[i], Q[(i + 1) % 4]
        t = unit(b - a)
        out = math.atan2(-t[0], t[1])
        n = max(2, int(math.dist(a, b) / 6))
        B += [a + (b - a) * u for u in np.linspace(0, 1, n)] + [b] * 5
        A += [out] * n + [out + g * math.pi / 12 for g in range(1, 6)]
    B, A = np.array([*B, B[0]]), np.array([*A, A[0]])
    off = np.array([-.4, 0, .25, 1.5, 4, 8, 13, 19, 26, 34.0])      # 内がわのはしは、敷地の地面の下へもぐらせる
    P = B[:, None] + np.stack([np.cos(A), np.sin(A)], 1)[:, None] * off[None, :, None]
    Z = tm.height(P[..., 0], P[..., 1]) - .12 - .20 * smooth(24, 34, off)[None]
    Z[:, :2] += LIFT + .12 - np.array([.06, .003])
    make("Town_Bank_" + key.title(), w.c["Ground"], lambda m: m.grid(np.concatenate([P, Z[..., None]], -1), w.T["land"], np.zeros(3), smooth=True), 898)


def flat(m, mat, ring, z=.02, tint=None, holes=(), step=6.0):
    sheet(m, mat, np.asarray(ring, float), lambda x, y: x * 0 + z, step, holes, tint=tint, skirt=0 if mat.name.startswith(("Town_Water", "Town_Line")) else .12)


def kerb(m, mat, P, h=.15, w=.15, z=0.0, closed=False, tint=.95):
    """折れ線にそった縁石"""
    P = np.asarray(P, float)
    if closed:
        P = np.vstack([P, P[:1]])
    rampart(m, P, z - .1, z + h, w, mat, mat, tint)


def lancet(w, h, k=6):
    """先のとがった窓の輪郭（下の真ん中が原点）"""
    a = np.linspace(0, math.pi / 3, k)
    R = np.column_stack([-w / 2 + w * np.cos(a), h - w * .866 + w * np.sin(a)])
    return np.vstack([[(-w / 2, 0)], [(w / 2, 0)], R, (R * (-1, 1))[::-1][1:]])


GLASS = [srgb(c) for c in ("#2E5C9A", "#C23A32", "#E0A83A", "#3E8A5A", "#6A4A96", "#D8DCE4")]


def gothic(m, T, f, u, z, w, h, frame="ashlar", tint=(1.0, .98, .94), stained=True, bar=.07):
    """とがり窓。stained=色ガラス"""
    r = m.rng
    Q = lancet(w, h)
    m.poly([f.p(u + a, z + b, .02) for a, b in Q], T["gloss"], (.045, .06, .10))
    if stained:
        nx = max(2, int(round(w / .22)))
        dz = .24
        for i in range(nx):
            for j in range(int(h / dz)):
                a, b = -w / 2 + w * (i + .5) / nx, dz * (j + .5)
                if b < h - w * .866 or abs(a) < w / 2 - .5 * (b - h + w * .866) ** 2 / w - (b - h + w * .866) * .32:
                    k = GLASS[(i * 2 + j * 3 + (j // 3) * 2 + int(r.integers(0, 2))) % 6]
                    f.pane(m, u + a - w / nx * .44, u + a + w / nx * .44, z + b - dz * .44, z + b + dz * .44, .026, T["gloss"], np.array(k) * r.uniform(.35, .75))
    m.tube([f.p(u + a, z + b, .05) for a, b in [*Q[1:], Q[0]]], bar, T[frame], 5, tint=tint, smooth=False)
    f.box(m, u - w / 2 - .14, u + w / 2 + .14, z - .16, z, 0, .16, T[frame], tint)
    if w > .8:
        f.box(m, u - .035, u + .035, z, z + h * .93, .02, .07, T[frame], tint)


def cased(m, T, f, u, z, w, h, frame="white", case="ashlar", tint=(1.04, 1.02, .98), hood=True):
    """石のふちどりのある、洋館ふうの縦長の窓"""
    window(m, T, f, u, z, w, h, frame, "slide", False)
    for q in (.33, .66):
        f.box(m, u - w / 2, u + w / 2, z + h * q - .015, z + h * q + .015, .01, .04, T[frame])
    for a, b, c, d, o in ((-w / 2 - .20, -w / 2 - .04, z - .05, z + h + .05, .07), (w / 2 + .04, w / 2 + .20, z - .05, z + h + .05, .07), (-w / 2 - .26, w / 2 + .26, z - .20, z - .05, .13), (-w / 2 - .20, w / 2 + .20, z + h + .04, z + h + .22, .08)):
        f.box(m, u + a, u + b, c, d, 0, o, T[case], tint)
    if hood:
        f.box(m, u - w / 2 - .30, u + w / 2 + .30, z + h + .30, z + h + .40, 0, .20, T[case], tint)


def ranks(m, T, f, n, rows, w, fn=cased, u0=0.0, u1=None, skip=(), **k):
    """面に窓を n 列ならべる。rows=[(下の高さ, 高さ)]"""
    u1 = f.L if u1 is None else u1
    for i in range(n):
        for j, (z, h) in enumerate(rows):
            if (i, j) not in skip:
                fn(m, T, f, u0 + (u1 - u0) * (i + .5) / n, z, w, h, **k)


def spire(m, T, x, y, z, a, h, mat="slate", tint=None, n=4, flare=.35):
    """とがった屋根。a=下の半幅"""
    t = np.linspace(0, 2 * math.pi, n + 1) + math.pi / n
    k = 1 / math.cos(math.pi / n)
    for r0, z0, r1, z1 in ((a * k + flare, z - .12, a * k * .80, z + h * .14), (a * k * .80, z + h * .14, .02, z + h)):
        for p, q in zip(t[:-1], t[1:]):
            A, B = (np.array([x + r0 * math.cos(s), y + r0 * math.sin(s), z0]) for s in (p, q))
            D, C = (np.array([x + r1 * math.cos(s), y + r1 * math.sin(s), z1]) for s in (p, q))
            m.quad([A, B, C, D], T[mat], tint)


def cross(m, T, x, y, z, h=1.6, mat="steel", tint=(1.2, 1.1, .8)):
    m.box((x - .05, y - .05, z), (x + .05, y + .05, z + h), T[mat], tint)
    m.box((x - h * .28, y - .05, z + h * .62), (x + h * .28, y + .05, z + h * .62 + .10), T[mat], tint)


def mansard(m, T, x0, y0, x1, y1, z, h=2.8, ins=1.3, mat="slate", tint=(.62, .66, .74), over=.45):
    """2段に折れた洋館の屋根"""
    A = [(x0 - over, y0 - over), (x1 + over, y0 - over), (x1 + over, y1 + over), (x0 - over, y1 + over)]
    B = [(x0 + ins, y0 + ins), (x1 - ins, y0 + ins), (x1 - ins, y1 - ins), (x0 + ins, y1 - ins)]
    m.block((x0 - over, y0 - over, z - .02), (x1 + over, y1 + over, z + .22), T["ashlar"], tint=(1.04, 1.02, .98))
    for i in range(4):
        j = (i + 1) % 4
        m.quad([(*A[i], z + .22), (*A[j], z + .22), (*B[j], z + h), (*B[i], z + h)], T[mat], tint)
    roof(m, T, x0 + ins, y0 + ins, x1 - ins, y1 - ins, z + h, "hip", .22, .12, mat, gutter="ashlar", tint=tint, thick=.10)


def dormer(m, T, x, y, z, w=1.3, h=1.7, d=1.6, tint=(.62, .66, .74)):
    """屋根窓。正面 -y"""
    box_house(m, T, x - w / 2 - .2, y, x + w / 2 + .2, y + d, z, z + h, "ashlar", (1.04, 1.02, .98))
    window(m, T, Face((x - w / 2 - .2, y), (x + w / 2 + .2, y)), w / 2 + .2, z + .25, w - .2, h - .45, "white", "slide", False)
    roof(m, T, x - w / 2 - .2, y, x + w / 2 + .2, y + d, z + h, "gable", .7, .12, "slate", "y", "ashlar", (1.04, 1.02, .98), tint=tint, thick=.08, gutter="ashlar")


def nave(m, T, W, y0, y1, H, wall, tint, bays, pitch=1.15, slate=(.60, .62, .70), rim=(1.05, 1.03, .98), win=(1.05, 3.6)):
    """切妻の礼拝堂：とがり窓・控え壁・急な屋根"""
    m.block((-W - .12, y0 - .12, -1.2), (W + .12, y1 + .12, .55), T["ashlar"], tint=.92)
    box_house(m, T, -W, y0, W, y1, .5, H, wall, tint)
    roof(m, T, -W, y0, W, y1, H, "gable", pitch, .40, "slate", "y", wall, tint, gutter="ashlar", tint=slate)
    _, R, _, L = faces(-W, y0, W, y1)
    for f in (R, L):
        for i in range(bays):
            gothic(m, T, f, f.L * (i + .5) / bays, 1.7, *win, tint=rim)
        for i in range(bays + 1):
            u = np.clip(f.L * i / bays, .35, f.L - .35)
            f.box(m, u - .32, u + .32, -.8, H * .52, 0, .85, T[wall], tint)
            f.box(m, u - .32, u + .32, H * .52, H * .86, 0, .48, T[wall], tint)
            f.box(m, u - .38, u + .38, H * .52 - .05, H * .52 + .10, 0, .92, T["ashlar"], rim)
        f.box(m, 0, f.L, H - .28, H - .02, 0, .16, T["ashlar"], rim)


def belfry(m, T, x, y, a, H, wall, tint, spire_h, rim=(1.05, 1.03, .98), slate=(.60, .62, .70), door=True):
    """鐘楼。a=半幅"""
    m.block((x - a - .12, y - a - .12, -1.2), (x + a + .12, y + a + .12, .55), T["ashlar"], tint=.92)
    box_house(m, T, x - a, y - a, x + a, y + a, .5, H, wall, tint)
    F = faces(x - a, y - a, x + a, y + a)
    for i, f in enumerate(F):
        for u in (.0, f.L):                               # 角の控え壁
            f.box(m, u - .36, u + .36, -.8, H * .62, 0, .50, T[wall], tint)
            f.box(m, u - .42, u + .42, H * .62 - .02, H * .62 + .16, 0, .56, T["ashlar"], rim)
        for z in (H * .46, H * .70, H - .30):
            f.box(m, -.18, f.L + .18, z, z + .22, 0, .18, T["ashlar"], rim)
        Q = lancet(a * .95, H * .18)                      # 鐘の見える窓。よろい板
        m.poly([f.p(a + p, H * .755 + q, .015) for p, q in Q], T["black"])
        for k in range(7):
            f.box(m, a - a * .42, a + a * .42, H * (.765 + .018 * k), H * (.765 + .018 * k) + .07, .02, .10, T["slate"], .8)
        m.tube([f.p(a + p, H * .755 + q, .05) for p, q in [*Q[1:], Q[0]]], .08, T["ashlar"], 5, tint=rim, smooth=False)
        if i != 2 and not (door and i == 0):
            gothic(m, T, f, a, H * .16, a * .42, H * .22, tint=rim)
    if door:
        f = F[0]
        Q = lancet(2.0, 3.5)
        m.poly([f.p(a + p, .62 + q, .02) for p, q in Q], T["fence_wood"], (.42, .30, .22))
        for u in np.linspace(-.86, .86, 7):
            f.box(m, a + u - .015, a + u + .015, .62, 3.0, .02, .035, T["black"])
        for k, o in ((0, .10), (.22, .06)):
            Q = lancet(2.2 + k * 2, 3.7 + k * 1.6)
            m.tube([f.p(a + p, .62 + q, o) for p, q in Q[1:]] + [f.p(a + Q[0][0], .62, o)], .12, T["ashlar"], 6, tint=rim, smooth=False)
        for k in range(24):                               # ばら窓
            t0, t1 = k / 24 * 2 * math.pi, (k + 1) / 24 * 2 * math.pi
            for r0, r1, c in ((.0, .32, 2), (.36, .66, 0), (.70, .98, 1)):
                m.add([f.p(a + rr * math.cos(t), H * .575 + rr * math.sin(t), .03) for rr, t in ((r0, t0 + .02), (r1, t0 + .02), (r1, t1 - .02), (r0, t1 - .02))], [(0, 1, 2, 3)], T["gloss"], np.array([GLASS[(c + k // (3 if c else 6)) % 6]]) * .7)
        m.tube([f.p(a + 1.08 * math.cos(t), H * .575 + 1.08 * math.sin(t), .06) for t in half(1, 24)], .10, T["ashlar"], 6, tint=rim)
        for i in range(3):
            m.box((x - 1.9 - i * .35, y - a - .8 - i * .38, -.4), (x + 1.9 + i * .35, y - a, .55 - i * .18), T["conc"], 1.0, .02)
    spire(m, T, x, y, H, a, spire_h, tint=slate)
    for s in (-1, 1):
        for t in (-1, 1):
            spire(m, T, x + s * a, y + t * a, H + .1, .28, 1.5, "ashlar", rim, flare=.06)
    cross(m, T, x, y, H + spire_h - .1)


def scatter(w, name, S, rows, z=LIFT):
    """木を置く。rows=[(種類, x, y, 大きさ)]"""
    G = w.grove()
    P = np.array([(*S.world(x, y), S.z + z - .05) for _, x, y, _ in rows])
    a = np.arange(len(rows)) * 2.4 + .7
    street.strew(name, w.c["Landmarks"], G.c, P, [G[k] for k, *_ in rows], a, [s for *_, s in rows])


def tufts(m, M, P, h=(.15, .45), mat="leaf_olive", per=1):
    """草むら"""
    P = np.asarray(P, float)
    grass_blades(m, M[mat], P, m.rng.uniform(*h, len(P)), .016, .5, (.3, .95), .5, per=per) if per > 1 else grass_blades(m, M[mat], P, m.rng.uniform(*h, len(P)), .016, .5, (.3, .95), .5)


def gate_wall(m, T, P, h, mat, tint, cap="ashlar", iron=0.0, th=.35):
    """塀。iron>0 なら、上に鉄のさく"""
    P = np.asarray(P, float)
    rampart(m, P, -.4, h, th, T[mat], T[cap], tint)
    for a, b in zip(P[:-1], P[1:]):
        L = math.dist(a, b)
        d = unit(b - a)
        n = np.array([-d[1], d[0]])
        k = max(1, int(round(L / 6)))
        for i in range(k + 1):
            p = a + d * L * i / k + n * th / 2
            m.frame((*p, 0), (*d, 0))
            m.box((-.28, -.28, -.4), (.28, .28, h + iron + .12), T[mat], tint)
            m.box((-.34, -.34, h + iron + .12), (.34, .34, h + iron + .24), T[cap], 1.0)
        m.world()
        if iron:
            fence_bar(m, T, a + n * th / 2, b + n * th / 2, iron, "steel_dark", .15, h)


def iron_gate(m, T, x0, x1, y, h=2.4, tint=(.5, .5, .52), open_=.0):
    """鉄格子の門（両開き）"""
    for s, a, b in ((1, x0, (x0 + x1) / 2), (-1, x1, (x0 + x1) / 2)):
        L = abs(b - a)
        t = open_ * s
        m.frame((a, y, 0), (s * math.cos(t), math.sin(t) * s, 0))
        for u in np.arange(.06, L, .14):
            k = .35 * math.sin(math.pi * u / L * .5)
            m.rod((u, 0, .08), (u, 0, h * .82 + k), .012, T["steel_dark"], 5, tint=tint)
        for z in (.12, 1.0, h * .74):
            m.beam((0, 0, z), (L, 0, z), .035, .05, T["steel_dark"], tint)
        for u in (0, L - .04):
            m.beam((u, 0, .05), (u, 0, h * .84), .05, .05, T["steel_dark"], tint)
    m.world()


# ------------------------------------------------------------------ 合田教会
def church(w):
    T, M, S, c = w.T, w.M, ST["church"], w.c["Landmarks"]
    lot(w, "church", "park_lawn", ring=[S.world(x, y) for x, y in ((31, -25.3), (31, 22.5), (-31, 22.5), (-31, -25.3))])      # 東がわは公園とつながる
    white = (1.0, .98, .94)

    def body(m):
        nave(m, T, 5.4, -9.0, 14.0, 7.0, "stucco", white, 5)
        belfry(m, T, 0, -11.2, 2.3, 15.5, "stucco", white, 9.0)
        a = np.linspace(0, math.pi, 7)                    # 奥のふくらみ
        P = np.column_stack([4.0 * np.cos(a), 14.0 + 3.6 * np.sin(a)])
        for p, q in zip(P[:-1], P[1:]):
            m.wall(p, q, -1, 5.6, T["stucco"], white)
            m.add([(*(p + (p - (0, 14)) * .12), 5.5), (*(q + (q - (0, 14)) * .12), 5.5), (0, 14, 9.2)], [(0, 1, 2)], T["slate"], (.60, .62, .70), uv=[[(0, 0), (2, 0), (1, 4)]])
            gothic(m, T, Face(p, q), math.dist(p, q) / 2, 1.9, .8, 2.6)
        box_house(m, T, 5.4, 5.0, 11.4, 12.5, -.5, 3.3, "stucco", white)      # 香部屋
        roof(m, T, 5.4, 5.0, 11.4, 12.5, 3.3, "gable", .75, .35, "slate", "x", "stucco", white, tint=(.60, .62, .70))
        for f, u in ((faces(5.4, 5.0, 11.4, 12.5)[0], 3.0), (faces(5.4, 5.0, 11.4, 12.5)[1], 2.0), (faces(5.4, 5.0, 11.4, 12.5)[1], 5.4)):
            gothic(m, T, f, u, 1.0, .8, 1.7, stained=False)
    put("Church_Goda", c, S, body, 901, z=LIFT)

    def yard(m):
        r = m.rng
        flat(m, T["flag"], [(-1.7, -21), (1.7, -21), (1.7, -15.0), (-1.7, -15.0)], .02, .9)
        flat(m, T["gravel"], [(1.7, -21), (16, -21), (16, -13), (1.7, -13)], .018, .95)
        for a, b in (((-28, -20.2), (-2.6, -20.2)), ((2.6, -20.2), (28, -20.2)), ((28, -20.2), (28, 19.5)), ((28, 19.5), (-28, 19.5)), ((-28, 19.5), (-28, -20.2))):
            gate_wall(m, T, [a, b], .55, "rubble_white", .95, iron=.95)
        iron_gate(m, T, -2.0, 2.0, -20.0, 2.2, open_=-1.2)
        for x in (-2.45, 2.45):
            m.box((x - .35, -20.4, -.3), (x + .35, -19.7, 2.5), T["rubble_white"], .95)
            spire(m, T, x, -20.05, 2.5, .40, .55, "ashlar")
        m.box((3.6, -20.62, 1.0), (6.0, -20.50, 1.75), T["fence_wood"], (.45, .33, .25))
        m.text("合田教会", (4.8, -20.63, 1.18), (1, 0, 0), (0, 0, 1), .44, T["paint"], (.9, .86, .76), align=.5)
        for i in range(14):                               # 墓地
            x, y = -24 + (i % 4) * 2.6 + r.uniform(-.2, .2), -4 + (i // 4) * 4.2
            m.box((x - .35, y - .09, 0), (x + .35, y + .09, .75 + r.uniform(0, .3)), T["ashlar"], m.jitter(.12) * .85, .03)
            if i % 3 == 0:
                cross(m, T, x, y, .85, .8, "ashlar", .9)
            m.box((x - .45, y - 1.7, -.05), (x + .45, y - .12, .06), T["conc"], .8, .02)
        for x, y in ((-6.6, -13), (6.6, -13)):
            m.frame((x, y, 0), (1, 0, 0))
            lamp(m, T, 3.6, 1)
        m.world()
        m.frame((9, -17, 0), (-1, 0, 0))
        bench(m, T)
        m.world()
        for x in (-20.0, -14.5, -9.0, 9.0, 14.5, 20.0):
            topiary(m, M, T, np.array([x, -18.4, 0]), [(0, .5), (.3, .8), (.8, .7), (1.1, .1)], 900, .09, (("leaf_green", 1),), .55, .08)
    put("Church_Yard", c, S, yard, 902, z=LIFT)
    scatter(w, "Church_Trees", S, [("ever_0", -25, 14, 1.0), ("ever_1", -18, 17, .9), ("keyaki_1", -12, 13, .9), ("ever_2", 14, 17, 1.0), ("elm_0", 24, 12, 1.0), ("ever_0", 25, -2, .95), ("cherry_1", 20, -15, 1.0), ("cherry_0", -22, -15, 1.05), ("yellow_0", 23, 5, .9), ("maple_0", -10, 17.5, .8)])

    # 公園の中を通って、教会の前まで来る道（R7 のはし）
    def road(m):
        zf = lambda x, y: tm.height(x, y) + .07
        ring = [(-1047.0, -1514), (-1035.0, -1514), (-1035.0, -1392), (-1035, -1372), (-1040, -1362), (-1050, -1358), (-1078.6, -1358), (-1078.6, -1374), (-1056, -1374), (-1049, -1380), (-1047.0, -1392)]
        sheet(m, T["asphalt"], ring, zf, 4.0)
        kerb_z = lambda P: tm.height(*np.asarray(P).T)
        for P in ([(-1047.0, -1514), (-1047.0, -1392), (-1049, -1380), (-1056, -1374), (-1078.6, -1374)][::-1], [(-1035.0, -1514), (-1035.0, -1372), (-1040, -1362), (-1050, -1358), (-1078.6, -1358)]):
            Q = np.vstack([np.linspace(a, b, max(2, int(math.dist(a, b) / 4)))[:-1] for a, b in zip(P[:-1], P[1:])] + [np.array(P[-1:], float)])
            z = kerb_z(Q)
            rampart(m, Q, z - .9, z + .2, .15, T["curb"], T["curb"], .95)
    make("Church_Road", w.c["Ground"], road, 903)


# ------------------------------------------------------------------ 社木駅
RX, RY, RA, RB = 0.0, 62.0, 46.0, 38.0                    # 駅前のロータリー（真ん中と、外がわの半径）
RAIL_Y = 181.4                                            # 線路の真ん中
FRONT = 130.0                                             # 駅ビルの正面


def ring_road():
    """ロータリーと、そこへ入る大通り（R4）の輪郭"""
    x = 8.05
    t = math.asin(x / RA)
    a = np.linspace(-math.pi / 2 + t, 1.5 * math.pi - t, 60)
    return np.vstack([[(x, -175)], np.column_stack([RX + RA * np.cos(a), RY + RB * np.sin(a)]), [(-x, -175)]])


def bus(m, T, o, turn, col):
    m.frame(o, (math.cos(turn), math.sin(turn), 0))
    m.box((-1.24, -5.3, .32), (1.24, 5.3, 3.0), T["gloss"], (.86, .85, .80), .10)
    m.box((-1.25, -5.31, .55), (1.25, 5.31, 1.15), T["gloss"], col, .02)
    for s in (-1, 1):
        f = Face((1.24 * s, -5.3 * s), (1.24 * s, 5.3 * s))
        for i in range(7):
            f.pane(m, .5 + i * 1.42, 1.78 + i * 1.42, 1.32, 2.45, .015, T["pane"], (.1, m.rng.random(), .5))
        for y in (-3.4, 3.2):
            m.lathe([(0, -.05), (.48, -.05), (.48, .05), (0, .05)], T["tyre"], (0, 0, 0), 16)
            V, k = m.V[-1]
            L = (V - m.T) @ m.R
            m.V[-1] = (np.column_stack([L[:, 2] * 2.4 + s * 1.12, L[:, 0] + y, L[:, 1] + .48]) @ m.R.T + m.T, k)
    for s in (-1, 1):
        m.quad([(-1.1 * s, 5.32 * s, 1.1), (1.1 * s, 5.32 * s, 1.1), (1.1 * s, 5.32 * s, 2.6), (-1.1 * s, 5.32 * s, 2.6)][::-1], T["pane"], (.05, .5, .5))
        m.quad([(-.8 * s, 5.33 * s, 2.66), (.8 * s, 5.33 * s, 2.66), (.8 * s, 5.33 * s, 2.92), (-.8 * s, 5.33 * s, 2.92)][::-1], T["glow"], (.75, .55, .2))
    m.world()


def train(m, T, x0, y, z, cars=4, stripe="#2E7A56"):
    """電車。x の向きにのびる"""
    k = srgb(stripe)
    for i in range(cars):
        a, b = x0 + i * 20.3, x0 + i * 20.3 + 19.8
        m.box((a, y - 1.42, z + .95), (b, y + 1.42, z + 3.85), T["steel"], (1.1, 1.1, 1.12), .14)
        m.box((a + .1, y - 1.3, z + .35), (b - .1, y + 1.3, z + .95), T["steel_dark"], .8)
        m.box((a + .3, y - 1.1, z + 3.85), (b - .3, y + 1.1, z + 4.0), T["steel"], .8)
        m.box((a + 5, y - .9, z + 4.0), (a + 9, y + .9, z + 4.35), T["steel"], .75, .04)
        for s in (-1, 1):
            f = Face((a, y - 1.42), (b, y - 1.42)) if s < 0 else Face((b, y + 1.42), (a, y + 1.42))
            f.pane(m, .05, f.L - .05, z + 1.15, z + 1.35, .012, T["gloss"], k)
            f.pane(m, .05, f.L - .05, z + 3.35, z + 3.45, .012, T["gloss"], k)
            for j in range(4):
                u = 2.2 + j * 5.1
                f.pane(m, u - .62, u - .03, z + 1.75, z + 2.9, .014, T["pane"], (.05, .5, .5))
                f.pane(m, u + .03, u + .62, z + 1.75, z + 2.9, .014, T["pane"], (.05, .5, .5))
                for g in (-.66, 0, .66):
                    f.box(m, u + g - .012, u + g + .012, z + .98, z + 3.2, .0, .02, T["steel_dark"], .7)
                if j < 3:
                    f.pane(m, u + 1.1, u + 4.0, z + 1.8, z + 2.85, .014, T["pane"], (.15, m.rng.random(), .5))
        if i in (0, cars - 1):
            e, s = (a, -1) if i == 0 else (b, 1)
            f = Face((e, y + 1.42), (e, y - 1.42)) if s < 0 else Face((e, y - 1.42), (e, y + 1.42))
            f.pane(m, .25, f.L - .25, z + 2.0, z + 3.15, .02, T["pane"], (.0, .5, .5))
            f.pane(m, .5, f.L - .5, z + 3.3, z + 3.6, .02, T["glow"], (.7, .45, .15))
            f.pane(m, 0, f.L, z + 1.15, z + 1.6, .015, T["gloss"], k)
            for u in (.45, f.L - .45):
                f.pane(m, u - .13, u + .13, z + 1.25, z + 1.45, .025, T["glow"], (.9, .88, .75))


def station(w):
    T, M, S, c = w.T, w.M, ST["station"], w.c["Landmarks"]
    R = ring_road()
    lot(w, "station", "walk", [np.array([S.world(*p) for p in R])], (.96, .95, .94))
    isl = oval(RX, RY, 25.0, 17.0)

    def ground(m):
        flat(m, T["asphalt"], R, -.095, 1.0, [isl], 7.0)
        for y in np.arange(-164, 14, 9.0):                # 大通りの中央線と車線
            flat(m, T["line_orange"], [(-.08, y), (.08, y), (.08, y + 9), (-.08, y + 9)], -.085, step=20)
            for x in (-3.9, 3.9):
                flat(m, T["line"], [(x - .07, y), (x + .07, y), (x + .07, y + 4.5), (x - .07, y + 4.5)], -.085, step=20)
        kerb(m, T["curb"], R, .15, .15, -.10)
        flat(m, T["walk"], isl, .06, (.95, .93, .90))
        kerb(m, T["curb"], isl[::-1], .17, .15, -.10, True)
        flat(m, T["park_lawn"], oval(RX, RY, 19, 11.5), .10, (.75, .95, .62))
        kerb(m, T["rubble_white"], oval(RX, RY, 19.2, 11.7), .45, .3, 0, True)
        for i in range(26):                               # 横断歩道
            if abs(-7.6 + i * .9) < 7.6:
                flat(m, T["line"], [(-7.6 + i * .9, 19.6), (-7.15 + i * .9, 19.6), (-7.15 + i * .9, 22.6), (-7.6 + i * .9, 22.6)], -.085)
    put("Station_Rotary", c, S, ground, 911, z=LIFT)

    def building(m):
        y0, y1 = FRONT, FRONT + 24
        wh = (1.03, 1.02, 1.0)
        m.block((-54, y0, -.5), (54, y1, 5.2), T["tile"], T["roof_flat"], (.95, .93, .90))
        F = Face((-54, y0), (54, y0))
        for i in range(18):                               # 1階：店とガラスの入口
            u = 3 + i * 6
            homes.front(m, T, F, u - 2.75, u + 2.75, .08, 3.3, "glass", 1.0 if 6 <= i < 12 else .8)
            F.box(m, u - 3.12, u - 2.78, 0, 5.2, 0, .35, T["conc_white"], 1.0)
        for i, (n, k) in enumerate((("きっぷうりば", "#2E7046"), ("駅弁", "#B5352C"), ("喫茶", "#6A3A2C"), ("書店", "#2B5C94"), ("そば処", "#38485E"), ("売店", "#C9652A"), ("花", "#2E7046"), ("改札口", "#1E3E6E"))):
            u = (3, 9, 15, 21, 87, 93, 99, 54)[i]
            F.box(m, u - 2.6, u + 2.6, 3.45, 4.15, 0, .16, T["sign"], srgb(k), .01)
            m.text(n, F.p(u, 3.62, .17), (1, 0, 0), (0, 0, 1), .42, T["sign"], (.92, .91, .88), align=.5)
        m.block((-54, y0, 5.2), (54, y1, 9.4), T["conc_white"], T["roof_flat"], wh)
        F.pane(m, 1.5, 106.5, 6.1, 8.6, .02, T["fac_band"])
        m.block((-30, y0 + 1.2, 9.4), (30, y1 - 1, 27.4), T["fac_band"], T["roof_flat"], (1.0, .99, .97))
        m.block((-54, y0 + 3, 9.4), (-30, y1, 16.4), T["fac_tile"], T["roof_flat"])
        m.block((30, y0 + 3, 9.4), (54, y1, 16.4), T["fac_tile"], T["roof_flat"])
        m.block((-9, y0 - .6, 5.2), (9, y0 + 1.2, 27.9), T["fac_glass"], T["alu"])
        m.box((-12, y0 - .3, 27.4), (12, y0 + 2.5, 31.6), T["conc_white"], wh)
        m.text("社木駅", (0, y0 - .32, 28.55), (1, 0, 0), (0, 0, 1), 2.7, T["sign"], srgb("#1E4C8C"), align=.5, gap=.22)
        homes.rooftop(m, T, -28, y0 + 3, 28, y1 - 2, 27.4)
        disc(m, (0, y0 - .62, 22.6), (0, -1, 0), 1.9, T["paint"], (.93, .93, .90))
        disc(m, (0, y0 - .60, 22.6), (0, -1, 0), 2.1, T["steel_dark"], 1.0)
        for k in range(12):
            t = k * math.pi / 6
            p = np.array([math.sin(t), 0, math.cos(t)])
            m.beam(np.array([0, y0 - .68, 22.6]) + p * 1.45, np.array([0, y0 - .68, 22.6]) + p * 1.72, .09, .03, T["black"])
        for t, l, q in ((math.radians(310), 1.0, .13), (math.radians(50), 1.45, .09)):
            m.beam((0, y0 - .71, 22.6), (l * math.sin(t), y0 - .71, 22.6 + l * math.cos(t)), q, .03, T["black"])
        m.box((-54, y0 - 6.2, 4.7), (54, y0 + .1, 5.1), T["alu"], (.95, .96, .98), .05)      # 歩道の屋根
        for x in np.arange(-51, 52, 6.0):
            m.rod((x, y0 - 5.4, 0), (x, y0 - 5.4, 4.7), .11, T["steel"], 10)
        for x0, x1, n, col in ((-52, -34, "ステーションビル", "#B5352C"), (33, 52, "レストラン街", "#2B5C94")):
            m.box((x0, y0 + 2.7, 13.2), (x1, y0 + 3.0, 15.4), T["sign"], srgb(col), .02)
            m.text(n, ((x0 + x1) / 2, y0 + 2.68, 13.7), (1, 0, 0), (0, 0, 1), 1.35 if len(n) > 6 else 1.7, T["sign"], (.94, .93, .90), align=.5)
        # 線路をまたぐ通路
        m.block((-7, y1, 5.6), (7, RAIL_Y + 14, 9.4), T["fac_glass"], T["roof_flat"], bottom=True)
        m.box((-7.3, y1, 5.3), (7.3, RAIL_Y + 14.2, 5.7), T["conc"], .95)
        for y in (164, 195):
            for x in (-6, 6):
                m.box((x - .5, y - .5, -.5), (x + .5, y + .5, 5.4), T["conc"], .95)
        for i in range(24):                               # 南口の階段
            m.box((7 + i * .42, RAIL_Y + 11, 5.5 - (i + 1) * .235), (7 + i * .42 + .5, RAIL_Y + 14, 5.7 - (i + 1) * .235), T["conc"], 1.0)
        for y in (RAIL_Y + 11, RAIL_Y + 14):
            m.beam((7, y, 6.6), (17.2, y, 1.0), .06, .06, T["steel"])
    put("Station_Building", c, S, building, 912, z=LIFT)

    def platform(m):
        z = float(w.rail(float(S.o[0]))) - S.z - LIFT
        for s in (-1, 1):
            a, b = sorted((RAIL_Y + s * 3.62, RAIL_Y + s * 7.4))
            m.block((-82, a, z - 1.2), (82, b, z + 1.25), T["conc"], T["asphalt"], .95, .95)
            e = RAIL_Y + s * 3.62
            m.box((-82, min(e, e + s * .35), z + 1.18), (82, max(e, e + s * .35), z + 1.27), T["conc"], 1.12)
            flat(m, T["line_orange"], [(-82, e + s * .85 - .1), (82, e + s * .85 - .1), (82, e + s * .85 + .1), (-82, e + s * .85 + .1)], z + 1.262, 1.0, step=40)
            y = RAIL_Y + s * 5.9
            for x in np.arange(-62, 63, 8.0):
                m.rod((x, y, z + 1.2), (x, y, z + 4.6), .10, T["steel"], 8, tint=(.8, .9, .95))
                m.beam((x, y - 2.0, z + 4.75), (x, y, z + 4.45), .10, .14, T["steel"], (.8, .9, .95))
                m.beam((x, y + 1.7, z + 4.75), (x, y, z + 4.45), .10, .14, T["steel"], (.8, .9, .95))
            m.quad([(-66, y - 2.1, z + 4.92), (66, y - 2.1, z + 4.92), (66, y, z + 4.66), (-66, y, z + 4.66)], T["metal_roof"], .9)
            m.quad([(-66, y, z + 4.66), (66, y, z + 4.66), (66, y + 1.8, z + 4.92), (-66, y + 1.8, z + 4.92)], T["metal_roof"], .9)
            for x in (-40, -14, 18, 46):                  # 駅名の板とベンチ
                m.box((x - 1.3, y - .05, z + 2.6), (x + 1.3, y + .05, z + 3.4), T["sign"], (.90, .90, .87))
                m.box((x - 1.3, y - .06, z + 2.72), (x + 1.3, y + .06, z + 2.82), T["sign"], srgb("#2E7A56"))
                m.text("社木", (x, y - .062, z + 2.93), (1, 0, 0), (0, 0, 1), .38, T["sign"], (.08, .08, .10), align=.5)
                m.text("社木", (x, y + .062, z + 2.93), (-1, 0, 0), (0, 0, 1), .38, T["sign"], (.08, .08, .10), align=.5)
                m.frame((x + 5, y, z + 1.25), (1, 0, 0))
                bench(m, T, (.35, .50, .66))
                m.world()
        for s in (-1, 1):                                 # ホームへの階段
            y = RAIL_Y + s * 5.6
            for i in range(20):
                m.box((8 + i * .32, y - .9, z + 5.0 - (i + 1) * .19), (8 + i * .32 + .4, y + .9, z + 5.2 - (i + 1) * .19), T["conc"], 1.0)
        train(m, T, -40, RAIL_Y - 2.0, z + .28)
        fence_bar(m, T, (-115, 166.0), (-60, 166.0), 1.2, "steel", .3)
        fence_bar(m, T, (60, 166.0), (115, 166.0), 1.2, "steel", .3)
    put("Station_Platform", c, S, platform, 913, z=LIFT)

    def things(m):
        for s in (-1, 1):                                 # バス停
            for i in range(3):
                a = math.radians((-38, 0, 38)[i]) + (0 if s > 0 else math.pi)
                p = np.array([RX + (RA + 2.4) * math.cos(a), RY + (RB + 2.4) * math.sin(a)])
                t = math.atan2(RB * math.cos(a), -RA * math.sin(a))
                m.frame((*p, 0), (math.cos(t), math.sin(t), 0))
                for x in (-3.4, 0, 3.4):
                    m.rod((x, -.9, 0), (x, -.9, 2.5), .05, T["steel"], 8)
                m.box((-4, -1.2, 2.5), (4, 1.0, 2.62), T["alu"], (.8, .9, 1.0), .03)
                m.box((-1.0, -.75, .40), (3.2, -.35, .47), T["fence_wood"], .8)
                m.rod((-3.9, 1.0, 0), (-3.9, 1.0, 2.4), .03, T["steel"], 6)
                disc(m, (-3.9, .97, 2.5), (0, 1, 0), .30, T["sign"], srgb(("#C8342E", "#2C5FA8", "#2E7A56")[i]), inner=0.0)
                disc(m, (-3.9, 1.03, 2.5), (0, -1, 0), .30, T["sign"], srgb(("#C8342E", "#2C5FA8", "#2E7A56")[i]), inner=0.0)
                m.world()
        bus(m, T, (39.5, 66, -.10), .06, srgb("#C24A34"))
        bus(m, T, (-38.5, 50, -.10), math.pi + .25, srgb("#2E6A9A"))
        for i in range(7):                                # タクシー
            a = math.radians(56 + i * 11.5)
            p = np.array([RX + 34 * math.cos(a), RY + 27.2 * math.sin(a)])
            t = math.atan2(RB * math.cos(a), -RA * math.sin(a))
            car(m, T, "sedan", srgb(("#E8B83A", "#2A2E36", "#D8D6CE", "#E8B83A", "#3E6A4A", "#D8D6CE", "#2A2E36")[i]), (*p, -.10), t - math.pi / 2)
        for x, y in [(RX + 24 * math.cos(a), RY + 16 * math.sin(a)) for a in np.arange(.4, 6.2, 1.04)] + [(s * 15, y) for s in (-1, 1) for y in (-150, -118, -86, -54, -22)] + [(x, 121) for x in (-44, -22, 22, 44)]:
            m.frame((x, y, 0), (1, 0, 0) if abs(x) > 12 and y < 20 else (0, 1, 0))
            lamp(m, T, 6.4, 2)
        m.world()
        m.box((-.45, RY - .45, .1), (.45, RY + .45, 6.6), T["ashlar"], .95, .04)      # 時計の塔
        for n, p in (((0, -1, 0), (0, RY - .47, 5.7)), ((0, 1, 0), (0, RY + .47, 5.7))):
            disc(m, p, n, .40, T["paint"], (.93, .93, .90))
            m.beam(np.array(p) + np.array(n) * .02, np.array(p) + np.array(n) * .02 + (0, 0, .30), .03, .02, T["black"])
            m.beam(np.array(p) + np.array(n) * .02, np.array(p) + np.array(n) * .02 + (.18, 0, -.08), .04, .02, T["black"])
        for i in range(18):
            uptown.bicycle(m, T, (-50 + i * .62, 122.5, 0), .0, m.rng.uniform(.1, .5, 3))
        for x in (-30, -28.6, 30, 31.4):
            vending(m, T, (x, FRONT - .55, 0), (0, -1, 0), srgb(("#C8342E", "#E9E6DD", "#2C5FA8", "#C8342E")[int(abs(x)) % 4]))
        for a in np.arange(0, 2 * math.pi, .35):
            topiary(m, M, T, np.array([RX + 15.6 * math.cos(a), RY + 8.6 * math.sin(a), .1]), [(0, .5), (.3, .75), (.7, .6), (.85, .1)], 500, .09, (("leaf_green", 1),), .55, .08)
    put("Station_Things", c, S, things, 914, z=LIFT)

    def pachinko(m):                                      # ネオンの看板のパチンコ店
        F = Face((-11.5, .2), (11.5, .2))
        homes.pad(m, T, "walk", 24, 27, 2, "conc")
        m.block((-11.5, .2, 0), (11.5, 24, 13.5), T["tile"], T["roof_flat"], (.72, .66, .70))
        homes.front(m, T, F, 1, 22, .06, 3.4, "glass", 1.5)
        F.box(m, 0, 23, 3.6, 6.0, 0, .9, T["sign"], srgb("#C22A4A"), .03)
        m.text("パチンコ", F.p(11.5, 4.0, .92), (1, 0, 0), (0, 0, 1), 1.9, T["glow"], (.95, .85, .30), align=.5, gap=.25)
        for i in range(46):
            for z in (3.75, 5.85):
                F.pane(m, .15 + i * .5, .33 + i * .5, z - .07, z + .07, .92, T["glow"], ((.95, .9, .5), (.9, .35, .4), (.4, .7, .95))[i % 3])
        for k in range(5):                                # 光の帯の飾り
            t = np.linspace(0, math.pi, 25)
            m.tube([F.p(11.5 + (9.6 - k * 1.3) * math.cos(a), 6.3 + (6.6 - k * .95) * math.sin(a), .12) for a in t], .13, T["glow"], 6, tint=((.9, .25, .35), (.95, .75, .2), (.3, .75, .5), (.25, .55, .95), (.75, .4, .9))[k])
        m.box((-11.9, -1.2, 5.6), (-11.0, .2, 15.4), T["sign"], srgb("#F1EDE2"), .02)
        for x, d in ((-11.91, -1), (-10.99, 1)):
            m.text("パチンコ", (x, -.5, 15.0), (0, d, 0), (0, 0, 1), 1.15, T["sign"], srgb("#C22A4A"), vertical=True, gap=.9)
    pa = make("Station_Pachinko", c, pachinko, 915)
    place(pa, S, 50.0, 27.0, LIFT, -math.pi / 2)
    K = w.K
    T_ = K.family("tower")
    H_ = K.family("high")
    rows = []
    for i in range(7):                                    # 大通りの両わきのビル
        for s in (-1, 1):
            rows.append((T_[(i * 3 + (s > 0) * 5) % len(T_)] if (i + (s > 0)) % 4 else H_[(i + (s > 0)) % len(H_)], s * 12.2, -151 + i * 24.6, -s * math.pi / 2))
            rows.append((T_[(i * 5 + (s > 0) * 2 + 1) % len(T_)], s * 111.6, -151 + i * 24.6, s * math.pi / 2))
    for i in range(1, 4):
        rows.append((T_[(i * 4 + 1) % len(T_)], 50.0, 27 + i * 24.6, -math.pi / 2))
    for i in range(4):
        rows.append((T_[(i * 7 + 3) % len(T_)], -50.0, 27 + i * 24.6, math.pi / 2))
        for s in (-1, 1):
            rows.append((T_[(i * 2 + (s > 0) * 7) % len(T_)], s * 111.6, 21.2 + i * 24.6, s * math.pi / 2))
    P = np.array([(*S.world(x, y), S.z + LIFT) for _, x, y, _ in rows])
    street.strew("Station_Front_Buildings", c, K.c, P, [k for k, *_ in rows], [S.a - math.pi / 2 + a for *_, a in rows])
    scatter(w, "Station_Trees", S, [("ever_2", RX + x, RY + y, .7) for x, y in ((-9, 0), (9, 1), (-4, 5), (4.5, -5))] + [("keyaki_%d" % (i % 4), s * 40, 112, .62) for i, s in enumerate((-1, 1))] + [("keyaki_%d" % ((i + (s > 0)) % 4), s * 10.9, -138 + i * 24.6, .62) for i in range(6) for s in (-1, 1)])


# ------------------------------------------------------------------ 水族館
def palm(m, T, M, x, y, h, lean):
    r = m.rng
    P = catmull([(x, y, -.2), (x + lean * .3, y, h * .4), (x + lean, y + lean * .3, h)], 8)
    m.tube(P, np.interp(np.linspace(0, 1, len(P)), (0, .1, 1), (.26, .19, .14)), T["bark"], 9, tint=(1.05, .98, .88))
    c = P[-1]
    for i in range(18):
        a = i * 2.399 + r.uniform(-.2, .2)
        up = r.uniform(-.25, .9)
        d = np.array([math.cos(a), math.sin(a), 0])
        L = r.uniform(2.0, 2.7)
        t = np.linspace(0, 1, 9)
        C = c + d * (t * L)[:, None] + np.array([0, 0, 1]) * (up * L * t - (.55 + .5 * max(up, 0)) * L * t ** 2)[:, None]
        n = np.array([-d[1], d[0], 0])
        w_ = .42 * np.sin(np.pi * np.clip(t * .92 + .06, 0, 1)) ** .7
        for s in (1, -1):
            m.grid(np.stack([C, C + n * s * w_[:, None] - np.array([0, 0, 1]) * (w_ * .55)[:, None]], 1)[:, ::s], M["leaf_olive"], np.tile((.35 + .4 * r.random(), r.random(), 0), (8, 1)))


def fish(m, T, f, u, z, s, col, d=1):
    """壁の絵の魚"""
    t = np.linspace(0, 2 * math.pi, 15)[:-1]
    m.poly([f.p(u + s * math.cos(a), z + s * .45 * math.sin(a), .05) for a in t], T["paint"], col)
    m.poly([f.p(u - d * s * .85, z, .055), f.p(u - d * s * 1.55, z + s * .5, .055), f.p(u - d * s * 1.55, z - s * .5, .055)][::d], T["paint"], np.array(col) * .85)
    m.poly([f.p(u + d * s * .6 + s * .09 * math.cos(a), z + s * .12 + s * .09 * math.sin(a), .06) for a in t], T["paint"], (.9, .9, .9))
    m.poly([f.p(u + d * s * .62 + s * .045 * math.cos(a), z + s * .12 + s * .045 * math.sin(a), .065) for a in t], T["paint"], (.05, .05, .08))


def aquarium(w):
    T, M, S, c = w.T, w.M, ST["aquarium"], w.c["Landmarks"]
    lot(w, "aquarium", "paver", tint=(1.05, 1.05, 1.05))
    blue, white = srgb("#3E86B4"), (1.05, 1.05, 1.04)

    def hall(m):
        r = m.rng
        x0, x1, y0, y1 = -48, 26, 4, 48
        X = np.linspace(x0 - 2, x1 + 2, 77)
        z = 11.4 + 1.5 * np.sin((X - x0) / 74 * 5 * math.pi)
        for a, b, za, zb in zip(X[:-1], X[1:], z[:-1], z[1:]):      # 波の形の屋根と壁
            a_, b_ = max(a, x0), min(b, x1)
            if b_ > a_:
                m.add([(a_, y0, 0), (b_, y0, 0), (b_, y0, zb), (a_, y0, za)], [(0, 1, 2, 3)], T["stucco"], np.array([blue]) * .9, uv=[[(a_, 0), (b_, 0), (b_, zb), (a_, za)]])
                m.add([(b_, y1, 0), (a_, y1, 0), (a_, y1, za), (b_, y1, zb)], [(0, 1, 2, 3)], T["stucco"], np.array([blue]), uv=[[(b_, 0), (a_, 0), (a_, za), (b_, zb)]])
        for h, s in ((.0, 1), (-.7, -1)):
            m.grid(np.stack([np.column_stack([X, np.full(77, y), z + .7 + h]) for y in (y0 - 3, y1 + 1)], 1)[:, ::-s], T["alu"], white, smooth=True)
        for y in (y0 - 3, y1 + 1):
            m.grid(np.stack([np.column_stack([X, np.full(77, y), z]), np.column_stack([X, np.full(77, y), z + .7])], 1), T["alu"], white)
        m.wall((x0, y1), (x0, y0), 0, 11.4, T["stucco"], np.array(blue) * .95)
        m.wall((x1, y0), (x1, y1), 0, 11.4, T["stucco"], np.array(blue) * .95)
        F = Face((x0, y0), (x1, y0))
        F.pane(m, 0, 74, 0, 1.3, .02, T["tile"], (.75, .85, .95))
        cols = [srgb(q) for q in ("#F2A23C", "#F4E9D8", "#E8543C", "#F2D24A", "#9ED4E4", "#F0F4F6")]
        for i in range(22):
            fish(m, T, F, 4 + i * 3.05 + r.uniform(-.8, .8), r.uniform(2.6, 8.4), r.uniform(.45, 1.35), cols[i % 6], 1 if i % 4 else -1)
        t = np.linspace(0, 2 * math.pi, 40)               # くじら
        W = [(20 + 7.4 * math.cos(a) + (1.2 if math.cos(a) < -.6 else 0), 6.2 + 2.5 * math.sin(a) * (1 - .35 * (math.cos(a) < 0) * abs(math.cos(a)))) for a in t[:-1]]
        m.poly([F.p(u, q, .035) for u, q in W], T["paint"], srgb("#24548A"))
        m.poly([F.p(u, q, .035) for u, q in ((12.9, 6.3), (9.8, 9.0), (10.6, 6.4), (9.6, 4.4))], T["paint"], srgb("#24548A"))
        for i in range(6):
            m.tube([F.p(20.5 + 6.4 * math.cos(a) * (1 - i * .05), 5.6 - i * .22 + .4 * math.sin(a), .05) for a in np.linspace(-1.1, .5, 8)], .035, T["paint"], 4, tint=(.75, .85, .92))
        for i in range(60):
            u, q, s = r.uniform(1, 73), r.uniform(1.8, 10), r.uniform(.06, .22)
            m.tube([F.p(u + s * math.cos(a), q + s * math.sin(a), .05) for a in t[::4]], .02, T["paint"], 3, tint=(.8, .92, .98))
        homes.rooftop(m, T, -30, 24, 6, 42, 12.0, rail=False)
    put("Aquarium_Hall", c, S, hall, 921, z=LIFT)

    def atrium(m):
        o, R, H = (42.0, 20.0, 0), 15.0, 15.0
        a = half(1, 48)
        for z0, z1 in ((0.4, 5.0), (5.2, 9.9), (10.1, H)):
            m.grid(np.stack([np.column_stack([o[0] + R * np.cos(a), o[1] + R * np.sin(a), np.full(49, z)]) for z in (z1, z0)], 1), T["fac_glass"], smooth=False, uv=np.stack([np.column_stack([a * R, np.full(49, z)]) for z in (z1, z0)], 1))
        for z in (0, 5.0, 9.9, H):
            m.lathe([(R + .02, z), (R + .22, z), (R + .22, z + .4), (R + .02, z + .4)], T["alu"], o, 48, tint=white, smooth=False)
        for t in a[:-1:2]:
            m.beam((o[0] + (R + .1) * math.cos(t), o[1] + (R + .1) * math.sin(t), 0), (o[0] + (R + .1) * math.cos(t), o[1] + (R + .1) * math.sin(t), H), .14, .14, T["alu"], white)
        q = np.linspace(0, math.pi / 2, 9)
        m.lathe([((R + .2) * math.cos(e), H + .4 + 6.2 * math.sin(e)) for e in q], T["gloss"], o, 48, tint=(.30, .52, .62))
        for t in a[:-1:4]:
            m.tube([(o[0] + (R + .28) * math.cos(e) * math.cos(t), o[1] + (R + .28) * math.cos(e) * math.sin(t), H + .4 + 6.3 * math.sin(e)) for e in q], .11, T["alu"], 6, tint=white)
        m.rod((o[0], o[1], H + 6.4), (o[0], o[1], H + 10), .06, T["steel"], 6)
        # 入口のひさしと、名前の文字
        m.block((18, -3, 0), (34, 8, 5.0), T["fac_glass"], T["roof_flat"])
        homes.front(m, T, Face((18, -3), (34, -3)), 3, 13, .05, 3.0, "glass", 1.4)
        P = np.column_stack([np.linspace(8, 46, 20), -6.2 - 2.4 * np.sin(np.linspace(0, math.pi, 20))])
        rampart(m, P, 5.0, 8.1, .5, T["sign"], T["alu"], srgb("#1E5C94"))
        name = "チュラーミニ水族館"
        for i, ch in enumerate(name):
            u = (i + 1.0) / (len(name) + 1) * 19
            k = int(u)
            p, d = P[k] + (P[k + 1] - P[k]) * (u - k), unit(P[k + 1] - P[k])
            m.text(ch, (*(p + np.array([d[1], -d[0]]) * .04), 5.5), (*d, 0), (0, 0, 1), 2.1, T["sign"], (.95, .96, .97), align=.5)
        for x in (10, 18.5, 35.5, 44):
            m.rod((x, -5.8, 0), (x, -5.8, 5.0), .22, T["alu"], 14, tint=white)
        m.block((8, -6.2, 4.6), (46, 4, 5.0), T["alu"], T["roof_flat"], white, bottom=True)
    put("Aquarium_Atrium", c, S, atrium, 922, z=LIFT)

    def plaza(m):
        r = m.rng
        pool = oval(-8, -30, 15, 9.5)
        flat(m, T["water"], pool, .28)
        kerb(m, T["conc"], pool, .5, .55, 0, True, 1.1)
        for x, y, a, s in ((-10, -30, .5, 1.0), (-4.5, -31, .1, .82)):      # いるかの像
            t = np.linspace(0, 1, 15)
            ang = math.pi * (.94 - .80 * t)
            Q = np.column_stack([np.cos(ang) * 2.3, np.zeros(15), 1.0 + np.sin(ang) * 2.1]) * s
            Q = np.column_stack([x + Q[:, 0] * math.cos(a), y + Q[:, 0] * math.sin(a), Q[:, 2]])
            rad = np.interp(t, (0, .06, .14, .38, .7, .92, 1), (.05, .12, .30, .48, .34, .12, .06)) * s
            m.tube(Q, rad, T["gloss"], 14, tint=(.42, .56, .68))
            u = np.array([math.cos(a), math.sin(a), 0])
            n = np.array([-u[1], u[0], 0])
            e = Q[-1]
            for g in (-1, 1):
                m.prism([e, e + n * g * .75 * s + (0, 0, -.25 * s) + u * .35 * s, e + n * g * .18 * s + u * .1 * s], (0, 0, .07 * s), T["gloss"], (.38, .52, .64))
                p = Q[5] + n * g * .36 * s
                m.prism([p, p + n * g * .7 * s + (0, 0, -.65 * s), p + (0, 0, -.35 * s) + u * .3 * s], tuple(u * .08), T["gloss"], (.38, .52, .64))
            p = Q[7] + (0, 0, .40 * s)
            m.prism([p - u * .1 * s, p + u * .75 * s + (0, 0, .42 * s), p + u * .5 * s - (0, 0, .15 * s)], tuple(n * .08), T["gloss"], (.38, .52, .64))
            m.rod((x, y, .2), (x, y, 2.7 * s), .12, T["steel"], 8)
        for x, y, h in ((-58, -38, 8.5), (-50, -46, 7.6), (-30, -48, 8.8), (-24, -20, 7.4), (14, -46, 8.4), (24, -26, 7.8), (52, -20, 9.0), (62, -8, 8.0), (60, -44, 8.6), (36, -48, 7.6)):
            palm(m, T, M, x, y, h, r.uniform(-1, 1))
            kerb(m, T["conc"], oval(x, y, 1.3, 1.3, 16), .4, .2, 0, True, 1.05)
            flat(m, T["yard"], oval(x, y, 1.2, 1.2, 16), .3, .7)
        for x in (-64, -44, 6, 30, 48):
            m.frame((x, -30, 0), (1, 0, 0))
            lamp(m, T, 5.4, 2)
        for x, y, a in ((-28, -33, 0), (-28, -27, math.pi), (12, -33, 0), (-8, -43, 0), (-2, -43, 0)):
            m.frame((x, y, 0), (math.cos(a), math.sin(a), 0))
            bench(m, T, (.55, .68, .78))
        m.world()
        for i, k in enumerate(("#E8543C", "#F2D24A", "#3E86B4", "#F4F2EC", "#3E9A6A")):
            m.rod((-68 + i * 3.2, -54, 0), (-68 + i * 3.2, -54, 8), .05, T["steel"], 6)
            m.quad([(-68 + i * 3.2, -54, 6.6), (-66.2 + i * 3.2, -53.6, 6.5), (-66.2 + i * 3.2, -53.6, 7.7), (-68 + i * 3.2, -54, 7.8)], T["paint"], srgb(k))
        # 駐車場
        flat(m, T["asphalt"], [(-71, 0), (-52, 0), (-52, 56), (-71, 56)], .03)
        for i in range(17):
            y = 2 + i * 3.2
            flat(m, T["line"], [(-71, y), (-66, y), (-66, y + .12), (-71, y + .12)], .04)
            if r.random() < .6 and i < 16:
                k, q = CARS[int(r.integers(0, 10))]
                car(m, T, k, srgb(q), (-68.4, y + 1.65, .03), math.pi / 2)
    put("Aquarium_Plaza", c, S, plaza, 923, z=LIFT)
    scatter(w, "Aquarium_Trees", S, [("ever_2", x, 54, .9) for x in range(-44, 72, 9)] + [("ever_0", 68, y, .8) for y in (18, 28, 38, 48)] + [("ever_2", 66, 6, .8)])


# ------------------------------------------------------------------ 槻司邸
def tsukiji(w):
    T, M, S, c = w.T, w.M, ST["tsukiji"], w.c["Landmarks"]
    lot(w, "tsukiji", "park_lawn", tint=(.80, 1.02, .66))
    st, rf = (1.04, 1.01, .95), (.50, .54, .62)

    def manor(m):
        rows = [(1.5, 2.5), (5.4, 2.2)]
        for x0, x1, y0, y1, H, n in ((-30, -11, 10, 23, 8.6, 5), (11, 30, 10, 23, 8.6, 5), (-36, -26, 4, 25, 8.6, 2), (26, 36, 4, 25, 8.6, 2), (-11, 11, 7, 24, 12.4, 5)):
            m.block((x0 - .15, y0 - .15, -1), (x1 + .15, y1 + .15, 1.0), T["ashlar"], tint=.84)
            box_house(m, T, x0, y0, x1, y1, .9, H, "stucco", (1.0, .96, .86))
            F = faces(x0, y0, x1, y1)
            rr = rows + ([(9.1, 1.9)] if H > 10 else [])
            for i, f in enumerate(F):
                k = n if i in (0, 2) else max(2, int(f.L / 4.2))
                ranks(m, T, f, k, rr, 1.25, tint=st, skip=((2, 0), (2, 1)) if n == 5 and H > 10 and i == 0 else ())
                for z in (4.7, H - .55):
                    f.box(m, -.1, f.L + .1, z, z + .28, 0, .20, T["ashlar"], st)
                for u in (.0, f.L):                       # 角の飾り石
                    for q in np.arange(1.0, H - .8, .62):
                        f.box(m, u - (.55 if int(q / .62) % 2 else .38), u + (.55 if int(q / .62) % 2 else .38), q, q + .56, 0, .07, T["ashlar"], st)
            mansard(m, T, x0, y0, x1, y1, H, 3.0 if H < 10 else 3.6, 1.4, tint=rf)
        for x in (-27, -22.5, -18, 18, 22.5, 27):
            dormer(m, T, x, 10.4 if abs(x) < 26 else 4.4, 9.1, tint=rf)
        for x in (-6.5, 0, 6.5):
            dormer(m, T, x, 7.5, 13.1, 1.5, 1.9, 1.7, rf)
        for x in (-31, -13.5, 13.5, 31):                  # 煙突
            m.block((x - .6, 17, 8), (x + .6, 18.6, 15.5), T["brick"], T["conc"], (.95, .85, .8))
            m.box((x - .75, 16.85, 15.3), (x + .75, 18.75, 15.7), T["ashlar"], st)
        # 柱の立つ玄関
        for x in (-4.6, -1.7, 1.7, 4.6):
            m.lathe([(.55, .9), (.55, 1.2), (.40, 1.35), (.36, 5.6), (.40, 7.9), (.56, 8.1), (.56, 8.4)], T["ashlar"], (x, 3.2, 0), 20, tint=st)
        m.block((-5.6, 2.4, 8.4), (5.6, 7.1, 9.3), T["ashlar"], tint=st)
        m.add([(-5.9, 2.1, 9.3), (5.9, 2.1, 9.3), (0, 2.1, 11.7), (-5.9, 7, 9.3), (5.9, 7, 9.3), (0, 7, 11.7)], [(0, 1, 2), (4, 3, 5)], T["ashlar"], st, uv=[[(0, 0), (12, 0), (6, 2.4)]] * 2)
        for a, b in (((-5.9, 2.0), (0, 2.0)), ((0, 2.0), (5.9, 2.0))):
            z0, z1 = (9.3, 11.75) if a[0] < 0 else (11.75, 9.3)
            m.quad([(a[0], 2.0, z0), (b[0], 2.0, z1), (b[0], 7.1, z1), (a[0], 7.1, z0)], T["slate"], rf)
        F = Face((-11, 7), (11, 7))
        F.box(m, 9.6, 12.4, .9, 4.4, 0, .06, T["fence_wood"], (.36, .24, .17))
        for u in (10.3, 11.7):
            F.box(m, u - .5, u + .5, 1.2, 4.1, .06, .10, T["fence_wood"], (.44, .30, .22))
        F.box(m, 9.3, 12.7, 4.4, 4.75, 0, .22, T["ashlar"], st)
        cased(m, T, F, 11, 5.4, 1.7, 2.2, tint=st)
        for i in range(5):
            m.box((-6.4 - i * .3, 1.6 - i * .36, -.3), (6.4 + i * .3, 7, .9 - i * .18), T["ashlar"], .98, .02)
    put("Tsukiji_Manor", c, S, manor, 931, z=LIFT)

    def garden(m):
        r = m.rng
        W, Y0, Y1 = 61.5, -71.5, 71.5
        flat(m, T["gravel"], np.vstack([[(4.2, Y0 + .4)], oval(0, -32, 21, 21, 60)[np.r_[48:60, 0:43]], [(-4.2, Y0 + .4)]]), .02, (1.12, 1.06, .96), [oval(0, -32, 13.5, 13.5)])
        flat(m, T["gravel"], [(-9, -14), (9, -14), (9, 3), (-9, 3)], .024, (1.12, 1.06, .96))
        flat(m, T["gravel"], [(9, -4), (56, -4), (56, 2), (9, 2)], .02, (1.12, 1.06, .96))
        m.lathe([(5.2, 0), (5.2, .55), (4.8, .60), (4.7, .3)], T["ashlar"], (0, -32, 0), 40, tint=st, smooth=False)
        m.lathe([(0, .42), (4.75, .42)], T["water"], (0, -32, 0), 40)
        m.lathe([(.7, 0), (.5, 1.2), (1.9, 1.6), (2.0, 1.8), (.4, 1.75), (.3, 2.9), (1.0, 3.15), (1.0, 3.3), (.15, 3.3), (0, 3.9)], T["ashlar"], (0, -32, 0), 28, tint=st)
        kerb(m, T["ashlar"], oval(0, -32, 13.4, 13.4), .22, .2, 0, True, st)
        gate_wall(m, T, [(-4.6, Y0), (-W, Y0)][::-1], 1.2, "ashlar", st, iron=1.5)
        gate_wall(m, T, [(4.6, Y0), (W, Y0)], 1.2, "ashlar", st, iron=1.5)
        for P in ([(W, Y0), (W, Y1)], [(W, Y1), (-W, Y1)], [(-W, Y1), (-W, Y0)]):
            gate_wall(m, T, P, 2.7, "stucco", (.98, .94, .86))
        iron_gate(m, T, -4.0, 4.0, Y0 + .2, 3.4)
        for x in (-4.7, 4.7):
            m.box((x - .65, Y0 - .45, -.3), (x + .65, Y0 + .85, 3.6), T["ashlar"], st, .02)
            m.box((x - .8, Y0 - .6, 3.6), (x + .8, Y0 + 1.0, 3.85), T["ashlar"], 1.08, .02)
            m.lathe([(.12, 3.85), (.30, 4.1), (.34, 4.6), (.10, 4.8), (0, 4.95)], T["glow"], (x, Y0 + .2, 0), 14, tint=(.85, .78, .58))
        m.box((4.35, Y0 - .50, 1.4), (5.05, Y0 - .45, 2.6), T["ashlar"], .55)
        m.text("槻司", (4.7, Y0 - .51, 2.5), (1, 0, 0), (0, 0, 1), .46, T["paint"], (.08, .08, .08), vertical=True)
        for s in (-1, 1):                                 # 幾何学もようの植え込み
            for x0, y0, x1, y1 in ((25, -62, 57, -40), (25, -36, 57, -12)):
                P = [(s * x0, y0), (s * x1, y0), (s * x1, y1), (s * x0, y1)]
                for a, b in zip(P, P[1:] + P[:1]):
                    m.hedge(a, b, .7, 0, .8, M["leaf_green"], 60, .11, .55, T["green"])
                cx, cy = s * (x0 + x1) / 2, (y0 + y1) / 2
                m.hedge((cx, y0 + 1), (cx, y1 - 1), .6, 0, .6, M["leaf_green"], 60, .11, .55, T["green"])
                topiary(m, M, T, np.array([cx, cy, 0]), [(0, .9), (.6, 1.15), (2.2, .7), (3.6, .05)], 3000, .10, (("leaf_deep", 1),), .5, .05)
                q = np.column_stack([r.uniform(min(P[0][0], P[1][0]), max(P[0][0], P[1][0]), 500), r.uniform(y0, y1, 500), np.full(500, .22)])
                leaf_quads(m, M["leaf_rust"], q, unit(r.normal(0, .5, (500, 3)) + (0, 0, 1)), r.uniform(.12, .25, 500), r.uniform(.5, 1.0, 500))
        m.block((44, 4, -.5), (58, 14, 4.2), T["stucco"], T["roof_flat"], (1.0, .96, .86))      # 車庫
        roof(m, T, 44, 4, 58, 14, 4.2, "hip", .5, .4, "slate", tint=rf)
        for x in (47.5, 54.5):
            m.box((x - 2.5, 3.9, 0), (x + 2.5, 4.02, 3.0), T["fence_wood"], (.42, .30, .22), .02)
        car(m, T, "sedan", srgb("#16181E"), (-6, -9, .03), math.pi / 2)
        pool = [(-24, 40), (-6, 40), (-6, 50), (-24, 50)]
        flat(m, T["water"], pool, .06)
        kerb(m, T["ashlar"], pool, .16, .6, 0, True, st)
        for x in (-20, -14, 12, 18):
            m.frame((x, 35, 0), (1, 0, 0))
            lamp(m, T, 3.6, 1)
        m.world()
    put("Tsukiji_Garden", c, S, garden, 932, z=LIFT)
    keys = ("ever_0", "ever_1", "ever_2", "keyaki_1", "maple_0", "tall_0", "cherry_1", "elm_0")
    scatter(w, "Tsukiji_Trees", S, [(keys[(i * 5) % 8], s * (56 - (i % 3) * 5), 22 + i * 6.4, .9 + .1 * (i % 3)) for i in range(8) for s in (-1, 1)] + [(keys[(i * 3) % 8], -48 + i * 8.6, 65 - (i % 2) * 6, .95) for i in range(12)] + [("column", s * x, y, 1.0) for s in (-1, 1) for x, y in ((8, -58), (8, -64), (12, -8), (20, -6))])


# ------------------------------------------------------------------ アパート
def apartment(w):
    T, M, S, c = w.T, w.M, ST["apartment"], w.c["Landmarks"]
    lot(w, "apartment", "gravel", step=8.0, tint=.92)

    def flats(m):
        m.frame((-6, 2, 0), (1, 0, 0))
        homes.old_flats(m, T, M, 5, False)
        m.world()
    put("Apartment_Building", c, S, flats, 941, z=LIFT)

    def yard(m):
        r = m.rng
        for a, b in (((-20.2, -17), (-20.2, 17.2)), ((-20.2, 17.2), (20.2, 17.2)), ((20.2, 17.2), (20.2, -17)), ((-20.2, -17), (-4, -17)), ((12, -17), (20.2, -17))):
            homes.fence_cb(m, T, a, b, 1.25)
        flat(m, T["asphalt"], [(6, -17), (19.8, -17), (19.8, 6), (6, 6)], .02, .95)
        for i in range(5):
            flat(m, T["line"], [(19.4 - 5, -14 + i * 3.6), (19.4, -14 + i * 3.6), (19.4, -13.88 + i * 3.6), (14.4, -13.88 + i * 3.6)], .03)
        for i, y in enumerate((-12.1, -4.9, -1.3)):
            k, q = CARS[(i * 3 + 1) % 10]
            car(m, T, k, srgb(q), (16.8, y, .02), math.pi / 2)
        car(m, T, CARS[2][0], srgb(CARS[2][1]), (3.4, -7.2, 0), .06)
        for i in range(6):
            uptown.bicycle(m, T, (-18.4 + i * .65, -3.2, 0), 0, r.uniform(.1, .5, 3))
        m.box((-19.0, -4.4, 2.1), (-14.0, -2.0, 2.18), T["metal_roof"], .85)
        for x in (-18.8, -14.2):
            m.rod((x, -3.2, 0), (x, -3.2, 2.1), .04, T["steel"], 6)
        vending(m, T, (-6, -16.2, 0), (0, -1, 0), srgb("#C8342E"))
        m.box((-3.4, -16.9, 1.2), (-1.0, -16.8, 1.7), T["sign"], (.88, .86, .80))
        m.text("みさき荘", (-2.2, -16.91, 1.32), (1, 0, 0), (0, 0, 1), .30, T["sign"], (.12, .10, .10), align=.5)
        for x in (-3.3, -1.1):
            m.rod((x, -16.85, 0), (x, -16.85, 1.7), .03, T["steel"], 6)
        for x, y in ((-15, 15.5), (-8, 15.5), (0, 15.8), (9, 15.5)):
            m.bush((x, y, .6), .9, M["leaf_green"], 260, .14, .55, 1.0, T["green"])
        q = np.column_stack([r.uniform(-19.5, 6, 1500), r.uniform(-16.5, 17, 1500), np.zeros(1500)])
        k = near(np.array([(-20, -17), (6, -17), (6, 17), (-20, 17)]), q[:, :2]) < 1.2
        q = np.vstack([q[k], np.repeat(q[~k][:34], 18, 0) + r.normal(0, 1, (612, 3)) * (.10, .10, 0)])      # へりの草と、ところどころの株
        tufts(m, M, q, (.06, .24))
        pole(m, T, -21.6, -19.0, -.1, 10.5, 2, True, 0, True)
    put("Apartment_Yard", c, S, yard, 942, z=LIFT)
    scatter(w, "Apartment_Trees", S, [("cherry_1", -17.5, 9, 1.0), ("ever_2", 17.6, 12.5, .7), ("rust_2", -16.5, -13, .9)])


# ------------------------------------------------------------------ 三咲町商店街
def signboard(m, T, x0, x1, y, z0, z1, text, bg, ink, size, back=True):
    m.box((x0, y - .15, z0), (x1, y + .15, z1), T["sign"], srgb(bg), .02)
    for s in ((-1, 1) if back else (-1,)):
        m.text(text, ((x0 + x1) / 2, y + s * .16, (z0 + z1) / 2 - size * .40), (-s, 0, 0), (0, 0, 1), size, T["sign"], srgb(ink), align=.5, gap=.10)


def arcade(w):
    T, M, S, c = w.T, w.M, ST["arcade"], w.c["Landmarks"]
    lot(w, "arcade", "walk_red", step=8.0, tint=(1.0, .96, .90))
    names = ["青果", "精肉店", "べんとう", "くつの店", "和菓子", "まっどべあ", "酒店", "時計店", "パン工房", "鮮魚", "洋品店", "書店", "花", "薬局", "文具", "食堂"]
    HW, Y0, pitch = 3.7, -33.6, 8.4
    for i in range(16):
        s, k = (-1, 1)[i % 2], i // 2
        n = names[i]

        def fn(m, n=n, i=i):
            if n != "まっどべあ":
                homes.shop(m, T, M, 2 + (i % 5 == 0), n, False)
                return
            x0, x1, y0, y1 = -4.1, 4.1, .25, 12.0         # 中華料理の店
            box_house(m, T, x0, y0, x1, y1, 0, 6.8, "tile", (1.0, .88, .80))
            F = faces(x0, y0, x1, y1)[0]
            homes.front(m, T, F, .5, 7.7, .05, 2.4, "glass", 1.3)
            F.box(m, .1, 8.1, 2.7, 4.0, 0, .30, T["sign"], srgb("#B8281E"), .02)
            m.text("中華 まっどべあ", F.p(4.1, 3.02, .32), (1, 0, 0), (0, 0, 1), .78, T["sign"], srgb("#F6DE8A"), align=.5)
            for u in (.15, 8.05):
                F.box(m, u - .16, u + .16, 0, 6.6, 0, .34, T["sign"], srgb("#A82418"), .02)
            # そりのある緑の屋根
            m.grid(np.stack([np.array([F.p(-.6 + 9.4 * u, z + .35 * abs(2 * u - 1) ** 3, o) for u in np.linspace(0, 1, 15)]) for z, o in ((5.0, 0), (4.35, 1.3))], 1)[:, ::-1], T["kawara"], (.45, .85, .62))
            for u in np.linspace(.9, 7.3, 5):
                uptown.lantern(m, T, *F.p(u, 0, 1.0)[:2], 2.35, .20, .50, "#C8281E", "")
            for u in (2.1, 6.1):
                window(m, T, F, u, 5.0, 2.2, 1.2, "alu_dark")
            flat_roof(m, T, x0, y0, x1, y1, 6.8, .5, "tile", (1.0, .88, .80))
            uptown.aboard(m, T, 3.2, -.55, .6, .95, "#F4EFE2", [("本日の定食", .5, .10, .17, "#B8281E", False), ("炒飯", .5, .38, .30, "#26262C", False), ("餃子", .5, .66, .30, "#26262C", False)])
        ob = make("Arcade_Shop_%02d" % i, c, fn, 950 + i)
        place(ob, S, s * HW, Y0 + pitch * (k + .5), LIFT, -s * math.pi / 2)

    def cover(m):                                         # 半透明の丸い屋根
        a = np.linspace(0, math.pi, 11)
        ys = np.arange(Y0, -Y0 + .1, 4.2)
        z0, R = 7.5, 3.75
        G = np.stack([np.stack([np.column_stack([R * np.cos(a), np.full(11, y), z0 + R * .72 * np.sin(a)])]) for y in ys], 0)[:, 0]
        m.grid(G, T["clear"], (.9, .95, 1.0))
        for y in ys:
            m.tube([(R * math.cos(t), y, z0 + R * .72 * math.sin(t)) for t in a], .07, T["steel"], 6, tint=(.75, .85, .80))
            for x in (-R, R):
                m.box((x - .09, y - .09, 0), (x + .09, y + .09, z0 + .1), T["steel"], (.60, .78, .70))
            m.beam((-R, y, z0), (R, y, z0), .08, .10, T["steel"], (.75, .85, .80))
        for x in (-R, 0, R):
            m.beam((x, ys[0], z0 + (R * .72 if x == 0 else 0)), (x, ys[-1], z0 + (R * .72 if x == 0 else 0)), .08, .12, T["steel"], (.75, .85, .80))
        for y in ys[:-1] + 2.1:
            m.box((-.6, y - .1, z0 - .35), (.6, y + .1, z0 - .25), T["glow"], (.95, .92, .85))
            for x in (-3.0, 3.0):
                m.rod((x, y, z0 - .8), (x, y, z0 + .1), .02, T["steel"], 4)
                disc(m, (x, y - .05, z0 - 1.1), (0, -1, 0), .33, T["paint"], ((.86, .42, .34), (.90, .74, .30), (.42, .62, .42))[int(abs(y)) % 3])
        for y in (Y0 - .6, -Y0 + .6):                     # 入口のアーチ
            for x in (-4.3, 4.3):
                m.box((x - .3, y - .3, 0), (x + .3, y + .3, 8.0), T["sign"], srgb("#2E6E58"), .03)
            t = np.linspace(.35, math.pi - .35, 17)
            P = np.array([(4.9 * math.cos(q) / math.cos(.35), 7.0 + 2.6 * math.sin(q)) for q in t])
            m.grid(np.stack([np.column_stack([P[:, 0], np.full(17, y - .22), P[:, 1] + h]) for h in (1.7, 0)], 1)[::-1], T["sign"], srgb("#F0E8D4"))
            m.grid(np.stack([np.column_stack([P[:, 0], np.full(17, y + .22), P[:, 1] + h]) for h in (1.7, 0)], 1), T["sign"], srgb("#F0E8D4"))
            for h in (0, 1.7):
                m.tube(np.column_stack([P[:, 0], np.full(17, y), P[:, 1] + h]), .24, T["sign"], 6, tint=srgb("#C8452E"))
            for i, ch in enumerate("三咲町商店街"):
                q = math.pi - .35 - (i + .5) / 6 * (math.pi - .7)
                p = np.array([4.9 * math.cos(q) / math.cos(.35), 7.0 + 2.6 * math.sin(q) + .28])
                tn = unit(np.array([-4.9 * -math.sin(q), 2.6 * -math.cos(q)]))
                m.text(ch, (p[0], y - .24, p[1]), (tn[0], 0, tn[1]), (-tn[1], 0, tn[0]), 1.12, T["sign"], srgb("#8A2A1E"), align=.5)
                m.text(ch, (-p[0], y + .24, p[1]), (-tn[0], 0, tn[1]), (tn[1], 0, tn[0]), 1.12, T["sign"], srgb("#8A2A1E"), align=.5)
    put("Arcade_Roof", c, S, cover, 970, z=LIFT)

    def things(m):
        r = m.rng
        for i in range(9):
            uptown.bicycle(m, T, ((-1) ** i * 3.1, -28 + i * 6.6, 0), (-1) ** i * .3, r.uniform(.1, .5, 3))
        for i in range(12):
            uptown.nobori(m, T, (-1) ** i * 3.45, -31 + i * 5.4, "大売出し" if i % 3 else "特価", ("#C8342E", "#E0A83A", "#2E6E9A")[i % 3], side=-((-1) ** i))
        for x, y in ((-24, -30), (-24, 24), (24, -26), (24, 28)):
            m.bush((x, y, .8), 1.1, M["leaf_green"], 400, .14, .5, 1.0, T["green"])
        for s in (-1, 1):                                 # 裏の通り
            flat(m, T["asphalt"], [(s * 19.8, -34), (s * 27, -34), (s * 27, 34), (s * 19.8, 34)][::s], .02)
    put("Arcade_Things", c, S, things, 971, z=LIFT)

    # 大通り（R2）の交差点の、駅のほうから見える門
    def gate(m):
        for x in (-7.6, 7.6):
            m.rod((x, 0, -.1), (x, 0, 7.6), .22, T["steel"], 14, tint=(.55, .78, .70))
            m.lathe([(.42, 0), (.42, .5), (.24, .7)], T["conc"], (x, 0, 0), 14)
        for z in (6.0, 7.5):
            m.beam((-7.6, 0, z), (7.6, 0, z), .16, .16, T["steel"], (.55, .78, .70))
        signboard(m, T, -5.6, 5.6, 0, 6.05, 7.5, "三咲町商店街", "#2E6E58", "#F6EFD8", 1.05)
        for x in np.linspace(-6.6, 6.6, 12):
            m.lathe([(0, .16), (.10, .08), (.10, -.08), (0, -.16)], T["glow"], (x, 0, 5.75), 10, tint=(.92, .82, .55))
    g = make("Arcade_Street_Gate", c, gate, 972)
    p = tm.px(875, 875) + (0, 15.5)
    g.location = (*p, float(tm.height(*p)))


# ------------------------------------------------------------------ 旧校舎
def old_school(w):
    T, M, S, c = w.T, w.M, ST["old_school"], w.c["Landmarks"]
    lot(w, "old_school", "dirt", step=8.0, tint=(.80, .78, .72))
    wood, trim = (.40, .31, .25), (.62, .55, .47)

    def body(m):
        r = m.rng
        for x0, x1, y0, y1 in ((-31, 31, 8, 17), (-31, -20, 17, 30)):
            m.block((x0 + .1, y0 + .1, -1), (x1 - .1, y1 - .1, .6), T["conc"], tint=.62)
            box_house(m, T, x0, y0, x1, y1, .55, 7.6, "siding", wood)
            roof(m, T, x0, y0, x1, y1, 7.6, "hip", .52, .75, "kawara", tint=(.72, .72, .75))
            for i, f in enumerate(faces(x0, y0, x1, y1)):
                n = max(2, int(f.L / 2.6))
                for j in range(n):
                    u = f.L * (j + .5) / n
                    if i == 0 and x1 > 0 and abs(u - 31) < 3.4:
                        continue
                    for z in (1.45, 4.85):
                        if r.random() < .10:              # 板を打ちつけた窓
                            f.box(m, u - .95, u + .95, z, z + 1.7, 0, .03, T["black"])
                            for q in range(4):
                                f.box(m, u - 1.05, u + 1.05, z + .1 + q * .42, z + .34 + q * .42, .03, .06, T["fence_wood"], np.array(trim) * r.uniform(.8, 1.1))
                            continue
                        window(m, T, f, u, z, 1.9, 1.7, "white", "slide", True, 0)
                        for q in (.36, .72):
                            f.box(m, u - .95, u + .95, z + 1.7 * q - .015, z + 1.7 * q + .015, .01, .035, T["white"], .85)
                        for q in (-.475, .475):
                            f.box(m, u + q - .012, u + q + .012, z, z + 1.7, .01, .035, T["white"], .85)
                for z in (.5, 3.85, 7.3):
                    f.box(m, -.05, f.L + .05, z, z + .20, 0, .06, T["fence_wood"], trim)
                for u in np.linspace(0, f.L, n // 2 + 1):
                    f.box(m, u - .09, u + .09, .5, 7.5, 0, .05, T["fence_wood"], trim)
        # 真ん中の玄関：切妻のはり出しと、止まった時計
        m.block((-3.1, 4.7, -1), (3.1, 8.2, .45), T["conc"], tint=.62)
        box_house(m, T, -3.2, 4.6, 3.2, 8.2, .4, 9.0, "siding", wood)
        roof(m, T, -3.2, 4.6, 3.2, 12.0, 9.0, "gable", .8, .55, "kawara", "y", "siding", wood, tint=(.72, .72, .75))
        F = Face((-3.2, 4.6), (3.2, 4.6))
        for u in (0, 6.4):
            F.box(m, u - .12, u + .12, .4, 9.0, 0, .06, T["fence_wood"], trim)
        window(m, T, F, 3.2, 5.0, 2.4, 1.6, "white", "slide", True, 0)
        disc(m, (0, 4.52, 9.3), (0, -1, 0), .62, T["paint"], (.72, .70, .62))
        disc(m, (0, 4.54, 9.3), (0, -1, 0), .72, T["fence_wood"], trim)
        m.beam((0, 4.49, 9.3), (.10, 4.49, 9.72), .04, .02, T["black"])
        m.beam((0, 4.48, 9.3), (-.28, 4.48, 9.18), .05, .02, T["black"])
        m.box((-2.6, 2.2, 3.35), (2.6, 4.7, 3.55), T["fence_wood"], trim)
        for x in (-2.3, 2.3):
            m.box((x - .11, 2.4, .2), (x + .11, 2.62, 3.35), T["fence_wood"], trim)
        F.box(m, 1.6, 4.8, .5, 2.9, 0, .05, T["fence_wood"], (.34, .26, .21))
        for u in (2.4, 3.2, 4.0):
            F.box(m, u - .03, u + .03, .5, 2.9, .05, .08, T["fence_wood"], trim)
        for i in range(3):
            m.box((-2.4 - i * .3, 2.0 - i * .4, -.3), (2.4 + i * .3, 4.7, .42 - i * .16), T["conc"], .75, .02)
        # 平屋の講堂と、渡り廊下
        box_house(m, T, 34, 18, 50, 32, -.4, 4.6, "siding", np.array(wood) * 1.08)
        roof(m, T, 34, 18, 50, 32, 4.6, "gable", .5, .6, "metal_roof", "y", "siding", wood, tint=(.62, .42, .34))
        for f in faces(34, 18, 50, 32)[1::2]:
            ranks(m, T, f, 5, [(1.5, 2.0)], 1.5, lambda m, T, f, u, z, w, h: window(m, T, f, u, z, w, h, "white", "slide", True, 0))
        for x in np.arange(31, 35, 1.9):
            for y in (13.2, 15.4):
                m.box((x - .06, y - .06, 0), (x + .06, y + .06, 2.6), T["fence_wood"], trim)
    put("Old_School_House", c, S, body, 981, z=LIFT)

    def yard(m):
        r = m.rng
        P = [(-56, -41), (-5, -41)], [(5, -41), (56, -41)], [(56, -41), (56, 41)], [(56, 41), (-56, 41)], [(-56, 41), (-56, -41)]
        for a, b in P:                                    # かたむいた木のさく
            L = math.dist(a, b)
            d = unit(np.subtract(b, a))
            for u in np.arange(0, L, 2.2):
                p = np.array(a) + d * u
                h, t = r.uniform(.9, 1.25), r.normal(0, .10, 2)
                m.beam((*p, -.2), (p[0] + t[0], p[1] + t[1], h), .10, .10, T["fence_wood"], (.62, .56, .50))
                if r.random() < .8:
                    q = p + d * 2.2
                    for z in (.45, .85):
                        m.beam((*p, z + r.normal(0, .04)), (*q, z + r.normal(0, .07)), .03, .10, T["fence_wood"], np.array((.62, .56, .50)) * r.uniform(.8, 1.15))
        for x in (-4.4, 4.4):
            m.box((x - .45, -41.5, -.3), (x + .45, -40.6, 2.4), T["rubble"], .9)
            m.box((x - .55, -41.6, 2.4), (x + .55, -40.5, 2.6), T["conc"], .7)
        m.box((-4.72, -41.55, .9), (-4.08, -41.5, 2.2), T["fence_wood"], (.36, .28, .22))
        m.text("旧校舎", (-4.4, -41.56, 2.12), (1, 0, 0), (0, 0, 1), .38, T["paint"], (.75, .72, .64), vertical=True)
        for z in (.55, 1.0):                              # 入口をふさぐ綱と札
            m.tube([(-3.95, -41, z + .1), (-1.6, -41, z - .06), (1.6, -41, z - .06), (3.95, -41, z + .1)], .025, T["rust"], 5)
        m.box((-.55, -41.06, .62), (.55, -41.02, 1.12), T["sign"], (.85, .83, .74))
        m.text("立入禁止", (0, -41.07, .76), (1, 0, 0), (0, 0, 1), .24, T["sign"], (.70, .10, .08), align=.5)
        for x in (-44, -40.5, -37):                       # 鉄棒
            for a in (x, x + 2.4):
                m.rod((a, -10, 0), (a, -10, 1.5 + (x + 44) * .06), .04, T["rust"], 7)
            m.rod((x, -10, 1.5 + (x + 44) * .06), (x + 2.4, -10, 1.5 + (x + 44) * .06), .02, T["rust"], 6)
        q = np.column_stack([r.uniform(-55, 55, 26000), r.uniform(-40, 40, 26000), np.zeros(26000)])
        k = tm.noise(q[:, 0], q[:, 1], 14, 77) + r.normal(0, .25, len(q))
        q = q[(k > .25) & ~((np.abs(q[:, 0]) < 31) & (q[:, 1] > 8) & (q[:, 1] < 17))][:9000 if not w.draft else 2500]
        tufts(m, M, q, (.15, .7), "leaf_dry")
        tufts(m, M, q[::3] + (.1, .1, 0), (.1, .5), "leaf_olive")
        p = np.column_stack([r.uniform(-55, 55, 3000), r.uniform(-40, 7.5, 3000)])
        litter(m, M, p, .005, (.08, .16))
        for x0, y, x1, h in ((-31, 7.9, -23, 6.5), (24, 7.9, 31, 5.0)):      # つた
            n = 1600
            a, b = r.uniform(x0, x1, n), h * r.random(n) ** 1.3
            g = b < h * (.55 + .45 * np.sin(a * 2.1) ** 2)
            leaf_quads(m, M["leaf_rust"], np.column_stack([a[g], np.full(g.sum(), y - .06), b[g] + .1]), unit(r.normal(0, .4, (g.sum(), 3)) + (0, -1, .3)), r.uniform(.14, .28, g.sum()), r.uniform(.2, .9, g.sum()))
    put("Old_School_Yard", c, S, yard, 982, z=LIFT)
    keys = ("cherry_0", "cherry_1", "ever_1", "elm_0", "ever_0", "keyaki_2", "rust_1", "tall_0")
    scatter(w, "Old_School_Trees", S, [("cherry_%d" % (i % 3), -48 + i * 12.4 + (6 if i > 3 else 0), -35, 1.15) for i in range(8)] + [(keys[i % 8], -52 + i * 9.4, 37, 1.1) for i in range(12)] + [(keys[(i * 3) % 8], s * 51, -20 + i * 11, 1.0) for i in range(5) for s in (-1, 1)])


# ------------------------------------------------------------------ 礼園女学院
def reien(w):
    T, M, S, c = w.T, w.M, ST["reien"], w.c["Landmarks"]
    lot(w, "reien", "park_lawn", tint=(.82, 1.0, .70))
    br, st, rf = (1.0, .92, .88), (1.03, 1.0, .94), (.46, .50, .58)

    def block(m, x0, y0, x1, y1, H, n, rows, pitch=1.0, kind="gable", axis=None, sides=(0, 1, 2, 3)):
        m.block((x0 - .15, y0 - .15, -1.2), (x1 + .15, y1 + .15, .7), T["ashlar"], tint=.88)
        box_house(m, T, x0, y0, x1, y1, .6, H, "brick", br)
        roof(m, T, x0, y0, x1, y1, H, kind, pitch, .45, "slate", axis, "brick", br, tint=rf, gutter="ashlar")
        for i, f in enumerate(faces(x0, y0, x1, y1)):
            if i in sides:
                k = n if i % 2 == 0 else max(1, int(f.L / 4.6))
                ranks(m, T, f, k, rows, 1.35, tint=st)
            for z in (4.35, H - .45):
                f.box(m, -.1, f.L + .1, z, z + .24, 0, .16, T["ashlar"], st)

    def main_(m):
        R3 = [(1.4, 2.2), (5.1, 2.1), (8.7, 1.9)]
        block(m, -38, 14, 38, 27, 11.6, 17, R3, .95)
        for s in (-1, 1):
            a, b = sorted((s * 27, s * 39.5))
            block(m, a, 8, b, 32, 11.6, 3, R3, 1.25, "gable", "y", (1, 2, 3, 0))
            gothic(m, T, Face((a, 8), (b, 8)), 6.25, 12.9, 1.3, 3.0, tint=st)
        belfry(m, T, 0, 12.4, 4.0, 22.0, "brick", br, 11.0, st, rf)
        for x in (-31, -14, 14, 31):
            m.block((x - .7, 22, 11), (x + .7, 24, 20.5), T["brick"], T["conc"], br)
            m.box((x - .85, 21.85, 20.2), (x + .85, 24.15, 20.6), T["ashlar"], st)
    put("Reien_Main_Building", c, S, main_, 991, z=LIFT)

    def chapel(m):
        nave(m, T, 6.2, -12, 16, 8.4, "brick", br, 6, 1.25, rf, st, (1.2, 4.6))
        belfry(m, T, 0, -14.6, 2.7, 17.5, "brick", br, 10.0, st, rf)
    put("Reien_Chapel", c, S, chapel, 992, x=74, y=-14, z=LIFT)

    def dormitory(m):
        R3 = [(1.4, 1.9), (4.9, 1.9), (8.3, 1.7)]
        block(m, -98, -32, -84, 40, 11.2, 3, R3, .8, "hip")
        block(m, -84, 27, -58, 40, 11.2, 6, R3, .8, "hip")
        for y in np.arange(-26, 24, 9.0):
            m.box((-84, y, .1), (-82.6, y + 1.6, .5), T["ashlar"], st)
    put("Reien_Dormitory", c, S, dormitory, 993, z=LIFT)

    def cloister(m):                                      # 棟をつなぐ、アーチの並ぶ回廊
        for P in ([(38, 9), (38, 4), (62, 4)], [(-38, 9), (-38, 4), (-84, 4)]):
            for a, b in zip(P[:-1], P[1:]):
                a, b = np.array(a, float), np.array(b, float)
                L = math.dist(a, b)
                k = max(1, int(round(L / 2.7)))
                d = (b - a) / L
                n = np.array([-d[1], d[0]])
                for o in (-1.6, 1.6):
                    A, B = a + n * o, b + n * o
                    f = Face(A, B)
                    for i in range(k + 1):
                        m.lathe([(.22, 0), (.22, .25), (.15, .32), (.14, 2.2), (.23, 2.35), (.23, 2.5)], T["ashlar"], (*(A + d * L * i / k), 0), 12, tint=st)
                    for i in range(k):                    # アーチ
                        t = np.linspace(0, math.pi, 9)
                        w_ = L / k / 2
                        for p, q in zip(t[:-1], t[1:]):
                            u = [L * (i + .5) / k + (w_ - .14) * math.cos(v) for v in (p, q)]
                            z = [2.5 + .95 * math.sin(v) for v in (p, q)]
                            for g, e in ((.12, 1), (-.12, -1)):
                                m.quad([f.p(u[0], z[0], g), f.p(u[0], 3.75, g), f.p(u[1], 3.75, g), f.p(u[1], z[1], g)][::e], T["ashlar"], st)
                            m.quad([f.p(u[0], z[0], .12), f.p(u[1], z[1], .12), f.p(u[1], z[1], -.12), f.p(u[0], z[0], -.12)], T["ashlar"], st)
                        for e in (i, i + 1):
                            u = L * e / k
                            f.box(m, max(0, u - .15), min(L, u + .15), 2.5, 3.75, -.12, .12, T["ashlar"], st)
                z0 = 3.75
                m.quad([(*(a + n * -2.0), z0), (*(b + n * -2.0), z0), (*b, z0 + 1.2), (*a, z0 + 1.2)], T["slate"], rf)
                m.quad([(*a, z0 + 1.2), (*b, z0 + 1.2), (*(b + n * 2.0), z0), (*(a + n * 2.0), z0)], T["slate"], rf)
                Q = [a - n * 1.8, b - n * 1.8, b + n * 1.8, a + n * 1.8]
                flat(m, T["flag"], Q, .10, .95)
    put("Reien_Cloister", c, S, cloister, 994, z=LIFT)

    def yard(m):
        stone = (1.02, .98, .92)
        flat(m, T["flag"], [(-3, -82), (3, -82), (3, -46), (-3, -46)], .03, stone)
        sheet(m, T["asphalt"], [(-3.2, -87.2), (3.0, -87.2), (2.7, -82), (-2.7, -82)], lambda x, y: .03 - .20 * smooth(-83, -87.2, y), .9, tint=.95)     # 外の道へ下りる
        flat(m, T["flag"], oval(0, -34, 15, 13), .03, stone, [oval(0, -34, 9, 7.5)])
        flat(m, T["flag"], [(-3, -22), (3, -22), (3, 7.8), (-3, 7.8)], .03, stone)
        for s in (-1, 1):
            flat(m, T["flag"], [(s * 14, -35.4), (s * 72, -35.4), (s * 72, -32.6), (s * 14, -32.6)][::s], .032, stone)
        flat(m, T["flag"], [(72.6, -48), (75.4, -48), (75.4, -31.5), (72.6, -31.5)], .034, stone)
        m.lathe([(3.4, 0), (3.4, .5), (3.0, .55), (2.9, .25)], T["ashlar"], (0, -34, 0), 32, tint=st, smooth=False)
        m.lathe([(0, .38), (3.0, .38)], T["water"], (0, -34, 0), 32)
        m.lathe([(.8, 0), (.7, .9), (.5, 1.0), (.45, 2.2), (.62, 2.35)], T["ashlar"], (0, -34, 0), 16, tint=st)
        m.lathe([(.42, 2.35), (.50, 2.7), (.34, 3.5), (.30, 4.1), (.36, 4.4), (.16, 4.72), (.19, 4.95), (.15, 5.2), (0, 5.3)], T["ashlar"], (0, -34, 0), 14, tint=(1.1, 1.08, 1.04))      # 像
        for a in np.arange(0, 2 * math.pi, math.pi / 4):
            m.hedge((8.0 * math.cos(a + .12), -34 + 6.6 * math.sin(a + .12)), (8.0 * math.cos(a + .66), -34 + 6.6 * math.sin(a + .66)), .7, 0, .7, M["leaf_green"], 90, .10, .55, T["green"])
        W, D = 116.5, 81.8
        gate_wall(m, T, [(-W, -D), (-5.2, -D)], 1.1, "brick", br, iron=1.6)
        gate_wall(m, T, [(5.2, -D), (W, -D)], 1.1, "brick", br, iron=1.6)
        for P in ([(W, -D), (W, D)], [(W, D), (-W, D)], [(-W, D), (-W, -D)]):
            gate_wall(m, T, P, 2.6, "brick", br)
        iron_gate(m, T, -4.4, 4.4, -D + .2, 3.6)
        for x in (-5.3, 5.3):
            m.box((x - .7, -D - .5, -.3), (x + .7, -D + .9, 3.9), T["brick"], br)
            m.box((x - .85, -D - .65, 3.9), (x + .85, -D + 1.05, 4.15), T["ashlar"], st)
            spire(m, T, x, -D + .2, 4.15, .55, 1.3, "ashlar", st, flare=.02)
        m.box((4.95, -D - .56, 1.2), (5.65, -D - .48, 3.3), T["steel_dark"], .9)
        m.text("礼園女学院", (5.3, -D - .57, 3.18), (1, 0, 0), (0, 0, 1), .37, T["paint"], (.85, .80, .62), vertical=True)
        for x in range(-96, 100, 24):
            m.frame((x, -30.5, 0), (1, 0, 0))
            lamp(m, T, 3.6, 1)
        for x, a in ((-12, 0), (12, 0), (-30, 0), (30, 0), (-52, 0), (52, 0)):
            m.frame((x, -29.0, 0), (math.cos(a), math.sin(a), 0))
            bench(m, T)
        m.world()
        for i in range(24):
            for s in (-1, 1):
                topiary(m, M, T, np.array([s * 4.4, -79 + i * 1.4, 0]), [(0, .45), (.3, .66), (.75, .55), (.95, .08)], 260, .10, (("leaf_green", 1),), .55, .06)
        for g in (0, 1):                                  # 庭球場
            x0 = 32 + g * 16.5
            flat(m, T["dirt"], [(x0, -72), (x0 + 15, -72), (x0 + 15, -44), (x0, -44)], .03, (1.05, .92, .80))
            for a, b, e, h in ((x0 + 2, -70, x0 + 2.1, -46), (x0 + 13, -70, x0 + 13.1, -46), (x0 + 2, -70, x0 + 13, -69.9), (x0 + 2, -46.1, x0 + 13, -46), (x0 + 2, -64.4, x0 + 13, -64.3), (x0 + 2, -51.7, x0 + 13, -51.6)):
                flat(m, T["line"], [(a, b), (e, b), (e, h), (a, h)], .04, step=30)
            for x in np.linspace(x0 + 1.4, x0 + 13.6, 62):    # ネット
                m.rod((x, -58, .08), (x, -58, 1.0), .05 if x in (x0 + 1.4, x0 + 13.6) else .006, T["steel_dark"], 4)
            for z in np.arange(.12, .95, .12):
                m.beam((x0 + 1.4, -58, z), (x0 + 13.6, -58, z), .012, .012, T["steel_dark"])
            m.box((x0 + 1.4, -58.03, .93), (x0 + 13.6, -57.97, 1.0), T["paint"], .92)
    put("Reien_Grounds", c, S, yard, 995, z=LIFT)
    keys = ("ever_0", "keyaki_1", "tall_0", "elm_0", "ever_1", "yellow_0", "keyaki_0", "ever_2", "tall_1", "maple_0")
    rr = np.random.default_rng(996)
    rows = [(keys[i % 10], -110 + i * 9.6, 74 - (i % 3) * 7, 1.0 + .1 * (i % 3)) for i in range(24)] + [(keys[(i * 3) % 10], s * (110 - (i % 2) * 6), -72 + i * 12.6, 1.0) for i in range(12) for s in (-1, 1)]
    rows += [("keyaki_%d" % (i % 4), s * 9.5, -76 + i * 10.0, .85) for i in range(4) for s in (-1, 1)]
    rows += [(keys[int(rr.integers(0, 10))], x, y, .95) for x, y in ((-60, -60), (-40, -66), (-24, -58), (-72, -48), (-44, -46), (20, -14), (-20, -14), (46, 22), (56, 34), (52, 50), (22, 46), (-10, 48), (-36, 52), (6, 60), (88, 14), (92, -34), (60, -20))]
    scatter(w, "Reien_Trees", S, rows)


# ------------------------------------------------------------------ 町から離れた場所への道
def trails(w):
    """townmap.TRAILS の道。まわりの地面ごと、細かい目で作る"""
    T = w.T
    for name, (line, hw, mat) in tm.TRAILS.items():
        P = np.asarray(line, float)
        t = unit(np.gradient(P, axis=0))
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        zc = tm.height(*P.T)
        k = np.hanning(13)
        k /= k.sum()
        zc = np.convolve(np.pad(zc, 6, mode="edge"), k, "valid")
        off = np.r_[-34, -24, -16, -10, -6, -hw - 1.2, -hw]
        off = np.r_[off, -off[::-1]]

        def fn(m):
            Q = P[:, None] + n[:, None] * off[None, :, None]
            h = tm.height(Q[..., 0], Q[..., 1])
            b = 1 - smooth(hw + .8, 14, np.abs(off))[None]
            z = h * (1 - b) + (zc[:, None] - .05) * b - .30 * smooth(24, 34, np.abs(off))[None]
            m.grid(np.concatenate([Q, z[..., None]], -1)[:, ::-1], T["land"], np.zeros(3), smooth=True)
            A, B = P + n * hw, P - n * hw
            m.grid(np.stack([np.column_stack([A, zc + .04]), np.column_stack([B, zc + .04])], 1), T[mat], .95, smooth=False, uv=np.stack([np.column_stack([s, np.full(len(s), hw)]), np.column_stack([s, np.full(len(s), -hw)])], 1))
        make("Town_Trail_" + name.title(), w.c["Ground"], fn, 899)


def landmarks(w):
    from . import funfair
    trails(w)
    for k in tm.WILD_LOTS:
        bank(w, k)
    for fn in (church, station, aquarium, tsukiji, apartment, arcade, old_school, reien, funfair.funfair):
        fn(w)
