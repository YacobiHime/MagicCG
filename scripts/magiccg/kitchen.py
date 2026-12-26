# -*- coding: utf-8 -*-
"""台所。リビングの北の壁（玄関ホールから入って左の壁）の奥の扉の先。参考画像はなく、建物に合わせて補った部屋。

2階の寝室と廊下の下に収まる。サンルームをよけるため、南東の角が欠けた L 字形になっている。
  北の壁 … 裏庭に面した3枚の窓と流し
  西の壁 … 煙突の出っ張りと、鋳物の料理用ストーブ（上に、リビングの暖炉と同じ煙突がある）
  東の壁 … 手前に食器棚。奥の広がりに窓と、テラスへ出る勝手口
  南の壁 … リビングへの扉（上に呼び鈴の箱）、冷蔵庫、戸棚
壁に付くものは parts.Wall の座標系、置き家具は furniture.place の座標系で作る。
"""

import math
from contextlib import contextmanager

import numpy as np

from . import furniture as fu
from .hall import DOOR_H, rug, tiles
from .kit import Mesh, catmull, rot_z
from .living import KITCHEN as DOOR
from .living import X1 as XS
from .living import Y1 as LY1
from .parts import OPEN, Wall, corbel, curtain, globe, scroll, sweep

X0, X1 = 7.50, 13.00                     # 左右の壁。y が YS より手前では、右の壁は XS
Y0, YS, Y1 = LY1 + .20, 11.40, 15.45     # 手前の壁、欠けた角、奥の壁
H = 3.25                                 # 天井（この上は寝室と廊下の床）
WIN_N = (8.80, 11.40, 1.12, 2.72)        # 流しの上の窓（x0, x1, z0, z1）。3枚に分かれる
WIN_E = (12.08, 12.98, 1.12, 2.60)       # 東の窓（y0, y1, z0, z1）
BACK_DOOR = (13.50, 14.40)               # 勝手口（y）
PANTRY = (8.80, 9.58)                    # 西の壁の、配膳室への扉（y）。合体版だけにある
TILE = 1.50                              # 白タイルを張る高さ
BREAST = (9.70, 12.20, .50)              # 煙突の出っ張り（y0, y1, 奥行き）
HEARTH = (10.02, 11.88, 1.95)            # その中の、ストーブを置く所（y0, y1, 高さ）
TABLE = (9.85, 11.95)                    # 調理台の中心
TOP = .90                                # 流しと作業台の高さ
K, KD = "wood_kit", "wood_dark"


# ------------------------------------------------------------------ 道具
@contextmanager
def local(m, p, rz=0.0, tilt=0.0, scale=1.0):
    """今の座標系の点 p に、小さな座標系を置く。rz=Z まわり、tilt=X まわりの回転（度）。tilt=90 で、上（z）が手前（-y）を向く"""
    R, T = m.R.copy(), m.T.copy()
    a = math.radians(tilt)
    c, s = math.cos(a), math.sin(a)
    m.T = T + R @ np.asarray(p, float)
    m.R = R @ rot_z(math.radians(rz)) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) * scale
    try:
        yield m
    finally:
        m.R, m.T = R, T


def turned(m, prof, mat, c=(0, 0, 0), seg=24, tint=None):
    """回転体の面だけ（kit.Mesh.lathe とちがい、両端をふさがない）。器のふちの帯や、灯の笠に使う"""
    p, a = np.asarray(prof, float), np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = np.stack([p[:, None, 0] * np.cos(a), p[:, None, 0] * np.sin(a), np.repeat(p[:, None, 1], seg, 1)], -1).reshape(-1, 3) + np.asarray(c, float)
    i, j = np.arange(len(p) - 1)[:, None] * seg, np.arange(seg)[None]
    k = (j + 1) % seg
    m.add(V, np.stack([i + j, i + k, i + seg + k, i + seg + j], -1).reshape(-1, 4), mat, tint, True)


def step(w, d):
    """壁 w を d だけ手前へ出した面"""
    return Wall(w.m, w.M, w.at(0, 0, d), w.r, w.up)


def glazed(w, x0, x1, z0, z1, mat="tile_wall", tw=.20, th=.10, holes=(), d=.012, bond=True, gap=.004):
    """つやのあるタイルを1枚ずつ張る。少しずつ傾けて、映り込みをゆらす。holes=(x0, x1, z0, z1) は張らない所"""
    rng = w.m.rng
    w.fill(x0, x1, z0, z1, "grout", holes, d - .005)
    V, F, T = [], [], []
    for j in range(math.ceil((z1 - z0) / th - 1e-6)):
        off = tw / 2 if bond and j % 2 else 0.0
        for i in range(-1, math.ceil((x1 - x0) / tw - 1e-6) + 1):
            cells = [(x0 + i * tw + off + gap / 2, x0 + (i + 1) * tw + off - gap / 2, z0 + j * th + gap / 2, z0 + (j + 1) * th - gap / 2)]
            for h in holes:
                out = []
                for a, b, c, e in cells:
                    if b <= h[0] or a >= h[1] or e <= h[2] or c >= h[3]:
                        out.append((a, b, c, e))
                        continue
                    p, q = max(a, h[0]), min(b, h[1])
                    out += [(a, h[0], c, e), (h[1], b, c, e), (p, q, c, h[2]), (p, q, h[3], e)]
                cells = [k for k in out if k[1] - k[0] > .006 and k[3] - k[2] > .006]
            t = w.m.jitter(.05, .012)
            for a, b, c, e in cells:
                a, b, e = max(a, x0), min(b, x1), min(e, z1)
                if b - a < .006 or e - c < .006:
                    continue
                s, r = rng.normal(0, .0007, 2)
                k = len(V)
                V += [(a, -d - s - r, c), (b, -d + s - r, c), (b, -d + s + r, e), (a, -d - s + r, e)]
                F.append((k, k + 1, k + 2, k + 3))
                T.append(t)
    w.on()
    w.m.add(V, F, w._m(mat), np.array(T))
    w.m.world()


def dado(w, x0, x1, holes=(), d=.012):
    """白いタイルの腰壁：上に緑の帯と木の笠木、下に幅木"""
    glazed(w, x0, x1, 0, TILE - .10, holes=holes, d=d)
    glazed(w, x0, x1, TILE - .10, TILE, "tile_green", .10, .10, holes, d, False)
    xs = [x0] + sorted(v for h in holes for v in h[:2] if x0 < v < x1) + [x1]
    for a, b in zip(xs, xs[1:]):
        c = (a + b) / 2
        if b - a < .02:
            continue
        if not any(h[0] < c < h[1] and h[2] < TILE < h[3] for h in holes):
            w.strip(a, b, TILE, [(d, 0), (d + .022, .006), (d + .022, .020), (d + .012, .030), (d + .006, .046), (0, .05)], K)
        if not any(h[0] < c < h[1] and h[2] < .01 for h in holes):
            w.strip(a, b, 0, [(d + .016, 0), (d + .016, .10), (d + .008, .115), (d, .12)], KD)


def pull(w, x, z, d, r=.014, mat="brass"):
    """戸棚や引き出しの丸いつまみ"""
    w.on()
    with local(w.m, (x, -d, z), 0, 90):
        w.m.lathe([(r * .7, 0), (r * .5, .004), (r * .45, .012), (r, .020), (r * .95, .029), (.001, .033)], w._m(mat), seg=14)
    w.m.world()


def leaf(w, x0, x1, z0, z1, d, mat=K, st=.055, knob=None, tint=None):
    """框のある戸・引き出しの前板。knob=つまみの位置のリスト"""
    t = w.m.jitter(.06, .02) if tint is None else tint
    w.rect(x0, x1, z0, z1, d, d + .014, mat, t)
    st = min(st, (z1 - z0) * .24)
    for a, b, c, e in ((x0, x0 + st, z0, z1), (x1 - st, x1, z0, z1), (x0 + st, x1 - st, z1 - st, z1), (x0 + st, x1 - st, z0, z0 + st)):
        w.rect(a, b, c, e, d, d + .024, mat, t, .003)
    for x, z in knob or ():
        pull(w, x, z, d + .022)


def cupboard(w, x0, x1, z0, z1, D, bays, mat=K, kick=.09):
    """戸棚の箱と前板。bays=[(幅の割合, 種類), ...]。種類は "door"（両開き）, "left"/"right"（片開き。つまみの側）, "draw3"（引き出し3段）, "top+door"（引き出しと両開き）"""
    w.rect(x0, x1, z0 + kick, z1, 0, D, mat, .8)
    w.rect(x0 + .01, x1 - .01, z0, z0 + kick, 0, D - .05, KD, .7)
    tot, x = sum(b[0] for b in bays), x0
    g = .006
    for k, kind in bays:
        a, b = x + .018, x + (x1 - x0) * k / tot - .018
        x += (x1 - x0) * k / tot
        lo, hi, mid = z0 + kick + .02, z1 - .025, (a + b) / 2
        if kind.startswith("top"):
            leaf(w, a, b, hi - .15, hi, D, mat, knob=[(a + (b - a) * .28, hi - .075), (a + (b - a) * .72, hi - .075)] if b - a > .5 else [(mid, hi - .075)])
            hi -= .15 + .02
            kind = kind[4:]
        if kind.startswith("draw"):
            n = int(kind[4:])
            for i in range(n):
                c, e = lo + (hi - lo) * i / n + g / 2, lo + (hi - lo) * (i + 1) / n - g / 2
                leaf(w, a, b, c, e, D, mat, knob=[(mid, (c + e) / 2)] if b - a < .5 else [(a + (b - a) * .25, (c + e) / 2), (a + (b - a) * .75, (c + e) / 2)])
        elif kind == "door":
            leaf(w, a, mid - g / 2, lo, hi, D, mat, knob=[(mid - .035, hi - .10)])
            leaf(w, mid + g / 2, b, lo, hi, D, mat, knob=[(mid + .035, hi - .10)])
        else:
            leaf(w, a, b, lo, hi, D, mat, knob=[(a + .03 if kind == "left" else b - .03, hi - .10)])


def worktop(w, x0, x1, D, z=TOP, th=.045, d0=0.0, mat="wood_top", n=4):
    """幅の広い板を並べた天板"""
    e = np.linspace(d0, D, n + 1)
    for a, b in zip(e, e[1:]):
        w.rect(x0, x1, z - th, z, a + .0008, b - .0008, mat, w.m.jitter(.10, .03), .004)


# ------------------------------------------------------------------ 器と道具（今の座標系の (x, y, z) に置く）
def pot(m, M, x, y, z, r, h, mat="copper", lid=True, long=0.0, turn=0.0):
    """鍋。long>0 で長い柄を1本、0 で両側に取っ手"""
    with local(m, (x, y, z), turn):
        m.lathe([(r * .92, 0), (r, .012), (r, h - .006), (r * 1.03, h), (r * .97, h), (r * .96, .014), (.001, .014)], M[mat], seg=32)
        if lid:
            m.lathe([(r * 1.03, h), (r * 1.03, h + .006), (r * .86, h + .018), (r * .3, h + .030), (.001, h + .032)], M[mat], seg=32)
            m.lathe([(.008, h + .03), (.007, h + .042), (.017, h + .050), (.015, h + .060), (.001, h + .064)], M["brass"], seg=14)
        if long:
            m.tube([(r * .96, 0, h * .74), (r + long * .4, 0, h * .86), (r + long, 0, h * .96)], [.010, .008, .011], M["iron_black"], sides=8, flat=.6, ref=(0, 1, 0))
        else:
            for s in (-1, 1):
                m.tube(catmull([(s * r * .98, -.045, h * .72), (s * (r + .034), -.030, h * .75), (s * (r + .034), .030, h * .75), (s * r * .98, .045, h * .72)], 6), .006, M["brass"], sides=7)


def kettle(m, M, x, y, z, r=.105, mat="copper", turn=0.0):
    with local(m, (x, y, z), turn):
        m.lathe([(r * .92, 0), (r * 1.02, .012), (r * 1.05, .05), (r * .98, .09), (r * .72, .130), (r * .46, .148), (r * .46, .152), (r * .40, .160), (.012, .172), (.001, .172)], M[mat], seg=32)
        m.lathe([(.007, .17), (.006, .18), (.015, .188), (.013, .198), (.001, .202)], M["iron_black"], seg=14)
        m.tube(catmull([(r * .9, 0, .055), (r * 1.35, 0, .085), (r * 1.55, 0, .135), (r * 1.80, 0, .150)], 6), np.linspace(.022, .010, 19), M[mat], sides=10)
        m.tube(catmull([(r * .62, 0, .135), (r * .62, 0, .22), (0, 0, .262), (-r * .62, 0, .22), (-r * .62, 0, .135)], 7), .007, M[mat], sides=8)
        m.tube([(r * .34, 0, .252), (0, 0, .263), (-r * .34, 0, .252)], .012, M["wood_black"], sides=9)


def plate(m, M, r=.12, mat="porcelain", rim=(.34, .46, .78)):
    """皿。中心が原点、表が +z。rim=ふちの帯の色（白磁に掛ける倍率）"""
    turned(m, [(.001, 0), (r * .55, 0), (r * .60, .004), (r * .98, .018), (r, .020), (r, .0225), (r * .93, .0205)], M[mat], seg=36)
    turned(m, [(r * .93, .0205), (r * .80, .0155)], M[mat], seg=36, tint=rim)
    turned(m, [(r * .80, .0155), (r * .63, .0085), (r * .56, .0065), (.001, .006)], M[mat], seg=36)


def cup(m, M, x, y, z, r=.038, h=.058, mat="porcelain", saucer=True, turn=0.0, tea=False, band=(.34, .46, .78)):
    with local(m, (x, y, z), turn):
        if saucer:
            plate(m, M, .072, mat, band)
        b = .008 if saucer else 0.0
        turned(m, [(.001, b), (r * .52, b), (r * .56, b + .005), (r * .86, b + h * .45), (r, b + h * .86)], M[mat], seg=24)
        turned(m, [(r, b + h * .86), (r * 1.05, b + h), (r * .99, b + h)], M[mat], seg=24, tint=band)
        turned(m, [(r * .99, b + h), (r * .80, b + h * .45), (r * .45, b + .008), (.001, b + .008)], M[mat], seg=24)
        if tea:
            m.lathe([(r * .90, b + h * .72), (.001, b + h * .721)], M["tea"], seg=24)
        m.tube(catmull([(r * .92, 0, b + h * .82), (r * 1.55, 0, b + h * .80), (r * 1.60, 0, b + h * .45), (r * .80, 0, b + h * .32)], 6), .0036, M[mat], sides=7)


def teapot(m, M, x, y, z, r=.075, turn=0.0, mat="porcelain"):
    with local(m, (x, y, z), turn):
        m.lathe([(r * .55, 0), (r * .60, .008), (r * .92, .035), (r, .070), (r * .86, .105), (r * .50, .125), (r * .46, .128)], M[mat], seg=32)
        m.lathe([(r * .50, .126), (r * .46, .134), (r * .2, .146), (.007, .150), (.012, .158), (.010, .167), (.001, .170)], M[mat], seg=24, tint=(.34, .46, .78))
        m.tube(catmull([(r * .85, 0, .045), (r * 1.35, 0, .060), (r * 1.55, 0, .100), (r * 1.85, 0, .125)], 7), np.linspace(.017, .008, 22), M[mat], sides=10)
        m.tube(catmull([(-r * .85, 0, .105), (-r * 1.45, 0, .115), (-r * 1.55, 0, .065), (-r * .92, 0, .035)], 7), .006, M[mat], sides=8)


def jar(m, M, x, y, z, r, h, fill=None, lid="cork"):
    """ガラスの保存びん。fill=(中身の材質, 高さの割合)"""
    c = (x, y, z)
    m.lathe([(r * .94, 0), (r, .008), (r, h * .78), (r * .74, h * .90), (r * .74, h)], M["glass_jar"], c, 22)
    if fill:
        m.lathe([(r * .88, .006), (r * .92, .010), (r * .92, h * .78 * fill[1]), (.001, h * .78 * fill[1] + .004)], M[fill[0]], c, 18)
    m.lathe([(r * .70, h * .96), (r * .78, h), (r * .78, h + .020), (r * .70, h + .024), (.001, h + .024)], M[lid], c, 18)


def crock(m, M, x, y, z, r, h, mat="stoneware", tools=0, seed=1):
    """陶器のつぼ。tools=さしておく木べらやおたまの数"""
    m.lathe([(r * .90, 0), (r, .010), (r * 1.02, h * .5), (r, h * .90), (r * 1.06, h * .94), (r * 1.06, h), (r * .92, h), (r * .92, h * .3), (.001, h * .3)], M[mat], (x, y, z), 26)
    g = np.random.default_rng(seed)
    for k in range(tools):
        a = 2 * math.pi * k / tools + g.uniform(-.3, .3)
        L, q = g.uniform(.17, .23), r * .62
        p0 = np.array([x - math.cos(a) * q * .4, y - math.sin(a) * q * .4, z + h * .35])
        p1 = np.array([x + math.cos(a) * q * 1.25, y + math.sin(a) * q * 1.25, z + h + L * .75])
        mt = M[("wood_top", "silver", "wood_top", "wood_mid")[k % 4]]
        m.tube([p0, p1], .0055, mt, sides=7)
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        m.tube([p1 - u * .01, p1 + u * .02, p1 + u * .05, p1 + u * .075], [.008, .022, .024, .010], mt, sides=10, flat=.3, ref=(math.cos(a), math.sin(a), 0))


def heap(m, mat, c, R, r, n, seed=0, squash=1.0, amp=.12):
    """器に盛った丸いもの（果物・芋など）。c=底の中心、R=広がり、r=1個の半径"""
    g = np.random.default_rng(seed)
    placed = []
    for i in range(n):
        for _ in range(200):
            a, q = g.uniform(0, 6.28), (R - r) * math.sqrt(g.random())
            p = np.array([q * math.cos(a), q * math.sin(a), r * squash])
            for o in placed:                                  # 下のものに載せる
                e = np.hypot(*(p[:2] - o[:2]))
                if e < 1.9 * r:
                    p[2] = max(p[2], o[2] + squash * math.sqrt(max((1.9 * r) ** 2 - e ** 2, 0)))
            if p[2] < r * squash * (1.2 + 1.5 * (i / n) * 1.6):
                break
        placed.append(p)
        with local(m, np.asarray(c) + p, g.uniform(0, 360), g.uniform(-40, 40), g.uniform(.88, 1.1)):
            t = np.linspace(-math.pi / 2, math.pi / 2, 9)
            m.lathe(np.stack([np.maximum(np.cos(t) * r, 1e-4), np.sin(t) * r * squash], 1), mat, seg=14, tint=m.jitter(amp, .06))


def basket(m, M, x, y, z, r, h, turn=0.0, handle=False):
    """編みかご"""
    a = np.linspace(0, 2 * np.pi, 41)
    n = max(4, int(h / .020))
    with local(m, (x, y, z), turn):
        m.lathe([(r * .80, .004), (.001, .005)], M["basket"], seg=20, tint=.7)
        for i in range(n + 1):
            k = i / n
            rr = r * (.80 + .20 * k ** .7) + .0045 * np.sin(a * 10 + math.pi * (i % 2))
            m.tube(np.stack([rr * np.cos(a), rr * np.sin(a), np.full(41, .008 + h * k)], 1), .0105 if i < n else .014, M["basket"], sides=6, tint=float(m.rng.uniform(.8, 1.15)), caps=False)
        if handle:
            m.tube(catmull([(-r, 0, h), (-r * .92, 0, h + r * .7), (0, 0, h + r * 1.15), (r * .92, 0, h + r * .7), (r, 0, h)], 8), .011, M["basket"], sides=7)


def pan(m, M, r=.12, h=.07, mat="copper", hang=.20):
    """壁や棒に掛けた鍋。引っ掛ける穴が原点で、底が手前（-y）を向く"""
    m.tube([(0, .0, .0), (0, -.004, -hang * .5), (0, -.012, -hang)], [.011, .008, .010], M["iron_black"], sides=8, flat=.45, ref=(1, 0, 0))
    a = np.linspace(0, 2 * np.pi, 13)
    m.tube(np.stack([.011 * np.cos(a), np.zeros(13), .010 + .011 * np.sin(a)], 1), .0035, M["iron_black"], sides=5)
    with local(m, (0, .012, -hang - r), 0, 90):
        m.lathe([(r * 1.03, 0), (r, .004), (r, h - .012), (r * .92, h), (.001, h)], M[mat], seg=36)
        m.lathe([(r * .98, .001), (r * .96, h - .014), (.001, h - .013)], M["silver"], seg=30, tint=.8)


def herbs(m, M, x, y, z, L=.30, seed=0, mat="herb"):
    """逆さにつるして干した香草の束。z=つるす高さ"""
    g = np.random.default_rng(seed)
    m.tube([(x, y, z), (x, y, z - .07)], .0025, M["cord"], sides=5)
    m.lathe([(.013, -.055), (.017, -.065), (.017, -.080), (.013, -.09)], M["cord"], (x, y, z), 10)
    V, N, T = [], [], []
    for k in range(16):
        a, q = g.uniform(0, 6.28), g.uniform(.01, .085)
        e = np.array([x + math.cos(a) * q, y + math.sin(a) * q, z - .07 - L * g.uniform(.8, 1.05)])
        p = np.array([x, y, z - .06])
        m.tube([p, (p + e) / 2 + (0, 0, -.01), e], .0016, M["stem"], sides=4, tint=.7)
        for t in g.uniform(.30, 1.0, 13):
            V.append(p + (e - p) * t + g.normal(0, .006, 3))
            N.append(np.array([math.cos(a), math.sin(a), 0]) * .8 + g.normal(0, .6, 3) + (0, 0, -.8))
            T.append(g.uniform(.6, 1.25))
    V, N = np.array(V), np.array(N)
    Z = N / np.linalg.norm(N, axis=1)[:, None]
    X = np.cross(Z, g.normal(0, 1, Z.shape))
    X /= np.linalg.norm(X, axis=1)[:, None]
    q = np.array([(0, -.10, 0), (.32, 0, .08), (0, .10, 0), (-.32, 0, .05)]) + (0, 0, 0)
    m.stamp(q, [(0, 1, 2, 3)], V, X, np.cross(Z, X), Z, g.uniform(.06, .105, len(V)), M[mat], np.array(T))


# ------------------------------------------------------------------ 部屋の形
def shell(M, coll):
    m = Mesh(seed=700)
    for x0, x1, y0, y1 in ((X0, XS, Y0, YS), (X0, X1, YS, Y1)):    # 床：象牙色と赤レンガ色の市松のタイル
        m.box((x0, y0, -.06), (x1, y1, -.004), M["grout"], .45)
        for k, mat in enumerate(("tile_ivory", "tile_brick")):
            tiles(m, M[mat], x0, x1, y0, y1, .30, .30, X0, Y0, lambda i, j: m.jitter(.09, .03) if (i + j) % 2 == k else None, gap=.005)
    m.to_object("Kitchen_Floor", coll)

    m = Mesh(seed=701)
    P = "plaster_kit"
    ba, bb, bd = BREAST
    ha, hb, hh = HEARTH
    n = Wall(m, M, (0, Y1, 0), (1, 0, 0))                          # 北（窓と流し）。x=X
    n.fill(X0, X1, 0, H, P, [WIN_N])
    dado(n, X0, X1, [(WIN_N[0] - .11, WIN_N[1] + .11, WIN_N[2] - .05, 9)])
    s = Wall(m, M, (0, Y0, 0), (-1, 0, 0))                         # 南（リビングへの扉）。x=-X
    da, db = -DOOR[1], -DOOR[0]
    s.fill(-XS, -X0, 0, H, P, [(da, db, 0, DOOR_H)])
    dado(s, -XS, -X0, [(da - .12, db + .12, -1, 9)])
    s.door(da, db, 0, DOOR_H, K, w=.12, recess=.06, key="kitchen_in")
    w = Wall(m, M, (X0, 0, 0), (0, 1, 0))                          # 西（ストーブ）。x=y
    pd = [(*PANTRY, 0, DOOR_H)] if "kitchen_pantry" in OPEN else []
    w.fill(Y0, Y1, 0, H, P, pd)
    dado(w, Y0, ba, [(PANTRY[0] - .09, PANTRY[1] + .09, -1, 9)] if pd else ())
    if pd:                                                         # 配膳室への扉
        w.door(*PANTRY, 0, DOOR_H, K, w=.09, key="kitchen_pantry")
    dado(w, bb, Y1)
    q = Wall(m, M, (XS, 0, 0), (0, -1, 0))                         # 南東の欠けた角の2面。食器棚の壁は x=-y、もう1面は x=-X
    q.fill(-YS, -Y0, 0, H, P)
    dado(q, -YS, -Y0)
    t = Wall(m, M, (0, YS, 0), (-1, 0, 0))
    t.fill(-X1, -XS, 0, H, P)
    dado(t, -X1, -XS)
    m.box((XS - .024, YS - .045, 0), (XS + .045, YS + .024, H - .02), M[K], None, .010)
    e = Wall(m, M, (X1, 0, 0), (0, -1, 0))                         # 東（窓と勝手口）。x=-y
    wa, wb = -WIN_E[1], -WIN_E[0]
    ka, kb = -BACK_DOOR[1], -BACK_DOOR[0]
    e.fill(-Y1, -YS, 0, H, P, [(wa, wb, *WIN_E[2:]), (ka, kb, 0, DOOR_H)])
    dado(e, -Y1, -YS, [(wa - .10, wb + .10, WIN_E[2] - .05, 9), (ka - .12, kb + .12, -1, 9)])
    back_door(e, ka, kb)

    # 窓。北は3枚に分け、間に方立を立てる
    for wl, (a, b, c, d), k in ((n, WIN_N, 3), (e, (wa, wb, *WIN_E[2:]), 1)):
        wl.reveal(a, b, c, d, .20, K)
        wl.quad(a, b, c, d, "win_kit", -.185)
        wl.casing(a, b, c, d, K, .10, .03, foot=False)
        wl.rect(a - .15, b + .15, c - .05, c, -.02, .09, K, None, .010)
        L = (b - a + .09) / k
        for i in range(k):
            p = a + i * L
            if i:
                wl.rect(p - .09, p, c, d, -.20, .012, K, None, .008)
            wl.sash(p, p + L - .09, c, d, 2, [.36, .70], K, .024, .058, -.10, .045)
            wl.rect(p + (L - .09) / 2 - .025, p + (L - .09) / 2 + .025, c + .012, c + .030, -.10, -.075, "brass", None, .004)
        rod = d - .02                                              # 上だけに掛けた短い布
        A, B = wl.at(a + .03, rod, .045), wl.at(b - .03, rod, .045)
        m.tube([A, B], .008, M["brass_old"], sides=8)
        for i in range(2 * k):
            p, o = A + (B - A) * (i + .02) / (2 * k), A + (B - A) * (i + .98) / (2 * k)
            curtain(m, M, p, o, rod - .34, rod + .008, "linen", 5, .013, seed=40 + i, nz=8)

    # 煙突の出っ張り
    b = step(w, bd)
    b.fill(ba, bb, 0, H, P, [(ha, hb, 0, hh)])
    glazed(b, ba, bb, 0, hh, holes=[(ha, hb, -1, hh)])
    for o, rt, x0 in (((X0, ba, 0), (1, 0, 0), 0), ((X0, bb, 0), (-1, 0, 0), -bd)):
        g = Wall(m, M, o, rt)
        g.fill(x0, x0 + bd, 0, H, P)
        glazed(g, x0, x0 + bd, 0, hh)
    glazed(w, ha, hb, 0, hh, "tile_green", .15, .15, bond=False)
    for o, rt, x0 in (((X0, ha, 0), (-1, 0, 0), -bd), ((X0, hb, 0), (1, 0, 0), 0)):
        glazed(Wall(m, M, o, rt), x0, x0 + bd + .012, 0, hh, "tile_green", .15, .15, bond=False, d=.0)
    m.poly([(X0, ha, hh), (X0, hb, hh), (X0 + bd, hb, hh), (X0 + bd, ha, hh)], M["soot"])
    b.rect(ba - .05, bb + .05, hh, hh + .20, -bd, .055, K, None, .010)      # まぐさと棚
    b.strip(ba - .05, bb + .05, hh + .14, [(.055, 0), (.075, .012), (.075, .03), (.10, .05), (.10, .062)], K)
    b.rect(ba - .10, bb + .10, hh + .20, hh + .235, -bd, .16, K, None, .010)
    for y in ((ba + ha) / 2, (bb + hb) / 2):
        corbel(b, y, hh, .15, .34, .13, K)
    m.box((X0, ha - .30, 0), (X0 + bd + .52, hb + .30, .022), M["slab"], None, .008)      # 炉の前の石

    # 天井と梁
    m.poly([(X0, Y0, H), (X0, Y1, H), (X1, Y1, H), (X1, YS, H), (XS, YS, H), (XS, Y0, H)], M[P], .97)
    sweep(m, [(X0, Y0, H), (XS, Y0, H), (XS, YS, H), (X1, YS, H), (X1, Y1, H), (X0, Y1, H)],
          [(0, -.15), (.020, -.145), (.020, -.115), (.035, -.09), (.065, -.045), (.085, -.030), (.085, 0)], M[K], closed=True)
    for y in BEAMS:
        m.box((X0 + .01, y - .085, H - .19), ((XS if y < YS else X1) - .01, y + .085, H - .001), M[K], m.jitter(.08), .014)
    m.to_object("Kitchen_Walls", coll)


BEAMS = (9.15, 10.35, 11.62, 12.85, 14.10)


def back_door(w, x0, x1):
    """勝手口：額縁と見込み。扉板は、動かせる扉を別に置くとき（parts.OPEN に登録があるとき）は作らない"""
    w.casing(x0, x1, 0, DOOR_H, K, .12, .035)
    w.reveal(x0, x1, 0, DOOR_H, .20, K, bottom=False)
    w.rect(x0, x1, -.03, .008, -.20, 0, "slab")
    if "kitchen_back" not in OPEN:
        back_leaf(step(w, -.03), x0 + .003, x1 - .003, knob="l")


def back_leaf(w, x0, x1, th=.045, knob="r"):
    """勝手口の扉板：下は縦の羽目板、上は6枚のガラス。両面とも同じ形で、d=-th..0 に収まる"""
    h, st, mid = DOOR_H - .006, .105, .98
    for a, b, c, d in ((x0, x0 + st, .008, h), (x1 - st, x1, .008, h), (x0 + st, x1 - st, .008, .23), (x0 + st, x1 - st, h - .115, h), (x0 + st, x1 - st, mid - .07, mid + .07)):
        w.rect(a, b, c, d, -th, 0, K, None, .004)
    n = 6
    for i in range(n):
        a, b = x0 + st + (x1 - x0 - 2 * st) * i / n, x0 + st + (x1 - x0 - 2 * st) * (i + 1) / n
        w.rect(a + .001, b - .001, .22, mid - .06, -th * .70, -th * .30, K, w.m.jitter(.10, .03), .004)
    a, b, c, d = x0 + st, x1 - st, mid + .07, h - .115
    w.quad(a, b, c, d, "win_kit", -th / 2)
    w.rect((a + b) / 2 - .011, (a + b) / 2 + .011, c, d, -th * .8, -th * .2, K, None, .003)
    for k in (1, 2):
        z = c + (d - c) * k / 3
        w.rect(a, b, z - .011, z + .011, -th * .8, -th * .2, K, None, .003)
    kx = x1 - .055 if knob == "r" else x0 + .055
    w.knob(kx, 1.0, 0)
    flip = Wall(w.m, w.M, w.at(0, 0, -th), -w.r)
    flip.knob(-kx, 1.0, 0)


# ------------------------------------------------------------------ 流しと作業台
def sink(M, coll):
    m = Mesh(seed=710)
    n = Wall(m, M, (0, Y1, 0), (1, 0, 0))
    w = Wall(m, M, (X0, 0, 0), (0, 1, 0))
    D, a, b, e1 = .64, 9.62, 10.58, 12.30
    u = TOP - .045
    cupboard(n, X0 + .60, a, 0, u, D - .03, [(1, "top+door"), (.62, "draw3")])
    cupboard(n, a, b, 0, .60, D - .03, [(1, "door")])
    cupboard(n, b, e1, 0, u, D - .03, [(.62, "draw3"), (1, "top+door")])
    cupboard(w, BREAST[1] + .02, Y1 - .60, 0, u, D - .06, [(1, "top+door"), (1, "top+door"), (.55, "draw3")])
    m.box((X0, Y1 - .62, 0), (X0 + .61, Y1, u), M[K], .8)              # 角
    worktop(n, X0, a, D + .015)
    worktop(n, b, e1 + .015, D + .015)
    n.rect(a, b, u, TOP, 0, .115, "wood_top", None, .004)
    worktop(w, BREAST[1] + .015, Y1 - D - .015, D - .025)
    # 白い陶器の深い流し
    z0, z1, d0, d1, th = .62, TOP + .012, .115, .70, .050
    for p in ((a + .004, b - .004, z0, z1, d1 - th, d1), (a + .004, b - .004, z0, z1, d0, d0 + th), (a + .005, a + th, z0 + .001, z1 - .001, d0 + th - .012, d1 - th + .012), (b - th, b - .005, z0 + .001, z1 - .001, d0 + th - .012, d1 - th + .012)):
        n.rect(*p, "porcelain", None, .010)
    n.rect(a + .01, b - .01, z0, z0 + .06, d0 + .01, d1 - .01, "porcelain")
    n.on()
    m.lathe([(.036, z0 + .0605), (.036, z0 + .064), (.028, z0 + .063), (.001, z0 + .0605)], M["brass"], ((a + b) / 2, -.40, 0), 20)
    # 真鍮の蛇口
    c, B = (a + b) / 2, M["brass"]
    for s_ in (-1, 1):
        m.lathe([(.026, TOP), (.026, TOP + .006), (.012, TOP + .014), (.011, TOP + .10), (.016, TOP + .105), (.016, TOP + .135), (.009, TOP + .14), (.009, TOP + .165)], B, (c + s_ * .10, -.062, 0), 16)
        for q in (0, 90):
            with local(m, (c + s_ * .10, -.062, TOP + .165), q + 30 * s_):
                m.tube([(-.034, 0, 0), (0, 0, .002), (.034, 0, 0)], [.008, .005, .008], B, sides=8)
    m.tube([(c - .10, -.062, TOP + .12), (c + .10, -.062, TOP + .12)], .010, B, sides=10)
    m.tube(catmull([(c, -.062, TOP + .12), (c, -.062, TOP + .30), (c, -.10, TOP + .37), (c, -.19, TOP + .385), (c, -.265, TOP + .34), (c, -.275, TOP + .27)], 8), .0105, B, sides=12)
    m.lathe([(.016, .10), (.019, .115), (.019, .14), (.013, .15)], B, (c, -.062, TOP), 14)
    m.world()
    for k in range(7):                                             # 水切りの溝
        x = b + .10 + k * .055
        n.rect(x, x + .012, TOP - .001, TOP + .0012, .10, .60, "wood_top", .45)
    m.to_object("Kitchen_Counter", coll)

    # 作業台の上のもの
    m = Mesh(seed=711)
    n.m = w.m = m
    n.on()
    x0 = b + .10                                                   # 水切りかごと皿
    for y in (-.22, -.42):
        for z in (TOP + .02, TOP + .12):
            m.tube([(x0, y, z), (x0 + .44, y, z)], .007, M["wood_top"], sides=7)
        for k in range(9):
            m.tube([(x0 + .02 + k * .05, y, TOP + .015), (x0 + .02 + k * .05, y, TOP + .15)], .005, M["wood_top"], sides=6)
    for x in (x0 + .01, x0 + .43):
        m.tube([(x, -.20, TOP + .012), (x, -.44, TOP + .012)], .009, M["wood_top"], sides=7)
    for k in range(6):
        with local(m, (x0 + .055 + k * .05, -.32, TOP + .145 - .012 * (k % 2)), 90, 82):
            plate(m, M, .122 - .010 * (k % 2))
    crock(m, M, 9.42, -.16, TOP, .058, .15, tools=5, seed=4)
    m.box((8.62, -.50, TOP), (9.10, -.20, TOP + .022), M["wood_mid"], 1.25, .006)          # まな板と野菜
    m.tube([(8.70, -.44, TOP + .030), (8.80, -.44, TOP + .031)], .010, M["wood_black"], sides=8, flat=.6)
    m.prism([(8.80, -.455, TOP + .0245), (9.00, -.455, TOP + .0245), (9.03, -.435, TOP + .0245), (8.80, -.425, TOP + .0245)], (0, 0, .0025), M["silver"])
    for k, (x, y, q) in enumerate(((8.74, -.31, 12), (8.80, -.27, -4), (8.86, -.33, 24))):            # にんじん
        with local(m, (x, y, TOP + .042), q, 0):
            m.tube([(-.075, 0, 0), (-.06, 0, .002), (.02, 0, 0), (.10, 0, -.006)], [.012, .019, .015, .003], M["carrot"], sides=12, tint=m.jitter(.12))
            for j in range(5):
                m.tube([(-.07, 0, 0), (-.11, (j - 2) * .010, .006), (-.16, (j - 2) * .024, .004 * (j % 3))], .0022, M["stem"], sides=4)
    heap(m, M["onion"], (9.00, -.27, TOP + .022), .055, .034, 3, 2, .92)
    m.lathe([(.045, 0), (.047, .004), (.020, .010), (.018, .075), (.060, .080), (.115, .125), (.150, .170), (.153, .176), (.146, .174), (.110, .128), (.001, .090)], M["enamel_white"], (11.72, -.30, TOP), 30)
    heap(m, M["lemon"], (11.72, -.30, TOP + .11), .095, .033, 6, 7, .86)
    jar(m, M, 12.05, -.20, TOP, .055, .20, ("flour", .8))
    jar(m, M, 12.17, -.30, TOP, .045, .15, ("bean", .7))
    m.box((9.68, -.110, TOP), (9.76, -.055, TOP + .028), M["linen_plain"], (.93, .90, .72), .010)      # せっけん
    m.world()
    # 西の作業台：米びつ代わりの缶、鉢、ひき臼
    w.on()
    for x, r_, h_, mt in ((12.42, .075, .21, "enamel_green"), (12.60, .066, .18, "enamel_green"), (12.76, .058, .15, "enamel_green")):
        m.lathe([(r_, 0), (r_, h_), (r_ * 1.04, h_ + .002), (r_ * 1.04, h_ + .028), (r_ * .9, h_ + .036), (.012, h_ + .040), (.014, h_ + .055), (.001, h_ + .058)], M[mt], (x, -.15, TOP), 28)
        m.lathe([(r_ * 1.004, h_ * .45), (r_ * 1.004, h_ * .75)], M["enamel_white"], (x, -.15, TOP), 28)
    m.lathe([(.070, 0), (.075, .006), (.120, .060), (.155, .125), (.160, .130), (.150, .130), (.112, .062), (.001, .015)], M["stoneware"], (13.22, -.30, TOP), 32)
    m.box((13.55, -.27, TOP), (13.73, -.09, TOP + .13), M["wood_mid"], None, .008)                # コーヒーミル
    m.lathe([(.055, .13), (.075, .165), (.078, .175), (.070, .175), (.012, .15), (.010, .215), (.001, .22)], M["brass"], (13.64, -.18, TOP), 24)
    m.tube([(13.64, -.18, TOP + .212), (13.74, -.21, TOP + .218)], .006, M["iron_black"], sides=7)
    m.lathe([(.007, 0), (.013, .012), (.013, .030), (.001, .036)], M["wood_black"], (13.74, -.21, TOP + .218), 12)
    m.world()
    m.to_object("Kitchen_Counter_Things", coll)


# ------------------------------------------------------------------ 料理用ストーブ
def stove(M, coll):
    m = Mesh(seed=720)
    w = Wall(m, M, (X0, 0, 0), (0, 1, 0))
    I, B = "cast_iron", "brass"
    c = (HEARTH[0] + HEARTH[1]) / 2
    a, b, D, T = c - .82, c + .82, .72, .86
    w.rect(a + .04, b - .04, .022, .12, .10, D - .06, I, .8)
    w.rect(a, b, .11, T - .04, .06, D, I, None, .012)
    w.rect(a - .02, b + .02, T - .04, T, .04, D + .035, I, 1.15, .010)
    w.rect(a, b, T, T + .46, .04, .075, I, None, .008)                    # 背の板と、皿を温める棚
    w.rect(a - .01, b + .01, T + .46, T + .485, .03, .30, I, 1.1, .008)
    for y in (a + .10, b - .10):
        w.on()
        m.tube(scroll((y, -.17, T + .385), (0, -1, 0), (0, 0, 1), .07, 1.4), .007, M[I], sides=6)
        m.world()
    f = step(w, D)
    f.rect(a + .01, b - .01, T - .115, T - .055, 0, .008, I, 1.3, .004)
    # 左右のオーブン、中央の焚き口と灰受け
    for x0, x1, k in ((a + .05, c - .24, 1), (c + .24, b - .05, -1)):
        f.rect(x0, x1, .18, .70, 0, .030, I, 1.05, .010)
        f.loops(x0 + .035, x1 - .035, .215, .665, [(0, .030), (.004, .038), (.018, .038), (.026, .031)], I)
        xm, zm = (x0 + x1) / 2, .46
        t = np.linspace(0, 2 * np.pi, 41)
        f.on()
        m.tube(np.stack([xm + np.cos(t) * .15, np.full(41, -.033), zm + np.sin(t) * .11], 1), .006, M[B], sides=6)
        m.world()
        h, g = (x1 - .03, x0) if k > 0 else (x0 + .03, x1)                # 取っ手と蝶番
        f.rect(h - .010, h + .010, .40, .54, .030, .050, B, None, .005)
        for z in (.27, .60):
            f.rect(*sorted((g - k * .02, g + k * .13)), z - .014, z + .014, .030, .042, I, 1.5, .005)
    x0, x1 = c - .19, c + .19
    f.rect(x0, x1, .43, .70, 0, .030, I, 1.05, .010)
    f.rect(x0 + .055, x1 - .055, .475, .655, .030, .0305, "ember")
    for k in range(7):
        z = .475 + .18 * k / 6
        f.rect(x0 + .045, x1 - .045, z - .008, z + .008, .030, .040, I, 1.3, .003)
    f.rect(x0, x1, .18, .41, 0, .026, I, 1.05, .010)
    f.loops(x0 + .03, x1 - .03, .21, .38, [(0, .026), (.004, .033), (.016, .033), (.022, .027)], I)
    for z in (.56, .30):
        pull(f, x1 - .022, z, .032, .017)
    f.on()                                                                # 手前の真鍮の棒（ふきんを掛ける）
    m.tube([(a + .02, -.085, T - .085), (b - .02, -.085, T - .085)], .011, M[B], sides=12)
    for x in (a + .06, c, b - .06):
        m.tube([(x, 0, T - .085), (x, -.085, T - .085)], .008, M[B], sides=8)
    m.world()
    A = f.at(c + .33, T - .078, .085)
    curtain(m, M, A, f.at(c + .62, T - .078, .085), .47, T - .070, "linen", 3, .010, seed=3, nz=10)
    # 火口の丸いふた
    w.on()
    for x, y, r in ((c - .56, .55, .115), (c - .56, .26, .095), (c - .06, .55, .125), (c - .06, .26, .105), (c + .47, .55, .115), (c + .47, .26, .095)):
        m.lathe([(r + .012, T), (r + .012, T + .003), (r, T + .003), (r, T + .001), (r - .004, T + .006), (r * .66, T + .006), (r * .64, T + .003), (r * .62, T + .006), (.001, T + .006)], M[I], (x, -y, 0), 34, 1.25)
    m.lathe([(.105, T + .485), (.105, T + .51), (.082, T + .525), (.082, HEARTH[2] + .01)], M[I], (c, -.17, 0), 24)     # 煙管
    m.lathe([(.092, HEARTH[2] - .30), (.092, HEARTH[2] - .27)], M[I], (c, -.17, 0), 24)
    m.to_object("Kitchen_Stove", coll)

    m = Mesh(seed=721)
    w.m = m
    w.on()
    z = T + .007
    kettle(m, M, c - .56, -.54, z, .108, "copper", 200)
    pot(m, M, c + .47, -.50, z, .135, .19, "enamel_green", True)
    pot(m, M, c - .06, -.55, z, .11, .085, "copper", False, .20, -60)
    m.lathe([(.104, .055), (.001, .056)], M["soup"], (c - .06, -.55, z), 28)
    z = T + .487
    for k in range(5):
        with local(m, (c - .50, -.17, z + k * .009)):
            plate(m, M, .115)
    pot(m, M, c + .42, -.17, z, .075, .07, "enamel_white", True)
    # 棚の上：皿・つぼ・びん・銅の型
    z, D = HEARTH[2] + .236, BREAST[2]
    y0 = BREAST[0]
    for k, (x, r) in enumerate(((.22, .125), (.50, .14), (2.00, .14), (2.28, .125))):
        with local(m, (y0 + x, -D - .045, z + r * .985), 0, 78):
            plate(m, M, r, rim=((.34, .46, .78), (.40, .55, .45))[k in (1, 2)])
    crock(m, M, y0 + .86, -D - .055, z, .062, .15)
    for k, (x, r, h) in enumerate(((1.04, .040, .13), (1.14, .040, .15), (1.24, .036, .12))):
        jar(m, M, y0 + x, -D - .06, z, r, h, (("herb", .7), ("bean", .8), ("spice", .6))[k])
    m.lathe([(.075, 0), (.078, .01), (.070, .06), (.050, .085), (.045, .11), (.020, .125), (.001, .127)], M["copper"], (y0 + 1.60, -D - .055, z), 12)
    m.lathe([(.040, 0), (.042, .004), (.012, .012), (.010, .17), (.017, .175), (.017, .19)], M["brass"], (y0 + 1.42, -D - .06, z), 18)     # ろうそく立て
    m.lathe([(.0105, .18), (.0105, .30), (.002, .305)], M["linen_plain"], (y0 + 1.42, -D - .06, z), 12)
    m.world()
    # 西の壁：鍋を掛ける棒と、下の道具
    a, b = BREAST[1] + .22, Y1 - .42
    w.on()
    for z, hooks in ((2.42, ((.10, .135), (.42, .12), (.71, .105), (.96, .092), (1.19, .080), (1.40, .07))), (1.72, ())):
        m.tube([(a, -.075, z), (b, -.075, z)], .010, M["iron_black"], sides=9)
        for x in (a + .05, (a + b) / 2, b - .05):
            m.tube(catmull([(x, 0, z + .05), (x, -.05, z + .045), (x, -.075, z + .012)], 5), .007, M["iron_black"], sides=7)
        for x, r in hooks:
            x += a + .12
            m.tube(catmull([(x, -.075, z + .012), (x, -.095, z), (x, -.080, z - .035), (x, -.095, z - .050), (x, -.108, z - .035)], 5), .0032, M["iron_black"], sides=5)
            with local(m, (x, -.090, z - .060)):
                pan(m, M, r, r * .62)
    for k in range(6):                                                    # おたま・泡立て・網じゃくし
        x, z = a + .22 + k * .17, 1.72
        m.tube(catmull([(x, -.075, z + .012), (x, -.092, z), (x, -.085, z - .03)], 4), .003, M["iron_black"], sides=5)
        L = (.30, .27, .32, .26, .30, .28)[k]
        m.tube([(x, -.085, z - .02), (x, -.085, z - L)], .0048, M["silver" if k % 3 else "wood_mid"], sides=7)
        if k % 3 == 1:
            with local(m, (x, -.10, z - L - .03), 0, 60):
                m.lathe([(.040, 0), (.034, -.020), (.001, -.032)], M["silver"], seg=20)
        elif k % 3 == 2:
            with local(m, (x, -.088, z - L - .045), 0, 90):
                m.lathe([(.048, .0), (.050, .004), (.001, .006)], M["silver"], seg=22)
        else:
            m.tube([(x, -.085, z - L + .01), (x, -.085, z - L - .03), (x, -.085, z - L - .075)], [.008, .025, .018], M["wood_top"], sides=10, flat=.3, ref=(0, 1, 0))
    m.world()
    m.to_object("Kitchen_Pans", coll)

    m = Mesh(seed=722)                                                    # 石炭入れと火かき棒
    m.lathe([(.12, 0), (.125, .012), (.150, .24), (.165, .30), (.158, .30), (.140, .20), (.001, .19)], M["copper"], (X0 + .74, HEARTH[1] + .16, .022), 26, .75)
    heap(m, M["soot"], (X0 + .74, HEARTH[1] + .16, .19), .135, .038, 14, 5, .8)
    m.tube(catmull([(X0 + .74, HEARTH[1] + .01, .30), (X0 + .74, HEARTH[1] + .04, .43), (X0 + .74, HEARTH[1] + .16, .48), (X0 + .74, HEARTH[1] + .28, .43), (X0 + .74, HEARTH[1] + .31, .30)], 6), .007, M["brass"], sides=7)
    for k, dx in enumerate((.03, .11)):
        x, y = X0 + BREAST[2] + .06, BREAST[0] + .10 + dx
        m.tube([(x + .05, y, .024), (x, y, .72)], .006, M["iron_black"], sides=7)
        m.lathe([(.006, .71), (.014, .72), (.014, .75), (.001, .77)], M["brass"], (x, y, 0), 12)
    m.to_object("Kitchen_Coal", coll)


# ------------------------------------------------------------------ 調理台
def table(M, coll):
    m = Mesh(seed=730)
    L, W, Ht = 2.20, 1.02, .79
    fu.place(m, *TABLE, 0)                                                # 長い向き（x）が部屋の奥行き
    for k in range(6):
        y = -W / 2 + W * k / 6
        m.box((-L / 2, y + .0008, Ht - .055), (L / 2, y + W / 6 - .0008, Ht), M["wood_top"], m.jitter(.12, .04), .005)
    for s in (-1, 1):
        m.box((-L / 2 + .10, s * (W / 2 - .07) - .013, Ht - .20), (L / 2 - .10, s * (W / 2 - .07) + .013, Ht - .055), M[K], None, .004)
        m.box((s * (L / 2 - .11) - .013, -W / 2 + .08, Ht - .20), (s * (L / 2 - .11) + .013, W / 2 - .08, Ht - .055), M[K], None, .004)
        for q in (-1, 1):
            x, y = s * (L / 2 - .12), q * (W / 2 - .08)
            m.box((x - .048, y - .048, Ht - .21), (x + .048, y + .048, Ht - .055), M[K], None, .005)
            m.lathe([(.030, 0), (.034, .02), (.026, .05), (.034, .09), (.046, .20), (.048, .32), (.040, .43), (.030, .46), (.044, .475), (.044, .495), (.030, .51), (.044, .53), (.047, Ht - .21)], M[K], (x, y, 0), 20)
        for x in (-.52, .0, .52):                                         # 引き出し
            y = s * (W / 2 - .07 + .013)
            m.box((x - .22, min(y, y + s * .014), Ht - .185), (x + .22, max(y, y + s * .014), Ht - .070), M[K], m.jitter(.08), .004)
            with local(m, (x, y + s * .014, Ht - .128), 0, 90 if s < 0 else -90):
                m.lathe([(.010, 0), (.007, .004), (.006, .012), (.015, .02), (.014, .03), (.001, .034)], M["brass"], seg=14)
    m.world()
    m.to_object("Kitchen_Table", coll)

    m = Mesh(seed=731)
    fu.place(m, *TABLE, 0)
    z = Ht
    # 手前（リビング側）：お茶の道具
    m.lathe([(.19, .0), (.20, .004), (.215, .018), (.210, .018), (.195, .008), (.001, .007)], M["silver"], (-.72, .06, z), 44)
    teapot(m, M, -.76, .10, z + .008, .080, 35)
    m.lathe([(.024, 0), (.030, .01), (.036, .035), (.030, .055), (.034, .07), (.030, .07), (.024, .05), (.001, .02)], M["porcelain"], (-.62, .00, z + .008), 20)
    cup(m, M, -.84, -.26, z, turn=-40, tea=True)
    cup(m, M, -.48, -.30, z, turn=-70, tea=True)
    # 中央：パンと果物、花
    m.box((-.24, -.20, z), (.26, .06, z + .020), M["wood_mid"], 1.2, .007)
    with local(m, (.03, -.07, z + .020), 8):
        t = np.linspace(-1, 1, 15)
        P = np.stack([t * .16, np.zeros(15), np.full(15, .044)], 1)
        m.tube(P, np.sqrt(np.maximum(1 - np.abs(t) ** 2.6, .02)) * .056, M["bread"], sides=20, flat=.86, ref=(0, 1, 0))
        for k in range(4):
            x = -.09 + k * .06
            m.tube(catmull([(x - .02, -.034, .080), (x, 0, .0965), (x + .02, .034, .080)], 5), .005, M["flour"], sides=6, flat=.5)
    m.tube([(.10, -.17, z + .030), (.20, -.15, z + .030)], .010, M["wood_black"], sides=8, flat=.6)
    m.prism([(-.10, -.215, z + .0245), (.10, -.183, z + .0245), (.10, -.160, z + .0245), (-.08, -.187, z + .0245)], (0, 0, .002), M["silver"])
    m.lathe([(.055, 0), (.058, .012), (.075, .022), (.125, .055), (.155, .095), (.160, .100), (.150, .098), (.118, .058), (.001, .028)], M["porcelain"], (.10, .28, z), 36)
    heap(m, M["apple"], (.10, .28, z + .040), .115, .038, 8, 11, .92)
    fu.bouquet(m, M, z, 12, "petal_cream", 9, "stoneware", .20, .12, 1.0)
    # 奥：粉をこねる所
    m.lathe([(.075, 0), (.080, .008), (.130, .07), (.162, .135), (.168, .140), (.156, .140), (.122, .072), (.001, .020)], M["enamel_white"], (.76, .22, z), 36)
    m.lathe([(.140, .110), (.08, .124), (.001, .130)], M["flour"], (.76, .22, z), 30)
    m.lathe([(.23, .0), (.21, .0012), (.001, .0016)], M["flour"], (.70, -.16, z), 40)
    m.lathe([(.085, .0), (.105, .018), (.098, .042), (.060, .060), (.001, .066)], M["dough"], (.62, -.12, z), 30)
    with local(m, (.84, -.22, z + .030), 68):
        m.tube([(-.20, 0, 0), (-.13, 0, 0), (-.125, 0, 0), (.125, 0, 0), (.13, 0, 0), (.20, 0, 0)], [.011, .014, .028, .028, .014, .011], M["wood_top"], sides=16)
    for k in range(3):
        m.box((.40 + k * .012, .20 + k * .006, z + k * .026), (.40 + .15, .20 + .21, z + k * .026 + .024), M[("book_r", "book_g", "book_y")[k]], None, .003)
    m.world()
    m.to_object("Kitchen_Table_Things", coll)

    for i, (dx, dy, f) in enumerate(((.74, -.52, 188), (.78, .42, 172), (-.76, .20, 4))):    # 椅子（背が外を向く）
        m = Mesh(seed=735 + i)
        fu.place(m, TABLE[0] + dx, TABLE[1] + dy, f)
        fu.bentwood_chair(m, M)
        m.world()
        m.to_object("Kitchen_Chair_%d" % (i + 1), coll)


# ------------------------------------------------------------------ 食器棚・戸棚・冷蔵庫
def dresser(M, coll):
    m = Mesh(seed=740)
    w = Wall(m, M, (XS, 0, 0), (0, -1, 0))                                # x=-y
    a, b, D, d2, z1 = -11.24, -9.28, .48, .25, 2.42
    cupboard(w, a, b, 0, .86, D, [(1, "top+door"), (1, "top+door")])
    w.rect(a - .02, b + .02, .86, .90, 0, D + .03, K, None, .008)
    w.rect(a, b, .90, z1, .012, .030, K, .75)                             # 背板
    for x in (a, b - .03, (a + b) / 2 - .015):
        w.rect(x, x + .03, .90, z1, 0, d2, K, None, .004)
    zs = (1.32, 1.70, 2.06)
    for z in zs:
        w.rect(a + .01, b - .01, z - .024, z, .012, d2 - .01, K, None, .004)
        w.rect(a + .01, b - .01, z + .045, z + .057, d2 - .035, d2 - .023, K, None, .003)     # 皿の止め
    w.rect(a - .01, b + .01, z1, z1 + .03, 0, d2 + .02, K, None, .005)
    w.strip(a - .03, b + .03, z1 + .03, [(d2 + .01, 0), (d2 + .03, .015), (d2 + .055, .055), (d2 + .075, .065), (d2 + .075, .085), (0, .09)], K)
    w.on()
    g = m.rng
    for i, z in enumerate(zs):                                            # 立てかけた皿
        r = (.135, .125, .115)[i]
        for x0 in (a + .03, (a + b) / 2 + .015):
            L = (b - a) / 2 - .045
            n = int(L / (2 * r + .012))
            for k in range(n):
                with local(m, (x0 + L * (k + .5) / n, -.062 - .02, z + r * .975), g.uniform(-3, 3), 76):
                    plate(m, M, r, rim=((.34, .46, .78), (.40, .55, .45), (.34, .46, .78))[i])
    for x in np.arange(a + .12, b - .08, .118):                           # 下の段のふちに掛けたカップ
        if abs(x - (a + b) / 2) < .05:
            continue
        z = zs[0] - .024
        m.tube(catmull([(x, -d2 + .05, z), (x, -d2 + .05, z - .015), (x, -d2 + .035, z - .024), (x, -d2 + .022, z - .012)], 4), .0022, M["brass"], sides=5)
        with local(m, (x, -d2 + .038, z - .086), 90 + g.uniform(-14, 14), 0):
            with local(m, (.0, 0, 0), 0, 0):
                m.R = m.R @ np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])   # 取っ手を上に
                m.T = m.T + m.R @ np.array([0, 0, -.03])
                cup(m, M, 0, 0, 0, .036, .056, saucer=False, turn=180)
    # 台の上
    teapot(m, M, a + .22, -.26, .90, .085, 215)
    for k, x in enumerate((a + .44, a + .56, a + .68)):
        cup(m, M, x, -.30 + .03 * (k % 2), .90, turn=(200, 250, 230)[k])
    m.lathe([(.055, 0), (.060, .008), (.095, .06), (.100, .13), (.075, .19), (.060, .215), (.070, .245), (.064, .245), (.054, .215), (.001, .10)], M["stoneware"], ((a + b) / 2 + .22, -.24, .90), 30)
    for k in range(7):
        with local(m, ((a + b) / 2 + .52, -.26, .90 + k * .0085)):
            plate(m, M, .125)
    m.lathe([(.050, 0), (.055, .006), (.085, .040), (.110, .085), (.104, .085), (.078, .042), (.001, .012)], M["porcelain"], (b - .18, -.25, .90), 30, (.62, .72, .92))
    m.world()
    m.to_object("Kitchen_Dresser", coll)

    m = Mesh(seed=741)                                                    # 南の壁の戸棚。上は布張りの戸
    s = Wall(m, M, (0, Y0, 0), (-1, 0, 0))
    a, b, D, z1 = -9.10, -7.62, .46, 2.16
    cupboard(s, a, b, 0, .86, D, [(1, "top+door"), (1, "top+door")])
    s.rect(a - .015, b + .015, .86, .895, 0, D + .02, K, None, .006)
    s.rect(a, b, .895, z1, 0, D - .10, K, .7)
    mid = (a + b) / 2
    for x0, x1, k in ((a + .02, a + .37, 1), (a + .376, mid - .003, -1), (mid + .003, mid + .364, 1), (mid + .37, b - .02, -1)):
        c, e, d = .92, z1 - .03, D - .10
        s.rect(x0 + .04, x1 - .04, c + .05, e - .05, d + .003, d + .006, "linen", None)
        for p in ((x0, x0 + .05, c, e), (x1 - .05, x1, c, e), (x0 + .05, x1 - .05, c, c + .06), (x0 + .05, x1 - .05, e - .06, e), (x0 + .05, x1 - .05, (c + e) / 2 - .02, (c + e) / 2 + .02)):
            s.rect(*p, d, d + .022, K, None, .003)
        pull(s, x1 - .025 if k > 0 else x0 + .025, 1.42, d + .02)
    s.strip(a - .02, b + .02, z1, [(D - .10, 0), (D - .07, .015), (D - .04, .05), (D - .02, .06), (D - .02, .08), (0, .085)], K)
    s.on()
    basket(m, M, a + .34, -.18, z1 + .085, .17, .16, 20)
    basket(m, M, a + .80, -.18, z1 + .085, .15, .20, 50)
    pot(m, M, a + 1.20, -.18, z1 + .085, .14, .18, "tin", True)
    m.world()
    m.to_object("Kitchen_Cupboard", coll)

    m = Mesh(seed=742)                                                    # 角の丸い、古い電気冷蔵庫
    s.m = m
    xc, W, D, Hf = -9.66, .66, .60, 1.46
    s.on()
    E = M["enamel_cream"]
    m.box((xc - W / 2 + .03, -D + .06, .0), (xc + W / 2 - .03, -.04, .10), M["iron_black"])
    fu.superbox(m, (xc, -D / 2 - .02, .08 + (Hf - .08) / 2), (W, D - .04, Hf - .08), E, .14, nu=56, nv=28)
    fu.superbox(m, (xc, -D - .012, .30 + (Hf - .36) / 2), (W - .035, .085, Hf - .38), E, .16, 1.03, nu=56, nv=28)
    fu.superbox(m, (xc, -D - .008, .195), (W - .035, .06, .16), E, .2, 1.0, nu=48, nv=16)
    m.world()
    s.rect(xc - W / 2 + .045, xc - W / 2 + .075, .80, 1.02, D + .052, D + .075, "silver", None, .008)
    s.rect(xc - W / 2 + .045, xc - W / 2 + .11, .955, .985, D + .040, D + .068, "silver", None, .006)
    s.rect(xc - .07, xc + .07, 1.225, 1.250, D + .050, D + .057, "silver", None, .004)
    for z in (.45, 1.25):
        s.rect(xc + W / 2 - .03, xc + W / 2 - .008, z, z + .06, D - .02, D + .035, "silver", None, .006)
    s.on()
    crock(m, M, xc - .14, -.28, Hf - .004, .075, .17)
    m.lathe([(.055, 0), (.058, .004), (.105, .05), (.118, .078), (.110, .078), (.095, .05), (.001, .012)], M["enamel_green"], (xc + .14, -.30, Hf - .004), 28)
    m.world()
    m.to_object("Kitchen_Refrigerator", coll)


# ------------------------------------------------------------------ 棚・灯り・小物
def shelf(w, x0, x1, z, D=.19):
    w.rect(x0, x1, z - .026, z, 0, D, K, None, .005)
    for x in (x0 + .09, x1 - .09):
        corbel(w, x, z - .026, .045, .16, D * .72, K)


def fittings(M, coll):
    m = Mesh(seed=750)
    n = Wall(m, M, (0, Y1, 0), (1, 0, 0))
    g = m.rng
    fills = ("spice", "bean", "herb", "flour", "pasta", "spice", "herb", "bean")
    for x0, x1, sd in ((X0 + .06, WIN_N[0] - .20, 0), (WIN_N[1] + .20, X1 - .12, 3)):      # 窓の両脇の、びんの棚
        for i, z in enumerate((1.78, 2.14)):
            shelf(n, x0, x1, z)
            n.on()
            x, k = x0 + .07, sd + i * 2
            while x < x1 - .06:
                r = float(g.uniform(.034, .048))
                x += r
                if x > x1 - .05:
                    break
                if k % 5 == 4:
                    crock(m, M, x, -.10, z, r, .12)
                else:
                    jar(m, M, x, -.10, z, r, float(g.uniform(.12, .17)), (fills[k % 8], float(g.uniform(.5, .9))), ("cork", "tin", "cork")[k % 3])
                x += r + .018
                k += 1
            m.world()
    for x in np.arange(WIN_N[1] + .32, X1 - .15, .14):                    # 棚の下に掛けたマグ
        n.on()
        m.tube(catmull([(x, -.12, 1.752), (x, -.12, 1.735), (x, -.105, 1.727), (x, -.092, 1.739)], 4), .0025, M["brass"], sides=5)
        with local(m, (x, -.105, 1.672), 90):
            m.R = m.R @ np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])
            m.T = m.T + m.R @ np.array([0, 0, -.04])
            cup(m, M, 0, 0, 0, .040, .078, "enamel_white", False, 180, band=(.12, .22, .45))
        m.world()
    # 呼び鈴の箱（リビングへの扉の上）
    s = Wall(m, M, (0, Y0, 0), (-1, 0, 0))
    xm, z0, z1 = -(DOOR[0] + DOOR[1]) / 2, 2.36, 2.78
    s.rect(xm - .52, xm + .52, z0, z1, 0, .035, KD, None, .006)
    s.loops(xm - .52, xm + .52, z0, z1, [(0, .035), (0, .055), (.018, .060), (.030, .045), (.034, .036)], K)
    for k in range(6):
        x = xm - .40 + k * .16
        s.rect(x - .055, x + .055, z0 + .055, z0 + .095, .035, .038, "dial")
        s.rect(x - .038, x + .038, z0 + .071, z0 + .078, .038, .0385, "frame_black")
        s.on()
        a = np.linspace(0, 4.2 * np.pi, 40)
        q = .030 * (1 - .15 * a / np.pi)
        m.tube(np.stack([x + np.cos(a) * q, np.full(40, -.055), z1 - .095 + np.sin(a) * q], 1), .0028, M["brass_old"], sides=5)
        m.tube(catmull([(x + .030, -.055, z1 - .095), (x + .034, -.060, z1 - .14), (x + .012, -.066, z1 - .165)], 5), .0028, M["brass_old"], sides=5)
        m.lathe([(.004, 0), (.012, -.008), (.018, -.034), (.030, -.058), (.032, -.062), (.026, -.058), (.001, -.02)], M["brass"], (x + .010, -.070, z1 - .165), 20)
        m.world()
    # 丸い掛け時計
    s.on()
    with local(m, (-9.66, 0, 2.18), 0, 90):
        turned(m, [(.165, 0), (.170, .02), (.160, .042), (.142, .046), (.136, .030)], M["wood_black"], seg=48)
        m.lathe([(.138, .030), (.001, .031)], M["dial"], seg=48)
        for k in range(12):
            a = k * math.pi / 6
            m.beam((math.sin(a) * .104, math.cos(a) * .104, .0325), (math.sin(a) * .124, math.cos(a) * .124, .0325), .009 if k % 3 == 0 else .004, .001, M["frame_black"])
        for a, L, wd in ((math.radians(305), .070, .009), (math.radians(60), .105, .006)):
            m.beam((-math.sin(a) * .018, -math.cos(a) * .018, .036), (math.sin(a) * L, math.cos(a) * L, .036), wd, .0015, M["frame_black"])
        turned(m, [(.148, .040), (.150, .048), (.142, .052), (.137, .030)], M["brass"], seg=48)
    m.world()
    # 帽子掛けとエプロン（勝手口の手前の壁）
    t = Wall(m, M, (0, YS, 0), (-1, 0, 0))
    a, b = -X1 + .12, -XS - .14
    t.rect(a, b, 1.70, 1.79, 0, .022, K, None, .006)
    for k in range(4):
        x = a + .10 + k * (b - a - .2) / 3
        t.on()
        m.tube(catmull([(x, -.022, 1.735), (x, -.07, 1.725), (x, -.095, 1.75), (x, -.10, 1.775)], 5), .006, M["brass"], sides=8)
        m.lathe([(.006, 0), (.011, .008), (.001, .018)], M["brass"], (x, -.10, 1.772), 10)
        m.world()
    x = a + .10 + (b - a - .2) / 3
    p, q = t.at(x - .16, 1.60, .055), t.at(x + .16, 1.60, .055)
    curtain(m, M, p, q, .78, 1.52, "linen_plain", 4, .022, seed=9, nz=14)
    m.tube(catmull([p + (0, 0, -.08), t.at(x - .03, 1.70, .075), t.at(x, 1.745, .085), t.at(x + .03, 1.70, .075), q + (0, 0, -.08)], 6), .006, M["linen_plain"], sides=6)
    t.on()
    x = a + .10 + 2.6 * (b - a - .2) / 3
    with local(m, (x, -.10, 1.62), 10, 74):                               # 麦わら帽子
        m.lathe([(.185, .0), (.180, .006), (.095, .012), (.088, .05), (.070, .085), (.001, .095)], M["basket"], seg=40, tint=1.5)
        m.lathe([(.0965, .012), (.0925, .040)], M["frame_black"], seg=40)
    m.world()
    m.to_object("Kitchen_Fittings", coll)

    m = Mesh(seed=751)                                                    # つり下げた灯
    for y in LAMPS:
        x, z = TABLE[0], 1.98
        m.lathe([(.055, 0), (.055, -.012), (.022, -.035), (.008, -.05)], M["brass_old"], (x, y, H), 20)
        m.tube([(x, y, H - .04), (x, y, z + .20)], .0045, M["brass_old"], sides=7)
        m.lathe([(.014, .21), (.022, .20), (.024, .15), (.034, .135)], M["brass_old"], (x, y, z), 20)
        turned(m, [(.034, .135), (.060, .125), (.120, .085), (.180, .025), (.192, .0), (.192, -.006), (.186, -.004)], M["enamel_green"], (x, y, z), 44)
        turned(m, [(.186, -.004), (.174, .024), (.115, .080), (.055, .118), (.001, .125)], M["enamel_white"], (x, y, z), 44)
        globe(m, (x, y, z + .030), .038, M["bulb_warm"])
    m.to_object("Kitchen_Lamps", coll)

    m = Mesh(seed=752)
    e = Wall(m, M, (X1, 0, 0), (0, -1, 0))
    fu.radiator(e, -WIN_E[1] + .02, -WIN_E[0] - .02, .82, .17, "radiator_white", .06, .08, .085, square=True)
    y = BEAMS[4] - .11                                                    # 梁に掛けて干した香草とにんにく
    for k, (x, L, mt) in enumerate(((8.10, .30, "herb"), (8.42, .26, "herb_dry"), (8.72, .32, "herb"), (11.55, .28, "herb_dry"), (11.86, .32, "herb"))):
        herbs(m, M, x, y, H - .10, L, k, mt)
    x = 12.20
    m.tube([(x, y, H - .10), (x, y, H - .72)], .008, M["basket"], sides=6)
    for k in range(13):
        a = k * 2.4
        with local(m, (x + math.cos(a) * .035, y + math.sin(a) * .035, H - .20 - k * .040), math.degrees(a), 0):
            m.lathe([(.006, .032), (.007, .018), (.020, .006), (.026, -.010), (.018, -.024), (.001, -.028)], M["garlic"], seg=12, tint=m.jitter(.08))
    m.to_object("Kitchen_Hangings", coll)

    m = Mesh(seed=753)                                                    # 床に置いたもの
    basket(m, M, 12.70, 15.10, 0, .21, .22, 0)
    heap(m, M["potato"], (12.70, 15.10, .06), .19, .045, 22, 1, .82)
    basket(m, M, 12.72, 14.66, 0, .17, .17, 30, True)
    heap(m, M["onion"], (12.72, 14.66, .05), .15, .040, 14, 3, .92)
    fu.place(m, 12.42, 15.24, 0)                                          # ほうき
    m.tube([(0, 0, .30), (.10, .06, 1.42)], .011, M["wood_top"], sides=9)
    with local(m, (0, 0, 0), 20):
        for k in range(46):
            u = -1 + 2 * k / 45
            m.tube([(u * .03 + .0, 0, .34), (u * .09, .008 * math.sin(k * 2.1), .16), (u * .135, .014 * math.sin(k * 3.7), .008)], .0042, M["basket"], sides=5, tint=float(m.rng.uniform(1.0, 1.6)))
        for z in (.30, .25):
            m.tube([(-.055, -.006, z), (.055, -.006, z)], .010, M["cord"], sides=6, flat=.6)
    m.world()
    rug(m, M, 9.45, 10.75, 13.98, 14.66, "rug_red")
    m.box((XS + .16, YS + .05, 0), (X1 - .20, YS + .36, .012), M["slab"], .8)       # 長靴と石の靴置き
    for k in range(2):
        x = XS + .36 + k * .15
        m.lathe([(.050, .10), (.052, .30), (.058, .345), (.052, .345), (.046, .20), (.001, .19)], M["glaze"], (x, YS + .16, .012), 18)
        fu.superbox(m, (x, YS + .205, .058), (.10, .27, .10), M["glaze"], .45, nu=28, nv=14)
    m.to_object("Kitchen_Floor_Things", coll)


LAMPS = (TABLE[1] - .62, TABLE[1] + .62)


def build(M, coll):
    shell(M, coll)
    sink(M, coll)
    stove(M, coll)
    table(M, coll)
    dresser(M, coll)
    fittings(M, coll)
