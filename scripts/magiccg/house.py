# -*- coding: utf-8 -*-
"""外観と内観を合体させた洋館：内観の部屋がすべて収まるように広げた外側・サンルーム・開け閉めできる扉。

座標は内観（hall.py）と同じ： 玄関ホールの中心線が x=0、正面の大窓の壁が y=0、奥が +Y、1階の床が z=0。
部屋の内側の面から T だけ外に、外壁の面がある。イメージ画像の外観（mansion.py）とは x = 外観の x + 13.4 で対応する。

  玄関の箱・列柱の廊    … 風除室
  大きな切妻（5枚の窓）  … 玄関ホール。天窓に光を入れるため、屋根の一部がガラス
  その左奥の高い切妻     … 3階ホール（奥の窓は、廊下の棟の屋根ごしに外を向く）
  手前の低い切妻         … リビング（窓の位置は内観と同じ）
  リビングの奥           … 台所。北と東に窓、東に勝手口（外の石段でテラスと裏庭へ出る）
  サンルーム             … リビングのガラス扉の先
  奥の低い棟             … 2階の廊下（窓は北の壁に並ぶ）
  主屋の右の2階          … 寝室。窓の外は、大屋根の下のガラス屋根のポーチ（光を入れるための空間で、出入りはできない）
塔・サンルームの上の2階・左の棟・主屋の左側は外から見える形だけで、中に部屋はない（そこの窓は映り込みだけの窓）。
"""

import math

import numpy as np

from . import furniture as fu
from . import hall, kitchen, living, parts, upstairs
from .interior_mats import grain_uv, worn_edges
from .kit import Mesh, unit
from .mansion import COURT, Face, Roof, chimney, creeper
from .materials import finish, new_mat
from .parts import Wall

T = .35                                                   # 壁の厚さ
F2, F3, FB = hall.F2, hall.F3, upstairs.FB
BASE = COURT - .3                                         # 外壁の下端
X, Y, XM, YM = (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)

# 外壁の面（部屋の寸法 + T）
WEST, EAST = -14.25, upstairs.CX1 + T                     # 主屋の左右（-14.25, 13.35）
NORTH = upstairs.CY1 + T                                  # 廊下の棟の奥の壁（15.80）
REAR_Y = upstairs.LN + T                                  # 主屋の奥の壁（13.65）。廊下の棟の屋根より上に見える
WEST_Y = 6.45                                             # 主屋の左側の正面
BED_Y = upstairs.BED[2] - T                               # 寝室の正面の壁（6.63）
LAND = (upstairs.LX0 - T, hall.WELL[1] + T, upstairs.LY0 - T)     # 3階ホール（-8.95, -1.34, 4.05）
LIV = (hall.HX + .25, living.X1 + T, living.Y0 - T)       # リビング（3.45, 12.12, 1.15）
HALL_W, HALL_Y = hall.HX + T, -T                          # ホールの半幅、正面の壁
PORCH_X, PORCH_Y = 2.30 + T, hall.FRONT - T               # 玄関の箱（2.65, -5.45）
LEFT = (upstairs.CX0 - T, WEST, 3.60)                     # 左の棟（-19.35, -14.25）
MAIN_Y = 3.20                                             # 主屋の右半分の、2階の壁
PORCH2 = (7.55, 13.00)                                    # 寝室の前のポーチ（x）。奥行きは MAIN_Y + T から BED_Y
SUN_ROOM = [(LIV[1], 1.45), (17.90, 1.45), (20.10, 3.65), (20.10, 11.05)]

# 屋根。正面の斜面は1枚の大きな面で、右では低く、左の寝室の上では高い軒になる
K = .75
front = lambda y: 6.5 + K * (y - 1.15)
rear = lambda y: 10.5 + K * (NORTH - y)
RIDGE_Y = (10.5 + K * NORTH - 6.5 + K * 1.15) / (2 * K)
RIDGE = front(RIDGE_Y)
lean = lambda y: 7.40 + .14 * (NORTH - y)                 # 廊下の棟の、緩い片流れの屋根
HS, HT = 1.15, 7.65                                       # ホールの切妻：勾配と、壁の上端
HAP = HT + HALL_W * HS
CS, CT = .90, 10.35                                       # 3階ホールの切妻
CC, CW = (LAND[0] + LAND[1]) / 2, (LAND[1] - LAND[0]) / 2
CAP = CT + CW * CS
LS, LT = .667, 4.10                                       # リビングの切妻
LC, LW = (LIV[0] + LIV[1]) / 2, (LIV[1] - LIV[0]) / 2
LAP = LT + LW * LS
SKY_ATTIC = 7.53                                          # ホールの天井裏の床


# ------------------------------------------------------------------ 材質
def clear_glass(name, tint=(.93, .95, .97), haze=0.0, haze_col=(.85, .88, .92)):
    """両側から見られる板ガラス。haze=白く濁る割合（すりガラス）"""
    m, t = new_mat(name)
    back = t.N.new("ShaderNodeNewGeometry").outputs["Backfacing"]
    ior = t.math("ADD", 1.45, t.math("MULTIPLY", back, 1 / 1.45 - 1.45))         # 裏から見ても同じ映り込みになる屈折率
    shadow = t.N.new("ShaderNodeLightPath").outputs["Is Shadow Ray"]
    f = t.math("MULTIPLY", t.n("ShaderNodeFresnel", IOR=ior).outputs[0], t.math("SUBTRACT", 1.0, shadow))
    mx = t.N.new("ShaderNodeMixShader")
    t.set(mx.inputs[0], f)
    t.set(mx.inputs[1], t.n("ShaderNodeBsdfTransparent", Color=tint).outputs[0])
    t.set(mx.inputs[2], t.n("ShaderNodeBsdfGlossy", Color=(1, 1, 1), Roughness=.012).outputs[0])
    s = mx.outputs[0]
    if haze:
        k = t.N.new("ShaderNodeMixShader")
        k.inputs[0].default_value = haze
        t.set(k.inputs[1], s)
        t.set(k.inputs[2], t.n("ShaderNodeBsdfTranslucent", Color=haze_col).outputs[0])
        s = k.outputs[0]
    return finish(m, t, s, (.6, .65, .7), haze=False)


def see_through(I):
    """内観の「光る窓」を、外が見える本物のガラスに差し替える"""
    pane = clear_glass("House_Glass")
    for k in ("win_hall", "win_door", "win_well", "win_cor", "win_bed", "win_liv", "win_kit"):
        I[k] = pane
    I["win_sky"] = clear_glass("House_Skylight_Glass", (.96, .97, .98), .30)
    I["win_door_liv"] = clear_glass("House_Door_Glass", (.90, .92, .93), .22)
    return pane


# ------------------------------------------------------------------ 多角形の屋根
def cut(poly, nx, ny, d):
    """凸多角形のうち nx*x + ny*y <= d の側"""
    out = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        a, b = nx * p[0] + ny * p[1] - d, nx * q[0] + ny * q[1] - d
        if a <= 0:
            out.append(p)
        if a * b < 0:
            k = a / (a - b)
            out.append((p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k))
    return out if len(out) > 2 else []


def minus(poly, r):
    """凸多角形から長方形 r=(x0, x1, y0, y1) を抜いた残り（凸多角形のリスト）"""
    x0, x1, y0, y1 = r
    mid = cut(cut(poly, 0, -1, -y0), 0, 1, y1)
    parts_ = [cut(poly, 0, 1, y0), cut(poly, 0, -1, -y1)]
    if mid:
        parts_ += [cut(mid, 1, 0, x0), cut(mid, -1, 0, -x1)]
    return [p for p in parts_ if p]


class Pitch:
    """屋根の斜面 z = gx*x + gy*y + c。平面図の多角形で範囲を決めて、瓦やガラスを張る"""

    def __init__(self, m, M, gx, gy, c, eave):
        self.m, self.M, self.g = m, M, (gx, gy, c)
        h = math.hypot(gx, gy)
        self.n = unit((-gx, -gy, 1.0))
        self.v = unit((gx / h, gy / h, h))
        self.u = np.cross(self.v, self.n)
        self.o = np.array(self.at(*eave))                 # 瓦の列をそろえる基準（軒の点）
        self.under = "dark"                               # 裏面の材質

    def at(self, x, y, up=0.0):
        p = np.array([x, y, self.g[0] * x + self.g[1] * y + self.g[2]])
        return p + self.n * up

    def slates(self, poly, holes=(), row=.23, wid=.27, thick=.022):
        """瓦を1枚ずつ。多角形のふちにかかる瓦は切る"""
        todo = [list(poly)]
        for h in holes:
            todo = [q for p in todo for q in minus(p, h)]
        for p in todo:
            self._piece(p, row, wid, thick)

    def _piece(self, poly, row, wid, thick):
        m, r = self.m, self.m.rng
        P = [self.at(x, y) for x, y in poly]
        m.add([p - self.n * .03 for p in P], [list(range(len(P)))], self.M[self.under])
        q = [((p - self.o) @ self.u, (p - self.o) @ self.v) for p in P]
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, q[1:] + q[:1]))
        if area < 0:
            q = q[::-1]
        E = []
        for a, b in zip(q, q[1:] + q[:1]):                 # 辺ごとの外向き法線
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if L > 1e-6:
                nx, ny = (b[1] - a[1]) / L, -(b[0] - a[0]) / L
                E.append((nx, ny, nx * a[0] + ny * a[1]))
        t0, t1 = min(b for _, b in q), max(b for _, b in q)
        V, F, C = [], [], []
        W = lambda s, t, z: self.o + self.u * s + self.v * t + self.n * z
        for i in range(math.floor(t0 / row + 1e-6), math.ceil(t1 / row - 1e-6)):
            v0, v1 = i * row, (i + 1) * row + .05
            band = cut(cut(q, 0, -1, -v0), 0, 1, v0 + row)
            if not band:
                continue
            lo, hi = min(a for a, _ in band), max(a for a, _ in band)
            x = lo - r.uniform(0, wid)
            tone = 1 + r.normal(0, .05)
            while x < hi:
                w = wid * r.uniform(.75, 1.25)
                a, b = x + .004, x + w - .004
                x += w
                d = r.normal(0, .008)
                h0, h1 = thick + abs(r.normal(0, .006)), .004
                box = [(a, v0 + d), (b, v0 + d), (b, v1), (a, v1)]
                whole = all(nx * s + ny * t <= e for s, t in box for nx, ny, e in E)
                c = tone * (1 + r.normal(0, .13))
                w_ = r.normal(0, .03)
                tint = (c * (1 + w_), c, c * (1 - w_))
                k = len(V)
                z = lambda t: h0 + (h1 - h0) * (t - v0 - d) / (v1 - v0 - d)
                if whole:
                    V += [W(s, t, z(t)) for s, t in box] + [W(a, v0 + d, -.02), W(b, v0 + d, -.02)]
                    F += [(k, k + 1, k + 2, k + 3), (k + 4, k + 5, k + 1, k)]
                    C += [tint, (c * .35,) * 3]
                    continue
                g = box
                for nx, ny, e in E:
                    g = cut(g, nx, ny, e) if g else g
                if g:
                    m.add([W(s, t, z(t)) for s, t in g], [list(range(len(g)))], self.M["slate"], np.clip(tint, .1, 2))
        if V:
            m.add(V, F, self.M["slate"], np.clip(C, .1, 2))

    def glazing(self, r, glass, gap=.52, cross=1.45):
        """ガラスの屋根。r=(x0, x1, y0, y1)"""
        m, M = self.m, self.M
        x0, x1, y0, y1 = r
        m.add([self.at(x, y, .02) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], [(0, 1, 2, 3)], glass)
        run = abs(self.g[0]) > abs(self.g[1])              # 斜面が X 方向に登るか
        a0, a1, b0, b1 = (y0, y1, x0, x1) if run else (x0, x1, y0, y1)
        P = (lambda a, b: self.at(b, a, .03)) if run else (lambda a, b: self.at(a, b, .03))
        k = max(1, round((a1 - a0) / gap))
        for i in range(k + 1):
            a = a0 + (a1 - a0) * i / k
            m.beam(P(a, b0), P(a, b1), .14 if i in (0, k) else .045, .10 if i in (0, k) else .07, M["trim"], .8, up=self.n)
        k = max(1, round((b1 - b0) / cross))
        for i in range(k + 1):
            b = b0 + (b1 - b0) * i / k
            m.beam(P(a0, b), P(a1, b), .14 if i in (0, k) else .05, .09 if i in (0, k) else .05, M["trim"], .8, up=self.n)


# ------------------------------------------------------------------ 外壁と屋根
def shell(M, I, coll, pane):
    w, f, rf, v = Mesh(seed=500), Mesh(seed=501), Mesh(seed=502), Mesh(seed=503)
    MG = {**M, "glass": pane}
    F = lambda o, u, real=False: Face(f, MG if real else M, o, u)
    W = lambda o, u: Wall(w, M, o, u)
    R = Roof(rf, M)
    P = "plaster"

    def opening(wl, fc, x0, x1, z0, z1, depth, mat="frame", w_=.10, sill=True):
        """部屋につながる窓：外壁の穴の見込みと、外の額縁"""
        wl.reveal(x0, x1, z0, z1, depth, mat)
        for a, b, c, d in ((x0 - w_, x1 + w_, z1, z1 + w_), (x0 - w_, x0, z0, z1), (x1, x1 + w_, z0, z1)):
            fc.rect(a, b, c, d, 0, .07, mat, f.jitter(.1), .012)
        if sill:
            fc.rect(x0 - w_ - .05, x1 + w_ + .05, z0 - .11, z0, 0, .14, mat, 1.0, .01)

    # ================ 玄関ホールの大きな切妻 ================
    g = W((0, HALL_Y, 0), X)
    gf = F((-HALL_W, HALL_Y, 0), X)
    win = [(k * .994 - .38, k * .994 + .38, 3.88, 6.60) for k in range(-2, 3)]
    g.fill(-HALL_W, HALL_W, 3.62, HT, P, win)              # この下は玄関の箱とつながる
    for s in (-1, 1):
        g.fill(*sorted((s * PORCH_X, s * HALL_W)), BASE, 3.62, P)
    g.poly([(-HALL_W, HT), (HALL_W, HT), (0, HAP - .1)], P)
    for h in win:
        g.reveal(*h, .17, "frame_light")
    c = HALL_W
    for k in range(-3, 3):                                 # 窓の間の方立
        x = c + (k + .5) * .994
        gf.rect(x - .085, x + .085, 3.80, 6.68, 0, .10, "frame_light", f.jitter(.1), .012)
    gf.rect(c - 2.62, c + 2.62, 6.60, 6.78, 0, .12, "frame_light", 1.0, .012)
    gf.rect(c - 2.68, c + 2.68, 3.72, 3.88, 0, .15, "frame_light", .95, .012)
    for a, b in ((0, .22), (2 * c - .22, 2 * c)):
        gf.rect(a, b, 0, HT - .1, 0, .05, "frame_light", 1.1)
    zs = lambda x: HAP - .28 - abs(x - c) * HS
    gf.wood(.25, 7.30, 2 * c - .25, 7.30, .22)
    gf.wood(1.0, 8.55, 2 * c - 1.0, 8.55, .17)
    for x in (c - .95, c + .85):
        gf.wood(x, 7.28, x, zs(x), .17)
    gf.wood(c - .95, 10.25, c + .85, 10.25, .15)
    gf.window(c - .57, c + .47, 8.80, 10.05, 3, 4, .11, .03, "frame_light", True)
    W((-HALL_W, 0, 0), YM).fill(-LAND[2], T, BASE, HT, P)          # 左右の外壁
    W((HALL_W, 0, 0), Y).fill(-T, MAIN_Y + .1, 4.0, HT, P)
    W((HALL_W, 0, 0), Y).fill(-T, LIV[2] + .02, BASE, 4.0, P)       # この奥はリビング
    for s in (-1, 1):                                      # 屋根
        p = Pitch(rf, M, -s * HS, 0, HAP, (s * (HALL_W + .5), 0))
        p.under = "frame_light"                            # 天井裏は、吹き抜けの窓から見える
        y0 = HALL_Y - .55
        valley = lambda x: 1.15 + (HAP - HS * abs(x) - 6.5) / K    # 正面の大屋根とぶつかる線
        e = HALL_W + .5
        if s > 0:
            glass = (.35, 2.30, .90, 4.30)
            side = (.35, 1.25, 4.46, 5.95)
            p.slates([(0, y0), (e, y0), (e, valley(e)), (0, valley(0))], [glass, side])
            p.glazing(side, pane)
        else:
            glass = (LAND[1] + .06, -.35, .90, 5.60)
            side = (-2.60, LAND[1] - .12, .90, 3.70)
            p.slates([(-e, y0), (LAND[1], y0), (LAND[1], LAND[2]), (-e, LAND[2])], [side])
            p.glazing(side, pane)
            p.slates([(LAND[1], y0), (0, y0), (0, valley(0)), (LAND[1], valley(LAND[1]))], [glass])
        p.glazing(glass, pane)
        q = [(s * e, y0, HT - .5 * HS - .12), (0, y0, HAP - .12), (0, HALL_Y, HAP - .12), (s * e, HALL_Y, HT - .5 * HS - .12)]
        rf.add(q if s > 0 else q[::-1], [(0, 1, 2, 3)], M["trim"], (.75, .72, .85))
        R.board((s * e, y0 - .02, HT - .5 * HS - .09), (0, y0 - .02, HAP - .09), .30)
        R.board((s * e, y0, HT - .5 * HS - .08), (s * e, 1.9 if s > 0 else LAND[2], HT - .5 * HS - .08), .16, out=(s, 0, 0))
    R.cap((0, HALL_Y - .55, HAP), (0, 8.1, HAP))
    creeper(v, M, (-HALL_W, HALL_Y, 6.75), X, 2 * HALL_W, 4.4,
            [(4.6, 0, 3.4), (5.2, .1, 2.6), (5.9, 0, 1.4), (3.0, .3, 1.4), (1.8, .2, 1.0), (4.2, 1.5, 2.2)], 9, mask=lambda x, z: z < 4.4 - abs(x - c) * HS)
    creeper(v, M, (HALL_W, HALL_Y, .3), Y, 1.4, 6.6, [(.2, 0, 4.4), (.6, 1, 4.4), (1.0, 2, 3.8)], 12)

    # ---- 天井裏（天窓の上の、ガラス屋根の下の空間） ----
    at = Wall(w, M, (0, 0, SKY_ATTIC), X, up=Y)
    at.fill(-HALL_W, HALL_W, -T, hall.BACK + .1, "frame_light", [(hall.SKY[0], hall.SKY[1], hall.SKY[2], hall.SKY[3]), (-HALL_W - 1, LAND[1], LAND[2], 99)])
    at = W((0, hall.BACK + .10, 0), X)
    at.fill(LAND[1], LIV[0], 7.3, 12.7, P)
    w.poly([(LIV[0], MAIN_Y, 7.4), (LIV[0], hall.BACK + .1, 7.4), (LIV[0], hall.BACK + .1, rear(hall.BACK + .1) - .05), (LIV[0], RIDGE_Y, RIDGE - .05), (LIV[0], MAIN_Y, front(MAIN_Y) - .05)], M[P])
    well = W((LAND[1], 0, 0), Y)                            # 吹き抜けの窓のある壁（天井裏の側）
    holes = [(y - .62, y + .62, hall.CEIL + .42, F3 + 3.29) for y in (5.55, 8.02, 10.50)]
    well.fill(LAND[2], hall.BACK + .1, SKY_ATTIC, CT, P, holes)
    for h in holes:
        well.reveal(*h, .19, "frame_light")
    yv = 1.15 + (CT - 6.5) / K
    well.poly([(yv, CT), (hall.BACK + .1, CT), (hall.BACK + .1, 12.6), (RIDGE_Y, RIDGE - .05)], P)

    # ================ 3階ホールの高い切妻 ================
    x0, x1, y0 = LAND
    n = W((0, y0, 0), X)
    n.fill(x0, -HALL_W, BASE, HT, P)
    n.fill(x0, x1, HT, CT, P)
    n.fill(-HALL_W, x1, SKY_ATTIC, HT, P)
    n.poly([(x0, CT), (x1, CT), (CC, CAP - .1)], P)
    W((x0, 0, 0), YM).fill(-WEST_Y - .1, -y0, BASE, CT, P)
    e = CW + .5
    for s in (-1, 1):
        p = Pitch(rf, M, -s * CS, 0, CAP + s * CS * CC, (CC + s * e, 0))
        ze = CT - .5 * CS
        yv = 1.15 + (ze - 6.5) / K
        p.slates([(CC, y0 - .55), (CC + s * e, y0 - .55), (CC + s * e, yv), (CC, 1.15 + (CAP - 6.5) / K)][::s])
        q = [(CC + s * e, y0 - .55, ze - .12), (CC, y0 - .55, CAP - .12), (CC, y0, CAP - .12), (CC + s * e, y0, ze - .12)]
        rf.add(q if s > 0 else q[::-1], [(0, 1, 2, 3)], M["trim"], (.75, .72, .85))
        R.board((CC + s * e, y0 - .57, ze - .09), (CC, y0 - .57, CAP - .09), .30)
        R.board((CC + s * e, y0 - .55, ze - .08), (CC + s * e, yv, ze - .08), .16, out=(s, 0, 0))
    R.cap((CC, y0 - .55, CAP), (CC, 10.8, CAP))
    a = F((x0, y0, 0), X)
    L = x1 - x0
    for x in (.1, L - .1):
        a.wood(x, 0 if x < 1 else HT + 2.6, x, CT, .2, .06)
    for z in (6.35, 9.95):
        a.wood(0, z, L if z > 9 else 5.0, z, .22, .06)
    zs = lambda x: CAP - .28 - abs(x - CW) * CS
    a.wood(.9, 11.35, L - .9, 11.35, .17)
    for x in (CW - 1.3, CW, CW + 1.3):
        a.wood(x, 9.95, x, zs(x), .17)
    for x in (2.95, 4.35):
        a.wood(x, 6.35, x, 9.95, .15)
    a.window(3.15, 4.20, 7.35, 9.25, 2, 3, .11, .045, "frame", True, curtain=True)
    a.french(3.05, 4.95, 0, 2.05, 2.75, 2, 3, 4, .85, 2)           # 列柱の廊に面した1階
    a.window(.5, 1.4, 1.0, 2.7, 2, 3, .1, .04)
    creeper(v, M, (x0, y0, 3.9), X, 5.0, 6.4, [(3.0, 0, 5), (3.6, .1, 5.5), (4.6, 0, 4.5)], 7)

    # ================ 主屋の左側（中に部屋はない） ================
    ez = front(WEST_Y)
    W((0, WEST_Y, 0), X).fill(WEST, x0, BASE, ez, P)
    a = F((WEST, WEST_Y, 0), X)
    a.window(3.23, 4.27, 7.03, 9.11, 2, 3, .11, .045, "frame", True, curtain=True)
    L = x0 - WEST
    for x in (.1, 1.75, 2.75, 4.75, L - .1):
        a.wood(x, 6.2, x, ez, .16)
    a.wood(0, 6.2, L, 6.2, .22, .06)
    a.wood(0, 9.55, L, 9.55, .16)
    for x in (.8, 3.2):
        a.window(x, x + 1.4, 1.1, 3.3, 2, 3, .11, .045, "frame", True)
        a.window(x, x + 1.4, 4.1, 5.5, 2, 2, .11, .045, "frame", True)
    W((WEST, 0, 0), YM).poly([(-WEST_Y, 9.0), (-WEST_Y, ez), (-RIDGE_Y, RIDGE - .1), (-REAR_Y, rear(REAR_Y)), (-REAR_Y, 9.0)][::-1], P)

    # ================ 主屋の大屋根 ================
    p = Pitch(rf, M, 0, K, 6.5 - K * 1.15, (0, MAIN_Y - .55))
    r0 = RIDGE_Y
    yc = lambda x: 1.15 + (CAP - CS * abs(x - CC) - 6.5) / K        # 3階ホールの切妻との谷
    yh = lambda x: 1.15 + (HAP - HS * abs(x) - 6.5) / K             # ホールの切妻との谷
    by = WEST_Y - .55
    xb = CC - (CAP - front(by)) / CS
    p.slates([(WEST - .5, by), (xb, by), (CC, yc(CC)), (CC, r0), (WEST - .5, r0)])
    p.slates([(CC, yc(CC)), (x1, yc(x1)), (x1, r0), (CC, r0)])
    glass = (LAND[1] + .06, 3.00, 8.45, 10.75)
    p.under = "frame_light"
    p.slates([(x1, yh(x1)), (0, yh(0)), (0, r0), (x1, r0)], [glass])
    p.slates([(0, yh(0)), (LIV[0] - .1, yh(LIV[0] - .1)), (LIV[0] - .1, r0), (0, r0)], [glass])
    p.glazing(glass, pane)
    p.under = "dark"
    xp, yp = PORCH2[0], BED_Y + .05                        # この内側は、寝室の前のポーチの天井になる
    p.slates([(LIV[0] - .1, MAIN_Y - .55), (xp, MAIN_Y - .55), (xp, r0), (LIV[0] - .1, r0)])
    p.slates([(xp, yp), (EAST + .55, yp), (EAST + .55, r0), (xp, r0)])
    glass = (8.42, 10.86, 3.42, 6.25)
    p.under = "frame_light"
    p.slates([(xp, MAIN_Y - .55), (EAST + .55, MAIN_Y - .55), (EAST + .55, yp), (xp, yp)], [glass])
    p.glazing(glass, pane)
    p.under = "dark"
    q = Pitch(rf, M, 0, -K, 10.5 + K * NORTH, (0, REAR_Y + .55))
    q.slates([(WEST - .5, r0), (EAST + .55, r0), (EAST + .55, REAR_Y + .55), (WEST - .5, REAR_Y + .55)])
    q = Pitch(rf, M, 0, -.14, 7.40 + .14 * NORTH, (0, NORTH + .45))           # 廊下の棟
    q.slates([(WEST, REAR_Y), (EAST + .35, REAR_Y), (EAST + .35, NORTH + .45), (WEST, NORTH + .45)])
    R.cap((WEST - .5, r0, RIDGE), (EAST + .6, r0, RIDGE))
    R.board((HALL_W + .1, MAIN_Y - .57, front(MAIN_Y - .55) - .06), (EAST + .55, MAIN_Y - .57, front(MAIN_Y - .55) - .06), .2)
    R.board((WEST - .5, by - .02, front(by) - .06), (xb, by - .02, front(by) - .06), .2)
    R.board((EAST + .55, REAR_Y + .57, rear(REAR_Y + .55) - .06), (WEST - .5, REAR_Y + .57, rear(REAR_Y + .55) - .06), .2, out=Y)
    z = lean(NORTH + .45) - .06
    R.board((EAST + .35, NORTH + .47, z), (WEST, NORTH + .47, z), .2, out=Y)
    R.board((EAST + .37, NORTH + .45, z), (EAST + .37, REAR_Y, lean(REAR_Y) - .06), .2, out=X)
    for yy, zz in ((MAIN_Y - .55, front(MAIN_Y - .55)), (REAR_Y + .55, rear(REAR_Y + .55))):          # 右の妻の破風
        R.board((EAST + .57, yy, zz - .1), (EAST + .57, r0, RIDGE - .1), .28, out=X)
        s = 1 if yy > r0 else -1
        k = [(EAST, yy, zz - .12), (EAST + .55, yy, zz - .12), (EAST + .55, r0, RIDGE - .12), (EAST, r0, RIDGE - .12)]
        rf.add(k if s > 0 else k[::-1], [(0, 1, 2, 3)], M["trim"], (.8, .75, .95))
    for xa, xb_, yy, ye in ((HALL_W, EAST + .55, MAIN_Y, MAIN_Y - .55), (WEST - .5, x0, WEST_Y, by)):  # 軒裏
        z = front(ye) - .10
        rf.add([(xa, yy, z), (xb_, yy, z), (xb_, ye, z), (xa, ye, z)], [(0, 1, 2, 3)], M["trim"], (.85, .8, 1.0))
    for xa, xb_, yy, ye, z in ((WEST, EAST + .55, REAR_Y, REAR_Y + .55, rear(REAR_Y + .55) - .10), (WEST, EAST + .35, NORTH, NORTH + .45, lean(NORTH + .45) - .10)):
        rf.add([(xa, ye, z), (xb_, ye, z), (xb_, yy, z), (xa, yy, z)], [(0, 1, 2, 3)], M["trim"], (.85, .8, 1.0))
    # 屋根窓3つ
    for xc in (4.90, 7.10, 12.15):
        yf = MAIN_Y + .65
        zf = front(yf) + .06
        d = F((xc - .82, yf, zf - .45), X)
        w.box((xc - .82, yf, zf - .5), (xc + .82, yf + 1.9, zf + .85), M[P], 1.0)
        d.window(.36, 1.28, .52, 1.12, 4, 2, .09, .028, "frame_light")
        for xx in (.0, 1.42):
            d.rect(xx, xx + .22, .0, 1.32, 0, .05, "frame_light", 1.5, .01)
        z1 = zf + .88
        R.slope((xc - 1.06, yf - .16, z1), (xc + 1.06, yf - .16, z1), (xc + 1.06, yf + 2.2, z1 + .5), (xc - 1.06, yf + 2.2, z1 + .5), row=.2)
        R.board((xc - 1.06, yf - .18, z1 - .07), (xc + 1.06, yf - .18, z1 - .07), .17)
        for s in (-1, 1):
            R.board((xc + s * 1.06, yf - .16, z1 - .07), (xc + s * 1.06, yf + 2.15, z1 + .42), .15, out=(s, 0, 0))

    # ================ 主屋の右・奥の壁 ================
    m2 = F((LIV[0], MAIN_Y, 0), X)
    pw = [(11.40, 12.90, 4.86, 7.10), (9.90, 10.90, 5.86, 7.10)]       # 寝室の前のポーチの窓
    front_wall = W((0, MAIN_Y, 0), X)
    front_wall.fill(LIV[0], EAST, 4.0, front(MAIN_Y), P, pw)
    L = EAST - LIV[0]
    for x in (.1, 7.70, L - .1):
        m2.wood(x, 4.1, x, front(MAIN_Y) - .12, .17)
    g_ = F((0, MAIN_Y, 0), X, True)
    for (xa, xb_, z0, z1), n_ in zip(pw, (3, 2)):
        front_wall.reveal(xa, xb_, z0, z1, T, "frame")
        g_.window(xa, xb_, z0, z1, n_, 3, .1, .035, "frame", True)
    clear = lambda x, z: not any(a_ - LIV[0] - .2 < x < b_ - LIV[0] + .2 and c_ - 4.2 - .25 < z for a_, b_, c_, _ in pw)
    creeper(v, M, (LIV[0], MAIN_Y, 4.2), X, 9.8, 3.4, [(.4, 0, 3), (1.2, 0, 3.4), (2.2, .4, 2.4), (5.2, 2.0, 1.4), (9.75, 0, 3.0)], 9, mask=clear)
    # ---- 寝室の前のポーチ：ガラス屋根から光を入れ、窓ごしに前庭が見える ----
    xa, xb_, ya = *PORCH2, MAIN_Y + T
    zp = 4.12                                              # 床（下のリビングの天井より上）
    W((0, ya, 0), XM).fill(-xb_, -xa, zp, front(ya) - .05, I["plaster"], [(-b_, -a_, c_, d_) for a_, b_, c_, d_ in pw])
    bw = (10.726, 11.765, FB + .62, FB + 2.70)             # 寝室の窓（upstairs.bedroom と同じ位置）
    b = W((0, BED_Y, 0), X)
    b.fill(xa, xb_, zp, front(BED_Y) - .05, I["plaster"], [bw])
    opening(b, F((0, BED_Y, 0), X), *bw, .19)
    for x, s in ((xa, 1), (xb_, -1)):
        w.poly([(x, ya, zp), (x, BED_Y, zp), (x, BED_Y, front(BED_Y) - .05), (x, ya, front(ya) - .05)][::s], I["plaster"])
    n_ = 24
    for k in range(n_):                                    # 床板
        yy = ya + (BED_Y - ya) * k / n_
        w.box((xa, yy + .003, zp - .04), (xb_, yy + (BED_Y - ya) / n_ - .003, zp), M["timber"], w.jitter(.14, .05))
    w.poly([(EAST, MAIN_Y, 3.56), (EAST, NORTH, 3.56), (EAST, NORTH, lean(NORTH)), (EAST, REAR_Y, lean(REAR_Y)),
            (EAST, REAR_Y, rear(REAR_Y)), (EAST, RIDGE_Y, RIDGE - .1), (EAST, MAIN_Y, front(MAIN_Y))], M[P])
    ew = W((EAST, 0, 0), Y)                                # サンルームより奥の1階：台所の窓と勝手口
    ke, kd = kitchen.WIN_E, (*kitchen.BACK_DOOR, 0, hall.DOOR_H)
    ew.fill(SUN_ROOM[-1][1], NORTH, BASE, 3.56, P, [ke, kd])
    ef = F((EAST, 0, 0), Y)
    opening(ew, ef, *ke, .15)
    opening(ew, ef, *kd, .15, sill=False)
    a = F((EAST, 0, 0), Y)
    for y, z0, z1 in ((3.3, 7.6, front(3.3)), (13.24, 0, rear(13.24)), (REAR_Y - .1, 7.9, rear(REAR_Y)), (NORTH - .1, 0, lean(NORTH))):
        a.wood(y, z0, y, z1 - .15, .18)
    for y in (RIDGE_Y - 1.5, RIDGE_Y, RIDGE_Y + 1.5):
        a.wood(y, 10.6, y, min(front(y), rear(y)) - .25, .16)
    a.wood(6.6, 10.6, REAR_Y, 10.6, .2)
    a.wood(12.3, 6.3, NORTH, 6.3, .2)
    a.window(RIDGE_Y - .55, RIDGE_Y + .55, 11.0, 12.4, 3, 3, .11, .03, "frame_light", True)
    # 奥の壁：廊下の棟（2階は廊下の窓）と、その屋根の上に見える主屋の壁（左の3つは3階ホールの窓）
    k = W((0, NORTH, 0), XM)
    kf = F((0, NORTH, 0), XM)
    cw = [(-c_ - .875, -c_ + .875, F2 + 1.02, F2 + 3.15) for c_ in upstairs.WINDOWS]
    kn = (-kitchen.WIN_N[1], -kitchen.WIN_N[0], *kitchen.WIN_N[2:])       # 台所の窓
    k.fill(-EAST, -LEFT[0], BASE, 7.38, P, cw + [kn])
    opening(k, kf, *kn, .15)
    k.fill(-WEST, -LEFT[0], 7.38, 10.5, P)
    for h in cw:
        opening(k, kf, *h, .15)
        if h[1] < kn[0] or h[0] > kn[1]:                   # 台所のほかは、映り込みだけの窓
            kf.window(h[0] + .12, h[1] - .12, 1.0, 3.3, 2, 3, .11, .045, "frame", True)
    for x in [-EAST + .1] + [(p_[1] + q_[0]) / 2 for p_, q_ in zip(cw, cw[1:])] + [-LEFT[0] - .1]:
        kf.wood(x, 0, x, 7.20 if x < -WEST else 10.45, .18)
    for x0, z in ((-EAST, 4.3), (-EAST, 7.08), (-WEST, 10.3)):
        kf.wood(x0, z, -LEFT[0], z, .22, .06)
    for x in (14.75, 17.35):
        kf.window(x, x + 1.35, 7.75, 9.45, 2, 3, .11, .045, "frame", True)
    u, uf = W((0, REAR_Y, 0), XM), F((0, REAR_Y, 0), XM)
    nw = [(-c_ - .62, -c_ + .62, F3 + 1.50, F3 + 2.80) for c_ in upstairs.NORTH_WINDOWS]
    u.fill(-EAST, -WEST, 7.60, rear(REAR_Y), P, nw)
    for h in nw:
        opening(u, uf, *h, .19)
    for x in (-11.8, -8.6, -5.4, -1.6, 10.9):
        uf.window(x - .55, x + .55, 8.05, 9.65, 2, 3, .1, .04, "frame", True)
    for x in (-EAST + .1, -10.2, -7.0, -3.5, .3, 3.0, 9.05, 12.4, -WEST - .1):
        uf.wood(x, 7.75, x, rear(REAR_Y) - .12, .17)
    uf.wood(-EAST, 10.45, -WEST, 10.45, .2)
    kf.rect(-EAST, -LEFT[0], BASE, .12, 0, .06, "coping", .85)          # 足元の石
    F((LEFT[0], NORTH, 0), YM).rect(0, NORTH - LEFT[2], BASE, .12, 0, .06, "coping", .85)
    for a_, b_, z in ((12.0, kd[0] - .10, .12), (kd[0] - .10, kd[1] + .10, -.03), (kd[1] + .10, NORTH, .12)):
        ef.rect(a_, b_, BASE, z, 0, .06, "coping", .85)
    kitchen_steps(w, M)
    creeper(v, M, (EAST, NORTH, 0), XM, 6.0, 6.9, [(.6, 0, 5), (1.7, 0, 6), (3.4, 0, 4)], 3, mask=lambda x, z: not (2.1 < x < 4.4 and z > 4.3) and not (1.7 < x < 4.8 and .8 < z < 3.0))

    # ================ リビングの低い切妻 ================
    x0, x1, y0 = LIV
    s = W((0, y0, 0), X)
    sf = F((x0, y0, 0), X)
    lw = [(living.EX + a_, living.EX + b_, .52, 2.74) for a_, b_ in ((.61, 2.21), (2.95, 4.55), (5.29, 6.89))]
    s.fill(HALL_W - .05, x1, BASE, LT, P, lw)
    s.poly([(x0, LT), (x1, LT), (LC, LAP - .1)], P)
    f0 = F((0, y0, 0), X)
    for h in lw:
        opening(s, f0, *h, .21, "frame_light", .12)
        xm = (h[0] + h[1]) / 2
        f0.rect(h[0] - .12, h[1] + .12, .04, .40, 0, .05, "frame_light", .95, .01)         # 窓の下の腰板
        f0.rect(xm - .03, xm + .03, h[2], h[3], -.12, .02, "frame_light", .9, .008)
    L = x1 - x0
    for x in [.16] + [(p_[1] + q_[0]) / 2 - x0 for p_, q_ in zip(lw, lw[1:])] + [L - .16]:
        sf.rect(x - .10, x + .10, 0, 3.2, 0, .16, "frame_light", 1.3, .015)
    sf.rect(.05, L + .05, 3.05, 3.26, 0, .17, "timber", .9, .012)
    zs = lambda x: LAP - .3 - abs(x - LW) * LS
    sf.wood(.4, 4.02, L - .4, 4.02, .16)
    sf.wood(2.0, 5.42, L - 2.0, 5.42, .14)
    for x in (LW - 1.4, LW, LW + 1.4):
        sf.wood(x, 4.02, x, zs(x), .15)
    sf.window(LW - 1.12, LW - .32, 4.3, 5.2, 3, 4, .11, .026, "frame_light")
    sf.window(LW + .32, LW + 1.12, 4.3, 5.2, 3, 4, .11, .026, "frame_light")
    creeper(v, M, (x0, y0, 3.3), X, L, 3.4,
            [(2.0, 0, 1.4), (3.2, .1, 1.4), (4.6, 0, 1.8), (5.6, 0, 2.8), (6.2, 0, 2.4), (7.0, 0, 1.6), (6.0, .4, 2.2), (5.0, .2, 2.0), (2.4, .8, 1.6), (1.2, 0, 1.0), (7.6, 0, 1.0)],
            9, mask=lambda x, z: z < 3.3 - abs(x - LW) * LS)
    e = LW + .6
    for sg in (-1, 1):
        p = Pitch(rf, M, -sg * LS, 0, LAP + sg * LS * LC, (LC + sg * e, 0))
        xe = LC + sg * e if sg > 0 else HALL_W - .02          # 左はホールの壁で止める
        ze = LAP - LS * abs(xe - LC)
        p.slates([(LC, y0 - .62), (xe, y0 - .62), (xe, MAIN_Y + .05), (LC, MAIN_Y + .05)])
        q = [(xe, y0 - .62, ze - .12), (LC, y0 - .62, LAP - .12), (LC, y0, LAP - .12), (xe, y0, ze - .12)]
        rf.add(q if sg > 0 else q[::-1], [(0, 1, 2, 3)], M["trim"], (.75, .72, .85))
        R.board((xe, y0 - .64, ze - .09), (LC, y0 - .64, LAP - .09), .27)
        if sg > 0:
            R.board((xe, y0 - .62, ze - .08), (xe, MAIN_Y, ze - .08), .16, out=X)
    R.cap((LC, y0 - .62, LAP), (LC, MAIN_Y, LAP))

    # ================ 右の2階（サンルームの上） ================
    zz = lambda z: 3.70 + (z - 2.6) * 1.2
    up = [(EAST + .05, 4.35), (16.90, 4.35), (19.15, 6.60), (19.15, 11.85), (EAST + .05, 11.85)]
    zt = zz(5.6)
    for i, (p_, q_) in enumerate(zip(up[:-1], up[1:])):
        L = math.dist(p_, q_)
        u = ((q_[0] - p_[0]) / L, (q_[1] - p_[1]) / L, 0)
        z0 = 3.6 if i < 3 else BASE
        w.poly([(*p_, z0), (*q_, z0), (*q_, zt), (*p_, zt)], M["timber" if i in (1, 2) else P], .75 if i else .9)
        a = F((*p_, 0), u)
        if i == 0:
            a.window(1.35, 3.1, zz(3.75), zz(5.1), 2, 1, .12, .1, "frame", curtain=True, meet=.68)
            a.rect(1.35, 3.1, zz(4.2), zz(4.26), 0, .05, "frame")
            a.wood(.95, 3.7, .95, zt, .16)
        elif i == 1:
            a.window(.5, 2.72, zz(3.72), zz(5.0), 6, 4, .1, .028, "frame", curtain=True)
            a.rect(1.55, 1.67, zz(3.7), zz(5.0), 0, .08, "frame", .95, .01)
            a.window(.5, 2.72, zz(5.14), zz(5.38), 2, 1, .07, .08, "frame")
            for x in (.12, L - .12):
                a.rect(x - .16, x + .16, 3.7, zt, 0, .05, "timber", .8)
        elif i == 2:
            a.window(.6, 1.7, zz(3.8), zz(5.2), 2, 2, .1, .06, "frame")
            a.window(2.6, 4.2, zz(3.8), zz(5.2), 3, 2, .1, .05, "frame")
        else:
            a.window(1.6, 3.0, zz(3.8), zz(5.2), 2, 2, .1, .06, "frame")
        if i < 3:
            creeper(v, M, (*p_, 4.0), u, .45, 3.0, [(.1, 0, 3.0), (.25, 0, 2.6)], 14)
            creeper(v, M, (*p_, zz(5.15)), u, L, .6, [(x, .2, .7) for x in np.arange(.2, L, .6)], 10)
    o = .45                                                # サンルームのスカート屋根
    za = 3.62
    S = SUN_ROOM
    lo = [(S[0][0] + .15, S[0][1] - o), (S[1][0] + o * .41, S[1][1] - o), (S[2][0] + o, S[2][1] - o * .41), (S[2][0] + o, 11.5)]
    hi = [(S[0][0] + .15, 4.40), (16.90, 4.40), (19.10, 6.60), (19.10, 11.5)]
    xc, k = EAST + .05, 12 / 18                            # 主屋の正面の壁に当たる所（x < xc）は、壁で止める
    R.slope((*lo[0], za), (xc, lo[0][1], za), *[(x, lo[0][1] + (hi[0][1] - lo[0][1]) * k, za + (4.95 - za) * k) for x in (xc, lo[0][0])], row=.2, wid=.24)
    for i in range(3):
        a_, b_ = ((xc, lo[0][1]), (xc, hi[0][1])) if i == 0 else (lo[i], hi[i])
        R.slope((*a_, za), (*lo[i + 1], za), (*hi[i + 1], 4.95), (*b_, 4.95), row=.2, wid=.24)
        n_ = unit(np.cross(np.subtract((*lo[i + 1], 0), (*lo[i], 0)), (0, 0, 1)))
        R.board((*lo[i], za - .08), (*lo[i + 1], za - .08), .2, .08, out=n_)
        rf.add([(*lo[i], za - .16), (*S[i], za - .16), (*S[i + 1], za - .16), (*lo[i + 1], za - .16)], [(0, 1, 2, 3)], M["trim"], (.6, .55, .65))
    for i in (1, 2):
        R.cap((*lo[i], za + .03), (*hi[i], 4.98), w=.24)
    # 片流れの屋根と、正面の三角の壁
    x_ = EAST
    A0, P0, F0 = (x_, 5.65, 10.0), (18.75, 3.93, zt + .14), (x_, 3.93, zt + .14)
    B0, R0, P1 = (x_, 12.25, 10.0), (19.60, 12.25, zt - .06), (19.60, 4.85, zt)
    w.poly([F0, (18.60, 3.97, zt + .14), A0], M[P], .62)
    w.poly([(19.15, 11.85, zt - .05), (x_, 11.85, zt - .05), (x_, 11.85, 9.9)], M[P], .8)
    R.slope(P1, R0, B0, A0)
    R.slope(P0, P1, A0, A0, row=.3)
    R.board((x_, 3.89, zt + .10), P0, .2)
    R.board(P0, P1, .2, out=(.7, -.7, 0))
    R.board((19.64, 4.85, zt - .05), (19.64, 12.25, zt - .1), .2, out=X)
    R.board(A0, (18.75, 3.91, zt + .22), .2, .1, out=(0, -1, .3))
    rf.add([(x_, 3.93, zt), (x_, 5.15, zt), (19.60, 12.25, zt - .1), (19.60, 4.85, zt - .1), (18.75, 3.93, zt)], [(0, 1, 2, 3, 4)], M["trim"], (.55, .5, .62))
    creeper(v, M, (x_, 3.95, zt + .2), X, 3.6, 2.2, [(.5, 0, 2.6), (1.2, 0, 2.4), (2.0, 0, 2.0), (2.7, 0, 1.5)], 7, mask=lambda x, z: z < 2.3 * (1 - x / 4.2))

    # ================ 左の棟 ================
    x0, x1, y0 = LEFT
    lc, lw_ = (x0 + x1) / 2, (x1 - x0) / 2
    top = 10.35
    w.poly([(x0, y0, BASE), (x1, y0, BASE), (x1, y0, top), (x0, y0, top)], M[P], .85)
    w.poly([(x1, y0, BASE), (x1, WEST_Y, BASE), (x1, WEST_Y, top), (x1, y0, top)], M[P], .85)
    w.poly([(x1, REAR_Y, 7.3), (x1, NORTH, 7.3), (x1, NORTH, top), (x1, REAR_Y, top)], M[P], .85)     # 廊下の棟の屋根より上
    w.poly([(x0, NORTH, BASE), (x0, y0, BASE), (x0, y0, top), (x0, NORTH, top)], M[P], .85)
    ap = top + lw_ * 1.25 + .1
    for y, s in ((y0, 1), (NORTH, -1)):
        q = [(x0, y, top - .1), (x1, y, top - .1), (lc, y, ap - .15)]
        w.poly(q[::s], M[P], .85)
    kl = (ap - top) / lw_
    for s in (-1, 1):
        p = Pitch(rf, M, -s * kl, 0, ap + s * kl * lc, (lc + s * (lw_ + .5), 0))
        e, ze = lc + s * (lw_ + .5), ap - kl * (lw_ + .5)
        if s > 0:                                          # 主屋の中では軒を出さない
            p.slates([(lc, y0 - .5), (e, y0 - .5), (e, WEST_Y), (lc, WEST_Y)])
            p.slates([(lc, WEST_Y), (x1, WEST_Y), (x1, REAR_Y), (lc, REAR_Y)])
            p.slates([(lc, REAR_Y), (e, REAR_Y), (e, NORTH + .5), (lc, NORTH + .5)])
            R.board((e, REAR_Y, ze - .08), (e, NORTH + .5, ze - .08), .16, out=X)
        else:
            p.slates([(lc, y0 - .5), (e, y0 - .5), (e, NORTH + .5), (lc, NORTH + .5)])
        q = [(e, y0 - .5, ze - .12), (lc, y0 - .5, ap - .12), (lc, y0, ap - .12), (e, y0, ze - .12)]
        rf.add(q if s > 0 else q[::-1], [(0, 1, 2, 3)], M["trim"], (.75, .72, .85))
        R.board((e, y0 - .52, ze - .09), (lc, y0 - .52, ap - .09), .28)
        R.board((e, y0 - .5, ze - .08), (e, WEST_Y if s > 0 else NORTH + .5, ze - .08), .16, out=(s, 0, 0))
    R.cap((lc, y0 - .5, ap), (lc, NORTH + .5, ap))
    R.board((x0 - .5, NORTH + .52, top - .715), (lc, NORTH + .52, ap - .09), .28, out=Y)
    R.board((x1 + .5, NORTH + .52, top - .715), (lc, NORTH + .52, ap - .09), .28, out=Y)
    a = F((x0, y0, 0), X)
    a.wood(0, 10.25, 2 * lw_, 10.25, .2)
    a.wood(0, 6.35, 2 * lw_, 6.35, .2)
    a.wood(lw_, 10.2, lw_, ap - .5, .16)
    for x in (.85, 3.05):
        for z0, z1 in ((1.1, 3.3), (7.3, 9.3)):
            a.window(x, x + 1.15, z0, z1, 2, 3, .1, .04)
    b = F((x0, NORTH, 0), YM)
    for y in (2.2, 5.4, 8.6):
        b.window(y, y + 1.3, 1.1, 3.3, 2, 3, .1, .04)
        b.window(y, y + 1.3, 7.3, 9.3, 2, 3, .1, .04)
    b.wood(0, 6.35, NORTH - y0, 6.35, .2)
    creeper(v, M, (x0, y0, 0), X, 2 * lw_, 11, [(.6, 0, 5), (2.4, 0, 6), (4.5, 0, 5)], 3, mask=lambda x, z: z < 10 + max(0, 3.0 - abs(x - lw_) * 1.25))

    # ================ 塔 ================
    x0, x1, y0, y1, zt = -5.75, -2.15, 8.15, 11.65, 16.35
    w.box((x0, y0, CT), (x1, y1, zt), M[P], .95)
    for o_, u, L in (((x0, y0, 0), X, x1 - x0), ((x1, y0, 0), Y, y1 - y0), ((x1, y1, 0), XM, x1 - x0), ((x0, y1, 0), YM, y1 - y0)):
        a = F(o_, u)
        for x in (.11, L - .11):
            a.wood(x, 11, x, zt, .24, .07)
        a.wood(0, zt - .16, L, zt - .16, .3, .08)
        a.wood(0, zt - 2.4, L, zt - 2.4, .18, .06)
        for x in (L * .24, L * .78):
            a.wood(x, zt - 2.45, x, zt - .2, .13)
        a.window(L * .24 + .16, L * .78 - .16, zt - 2.15, zt - .5, 1, 1, .1, .05, "frame", meet=.52, tint=1.15)
    tc = ((x0 + x1) / 2, (y0 + y1) / 2)
    o = .85
    C = [(x0 - o, y0 - o), (x1 + o, y0 - o), (x1 + o, y1 + o), (x0 - o, y1 + o)]
    ez, ap = zt - .1, (*tc, zt + 3.4)
    for i in range(4):
        p_, q_ = C[i], C[(i + 1) % 4]
        R.slope((*p_, ez), (*q_, ez), ap, ap)
        R.cap((*p_, ez), ap, w=.13)
        n_ = unit(np.cross(np.subtract((*q_, 0), (*p_, 0)), (0, 0, 1)))
        R.board((*p_, ez - .07), (*q_, ez - .07), .17, .08, out=n_)
        rf.add([(*p_, ez - .13), (*tc, ez - .02), (*q_, ez - .13)], [(0, 1, 2)], M["trim"], (.8, .75, .95))
    rf.lathe([(.09, zt + 3.35), (.05, zt + 3.5), (.02, zt + 3.65)], M["trim"], (*tc, 0), 8, .6)

    # ================ 玄関の箱と列柱の廊 ================
    q = W((0, PORCH_Y, 0), X)
    dw, dh = 1.32, 3.40
    q.fill(-PORCH_X, PORCH_X, BASE, 3.62, P, [(-dw, dw, 0, dh)])
    q.reveal(-dw, dw, 0, dh, .23, "frame_light", bottom=False)
    W((-PORCH_X, 0, 0), YM).fill(T, -PORCH_Y, BASE, 3.62, P)
    W((PORCH_X, 0, 0), Y).fill(PORCH_Y, -T, BASE, 3.62, P)
    q.fill(-dw, dw, 0, dh, "timber", [(-1.125, 1.125, 0, 2.20), (-.91, .91, 2.38, 3.29)], d=-.225)
    q.reveal(-1.125, 1.125, 0, 2.20, .12, "timber", d=-.225, bottom=False)
    arc = np.linspace(0, math.pi, 33)                      # 扇窓の丸い縁取り
    ex = lambda t: (-math.cos(t) * .87, 2.38 + math.sin(t) * .87)
    sq = lambda t: (-.93 if t < math.pi / 4 else .93 if t > 3 * math.pi / 4 else -math.cos(t) / math.sin(t) * .93, 2.38 + .93 * min(1, math.sin(t) / max(abs(math.cos(t)), 1e-6)))
    w.add([(x, PORCH_Y + .215, z) for t in arc for x, z in (ex(t), sq(t))], [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(32)], M["timber"])
    qf = F((0, PORCH_Y, 0), X)
    for a_, b_ in ((-dw - .24, -dw), (dw, dw + .24)):
        qf.rect(a_, b_, 0, 3.40, 0, .12, "frame_light", 1.15, .015)
    qf.rect(-dw - .30, dw + .30, 3.40, 3.62, 0, .15, "frame_light", 1.1, .015)
    w.box((-dw, PORCH_Y - .02, -.30), (dw, hall.FRONT + .02, -.002), M["coping"], .9)            # 敷居の石
    for s_ in (-1, 1):                                     # 玄関の箱の脇の石の台（ホールの床の端が外に出る所を覆う）
        xa, xb_ = sorted((s_ * (PORCH_X - .02), s_ * HALL_W))
        w.box((xa, hall.SCREEN - .25, -.30), (xb_, HALL_Y, .10), M["coping"], .9, bevel=.02)
    sx0, sx1, sy = -10.40, PORCH_X + .35, PORCH_Y - .40
    for z0, z1, o_, t_ in ((3.62, 3.74, 0, .95), (3.74, 3.84, .08, .8)):
        w.box((sx0 - o_, sy - o_, z0), (sx1 + o_, HALL_Y - .01, z1), M["frame_light"], t_, bevel=.02)
        w.box((sx0 - o_, HALL_Y - .01, z0), (-HALL_W - .01, LAND[2] - .01, z1), M["frame_light"], t_, bevel=.02)
    w.box((sx0 + .1, sy + .12, 3.28), (-PORCH_X, sy + .42, 3.62), M["frame_light"], .85, bevel=.02)
    w.box((sx0 + .1, sy + .12, 3.28), (sx0 + .4, LAND[2], 3.62), M["frame_light"], .85, bevel=.02)
    for a_, b_, c_, d_ in ((sx0 - .1, -PORCH_X, sy - .1, HALL_Y), (sx0 - .1, -HALL_W, HALL_Y, LAND[2])):       # 廊の石の床
        nx, ny = round((b_ - a_) / .8), round((d_ - c_) / .8)
        for i in range(nx):
            for j in range(ny):
                xa, ya = a_ + (b_ - a_) * i / nx, c_ + (d_ - c_) * j / ny
                w.box((xa + .006, ya + .006, -.30), (xa + (b_ - a_) / nx - .006, ya + (d_ - c_) / ny - .006, .0), M["court_pave"], w.jitter(.14, .05), bevel=.008)
    prof = [(.24, 0), (.24, .18), (.18, .22), (.165, 2.95), (.21, 3.05), (.24, 3.14), (.24, 3.28)]
    for x in (sx0 + .25, sx0 + 2.7, sx0 + 5.1, -PORCH_X - .30):
        w.lathe(prof, M["frame_light"], (x, sy + .27, 0), square=True, tint=.95)
    for y in (-2.6, .6):
        w.lathe(prof, M["frame_light"], (sx0 + .25, y, 0), square=True, tint=.95)
    creeper(v, M, (-PORCH_X, PORCH_Y, 2.0), X, 1.0, 1.6, [(.3, 0, 2.0), (.6, 0, 1.6)], 14)
    creeper(v, M, (PORCH_X, PORCH_Y, 0), Y, 5.0, 3.6, [(.4, 0, 4.0), (1.4, 0, 3.4), (3.0, 0, 3.4), (4.2, 0, 3.0)], 12)

    # ================ 煙突 ================
    ch = Mesh(seed=504)
    chimney(ch, M, -8.75, -6.55, 2.50, LAND[2] + .04, COURT, 16.6)
    chimney(ch, M, 5.62, 7.18, 8.05, 9.35, 10.2, 15.3, cap=.40, course=.19, length=.38)        # リビングの暖炉の真上
    creeper(v, M, (-8.75, 2.48, 3.9), X, 2.2, 11, [(1.6, 0, 6), (2.0, 3, 4)], 5)
    creeper(v, M, (-6.53, 2.50, 3.9), Y, 1.4, 11, [(.3, 0, 6), (1.0, 0, 4)], 6)

    for m, name in ((w, "Walls"), (f, "Windows_Timber"), (rf, "Roof"), (ch, "Chimneys"), (v, "Ivy")):
        m.to_object("House_" + name, coll)


def kitchen_steps(m, M):
    """勝手口の外の石の踏み台と、裏庭へ下りる石段。手前はテラスの奥の端につながる"""
    x0, x1, y0, y1 = EAST + .01, EAST + 1.45, 12.30, kitchen.BACK_DOOR[1] + .35
    m.box((x0, y0, BASE), (x1, y1, -.14), M["rubble"], .8)
    nx, ny = 2, 4
    for i in range(nx):                                    # 敷石
        for j in range(ny):
            a, b = x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny
            m.box((a + .004, b + .004, -.16), (a + (x1 - x0) / nx - .004 + (.04 if i == nx - 1 else 0), b + (y1 - y0) / ny - .004 + (.04 if j == ny - 1 else 0), -.012), M["coping"], m.jitter(.12, .04), bevel=.014)
    n, t = 6, .30
    ya = 13.05                                             # 石段は、テラスの石積みをよけて奥の側だけ
    h = -COURT / (n + 1)
    for k in range(n):
        z = -.012 - h * (k + 1)
        for a, b in ((ya, (ya + y1) / 2), ((ya + y1) / 2, y1)):
            m.box((x1 + k * t - .02, a + .003, BASE), (x1 + (k + 1) * t + .03, b - .003, z), M["coping"], m.jitter(.14, .04), bevel=.016)


# ------------------------------------------------------------------ サンルーム
def sun_room(M, I, coll, pane):
    """リビングのガラス扉の先。外は格子のガラス戸、床は石"""
    m = Mesh(seed=510)
    G = {**M, "glass": pane}
    S = SUN_ROOM
    H = 3.50
    for i, (p, q) in enumerate(zip(S[:-1], S[1:])):
        L = math.dist(p, q)
        u = ((q[0] - p[0]) / L, (q[1] - p[1]) / L, 0)
        nb = (3, 1, 4)[i]
        bay = [(.28 + j * (L - .3) / nb, (j + 1) * (L - .3) / nb) for j in range(nb)]
        a = Wall(m, M, (*p, 0), u)
        a.fill(0, L, 0, H + .12, "timber", [(x0, x1, .0, 3.08) for x0, x1 in bay], tint=.6)
        a.fill(0, L, BASE, 0, "coping", tint=.7)
        c = Face(m, G, (*p, 0), u)
        for x0, x1 in bay:
            c.french(x0, x1, 0, 2.35, 3.03, 2, 3, 5, 1.0, 2)
            c.rect((x0 + x1) / 2 - .035, (x0 + x1) / 2 + .035, 0, 2.36, -.035, .004, "timber", .8, .006)       # 2枚の扉の合わせ目をふさぐ木
        for x in (.1, L - .1):
            c.rect(x - .13, x + .13, 0, H + .1, 0, .05, "timber", .8, .01)
    xw, yn = S[0][0], S[-1][1]
    w = Wall(m, M, (xw, 0, 0), Y)
    door = (living.EY - .51, living.EY + .91, 0, 2.50)
    w.fill(S[0][1] - .3, S[0][1], BASE, 4.05, "plaster")
    w.fill(S[0][1], BED_Y, BASE, 4.05, I["plaster"], [door])
    w.fill(BED_Y, yn, BASE, 3.66, I["plaster"], [door])       # この上は寝室の床
    w.reveal(*door, .27, "frame_light", bottom=False)
    c = Face(m, M, (xw, 0, 0), Y)
    for a, b, z0, z1 in ((door[0] - .12, door[0], 0, 2.62), (door[1], door[1] + .12, 0, 2.62), (door[0], door[1], 2.50, 2.62)):
        c.rect(a, b, z0, z1, 0, .05, "frame_light", 1.0, .01)
    m.box((xw - .30, door[0], -.02), (xw + .01, door[1], .006), M["coping"])
    Wall(m, M, (0, yn, 0), XM).fill(-S[-1][0], -xw, 0, H + .1, I["plaster"])                 # 北の壁（内と外）
    Wall(m, M, (0, yn + .06, 0), XM).fill(-S[-1][0], -xw, BASE, H + .1, "plaster")
    floor = [(x, y) for x, y in S] + [(xw, yn)]
    m.poly([(x, y, H) for x, y in floor[::-1]], I["plaster"], .95)
    for k in range(1, 8):                                  # 天井の梁
        y = 1.45 + k * 1.2
        m.box((xw, y - .06, H - .16), (min(20.1, 17.9 + max(0, y - 1.45)), y + .06, H), M["timber"], .9)
    m.poly([(x, y, -.004) for x, y in floor], M["dark"])
    r = m.rng                                              # 石の床
    s = .62
    for i in range(int(8 / s) + 1):
        for j in range(int(9.6 / s) + 1):
            poly = [(xw + i * s + .004, 1.45 + j * s + .004), (xw + (i + 1) * s - .004, 1.45 + j * s + .004),
                    (xw + (i + 1) * s - .004, 1.45 + (j + 1) * s - .004), (xw + i * s + .004, 1.45 + (j + 1) * s - .004)]
            poly = cut(cut(cut(poly, 1, 0, 20.08), 0, 1, yn), 1, -1, 17.9 - 1.45) if poly else []
            if poly:
                m.poly([(x, y, 0) for x, y in poly], M["court_pave"], m.jitter(.16, .05))
    m.to_object("SunRoom_Walls", coll)

    m = Mesh(seed=511)
    for x, y, a in ((15.0, 5.6, 20), (15.4, 8.3, -25)):
        fu.place(m, x, y, a)
        fu.porch_chair(m, I)
    fu.place(m, 16.6, 6.9, 0)
    fu.round_table(m, I)
    for x, y in ((13.0, 2.4), (18.9, 10.2), (13.0, 10.2)):
        fu.place(m, x, y, 0)
        fu.plant_stand(m, I, 1.0)
    m.world()
    ob = m.to_object("SunRoom_Furniture", coll)
    grain_uv(ob.data)
    worn_edges(ob.data)


# ------------------------------------------------------------------ 開け閉めできる扉
OPENINGS = {"front": 0, "living": .20, "living_in": 0, "bedroom": .15, "bedroom_in": 0, "living_kitchen": .20, "kitchen_in": 0, "kitchen_back": 0}


def _leaf(name, coll, hinge, m, angle):
    """蝶番の位置を原点にした扉。Z 回転で開け閉めする（0 で閉まる）"""
    ob = m.to_object(name, coll, location=hinge)
    ob.rotation_euler = (0, 0, math.radians(angle))
    ob.lock_location = (True, True, True)
    ob.lock_rotation = (True, True, False)
    ob["open_angle"] = float(angle)
    grain_uv(ob.data)
    worn_edges(ob.data)
    return ob


def doors(I, coll, pane):
    """玄関（両開き）・リビング・寝室・台所と勝手口の扉"""
    D = "wood_dark"
    y = hall.FRONT - .05
    for s in (-1, 1):                                      # s=-1/1 は hall.front の壁の座標（x=-X）の左右
        m = Mesh(seed=520 + s)
        hinge = np.array([-s * 1.125, y, 0])
        w = Wall(m, I, np.array([0, hall.FRONT, 0]) - hinge, XM)
        hall.front_leaf(w, s)
        out = Wall(m, I, np.array([0, y - .065, 0]) - hinge, X)      # 外の面
        a, b = sorted((-s * .006, -s * 1.125))
        gx = sorted((-s * .20, -s * 1.035))
        pn = (*sorted((-s * .17, -s * 1.0)), .23, .86)
        out.fill(a, b, 0, 2.20, D, [(*gx, 1.13, 2.06), pn])
        out.panel(*pn, D, 0, .02, .035)
        out.loops(gx[0] - .035, gx[1] + .035, 1.095, 2.095, [(0, 0), (.004, .02), (.020, .02), (.035, -.01)], D)
        out.knob(-s * .075, .98, 0)
        for x0, x1, z0, z1 in ((a, a + .004, 0, 2.2), (b - .004, b, 0, 2.2), (a, b, 0, .004), (a, b, 2.196, 2.2)):   # 小口
            out.rect(x0, x1, z0, z1, -.065, 0, D)
        _leaf("Door_Front_%s" % ("L" if s > 0 else "R"), coll, hinge, m, 82 if s > 0 else -82)

    def panel_leaf(name, hinge, along, width, height, mats, rows, angle, th=.045):
        """鏡板の扉。hinge=蝶番、along=閉めたときに扉が延びる向き（X か Y の軸）"""
        m = Mesh(seed=530)
        u = np.asarray(along, float)
        n = np.cross((0, 0, 1.0), u)
        for sg, mat in zip((1, -1), mats):
            w = Wall(m, I, n * sg * -th / 2 + (u * width if sg < 0 else 0), u * sg)
            st, xm = .105, width / 2
            cells = []
            for a, b in rows:
                b = height - .12 if b is None else b
                cells += [(st, xm - .045, a, b), (xm + .045, width - st, a, b)]
            w.framed(0, width, .006, height, cells, mat, 0, deep=.016, w=.028)
            w.knob(width - .062 if sg > 0 else .062, 1.0, 0)
            for x0, x1, z0, z1 in ((0, .004, .006, height), (width - .004, width, .006, height), (0, width, height - .004, height), (0, width, .006, .010)):
                w.rect(x0, x1, z0, z1, -th / 2, 0, mat)
        _leaf(name, coll, hinge, m, angle)

    three = ((.24, 1.0), (1.12, 1.62), (1.74, None))
    a, b = hall.DOOR_R
    panel_leaf("Door_Living", (living.X0 - .03, a + .004, 0), (0, 1, 0), b - a - .008, hall.DOOR_H - .006, ("wood_liv", "wood_door"), three, -86)
    a, b = living.KITCHEN
    panel_leaf("Door_Kitchen", (b - .004, kitchen.Y0 - .03, 0), (-1, 0, 0), b - a - .008, hall.DOOR_H - .006, ("wood_kit", "wood_liv"), three, -88)
    a, b = kitchen.BACK_DOOR                               # 勝手口。Z 回転 0 で閉まり、90 で台所の側へ開く
    hinge = np.array([kitchen.X1 + .03, a + .004, 0])
    m = Mesh(seed=532)
    kitchen.back_leaf(Wall(m, I, np.array([kitchen.X1 + .03, 0, 0]) - hinge, YM), -b + .004, -a - .004, knob="l")
    _leaf("Door_Kitchen_Back", coll, hinge, m, 0)
    a, b = upstairs.BED_DOOR                               # 寝室の床は廊下より1段高いので、敷居を踏み段にして、扉は寝室の側へ開く
    panel_leaf("Door_Bedroom", (b - .004, upstairs.BED[3] - .045, FB), (-1, 0, 0), b - a - .008, 2.22 - hall.R - .006, ("wood_cor_door", "wood_cab"), ((.22, 1.10), (1.26, None)), 120)
    m = Mesh(seed=531)
    m.box((a, upstairs.BED[3] - .01, F2 - .02), (b, upstairs.CY0 + .012, FB + .004), I["wood_cor_door"], None, .006)
    m.to_object("Door_Bedroom_Step", coll)


# ------------------------------------------------------------------ 検査
def check(rooms):
    """部屋の壁や家具が、外側の形の外へ出ていないかを確かめる。はみ出した部品の {名前: はみ出し(m)} を返す"""
    bad = {}
    for c in rooms:
        for ob in c.objects:
            n = len(ob.data.vertices)
            co = np.empty(n * 3, np.float32)
            ob.data.vertices.foreach_get("co", co)
            x, y, z = co.reshape(-1, 3).T
            in_x = lambda a, b: (x > a) & (x < b)
            roof = np.minimum(front(y), rear(y))
            top = np.where(in_x(LAND[0], LAND[1]) & (y > LAND[2]), np.maximum(CAP - CS * np.abs(x - CC), roof), roof)
            top = np.where(np.abs(x) < HALL_W, np.maximum(top, HAP - HS * np.abs(x)), top)
            top = np.where(in_x(LIV[0], LIV[1]) & (y < MAIN_Y), LAP - LS * np.abs(x - LC), top)
            top = np.where(x < WEST, 10.35 + 1.25 * ((WEST - LEFT[0]) / 2 - np.abs(x - (LEFT[0] + WEST) / 2)), top)
            top = np.where((y > REAR_Y) & (x > WEST), lean(y), top)
            top = np.where(y < HALL_Y, 3.62, top)
            lo = np.select([x < WEST, x < LAND[0], x < -HALL_W, x < HALL_W, x < LIV[1]], [LEFT[2], WEST_Y, LAND[2], HALL_Y, LIV[2]], MAIN_Y)
            lo = np.where(np.abs(x) < PORCH_X, PORCH_Y, lo)
            lo = np.where((np.abs(x) < HALL_W) & (z < .1), np.minimum(lo, hall.SCREEN - .25), lo)          # 玄関の箱の脇の石の台
            out = np.max([LEFT[0] - x, x - EAST, y - NORTH, lo - y, z - top])
            if out > 0:
                bad[ob.name] = round(float(out), 3)
    return bad
