# -*- coding: utf-8 -*-
"""部屋を手早く作る道具：壁・床・天井・腰壁・窓・扉の額縁・灯りを、部屋の形（多角形）に合わせてひとまとめに作る。

Room の壁は Side の並びで、面に付くものは side.w（parts.Wall の座標系）で足していく。
side.span(a, b) で、世界の座標（x か y）の範囲を、その壁の座標に直す。
動かせる扉（LEAVES）と光（LIGHTS）は、作るたびに一覧へ書き足され、house.py と estate.py がまとめて置く。
"""

import math

import numpy as np

from . import furniture as fu
from . import period as pd
from .hall import rug as lay_rug
from .hall import tiles
from .interior_mats import grain_uv, worn_edges
from .kit import Mesh, unit
from .kitchen import glazed
from .parts import Wall, bowl_lamp, curtain, globe, sweep
from .upstairs import herringbone

LEAVES, LIGHTS, BULBS = [], [], []       # 扉の一覧、窓ぎわの光、灯の光

COVE = [(0, -.10), (.018, -.10), (.026, -.075), (.060, -.030), (.075, -.022), (.075, 0)]                     # 細い回り縁
CORNICE = [(0, -.24), (.030, -.24), (.030, -.215), (.014, -.205), (.014, -.165), (.050, -.13), (.105, -.065), (.13, -.05), (.13, -.022), (.155, -.022), (.155, 0)]
BASE = [(.022, 0), (.022, .11), (.014, .13), (0, .14)]
SIX = ((.24, 1.0), (1.12, 1.62), (1.74, None))                                                             # 6枚鏡板の扉
FOUR = ((.22, 1.02), (1.18, None))


def begin():
    """一覧を空にする（組み立て直すときに、前の分が残らないように）"""
    for a in (LEAVES, LIGHTS, BULBS):
        a.clear()


def split(x0, x1, y0, y1, hole=None):
    """長方形から、穴 (x0, x1, y0, y1) を抜いた残り"""
    if not hole:
        return [(x0, x1, y0, y1)]
    a, b, c, d = max(hole[0], x0), min(hole[1], x1), max(hole[2], y0), min(hole[3], y1)
    return [q for q in ((x0, x1, y0, c), (x0, x1, d, y1), (x0, a, c, d), (b, x1, c, d)) if q[1] - q[0] > .004 and q[3] - q[2] > .004]


def well(m, M, hole, z0, z1, mat, edge="wood_oak"):
    """床の穴の内側の4面と、上の床のふちの木"""
    a, b, c, d = hole
    for p, r, x0, x1 in (((a, 0, 0), (0, 1, 0), c, d), ((b, 0, 0), (0, -1, 0), -d, -c), ((0, c, 0), (-1, 0, 0), -b, -a), ((0, d, 0), (1, 0, 0), a, b)):
        w = Wall(m, M, p, r)
        w.fill(x0, x1, z0, z1, mat)
    for p, q in (((b, c, z1 - .10), (b + .035, d, z1 + .012)), ((a, d, z1 - .10), (b + .035, d + .035, z1 + .012)), ((a, c - .035, z1 - .10), (b + .035, c, z1 + .008))):
        m.box(p, q, M[edge], None, .004)


def planks(m, mat, x0, x1, y0, y1, z, along="y", w=.14, tone=.14, hole=None):
    """幅のある床板を1枚ずつ。長さもばらばらに切る"""
    if hole:
        for q in split(x0, x1, y0, y1, hole):
            planks(m, mat, *q, z, along, w, tone)
        return
    a0, a1, b0, b1 = (x0, x1, y0, y1) if along == "y" else (y0, y1, x0, x1)
    n = max(1, round((a1 - a0) / w))
    V, F, T = [], [], []
    for k in range(n):
        a, b = a0 + (a1 - a0) * k / n + .0015, a0 + (a1 - a0) * (k + 1) / n - .0015
        c = b0 - m.rng.uniform(0, 2.2)
        while c < b1:
            d = c + m.rng.uniform(1.6, 3.2)
            p, q = max(c, b0), min(d, b1) - .002
            c = d
            if q - p < .02:
                continue
            i = len(V)
            V += [(a, p, z), (b, p, z), (b, q, z), (a, q, z)] if along == "y" else [(p, a, z), (q, a, z), (q, b, z), (p, b, z)]
            F.append((i, i + 1, i + 2, i + 3))
            T.append(m.jitter(tone, .04))
    m.add(V, F, mat, np.array(T))


def checker(m, M, x0, x1, y0, y1, z, mats=("tile_white", "tile_black"), s=.30):
    """市松のタイル"""
    for k, mat in enumerate(mats):
        tiles(m, M[mat], x0, x1, y0, y1, s, s, x0, y0, lambda i, j: m.jitter(.07, .02) if (i + j) % 2 == k else None, z=z, gap=.004)


def encaustic(m, M, x0, x1, y0, y1, z, mat="encaustic_red", edge=("tile_oxblood", "tile_cream", "tile_black"), s=.2):
    """象嵌タイルの床。壁ぎわは、色の帯で縁どる。中の柄は、八角の1枚が欠けないように寸法を合わせる"""
    w = (.10, .025, .05)
    for b, k in zip(w, edge):
        for q in split(x0, x1, y0, y1, (x0 + b, x1 - b, y0 + b, y1 - b)):
            m.poly([(q[0], q[2], z), (q[1], q[2], z), (q[1], q[3], z), (q[0], q[3], z)], M[k], m.jitter(.05))
        x0, x1, y0, y1 = x0 + b, x1 - b, y0 + b, y1 - b
    u, v = round((x1 - x0) / s) * s, round((y1 - y0) / s) * s
    m.add([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2, 3)], M[mat], uv=np.array([[(0, 0), (u, 0), (u, v), (0, v)]], float))


def paper(w, x0, x1, z0, z1, mat, holes=(), d=.0):
    """穴を残して、柄のある壁紙を張る"""
    xs = sorted({x0, x1, *[min(max(v, x0), x1) for h in holes for v in h[:2]]})
    zs = sorted({z0, z1, *[min(max(v, z0), z1) for h in holes for v in h[2:4]]})
    for a, b in zip(xs, xs[1:]):
        for c, e in zip(zs, zs[1:]):
            if b - a > 1e-4 and e - c > 1e-4 and not any(h[0] < (a + b) / 2 < h[1] and h[2] < (c + e) / 2 < h[3] for h in holes):
                w.quad(a, b, c, e, mat, d, uv=True)


def under(w, x0, x1, prof, mat, holes=(), papered=False):
    """上端が折れ線 prof=[(x, 高さ), ...] になる壁（斜めの天井の下）"""
    X, Zs = np.array(prof, float).T
    xs = sorted({x0, x1, *[float(v) for v in X if x0 < v < x1], *[min(max(v, x0), x1) for h in holes for v in h[:2]]})
    V, F, U = [], [], []
    for a, b in zip(xs, xs[1:]):
        if b - a < 1e-4:
            continue
        ta, tb = (float(np.interp(v, X, Zs)) for v in (a, b))
        lo = 0.0
        for c, e in sorted((h[2], h[3]) for h in holes if h[0] < (a + b) / 2 < h[1]) + [(None, None)]:
            q = [(a, lo), (b, lo), (b, tb if c is None else c), (a, ta if c is None else c)]
            if q[2][1] - lo > 1e-4 or q[3][1] - lo > 1e-4:
                F.append(tuple(range(len(V), len(V) + 4)))
                V += [(x, 0, z) for x, z in q]
                U.append(q)
            lo = e
    w.on()
    w.m.add(V, F, w._m(mat), None, uv=np.array(U) if papered else None)
    w.m.world()


class Side:
    """部屋の壁1面。p→q は、上から見て反時計回りの辺"""

    def __init__(self, m, M, p, q, z):
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = unit(p - q)
        self.k = 0
        if abs(d[0]) > .999:
            self.k, o, r = round(d[0]), (0, p[1], z), (p[0], q[0])
        elif abs(d[1]) > .999:
            self.k, o, r = round(d[1]), (p[0], 0, z), (p[1], q[1])
        else:
            o, r = (*q, z), (0, float(np.linalg.norm(p - q)))
        self.a, self.b = self.span(*r)
        self.w = Wall(m, M, o, (*d, 0))
        self.z = z
        self.doors, self.wins = [], []

    def span(self, u0, u1):
        k = self.k or 1
        return tuple(sorted((u0 * k, u1 * k)))

    def holes(self):
        return [h[:4] for h in self.doors + self.wins]

    def free(self, h, pad=.13):
        """高さ h の腰壁を張れる範囲（扉と、低い窓を避ける）"""
        x, out = self.a, []
        for a, b in sorted([(d[0] - pad, d[1] + pad) for d in self.doors] + [(q[0] - pad, q[1] + pad) for q in self.wins if q[2] < h + .06]) + [(self.b, self.b)]:
            if a - x > .06:
                out.append((x, a))
            x = max(x, b)
        return out


class Room:
    def __init__(self, M, coll, name, plan, seed, poly=None):
        """plan=((x0, x1), (y0, y1), 床の高さ, 天井高)。poly=四角でないときの角（反時計回り）"""
        (self.x0, self.x1), (self.y0, self.y1), self.z, self.H = plan
        self.M, self.coll, self.name = M, coll, name
        self.poly = [np.array(p, float) for p in (poly or [(self.x0, self.y0), (self.x1, self.y0), (self.x1, self.y1), (self.x0, self.y1)])]
        self.m, self.small = Mesh(seed=seed), Mesh(seed=seed + 7)          # small=壁の灯と卓上の灯。fill() で1つの部品にまとめる
        self.sides = [Side(self.m, M, p, q, self.z) for p, q in zip(self.poly, self.poly[1:] + self.poly[:1])]
        if poly is None:
            self.S, self.E, self.N, self.W = self.sides
        self.seed, self.floor_hole = seed, None
        self.mid = np.mean(self.poly, 0)
        self.rose = "plaster_ceil"                                # 灯をつる円花の材質。格天井や梁の部屋では None
        self.pelmet = None                                       # 窓の上の飾り箱の木。None なら、真鍮の棒だけ

    # ---- 開口 ----
    def door(self, side, a, b, mat, h=2.05, depth=.10, w=.11, z=None, d=.035, top=None):
        """扉の穴・額縁・見込み。扉板は leaf() で別に置く。z=床からの下端、top=見込みの上端（欄間つきのとき）"""
        a, b = side.span(a, b)
        z0 = 0 if z is None else z
        side.doors.append((a, b, z0, z0 + (top or h)))
        q = side.w
        q.casing(a, b, z0, z0 + (top or h), mat, w, d)
        q.reveal(a, b, z0, z0 + (top or h), depth, mat, bottom=False)
        q.rect(a, b, z0 - .02, z0 + .006, -depth, 0, self.M[mat], .75)

    def window(self, side, a, b, z0, z1, mat, cols=2, rows=(.36, .70), depth=.20, case=.10, light=1.0, sill=.09, split=1, drape=None, lead=None):
        """窓：見込み・ガラス・格子・額縁・窓台。a, b は世界の座標、z0, z1 は 1階の床からの高さ。split=縦に分ける枚数、
        light=窓ぎわの光の強さ、lead=鉛の桟の色ガラスを入れる高さの範囲（窓の高さに対する割合。(.70, 1) で上の段だけ）"""
        a, b = side.span(a, b)
        c, e = z0 - self.z, z1 - self.z
        side.wins.append((a, b, c, e))
        q = side.w
        q.reveal(a, b, c, e, depth, mat)
        q.quad(a, b, c, e, "win_kit", -depth + .015)
        q.casing(a, b, c, e, mat, case, .03, foot=False)
        q.rect(a - case - .05, b + case + .05, c - .05, c, -.02, sill, mat, None, .010)
        L = (b - a) / split
        for i in range(split):
            p = a + i * L
            if i:
                q.rect(p - .045, p + .045, c, e, -depth, .012, mat, None, .008)
            o = (.045 if i else 0), (.045 if i < split - 1 else 0)
            q.sash(p + o[0], p + L - o[1], c, e, cols, list(rows), mat, .024, .055, -depth + .10, .045)
            if lead:
                u0, u1 = p + o[0] + .055, p + L - o[1] - .055
                f = lambda k: c + .055 + (e - c - .11) * k
                pd.leaded(q, u0, u1, f(lead[0]) + (.012 if lead[0] else 0), f(lead[1]), -depth + .045, seed=self.seed + len(side.wins) * 3 + i, s=(u1 - u0) / round((u1 - u0) / .105))
        if light:
            A = (b - a) * (e - c)
            n = -np.cross(q.up, q.r)
            c0 = q.at((a + b) / 2, (c + e) / 2, .13)
            LIGHTS.append((self.name + "_%d" % len(LIGHTS), c0, c0 + n * 3 - np.array([0, 0, .55]), (b - a - .06, e - c - .06), 30 * A * light, "#F6F6FF"))
        if drape:
            self.drapes(side, a, b, c, e, drape)

    def drapes(self, side, a, b, c, e, mat, floor=True, out=.13, over=.22, tie=True):
        """窓の両脇にくくったカーテンと、真鍮の棒"""
        q, m, M = side.w, self.m, self.M
        zt, zb = self.z + e + .16, self.z + (.05 if floor else c - .14)
        p0, p1, mid = q.at(a - over, 0, out), q.at(b + over, 0, out), q.at((a + b) / 2, 0, out)
        z = np.array([0, 0, 1.0])
        up = zt - self.z + .01
        if self.pelmet:                                           # 木の箱の内側に掛ける
            pd.pelmet(q, a - over - .05, b + over + .05, up - .085, self.pelmet, mat, out + .075, min(.40, .16 * (b - a + .5)))
        A, B = q.at(a - over - .05, up, out), q.at(b + over + .05, up, out)
        m.tube([A, B], .014, M["brass_old"], sides=8)
        for p in (A, B):
            globe(m, p, .026, M["brass_old"], 10)
        k = 7
        ty = (zb + (zt - zb) * .40, 0, .30) if tie else None
        for p, sg in ((p0, -1), (p1, 1)):
            t = p + (mid - p) * (1.0 if tie else .34)
            curtain(m, M, p * (1, 1, 0), t * (1, 1, 0), zb, zt, mat, k, .030, ty, sg, seed=self.seed + len(side.wins) + sg, nz=16)
            if tie:
                u = unit((mid - p) * (1, 1, 0))
                n = np.array([-u[1], u[0], 0])
                g = np.linspace(0, 2 * np.pi, 15)
                c0 = p * (1, 1, 0) + u * .10 * (b - a + 2 * over) / 1.5 + z * ty[0]
                m.tube([c0 + u * math.cos(v) * .105 * (b - a + 2 * over) / 1.5 + n * math.sin(v) * .055 for v in g], .010, M["cord"], sides=6)

    # ---- 仕上げ ----
    def finish(self, wall, dado=None, crown=None, base="wood_dark", top=None, floor=None, papered=False, ceil="plaster", trim="wood_dark", rail=0.0,
               hole=None, slope=None, niches=(), frieze=None):
        """壁・腰壁・幅木・回り縁・天井。dado=dict(h, mat, pitch, field, rail)、floor=関数(m) で床、rail=長押の高さ、
        dado に tiers=段数 を足すと、小さな鏡板を積んだ高い羽目板になる。frieze=(材質, 下端の高さ) で、絵を掛ける長押から上を別の紙にする。
        hole=天井の穴、slope=[(y, 高さ), ...] で y の向きに折れる斜めの天井、niches=斜めの天井に開ける屋根窓の穴 (x0, x1, y0, y1)"""
        m, M = self.m, self.M
        for s in self.sides:
            q, h = s.w, s.holes()
            if slope:
                if s.k and abs(q.r[1]) > .5:
                    P = sorted((y * s.k, z) for y, z in slope)
                else:
                    P = [(s.a, float(np.interp(q.o[1], *np.array(slope).T)))] * 2
                    P[1] = (s.b, P[0][1])
                under(q, s.a, s.b, P, wall, h, papered)
            elif papered or frieze:
                q.fill(s.a, s.b, 0, self.H, self.M["plaster_buff"], h, -.004)
                paper(q, s.a, s.b, (dado["h"] - .05) if dado else 0, frieze[1] if frieze else self.H, wall, h)
                if frieze:
                    paper(q, s.a, s.b, frieze[1], self.H, frieze[0], h)
                    for a, b in s.free(frieze[1], .115) if any(o[3] + .13 > frieze[1] for o in h) else [(s.a, s.b)]:
                        q.strip(a, b, frieze[1] - .012, [(0, 0), (.016, .008), (.030, .020), (.030, .034), (.014, .044), (0, .048)], trim)
            else:
                q.fill(s.a, s.b, 0, self.H, wall, h)
            tiled = dado and dado.get("tile")
            if tiled:                                             # タイルの腰壁。帯と笠木を付ける
                t, hh = dado["tile"], dado["h"]
                hs = [(o[0] - .115, o[1] + .115, o[2] - (.055 if o[2] > .01 else 1), 9) for o in h]
                glazed(q, s.a, s.b, 0, hh - .10, t, .152, .152, hs, bond=False)
                glazed(q, s.a, s.b, hh - .10, hh, dado["band"], .152, .10, hs, bond=False)
                for a, b in s.free(hh, .115):
                    q.strip(a, b, hh, [(.012, 0), (.034, .006), (.034, .020), (.012, .036), (0, .04)], trim)
            for a, b in s.free(dado["h"] if dado and not tiled else .14):
                if tiled:
                    q.strip(a, b, 0, [(.030, 0), (.030, .10), (.022, .115), (.012, .12)], base)
                elif dado and dado.get("tiers"):
                    pd.panelled(q, a, b, dado["h"], dado["mat"], dado.get("pitch", .44), dado["tiers"], field=dado.get("field"), frieze=dado.get("flutes", True))
                elif dado:
                    q.wainscot(a, b, dado["h"], max(1, round((b - a) / dado.get("pitch", .6))), dado["mat"], d=.028, base=.15, cap=.05, field=dado.get("field"), rail=dado.get("rail", 0))
                else:
                    q.strip(a, b, 0, BASE, base)
            if rail:
                for a, b in s.free(rail, .115) if s.doors or s.wins else [(s.a, s.b)]:
                    q.strip(a, b, rail, [(0, 0), (.018, .008), (.026, .022), (.026, .034), (.010, .046), (0, .05)], trim)
        P = [(*p, self.z + self.H) for p in self.poly]
        if slope:
            for (y0, h0), (y1, h1) in zip(slope, slope[1:]):
                zz = lambda y: self.z + h0 + (h1 - h0) * (y - y0) / (y1 - y0)
                R = [(self.x0, self.x1, y0, y1)]
                for n in niches:
                    R = [t for u in R for t in split(*u, n if n[2] < u[3] and n[3] > u[2] and n[0] < u[1] and n[1] > u[0] else None)]
                for a, b, c, d in R:
                    m.poly([(a, d, zz(d)), (b, d, zz(d)), (b, c, zz(c)), (a, c, zz(c))], M[ceil], .97)
        elif ceil and hole:
            for a, b, c, d in split(self.x0, self.x1, self.y0, self.y1, hole):
                m.poly([(a, d, self.z + self.H), (b, d, self.z + self.H), (b, c, self.z + self.H), (a, c, self.z + self.H)], M[ceil], .97)
        elif ceil:
            m.poly(P[::-1], M[ceil], .97)
        if crown is not None:
            sweep(m, P, crown, M[trim], closed=True)
        self.save("Walls")
        if floor:
            f = Mesh(seed=self.seed + 1)
            for a, b, c, d in split(self.x0, self.x1, self.y0, self.y1, self.floor_hole) if self.floor_hole else ():
                f.poly([(a, c, self.z - .006), (b, c, self.z - .006), (b, d, self.z - .006), (a, d, self.z - .006)], M["joint"])
            if not self.floor_hole:
                f.poly([(*p, self.z - .006) for p in self.poly], M["joint"])
            floor(f)
            self.put(f, "Floor")
        return self

    def save(self, name):
        """ためたメッシュを部品にして、新しいメッシュに替える（壁の座標系はそのまま使える）"""
        ob = self.put(self.m, name)
        self.m = Mesh(seed=self.seed + 7 + len(name))
        for s in self.sides:
            s.w.m = self.m
        return ob

    def put(self, m, name):
        m.world()
        ob = m.to_object("%s_%s" % (self.name, name), self.coll)
        grain_uv(ob.data)
        worn_edges(ob.data)
        return ob

    def mesh(self, k=0):
        return Mesh(seed=self.seed + 40 + k)

    # ---- 灯り ----
    def lamps(self, items, power=30, color="#FFC98E"):
        """つり下げた灯。items=[(種類, x, y, 天井からの下がり), ...]。種類は "bowl"（ガラスの鉢）, "gas2"〜"gas6"（真鍮のガス灯。数は腕の本数）,
        "oil"（鎖で吊った石油ランプ）, "lantern"（六角の角灯）"""
        m, M = self.mesh(30), self.M
        zc = self.z + self.H
        for kind, x, y, drop in items:
            z = zc - drop
            if kind == "bowl":
                bowl_lamp(m, M, x, y, zc, drop, .19, "brass_old")
                p = (x, y, z + .06)
            elif kind == "oil":
                p = pd.oil_hanger(m, M, x, y, zc, drop)
            elif kind == "lantern":
                p = pd.lantern(m, M, x, y, zc, drop)
            else:
                p = pd.gasolier(m, M, x, y, zc, drop, int(kind[3:]), .20 + .035 * int(kind[3:]), plaster=self.rose)
            BULBS.append(("%s_Lamp_%d" % (self.name, len(BULBS)), p, power, color, "%s_Lamps" % self.name))
        self.put(m, "Lamps")

    def chandelier(self, x, y, drop, power=45, scale=1.0, **k):
        m = self.mesh(31)
        fu.chandelier(m, self.M, x, y, self.z + self.H, drop, **k)
        self.put(m, "Chandelier")
        BULBS.append(("%s_Lamp_%d" % (self.name, len(BULBS)), (x, y, self.z + self.H - drop - .02), power, "#FFC98E", "%s_Chandelier" % self.name))

    def rug(self, x0, x1, y0, y1, mat, turn=False):
        """絨毯。turn=True で柄の長い向きを x にする"""
        m, z, t = self.mesh(32 + len(self.coll.objects)), self.z, .011
        if turn:
            lay_rug(m, self.M, x0, x1, y0, y1, mat, z, t)
        else:
            m.box((x0, y0, z), (x1, y1, z + t - .001), self.M[mat], .6)
            m.add([(x0, y0, z + t), (x1, y0, z + t), (x1, y1, z + t), (x0, y1, z + t)], [(0, 1, 2, 3)], self.M[mat], uv=np.array([[(0, 1), (0, 0), (1, 0), (1, 1)]], float))
        self.put(m, "Rug_%s" % mat)

    def breast(self, side, a, b, d, mat, crown=None, trim="wood_dark", base="wood_dark", hole=None, dado=None, gap=0.0, frieze=None):
        """煙突の出っ張り。正面の壁（x の中心が 0）を返す。hole=焚き口の穴（period.mouth）、gap=暖炉の幅（その両脇にだけ腰羽目 dado を張る）"""
        a, b = side.span(a, b)
        q, H = side.w, self.H
        f = Wall(self.m, self.M, q.at((a + b) / 2, 0, d), q.r, q.up)
        h = (b - a) / 2
        n = -np.cross(q.up, q.r)
        sl, sr = Wall(self.m, self.M, q.at(a, 0, 0), n, q.up), Wall(self.m, self.M, q.at(b, 0, d), -n, q.up)
        for w, x0, x1, k in ((f, -h, h, [hole] if hole else ()), (sl, 0, d, ()), (sr, 0, d, ())):
            w.fill(x0, x1, 0, H, self.M["plaster_buff"], k, -.004)
            paper(w, x0, x1, 0, frieze[1] if frieze else H, mat, k)
            if frieze:
                paper(w, x0, x1, frieze[1], H, frieze[0])
                w.strip(x0, x1, frieze[1] - .012, [(0, 0), (.016, .008), (.030, .020), (.030, .034), (.014, .044), (0, .048)], trim)
            for u, v in ((x0, -gap / 2), (gap / 2, x1)) if w is f else ((x0, x1),):
                if dado and v - u > .03:
                    if dado.get("tiers"):
                        pd.panelled(w, u, v, dado["h"], dado["mat"], dado.get("pitch", .44), dado["tiers"], field=dado.get("field"), frieze=dado.get("flutes", True))
                    else:
                        w.wainscot(u, v, dado["h"], max(1, round((v - u) / dado.get("pitch", .6))), dado["mat"], d=.028, base=.15, cap=.05, field=dado.get("field"), rail=dado.get("rail", 0))
                elif w is not f:
                    w.strip(u, v, 0, BASE, base)
        if crown:
            sweep(self.m, [q.at(b, H, 0), q.at(b, H, d), q.at(a, H, d), q.at(a, H, 0)][::-1], [(o, z) for o, z in crown], self.M[trim])
        return f

    def glow(self, p, power, target=None, color="#FFC488"):
        """置いた灯の光。target=光を当てず影も落とさせない部品（灯そのもの）"""
        BULBS.append(("%s_Glow_%d" % (self.name, len(BULBS)), tuple(float(v) for v in p), power, color, target and "%s_%s" % (self.name, target)))

    def bracket(self, w, x, z, arms=1, power=5, **k):
        """ガスの壁灯"""
        self.glow(pd.gas_bracket(Wall(self.small, self.M, w.o, w.r, w.up), x, z, arms, **k), power, "Small_Lamps")

    def candle(self, w, x, z, power=5):
        """ろうそくの壁灯"""
        self.glow(pd.candle_bracket(Wall(self.small, self.M, w.o, w.r, w.up), x, z), power, "Small_Lamps")

    def oil(self, m, x, y, z, H=.46, power=5, **k):
        """台に置く石油ランプ。x, y, z は、家具を置いている m の座標系で"""
        q = self.small
        q.R, q.T = m.R, m.T
        self.glow(m.T + m.R @ np.array(pd.oil_lamp(q, self.M, x, y, z, H, **k)), power, "Small_Lamps")
        q.world()

    def fill(self, power, size=None, color="#FFF0DC"):
        """部屋全体を少し起こす、天井への照り返し。小さな灯もここで部品にする"""
        if self.small.nv:
            self.put(self.small, "Small_Lamps")
        x0, y0 = np.min(self.poly, 0)
        x1, y1 = np.max(self.poly, 0)
        c = np.array([*self.mid, self.z + self.H - 1.0])
        LIGHTS.append((self.name + "_Fill", c, c + (0, 0, 1), size or ((x1 - x0) * .5, (y1 - y0) * .5), power, color))


# ------------------------------------------------------------------ 動かせる扉
def leaf(name, axis, at, a, b, z, h, into, hinge="a", mats=("wood_dark", "wood_dark"), rows=SIX, angle=86, kind="panel", th=.045):
    """扉1枚を一覧に足す。axis=壁に垂直な軸（"x" か "y"）、at=扉が開く側の壁の面、into=開く向き（+1/-1）、hinge=蝶番の側（"a"/"b"）、
    mats=（開く側の面, 反対の面）の材質、angle=はじめの開き具合（0 で閉まる）"""
    LEAVES.append(dict(name=name, axis=axis, at=at, a=a, b=b, z=z, h=h, into=into, hinge=hinge, mats=mats, rows=rows, angle=angle, kind=kind, th=th))


def glass_leaf(w, x0, x1, h, mat, th=.045, cols=2, rows=(.25, .5, .75), foot=.30, knob="r", pane="glass_pane"):
    """格子ガラスの扉板。d=-th..0 に収まり、裏からも同じに見える"""
    st = .085
    for p in ((x0, x0 + st, 0, h), (x1 - st, x1, 0, h), (x0 + st, x1 - st, 0, foot), (x0 + st, x1 - st, h - .10, h)):
        w.rect(*p, -th, 0, mat, None, .004)
    a, b = x0 + st, x1 - st
    for k in range(1, cols):
        x = a + (b - a) * k / cols
        w.rect(x - .012, x + .012, foot, h - .10, -th + .008, -.008, mat, None, .003)
    for k in rows:
        z = foot + (h - .10 - foot) * k
        w.rect(a, b, z - .012, z + .012, -th + .009, -.009, w._m(mat), None, .003)
    w.quad(a, b, foot, h - .10, pane, -th / 2)
    kx = x1 - .045 if knob == "r" else x0 + .045
    for d0, d1 in ((0, .030), (-th - .030, -th)):
        w.rect(kx - .013, kx + .013, .90, 1.10, min(d0, d1) + (.024 if d0 < 0 else 0), max(d0, d1) - (.024 if d0 >= 0 else 0), "brass", None, .002)
        w.rect(kx - .045, kx + .008, .985, 1.005, d0 + (.0 if d0 < 0 else .016), d1 - (.016 if d0 < 0 else 0), "brass", None, .004)


# ------------------------------------------------------------------ 床の決まった仕上げ
def boards(M, mat, room, along="y", w=.14):
    return lambda m: planks(m, M[mat], room.x0, room.x1, room.y0, room.y1, room.z, along, w, hole=room.floor_hole)


def parquet(M, room, w=.075, mat="floor_parquet_old"):
    return lambda m: herringbone(m, M[mat], room.x0, room.x1, room.y0, room.y1, room.z, w)


def french(room, side, a, b, h, top, mat, name, at, into, angle=0, depth=.20, leaves=2, pane="glass_pane"):
    """外へ出る両開きのガラス扉と、上の欄間。h=扉の高さ、top=開口の上端"""
    room.door(side, a, b, mat, top, depth)
    u, v = side.span(a, b)
    q = side.w
    q.rect(u, v, h, h + .07, -depth, -.02, mat, None, .006)
    q.quad(u, v, h + .07, top, "win_kit", -depth + .06)
    n = max(2, round((v - u) / .42))
    q.sash(u, v, h + .07, top, n, 1, mat, .024, .05, -depth + .10, .045)
    mid = (a + b) / 2
    for k, (c, d, s) in enumerate(((a, mid, "a"), (mid, b, "b")) if leaves == 2 else ((a, b, "a"),)):
        leaf("%s_%d" % (name, k + 1), "y" if abs(q.r[0]) > .5 else "x", at, c, d, room.z, h, into, s, (mat, mat), None, angle, "glass")
