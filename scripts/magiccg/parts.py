# -*- coding: utf-8 -*-
"""内装の建具：壁の繰形・鏡板・扉・窓・階段・手すり・照明器具など。

壁の部品は Wall の座標系で作る。部屋の中から壁に向かって x=右、z=上、d=部屋の側への出（負なら壁の奥）。
木目の向きは、面のいちばん長い辺に合わせて自動で決まる（interior_mats.grain_uv）。
"""

import math

import numpy as np

from .kit import catmull, unit


# 開けておく扉の {名前: 見込みの奥行き}。ここにある開口には扉板を作らない（house.py が、動かせる扉を別に置く）。ふだんは空
OPEN = {}


# ------------------------------------------------------------------ 壁面
class Wall:
    def __init__(self, m, M, o, right, up=(0, 0, 1)):
        self.m, self.M = m, M
        self.o, self.r, self.up = np.asarray(o, float), unit(right), unit(up)

    def at(self, x, z, d=0.0):
        """壁の座標 → 空間の点"""
        return self.o + self.r * x + self.up * z - np.cross(self.up, self.r) * d

    def on(self):
        self.m.frame(self.o, self.r, zaxis=self.up)

    def _m(self, mat):
        return self.M[mat] if isinstance(mat, str) else mat

    def quad(self, x0, x1, z0, z1, mat, d=0.0, tint=None, uv=False):
        self.on()
        q = [(x0, -d, z0), (x1, -d, z0), (x1, -d, z1), (x0, -d, z1)]
        t = None
        if uv == "unit":
            t = [[(0, 0), (1, 0), (1, 1), (0, 1)]]
        elif uv:
            t = [[(x, z) for x, _, z in q]]
        self.m.add(q, [(0, 1, 2, 3)], self._m(mat), tint, uv=None if t is None else np.array(t, float))
        self.m.world()

    def poly(self, pts, mat, d=0.0, tint=None):
        """(x, z) の多角形"""
        self.on()
        self.m.add([(x, -d, z) for x, z in pts], [list(range(len(pts)))], self._m(mat), tint)
        self.m.world()

    def rect(self, x0, x1, z0, z1, d0, d1, mat, tint=None, bevel=0.0):
        self.on()
        self.m.box((x0, -d1, z0), (x1, -d0, z1), self._m(mat), tint, bevel)
        self.m.world()

    def fill(self, x0, x1, z0, z1, mat, holes=(), d=0.0, tint=None):
        """穴を残して面を張る。holes=[(x0, x1, z0, z1), ...]"""
        xs = sorted({x0, x1, *[min(max(v, x0), x1) for h in holes for v in h[:2]]})
        zs = sorted({z0, z1, *[min(max(v, z0), z1) for h in holes for v in h[2:4]]})
        V, F = [], []
        for a, b in zip(xs, xs[1:]):
            run = None
            for c, e in zip(zs, zs[1:]):
                mx, mz = (a + b) / 2, (c + e) / 2
                solid = not any(h[0] < mx < h[1] and h[2] < mz < h[3] for h in holes)
                if solid:
                    run = (run[0], e) if run else (c, e)
                if run and (not solid or e == zs[-1]):
                    k = len(V)
                    V += [(a, -d, run[0]), (b, -d, run[0]), (b, -d, run[1]), (a, -d, run[1])]
                    F.append((k, k + 1, k + 2, k + 3))
                    run = None
        self.on()
        self.m.add(V, F, self._m(mat), tint)
        self.m.world()

    def reveal(self, x0, x1, z0, z1, depth, mat, d=0.0, bottom=True, tint=None):
        """開口の見込み（穴の内側の4面）"""
        a, b = -d, depth - d
        q = [[(x0, a, z0), (x0, a, z1), (x0, b, z1), (x0, b, z0)], [(x1, a, z1), (x1, a, z0), (x1, b, z0), (x1, b, z1)],
             [(x0, a, z1), (x1, a, z1), (x1, b, z1), (x0, b, z1)]]
        if bottom:
            q.append([(x1, a, z0), (x0, a, z0), (x0, b, z0), (x1, b, z0)])
        self.on()
        self.m.add(np.reshape(q, (-1, 3)), np.arange(4 * len(q)).reshape(-1, 4), self._m(mat), tint)
        self.m.world()

    def loops(self, x0, x1, z0, z1, prof, mat, tint=None, cap=None, cap_tint=None, uv=False, shade=None):
        """四角い額の繰形。prof=[(内側への寄り, 出), ...] を留め継ぎで一周させる。cap=中央をふさぐ材質、shade=段ごとの明るさ（溝を暗く描く）"""
        V = []
        for i, d in prof:
            V += [(x0 + i, -d, z0 + i), (x1 - i, -d, z0 + i), (x1 - i, -d, z1 - i), (x0 + i, -d, z1 - i)]
        F = [(4 * k + j, 4 * k + (j + 1) % 4, 4 * k + 4 + (j + 1) % 4, 4 * k + 4 + j)
             for k in range(len(prof) - 1) for j in range(4)]
        self.on()
        t = tint if shade is None else np.repeat(np.asarray(shade, float), 4)[:, None] * np.broadcast_to(1.0 if tint is None else tint, 3)
        self.m.add(V, F, self._m(mat), t)
        if cap is not None:
            q = V[-4:]
            t = None
            if uv == "unit":
                t = np.array([[(0, 0), (1, 0), (1, 1), (0, 1)]], float)
            elif uv:
                t = np.array([[(x, z) for x, _, z in q]], float)
            self.m.add(q, [(0, 1, 2, 3)], self._m(cap), cap_tint if cap_tint is not None else tint, uv=t)
        self.m.world()

    def strip(self, x0, x1, z, prof, mat, tint=None):
        """横に通す繰形。prof=[(出, 高さ), ...] 下から上へ"""
        n = len(prof)
        V = [(x, -d, z + h) for x in (x0, x1) for d, h in prof]
        F = [(k, k + n, k + n + 1, k + 1) for k in range(n - 1)]
        self.on()
        self.m.add(V, F, self._m(mat), tint)
        for s in (0, n):
            q = [(V[s][0], 0, V[s][2])] + V[s:s + n] + [(V[s][0], 0, V[s + n - 1][2])]
            self.m.add(q, [list(range(n + 2))], self._m(mat), tint)
        self.m.world()

    # ---- 建具 ----
    def panel(self, x0, x1, z0, z1, mat, d=0.0, deep=.014, w=.022, raised=True, tint=None, field=None):
        """框の中の鏡板。d=框の表面の出"""
        p = [(0, d), (.004, d + .004), (w * .45, d + .002), (w * .8, d - deep * .7), (w, d - deep)]
        k = [1, 1, .60, .36]
        if raised and min(x1 - x0, z1 - z0) > 8 * w:
            p += [(w * 1.5, d - deep), (w * 2.6, d - deep * .25), (w * 2.9, d - deep * .1)]
            k += [.55, 1.05, 1]
        else:
            p += [(w * 1.35, d - deep)]
            k += [.58]
        self.loops(x0, x1, z0, z1, p, mat, tint, cap=field or mat, cap_tint=tint, shade=k)

    def framed(self, x0, x1, z0, z1, cells, mat, d=0.0, tint=None, field=None, **k):
        """框（面）と鏡板の組。cells=鏡板の位置のリスト"""
        self.fill(x0, x1, z0, z1, mat, cells, d, tint)
        for c in cells:
            t = self.m.jitter(.07, .02)
            self.panel(*c, mat, d, tint=t if tint is None else t * tint, field=field, **k)

    def casing(self, x0, x1, z0, z1, mat, w=.12, d=.035, tint=None, foot=True):
        """扉や窓のまわりの額縁。開口 x0..x1, z0..z1 の外側に付く"""
        self.rect(x0 - w, x0, z0, z1, 0, d, mat, tint, .004)
        self.rect(x1, x1 + w, z0, z1, 0, d, mat, tint, .004)
        self.rect(x0 - w - .012, x1 + w + .012, z1, z1 + w, 0, d + .006, self._m(mat), tint, .004)
        for a, b in ((x0 - w, x0 - w * .62), (x1 + w * .62, x1 + w)):
            self.rect(a, b, z0, z1, d, d + .018, mat, tint, .005)
        for a, b in ((x0 - w * .22, x0 - w * .08), (x1 + w * .08, x1 + w * .22)):
            self.rect(a, b, z0, z1, d, d + .008, mat, tint, .003)
        self.rect(x0 - w - .012, x1 + w + .012, z1 + w * .62, z1 + w, d, d + .03, self._m(mat), tint, .005)
        if foot:
            for a, b in ((x0 - w - .008, x0 + .002), (x1 - .002, x1 + w + .008)):
                self.rect(a, b, z0, z0 + .2, 0, d + .024, mat, tint, .005)

    def door(self, x0, x1, z0, z1, mat, rows=((.24, 1.0), (1.12, 1.62), (1.74, None)), recess=.07, w=.12, knob="r",
             transom=0.0, tint=None, case=True, brass="brass", d_case=.035, kr=.028, key=None):
        """鏡板の扉（既定は6枚鏡板）。z1=扉の上端。transom>0 で上にガラスの欄間。壁の穴は開口全体に開けておく。
        key=OPEN に登録すると扉板を作らない開口の名前"""
        top = z1 + (transom + .06 if transom else 0)
        if case:
            self.casing(x0, x1, z0, top, mat, w, d_case, tint)
        if key in OPEN:
            if OPEN[key]:
                self.reveal(x0, x1, z0, top, OPEN[key], mat, bottom=False, tint=tint)
                self.rect(x0, x1, z0 - .02, z0 + .006, -OPEN[key], 0, self._m(mat), .7)
            return
        self.reveal(x0, x1, z0, top, recess + .01, mat, bottom=False, tint=tint)
        self.rect(x0, x1, z0 - .02, z0 + .006, -recess - .02, 0, self._m(mat), .7)          # くつずり
        st, W = .105, x1 - x0
        xm = (x0 + x1) / 2
        cells = []
        for a, b in rows:
            b = (z1 - z0 - .12) if b is None else b
            cells += [(x0 + st, xm - .045, z0 + a, z0 + b), (xm + .045, x1 - st, z0 + a, z0 + b)] if W > .7 else \
                     [(x0 + st, x1 - st, z0 + a, z0 + b)]
        self.framed(x0, x1, z0, z1, cells, mat, -recess, tint, deep=.016, w=.028)
        if transom:
            self.rect(x0, x1, z1, z1 + .06, -recess - .01, -.01, self._m(mat), tint, .005)
            za, zb = z1 + .06, top
            self.quad(x0, x1, za, zb, "glass_dark", -recess - .012)
            for k in range(4):
                a = x0 + (W - .03) * k / 3
                self.rect(a, a + .03, za, zb, -recess - .02, -recess + .015, mat, tint)
            self.rect(x0, x1, za, za + .025, -recess - .02, -recess + .016, self._m(mat), tint)
            self.rect(x0, x1, zb - .025, zb, -recess - .02, -recess + .016, self._m(mat), tint)
        if knob:
            kx = x1 - .062 if knob == "r" else x0 + .062
            self.knob(kx, z0 + 1.0, -recess, brass, kr)

    def knob(self, x, z, d, mat="brass", r=.028):
        p = self.at(x, z, d)
        n = -np.cross(self.up, self.r)
        self.m.frame(p, xaxis=self.r, yaxis=np.cross(n, self.r), zaxis=n)
        self.m.lathe([(r * 1.05, 0), (r * 1.05, .004), (r * .45, .008), (r * .4, .026), (r * .75, .032), (r, .046), (r * .9, .062),
                      (r * .4, .072), (0, .073)], self.M[mat], seg=16)
        self.m.world()
        self.rect(x - .02, x + .02, z - .14, z + .055, d, d + .004, mat, None, .002)

    def wainscot(self, x0, x1, h, n, mat="wood", d=.03, base=.17, cap=.05, field=None, rail=0.0, tint=None, z0=0.0):
        """腰壁：幅木・鏡板 n 枚・笠木。rail>0 で上に細い横長の鏡板の帯を付ける"""
        t = h - cap
        cells, W = [], (x1 - x0) / n
        up = t - .05 - rail
        for i in range(n):
            a, b = x0 + W * i + .05, x0 + W * (i + 1) - .05
            cells.append((a, b, z0 + base + .05, z0 + up - (.05 if rail else 0)))
        if rail:
            k = max(1, int(round(n / 3)))
            for i in range(k):
                cells.append((x0 + (x1 - x0) * i / k + .05, x0 + (x1 - x0) * (i + 1) / k - .05, z0 + up + .02, z0 + t - .04))
        self.framed(x0, x1, z0, z0 + t, cells, mat, d, tint, field=field, raised=False, w=.018)
        self.strip(x0, x1, z0, [(d + .022, 0), (d + .022, base - .035), (d + .014, base - .02), (d + .006, base - .008), (d, base)], mat, tint)
        self.strip(x0, x1, z0 + t - .012, [(d, 0), (d + .012, .006), (d + .012, .022), (d + .034, .04), (d + .034, .058), (0, .062)], mat, tint)

    def picture(self, x0, x1, z0, z1, frame="gilt", canvas="canvas", w=.06, d=.045, tint=None, cap_tint=None):
        """額縁の絵"""
        self.loops(x0, x1, z0, z1, [(0, 0), (0, d * .7), (w * .12, d), (w * .35, d * .92), (w * .55, d * .55), (w * .8, d * .62), (w * .92, d * .4),
                                    (w, d * .3)], frame, tint, cap=canvas, cap_tint=cap_tint, uv="unit")

    def sash(self, x0, x1, z0, z1, cols, rows, mat, bar=.028, frame=.055, d=-.06, thick=.04, tint=None):
        """格子の建具。ガラスは別に張る。rows は数か、高さの割合のリスト"""
        hm = self._m(mat)
        for a, b in ((x0, x0 + frame), (x1 - frame, x1)):
            self.rect(a, b, z0, z1, d - thick, d, mat, tint, .004)
        for a, b in ((z0, z0 + frame), (z1 - frame, z1)):
            self.rect(x0, x1, a, b, d - thick, d + .002, hm, tint, .004)
        X0, X1, Z0, Z1 = x0 + frame, x1 - frame, z0 + frame, z1 - frame
        cs = [i / cols for i in range(1, cols)] if np.ndim(cols) == 0 else cols
        rs = [i / rows for i in range(1, rows)] if np.ndim(rows) == 0 else rows
        for k in cs:
            x = X0 + (X1 - X0) * k
            self.rect(x - bar / 2, x + bar / 2, Z0, Z1, d - thick * .8, d - .004, mat, tint, .003)
        for k in rs:
            z = Z0 + (Z1 - Z0) * k
            self.rect(X0, X1, z - bar / 2, z + bar / 2, d - thick * .8, d - .005, hm, tint, .003)


# ------------------------------------------------------------------ 線材
def sweep(m, pts, prof, mat, closed=False, tint=None):
    """水平な折れ線に沿って繰形を通す（角は留め継ぎ）。prof=[(左手側への出, 高さ), ...]
    部屋の回り縁は、上から見て反時計回りに点を並べると内側へ出る"""
    P = np.asarray(pts, float)
    if P.shape[1] == 2:
        P = np.hstack([P, np.zeros((len(P), 1))])
    n = len(P)
    seg = np.roll(P, -1, 0) - P
    T = unit(seg[:, :2])
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    mit = np.empty((n, 2))
    for i in range(n):
        a = N[i - 1] if closed or i > 0 else N[0]
        b = N[i] if closed or i < n - 1 else N[n - 2]
        mit[i] = (a + b) / max(1 + a @ b, .2)
    pr = np.asarray(prof, float)
    V = np.concatenate([np.concatenate([P[i, None, :2] + mit[i] * pr[:, :1], P[i, 2] + pr[:, 1:]], 1) for i in range(n)])
    k = len(pr)
    F = [(i * k + j, ((i + 1) % n) * k + j, ((i + 1) % n) * k + j + 1, i * k + j + 1)
         for i in range(n if closed else n - 1) for j in range(k - 1)]
    m.add(V, F, mat, tint)
    if not closed:
        for i in (0, n - 1):
            m.add(V[i * k:i * k + k], [list(range(k))], mat, tint)


def board(m, a, b, lo, hi, th, mat, tint=None, off=0.0):
    """a→b に沿う、両端が鉛直な板。lo..hi=線からの高さ、th=厚み、off=厚み方向のずれ"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit((b - a) * (1, 1, 0))
    s = np.array([-t[1], t[0], 0.0])
    z = np.array([0, 0, 1.0])
    V = [p + s * (off + k * th / 2) + z * h for p in (a, b) for k, h in ((-1, lo), (1, lo), (1, hi), (-1, hi))]
    m.add(V, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], mat, tint)


def bar(m, a, b, prof, mat, tint=None):
    """a→b に沿って断面 prof=[(横, 高さ), ...] を押し出す（両端は鉛直）"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit((b - a) * (1, 1, 0))
    s = np.array([-t[1], t[0], 0.0])
    V = [p + s * u + np.array([0, 0, h]) for p in (a, b) for u, h in prof]
    n = len(prof)
    m.add(V, [(k, (k + 1) % n, (k + 1) % n + n, k + n) for k in range(n)], mat, tint)
    m.add(V[:n], [list(range(n))], mat, tint)
    m.add(V[n:], [list(range(n))[::-1]], mat, tint)


HANDRAIL = [(-.036, -.145), (.036, -.145), (.04, -.105), (.032, -.095), (.034, -.07), (.056, -.055), (.058, -.03), (.044, -.008),
            (.022, 0), (-.022, 0), (-.044, -.008), (-.058, -.03), (-.056, -.055), (-.034, -.07), (-.032, -.095), (-.04, -.105)]


def balustrade(m, M, a, b, rail, foot, step=.1455, mat="wood", size=.042, tint=None):
    """手すり。a→b は基準線、rail=手すり上端、foot=手すり子の下端の高さ"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    up = np.array([0, 0, 1.0])
    bar(m, a + up * rail, b + up * rail, HANDRAIL, M[mat], tint)
    L = np.linalg.norm((b - a)[:2])
    n = max(1, int(round(L / step)) - 1)
    t = unit((b - a) * (1, 1, 0))
    sl = (b - a)[2] / L
    for i in range(1, n + 1):
        p = a + (b - a) * i / (n + 1)
        m.frame(p, xaxis=t)
        h = size / 2
        z0, z1 = foot, rail - .14
        v = [(x, y, z + sl * x) for z in (z0, z1) for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))]
        m.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], M[mat], m.jitter(.06, .02) if tint is None else tint)
    m.world()


def square_post(m, M, c, prof, mat="wood", tint=None):
    """四角い断面の積み重ね。prof=[(半幅, 高さ), ...]"""
    m.lathe(prof, M[mat], c, square=True, tint=tint)


def newel(m, M, x, y, z0, z1, hw=.1155, mat="wood", drop=False, panel=True):
    """親柱：段々の笠と、縁取りのある胴"""
    square_post(m, M, (x, y, 0), [
        (hw, z0), (hw, z1 - .335), (hw + .012, z1 - .33), (hw + .012, z1 - .312), (hw, z1 - .307), (hw, z1 - .285), (hw + .009, z1 - .28),
        (hw + .009, z1 - .266), (hw, z1 - .26), (hw, z1 - .205), (hw + .02, z1 - .19), (hw + .034, z1 - .155), (hw + .058, z1 - .13),
        (hw + .062, z1 - .115), (hw + .062, z1 - .07), (hw + .05, z1 - .062), (hw + .028, z1 - .04), (hw + .022, z1 - .034),
        (hw + .022, z1 - .012), (hw + .012, z1)], mat)
    if panel:
        for ax in range(4):
            a = ax * math.pi / 2
            n = np.array([math.cos(a), math.sin(a), 0])
            w = Wall(m, M, np.array([x, y, 0]) + n * hw, np.cross(-n, (0, 0, 1)))
            w.loops(-hw + .03, hw - .03, z0 + .10, z1 - .37, [(0, 0), (.004, .006), (.018, .006), (.022, 0)], mat, shade=(1, .8, .7))
    if drop:
        square_post(m, M, (x, y, 0), [(.02, z0 - .075), (hw * .55, z0 - .055), (hw * .8, z0 - .03), (hw * .95, z0)], mat)


def flight(m, M, p, run, side, n, r, t, w, mat="wood", nose=.028, tint=None):
    """踏み段。p=最初の蹴上げの下の角、run=上る向き、side=幅の向き。n=蹴上げの数（最後の1つは踊り場へ上がる）"""
    H = M[mat]
    for i in range(n):
        m.frame(p, xaxis=run, yaxis=side)
        j = m.jitter(.06, .02)
        m.box((i * t, 0, i * r - .02), (i * t + .03, w, (i + 1) * r - .02), H, j * .8 if tint is None else tint)
        if i < n - 1:
            m.box((i * t - nose, 0, (i + 1) * r - .036), ((i + 1) * t + .03, w, (i + 1) * r), H, j if tint is None else tint, .008)
    m.world()


def soffit(m, M, p0, p1, right, w, rows, cols=3, mat="wood", stile=.10):
    """階段の裏の鏡板。p0=下端の左の角（下から見て）、p1=上端の左の角、rows=[(始まり, 終わり), ...]（斜面に沿った長さ）"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    s = Wall(m, M, p0, right, up=p1 - p0)
    cells = []
    for a, b in rows:
        for c in range(cols):
            x0 = stile + (w - stile) * c / cols
            cells.append((x0, x0 + (w - stile) / cols - stile, a, min(b, L - .03)))
    s.framed(0, w, 0, L, cells, mat, 0, deep=.03, w=.04)


# ------------------------------------------------------------------ 曲線の飾り
def scroll(p, x, y, r0, turns=1.25, a0=0.0, n=26, k=.12):
    """渦巻きの点列。p=中心、x,y=面の軸、r0=外の半径"""
    a = np.linspace(0, turns * 2 * math.pi, n)
    r = r0 * np.exp(-k * a)
    return np.asarray(p, float) + np.outer(r * np.cos(a0 + a), x) + np.outer(r * np.sin(a0 + a), y)


def corbel(w, x, z, W=.15, H=.46, D=.2, mat="plaster", tint=None):
    """渦巻きの持ち送り。x=中心、z=上端"""
    s = np.linspace(0, 1, 15)
    prof = [(D * (1 - .80 * k ** .9 + .20 * math.sin(k * 2 * math.pi) * (1 - .3 * k)), -H * .9 * k) for k in s]
    pts = [(0, 0)] + [(max(d, .012), h) for d, h in prof] + [(0, -H * .9)]
    w.on()
    w.m.prism([(x - W / 2, -d, z - .05 + h) for d, h in pts], (W, 0, 0), w._m(mat), tint)
    for k in (-1, 1):                                             # 側面の渦と、正面の縦みぞ
        c = (x + k * (W / 2 + .001), -D * .62, z - .05 - .075)
        w.m.tube(scroll(c, (0, -1, 0), (0, 0, 1), D * .33, 1.6), .0075, w._m(mat), sides=5, tint=tint)
        c = (x + k * (W / 2 + .001), -.055, z - .05 - H * .72)
        w.m.tube(scroll(c, (0, -1, 0), (0, 0, -1), .045, 1.3), .006, w._m(mat), sides=5, tint=tint)
    for k in (-.3, 0, .3):
        w.m.tube([(x + W * k, -d - .002, z - .05 + h) for d, h in prof[1:-1]], .009, w._m(mat), sides=5, tint=tint)
    w.m.world()
    w.rect(x - W / 2 - .02, x + W / 2 + .02, z - .05, z, 0, D + .03, mat, tint, .006)
    w.rect(x - W / 2 - .008, x + W / 2 + .008, z - .065, z - .05, 0, D + .012, mat, tint)


def globe(m, c, r, mat, seg=20):
    a = np.linspace(-math.pi / 2, math.pi / 2, 13)
    m.lathe(np.stack([np.maximum(np.cos(a) * r, 1e-4), np.sin(a) * r], 1), mat, c, seg=seg)


# ------------------------------------------------------------------ 照明
def bracket_pair(w, x, z, gap=.155, r=.072, metal="brass", glass="globe"):
    """丸い灯が2つの壁付け灯"""
    m, M = w.m, w.M
    w.rect(x - .03, x + .03, z - .19, z - .05, 0, .018, metal, None, .008)
    w.on()
    for s in (-1, 1):
        p = catmull([(x, -.02, z - .13), (x + s * .03, -.10, z - .165), (x + s * gap * .72, -.12, z - .15), (x + s * gap, -.12, z - .10)], 8)
        m.tube(p, .0085, M[metal], sides=8)
        m.lathe([(.012, -.105), (.034, -.095), (.03, -.08), (.036, -.07)], M[metal], (x + s * gap, -.12, z), seg=14)
        m.tube(scroll((x + s * .055, -.09, z - .12), (s, 0, 0), (0, 0, -1), .035, 1.2), .005, M[metal], sides=5)
        globe(m, (x + s * gap, -.12, z), r, M[glass])
    m.world()


def bracket_iron(w, x, z, metal="iron_black", glass="glass_shade"):
    """唐草の腕に、下向きのガラス笠を下げた壁付け灯（廊下）"""
    m, M = w.m, w.M
    w.rect(x - .035, x + .035, z - .12, z + .12, 0, .02, metal, None, .008)
    w.on()
    arm = catmull([(x, -.02, z - .06), (x, -.07, z + .07), (x, -.16, z + .10), (x, -.225, z + .03), (x, -.225, z - .02)], 10)
    m.tube(arm, .011, M[metal], sides=8)
    m.tube(scroll((x, -.095, z + .012), (0, 1, 0), (0, 0, 1), .06, 1.7), .008, M[metal], sides=6)
    m.tube(scroll((x, -.175, z + .055), (0, -1, 0), (0, 0, 1), .032, 1.4), .006, M[metal], sides=6)
    c = (x, -.225, z)
    m.lathe([(.012, .0), (.04, -.02), (.05, -.05), (.046, -.075), (.03, -.08)], M[metal], c, seg=16)
    m.lathe([(.034, -.07), (.05, -.085), (.085, -.12), (.094, -.165), (.082, -.20), (.09, -.225), (.106, -.24)], M[glass], c, seg=22)
    m.world()


def bowl_lamp(m, M, x, y, zc, drop=1.0, r=.18, metal="iron_black", glass="glass_shade"):
    """3本の鎖で吊った、溝のある半球ガラスの灯。zc=天井、drop=天井から笠の縁まで"""
    z = zc - drop
    m.lathe([(.055, 0), (.055, -.012), (.03, -.03), (.012, -.05)], M[metal], (x, y, zc), seg=16)
    for k in range(3):
        a = k * 2 * math.pi / 3 + .5
        m.tube([(x + .008 * math.cos(a), y + .008 * math.sin(a), zc - .045), (x + r * .97 * math.cos(a), y + r * .97 * math.sin(a), z)], .0055, M[metal], sides=5)
    m.lathe([(r * .98, -.012), (r * 1.03, -.008), (r * 1.03, .012), (r * .98, .014)], M[metal], (x, y, z), seg=28)
    seg, V, n = 40, [], 9                                          # 溝のある半球
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    for i in range(n):
        f = i / (n - 1) * math.pi / 2 * .97
        rr = r * math.cos(f) * (1 + .035 * np.cos(ang * 10))
        V.append(np.stack([x + rr * np.cos(ang), y + rr * np.sin(ang), np.full(seg, z - r * .92 * math.sin(f))], 1))
    V = np.concatenate(V)
    F = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(n - 1) for j in range(seg)]
    m.add(V, F, M[glass], None, True)
    m.lathe([(.001, -.075), (.012, -.06), (.018, -.045), (.01, -.03), (.022, -.02), (.02, 0)], M[metal], (x, y, z - r * .88), seg=12)


def tulip(m, c, axis, r, L, mat, petals=6):
    """縁が波打つ花形のガラス笠。c=付け根、axis=開く向き"""
    ax = unit(axis)
    u = unit(np.cross(ax, (.3, .8, .5)))
    v = np.cross(ax, u)
    seg, prof = 30, [(.28, 0), (.62, .10), (.88, .30), (.94, .52), (.84, .72), (.92, .88), (1.12, 1.0)]
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = []
    for i, (q, h) in enumerate(prof):
        k = (i / (len(prof) - 1)) ** 3
        rr = r * q * (1 + .12 * k * np.cos(a * petals))
        hh = L * (h + .10 * k * np.cos(a * petals))
        V.append(np.asarray(c, float) + np.outer(rr * np.cos(a), u) + np.outer(rr * np.sin(a), v) + np.outer(hh, ax))
    V = np.concatenate(V)
    F = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(len(prof) - 1) for j in range(seg)]
    m.add(V, F, mat, None, True)


# ------------------------------------------------------------------ 布
def curtain(m, M, a, b, z0, z1, mat, folds=9, amp=.045, tie=None, side=1, lean=.0, seed=0, nz=26, back=None, tint=None):
    """ひだのあるカーテン。a→b が上端の幅。tie=(高さ, くくる側 0=a 1=b, しぼり) で片側へくくる。side=ひだの出る向きの符号"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.random.default_rng(seed)
    t = unit(b - a)
    n = np.array([t[1], -t[0], 0.0]) * side
    W = np.linalg.norm(b - a)
    nu = folds * 10 + 1
    u = np.linspace(0, 1, nu)
    ph = np.interp(u, np.linspace(0, 1, folds + 1), np.cumsum(np.r_[0, r.uniform(.75, 1.25, folds)]) / folds) * 1.0
    P = np.zeros((nz, nu, 3))
    for i, k in enumerate(np.linspace(0, 1, nz)):
        z = z1 + (z0 - z1) * k
        w, off = 1.0, 0.0
        if tie:
            zt, end, sq = tie
            f = np.clip((z1 - z) / (z1 - zt), 0, 1)
            if z >= zt:
                w = 1 - (1 - sq) * (f ** 1.7)
            else:
                g = np.clip((zt - z) / max(zt - z0, 1e-3), 0, 1)
                w = sq + (min(sq * 1.7, .8) - sq) * g ** .6
            off = 0.0 if end == 0 else 1 - w
        A = amp * (.55 + .45 * k) * (1.0 if w > .6 else .85)
        x = (off + u * w) * W
        wave = np.sin(ph * folds * 2 * np.pi) + .35 * np.sin(ph * folds * 4 * np.pi + 1.0 + 2 * k)
        P[i] = a + np.outer(x, t) + np.outer(A * wave + lean * k, n)
        P[i, :, 2] = z + (.012 * np.sin(ph * folds * 2 * np.pi + .6) if i == nz - 1 else 0)
    uv = np.stack(np.broadcast_arrays(u[None] * W * 1.4, np.linspace(z1, z0, nz)[:, None]), -1)
    m.grid(P, M[mat], tint, True, uv=uv)
    return P


def fringe(m, M, a, b, z, L, mat, step=.022, seed=0):
    """房飾り"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.random.default_rng(seed)
    n = int(np.linalg.norm(b - a) / step)
    m.tube([a + (0, 0, z), b + (0, 0, z)], .011, M[mat], sides=6)
    for i in range(n):
        p = a + (b - a) * (i + .5) / n
        h = L * r.uniform(.94, 1.04)
        m.lathe([(.0035, 0), (.007, -.02), (.0065, -h * .45), (.0085, -h), (.001, -h - .004)], M[mat], p + (0, 0, z), seg=6, tint=r.uniform(.75, 1.15))
