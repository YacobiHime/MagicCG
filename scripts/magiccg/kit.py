# -*- coding: utf-8 -*-
"""メッシュ組み立ての道具。

numpy の配列で頂点と面をためて、最後に1つの Blender メッシュにまとめる。
面ごとに tint（色の倍率 RGB）を持てるので、石や瓦を1枚ずつ少し違う色にできる。
"""

import math

import bpy
import numpy as np


def srgb(h):
    """'#RRGGBB' → リニアRGB"""
    h = h.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def catmull(pts, n=8, closed=False):
    """点列を通る滑らかな曲線（Catmull-Rom）"""
    P = np.asarray(pts, float)
    if len(P) < 3:
        return P
    if closed:
        E = np.vstack([P[-1], P, P[0], P[1]])
        m = len(P)
    else:
        E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        m = len(P) - 1
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(m):
        a, b, c, d = E[i], E[i + 1], E[i + 2], E[i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2
                          + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.vstack(out)
    return out if closed else np.vstack([out, P[-1]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Mesh:
    """面をためる入れ物。frame() で置く場所の座標系を切り替えられる"""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.V, self.F, self.mats = [], [], []
        self.nv = 0
        self.R, self.T = np.eye(3), np.zeros(3)
        self.has_normals = False

    # ---- 座標系 ----
    def frame(self, origin=(0, 0, 0), xaxis=(1, 0, 0), yaxis=None, zaxis=(0, 0, 1)):
        """以後の形を、origin を原点・xaxis を X とする座標系で置く"""
        x = unit(xaxis)
        z = np.asarray(zaxis, float)
        z = unit(z - x * (z @ x))
        y = np.cross(z, x) if yaxis is None else unit(yaxis)
        self.R = np.stack([x, y, z], axis=1)
        self.T = np.asarray(origin, float)
        return self

    def world(self):
        self.R, self.T = np.eye(3), np.zeros(3)
        return self

    # ---- 基本 ----
    def mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def add(self, verts, faces, mat, tint=None, smooth=False, uv=None, normals=None):
        """verts: (N,3)  faces: (M,k) の配列  tint: 数 / (M,) / (M,3)  uv: (M,k,2)"""
        v = np.asarray(verts, float) @ self.R.T + self.T
        f = np.asarray(faces, np.int64)
        m = len(f)
        if tint is None:
            t = np.ones((m, 3))
        else:
            t = np.asarray(tint, float)
            if t.ndim == 0:
                t = np.full((m, 3), float(t))
            elif t.ndim == 1 and len(t) == 3 and m != 3:
                t = np.tile(t, (m, 1))
            elif t.ndim == 1:
                t = np.repeat(t[:, None], 3, axis=1)
        nrm = None
        if normals is not None:
            nrm = unit(np.asarray(normals, float) @ self.R.T)
            self.has_normals = True
        self.V.append((v, nrm))
        self.F.append((f + self.nv, self.mi(mat), t, smooth, uv))
        self.nv += len(v)

    def jitter(self, amp=0.08, warm=0.03):
        """1個ごとの色むら（明暗＋わずかな色味）"""
        k = 1 + self.rng.uniform(-amp, amp)
        w = self.rng.uniform(-warm, warm)
        return np.array([k * (1 + w), k, k * (1 - w)])

    # ---- 箱 ----
    def box(self, mn, mx, mat, tint=None, bevel=0.0):
        mn, mx = np.minimum(mn, mx).astype(float), np.maximum(mn, mx).astype(float)
        if bevel <= 0:
            x0, y0, z0 = mn
            x1, y1, z1 = mx
            v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                 (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
            f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
            self.add(v, f, mat, tint)
            return
        b = min(bevel, *(0.49 * (mx - mn)))
        # 角を落とした箱：各面を内側に縮めた24頂点
        c, h = (mn + mx) / 2, (mx - mn) / 2
        V, idx = [], {}
        for ax in range(3):
            for s in (-1, 1):
                a1, a2 = (ax + 1) % 3, (ax + 2) % 3
                for u in (-1, 1):
                    for w in (-1, 1):
                        p = np.zeros(3)
                        p[ax] = s * h[ax]
                        p[a1] = u * (h[a1] - b)
                        p[a2] = w * (h[a2] - b)
                        key = [0, 0, 0]
                        key[ax], key[a1], key[a2] = s, u, w
                        idx[(ax, *key)] = len(V)
                        V.append(c + p)
        F4, F3 = [], []
        for ax in range(3):
            a1, a2 = (ax + 1) % 3, (ax + 2) % 3
            for s in (-1, 1):
                q = []
                for (u, w) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    k = [0, 0, 0]
                    k[ax], k[a1], k[a2] = s, u, w
                    q.append(idx[(ax, *k)])
                F4.append(q if s > 0 else q[::-1])
        for ax in range(3):                      # 稜線の面取り（ax に平行な辺）
            a1, a2 = (ax + 1) % 3, (ax + 2) % 3
            for u in (-1, 1):
                for w in (-1, 1):
                    def g(face_ax, e):
                        k = [0, 0, 0]
                        k[ax], k[a1], k[a2] = e, u, w
                        return idx[(face_ax, *k)]
                    q = [g(a1, -1), g(a1, 1), g(a2, 1), g(a2, -1)]
                    F4.append(q if u * w < 0 else q[::-1])
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    t = [idx[(0, sx, sy, sz)], idx[(1, sx, sy, sz)], idx[(2, sx, sy, sz)]]
                    F3.append(t if sx * sy * sz > 0 else t[::-1])
        if tint is not None and np.ndim(tint) == 1 and len(tint) == 3:
            t4, t3 = np.tile(tint, (len(F4), 1)), np.tile(tint, (len(F3), 1))
        else:
            t4 = t3 = tint
        base = self.nv
        self.add(V, F4, mat, t4)
        # 三角面は同じ頂点を使い回す
        self.F.append((np.asarray(F3) + base, self.mi(mat),
                       np.ones((8, 3)) if t3 is None else np.broadcast_to(np.asarray(t3, float), (8, 3)),
                       False, None))

    def beam(self, a, b, w, d, mat, tint=None, up=(0, 0, 1)):
        """a→b の角材（幅 w＝横、d＝up方向の厚み）"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = unit(b - a)
        up = np.asarray(up, float)
        s = np.cross(t, up)
        if np.linalg.norm(s) < 1e-4:
            s = np.cross(t, (1.0, 0, 0))
        s = unit(s) * w / 2
        n = unit(np.cross(s, t)) * d / 2
        v = [a - s - n, a + s - n, a + s + n, a - s + n, b - s - n, b + s - n, b + s + n, b - s + n]
        f = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        self.add(v, f, mat, tint)

    def poly(self, pts, mat, tint=None, uv=None):
        self.add(pts, [list(range(len(pts)))], mat, tint, uv=None if uv is None else [uv])

    def prism(self, pts, vec, mat, tint=None):
        """平らな多角形を vec だけ押し出した厚板"""
        p = np.asarray(pts, float)
        n = len(p)
        q = p + np.asarray(vec, float)
        self.add(np.vstack([p, q]), [list(range(n))[::-1]], mat, tint)
        base = self.nv - 2 * n
        t = np.ones(3) if tint is None else np.broadcast_to(np.asarray(tint, float), (3,))
        self.F.append((np.array([[i + n for i in range(n)]]) + base, self.mi(mat), t[None, :], False, None))
        self.F.append((np.array([(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]) + base,
                       self.mi(mat), np.tile(t, (n, 1)), False, None))

    # ---- 管・回転体 ----
    def tube(self, pts, r, mat, sides=6, tint=None, smooth=True, flat=1.0, ref=None, caps=True):
        """折れ線に沿った管。r は数か配列。flat<1 で ref 方向につぶれた平鋼になる"""
        P = np.asarray(pts, float)
        keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]
        R = np.broadcast_to(np.asarray(r, float), (len(P),))[keep]
        P = P[keep]
        n = len(P)
        if n < 2:
            return
        T = np.empty_like(P)
        T[1:-1] = P[2:] - P[:-2]
        T[0], T[-1] = P[1] - P[0], P[-1] - P[-2]
        T = unit(T)
        if ref is None:
            m = np.abs(T).mean(axis=0)
            ref = np.eye(3)[int(np.argmin(m))]
        A = unit(np.cross(T, np.asarray(ref, float)))
        B = np.cross(A, T)
        ang = np.linspace(0, 2 * np.pi, sides, endpoint=False) + (np.pi / 4 if sides == 4 else 0)
        c, s = np.cos(ang), np.sin(ang)
        V = P[:, None] + R[:, None, None] * (c[None, :, None] * A[:, None] + flat * s[None, :, None] * B[:, None])
        i = np.arange(n - 1)[:, None] * sides
        k = np.arange(sides)[None]
        k2 = (np.arange(sides)[None] + 1) % sides
        F = np.stack([i + k, i + k2, i + sides + k2, i + sides + k], axis=-1).reshape(-1, 4)
        self.add(V.reshape(-1, 3), F, mat, tint, smooth)
        if caps:
            base = self.nv - n * sides
            tt = np.ones((1, 3)) if tint is None else np.broadcast_to(np.asarray(tint, float).reshape(-1)[:1], (1, 3))
            self.F.append((np.arange(sides)[None, ::-1] + base, self.mi(mat), tt, False, None))
            self.F.append((np.arange(sides)[None] + base + (n - 1) * sides, self.mi(mat), tt, False, None))

    def lathe(self, profile, mat, center=(0, 0, 0), seg=12, tint=None, smooth=True, square=False):
        """profile: [(半径, 高さ), ...] を Z 軸まわりに回した形。square=True で四角錐台の積み重ね"""
        if square:
            seg = 4
            smooth = False
        pr = np.asarray(profile, float)
        ang = np.linspace(0, 2 * np.pi, seg, endpoint=False) + (np.pi / 4 if square else 0)
        k = math.sqrt(2) if square else 1.0
        V = np.stack([pr[:, None, 0] * k * np.cos(ang), pr[:, None, 0] * k * np.sin(ang),
                      np.repeat(pr[:, None, 1], seg, 1)], axis=-1).reshape(-1, 3) + np.asarray(center, float)
        n = len(pr)
        i = np.arange(n - 1)[:, None] * seg
        a = np.arange(seg)[None]
        b = (a + 1) % seg
        F = np.stack([i + a, i + b, i + seg + b, i + seg + a], axis=-1).reshape(-1, 4)
        self.add(V, F, mat, tint, smooth)
        base = self.nv - n * seg
        t1 = np.ones((1, 3)) if tint is None else np.broadcast_to(np.asarray(tint, float), (1, 3))
        self.F.append((np.arange(seg)[None, ::-1] + base, self.mi(mat), t1, False, None))
        self.F.append((np.arange(seg)[None] + base + (n - 1) * seg, self.mi(mat), t1, False, None))

    def grid(self, P, mat, tint=None, smooth=True, uv=None):
        """P: (rows, cols, 3) の格子面"""
        P = np.asarray(P, float)
        r, c = P.shape[:2]
        i = np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None]
        F = np.stack([i, i + 1, i + c + 1, i + c], axis=-1).reshape(-1, 4)
        fuv = None
        if uv is not None:
            fuv = np.asarray(uv, float).reshape(-1, 2)[F]
        self.add(P.reshape(-1, 3), F, mat, tint, smooth, uv=fuv)

    def stamp(self, V0, F0, pos, X, Y, Z, scale, mat, tint=None, uv0=None, smooth=False, normals=None):
        """同じ小さな形（葉・石）を多数並べる。V0:(k,3) F0:(m,j) / pos,X,Y,Z:(n,3) scale:(n,)
        tint は1個ごと (n,) か (n,3)"""
        V0, F0 = np.asarray(V0, float), np.asarray(F0, np.int64)
        n, k, m = len(pos), len(V0), len(F0)
        if n == 0:
            return
        s = np.broadcast_to(np.asarray(scale, float), (n,))[:, None, None]
        V = pos[:, None] + s * (V0[None, :, 0:1] * X[:, None] + V0[None, :, 1:2] * Y[:, None]
                                + V0[None, :, 2:3] * Z[:, None])
        F = (F0[None] + np.arange(n)[:, None, None] * k).reshape(-1, F0.shape[1])
        t = None
        if tint is not None:
            t = np.asarray(tint, float)
            if t.ndim == 1:
                t = np.repeat(t[:, None], 3, 1)
            t = np.repeat(t, m, axis=0)
        fuv = None
        if uv0 is not None:
            fuv = np.tile(np.asarray(uv0, float)[F0], (n, 1, 1))
        nn = None if normals is None else np.repeat(normals, k, axis=0)
        self.add(V.reshape(-1, 3), F, mat, t, smooth, uv=fuv, normals=nn)

    # ---- 出力 ----
    def to_mesh(self, name):
        old = bpy.data.meshes.get(name)
        if old and old.users == 0:
            bpy.data.meshes.remove(old)
        me = bpy.data.meshes.new(name)
        V = np.vstack([v for v, _ in self.V])
        loops, starts, mats, tints, smooths, uvs = [], [], [], [], [], []
        pos = 0
        any_uv = any(f[4] is not None for f in self.F)
        for f, mi, t, sm, uv in self.F:
            m, k = f.shape
            loops.append(f.reshape(-1))
            starts.append(pos + np.arange(m) * k)
            pos += m * k
            mats.append(np.full(m, mi))
            tints.append(t)
            smooths.append(np.full(m, sm))
            if any_uv:
                uvs.append(np.zeros((m * k, 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2))
        loops, starts = np.concatenate(loops), np.concatenate(starts)
        me.vertices.add(len(V))
        q = 2048 if self.has_normals else 8192               # 端数を丸めて .blend の圧縮を効かせる（葉 0.5mm・他 0.1mm）
        me.vertices.foreach_set("co", (np.round(V * q) / q).astype(np.float32).ravel())
        me.loops.add(len(loops))
        me.loops.foreach_set("vertex_index", loops.astype(np.int32))
        me.polygons.add(len(starts))
        me.polygons.foreach_set("loop_start", starts.astype(np.int32))
        for mt in self.mats:
            me.materials.append(mt)
        me.polygons.foreach_set("material_index", np.concatenate(mats).astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.concatenate(smooths).astype(bool))
        if any_uv:
            me.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.concatenate(uvs).astype(np.float32).ravel())
        t = np.round(np.vstack(tints) * 64) / 64
        at = me.attributes.new("tint", "FLOAT_COLOR", "FACE")
        at.data.foreach_set("color", np.hstack([t, np.ones((len(t), 1))]).astype(np.float32).ravel())
        me.update(calc_edges=True)
        me.validate()
        if self.has_normals:
            N = np.vstack([np.zeros_like(v) if n is None else n for v, n in self.V])
            me.normals_split_custom_set_from_vertices(N.astype(np.float32))
        return me

    def to_object(self, name, coll, parent=None, location=(0, 0, 0)):
        ob = bpy.data.objects.new(name, self.to_mesh(name))
        ob.location = location
        coll.objects.link(ob)
        if parent is not None:
            ob.parent = parent
        return ob


def collection(name, scene=None, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or (scene or bpy.context.scene).collection).children.link(c)
    return c

