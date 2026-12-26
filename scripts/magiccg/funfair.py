# -*- coding: utf-8 -*-
"""社木のはずれの廃遊園地（地図の「35万㎡」＝一辺およそ 592 m）。

観覧車・ジェットコースター・メリーゴーランドなどが、さびて草にうもれている。形はすべて推定。正面の門は南（-y）。
"""

import math

import numpy as np

from . import homes, street
from . import townmap as tm
from .grove import WINTER
from .homes import Face, awning, box_house, faces, roof
from .kit import catmull, srgb, unit
from .landmarks import LIFT, flat, half, lot, oval, tufts
from .park import bench, lamp, litter
from .plants import grass_blades, seed_heads
from .townkit import disc, inside, make, near, put, sheet
from .world import smooth

HALF = 296.0
WHEEL, RADIUS, HUB = np.array([-140.0, 110.0]), 30.0, 35.0
CAROUSEL, CUPS, CASTLE, SWING, KART = (np.array(p, float) for p in ((-72, -72), (72, -112), (0, 84), (-52, 196), (-200, -150)))
# ジェットコースターの線路（場所の座標と高さ）。ひとまわりしてもどる
COASTER = [(70, -50, 2.6), (110, -50, 2.6), (150, -50, 4.5), (196, -50, 19), (236, -48, 31), (264, -26, 33), (270, 20, 25), (262, 62, 7), (254, 100, 3.4), (240, 140, 15), (206, 170, 21), (166, 164, 12), (142, 128, 4.2),
           (132, 88, 12), (152, 50, 17), (190, 40, 10), (214, 70, 5.5), (200, 108, 9), (160, 116, 14), (112, 122, 6), (82, 158, 12), (52, 178, 15), (30, 150, 9), (32, 100, 5), (42, 50, 10), (38, 0, 7), (46, -38, 3.4)]
AVENUE = [(-9, -300), (9, -300), (9, -176), (-9, -176)]
FADE = [srgb(k) for k in ("#B0564A", "#5F8794", "#C2A35A", "#7C9A74", "#B98A86", "#8A7F98", "#C9C0AC")]


def worn(m, col, k=.12):
    """色あせた塗装"""
    return np.array(col) * m.rng.uniform(1 - k, 1 + k) * m.rng.uniform(.96, 1.04, 3)


def loop(P, k=12):
    """点を通る、閉じたなめらかな線"""
    n = len(P)
    return catmull([*P[-2:], *P, *P[:2]], k)[2 * k:(2 + n) * k + 1]


def wheel(m, T):
    """観覧車。輪の面は南を向く"""
    x0, y0 = WHEEL
    a = half(1, 96)
    ring = lambda R, y: np.column_stack([x0 + R * np.cos(a), np.full(97, y0 + y), HUB + R * np.sin(a)])
    n = 24
    for y in (-1.7, 1.7):
        for R, t in ((RADIUS, .17), (RADIUS - 2.4, .12), (9.0, .09)):
            m.tube(ring(R, y), t, T["rust"], 7, tint=(1.15, .95, .85), caps=False)
        for i in range(n * 2):                            # 輪のすじかい
            t0, t1 = i / (n * 2) * 2 * math.pi, (i + 1) / (n * 2) * 2 * math.pi
            r0, r1 = (RADIUS, RADIUS - 2.4) if i % 2 else (RADIUS - 2.4, RADIUS)
            m.rod((x0 + r0 * math.cos(t0), y0 + y, HUB + r0 * math.sin(t0)), (x0 + r1 * math.cos(t1), y0 + y, HUB + r1 * math.sin(t1)), .055, T["rust"], 5)
        for i in range(n):
            t = i / n * 2 * math.pi
            m.rod((x0 + 1.2 * math.cos(t + .5), y0 + y, HUB + 1.2 * math.sin(t + .5)), (x0 + RADIUS * math.cos(t), y0 + y, HUB + RADIUS * math.sin(t)), .07, T["steel"], 5, tint=(.95, .82, .74))
    for i in range(n * 2):
        t = i / (n * 2) * 2 * math.pi
        for R in (RADIUS, RADIUS - 2.4):
            m.rod((x0 + R * math.cos(t), y0 - 1.7, HUB + R * math.sin(t)), (x0 + R * math.cos(t), y0 + 1.7, HUB + R * math.sin(t)), .05, T["rust"], 5)
    m.tube([(x0, y0 - 5.0, HUB), (x0, y0 + 5.0, HUB)], 1.1, T["rust"], 18, tint=.9)
    for s in (-1, 1):
        disc(m, (x0, y0 + s * 1.95, HUB), (0, s, 0), 3.2, T["paint"], np.array(FADE[2]) * .8)
        for g in (-1, 1):                                 # 脚
            top, foot = np.array([x0, y0 + s * 4.4, HUB]), np.array([x0 + g * 14.0, y0 + s * 7.5, -.3])
            for o in (-.8, .8):
                m.rod(top + (o, 0, 0), foot + (o, 0, 0), .26, T["steel"], 10, tint=(.92, .84, .78))
            for i in range(12):
                p, q = top + (foot - top) * i / 12, top + (foot - top) * (i + 1) / 12
                k = 1 if i % 2 else -1
                m.rod(p + (k * .8, 0, 0), q - (k * .8, 0, 0), .07, T["rust"], 5)
            m.box(foot - (1.8, 1.5, .6), foot + (1.8, 1.5, .9), T["conc"], .8)
        m.rod((x0 - 7.4, y0 + s * 6.0, HUB * .47), (x0 + 7.4, y0 + s * 6.0, HUB * .47), .18, T["steel"], 8, tint=(.92, .84, .78))
    for i in range(n):                                    # ゴンドラ。いくつかは落ちている
        if i in (4, 13, 17):
            continue
        t = i / n * 2 * math.pi
        p = np.array([x0 + RADIUS * math.cos(t), y0, HUB + RADIUS * math.sin(t)])
        k = worn(m, FADE[i % 6])
        tilt = .5 if i == 9 else m.rng.normal(0, .04)
        m.frame(p, (math.cos(tilt), 0, math.sin(tilt)), None, (-math.sin(tilt), 0, math.cos(tilt)))
        m.rod((0, -1.8, 0), (0, 1.8, 0), .06, T["rust"], 6)
        for y in (-1.0, 1.0):
            m.rod((0, y, 0), (0, y, -.75), .05, T["rust"], 5)
        m.lathe([(.95, -3.0), (1.18, -2.75), (1.22, -2.0)], T["paint"], (0, 0, 0), 10, tint=k)
        m.lathe([(1.18, -2.0), (1.12, -1.15)], T["pane"], (0, 0, 0), 10, tint=(.1, .5, .5))
        m.lathe([(1.30, -1.15), (1.05, -.88), (.3, -.70), (0, -.66)], T["paint"], (0, 0, 0), 10, tint=k * .85)
        m.lathe([(.0, -3.0), (.95, -3.0)], T["steel_dark"], (0, 0, 0), 10)
        for u in range(5):
            q = u / 5 * 2 * math.pi
            m.rod((1.2 * math.cos(q), 1.2 * math.sin(q), -2.0), (1.14 * math.cos(q), 1.14 * math.sin(q), -1.1), .04, T["paint"], 4, tint=k * .85)
    m.world()
    m.box((x0 - 9, y0 - 6, -.3), (x0 + 9, y0 + 6, .9), T["conc"], .82, .03)
    for i in range(4):
        m.box((x0 - 4, y0 - 6.4 - i * .4, -.3), (x0 + 4, y0 - 6 - i * .4, .9 - (i + 1) * .2), T["conc"], .85)
    lying = WHEEL + (17, -9)                              # 落ちたゴンドラ
    m.frame((*lying, 1.05), (0, 0, 1), None, (1, .3, 0))
    m.lathe([(.0, -1.2), (.95, -1.2), (1.18, -.95), (1.22, -.2)], T["paint"], (0, 0, 0), 10, tint=FADE[0])
    m.lathe([(1.30, .65), (1.05, .92), (.3, 1.10), (0, 1.14)], T["paint"], (0, 0, 0), 10, tint=np.array(FADE[0]) * .8)
    m.world()


def coaster(m, T):
    """ジェットコースター。白くぬられていた鉄の線路がさびている"""
    C = loop([np.array(p, float) for p in COASTER], 14)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    s = np.arange(0, d[-1], 1.6)
    P = np.column_stack([np.interp(s, d, C[:, i]) for i in range(3)])
    t = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    k = (np.roll(t, -1, 0) - np.roll(t, 1, 0)) / 3.2      # 曲がりに合わせて、線路を内がわへかたむける
    side = unit(np.column_stack([t[:, 1], -t[:, 0], np.zeros(len(t))]))
    turn = np.einsum("ij,ij->i", k, side) * 2 * np.maximum(35 - P[:, 2], 4)
    h = np.hanning(15)
    turn = np.convolve(np.pad(turn, 7, mode="wrap"), h / h.sum(), "valid")
    b = np.clip(np.arctan(turn), -1.05, 1.05)[:, None]
    up = np.cross(side, t)
    S_, U = side * np.cos(b) - up * np.sin(b), up * np.cos(b) + side * np.sin(b)
    ring = lambda Q: np.vstack([Q, Q[:1]])
    for o in (-.55, .55):
        m.tube(ring(P + S_ * o), .075, T["steel"], 7, tint=(1.0, .82, .70), caps=False)
    m.tube(ring(P - U * .75), .21, T["steel"], 9, tint=(1.05, .96, .90), caps=False)
    for i in range(len(P)):
        for o in (-.55, .55):
            m.rod(P[i] + S_[i] * o, P[i] - U[i] * .70, .045, T["rust"], 4)
        if i % 2 == 0:
            m.rod(P[i] - S_[i] * .55, P[i] + S_[i] * .55, .04, T["rust"], 4)
    pil = (1.02, .93, .86)
    for i in range(0, len(P), 6):                         # 支柱
        z = P[i, 2] - .9
        if z < 1.2:
            continue
        p, q = P[i] - U[i] * .85, side[i]
        others = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        low = (others < 2.6) & (P[:, 2] < P[i, 2] - 3)    # 下を通る線路はよける
        if low.any():
            continue
        if z < 9:
            m.rod((p[0], p[1], -.2), p, .17, T["steel"], 8, tint=pil)
            continue
        w_ = z * .15
        L = [np.array([p[0], p[1], 0]) + q * g * w_ for g in (-1, 1)]
        for g in L:
            m.rod((g[0], g[1], -.2), p, .19, T["steel"], 8, tint=pil)
        n = int(z / 5)
        for j in range(n):
            f0, f1 = j / n, (j + 1) / n
            A = [g + (p - g) * f0 for g in L] + [g + (p - g) * f1 for g in L]
            m.rod(A[2], A[3], .07, T["steel"], 5, tint=pil)
            m.rod(A[j % 2], A[3 - j % 2], .055, T["rust"], 5)
    # 乗り場と、登り坂に止まったままの車
    m.block((74, -56.5, -.2), (108, -51.3, 1.9), T["conc"], T["conc"], .85)
    m.block((74, -48.7, -.2), (108, -43.5, 1.9), T["conc"], T["conc"], .85)
    for x in np.arange(76, 108, 6):
        for y in (-55.8, -44.2):
            m.rod((x, y, 1.9), (x, y, 6.2), .10, T["steel"], 7, tint=pil)
    roof(m, T, 74, -57, 108, -43, 6.2, "gable", .35, .5, "metal_roof", "x", "metal_roof", tint=(.72, .42, .36))
    m.box((82, -57.6, 4.4), (100, -57.3, 6.0), T["sign"], srgb("#8E4A40"), .02)
    m.text("ジェットコースター", (91, -57.62, 4.8), (1, 0, 0), (0, 0, 1), 1.2, T["sign"], (.80, .74, .60), align=.5)
    i0 = int(np.argmin(np.linalg.norm(P - np.array([208, -50, 23]), axis=1)))
    for j in range(4):
        i = i0 + j * 2
        m.frame(P[i] + U[i] * .15, S_[i], t[i], U[i])
        m.box((-.78, -1.25, .05), (.78, 1.25, .55), T["gloss"], np.array(FADE[0]) * .8, .08)
        for y in (-.55, .45):
            m.box((-.66, y - .1, .5), (.66, y + .12, 1.25), T["gloss"], (.10, .10, .12), .05)
    m.world()


def horse(m, T, col):
    """木馬。+x が前、背中の高さがおよそ .2"""
    m.tube([(-.62, 0, .02), (-.45, 0, .06), (-.1, 0, 0), (.25, 0, .02), (.5, 0, .10)], [.10, .21, .19, .22, .14], T["paint"], 9, tint=col)
    m.tube([(.42, 0, .12), (.62, 0, .42), (.72, 0, .66)], [.16, .12, .10], T["paint"], 8, tint=col)
    m.tube([(.68, 0, .70), (.86, 0, .60), (.98, 0, .50)], [.11, .09, .055], T["paint"], 8, tint=col)
    m.tube([(.40, 0, .32), (.56, 0, .60), (.62, 0, .80)], [.05, .06, .04], T["paint"], 5, tint=np.array(col) * .5)
    m.tube([(-.62, 0, .08), (-.82, 0, .02), (-.90, 0, -.30)], [.05, .06, .02], T["paint"], 5, tint=np.array(col) * .5)
    for x, y, f in ((.40, .10, .30), (.40, -.10, .12), (-.48, .10, -.12), (-.48, -.10, -.28)):
        m.tube([(x, y, -.08), (x + f * .7, y, -.38), (x + f * .5, y, -.72)], [.075, .05, .035], T["paint"], 6, tint=col)
    m.box((-.18, -.215, .06), (.14, .215, .24), T["paint"], FADE[0], .04)


def carousel(m, T):
    o = (*CAROUSEL, 0)
    r = m.rng
    m.lathe([(9.4, -.3), (9.4, .55), (0, .55)], T["fence_wood"], o, 40, tint=(.62, .52, .45), smooth=False)
    m.lathe([(2.2, .55), (2.2, 5.2)], T["paint"], o, 16, tint=FADE[4], smooth=False)
    for i in range(16):
        a = i / 16 * 2 * math.pi
        p = CAROUSEL + 2.25 * np.array([math.cos(a), math.sin(a)])
        m.rod((*p, .55), (*p, 5.2), .09, T["paint"], 6, tint=FADE[2])
    n = 20                                                # しま模様の屋根
    for i in range(n):
        a0, a1 = i / n * 2 * math.pi, (i + 1) / n * 2 * math.pi
        col = FADE[0] if i % 2 else FADE[6]
        ring = lambda R, z: [(CAROUSEL[0] + R * math.cos(a), CAROUSEL[1] + R * math.sin(a), z) for a in (a0, a1)]
        A, B, C, D = ring(9.8, 5.0), ring(5.5, 6.5), ring(1.0, 9.0), ring(9.8, 4.2)
        m.quad([*A, *B[::-1]], T["paint"], worn(m, col))
        m.quad([*B, *C[::-1]], T["paint"], worn(m, col))
        m.quad([*D, *A[::-1]], T["paint"], worn(m, FADE[2]))
        m.add([D[0], D[1], ((D[0][0] + D[1][0]) / 2, (D[0][1] + D[1][1]) / 2, 3.6)], [(0, 2, 1)], T["paint"], worn(m, col))
    m.lathe([(1.0, 9.0), (.5, 9.3), (.6, 9.8), (.2, 10.2), (.05, 11.6)], T["paint"], o, 12, tint=FADE[2])
    for i in range(12):
        a = i / 12 * 2 * math.pi
        for R, g in ((7.9, 0), (5.2, .26)):
            p = CAROUSEL + R * np.array([math.cos(a + g), math.sin(a + g)])
            m.rod((*p, .55), (*p, 5.1), .035, T["steel"], 6, tint=(1.0, .85, .55))
            if r.random() < .84:
                t = a + g + math.pi / 2
                m.frame((*p, 1.55 + .35 * math.sin(i * 2.1 + R)), (math.cos(t), math.sin(t), 0))
                horse(m, T, worn(m, (FADE[6], (.62, .58, .54), FADE[4], (.42, .34, .30))[int(r.integers(0, 4))]))
                m.world()


def cups(m, T):
    o = (*CUPS, 0)
    m.lathe([(11, -.3), (11, .35), (0, .35)], T["conc"], o, 48, tint=.85, smooth=False)
    for i in range(8):
        a = i / 8 * 2 * math.pi
        p = CUPS + 7.2 * np.array([math.cos(a), math.sin(a)])
        k = worn(m, FADE[i % 6])
        m.lathe([(1.75, .35), (1.85, .42), (1.0, .50), (.9, .52)], T["paint"], (*p, 0), 24, tint=FADE[6])
        m.lathe([(.85, .5), (1.25, .75), (1.45, 1.35), (1.42, 1.42), (1.34, 1.35), (1.1, .85), (0, .80)], T["paint"], (*p, 0), 24, tint=k)
        m.lathe([(.08, .8), (.08, 1.35), (.42, 1.38), (.42, 1.43), (0, 1.43)], T["steel"], (*p, 0), 14, tint=(1.0, .85, .7))
        b = a * 2.3
        u = np.array([math.cos(b), math.sin(b)])
        m.tube([(*(p + u * R), z) for R, z in ((1.38, 1.25), (1.78, 1.22), (1.80, .95), (1.36, .85))], .07, T["paint"], 6, tint=k)
    m.lathe([(.9, .35), (.7, 1.6), (1.1, 1.9), (1.2, 2.6), (.4, 3.0), (.15, 3.6), (0, 3.6)], T["paint"], o, 20, tint=FADE[2])


def castle(m, T):
    """お城の形をした、鏡の迷路"""
    x0, y0 = CASTLE
    wall, trim = (.92, .78, .77), np.array(FADE[5]) * .9
    m.block((x0 - 15, y0 - 9, -.5), (x0 + 15, y0 + 11, 9.0), T["conc_white"], T["roof_flat"], wall)
    for f in faces(x0 - 15, y0 - 9, x0 + 15, y0 + 11):
        for u in np.arange(.6, f.L, 1.9):                 # 胸壁
            f.box(m, u - .5, u + .5, 9.0, 10.1, -.4, .1, T["conc_white"], wall)
        f.box(m, 0, f.L, 8.6, 9.0, 0, .16, T["paint"], trim)
    for x, y, a, h, t in ((-15, -9, 2.6, 13, 6), (15, -9, 2.6, 13, 6), (-15, 11, 2.6, 15, 6), (15, 11, 2.6, 15, 6), (-5, 3, 3.4, 20, 9), (6, 4, 2.8, 24, 9)):
        o = (x0 + x, y0 + y, 0)
        m.lathe([(a, -.5), (a, h), (a + .35, h + .5), (a + .35, h + 1.4), (a, h + 1.4)], T["conc_white"], o, 14, tint=wall, smooth=False)
        m.lathe([(a + .7, h + 1.3), (a * .55, h + 1.3 + t * .45), (.05, h + 1.3 + t)], T["slate"], o, 14, tint=(.55, .62, .86) if x < 10 else (.90, .52, .50), smooth=False)
        m.rod((*o[:2], h + 1.2 + t), (*o[:2], h + 3.4 + t), .05, T["rust"], 5)
        for z in np.arange(4, h - 1, 4.2):
            b = -math.pi / 2 + (.5 if x < 0 else -.5) * (abs(x) > 10)
            f = Face(*(tuple(np.array(o[:2]) + a * .96 * np.array([math.cos(b), math.sin(b)]) + g * .45 * np.array([-math.sin(b), math.cos(b)])) for g in (-1, 1)))
            Q = [(.0, 0), (.9, 0), (.9, 1.2), (.45, 1.75), (0, 1.2)]
            m.poly([f.p(u, z + v, .16) for u, v in Q], T["black"])
    F = Face((x0 - 15, y0 - 9), (x0 + 15, y0 - 9))
    Q = [(15 + 2.4 * math.cos(a), 3.0 + 2.4 * math.sin(a)) for a in np.linspace(0, math.pi, 13)]
    m.poly([F.p(12.6, 0, .03), F.p(17.4, 0, .03), *(F.p(u, z, .03) for u, z in Q)], T["black"])
    m.tube([F.p(17.4, 0, .1), *(F.p(u, z, .1) for u, z in Q), F.p(12.6, 0, .1)], .28, T["paint"], 7, tint=trim)
    F.box(m, 9.4, 20.6, 5.9, 7.7, .02, .35, T["sign"], srgb("#5A4A72"), .03)
    m.text("ミラーハウス", F.p(15, 6.3, .37), (1, 0, 0), (0, 0, 1), 1.25, T["sign"], (.82, .74, .56), align=.5)
    for u in (4.6, 8, 22, 25.4):
        m.poly([F.p(u + a, 3.4 + b, .03) for a, b in ((-.6, 0), (.6, 0), (.6, 1.9), (0, 2.7), (-.6, 1.9))], T["black"])
        m.tube([F.p(u + a, 3.4 + b, .07) for a, b in ((-.6, 0), (.6, 0), (.6, 1.9), (0, 2.7), (-.6, 1.9), (-.6, 0))], .10, T["paint"], 5, tint=trim, smooth=False)


def swing(m, T):
    """空中ブランコ"""
    o = (*SWING, 0)
    m.lathe([(4.5, -.3), (4.5, .5), (0, .5)], T["conc"], o, 32, tint=.85, smooth=False)
    m.lathe([(.9, .5), (.75, 9.5), (1.6, 11.0)], T["paint"], o, 16, tint=FADE[1])
    for i in range(24):
        a0, a1 = i / 24 * 2 * math.pi, (i + 1) / 24 * 2 * math.pi
        P = lambda R, z: [(SWING[0] + R * math.cos(a), SWING[1] + R * math.sin(a), z) for a in (a0, a1)]
        k = worn(m, FADE[1] if i % 2 else FADE[6])
        m.quad([*P(7.2, 11.4), *P(1.0, 13.6)[::-1]], T["paint"], k)
        m.quad([*P(7.2, 10.4), *P(7.2, 11.4)[::-1]], T["paint"], worn(m, FADE[2]))
        m.quad([*P(1.0, 10.8), *P(7.2, 10.4)[::-1]][::-1], T["paint"], k * .7)
        if m.rng.random() < .8:
            p = np.array(P(6.7, 10.5)[0])
            q = p + (*(m.rng.normal(0, .12, 2)), -6.6)
            for g in (-.2, .2):
                m.rod(p + (g, 0, 0), q + (g, 0, 0), .012, T["rust"], 3)
            m.box(q - (.26, .22, .05), q + (.26, .22, .02), T["paint"], FADE[i % 5])
            m.box(q + (-.26, .18, 0), q + (.26, .24, .5), T["paint"], FADE[i % 5])
    m.lathe([(1.0, 13.6), (.4, 14.3), (.05, 15.8)], T["paint"], o, 12, tint=FADE[2])


def entrance(m, T, M):
    """正面の門と切符売り場。文字がひとつ落ちている"""
    y = -286.0
    wall = (.90, .84, .76)
    for s in (-1, 1):
        x = s * 13.0
        m.lathe([(3.1, -.5), (3.1, 11), (3.5, 11.6), (3.5, 12.6), (3.1, 12.6)], T["conc_white"], (x, y, 0), 14, tint=wall, smooth=False)
        m.lathe([(3.9, 12.5), (2.0, 15.5), (.05, 19)], T["slate"], (x, y, 0), 14, tint=(.90, .52, .48) if s < 0 else (.55, .66, .84), smooth=False)
        m.rod((x, y, 19), (x, y, 21.5), .05, T["rust"], 5)
        a, b = sorted((s * 16.5, s * 31))
        box_house(m, T, a, y - 2, b, y + 3, -.3, 3.6, "conc_white", wall)  # 切符売り場
        roof(m, T, a, y - 2, b, y + 3, 3.6, "hip", .5, .7, "slate", tint=(.80, .56, .52))
        F = Face((a, y - 2), (b, y - 2))
        for i in range(4):
            u = F.L * (i + .5) / 4
            F.pane(m, u - .9, u + .9, 1.1, 2.4, .03, T["pane"] if (i + s) % 3 else T["black"], (.05, .5, .5))
            F.box(m, u - 1.1, u + 1.1, .95, 1.08, 0, .45, T["steel"], (.95, .84, .74))
            F.box(m, u - .8, u + .8, 2.65, 3.15, 0, .08, T["sign"], srgb("#8E4A40"), .01)
            m.text("きっぷ", F.p(u, 2.76, .09), (1, 0, 0), (0, 0, 1), .34, T["sign"], (.82, .76, .62), align=.5)
    t = np.linspace(0, math.pi, 25)                       # 門の上のアーチ
    for g, z in ((-.9, 0), (.9, 0), (-.9, 2.7), (.9, 2.7)):
        m.tube(np.column_stack([10.6 * np.cos(t), np.full(25, y + g), 7.6 + z + 3.2 * np.sin(t)]), .16, T["steel"], 7, tint=(1.0, .85, .75))
    for i in range(24):
        for g in (-.9, .9):
            p = [np.array([10.6 * math.cos(t[k]), y + g, 7.6 + 3.2 * math.sin(t[k])]) for k in (i, i + 1)]
            m.rod(p[0], p[1] + (0, 0, 2.7), .05, T["rust"], 4)
    for i in range(24):                                   # 文字のうしろの板
        p = [(10.6 * math.cos(t[k]), y - 1.08, 7.75 + 3.2 * math.sin(t[k])) for k in (i + 1, i)]
        m.quad([*p, *((a, b, c + 2.4) for a, b, c in p[::-1])], T["paint"], worn(m, FADE[6], .05))
    name = "やしろぎ遊園地"
    for i, ch in enumerate(name):
        q = math.pi * (.80 - .60 * i / (len(name) - 1))
        gone = ch == "園"                                 # はがれた文字は、あとだけが残る
        m.text(ch, (10.6 * math.cos(q), y - (1.09 if gone else 1.20), 8.0 + 3.2 * math.sin(q)), (1, 0, 0), (0, 0, 1), 1.9, T["paint" if gone else "sign"], (.50, .45, .38) if gone else worn(m, (.42, .07, .06)), align=.5)
    m.frame((4.6, y - 6.5, .12), (.8, .6, 0), None, (0, 0, 1))
    m.text("園", (0, 0, .0), (1, 0, 0), (0, 1, 0), 2.1, T["sign"], (.42, .07, .06), align=.5)
    m.world()
    for x in np.arange(-9, 9.1, 3.0):                     # 入口の柵と回転の棒
        m.box((x - .22, y - .9, -.2), (x + .22, y + .9, 1.1), T["steel"], (.95, .82, .72), .03)
        if x < 8:
            for z in (.45, .75, 1.0):
                m.rod((x + .2, y, z), (x + 2.8, y, z), .03, T["rust"], 5)
    for x in (-6, 0, 6):                                  # 立入禁止の柵
        homes.fence_bar(m, T, (x - 2.9, y - 3.6), (x + 2.9, y - 3.6), 1.9, "rust", .3)
    m.box((-1.5, y - 3.75, .9), (1.5, y - 3.70, 1.6), T["sign"], (.86, .84, .76))
    m.text("立入禁止", (0, y - 3.76, 1.07), (1, 0, 0), (0, 0, 1), .52, T["sign"], (.45, .04, .03), align=.5)


STALLS = [("やきそば", 0), ("ソフトクリーム", 4), ("射的", 1), ("おみやげ", 3), ("ジュース", 2), ("たこやき", 0), ("わたあめ", 4), ("くじ", 5), ("アイス", 1), ("輪投げ", 3)]


def stall(m, T, x, y, turn, name, col):
    m.frame((x, y, 0), (math.cos(turn), math.sin(turn), 0))
    k = worn(m, FADE[col])
    box_house(m, T, -2.6, 0, 2.6, 3.2, -.2, 2.9, "conc_white", worn(m, (.86, .80, .72)))
    F = Face((-2.6, 0), (2.6, 0))
    if m.rng.random() < .6:
        homes.front(m, T, F, .3, 4.9, 1.0, 2.4, "shutter")
    else:
        F.pane(m, .3, 4.9, 1.0, 2.4, .02, T["black"])
    F.box(m, .2, 5.0, .92, 1.02, 0, .5, T["fence_wood"], (.7, .6, .5))
    awning(m, T, F, 0, 5.2, 2.75, 1.5, k, np.array(FADE[6]) * .95, .5)
    F.box(m, .3, 4.9, 2.85, 3.65, 0, .12, T["sign"], k * .8, .02)
    m.text(name, F.p(2.6, 3.03, .13), (1, 0, 0), (0, 0, 1), min(.52, 4.2 / len(name)), T["sign"], (.86, .82, .70), align=.5)
    roof(m, T, -2.6, 0, 2.6, 3.2, 2.9, "hip", .3, .25, "metal_roof", tint=k)
    m.world()


def blocked(x, y, pad=0.0):
    """木を植えない所"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    hit = (np.abs(x) < 11 + pad) & (y < -170) | (y < -270)
    hit |= np.hypot(x, y + 150) < 36 + pad
    for c, R in ((WHEEL, 20), (CAROUSEL, 14), (CUPS, 15), (CASTLE, 24), (SWING, 11)):
        hit |= np.hypot(x - c[0], y - c[1]) < R + pad
    hit |= (np.abs(x - WHEEL[0]) < 34) & (np.abs(y - WHEEL[1]) < 6)
    C = loop([np.array(p, float) for p in COASTER], 5)[:, :2]
    hit |= near(C, np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape) < 4.5 + pad
    hit |= (x > 70) & (x < 112) & (y > -62) & (y < -38)
    return hit | (np.abs(np.hypot((x - KART[0]) / 62, (y - KART[1]) / 40) - 1) < .17)


# 園内の道：点と半幅
PATHS = [([(-24, -132), (-46, -105), (-62, -84)], 3.0), ([(24, -140), (46, -126), (62, -116)], 3.0), ([(0, -125), (4, -60), (0, 20), (0, 74)], 3.6), ([(0, 10), (-50, 40), (-110, 70), (-138, 98)], 3.0),
         ([(3, -50), (30, -62), (62, -62), (92, -60)], 3.0), ([(-60, 62), (-60, 130), (-54, 184)], 2.6), ([(-30, -160), (-90, -166), (-140, -158)], 3.0)]


def track(k):
    """ゴーカートのコースの線。k=内がわ・外がわ"""
    a = half(1, 72)[:-1]
    return np.column_stack([KART[0] + 62 * k * np.cos(a) * (1 + .10 * np.sin(3 * a)), KART[1] + 40 * k * np.sin(a) * (1 + .12 * np.cos(2 * a))])


def paved(x, y, pad=0.0):
    """道・広場・乗り物の台"""
    p = np.column_stack([np.ravel(x), np.ravel(y)])
    hit = (np.abs(p[:, 0]) < 18.5 + pad) & (p[:, 1] < -170) | (p[:, 1] < -270) | (np.hypot(p[:, 0] / 33, (p[:, 1] + 150) / 27) < 1 + pad / 27)
    for l, h in PATHS:
        hit |= near(catmull(l, 6), p) < h + pad
    for c, R in ((CAROUSEL, 9.6), (CUPS, 11.2), (SWING, 4.8)):
        hit |= np.hypot(*(p - c).T) < R + pad
    hit |= np.all(np.abs(p - CASTLE - (0, 1)) < (18 + pad, 13 + pad), axis=1) | np.all(np.abs(p - WHEEL) < (10 + pad, 9 + pad), axis=1)
    hit |= (p[:, 0] > 73) & (p[:, 0] < 109) & (p[:, 1] > -58) & (p[:, 1] < -42)
    o, i = track(1.12), track(.88)
    return (hit | inside(o, p) & ~inside(i, p)).reshape(np.shape(x))


def funfair(w):
    T, M, c = w.T, w.M, w.c["Landmarks"]
    S = tm.Site.all["amusement"]
    lot(w, "amusement", "park_lawn", tint=(.92, .95, .78), step=16.0)

    def ground(m):
        r = m.rng
        ring = oval(0, -150, 33, 27, 72)
        flat(m, T["asphalt"], AVENUE, .02, (1.05, 1.0, .95), step=12)
        flat(m, T["paver"], ring, .03, (.86, .80, .74), step=8)
        path = lambda P, h, z=.025: (lambda Q, n: flat(m, T["asphalt"], np.vstack([Q + n * h, (Q - n * h)[::-1]]), z, (1.05, 1.0, .95), step=10))(*(lambda Q: (Q, (lambda t: np.stack([-t[:, 1], t[:, 0]], 1))(unit(np.gradient(Q, axis=0)))))(catmull(P, 8)))
        for i, (l, h) in enumerate(PATHS):
            path(l, h, .025 + i * .002)
        flat(m, T["asphalt"], track(1.1), .04, (1.1, 1.02, .96), [track(.9)], 8)      # ゴーカートのコース
        for k in (1.12, .88):
            for p in track(k):
                for j in range(2):
                    m.lathe([(.18, 0), (.33, .02), (.33, .20), (.18, .22)], T["tyre"], (*p, .04 + j * .22), 9, tint=worn(m, (1.2, 1.2, 1.2) if r.random() < .6 else (3.2, 1.4, 1.2)))
        m.lathe([(8.5, 0), (8.5, .7), (8.0, .75), (7.9, .1), (0, .1)], T["conc"], (0, -150, .02), 40, tint=.85, smooth=False)      # 水のない噴水
        m.lathe([(1.4, .1), (1.0, 1.6), (3.0, 2.0), (3.1, 2.25), (.6, 2.15), (.5, 3.6), (1.5, 3.9), (1.5, 4.05), (0, 4.05)], T["conc"], (0, -150, .02), 24, tint=.88)
        for i, (n, k) in enumerate(STALLS):
            s = (-1) ** i
            stall(m, T, s * 11.6, -258 + (i // 2) * 17, -s * math.pi / 2, n, k)
        for x, y, t in ((-7.4, -205, 0), (7.6, -232, math.pi), (-20, -128, 2.4), (19, -174, -.6), (6, -40, 1.5)):
            m.frame((x, y, 0), (math.cos(t + math.pi / 2), math.sin(t + math.pi / 2), 0))
            bench(m, T, (.50, .42, .36))
        m.world()
        P = r.uniform((-HALF + 6, -HALF + 6), (HALF - 6, HALF - 6), ((60000 if not w.draft else 12000), 2))      # 草
        k = tm.noise(P[:, 0], P[:, 1], 26, 88) + .5 * tm.noise(P[:, 0], P[:, 1], 9, 89) + r.normal(0, .2, len(P))
        P = P[k > .15]
        Q = np.column_stack([P, np.zeros(len(P))])
        tufts(m, M, Q[::2], (.25, 1.0), "leaf_dry")
        tufts(m, M, Q[1::2], (.2, .7), "leaf_olive")
        e = np.column_stack([r.uniform(-9, 9, 5000), r.uniform(-296, -120, 5000)])
        e = e[tm.noise(e[:, 0], e[:, 1], 4, 90) > .30]
        tufts(m, M, np.column_stack([e, np.full(len(e), .02)]), (.08, .4), "leaf_olive")
        litter(m, M, np.column_stack([r.uniform(-30, 30, 4000), r.uniform(-290, -118, 4000)]), .035, (.08, .16))
    put("Funfair_Ground", c, S, ground, 1001, z=LIFT)
    for name, fn, seed in (("Wheel", wheel, 1002), ("Coaster", coaster, 1003), ("Carousel", carousel, 1004), ("Cups", cups, 1005), ("Castle", castle, 1006), ("Swing", swing, 1007)):
        put("Funfair_" + name, c, S, lambda m, fn=fn: fn(m, T), seed, z=LIFT)
    put("Funfair_Gate", c, S, lambda m: entrance(m, T, M), 1008, z=LIFT)

    # まわりの金網と、門の前の舗装
    K = street.Kit("Town_Funfair_Kit")

    def net(m):
        for x in (0, 4.0):
            m.rod((x, 0, -.3), (x, 0, 2.7), .05, T["rust"], 6)
            m.rod((x, 0, 2.7), (x, -.45, 3.1), .04, T["rust"], 5)
        for z in (.1, 1.35, 2.6):
            m.rod((0, 0, z), (4, 0, z), .025, T["rust"], 5)
        for i in range(16):
            for d in (-1, 1):
                x = i * .25 if d > 0 else 4 - i * .25
                m.rod((x, 0, .1), (np.clip(x + d * 2.5, 0, 4), 0, .1 + min(2.5, abs(np.clip(x + d * 2.5, 0, 4) - x))), .007, T["steel"], 3, tint=.8)
        for q in (.1, .25, .4):
            m.rod((0, -.45 * q / .45, 2.7 + .4 * q / .45), (4, -.45 * q / .45, 2.7 + .4 * q / .45), .008, T["rust"], 3)
    K.add("net", net, 1010)
    K.add("lamp", lambda m: lamp(m, T, 5.2, 2), 1011)
    E = HALF - 4.2
    P, A = [], []
    for a, b in (((-E, -E), (-32, -E)), ((32, -E), (E, -E)), ((E, -E), (E, E)), ((E, E), (-E, E)), ((-E, E), (-E, -E))):
        L = math.dist(a, b)
        u = np.arange(0, L - 3.9, 4.0)
        d = unit(np.subtract(b, a))
        P.append(np.array(a) + d * u[:, None])
        A.append(np.full(len(u), math.atan2(d[1], d[0])))
    P, A = np.vstack(P), np.concatenate(A)
    at = lambda q, z=LIFT: np.column_stack([*S.world(q[:, 0], q[:, 1]), np.full(len(q), S.z + z)])
    street.strew("Funfair_Net", c, K.c, at(P), K["net"], A)
    Q = np.array([(s * 9.8, y) for y in range(-262, -170, 22) for s in (-1, 1)] + [(29 * math.cos(a), -150 + 23 * math.sin(a)) for a in np.arange(.3, 6.2, .8)] + [(s * 5.2, y) for y in range(-104, 40, 28) for s in (-1, 1)], float)
    street.strew("Funfair_Lamps", c, K.c, at(Q), K["lamp"], np.arange(len(Q)) * .7)

    def apron(m):
        zf = lambda x, y: tm.height(x, y) + street.CURB + .02
        ring = np.array([S.world(*p) for p in ((-9.2, -330), (9.2, -330), (34, -297), (34, -279), (-34, -279), (-34, -297))])
        sheet(m, T["asphalt"], ring, zf, 5.0, tint=(1.05, 1.0, .95))
    make("Funfair_Apron", w.c["Ground"], apron, 1012)

    # しげった木
    G, r = w.grove(), np.random.default_rng(1013)
    keys, share = zip(*WINTER)
    P = r.uniform((-E + 3, -E + 6), (E - 3, E - 3), (4200, 2))
    edge = np.min(np.stack([E - np.abs(P[:, 0]), E - P[:, 1]], 1), 1)
    k = tm.noise(P[:, 0], P[:, 1], 70, 91) + 1.1 * (1 - smooth(10, 60, edge))
    P = P[(k > .10) & ~blocked(P[:, 0], P[:, 1], 3.0) & ~paved(P[:, 0], P[:, 1], 1.5)]
    keep = np.ones(len(P), bool)
    gap = r.uniform(3.5, 9.0, len(P))
    for i in range(len(P)):
        keep[i] = not np.any(np.linalg.norm(P[:i][keep[:i]] - P[i], axis=1) < gap[i])
    P = P[keep]
    ids = np.array([G[q] for q in keys])[r.choice(len(keys), len(P), p=np.array(share) / sum(share))]
    street.strew("Funfair_Trees", c, G.c, at(P, 0), ids, r.uniform(0, 6.28, len(P)), r.uniform(.5, 1.05, len(P)), .35)

    # 枯れたすすきと、やぶ
    for i in range(4):
        def clump(m):
            n = 46 if not w.draft else 18
            q = np.column_stack([m.rng.normal(0, .26, (n, 2)), np.zeros(n)])
            grass_blades(m, M["leaf_dry" if i % 2 else "leaf_ochre"], q, m.rng.uniform(.7, 1.45, n), .020, .42, (.45, 1.0), .75, per=3)
            if i < 3:
                k = 9
                seed_heads(m, M["leaf_dry"], np.column_stack([m.rng.normal(0, .16, (k, 2)), np.zeros(k)]), m.rng.uniform(1.4, 1.95, k), (.75, 1.0))
        K.add("susuki_%d" % i, clump, 1020 + i)
    P = r.uniform((-E, -E), (E, E), (26000 if not w.draft else 7000, 2))
    k = tm.noise(P[:, 0], P[:, 1], 34, 93) + .8 * tm.noise(P[:, 0], P[:, 1], 11, 94) + .5 * (1 - smooth(20, 90, np.minimum(E - np.abs(P[:, 0]), E - np.abs(P[:, 1]))))
    P = P[(k > .28) & ~paved(P[:, 0], P[:, 1], .5)]
    ids = np.array([K["susuki_%d" % i] for i in range(4)])
    street.strew("Funfair_Susuki", c, K.c, at(P), ids[r.integers(0, 4, len(P))], r.uniform(0, 6.28, len(P)), r.uniform(.6, 1.25, len(P)), .15)
    P = r.uniform((-E, -E), (E, E), (2600, 2))
    k = tm.noise(P[:, 0], P[:, 1], 45, 95) + .5 * tm.noise(P[:, 0], P[:, 1], 15, 96)
    P = P[(k > .30) & ~paved(P[:, 0], P[:, 1], 1.2)]
    s = r.uniform(.8, 2.4, len(P))
    street.strew("Funfair_Shrubs", c, w.shrubs.c, at(P, -.05), r.integers(0, len(w.shrubs.index), len(P)), r.uniform(0, 6.28, len(P)), np.column_stack([s * 1.2, s * 1.2, s]), .3)
