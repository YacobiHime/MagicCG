# -*- coding: utf-8 -*-
"""社木の街なか：看板の並ぶ繁華街と、けやき並木の目抜き通り。

どちらも townmap.Site の座標（x=右、y=通りの奥、z=道の高さ）で作る。看板の位置は参考画像の画素から割り出した。
店の名前は、すべて架空か一般の言葉。
"""

import math

import numpy as np

from . import homes, street
from . import townmap as tm
from .homes import Face, aircon, awning, front, window
from .kit import catmull, srgb, unit
from .plants import grass_blades, leaf_quads
from .townkit import car, manhole, pole, pot, put, span, street_arm, vending, wire
from .weather import Lens

DOWN, MAIN = tm.Site.all["downtown"], tm.Site.all["main"]
C = srgb


# ------------------------------------------------------------------ 共通の部品
def slab(m, x0, x1, y0, y1, mat, z=0.0, tint=1.0):
    """水平な面"""
    m.quad([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], mat, tint, x0, y0)


def lay(m, items, x0, y, z0, w, h, back=False):
    """看板の面に文字を並べる。items=[(文字, 横 0〜1, 上から 0〜1, 大きさ（幅に対する割合）, 色, 縦書き)]。横は文字の真ん中、上からは文字の上のはし"""
    X = np.array([-1.0, 0, 0]) if back else np.array([1.0, 0, 0])
    o = np.array([x0 + w if back else x0, y, z0])
    for s, u, v, k, col, vert in items:
        c = o + X * u * w + (0, 0, h * (1 - v))
        size = k * w
        m.text(s, c if vert else c - (0, 0, size * .80), X, (0, 0, 1), size, m.T_["sign"], C(col), align=.5, vertical=vert)


def sign(m, T, x0, x1, y, z0, z1, bg, items, thick=.24, wall=None, back=True, mat="sign"):
    """道へ突き出す看板（両面）。x0<x1=横の範囲、y=手前の面、wall=取りつけた壁の x"""
    m.T_ = T
    m.box((x0, y, z0), (x1, y + thick, z1), T[mat], C(bg))
    for a, b, c, d in ((x0 - .02, x1 + .02, z1 - .01, z1 + .03), (x0 - .02, x1 + .02, z0 - .03, z0 + .01), (x0 - .025, x0 + .012, z0, z1), (x1 - .012, x1 + .025, z0, z1)):
        m.box((a, y - .015, c), (b, y + thick + .015, d), T["steel_dark"])
    lay(m, items, x0, y - .006, z0, x1 - x0, z1 - z0)
    if back:
        lay(m, items, x0, y + thick + .006, z0, x1 - x0, z1 - z0, True)
    if wall is not None:
        e = x0 if abs(x0 - wall) < abs(x1 - wall) else x1
        for z in (z0 + (z1 - z0) * .15, z0 + (z1 - z0) * .85):
            m.box((min(wall, e), y + thick * .3, z - .03), (max(wall, e), y + thick * .3 + .05, z + .03), T["steel"])


def aboard(m, T, x, y, w, h, bg, items, z=0.0, turn=0.0, lit=False):
    """路上の立て看板"""
    keep = m.R, m.T
    m.frame(m.R @ np.array([x, y, z]) + m.T, m.R @ np.array([math.cos(turn), math.sin(turn), 0]))
    m.T_ = T
    d = .22 if lit else .04
    m.box((-w / 2, 0, .14), (w / 2, d, .14 + h), T["sign"], C(bg))
    for a in (-w / 2, w / 2):
        m.box((a - .018, -.01, 0), (a + .018, d + .01, .16 + h), T["steel_dark"])
        m.box((a - .02, -.16, 0), (a + .02, d + .16, .04), T["steel_dark"])
    m.box((-w / 2, -.01, .13 + h), (w / 2, d + .01, .165 + h), T["steel_dark"])
    lay(m, items, -w / 2, -.006, .14, w, h)
    m.R, m.T = keep


def nobori(m, T, x, y, s, bg, col="#F4F1EA", h=2.3, w=.46, side=1):
    """のぼり旗"""
    m.rod((x, y, 0), (x, y, h + .15), .013, T["alu"], 5)
    m.rod((x, y, h), (x + side * w, y, h), .008, T["alu"], 4)
    m.box((x - .14, y - .14, 0), (x + .14, y + .14, .10), T["steel_dark"])
    r = m.rng
    a, b = sorted((x + side * .02, x + side * w))
    n = 8
    z = np.linspace(h - .02, h - 1.75, n)
    d = .05 * np.sin(np.linspace(0, 4, n) + r.uniform(0, 6)) * np.linspace(0, 1, n)
    m.grid(np.stack([np.column_stack([np.full(n, a), y + d, z]), np.column_stack([np.full(n, b), y + d * .3, z])], 1), T["paint"], C(bg), smooth=True)
    k = min(.30, 1.5 / len(s))
    m.text(s, ((a + b) / 2, y - .055, h - .10), (1, 0, 0), (0, 0, 1), k, T["paint"], C(col), vertical=True)


def lantern(m, T, x, y, z, r=.17, h=.46, col="#C8382C", s="酒"):
    """赤ちょうちん。z=真ん中の高さ"""
    n = 9
    t = np.linspace(-1, 1, n)
    m.lathe([(r * (.62 + .38 * math.sqrt(max(0, 1 - a * a))), a * h / 2) for a in t], T["glow"], (x, y, z), 14, tint=np.array(C(col)) * .95)
    for a in (-1, 1):
        m.lathe([(r * .6, 0), (r * .6, .035)], T["black"], (x, y, z + a * (h / 2 + .012) - .017), 12)
    m.rod((x, y, z + h / 2), (x, y, z + h / 2 + .14), .006, T["black"], 4)
    if s:
        m.text(s, (x, y - r - .004, z - r * .42), (1, 0, 0), (0, 0, 1), r * 1.15, T["paint"], (.05, .03, .03), align=.5)


def bicycle(m, T, o, turn=0.0, col=(.2, .3, .5)):
    """自転車。+y が前"""
    keep = m.R, m.T
    m.frame(m.R @ np.asarray(o, float) + m.T, m.R @ np.array([math.cos(turn), math.sin(turn), 0]))
    a = np.linspace(0, 2 * np.pi, 19)
    for y in (-.53, .53):
        m.tube(np.column_stack([np.zeros(19), y + .33 * np.cos(a), .33 + .33 * np.sin(a)]), .017, T["tyre"], 5, caps=False)
        for k in range(5):
            b = k * math.pi / 5
            m.rod((0, y - .31 * math.cos(b), .33 - .31 * math.sin(b)), (0, y + .31 * math.cos(b), .33 + .31 * math.sin(b)), .003, T["alu"], 3)
    J = dict(bb=(0, -.10, .29), seat=(0, -.26, .78), head=(0, .36, .80), low=(0, .40, .62), rear=(0, -.53, .33), front=(0, .53, .33))
    for p, q, r in (("bb", "seat", .015), ("seat", "head", .014), ("bb", "low", .017), ("head", "low", .018), ("rear", "bb", .010), ("rear", "seat", .010), ("low", "front", .012)):
        m.rod(J[p], J[q], r, T["gloss"], 5, tint=col)
    m.rod((0, -.26, .78), (0, -.27, .90), .012, T["alu"], 5)
    m.box((-.07, -.40, .89), (.07, -.16, .95), T["black"], bevel=.03)
    m.rod((0, .35, .80), (0, .33, 1.0), .012, T["alu"], 5)
    m.tube(catmull([(-.27, .14, 1.0), (-.22, .30, 1.03), (0, .34, 1.0), (.22, .30, 1.03), (.27, .14, 1.0)], 4), .011, T["alu"], 5)
    m.box((-.17, .42, .70), (.17, .68, .94), T["steel_dark"], (1.4, 1.4, 1.4))       # 前かご
    m.rod((-.14, -.10, .29), (.14, -.10, .29), .012, T["alu"], 5)
    m.R, m.T = keep


def cone(m, T, x, y, z=0.0):
    m.lathe([(.17, 0), (.17, .03), (.12, .035), (.03, .66), (.0, .67)], T["paint"], (x, y, z), 12, tint=C("#D8502C"))
    m.lathe([(.092, 0), (.068, .14)], T["paint"], (x, y, z + .28), 12, tint=(.9, .9, .88))


# ------------------------------------------------------------------ 繁華街
def keep_out(x, y):
    """決まった建物を置くので、街並みの自動の建物をはぶく所"""
    u, v = DOWN.local(x, y)
    return (np.abs(u) < 40) & (v > 170) & (v < 262)


WX = 4.2                                                  # 道の真ん中から建物の壁まで
EYE = Lens((0, 0, 1.6), 900, (445, 890))


def side_face(s, y0, y1, x=WX):
    """道に面した壁。s=+1 右、-1 左。返り値=(面, y から横の位置への変換)"""
    if s > 0:
        return Face((x, y1), (x, y0)), lambda y: y1 - y
    return Face((-x, y0), (-x, y1)), lambda y: y - y0


def midrise(m, T, s, y0, y1, H, wall="conc_white", tint=None, style="two", shop="glass", board=None, D=12.6, fh=3.15, roof=True, low=2.6, awn=None, rail=False):
    """雑居ビル。style：two=窓が並ぶ、strip=横長の窓、balc=ベランダ、blank=窓が少ない。board=(文字, 地の色, 文字の色)"""
    r = m.rng
    a, b = sorted((s * WX, s * (WX + D)))
    homes.box_house(m, T, a, y0, b, y1, 0, H, wall, tint)
    homes.flat_roof(m, T, a, y0, b, y1, H, .8, wall, tint)
    if roof:
        homes.rooftop(m, T, a + .5, y0 + .4, b - .5, y1 - .4, H, "conc_white", r.random() < .6)
    F = side_face(s, y0, y1)[0]
    L = y1 - y0
    front(m, T, F, .25, L - .25, .05, low, shop, .45)
    if rail:                                              # 屋上の、鉄の手すり
        for p, q in (((s * (WX + .12), y0 + .1), (s * (WX + .12), y1 - .1)), ((a + .1, y0 + .12), (b - .1, y0 + .12))):
            homes.fence_bar(m, T, p, q, 1.05, "steel_dark", .22, H + .7)
    if board:
        F.box(m, .15, L - .15, low + .15, low + .95, 0, .16, T["sign"], C(board[1]), .01)
        k = min(.60, (L - .8) / (len(board[0]) * 1.03))
        m.text(board[0], F.p(L / 2, low + .55 - k * .38, .166), (*F.t, 0), (0, 0, 1), k, T["sign"], C(board[2]), align=.5)
    if awn:
        awning(m, T, F, .2, L - .2, low + .12, 1.05, C(awn))
    n = 0 if style == "none" else max(1, int((H - 3.9) / fh))
    frame = "alu_dark" if r.random() < .5 else "alu"
    for i in range(n):
        z = 3.95 + i * fh
        if style == "strip":
            window(m, T, F, L / 2, z + .7, L - 1.2, 1.55, frame)
        elif style == "balc":
            homes.balcony(m, T, F, .3, L - .3, z + .05, .85, "steel" if r.random() < .6 else "alu_dark", pole=False)
            k = max(1, int(L / 3.2))
            for j in range(k):
                window(m, T, F, L * (j + .5) / k, z + .15, 1.7, 1.95, frame, sill=False)
                if r.random() < .6:
                    aircon(m, T, F.p(L * (j + .5) / k + 1.25, z + .06, .42), (*F.n, 0), .85)
        else:
            k = max(1, int(L / (2.6 if style == "two" else 5.0)))
            for j in range(k):
                if style == "blank" and r.random() < .45:
                    continue
                window(m, T, F, L * (j + .5) / k, z + .75, 1.5 if style == "two" else .9, 1.35, frame)
                if r.random() < .28:                      # 壁につけた室外機
                    u = L * (j + .5) / k + (.9 if j < k - 1 else -.9)
                    aircon(m, T, F.p(u, z + .0, .36), (*F.n, 0), .85)
                    F.box(m, u - .4, u + .4, z - .04, z, 0, .55, T["steel"], .8)
    for f in homes.faces(a, y0, b, y1)[::2]:              # 手前と奥を向いた壁
        for i in range(n):
            for u in (f.L * .3, f.L * .68):
                if r.random() < .55:
                    window(m, T, f, u, 4.75 + i * fh, r.choice([.7, 1.4]), 1.1, frame)
        u = f.L * r.uniform(.42, .55)
        m.rod(f.p(u, 0, .08), f.p(u, H, .08), .055, T["white"], 6, tint=.8)
        if r.random() < .5:                               # 排気のダクト
            u = f.L * r.uniform(.8, .92)
            f.box(m, u - .22, u + .22, 2.6, H + .9, .02, .44, T["steel"], (1.15, 1.15, 1.15))
    for u in (.12, L - .12):
        m.rod(F.p(u, 0, .06), F.p(u, H, .06), .04, T["steel_dark"] if r.random() < .4 else T["white"], 5, tint=.85)


# 近くの建物： (手前, 奥, 高さ, 壁, 色, 窓, 1階, 看板, 日よけ)
LEFT = [(-13.2, -4, 13, "conc", None, "two", "glass", ("喫茶 ともしび", "#5A3A2A", "#F0E6D0"), None), (-4, 11.7, 9.8, "conc", (.86, .92, 1.0), "strip", "glass", None, None),
        (12.7, 17.2, 13.1, "conc_white", (.88, .92, .98), "blank", "glass", ("和食処", "#2E3E7A", "#F1EDE4"), None), (17.2, 21.0, 8.8, "stucco", (.62, .64, .70), "two", "glass", ("ホルモン", "#E3B23A", "#4A1C14"), None),
        (21.0, 30.2, 11.4, "conc_white", (.86, .88, .92), "strip", "glass", ("パチンコ ラッキー", "#F4F1EE", "#D23C78"), None), (30.2, 38.0, 15.6, "tile", (.8, .8, .84), "balc", "glass", ("カレーの店", "#C9652A", "#F6F0E0"), None),
        (38.0, 47.0, 12.0, "stucco", None, "two", "shutter", ("くすり", "#2E7046", "#F4F2EA"), None), (47.0, 55.5, 17.5, "conc_white", None, "strip", "glass", ("英会話 教室", "#F1EDE2", "#2B5C94"), None),
        (55.5, 64.0, 13.6, "stucco", None, "balc", "glass", ("中華 天龍", "#B5352C", "#F2D88A"), None)]
RIGHT = [(-13.2, -3.5, 14, "stucco", None, "two", "glass", ("カメラ", "#2B5C94", "#F4F4F0"), None), (-3.5, 5.5, 9.5, "tile", None, "two", "glass", ("らーめん 一番星", "#B5352C", "#F4EFDC"), None),
         (5.5, 21.4, 9.6, "conc_white", (.96, .96, .96), "none", "none", None, None), (21.6, 29.4, 18.9, "conc_white", (.96, .97, .99), "two", "glass", ("カレッジ食堂", "#F0B92E", "#8A2418"), None),
         (29.4, 36.5, 17.4, "conc", (.62, .68, .76), "balc", "glass", ("とんかつ", "#C8342E", "#F6F1E4"), None), (36.5, 45.0, 14.2, "stucco", None, "two", "glass", ("金券 チケット", "#F0E6C0", "#C8342E"), None),
         (45.0, 53.0, 19.0, "conc_white", None, "strip", "glass", ("カラオケ", "#2C5FA8", "#F2E46A"), None), (53.0, 63.0, 12.5, "tile", None, "two", "shutter", ("洋服の店", "#38485E", "#EDE8DC"), None)]
NAMES = ["酒処 こまち", "麻雀", "喫茶 まどか", "そば処", "定食 まんぷく", "串揚げ", "おでん", "バー 灯", "ゲーム", "古書", "くすり", "洋食 かもめ", "写真館", "質", "理容", "整体", "囲碁サロン", "学生ローン相談", "雀荘 東風", "すし 大漁", "とり料理", "居酒屋 のれん"]
INKS = [("#B5352C", "#F6F1E4"), ("#F2EEE4", "#B5352C"), ("#2B5C94", "#F4F4F0"), ("#F0C93A", "#3A2A1C"), ("#2E7046", "#F4F2EA"), ("#F2EEE4", "#24304E"), ("#2A2A30", "#F0D890"), ("#C9652A", "#FBF3E2"), ("#D7E2EC", "#2B4C84"), ("#6A2E4A", "#F6E6EC")]


def downtown(w):
    T, M, S, c = w.T, w.M, DOWN, w.c["Downtown"]
    P = lambda px, py, d: EYE.at(px, py, d)

    def ground(m):
        slab(m, -3.62, 3.72, -13.3, 169.3, T["asphalt"], .03, .96)
        for a, b in ((-WX, -3.62), (3.72, WX)):
            slab(m, a, b, -13.3, 169.3, T["gutter"], .05)
        for a, b in ((-17.3, -WX), (WX, 17.3)):
            slab(m, a, b, -13.3, 169.3, T["lot"], .04)
        for y in (17.0, 29.5, 52.0, 88.0):
            manhole(m, T, (.6 if y > 20 else -.8, y, .035), .33)
        for y0 in (38.2, 96.0):                           # 横断歩道
            for x in np.arange(-3.3, 3.4, .95):
                slab(m, x, x + .48, y0, y0 + 3.2, T["line"], .040)
        for a, b, x0, x1, t in ((9, 15, .4, 2.6, .80), (24, 33, -2.2, -.2, .86), (44, 60, .2, 3.0, .84)):     # 舗装の継ぎはぎ
            slab(m, x0, x1, a, b, T["asphalt"], .036, t)
        for x in (-3.35, 3.45):
            slab(m, x - .06, x + .06, -13.3, 169.3, T["line"], .042)
    put("Downtown_Street", c, S, ground, 501)

    r = np.random.default_rng(502)
    far = []
    for s, q in ((-1, LEFT), (1, RIGHT)):
        y = q[-1][1]
        q = list(q)
        while y < 160:                                    # 奥は乱数で並べる
            b = min(y + r.uniform(7, 11), 169.0)
            b = 169.0 if 169.0 - b < 6 else b
            ink = INKS[r.integers(len(INKS))]
            q.append((y, b, r.choice([9.6, 12.4, 14.0, 15.6, 18.8, 21.6]), str(r.choice(["conc_white", "stucco", "tile", "conc"])), None, str(r.choice(["two", "strip", "balc", "blank"])), "glass" if r.random() < .8 else "shutter", (str(r.choice(NAMES)), *ink), None))
            y = b
        for i, (y0, y1, H, wall, tint, style, shop, board, awn) in enumerate(q):
            put("Downtown_%s%02d" % ("LR"[s > 0], i), c, S, lambda m: midrise(m, T, s, y0, y1, H, wall, tint, style, shop, board, awn=awn, roof=i not in ((2, 3) if s > 0 else (1, 2)), rail=i in ((2,) if s > 0 else (1,))), 510 + i + 40 * (s > 0))
            far.append((s, y0, y1, H))

    def signs(m):
        z = lambda py, d: 1.6 + (890 - py) / 900 * d
        k, white, dark = .66, "#F3EFE6", "#23202A"
        sg = lambda px0, px1, py0, py1, d, bg, items, thick=.24, wall=-WX: sign(m, T, P(px0, 0, d)[0], P(px1, 0, d)[0], d, z(py1, d), z(py0, d), bg, items, thick, wall)
        # 左：縦に連なる看板
        x0 = -WX + .10
        for py0, py1, bg, items in ((213, 300, "#3C7FA6", [("クラブ", .5, .10, .34, "#E8483A", True)]), (325, 435, "#4A2A20", [("ひよりや", .5, .20, .32, "#F0C878", True), ("炭火やき", .84, .10, .15, "#E9DCC0", True)]),
                                    (437, 565, "#DDE4CE", [("ホルモン鍋", .40, .06, .27, "#3A2A22", True), ("元気", .82, .08, .22, "#B5352C", True), ("3F", .78, .72, .30, "#26362E", False)]),
                                    (567, 695, "#2F4F9C", [("沢八", .42, .24, .46, "#E23C34", True), ("居酒屋", .84, .08, .20, "#F0EEE6", True), ("2F", .5, .80, .26, "#F4F2EA", False)]),
                                    (697, 830, "#38906A", [("ほぐし処", .5, .07, .42, "#F6F4EA", True)])):
            sign(m, T, x0, x0 + k, 11.4, z(py1, 11.4) + .02, z(py0, 11.4) - .02, bg, items, .26, -WX)
        sg(-20, 45, 697, 800, 8.1, "#E6DFA8", [("さくら", .62, .30, .38, "#A83244", True), ("24h営業", .5, .82, .17, "#3A2A22", False), ("大衆", .22, .08, .26, "#2A3A6A", True)])
        # テナントの案内板
        d = 15.4
        a, b = P(200, 0, d)[0], P(268, 0, d)[0]
        z0, z1 = z(710, d), z(413, d)
        m.box((a, d, z0), (b, d + .3, z1), T["steel_dark"], .8)
        rows = [("", dark, white), ("雀荘 東風", "#2C2E3A", "#E8C36A"), ("", dark, white), ("スナック", "#30303C", "#D8D4E8"), ("ダイヤ", "#D9E6F2", "#2B4C94"), ("", dark, white), ("碁会所", "#2C2E3A", "#ECE6D8"), ("ブーケ", "#26262E", "#F2EEE4"), ("↓", "#2A2A30", "#C8E04A"), ("フィット", "#1E2430", "#F4F4F0")]
        h = (z1 - z0 - .1) / len(rows)
        for i, (s, bg, ink) in enumerate(rows):
            zz = z1 - .05 - (i + 1) * h
            m.box((a + .05, d - .02, zz + .02), (b - .05, d + .01, zz + h - .02), T["sign"], C(bg))
            if s:
                m.text(s, ((a + b) / 2, d - .026, zz + h * .28), (1, 0, 0), (0, 0, 1), min(h * .62, (b - a - .2) / len(s) / 1.02), T["sign"], C(ink), align=.5)
        m.box((-WX, d + .1, z0 + .4), (a, d + .2, z0 + .5), T["steel"])
        m.box((-WX, d + .1, z1 - .5), (a, d + .2, z1 - .4), T["steel"])
        sg(230, 257, 738, 822, 17.6, "#7A4A62", [("東屋", .5, .30, .52, "#F0E8EC", True)])
        sg(187, 232, 823, 850, 14.7, "#E8C23C", [("ホルモン", .5, .22, .22, "#5A1C14", False)])
        for px in (201, 222, 240):
            q = P(px, 868, 14.5)
            lantern(m, T, *q, s="焼")
        # パチンコの縦看板（角の丸い、光る看板）
        d = 29.0
        cx, w2 = P(329.5, 0, d)[0], .44
        z0, z1 = z(840, d), z(665, d)
        q = np.linspace(0, math.pi, 13)
        ring = np.r_[np.column_stack([cx + w2 * np.cos(q), z1 - w2 + w2 * np.sin(q)]), np.column_stack([cx - w2 * np.cos(q), z0 + w2 - w2 * np.sin(q)])]
        for k_, col, y in ((1.10, "#E9F0F0", d), (.93, "#B9E03C", d - .02)):
            e = np.array([cx, (z0 + z1) / 2])
            R = e + (ring - e) * np.array([k_, 1 - (1 - k_) * w2 * 2 / (z1 - z0)])
            m.prism(np.column_stack([R[:, 0], np.full(len(R), y), R[:, 1]]), (0, .34 if k_ > 1 else .38, 0), T["glow"], np.array(C(col)) * .92)
        m.text("パチンコ", (cx, d - .03, z1 - .55), (1, 0, 0), (0, 0, 1), .92, T["glow"], C("#E0405A"), vertical=True, gap=.12)
        for zz in (z0 + .9, z1 - .9):
            m.box((-WX, d + .1, zz), (cx - w2, d + .2, zz + .1), T["steel"])
        sg(300, 338, 513, 575, 27.5, "#E9EDF2", [("旅の", .5, .10, .34, "#C8342E", False), ("窓口", .5, .52, .34, "#2C5FA8", False)])
        # 右：袖看板
        for py0, py1, bg, items in ((296, 380, "#D9DC8E", [("中央第一", .5, .12, .235, "#26304A", False), ("ビル", .5, .55, .30, "#26304A", False)]),
                                    (381, 470, "#EFEDE6", [("角屋", .58, .20, .34, "#1E1E26", True), ("酒処", .22, .10, .19, "#1E1E26", True), ("うどん", .87, .22, .16, "#1E1E26", True), ("そば", .20, .58, .16, "#1E1E26", True)]),
                                    (471, 565, "#DE8E9A", [("お食事処", .42, .08, .15, "#4A2430", False), ("ご宴会", .5, .27, .17, "#4A2430", False), ("やまがみ", .5, .47, .235, "#8A1E34", False), ("2F", .5, .76, .20, "#4A2430", False)])):
            sign(m, T, 3.04, 3.04 + 1.13, 13.6, z(py1, 13.9) + .03, z(py0, 13.9) - .03, bg, items, .42, WX)
        sg(583, 624, 403, 514, 21, "#22242E", [("庄屋", .5, .22, .52, "#EDEAE0", True), ("お食事", .5, .05, .20, "#EDEAE0", False)], wall=WX)
        sg(583, 624, 515, 530, 21, "#C8322E", [("3F", .5, .02, .32, "#F6F2EA", False)], wall=WX)
        sg(583, 626, 531, 652, 21, "#F3F0E8", [("おかもと", .5, .13, .42, "#1E1E26", True), ("大衆", .86, .06, .18, "#C8322E", True)], wall=WX)
        sg(583, 626, 653, 670, 21, "#C8322E", [("2F", .5, .02, .36, "#F6F2EA", False)], wall=WX)
        sg(505, 537, 668, 825, 41, "#4E86B4", [("カラオケ館", .5, .04, .60, "#D8343A", True)], .4, wall=WX)
        sg(545, 566, 700, 800, 34, "#E9E2D2", [("やきとり", .5, .06, .62, "#B5352C", True)], wall=WX)
        # 乱数の看板（奥）
        q = np.random.default_rng(504)
        for s, y0, y1, H in far:
            if y0 < 29 or (s > 0 and y0 < 40):
                continue
            for _ in range(int(q.integers(2, 5))):
                bg, ink = INKS[q.integers(len(INKS))]
                name = str(q.choice(NAMES)).replace(" ", "")[:6]
                y = q.uniform(y0 + .6, y1 - .6)
                w_ = q.uniform(.6, 1.05)
                a = q.uniform(3.0, max(3.4, H - 5.5))
                hh = min(w_ * (.95 * len(name) + .35) * .82, H - a - .3)
                if hh < 1.0:
                    continue
                x = s * WX - (.08 + w_ if s > 0 else -.08)
                sign(m, T, x, x + w_, y, a, a + hh, bg, [(name, .5, .05, min(.72, (hh - .1) / w_ / (len(name) * 1.04)), ink, True)], .22, s * WX)
    put("Downtown_Signs", c, S, signs, 503)

    def near(m):                                          # 右の手前の店：えび茶の日よけ・品書き・立て看板
        F, U = side_face(1, 5.5, 21.6)
        a, b = U(14.6), U(9.0)
        n = 9
        t = np.linspace(0, math.pi / 2, n)
        X, Z = 1.02 * np.sin(t), 2.62 + 1.75 * np.cos(t) - .0
        col = C("#5C2A34")
        for i in range(n - 1):                            # 丸い日よけ
            m.quad([F.p(a, Z[i + 1], X[i + 1]), F.p(b, Z[i + 1], X[i + 1]), F.p(b, Z[i], X[i]), F.p(a, Z[i], X[i])], T["paint"], np.array(col) * (1.15 - .07 * i))
        m.quad([F.p(a, 2.36, 1.02), F.p(b, 2.36, 1.02), F.p(b, 2.62, 1.02), F.p(a, 2.62, 1.02)], T["paint"], col)
        for u, f in ((a, 1), (b, -1)):
            pts = [F.p(u, 2.36, 0), F.p(u, 2.36, 1.02)] + [F.p(u, Z[i], X[i]) for i in range(n - 1, -1, -1)]
            m.poly(pts[::f], T["paint"], np.array(col) * .8)
        m.text("つばき", (3.62, 9.0 + 5.6 + .02, 3.2), (-1, 0, 0), (0, 0, 1), .2, T["paint"], (.8, .75, .7))
        m.text("つばき亭", F.p((a + b) / 2, 2.43, 1.03), (*F.t, 0), (0, 0, 1), .16, T["paint"], (.86, .80, .74), align=.5)
        F.box(m, U(21.2), U(15.2), 2.46, 2.62, 0, 1.0, T["paint"], C("#4A4658"))     # 平らなひさし
        F.box(m, U(14.2), U(9.4), .85, .95, 0, .55, T["fence_wood"], 1.1)            # 売り場の台
        F.box(m, U(14.2), U(9.4), 0, .85, 0, .45, T["wood_old"], 1.2)
        for i in range(12):                               # はり紙と品書き
            u = U(9.6 + i * .38)
            F.box(m, u - .13, u + .13, 1.95 - (i % 3) * .06, 2.30, .06, .07, T["paint"], (.88, .86, .80) if i % 3 else C("#E8C23C"))
        for y, x, w_, h, bg, items, tn in ((10.2, 3.05, .62, 1.0, "#EFEDE8", [("本日の", .5, .08, .22, "#3A2A2A", False), ("おすすめ", .5, .30, .20, "#B5352C", False), ("八百円", .5, .60, .24, "#2A2A34", False)], .5),
                                           (9.2, 3.25, .55, .8, "#F2F0EA", [("定食", .5, .15, .36, "#2A2A34", False), ("あり〼", .5, .55, .26, "#2A2A34", False)], .7),
                                           (17.6, 3.05, .78, .92, "#F3F0E8", [("酒処", .5, .06, .22, "#2A2A34", False), ("風月", .5, .36, .40, "#1E1E26", False)], .15)):
            aboard(m, T, x, y, w_, h, bg, items, turn=tn)
        for y, x in ((17.0, 3.35), (18.6, 3.35)):
            lantern(m, T, x, y, 2.1, s="酒")
        nobori(m, T, 3.45, 22.4, "うなぎ", "#2E7A58", side=-1)
        nobori(m, T, 3.5, 27.0, "ランチ", "#C8342E", side=-1)
        for i, y in enumerate((28.8, 29.6, 30.5, 31.3)):
            bicycle(m, T, (3.15, y, .05), 1.2 + .12 * i, C(["#3A5A8A", "#A8A8A8", "#7A2A2A", "#2A3A34"][i]))
        # 屋上の手すりとタンク
        homes.box_house(m, T, WX + 1.0, 22.6, WX + 9, 28.6, 18.9, 20.9, "conc_white")
        homes.flat_roof(m, T, WX + 1.0, 22.6, WX + 9, 28.6, 20.9, .12, "conc_white")
        for z0 in (19.7, 21.0):
            homes.fence_bar(m, T, (WX + .1, 21.75), (WX + 11, 21.75), 1.1, "steel_dark", .42, z0)
            homes.fence_bar(m, T, (WX + .1, 29.2), (WX + .1, 21.75), 1.1, "steel_dark", .42, z0)
        m.lathe([(0, 0), (.80, 0), (.80, 1.5), (.60, 1.72), (0, 1.75)], T["conc_white"], (WX + 2.6, 24.0, 21.1), 18, tint=(.92, .88, .80))
        homes.balcony(m, T, F, U(21.2), U(14.2), 3.62, .55, "steel_dark", pole=False)          # 鉄の手すり
        for y, zz, h in ((18.1, 4.5, 1.15), (16.3, 4.4, 1.45), (14.7, 4.2, 1.75), (13.0, 4.0, 2.0), (10.6, 4.0, 2.0), (8.6, 4.0, 2.0)):
            window(m, T, F, U(y), zz, .85, h, "alu_dark", sill=False)
        G = Face((WX, 21.6), (WX + 12.6, 21.6))                                                  # 奥の高い建物の、こちらを向いた壁
        for x, zz, w_, h in ((6.0, 17.0, 1.05, .68), (6.05, 14.9, .95, .55), (9.4, 16.2, 1.1, 1.1), (9.4, 12.8, 1.1, 1.1)):
            window(m, T, G, x - WX, zz, w_, h, "alu_dark")
        for x in (4.45, 7.7):
            m.rod((x, 21.5, 9.6), (x, 21.5, 18.9), .05, T["steel_dark"], 6)
        for y in (15.0, 21.2):
            m.rod(F.p(U(y), 0, .08), F.p(U(y), 9.6, .08), .05, T["steel_dark"], 6)
        F.box(m, .2, F.L - .2, .05, 2.5, .0, .02, T["glow"], (.075, .072, .085))               # 日よけの下の、暗い店先
        F.box(m, .1, F.L - .1, 2.5, 2.62, 0, .06, T["conc"], .8)
        for y in (20.6, 17.8, 15.0, 9.0, 6.4):
            F.box(m, U(y) - .16, U(y) + .16, 0, 2.55, 0, .10, T["conc_white"], .9)
    put("Downtown_Right_Shop", c, S, near, 505)

    def left(m):                                          # 左の手前：立て看板・のぼり・ちょうちん
        W_, dk = "#F2EFE6", "#23202A"
        aboard(m, T, -3.05, 6.9, .82, .58, "#31498E", [("沢八", .5, .18, .42, "#E8463C", False)], turn=-.12, lit=True)
        aboard(m, T, -3.55, 9.0, .50, .82, "#3B5CA8", [("ほぐし", .5, .06, .22, W_, False), ("処", .5, .34, .60, "#E8506A", False)], turn=-.05, lit=True)
        aboard(m, T, -2.95, 9.4, .42, 1.2, "#EEE9DC", [("朝得", .5, .04, .34, "#C8342E", False), ("コーヒー", .5, .22, .20, dk, False), ("軽食", .5, .38, .34, "#2E5A8A", False), ("お茶", .5, .58, .30, dk, False), ("甘味", .5, .78, .30, "#C8342E", False)], lit=True)
        aboard(m, T, -3.3, 12.6, .55, .85, "#E9E2D0", [("本日", .5, .08, .30, "#B5352C", False), ("牛すじ", .5, .42, .26, dk, False), ("肉豆腐", .5, .68, .26, dk, False)], turn=.1)
        for i, (x, y, s, bg) in enumerate(((-3.9, 5.2, "なつまつり", "#2F4A9A"), (-3.7, 6.1, "地酒あり", "#2F4A9A"), (-3.85, 7.6, "鍋はじめました", "#8E2A2A"), (-3.75, 10.6, "宴会うけたまわります", "#2F4A9A"), (-3.6, 22.4, "新台入替", "#C8342E"), (-3.6, 23.6, "開店十時", "#D23C78"), (-3.6, 25.0, "新台入替", "#C8342E"))):
            nobori(m, T, x, y, s, bg)
        for i in range(4):
            lantern(m, T, -3.75, 12.2 + i * .75, 2.42, s="祭")
        for i, (y, h, col) in enumerate(((8.0, .75, "#C9A24A"), (8.6, .5, "#B5352C"), (13.6, .75, "#5A7AB0"), (14.2, .5, "#C9A24A"))):       # ビールの箱
            m.box((-4.1, y - .24, 0), (-3.72, y + .24, h), T["paint"], C(col), .02)
        vending(m, T, (-3.82, 16.6, .05), (1, 0, 0), C("#D8D8DC"))
        vending(m, T, (-3.82, 17.7, .05), (1, 0, 0), C("#B5352C"))
        F = side_face(-1, 21.0, 30.2)[0]                  # パチンコ店の明るい入り口
        F.box(m, .4, 8.8, 3.6, 3.75, .1, .5, T["glow"], (.95, .80, .62))
        for i in range(10):
            F.box(m, .5 + i * .85, .62 + i * .85, 2.5, 2.6, .02, .55, T["glow"], (1.0, .85, .6))
        for i in range(3):
            F.pane(m, .9 + i * 2.7, 2.9 + i * 2.7, .4, 2.3, .03, T["glow"], (.95, .82, .66))
        F.box(m, 1.0, 5.5, 5.2, 8.4, .02, .10, T["glow"], (.55, .52, .44))
        for u in np.linspace(1.0, 5.5, 8):
            F.box(m, u - .02, u + .02, 5.2, 8.4, .1, .13, T["steel_dark"])
        for zz in np.linspace(5.2, 8.4, 6):
            F.box(m, 1.0, 5.5, zz - .02, zz + .02, .1, .13, T["steel_dark"])
        aboard(m, T, -3.0, 20.4, .5, .9, "#F3F0E8", [("P", .5, .10, .7, "#2C5FA8", False), ("裏手", .5, .66, .32, dk, False)])
        # 屋上の、鉄骨の看板枠
        X, ya, yb, za, zb = -4.55, 12.9, 17.0, 13.6, 17.6
        for zz in np.linspace(za, zb, 4):
            m.beam((X, ya, zz), (X, yb, zz), .10, .10, T["steel"], .62)
        for y in np.linspace(ya, yb, 5):
            m.beam((X, y, za), (X, y, zb), .09, .09, T["steel"], .62)
            m.beam((X, y, zb - .2), (X - 3.4, y, za - .1), .08, .08, T["steel"], .62)
        for y in np.linspace(ya, yb, 5)[:-1]:
            m.beam((X, y, za), (X, y + (yb - ya) / 4, za + (zb - za) / 2), .05, .05, T["steel"], .62)
            m.beam((X, y + (yb - ya) / 4, za + (zb - za) / 2), (X, y, zb), .05, .05, T["steel"], .62)
    put("Downtown_Left_Shops", c, S, left, 506)

    def street_things(m):
        X, H = 2.78, 14.2
        y = np.r_[5.4, np.arange(31.4, 165, 25.5)]
        for i, b in enumerate(y):
            pole(m, T, X, b, .04, H, 3, i % 2 == 1, 0.0, False)
            if i:
                span(m, T, (X, y[i - 1], .04), (X, b, .04), 0, 0, H, .016, 3)
                for k in range(3):                        # より合わせた太い線
                    wire(m, T, (X - .2 - .12 * k, y[i - 1], H - 1.9 - .22 * k), (X - .2 - .12 * k, b, H - 1.9 - .22 * k), .020 + .006 * k, .026)
        for a, b, za, zb in ((14.5, 31.4, 12.6, 13.0), (12.4, 31.4, 11.6, 11.2), (24.0, 31.4, 9.0, 11.8), (21.0, 31.4, 7.4, 11.0), (28.0, 31.4, 9.4, 10.4), (36.0, 56.9, 11.4, 12.6), (52.0, 56.9, 9.0, 11.6), (74, 82.4, 10, 12)):       # 道をまたぐ電線
            for k in range(2):
                wire(m, T, (-WX, a, za - .35 * k), (X, b, zb - .3 * k), .035 + .014 * k, .013)
        wire(m, T, (-WX - .6, 9.0, 12.8), (WX + 1, 14.5, 15.6), .012, .014)
        street_arm(m, T, (WX, 12.0, 0), 7.2, (-1, 0), 1.2)
        car(m, T, "van", C("#E6E6E4"), (2.45, 42.5, .03), 0.0)
        cone(m, T, 3.2, 24.4, .05)
        cone(m, T, 3.2, 26.2, .05)
        pot(m, T, M, (-3.85, 19.2, .05), .2, .3, "leaf_deep", 90, .5)
        pot(m, T, M, (3.75, 21.9, .05), .2, .3, "leaf_green", 90, .5)
    put("Downtown_Street_Things", c, S, street_things, 507)

    def far_flats(m):                                     # 通りの奥にかすむ、段々の高層住宅
        for x0, x1, y0, H in ((-12, -1, 236, 38), (-3, 6, 250, 49), (4, 15, 262, 43), (12, 24, 256, 33), (-26, -13, 262, 30)):
            homes.box_house(m, T, x0, y0, x1, y0 + 14, 0, H, "conc_white")
            homes.flat_roof(m, T, x0, y0, x1, y0 + 14, H, .8, "conc_white")
            for z in np.arange(3, H - 1, 3.0):
                m.box((x0 - .02, y0 - 1.3, z), (x1 + .02, y0, z + 1.15), T["conc_white"], .97)
                m.box((x0 + .3, y0 - .05, z + 1.15), (x1 - .3, y0, z + 2.7), T["alu_dark"], (1.7, 1.8, 2.0))
    put("Downtown_Far_Flats", c, S, far_flats, 509)

    def truck(m):
        car(m, T, "truck", C("#D8DADC"), (0, 0, 0))
        m.text("三咲運送", (0, -2.372, 1.75), (1, 0, 0), (0, 0, 1), .34, T["paint"], C("#2C4C84"), align=.5)
    put("Downtown_Truck", c, S, truck, 508, x=-2.3, y=27.2, z=.03, scale=1.12)


# ------------------------------------------------------------------ 目抜き通り
AV = dict(shop=16.4, walk=12.0, road=6.3, bed=3.35, fence=3.0)          # 真ん中からの距離：店・歩道のふち・植え込みの外・内・柵
H1, FH = 3.7, 3.6                                         # 店の1階と、上の階の高さ


def avenue_shop(m, T, w, floors, style, name, ink=("#F2F0EA", "#24262E"), sub=None, D=16.5):
    """目抜き通りの店。前の道は -y 側、敷地の真ん中が x=0"""
    r = m.rng
    H = H1 + (floors - 1) * FH + .5
    x0, x1 = -w / 2 + .02, w / 2 - .02
    wall = {"glass": "conc_white", "tile": "conc_white", "siding": "siding", "brick": "tile", "conc": "conc", "white": "conc_white", "frame": "stucco", "band": "conc"}[style]
    tint = {"glass": (.26, .27, .30), "siding": (.70, .72, .76), "conc": (.86, .87, .90), "frame": (.74, .70, .58), "white": 1.04, "tile": 1.06, "band": (.52, .51, .52)}.get(style)
    homes.pad(m, T, "lot", w, D + 1.0, 1.0, "conc")
    homes.box_house(m, T, x0, .3, x1, D, 0, H, wall, tint)
    homes.flat_roof(m, T, x0, .3, x1, D, H, .5, wall, tint)
    F = Face((x0, .3), (x1, .3))
    L = F.L
    # 1階：大きなガラスと、奥の明かり
    k = max(2, int(L / 3.0))
    for i in range(k):
        a, b = .35 + (L - .7) * i / k, .35 + (L - .7) * (i + 1) / k
        front(m, T, F, a + .05, b - .05, .1, 2.75, "glass", .62)
        for _ in range(3):                                # 店の中の色
            u, z = r.uniform(a + .3, b - .6), r.uniform(.3, 1.0)
            F.pane(m, u, u + r.uniform(.12, .5), z, z + r.uniform(.4, 1.3), .011, T["glow"], np.array(C(str(r.choice(["#C8483A", "#E0B23A", "#D88AA8", "#4A7AA8", "#E8E0D0", "#6A9A5A"])))) * r.uniform(.25, .60))
    F.box(m, 0, L, 2.8, 3.62, 0, .28, T["sign"], C(ink[0]))
    q = min(.52, (L - 1.0) / max(1, sum(1.02 if ord(c) > 255 else .62 for c in name)))
    m.text(name, F.p(L / 2, 3.21 - q * .36, .287), (*F.t, 0), (0, 0, 1), q, T["sign"], C(ink[1]), align=.5)
    # 上の階
    for i in range(floors - 1):
        z = H1 + i * FH
        if style == "glass":                              # 大きなガラスの箱が、少しずつずれて重なる
            o = .20 + .50 * ((i + 1) % 2)
            for a, b in ((z + .02, z + .30), (z + FH - .28, z + FH)):
                F.box(m, .04, L - .04, a, b, 0, o + .10, T["steel_dark"])
            n = max(3, int(L / 2.5))
            for j in range(n):
                a, b = .1 + (L - .2) * j / n, .1 + (L - .2) * (j + 1) / n
                F.pane(m, a, b, z + .3, z + FH - .28, o, T["pane_tree"], (.12 + .28 * i + r.uniform(-.1, .1), r.random(), .5))
                F.box(m, a - .04, a + .04, z + .3, z + FH - .28, 0, o + .07, T["steel_dark"])
            F.box(m, L - .14, L - .06, z + .3, z + FH - .28, 0, o + .07, T["steel_dark"])
        elif style in ("tile", "white"):
            a, b = L * .08, L * .92
            window(m, T, F, L / 2, z + .35, b - a, 2.55, "alu", "fix", False)
            F.pane(m, a, b, z + .35, z + 2.90, .016, T["pane_tree"], (.30, r.random(), .5))
            for u in np.linspace(a, b, 5)[1:-1]:
                F.box(m, u - .03, u + .03, z + .35, z + 2.90, .01, .06, T["alu"])
        elif style == "siding":
            if i == floors - 2:                           # いちばん上は、細い格子の横長の窓
                window(m, T, F, L * .5, z + 1.1, L * .78, 1.35, "alu_dark", "fix", curtain=.1)
                for u in np.arange(L * .11, L * .89, .42):
                    F.box(m, u, u + .035, z + 1.1, z + 2.45, .02, .10, T["alu_dark"])
            else:
                F.box(m, .1, L - .1, z + .05, z + .5, 0, .08, T["conc_white"])
                n = max(3, int(L / 1.5))
                F.pane(m, L * .06, L * .94, z + .5, z + 3.2, .02, T["pane_tree"], (.35, r.random(), .5))
                for u in np.linspace(L * .06, L * .94, n + 1):
                    F.box(m, u - .035, u + .035, z + .5, z + 3.2, .02, .10, T["alu_dark"])
                F.box(m, L * .06, L * .94, z + 2.35, z + 2.42, .02, .10, T["alu_dark"])
        elif style == "brick":
            n = max(3, int(L / 2.4))
            for j in range(n):
                window(m, T, F, L * (j + .5) / n, z + .85, 1.25, 1.9, "white")
                F.box(m, L * (j + .5) / n - .8, L * (j + .5) / n + .8, z + 2.85, z + 3.05, 0, .10, T["conc_white"])
        elif style == "conc":
            n = max(3, int(L / 1.9))
            for j in range(n):
                window(m, T, F, L * (j + .5) / n, z + .45, .8, 2.7, "alu_dark", "fix", False)
        elif style == "band":                             # 上に看板の帯、真ん中に大きな窓
            window(m, T, F, L * .52, z + .35, L * .74, 2.05, "alu_dark", "fix", False)
            for u in np.linspace(L * .15, L * .89, 6)[1:-1]:
                F.box(m, u - .025, u + .025, z + .35, z + 2.4, .01, .06, T["alu_dark"])
        else:                                             # ななめの枠とガラス
            F.pane(m, .3, L - .3, z + .1, z + FH - .1, .02, T["pane_tree"], (.45, r.random(), .5))
            for u in np.linspace(.3, L - .3, max(3, int(L / 1.4))):
                F.box(m, u - .03, u + .03, z + .1, z + FH - .1, .02, .10, T["alu_dark"])
    if style == "frame":                                  # 黄色い、ななめの太い枠
        y = .35
        for a, b in (((.2, H1 + .1), (L * .42, H + .3)), ((L * .42, H + .3), (L - .2, H + .3)), ((L - .2, H + .3), (L - .2, H1 + .1))):
            m.beam(F.p(a[0], a[1], y), F.p(b[0], b[1], y), .32, .55, T["paint"], C("#C9AE3E"), up=(*F.n, 0))
    if sub:                                               # 2階の窓の、切り文字
        z = H1 + FH - 1.35
        for i, s in enumerate(sub):
            q = min(.72, (L - 2) / max(1, sum(1.02 if ord(c) > 255 else .62 for c in s)))
            m.text(s, F.p(L * .36, z - i * .84, .024), (*F.t, 0), (0, 0, 1), q, T["paint"], (.95, .95, .93))
    if style == "tile" and sub:                           # 奥へ下げた、ガラスの最上階
        homes.box_house(m, T, x0 + .5, 4.2, x1 - .5, D - 1, H, H + 3.4, "conc", (.62, .62, .64))
        homes.flat_roof(m, T, x0 + .5, 4.2, x1 - .5, D - 1, H + 3.4, .3, "conc", (.62, .62, .64))
        G = Face((x0 + .5, 4.2), (x1 - .5, 4.2))
        G.pane(m, .3, G.L - .3, H + .5, H + 3.1, .02, T["pane"], (.4, .8, .5))
        for u in np.linspace(.3, G.L - .3, 8):
            G.box(m, u - .035, u + .035, H + .5, H + 3.1, .02, .10, T["alu"])
        fence = Face((x0 + .15, .5), (x1 - .15, .5))
        for zz in (H + .85, H + 1.15):
            m.rod(fence.p(0, zz), fence.p(fence.L, zz), .02, T["alu"], 5)
    else:
        homes.rooftop(m, T, x0 + .6, 1.2, x1 - .6, D - .6, H, "conc_white", r.random() < .4)
    if style == "band":                                   # 店の名の帯と、赤い袖看板
        F.box(m, 0, L, H - .55, H + .5, 0, .12, T["conc"], (.42, .41, .42))
        q = min(.50, (L - 1.2) / sum(1.02 if ord(c) > 255 else .62 for c in name))
        m.text(name, F.p(L * .5, H - .22, .125), (*F.t, 0), (0, 0, 1), q, T["paint"], (.95, .95, .93), align=.5)
        F.box(m, .02, .12, 3.4, 8.2, .1, .85, T["sign"], C("#B52A34"))
        for i, c in enumerate(("#3A4A5E", "#E9E6DE", "#4A8A6A", "#8AA0B0", "#C9A23A")):
            F.box(m, -.02, .16, 3.7 + i * .62, 4.15 + i * .62, .85, 1.75, T["sign"], C(c))
    if style in ("siding", "white"):
        awning(m, T, F, .4, L * .55, 2.8, 1.2, C({"siding": "#3A3C44", "white": "#4E8A5E"}[style]), None, .45)
    if style in ("brick", "conc") or r.random() < .3:     # 袖看板
        u = L - .25 if r.random() < .5 else .25
        c = C(str(r.choice(["#B5352C", "#2E7046", "#2B4C84", "#E8E2D0"])))
        top = min(H - .3, 8.6)
        F.box(m, u - .06, u + .06, 4.2, top, .15, .95, T["sign"], c)
        for s in (-1, 1):
            m.text(name.replace(" ", "")[:5], F.p(u + s * .066, top - .25, .55), (*(F.n * s), 0), (0, 0, 1), min(.6, (top - 4.6) / 5.2), T["sign"], (.1, .1, .12) if sum(c) > 1.5 else (.94, .93, .9), vertical=True)


SHOPS = [(13.0, 2, "tile", "CAFE & BAKERY", ("#26262C", "#F4F0E6"), ("CLOVER", "AND", "THYME")), (9.6, 2, "band", "Kinoha FASHION 服", ("#4A4648", "#D8342E"), None), (13.4, 3, "siding", "くらしの道具店", ("#2E3036", "#F0EEE8"), None),
         (8.4, 2, "white", "FLOWER 花つむぎ", ("#E9EDEE", "#2E7046"), None), (12.0, 2, "frame", "BOOKS 木の葉", ("#5A2E32", "#F2E6D0"), None), (15.0, 4, "glass", "GALLERIA やしろぎ", ("#1E2126", "#E8E6E0"), None),
         (11.0, 3, "brick", "洋菓子 みもざ", ("#6A3A34", "#F4E8D8"), None), (12.0, 4, "conc", "靴 と 鞄", ("#E8E4DA", "#24262E"), None), (9.6, 2, "brick", "喫茶 並木", ("#4A3428", "#F0E2C8"), None),
         (15.6, 3, "glass", "STUDIO 304", ("#24262A", "#F0F0EC"), None), (12.6, 2, "tile", "めがね院", ("#F2F0EA", "#2B4C84"), None), (14.0, 3, "conc", "RECORDS 音の森", ("#24262E", "#E8C24A"), None)]
# 店の並び（SHOPS の番号）と、始まりの y。近くの並びは参考画像のとおり
ROWS = {1: (-18.6, [7, 6, 9, 0, 1, 2, 3, 4, 10, 6, 11, 8, 5, 7, 0, 3, 2, 9, 1, 4]), -1: (-20.0, [5, 5, 5, 5, 7, 3, 11, 8, 9, 2, 6, 10, 0, 4, 1, 7, 9, 3])}


def lamp(m, T):
    """黒い古風な街灯（高さ 5.7 m）"""
    k = T["steel_dark"]
    m.lathe([(.20, 0), (.20, .08), (.13, .14), (.12, .95), (.15, 1.0), (.085, 1.12), (.070, 1.2), (.058, 4.40), (.09, 4.44), (.09, 4.50), (.045, 4.56), (.045, 4.66), (.14, 4.76)], k, seg=12)
    for i in range(4):                                    # 逆さの四角すいのガラスと枠
        a, b = math.pi / 4 + i * math.pi / 2, math.pi / 4 + (i + 1) * math.pi / 2
        p = [np.array([q * math.cos(t), q * math.sin(t), z]) for t, q, z in ((a, .15, 4.78), (b, .15, 4.78), (b, .28, 5.22), (a, .28, 5.22))]
        m.add(p, [(0, 1, 2, 3)], T["glow"], np.array([(.30, .32, .30)]))
        for u, v, w in ((p[0], p[3], .016), (p[3], p[2], .020), (p[0], p[1], .018), ((p[0] + p[1]) / 2, (p[2] + p[3]) / 2, .010)):
            m.rod(u, v, w, k, 4)
    m.lathe([(.34, 5.22), (.31, 5.27), (.11, 5.47), (.055, 5.49), (.055, 5.55), (0, 5.66)], k, seg=4, smooth=False)


FENCE = 2.65                                              # 柵の柱の間隔


def rail_fence(m, T):
    """木の柵の1区画。+y へのびる"""
    m.block((-.105, -.105, -.2), (.105, .105, .86), T["fence_wood"])
    m.box((-.125, -.125, .86), (.125, .125, .91), T["steel_dark"], .8)
    for z in (.27, .60):
        m.block((-.035, .10, z), (.035, FENCE - .10, z + .165), T["fence_wood"], tint=m.jitter(.08))


def main(w):
    T, M, S, c = w.T, w.M, MAIN, w.c["Main"]
    A = AV
    Y0, Y1 = -23.3, 427.3

    def ground(m):
        slab(m, -A["fence"] - .2, A["fence"] + .2, Y0 + 6, Y1 - 6, T["flag"], .16)
        for s in (-1, 1):
            q = lambda a, b, mat, z, t=1.0: slab(m, *sorted((s * a, s * b)), Y0, Y1, mat, z, t)
            q(A["walk"], A["shop"] + .4, T["walk_red"], .15)
            q(A["shop"] + .4, 34.3, T["lot"], .12)
            q(A["road"], A["walk"], T["asphalt"], .02)
            q(A["walk"] - .5, A["walk"] - .02, T["gutter"], .03)
            a, b = sorted((s * A["walk"], s * (A["walk"] - .15)))
            m.block((a, Y0, 0), (b, Y1, .16), T["curb"])
            e = A["bed"] + (.85 if s < 0 else 0)          # 左は、柵と植え込みのあいだに細い溝の列がある
            slab(m, *sorted((s * e, s * A["road"])), Y0 + 6, Y1 - 6, T["yard"], .12)
            slab(m, *sorted((s * (A["fence"] + .2), s * e)), Y0 + 6, Y1 - 6, T["gutter"], .10, .40)
            for x in (s * (A["road"] - .09), s * (e + .09)):         # 植え込みの縁の石
                k = .62 if abs(x) < 5 else 1.2
                for y in np.arange(Y0 + 6, 90, k):
                    m.box((x - .10, y, .0), (x + .10, y + k * .97, .30 + m.rng.uniform(-.014, .014)), T["curb"], m.jitter(.16, .02) * .82, .02 if y < 30 else 0)
                m.block((x - .09, 90, 0), (x + .09, Y1 - 6, .29), T["curb"], tint=.82)
            slab(m, *sorted((s * (A["road"] + .35), s * (A["road"] + .43))), Y0, Y1, T["line"], .030)
            for y in np.arange(Y0 + 8, Y1 - 10, 10.0):
                x = s * (A["road"] + A["walk"]) / 2
                slab(m, x - .06, x + .06, y, y + 5, T["line"], .030)
        for y0, y1 in ((Y0, Y0 + 6), (Y1 - 6, Y1)):       # 両はしで、左右の車道がつながる
            slab(m, -A["road"], A["road"], y0, y1, T["asphalt"], .02)
        for y0 in (118.0, 262.0):                         # 遊歩道を横切る道
            slab(m, -A["road"], A["road"], y0, y0 + 5, T["walk"], .32)
            for s in (-1, 1):
                for x in np.arange(A["road"] + .4, A["walk"] - .4, .95):
                    slab(m, *sorted((s * x, s * (x + .48))), y0, y0 + 5, T["line"], .032)
        n = 2600                                          # 柵ぎわに集まる落ち葉
        x = m.rng.choice([-1, 1], n) * (A["fence"] - np.abs(m.rng.normal(0, .55, n)))
        p = np.column_stack([x, m.rng.uniform(.5, 60, n), np.full(n, .168)])
        leaf_quads(m, M["leaf_gold"], p, unit(m.rng.normal(0, .16, (n, 3)) + (0, 0, 1)), m.rng.uniform(.035, .075, n), m.rng.uniform(.3, 1, n))
    put("Main_Ground", c, S, ground, 601)

    K, G = street.Kit("Town_Avenue"), w.grove()
    for i, q in enumerate(SHOPS):
        K.add("avenue_%d" % i, lambda m, q=q: avenue_shop(m, T, *q), 630 + i)
    K.add("lamp", lambda m: lamp(m, T), 645)
    K.add("fence", lambda m: rail_fence(m, T), 646)

    def tuft(m, far):                                     # 枯れ草の植え込み（1.5 m 四方）
        r = m.rng
        n = 260 if far else 700
        p = np.column_stack([r.uniform(-.75, .75, n), r.uniform(-.75, .75, n), np.zeros(n)])
        grass_blades(m, M["leaf_dry"], p, r.uniform(.24, .56, n), .022 if far else .012, .42, (.40, 1.0), seg=2)
        n = 500 if far else 3000                          # 枯れた細かい葉の、こんもりしたかたまり
        x, y = r.uniform(-.75, .75, (2, n))
        z = .44 + .07 * np.sin(x * 5 + m.rng.uniform(0, 6)) * np.cos(y * 4.3) - .16 * (np.abs(x) / .75) ** 3 - .30 * r.random(n) ** 2.5
        leaf_quads(m, M["leaf_dry"], np.column_stack([x, y, z]), unit(r.normal(0, .8, (n, 3)) + (0, 0, .7)), (.085 if far else .045) * r.uniform(.6, 1.3, n), .30 + 1.3 * (z - .1) + r.normal(0, .16, n), shade_nrm=unit(r.normal(0, .3, (n, 3)) + (0, 0, 1)))
    for i in range(3):
        K.add("tuft_%d" % i, lambda m: tuft(m, False), 650 + i)
    K.add("tuft_far", lambda m: tuft(m, True), 655)

    def walk_rail(m):                                     # 歩道の低いさく
        for y in (0, 2.0):
            m.rod((0, y, 0), (0, y, .82), .03, T["white"], 8, tint=(.80, .72, .74))
        for z in (.35, .78):
            m.rod((0, 0, z), (0, 4.0, z), .022, T["white"], 6, tint=(.80, .72, .74))
    K.add("walk_rail", walk_rail, 656)

    r = np.random.default_rng(602)

    def strew(name, key, x, y, z=0.0, turn=0.0, scl=1.0, K=K):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        X, Y = S.world(x, y)
        i = np.array([K[k] for k in key]) if not isinstance(key, str) else K[key]
        street.strew(name, c, K.c, np.column_stack([X, Y, S.z + np.broadcast_to(z, X.shape)]), i, np.broadcast_to(np.asarray(turn, float) + S.a - math.pi / 2, X.shape), scl)

    cross = lambda y: ((y > 115.0) & (y < 126.0)) | ((y > 259.0) & (y < 270.0))
    for s, first in ((-1, [-9.0, -1.6, 6.7, 9.4, 16.5, 23.7]), (1, [-6.0, .6, 6.9, 13.3, 19.6, 25.6])):
        q = np.r_[first, np.arange(first[-1] + 7.6, 419, 7.6)]
        q = q[~cross(q)]
        n = len(q)
        k = r.integers(0, 4, n)
        if s < 0:
            k[2:4] = 0, 1                                 # 左の手前：太い幹と細い幹
        size = r.uniform(.90, 1.12, n)
        strew("Main_Keyaki_" + "LR"[s > 0], ["keyaki_%d" % i for i in k], s * 5.0 + r.normal(0, .12, n), q, .1, r.uniform(0, 6.28, n), size, G)
        f = np.arange(Y0 + 6.4, Y1 - 8, FENCE)
        f = f[~cross(f) & ~cross(f + FENCE)]
        strew("Main_Fence_" + "LR"[s > 0], "fence", s * A["fence"], f, .13)
        t = np.arange(Y0 + 7, Y1 - 7, 1.25)
        t = t[~cross(t) & ~cross(t + 1)]
        for x in ((5.6, 4.85) if s < 0 else (4.1, 5.5)):
            near = t < 60
            strew("Main_Dry_Grass_%s%d" % ("LR"[s > 0], x), ["tuft_%d" % k if a else "tuft_far" for k, a in zip(r.integers(0, 3, len(t)), near)], s * x + r.normal(0, .06, len(t)), t, .12, r.uniform(0, 6.28, len(t)), r.uniform(.85, 1.12, len(t)))
        g = np.arange(Y0 + 1, Y1 - 5, 4.0)
        strew("Main_Walk_Rail_" + "LR"[s > 0], "walk_rail", s * (A["walk"] + .22), g[~cross(g + 2)], .15)
        ly = np.r_[-11.7, np.arange(11.3, 418, 23.0)] + (10.0 if s < 0 else 0)
        strew("Main_Lamps_" + "LR"[s > 0], "lamp", s * (A["fence"] - .38), ly[~cross(ly) & (ly < 418)], .16)
        g = np.arange(20.5, 418, 23.0)
        strew("Main_Walk_Lamps_" + "LR"[s > 0], "lamp", s * (A["walk"] + .7), g[~cross(g)], .15, 0.0, .80)

    for s, (y, order) in ROWS.items():                    # 店
        i = 0
        while y < 418:
            k = order[i % len(order)]
            wd = SHOPS[k][0]
            for gap in (171.0, 330.0):                    # 横道のすきま
                if y < gap < y + wd:
                    y = gap + 3.0
            if y + wd > 427:
                break
            K.copy("avenue_%d" % k, "Main_Shop_%s%02d" % ("LR"[s > 0], i), c, S, s * (A["shop"] - .3), y + wd / 2, .13, -s * math.pi / 2)
            y += wd
            i += 1

    def things(m):                                        # 旗・置き看板・車
        for i, (y, col, s) in enumerate(((24.2, "#D8B02E", "◆"), (26.2, "#33508E", "★"), (28.4, "#2E7A58", "●"), (30.6, "#C8342E", "▲"))):
            x, z = A["shop"] + .9, 8.6
            m.rod((x, y, z - .6), (x, y, z + 3.2), .025, T["alu"], 6)
            g = np.linspace(0, 1, 7)
            G = np.stack([np.column_stack([x - .05 - g * .85, y + .10 * np.sin(g * 5 + i), z + 3.1 - g * .42 - h * (1 - .45 * g)]) for h in (0, .95)], 1)
            m.grid(G, T["paint"], C(col), smooth=True)
            m.text(s, (x - .20, y - .10, z + 2.32), (-1, 0, 0), (0, 0, 1), .34, T["paint"], (.95, .95, .92))
        aboard(m, T, 14.6, 22.4, .7, .95, "#23252B", [("本日の", .5, .08, .22, "#E8E4D8", False), ("スープ", .5, .36, .26, "#F0D890", False), ("450円", .5, .68, .26, "#E8E4D8", False)], .15, -.5)
        aboard(m, T, 14.8, 40.0, .6, .9, "#E8E2D4", [("SALE", .5, .12, .34, "#C8342E", False), ("最終日", .5, .52, .28, "#24262E", False)], .15, -.5)
        for s, y, t, bg in ((1, 20.5, "春の市", "#2E7A44"), (1, 66.5, "お茶", "#2E7A44"), (-1, 20.5, "写真展", "#2B4C84"), (-1, 43.5, "冬物市", "#2B4C84"), (1, 89.5, "古本市", "#8E3A2A"), (-1, 89.5, "絵画展", "#6A3A5A")):      # 街灯の旗
            x = s * (A["walk"] + .7)
            m.box((x + .07, y - .02, 1.75), (x + 1.02, y + .02, 3.35), T["paint"], C(bg))
            for z in (1.72, 3.38):
                m.rod((x, y, z), (x + 1.06, y, z), .015, T["steel_dark"], 5)
            m.text(t, (x + .55, y - .03, 3.24), (1, 0, 0), (0, 0, 1), .47, T["paint"], (.94, .93, .88), vertical=True)
        for x, y, kind, col, tn in ((-10.6, 62, "sedan", "#D8DADC", 0), (-7.9, 88, "van", "#8A97A8", 0), (-10.6, 131, "kei", "#E8E4D8", 0), (10.6, 75, "sedan", "#3A4048", math.pi), (7.9, 112, "kei", "#C9A7A0", math.pi), (10.6, 158, "van", "#E4E6E8", math.pi)):
            car(m, T, kind, C(col), (x, y, .02), tn)
        for i in range(5):
            bicycle(m, T, (13.4, 45.0 + i * .8, .15), 1.35, C(["#3A5A8A", "#A8A8A8", "#7A2A2A", "#2A3A34", "#C9C2A8"][i]))
        for y, x in ((26.0, 15.6), (30.6, 15.6), (52.0, 15.6), (24.0, -15.4), (39.0, -15.4)):
            pot(m, T, M, (x, y, .15), .28, .45, "leaf_deep", 220, .9, (.30, .29, .28))
        # 店のうしろの高い建物：れんが色のビルと、青いガラスのビル
        for y0, y1, x0, x1, H, mat, t in ((12.5, 34.5, 25.0, 35.8, 25.0, "tile", (1.12, 1.10, 1.08)), (52.0, 76.0, 27.0, 36.0, 36.5, "fac_glass", (.62, 1.15, 1.45))):
            homes.box_house(m, T, x0, y0, x1, y1, 0, H, mat, t)
            homes.flat_roof(m, T, x0, y0, x1, y1, H, .9, "conc_white")
            homes.rooftop(m, T, x0 + .5, y0 + .5, x1 - .5, y1 - .5, H, "conc_white")
            if mat == "tile":
                for f in (Face((x0, y1), (x0, y0)), Face((x0, y0), (x1, y0)), Face((x1, y1), (x0, y1))):
                    for z in np.arange(11.2, H - 2, 3.4):
                        for u in np.arange(1.9, f.L - 1, 3.4):
                            window(m, T, f, u, z, 1.7, 1.7, "white", curtain=.15)
    put("Main_Things", c, S, things, 603)
