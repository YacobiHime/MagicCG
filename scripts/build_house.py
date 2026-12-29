# -*- coding: utf-8 -*-
"""外観と内観を合体させた洋館を組み立てる。ふもとの門から坂道を上って前庭に着き、玄関から入って、階段・2階・寝室・リビング・台所・サンルームまで続いた1つの建物になる。

使い方（Blender）
  Scripting タブでこのファイルを開いて ▶ を押す。Scene「House」が1つできる。
  カメラは見る場所ごとにある（House_Gate, House_Front, House_Hall など）。選んで Ctrl+テンキー0 で切り替える。
  「ビュー → ナビゲーション → ウォークナビゲーション」で、建物の中を歩いて見て回れる。
使い方（コマンドライン）
  blender -b -P scripts/build_house.py -- --save render_out/house.blend --render render_out/house
  オプション: --views front,hall（描く場所）  --percent 50  --samples 64  --draft
注意: 実行すると、いま開いているファイルの中身はすべて消える。描画は Cycles 専用。
"""

import argparse
import importlib
import os
import sys
import time

import bpy


def find_package():
    """magiccg フォルダのある場所を探す（コマンドライン・テキストエディタのどちらからでも動くように）"""
    files = [globals().get("__file__", "")] + [bpy.path.abspath(t.filepath) for t in bpy.data.texts if t.filepath]
    if bpy.data.filepath:
        files += [os.path.join(os.path.dirname(bpy.data.filepath), d, "x") for d in ("scripts", os.path.join("..", "scripts"))]
    for f in files:
        d = os.path.dirname(os.path.abspath(f)) if f else ""
        if d and os.path.isdir(os.path.join(d, "magiccg")):
            return d
    raise RuntimeError("magiccg フォルダが見つかりません。scripts/build_house.py を「開く」で読み込んでから実行してください。")


_p = find_package()
if _p not in sys.path:
    sys.path.insert(0, _p)

import magiccg                                                       # noqa: E402
from magiccg import (kit, materials, scene, gate, mansion, plants, world, parts, furniture, patterns, interior_mats,    # noqa: E402
                     hall, upstairs, living, kitchen, period, interior, plan, rooms, props, house, west1, back, west2, east2, west3, drive, estate)

for _m in (kit, materials, scene, gate, mansion, plants, world, parts, furniture, patterns, interior_mats, hall, upstairs, living, kitchen, period, interior, plan, rooms, props, house, west1, back, west2, east2, west3, drive, estate):
    importlib.reload(_m)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default=",".join(estate.VIEWS), help="描く場所をカンマ区切りで： " + " ".join(estate.VIEWS))
    ap.add_argument("--save")
    ap.add_argument("--render")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=160)
    ap.add_argument("--draft", action="store_true", help="木や葉を減らして早く確かめる")
    a = ap.parse_args(argv)
    views = a.views.split(",")
    for v in views:
        if v not in estate.VIEWS:
            ap.error("--views に使える名前： " + " ".join(estate.VIEWS))
    t0 = time.time()
    scene.clear()
    materials.SHADING = "paint"
    M = materials.build()
    I = interior_mats.build()
    s, cams, _ = estate.build(M, I, plants.Library(M, draft=a.draft), a.draft)
    if getattr(bpy.context, "window", None):
        bpy.context.window.scene = s
    for o in list(bpy.data.scenes):
        if o != s:
            bpy.data.scenes.remove(o)
    print("描画に使う装置", interior.use_gpu())
    print("組み立て %.1f 秒" % (time.time() - t0))
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        scene.forget_paths()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save), compress=True)
    for v in views if a.render else []:
        estate.use(s, cams[v])
        s.cycles.samples = a.samples
        s.render.resolution_percentage = a.percent
        s.render.filepath = os.path.join(os.path.abspath(a.render), v + ".png")
        bpy.ops.render.render(write_still=True, scene=s.name)
        print("描画", s.render.filepath, "%.1f 秒" % (time.time() - t0))


main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
