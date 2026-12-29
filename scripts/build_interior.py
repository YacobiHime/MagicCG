# -*- coding: utf-8 -*-
"""洋館の内観を組み立てる：玄関ホールと階段・2階の廊下・寝室・リビング・台所・3階ホール。

使い方（Blender）
  Scripting タブでこのファイルを開いて ▶ を押す。Scene が9つできる：
    Hall_Night  … 夜の玄関ホール（参考画像1）      Entrance  … 薄暗い玄関（参考画像2）
    Hall_Day    … 昼の玄関ホール（参考画像3）      Hall_Front … 階段の下から玄関の側（参考画像4）
    Hall_3F     … 階段を上りきった先の3階ホール    Corridor  … 2階の廊下（参考画像5）
    Bedroom     … 寝室（参考画像6）                Living    … リビング（参考画像7）
    Kitchen     … 朝の台所
使い方（コマンドライン）
  blender -b -P scripts/build_interior.py -- --save render_out/interior.blend --render render_out/interior
  オプション: --only hall_night,living（作る構図）  --percent 50  --samples 64
注意: 実行すると、いま開いているファイルの中身はすべて消える。描画は Cycles 専用（EEVEE では窓と照明の光が正しく出ない）。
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
    raise RuntimeError("magiccg フォルダが見つかりません。scripts/build_interior.py を「開く」で読み込んでから実行してください。")


_p = find_package()
if _p not in sys.path:
    sys.path.insert(0, _p)

import magiccg                                                       # noqa: E402
from magiccg import kit, materials, scene, parts, furniture, patterns, interior_mats, hall, upstairs, living, kitchen, period, interior  # noqa: E402

for _m in (kit, materials, scene, parts, furniture, patterns, interior_mats, hall, upstairs, living, kitchen, period, interior):
    importlib.reload(_m)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(interior.VIEWS), help="作る構図をカンマ区切りで： " + " ".join(interior.VIEWS))
    ap.add_argument("--save")
    ap.add_argument("--render")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=160)
    a = ap.parse_args(argv)
    views = a.only.split(",")
    for v in views:
        if v not in interior.VIEWS:
            ap.error("--only に使える名前： " + " ".join(interior.VIEWS))
    t0 = time.time()
    scene.clear()
    M = interior_mats.build()
    C = interior.build_rooms(M, views)
    done = [interior.VIEWS[v](M, C) for v in views]
    if getattr(bpy.context, "window", None):
        bpy.context.window.scene = done[0]
    for s in list(bpy.data.scenes):
        if s not in done:
            bpy.data.scenes.remove(s)
    print("描画に使う装置", interior.use_gpu())
    print("組み立て %.1f 秒" % (time.time() - t0))
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        scene.forget_paths()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save), compress=True)
    for s in done if a.render else []:
        s.cycles.samples = a.samples
        s.render.resolution_percentage = a.percent
        s.render.filepath = os.path.join(os.path.abspath(a.render), s.name.lower() + ".png")
        bpy.ops.render.render(write_still=True, scene=s.name)
        print("描画", s.render.filepath, "%.1f 秒" % (time.time() - t0))


main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
