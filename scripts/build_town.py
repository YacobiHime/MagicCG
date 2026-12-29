# -*- coding: utf-8 -*-
"""洋館のまわりの町（三咲町・社木）を、洋館とつなげて組み立てる。門の前の道を右へ進むとアスファルトの坂になり、丘を下りて町へ出る。

使い方（Blender）
  Scripting タブでこのファイルを開いて ▶ を押す。町は大きいので、終わるまで 2〜3 分かかる。描画では、メモリーを 7 GB ほど、GPU のメモリーを 4.5 GB ほど使う。
  Scene「Town」    町と洋館の全体。カメラ（Town_Cam_Aerial, Town_Cam_Hill, Town_Cam_Station など）を選び、Ctrl+テンキー0 で切り替える。
  Scene「Town_…」  参考画像ごとの場面。同じ町を、画像と同じカメラ・光・天気で写す。「Town_Map」は、地図と同じ範囲を真上から写す。
  Scene「House」   洋館。部屋の中はこちらを使う（build_house.py と同じ）。
使い方（コマンドライン）
  blender -b -P scripts/build_town.py -- --save render_out/town.blend --render render_out/town
  オプション: --views rain,aerial（描く場所）  --percent 50  --samples 64  --draft（木を減らして早く確かめる）  --no-house（洋館を省く）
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
    raise RuntimeError("magiccg フォルダが見つかりません。scripts/build_town.py を「開く」で読み込んでから実行してください。")


_p = find_package()
if _p not in sys.path:
    sys.path.insert(0, _p)

import magiccg                                                       # noqa: E402
from magiccg import (kit, materials, scene, gate, mansion, plants, world, parts, furniture, patterns, interior_mats, hall, upstairs, living, kitchen, period, interior, plan, rooms, props, house, west1, back, west2, east2, west3, drive, estate,    # noqa: E402
                     townmap, town_mats, townkit, homes, street, weather, grove, hillside, uptown, campus, park, funfair, landmarks, town)

for _m in (kit, materials, scene, gate, mansion, plants, world, parts, furniture, patterns, interior_mats, hall, upstairs, living, kitchen, period, interior, plan, rooms, props, house, west1, back, west2, east2, west3, drive, estate,
           townmap, town_mats, townkit, homes, street, weather, grove, hillside, uptown, campus, park, funfair, landmarks, town):
    importlib.reload(_m)


def main(argv):
    names = [*town.VIEWS, "map", *town.CAMERAS]
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default=",".join(names), help="描く場所をカンマ区切りで： " + " ".join(names))
    ap.add_argument("--save")
    ap.add_argument("--render")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=160)
    ap.add_argument("--draft", action="store_true", help="木や葉を減らして早く確かめる")
    ap.add_argument("--no-house", action="store_true", help="洋館を省いて、町だけを作る")
    a = ap.parse_args(argv)
    views = a.views.split(",")
    for v in views:
        if v not in names:
            ap.error("--views に使える名前： " + " ".join(names))
    t0 = time.time()
    scene.clear()
    materials.SHADING = "paint"
    M, I, T, F = materials.build(), interior_mats.build(), town_mats.build(), weather.materials()
    est, s, cams, places = town.build(M, I, T, F, plants.Library(M, draft=a.draft), a.draft, not a.no_house)
    if getattr(bpy.context, "window", None):
        bpy.context.window.scene = s
    for o in list(bpy.data.scenes):
        if o not in (est, s, *places.values()):
            bpy.data.scenes.remove(o)
    print("描画に使う装置", interior.use_gpu())
    print("組み立て %.1f 秒" % (time.time() - t0))
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        scene.forget_paths()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save), compress=True)
    for v in views if a.render else []:
        q = places.get(v, s)
        cam = cams[v] if q is s else q.camera
        q.camera = cam
        q.render.resolution_x, q.render.resolution_y = cam["size"]
        q.cycles.samples = a.samples
        q.render.resolution_percentage = a.percent
        q.render.filepath = os.path.join(os.path.abspath(a.render), v + ".png")
        bpy.ops.render.render(write_still=True, scene=q.name)
        print("描画", q.render.filepath, "%.1f 秒" % (time.time() - t0))


main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
