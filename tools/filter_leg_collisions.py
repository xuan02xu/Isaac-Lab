# -*- coding: utf-8 -*-
"""
filter_leg_collisions.py —— 轉完 USD 之後跑一次：關掉「同一條腿內」的自碰撞
==========================================================================

為什麼：convert_urdf.py 用 convex hull 當碰撞形狀。站姿時同一條腿隔一節的 link
（例如 hip_jointLink ↔ thightLink）hull 互相穿透，開自碰撞後一出生就有 ~8000 N 的假接觸，
機器人被彈倒（PhysX 只會自動過濾「直接相連」的父子 link）。
做法：在 USD 上加 UsdPhysics.FilteredPairsAPI —— 同一條腿的 6 個 link 兩兩不碰撞、
骨盆（base_link）跟兩腿的上半段不碰撞。左腳 ↔ 右腳、手 ↔ 腿照樣會碰撞（robot_cfg.py 要的就是這個）。

用法（在 IsaacLab 根目錄；每次重新轉檔之後都要再跑一次）：
    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/tools/filter_leg_collisions.py \\
        /home/xu/Downloads/kidurdf/USD/kid.usd --headless
"""

import argparse
import itertools

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("usd", type=str, help="convert_urdf.py 輸出的 kid.usd")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from pxr import Usd, UsdPhysics  # noqa: E402

LEG = ["hip_jointLink", "assLink", "thightLink", "calvesLink", "ankleLink", "soles_of_feetLink"]
PELVIS = "base_link"
PELVIS_NEAR = ["hip_jointLink", "assLink", "thightLink"]   # 骨盆附近的腿部 link


def main():
    stage = Usd.Stage.Open(args.usd)
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    pairs = []
    for side in "LR":
        names = [side + n for n in LEG]
        pairs += list(itertools.combinations(names, 2))
        pairs += [(PELVIS, side + n) for n in PELVIS_NEAR]
    missing = sorted({n for pr in pairs for n in pr if n not in bodies})
    if missing:
        raise RuntimeError(f"USD 裡找不到 rigid body：{missing}")
    for a, b in pairs:
        api = UsdPhysics.FilteredPairsAPI.Apply(bodies[a])
        rel = api.CreateFilteredPairsRel()
        if bodies[b].GetPath() not in rel.GetTargets():
            rel.AddTarget(bodies[b].GetPath())
    # 寫回 rigid body 所在的那一層（convert_urdf 會拆成 configuration/*.usd）
    stage.Save()
    print(f"[filter_leg_collisions] 加了 {len(pairs)} 組過濾 → {args.usd}")


main()
app.close()
