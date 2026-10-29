# -*- coding: utf-8 -*-
"""
check_run_imu.py —— 不開 Isaac，看「已經訓練好的 run」當初的 base_ang_vel / projected_gravity 讀的是 IMU 還是 base_link

用法：
    python3 check_run_imu.py

原理：train.py 會把整個 env 設定存成 logs/rsl_rl/<實驗>/<run>/params/env.yaml。
這裡讀那份檔，看 observations.policy.<項目>.params.asset_cfg.name 和 scene.imu。
"""

import glob
import os

import yaml

# ---- 設定（直接改這裡）----
LOG_ROOT = os.path.expanduser("~/IsaacLab/logs/rsl_rl")     # 你的 logs 位置
RUN_GLOB = "*/*"                                            # 實驗/run；只看某一個就改成例如 "kid2026/2026-10-29_*"
TERMS = ("base_ang_vel", "projected_gravity")


def check(yaml_path):
    with open(yaml_path, encoding="utf-8") as f:
        cfg = yaml.unsafe_load(f)          # env.yaml 裡有 !!python/tuple 之類的標籤；這是自己電腦上的檔案
    scene_imu = (cfg.get("scene") or {}).get("imu")
    out = []
    for t in TERMS:
        params = (((cfg.get("observations") or {}).get("policy") or {}).get(t) or {}).get("params") or {}
        ac = params.get("asset_cfg")
        name = ac.get("name") if isinstance(ac, dict) else None
        if name == "imu" and scene_imu:
            out.append(f"{t}=IMU")
        elif name == "imu":
            out.append(f"{t}=imu（但 scene 裡沒有 imu？）")
        else:
            out.append(f"{t}=base_link（asset_cfg={name or '沒設 → 預設 robot'}）")
    prim = scene_imu.get("prim_path") if isinstance(scene_imu, dict) else None
    return out, prim


def main():
    paths = sorted(glob.glob(os.path.join(LOG_ROOT, RUN_GLOB, "params", "env.yaml")))
    if not paths:
        print(f"在 {LOG_ROOT}/{RUN_GLOB}/params/ 找不到 env.yaml，改上面的 LOG_ROOT / RUN_GLOB")
        return
    for p in paths:
        run = os.path.relpath(os.path.dirname(os.path.dirname(p)), LOG_ROOT)
        try:
            res, prim = check(p)
            print(f"{run:<45s} {'  '.join(res)}" + (f"  scene.imu={prim}" if prim else ""))
        except Exception as e:  # 某一份壞掉不要影響其他份
            print(f"{run:<45s} 讀不了：{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
