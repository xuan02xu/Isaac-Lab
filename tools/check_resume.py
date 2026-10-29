# -*- coding: utf-8 -*-
"""
check_resume.py —— 接續訓練（--resume）前，確認舊的 .pt 跟現在的程式相容
========================================================================

用法（不需要 Isaac Sim，一般 python 就能跑）：
    python tools/check_resume.py logs/rsl_rl/kid2026/2026-10-06_16-00-00

它會讀那次訓練存下來的 params/env.yaml 裡的 kid_contract，
跟現在 contract.py 的內容逐項比對：
    全部一樣 → 印出接續訓練的指令，exit 0
    有不一樣 → 列出差異，exit 1（這時候不要 --resume，舊 .pt 會默默做錯事或直接報錯）

為什麼需要這個：觀測維度改了，rsl_rl 載入 .pt 時會報錯；但步態週期、站姿、關節順序
這類「不改形狀」的東西改了，載入完全正常，policy 卻是在錯的前提下動作。
"""

import importlib.util
import math
import os
import sys

import yaml


class _TolerantLoader(yaml.SafeLoader):
    """Isaac Lab 存的 env.yaml 裡有 !!python/tuple 之類的標籤，SafeLoader 不認得 → 當成一般序列讀。"""


def _python_tag(loader, suffix, node):
    """把任何 !!python/xxx 標籤的節點照它的形狀讀成 list / dict / 純量，不建立 Python 物件。"""
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


# 所有以 python/ 開頭的標籤都交給 _python_tag 處理
_TolerantLoader.add_multi_constructor("tag:yaml.org,2002:python/", _python_tag)


def load_current_contract() -> dict:
    """讀現在程式裡的 contract.py，回傳 as_dict() 的結果。

    直接用檔案路徑載入，不 import kid 套件 → 不需要 Isaac Lab（kid/__init__.py 會 import gymnasium 等）。
    """
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "contract.py")
    spec = importlib.util.spec_from_file_location("kid_contract", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.as_dict()


def load_run_contract(run_dir: str) -> dict | None:
    """讀某次訓練存下來的 kid_contract。run_dir 可以是 run 資料夾、某個 .pt、或 env.yaml 本身。

    回傳 None = env.yaml 裡沒有這一欄（加入 contract 機制之前訓練的）。
    """
    path = run_dir
    if os.path.isdir(path):
        path = os.path.join(path, "params", "env.yaml")
    elif path.endswith(".pt"):
        path = os.path.join(os.path.dirname(path), "params", "env.yaml")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 {path}")
    with open(path, encoding="utf-8") as f:
        env = yaml.load(f, Loader=_TolerantLoader)
    return env.get("kid_contract")


def _same(a, b) -> bool:
    """比對兩個值。數字容許 1e-6 的誤差（YAML 存浮點數會有捨入）；list 逐項遞迴比對。"""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def compare(old: dict, new: dict) -> list[str]:
    """逐項比對兩份 contract，回傳每一個差異的說明文字（空 list = 完全一致）。"""
    diffs = []
    for key in sorted(set(old) | set(new)):
        if key not in old:
            diffs.append(f"{key}: 舊的沒有這一項，現在是 {new[key]}")
        elif key not in new:
            diffs.append(f"{key}: 舊的是 {old[key]}，現在沒有這一項")
        elif not _same(old[key], new[key]):
            diffs.append(f"{key}:\n      舊 {old[key]}\n      新 {new[key]}")
    return diffs


def main(argv: list[str]) -> int:
    """回傳值就是程式的 exit code：0 = 相容、1 = 不相容或無法確認、2 = 用法錯誤。"""
    if len(argv) != 2:
        print(__doc__)
        return 2
    run_dir = argv[1]
    old = load_run_contract(run_dir)
    if old is None:
        print("✗ 這次訓練的 env.yaml 裡沒有 kid_contract —— 是舊版程式訓練的，無法確認相容性。")
        return 1
    diffs = compare(old, load_current_contract())
    if diffs:
        print("✗ contract 不一致，這個 .pt 不能接續訓練：")
        for d in diffs:
            print("   - " + d)
        return 1
    # 取出 run 資料夾的名字（給 --load_run 用）
    run = os.path.basename(os.path.normpath(run_dir if os.path.isdir(run_dir) else os.path.dirname(run_dir)))
    print("✓ contract 完全一致，可以接續訓練：")
    print("    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \\")
    print("        --task Isaac-Velocity-KID2026-v0 --headless \\")
    print(f"        --resume --load_run {run} --checkpoint model_XXXX.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
