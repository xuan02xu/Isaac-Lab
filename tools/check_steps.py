# -*- coding: utf-8 -*-
"""
check_steps.py —— 量 policy 在「上下板子」地形（KID_TERRAIN=steps）的表現
========================================================================

用法（在 IsaacLab 根目錄，不用加參數；要改什麼就改下面「設定」那一段）：
    TERM=xterm ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/tools/check_steps.py --headless

做什麼：NUM_ENVS 台機器人分散在 steps 地形的每一格（10 列高度 × 20 行地形種類），每台朝隨機方向
照 SPEED 往前走 SECONDS 秒，最後依地形種類、板子高度分組印：
    摔倒比例、沒摔的那些台的平均前進速度（機身座標）
SECONDS 預設 8 秒：0.3 m/s × 8 s = 2.4 m，剛好走完一塊 5 m 地形的半邊（中間出生），不會走進隔壁那塊地形。
平地那一組當對照：板子組的數字接近平地 = 學會了。
"""

import argparse
import glob
import os
import re

from isaaclab.app import AppLauncher

# ── 設定 ──────────────────────────────────────────────────────────────
CHECKPOINT = None        # None = logs/rsl_rl/kid2026/ 最新的 run、最大的 model_XXXX.pt；或寫完整路徑
SPEED = 0.3              # 前進指令 [m/s]
SECONDS = 8.0            # 走幾秒
NUM_ENVS = 400           # 幾台（越多統計越準）
RANDOMIZE = True         # True = 跟 Play 一樣（摩擦、質量、馬達增益、延遲隨機）；False = 名目參數
# ─────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

# 環境變數要在 import env_cfg 之前設
os.environ["KID_TERRAIN"] = "steps"
os.environ["PLAY_SPEED"] = str(SPEED)
os.environ["PLAY_SIDE"] = "0"
os.environ["PLAY_YAW"] = "0"
os.environ["PLAY_PUSH"] = "0"
os.environ["PLAY_HOLD"] = "0"

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from importlib import metadata  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid import contract as C  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid import env_cfg as E  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.agents.rsl_rl_ppo_cfg import KIDPPORunnerCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-Velocity-KID2026-Play-v0"


def find_checkpoint() -> str:
    if CHECKPOINT is not None:
        return os.path.abspath(CHECKPOINT)
    runs = sorted(d for d in glob.glob("logs/rsl_rl/kid2026/*/") if glob.glob(d + "model_*.pt"))
    if not runs:
        raise FileNotFoundError("logs/rsl_rl/kid2026/ 底下找不到 model_*.pt（要在 IsaacLab 根目錄執行）")
    models = glob.glob(runs[-1] + "model_*.pt")
    return os.path.abspath(max(models, key=lambda p: int(re.findall(r"model_(\d+)\.pt", p)[0])))


def make_cfg():
    cfg = parse_env_cfg(TASK, num_envs=NUM_ENVS)
    cfg.scene.num_envs = NUM_ENVS
    g = cfg.scene.terrain.terrain_generator
    g.num_rows, g.num_cols = E.KID_STEPS_TERRAINS_CFG.num_rows, E.KID_STEPS_TERRAINS_CFG.num_cols   # Play 縮成 5×5，改回訓練的大小
    cfg.episode_length_s = SECONDS + 5.0          # 不會時間到 → 中途 done 的都是摔倒
    if not RANDOMIZE:
        cfg.events.physics_material = None
        cfg.events.add_base_mass = None
        cfg.events.actuator_gains = None
    return cfg


def col_type(col: int, names: list[str], cum: np.ndarray) -> str:
    """generator 依 proportion 把行（col）分給各地形種類（curriculum=True 時）。"""
    return names[int(np.searchsorted(cum, (col + 0.001) / E.KID_STEPS_TERRAINS_CFG.num_cols))]


def main():
    ckpt = find_checkpoint()
    env = RslRlVecEnvWrapper(gym.make(TASK, cfg=make_cfg()))
    base = env.unwrapped
    robot = base.scene["robot"]

    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = handle_deprecated_rsl_rl_cfg(KIDPPORunnerCfg(), metadata.version("rsl-rl-lib"))   # 跟 play.py 一樣
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=base.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=base.device)
    print(f"[check_steps] policy：{ckpt}")

    n = base.num_envs
    fell = torch.zeros(n, dtype=torch.bool, device=base.device)
    v_sum = torch.zeros(n, device=base.device)
    v_cnt = 0
    obs = env.get_observations()
    with torch.inference_mode():
        for k in range(int(round(SECONDS / base.step_dt))):
            obs, _, dones, _ = env.step(policy(obs))
            fell |= dones.bool()
            if (k + 1) * base.step_dt >= 2.0:                 # 起步 2 秒後才算速度
                v_sum += robot.data.root_lin_vel_b[:, C.FORWARD_AXIS] * C.FORWARD_SIGN
                v_cnt += 1

    names = list(E.KID_STEPS_TERRAINS_CFG.sub_terrains.keys())
    cum = np.cumsum([E.KID_STEPS_TERRAINS_CFG.sub_terrains[k].proportion for k in names])
    cum /= cum[-1]
    types = np.array([col_type(c, names, cum) for c in base.scene.terrain.terrain_types.cpu().numpy()])
    rows = base.scene.terrain.terrain_levels.cpu().numpy()
    half = E.KID_STEPS_TERRAINS_CFG.num_rows // 2
    fell = fell.cpu().numpy()
    v = (v_sum / max(v_cnt, 1)).cpu().numpy()
    lo, hi = (x * 100 for x in E.STEP_HEIGHT_RANGE)
    mid = (lo + hi) / 2

    print(f"\n[check_steps] 指令前進 {SPEED} m/s、{SECONDS:g} 秒、{n} 台、隨機化 {'開' if RANDOMIZE else '關'}")
    print(f"{'地形':12s} {'板子高度':>12s} {'台數':>5s} {'摔倒比例':>8s} {'沒摔的平均前進速度':>14s}")
    for name in names:
        for tag, m_row in ((f"{lo:g}~{mid:g} cm", rows < half), (f"{mid:g}~{hi:g} cm", rows >= half)):
            m = (types == name) & m_row
            if not m.any():
                continue
            ok = m & ~fell
            vtxt = f"{v[ok].mean():+.3f} m/s" if ok.any() else "—"
            print(f"{name:12s} {tag:>12s} {m.sum():5d} {fell[m].mean():8.2f} {vtxt:>14s}")
    print("（flat 那幾列是對照組；boards 的高度 = 每格 ±h，相鄰兩格高低差 0~3 cm）", flush=True)
    os._exit(0)        # Isaac Sim 關閉時常卡住，結果已經印完就直接結束


if __name__ == "__main__":
    main()
