# -*- coding: utf-8 -*-
"""
check_imu_source.py —— 確認 policy 的 base_ang_vel / projected_gravity 是從 IMU（WaistLink）還是 base_link 拿的
==========================================================================================================

用法（在 IsaacLab 根目錄，跟 check_env.py 一樣）：
    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/tools/check_imu_source.py --headless

── 為什麼要讓腰動起來 ──────────────────────────────────────────────────
腰關節停在 0 的時候，WaistLink 跟 base_link 是一起動的剛體 → IMU 跟 base_link 的值幾乎一模一樣，
不管 policy 讀哪一個，數字都對得上 → 分不出來。
所以這支程式每一步把腰關節的 PD 目標設成 WAIST_AMP·sin(2π·WAIST_HZ·t)：腰一轉，兩邊的值就不一樣了，
再看 policy 觀測跟哪一邊相等。

── 做什麼 ──────────────────────────────────────────────────────────────
關掉 sim2real 隨機化（觀測延遲、IMU 安裝角、陀螺儀零偏 = 0）和觀測雜訊（Play 本來就關）
→ policy 那兩項觀測應該「完全等於」某一個來源，差值只剩浮點誤差。

[1] 設定：scene 裡有沒有 imu、policy 兩項觀測的 params 裡 asset_cfg 指到誰
[2] 跑 RUN_S 秒：每一步用 ObservationManager 同樣的呼叫方式（term_cfg.func(env, **term_cfg.params)）算出觀測，
    跟 imu.data 和 robot.data 各比一次
[3] 感測器本身：imu.data 跟「直接讀 WaistLink 剛體」算出來的是否一樣（offset.rot = 單位四元數時應該一樣）
[4] 開頭站直時 IMU 的重力投影（≈ (0, 0, −1) 才代表 offset.rot 讓 IMU 座標跟 base_link 平行）
"""

import os
import sys

sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher  # noqa: E402

# ---- 設定（直接改這裡）----
WAIST_AMP = 0.35        # 腰關節擺幅 [rad]（≈ 20°）
WAIST_HZ = 1.0          # 腰關節擺動頻率 [Hz]
RUN_S = 3.0             # 跑幾秒
MATCH_TOL = 1e-4        # 差值小於這個 = 「相等」
DISTINCT_TOL = 1e-3     # 兩個來源至少要差這麼多（= MATCH_TOL 的 10 倍），才算「分得出來」
#   2026-10-29：原本 1e-2 太嚴。腰關節是繞垂直軸轉的，站直時重力投影本來就幾乎不變（yaw 不影響 projected_gravity），
#   實測兩個來源只差 9.9e-3，但觀測跟 IMU 的差是 0 → 其實分得出來，卻被判成「分不出來」。

import argparse  # noqa: E402

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

# ---- 以下必須在 App 啟動之後才能 import ----
os.environ["PLAY_SPEED"] = "0"      # 站立模式
os.environ["PLAY_PUSH"] = "0"
for k in ("KID_OBS_DELAY_MS", "KID_IMU_TILT_DEG", "KID_GYRO_BIAS"):   # 觀測要等於來源 → 關掉延遲 / 安裝角 / 零偏
    os.environ[k] = "0"

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-Velocity-KID2026-Play-v0"
TERMS = ("base_ang_vel", "projected_gravity")


def fmt(v, n=4):
    return "[" + ", ".join(f"{x:+.{n}f}" for x in v) + "]"


def verdict(e):
    """e = {"imu": |觀測 − IMU|, "base": |觀測 − base_link|, "gap": |IMU − base_link|}（整段最大值）→ 結論字串"""
    if e["gap"] < DISTINCT_TOL:
        return f"分不出來（IMU 跟 base_link 只差 {e['gap']:.1e}，腰沒有轉動？把 WAIST_AMP 加大）"
    if e["imu"] < MATCH_TOL:
        return f"✅ 讀的是 IMU（WaistLink）：跟 IMU 差 {e['imu']:.1e}，跟 base_link 差 {e['base']:.1e}"
    if e["base"] < MATCH_TOL:
        return f"❌ 讀的是 base_link：跟 base_link 差 {e['base']:.1e}，跟 IMU 差 {e['imu']:.1e}"
    return "⚠️ 兩個都對不上（延遲 / 安裝角 / 零偏沒關掉？）"


def main():
    cfg = parse_env_cfg(TASK, num_envs=1)
    cfg.observations.policy.enable_corruption = False      # 不加雜訊（Play 本來就關，這裡再確定一次）
    env = gym.make(TASK, cfg=cfg)
    base = env.unwrapped
    robot = base.scene["robot"]

    # ---------------- [1] 設定 ----------------
    print("\n================ [1] 設定 ================")
    has_imu = "imu" in base.scene.keys()
    print(f"  scene 裡有 imu：{has_imu}")
    if has_imu:
        print(f"  {base.scene['imu']}")
    om = base.observation_manager
    names = om._group_obs_term_names["policy"]
    cfgs = dict(zip(names, om._group_obs_term_cfgs["policy"]))
    for t in TERMS:
        p = cfgs[t].params
        ac = p.get("asset_cfg")
        print(f"  policy.{t:<17s} inner={p.get('inner')!r:<15s} asset_cfg={ac.name if ac is not None else '（沒有 → DelayedObs 預設 robot）'}")
    if not has_imu:
        print("  → scene 裡沒有 imu，policy 不可能讀 IMU。結束。")
        env.close()
        return
    imu = base.scene["imu"]

    waist_j = robot.find_joints("WaistJoint")[0]
    waist_b = robot.find_bodies("WaistLink")[0][0]
    zero = torch.zeros(1, base.action_manager.total_action_dim, device=base.device)
    env.reset()

    # ---------------- [4] 開頭站直時 IMU 的重力投影 ----------------
    print("\n================ [4] 站直（腰 = 0）時的重力投影 ================")
    print(f"  imu.data.projected_gravity_b   = {fmt(imu.data.projected_gravity_b[0].tolist())}")
    print(f"  robot.data.projected_gravity_b = {fmt(robot.data.projected_gravity_b[0].tolist())}")
    print("  → 兩個都 ≈ (0, 0, −1) 才對；IMU 差了 90° 或正負號 = WaistLink 座標跟 base_link 不平行，要調 offset.rot")

    # ---------------- [2] 腰擺動，逐步比對 ----------------
    print(f"\n================ [2] 腰關節 {WAIST_AMP} rad × sin(2π·{WAIST_HZ}·t)，跑 {RUN_S} 秒 ================")
    err = {t: {"imu": 0.0, "base": 0.0, "gap": 0.0} for t in TERMS}
    err_sensor = {"ang_vel": 0.0, "gravity": 0.0}
    steps = int(round(RUN_S / base.step_dt))
    for k in range(steps):
        t = k * base.step_dt
        target = torch.full((1, len(waist_j)), WAIST_AMP * torch.sin(torch.tensor(2 * torch.pi * WAIST_HZ * t)).item(),
                            device=base.device)
        robot.set_joint_position_target(target, joint_ids=waist_j)   # 只改腰；腿的目標由 action manager 照常寫
        env.step(zero)

        src = {
            "base_ang_vel": (imu.data.ang_vel_b, robot.data.root_ang_vel_b),
            "projected_gravity": (imu.data.projected_gravity_b, robot.data.projected_gravity_b),
        }
        for name in TERMS:
            c = cfgs[name]
            obs = c.func(base, **c.params)              # = ObservationManager.compute_group 第一行的呼叫方式
            v_imu, v_base = src[name]
            err[name]["imu"] = max(err[name]["imu"], (obs - v_imu).abs().max().item())
            err[name]["base"] = max(err[name]["base"], (obs - v_base).abs().max().item())
            err[name]["gap"] = max(err[name]["gap"], (v_imu - v_base).abs().max().item())

        # [3] 感測器 vs 直接讀 WaistLink 剛體
        q = robot.data.body_quat_w[:, waist_b]
        w_body = quat_apply_inverse(q, robot.data.body_ang_vel_w[:, waist_b])
        g_body = quat_apply_inverse(q, robot.data.GRAVITY_VEC_W)
        err_sensor["ang_vel"] = max(err_sensor["ang_vel"], (imu.data.ang_vel_b - w_body).abs().max().item())
        err_sensor["gravity"] = max(err_sensor["gravity"], (imu.data.projected_gravity_b - g_body).abs().max().item())

        if k % 25 == 0:
            qw = robot.data.joint_pos[0, waist_j].tolist()
            print(f"  t={t:4.2f}s 腰角 {fmt(qw, 3)}  IMU ω {fmt(imu.data.ang_vel_b[0].tolist(), 3)}"
                  f"  base ω {fmt(robot.data.root_ang_vel_b[0].tolist(), 3)}")

    print("\n  整段的最大差值（max |·|）：")
    for name in TERMS:
        e = err[name]
        print(f"  {name:<17s} |觀測 − IMU| = {e['imu']:.2e}   |觀測 − base_link| = {e['base']:.2e}"
              f"   |IMU − base_link| = {e['gap']:.2e}")
        print(f"  {'':<17s} → {verdict(e)}")

    print("\n================ [3] IMU 感測器 vs 直接讀 WaistLink 剛體 ================")
    print(f"  max |imu.ang_vel_b − WaistLink ω_b|  = {err_sensor['ang_vel']:.2e}")
    print(f"  max |imu.gravity_b − WaistLink g_b|  = {err_sensor['gravity']:.2e}")
    print("  → offset.rot = (1,0,0,0) 時兩個都應該 ~1e-6；不是的話代表感測器掛的不是 WaistLink")

    env.close()


if __name__ == "__main__":
    main()
    app.close()