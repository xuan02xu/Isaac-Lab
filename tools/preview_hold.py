# -*- coding: utf-8 -*-
"""
preview_hold.py —— 看「被手推、扶著、放手」長什麼樣子（mdp/hand_hold.py）
========================================================================

用法（在 IsaacLab 根目錄，不用加參數；要改什麼就改下面「設定」那一段）：
    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/tools/preview_hold.py

── 做什麼 ──────────────────────────────────────────────────────────────
4 台機器人並排站著，一台一個方向（DIRECTIONS），力的倍率也可以每台不同（FORCE_SCALE）。
手照 SCHEDULE（時間表）推：每一行 = 第 t 秒開始，push_s 秒內把力加到 push_N → 用 hold_N 扶 hold_s 秒 → 放手。
欄位跟訓練用的 env_cfg.HOLD_SCHEDULE 完全一樣（見 mdp/hand_hold.py 檔頭），這裡寫固定數字比較好比較。
紅色箭頭 = 手的力（長度 ∝ 力的大小），畫在軀幹上。

想找「推到幾度會倒」：DIRECTIONS 全寫 "front"、HOLD_DEG_PER_ENV = [4, 6, 8, 10]。
想比較固定力：SCHEDULE 改用 hold_N 的寫法，DIRECTIONS 全寫同一個方向，FORCE_SCALE 寫 [0.5, 1.0, 1.5, 2.0]。

CHECKPOINT = None：動作全 0 → 腿的馬達一直維持站姿，機器人像一整塊硬的被推。
    → 看「手」本身對不對：推的方向、斜多少、腳跟 / 腳掌邊緣有沒有離地、放手後怎麼落回去。
CHECKPOINT = ".../model_XXXX.pt"：用訓練好的 policy → 看它學到怎麼反應。

── 終端機輸出（每 PRINT_EVERY_S 秒一行，每台一欄）──────────────────────────
    階段  ─ 沒在推 / 推 推過去中 / 扶 扶著 / 收 慢慢收手
    F     手的力 [N]
    斜°   軀幹（WaistLink）從「這次開始推的那一刻」到現在，往推的方向多倒了幾度（+ = 往推的方向）
          → 站姿本來就有的傾斜不算在裡面（2026-10-30 第一版印的是「離垂直幾度」，前後推會差 3°）
    左腳 / 右腳   腳底 4 個角裡「抬最高的那個角」離地幾 mm + 是哪個角（尖外 / 尖內 / 跟外 / 跟內）
          → 往前推、腳跟離地 = 「跟」那兩個角變高；1 mm 以下印「平」
    地    兩隻腳有沒有著地（左右各一個字：█ = 著地、· = 離地）
每次開始推時印一行「推之前」：軀幹 z 軸離垂直幾度（看站姿本來歪多少）。
最後印每個方向的整理：扶著時最大傾斜、腳底最高抬幾 mm、有沒有摔倒。

看完把終端機的輸出貼給我，或描述哪裡跟你想的不一樣（例如推太多、方向不對、手的位置太低），就可以改。
"""

import argparse
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher  # noqa: E402

# =============================================================================
# 設定（直接改這裡）
# =============================================================================
# 時間表：每一行 = 一次「推 → 扶 → 放手」（欄位見 mdp/hand_hold.py 檔頭；這裡的 dir 會被 DIRECTIONS 蓋掉）
#   扶法二選一：hold_deg = 推到斜這麼多度就停住（手最多出 max_N）／ hold_N = 固定的力一直推（再加 push_N）
#   共通：t 第幾秒開始、push_s 推多久 [s]、hold_s 扶多久 [s]、drop 1 = 直接放手 / 0 = 慢慢收手、release_s 慢慢收手花幾秒
SCHEDULE = [
    dict(t=3.0, hold_deg=6.0, max_N=30.0, push_s=0.5, hold_s=3.0, drop=1.0),                  # 第 3 秒：推到斜 6° 停住、扶 3 秒、直接放手
    dict(t=10.0, hold_deg=6.0, max_N=30.0, push_s=0.5, hold_s=3.0, drop=0.0, release_s=1.0),  # 第 10 秒：同樣，但 1 秒慢慢收手
    # dict(t=3.0, push_N=12.0, push_s=0.5, hold_N=6.0, hold_s=3.0, drop=1.0),                 # ← 固定力的寫法
]
DIRECTIONS = ["front", "back", "left", "right"]  # 一台一個方向（front / back / left / right），幾個就幾台
FORCE_SCALE = [1.0, 1.0, 1.0, 1.0]               # 每台的力再乘這個倍率（固定力的行乘 push_N / hold_N、hold_deg 的行乘 max_N）
HOLD_DEG_PER_ENV = None                          # None = 照 SCHEDULE；或每台一個角度，例如 [4, 6, 8, 10]（找幾度會倒）
SECONDS = 17.0                                   # 總共跑幾秒
PRINT_EVERY_S = 0.1                              # 幾秒印一行
CHECKPOINT = None                                # None = 動作全 0；或 "logs/rsl_rl/kid2026/<run>/model_XXXX.pt"
REALTIME = True                                  # True = 照真實時間播放（GUI 看得清楚）

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)        # 只留 Isaac Sim 自己的選項（例如 --headless）
args = parser.parse_args()
app = AppLauncher(args).app

# ---- 以下必須在 App 啟動之後才能 import；環境變數要在 import env_cfg 之前設 ----
os.environ["PLAY_SPEED"] = "0"                   # 指令全 0 → 站立模式（手只在站立模式推）
os.environ["PLAY_SIDE"] = "0"
os.environ["PLAY_YAW"] = "0"
os.environ["PLAY_PUSH"] = "0"                    # 不要另外的瞬間推力
os.environ["PLAY_HOLD"] = "1"                    # Play 保留 hand_hold 這個 event（時間表下面換成 SCHEDULE）
os.environ["KID_HOLD"] = "1"                     # 確保 hand_hold 這個 event 有建（shell 裡設了 0 也不影響）
os.environ["KID_TERRAIN"] = "flat"
# 受控條件：延遲、感測器誤差都關掉（跟 check_env.py 一樣），只看手的效果
for k in ("KID_DELAY_MS", "KID_OBS_DELAY_MS", "KID_IMU_TILT_DEG", "KID_GYRO_BIAS", "KID_JOINT_OFFSET_DEG", "KID_COM_CM"):
    os.environ[k] = "0"

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401  註冊所有任務（包含 kid）
from isaaclab.markers import VisualizationMarkers  # noqa: E402
from isaaclab.markers.config import RED_ARROW_X_MARKER_CFG  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.agents.rsl_rl_ppo_cfg import KIDPPORunnerCfg  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.env_cfg import FEET, FEET_CONTACT  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.mdp import gait_clock, hand_hold  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.robot_cfg import TORSO_BODY_NAME  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid import contract as C  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.tools import hold_metrics as hm  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-Velocity-KID2026-Play-v0"
STAGE_NAME = hand_hold.STAGE_NAMES


def make_cfg():
    for d in DIRECTIONS:
        if d not in hand_hold.DIRECTIONS_DEG:
            raise ValueError(f"DIRECTIONS 只能是 {list(hand_hold.DIRECTIONS_DEG)}，收到 {d!r}")
    if len(FORCE_SCALE) != len(DIRECTIONS):
        raise ValueError(f"FORCE_SCALE 有 {len(FORCE_SCALE)} 個，DIRECTIONS 有 {len(DIRECTIONS)} 個，要一樣多")
    if HOLD_DEG_PER_ENV is not None and len(HOLD_DEG_PER_ENV) != len(DIRECTIONS):
        raise ValueError(f"HOLD_DEG_PER_ENV 有 {len(HOLD_DEG_PER_ENV)} 個，DIRECTIONS 有 {len(DIRECTIONS)} 個，要一樣多")
    hand_hold.parse_schedule(SCHEDULE)           # 先檢查時間表有沒有打錯（打錯的話在建環境前就報錯）
    cfg = parse_env_cfg(TASK, num_envs=len(DIRECTIONS))
    cfg.scene.num_envs = len(DIRECTIONS)
    cfg.scene.env_spacing = 1.2
    # 受控：每台條件一樣（馬達增益、質量、摩擦、出生姿勢），全部面向 +X → 方向好對照
    cfg.events.actuator_gains = None
    cfg.events.add_base_mass = None
    cfg.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
    cfg.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    hp = cfg.events.hand_hold.params
    hp["schedule"] = [dict(r) for r in SCHEDULE]
    hp["force_scale"] = 1.0
    cfg.commands.base_velocity.start_stand_range_s = (1.0, 1.0)
    cfg.episode_length_s = SECONDS + 5.0          # 不要中途時間到被 reset
    # 鏡頭：斜前方，看得到前後和左右
    cfg.viewer.eye = (3.0, -3.0, 1.4)
    cfg.viewer.lookat = (0.0, 0.0, 0.3)
    return cfg


def load_policy(env):
    """CHECKPOINT = None → None（動作全 0）；否則載入 rsl_rl 的 policy。"""
    if CHECKPOINT is None:
        return None
    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = KIDPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.unwrapped.device)
    runner.load(os.path.abspath(CHECKPOINT))
    print(f"[preview_hold] policy：{CHECKPOINT}")
    return runner.get_inference_policy(device=env.unwrapped.device)


def main():
    env = RslRlVecEnvWrapper(gym.make(TASK, cfg=make_cfg()))
    base = env.unwrapped
    robot = base.scene["robot"]
    n, dev = base.num_envs, base.device
    feet, feet_c = FEET.copy(), FEET_CONTACT.copy()
    for c in (feet, feet_c):
        c.resolve(base.scene)
    torso_id = robot.find_bodies(TORSO_BODY_NAME)[0][0]

    # 拿到 HandHold 物件（event manager 建環境時已經把 class 換成實例），每台固定一個方向
    hand = base.event_manager.get_term_cfg("hand_hold").func
    hand.dir_deg_per_env = torch.tensor([hand_hold.DIRECTIONS_DEG[d] for d in DIRECTIONS], device=dev)
    hand.scale_per_env = torch.tensor(FORCE_SCALE, dtype=torch.float32, device=dev)
    if HOLD_DEG_PER_ENV is not None:
        hand.hold_deg_per_env = torch.tensor(HOLD_DEG_PER_ENV, dtype=torch.float32, device=dev)
    max_force = max(max(hand_hold._as_range(r.get(k, 0.0))[1] for k in ("push_N", "hold_N", "max_N")) for r in SCHEDULE) \
        * max(FORCE_SCALE)                                      # 箭頭長度的基準
    max_force = max(max_force, 1e-3)

    arrows = VisualizationMarkers(RED_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/preview_hold/hand"))
    base_scale = torch.tensor(RED_ARROW_X_MARKER_CFG.markers["arrow"].scale, device=dev)

    policy = load_policy(env)
    obs = env.get_observations()
    zero = torch.zeros(n, base.action_manager.total_action_dim, device=dev)

    origins = base.scene.env_origins.cpu()
    print("\n[preview_hold] 哪一台推哪個方向（機器人都面向世界 +X）：")
    for i, d in enumerate(DIRECTIONS):
        deg = f"  扶在 {HOLD_DEG_PER_ENV[i]:g}°" if HOLD_DEG_PER_ENV is not None else ""
        print(f"  env {i}：{d:5s}  力 ×{FORCE_SCALE[i]:g}{deg}  位置 ({origins[i, 0]:+.2f}, {origins[i, 1]:+.2f})")
    print("[preview_hold] 時間表：")
    for r in SCHEDULE:
        print("    " + "、".join(f"{k}={v}" for k, v in r.items() if k != "dir"))
    print(f"[preview_hold] 動作 = {'policy' if policy else '全 0（腿固定在站姿）'}\n")
    # 腳底的角：外框來自 reward 的 FeetEdgeGap（建環境時從 USD 讀的），站姿時最低的 4 個角 = 腳底
    corners = base.reward_manager.get_term_cfg("feet_edge_gap").func.corners             # (2, 8, 3) [左, 右]
    fq0, fp0 = robot.data.body_quat_w[0, feet.body_ids], robot.data.body_pos_w[0, feet.body_ids]
    sole = hm.sole_corner_ids(corners, fq0, fp0)
    fwd_b = torch.zeros(3, device=dev)
    fwd_b[C.FORWARD_AXIS] = C.FORWARD_SIGN
    left_b = torch.zeros(3, device=dev)
    left_b[1 - C.FORWARD_AXIS] = 1.0 if C.FORWARD_AXIS == 0 else -C.FORWARD_SIGN
    labels = hm.corner_labels(corners, sole, fq0, fp0, robot.data.root_quat_w[0], fwd_b, left_b)
    print(f"[preview_hold] 腳底的角（左腳 {labels[0]}、右腳 {labels[1]}），腳掌外框 "
          f"{(corners[0].max(0)[0] - corners[0].min(0)[0]).mul(1000).round().tolist()} mm（腳掌 link 座標 xyz）\n")

    w = 30
    print("  時間 │ " + " │ ".join(f"{d:^{w}s}" for d in DIRECTIONS))
    print("     s │ " + " │ ".join(f"{'階段 F[N]  斜°  左腳mm 右腳mm 地':^{w}s}" for _ in DIRECTIONS))

    q_ref = robot.data.body_quat_w[:, torso_id].clone()          # 這次推之前的軀幹姿態
    z_ref = hm.corner_heights(corners, sole, robot.data.body_quat_w[:, feet.body_ids], robot.data.body_pos_w[:, feet.body_ids])
    prev_stage = hand.stage.clone()
    stats = {d: dict(tilt=0.0, lift=0.0, lift_name="", falls=0) for d in DIRECTIONS}
    steps = int(round(SECONDS / base.step_dt))
    every = max(1, int(round(PRINT_EVERY_S / base.step_dt)))
    t_next = time.monotonic()
    down = torch.tensor([0.0, 0.0, -1.0], device=dev).repeat(n, 1)

    for k in range(1, steps + 1):
        with torch.inference_mode():
            actions = policy(obs) if policy is not None else zero
            obs, _, dones, _ = env.step(actions)
        if not app.is_running():
            break
        t = k * base.step_dt
        tq = robot.data.body_quat_w[:, torso_id]
        fq, fp = robot.data.body_quat_w[:, feet.body_ids], robot.data.body_pos_w[:, feet.body_ids]
        zc = hm.corner_heights(corners, sole, fq, fp)                                        # (N, 2, 4)

        # ── 這一步剛開始推的 → 記下「推之前」的姿態和腳底高度 ──
        started = (hand.stage == hand_hold.PUSH) & (prev_stage == hand_hold.IDLE)
        for i in started.nonzero().flatten().tolist():
            q_ref[i] = tq[i]
            z_ref[i] = zc[i]
            g = quat_apply_inverse(tq[i : i + 1], down[i : i + 1])[0]
            lean = float(torch.rad2deg(torch.acos((-g[2]).clamp(-1.0, 1.0))))
            how = (f"推到斜 {float(hand.hold_deg[i]):.1f}° 停住、最多 {float(hand.max_N[i]):.0f} N" if bool(hand.use_deg[i])
                   else f"推 {float(hand.push_N[i]):.1f} N → 扶 {float(hand.hold_N[i]):.1f} N")
            print(f"  ▶ {t:6.2f} s：開始推 {DIRECTIONS[i]}（{how}、{'直接放手' if bool(hand.drop[i]) else '慢慢收手'}）。"
                  f"推之前軀幹 z 軸離垂直 {lean:.1f}°")
        prev_stage = hand.stage.clone()

        tilt = hm.tilt_toward_deg(tq, q_ref, hand.dir_w)                                    # (N,) 往推的方向多斜幾度
        lift = (zc - z_ref) * 1000.0                                                        # (N, 2, 4) mm
        contact = gait_clock._in_contact(base, feet_c)                                      # (N, 2)
        force = hand.force_w                                                                 # (N, 3) 世界座標
        fmag = force.norm(dim=1)

        # ── 箭頭：在軀幹位置、指向力的方向，長度 ∝ 力 ──
        pos = robot.data.body_pos_w[:, torso_id].clone()
        pos[:, 2] += 0.05
        yaw = torch.atan2(force[:, 1], force[:, 0])
        quat = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        scale = base_scale.repeat(n, 1)
        scale[:, 0] = (fmag / max_force).clamp(min=1e-3) * 0.6
        scale[fmag < 1e-3] = 1e-4                                                            # 沒在推 → 藏起來
        arrows.visualize(pos, quat, scale)

        def foot_txt(i, f):
            j = int(lift[i, f].argmax())
            v = float(lift[i, f, j])
            return " 平 " if v < 1.0 else f"{labels[f][j]}{v:3.0f}"

        for i, d in enumerate(DIRECTIONS):
            st = stats[d]
            if int(hand.stage[i]) != hand_hold.IDLE:
                st["tilt"] = max(st["tilt"], float(tilt[i]))
                for f in range(2):
                    j = int(lift[i, f].argmax())
                    if float(lift[i, f, j]) > st["lift"]:
                        st["lift"], st["lift_name"] = float(lift[i, f, j]), ("左腳" if f == 0 else "右腳") + labels[f][j]
            if bool(dones[i]):
                st["falls"] += 1
                print(f"  ⚠️ {t:.2f} s：{d} 那台倒了 / reset")

        if k % every == 0:
            cols = []
            for i in range(n):
                c = "".join("█" if x else "·" for x in contact[i].tolist())
                cols.append(f"{STAGE_NAME[int(hand.stage[i])]} {float(fmag[i]):5.1f} {float(tilt[i]):+5.1f} "
                            f"{foot_txt(i, 0)} {foot_txt(i, 1)} {c}")
            print(f"{t:6.2f} │ " + " │ ".join(f"{x:^{w}s}" for x in cols))

        if REALTIME and not args.headless:
            t_next += base.step_dt
            wait = t_next - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                t_next = time.monotonic()

    print("\n[preview_hold] 整理（只算推 / 扶 / 收手的時候）")
    for d in DIRECTIONS:
        st = stats[d]
        print(f"  {d:5s}：往推的方向最多斜 {st['tilt']:+5.1f}°、腳底最高抬 {st['lift']:5.1f} mm（{st['lift_name'] or '—'}）、"
              f"倒 / reset {st['falls']} 次")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
