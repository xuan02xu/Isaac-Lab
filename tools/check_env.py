# -*- coding: utf-8 -*-
"""
check_env.py —— 第一次訓練前先跑這支：零動作站立的受控實驗
============================================================

用法（在 IsaacLab 根目錄）：
    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/tools/check_env.py --headless

選項：
    --num_envs 4       機器人數量
    --seconds 5        站多久
    --terrain flat     flat = 純平地（預設）；mixed = 混合地形（= 訓練時 KID_TERRAIN=mixed）
    --random           打開訓練時的隨機化（預設關掉）
    --damping_max 3.5  搭配 --random，把阻尼隨機化上限改成 3.5（重現舊設定，用來比較）
    --no_send          不要把關節角度送給 sim_bridge_node.py（預設會送）

── 傳到真機（sim → real）─────────────────────────────────────────────────
每一步把 env 0 的 12 個腿關節「實際角度」用 UDP 送到 127.0.0.1:9870（kid_sim_sender.py），
另一個終端機跑 python3 sim_bridge_node.py 就會換成刻度發到 /joint_commands。
送的時候會照真實時間播放（每步至少 step_dt），真機的速度才會跟模擬一樣。

── 做什麼 ──────────────────────────────────────────────────────────────
指令全 0（站立模式）、動作全 0（= PD 維持在 contract.Q_STAND），看機器人能不能自己站住。
預設是「受控」條件：平地、不隨機化馬達增益/質量/摩擦、出生姿勢固定、不推。
→ 4 台機器人條件完全一樣，應該得到幾乎一樣的結果；左右也應該對稱。

── 輸出 ────────────────────────────────────────────────────────────────
[0] 建環境時 BaseHeightOverStanceFoot 印的站姿高度（在最上面，往上捲找）
[1] 觀測維度                 policy (N, 240)、critic (N, 51)
[2] 時間序列（每台機器人）   高度、重力投影、兩腳接觸、腿部最大關節速度
                              → 高度應該在 1 秒內穩定、關節速度趨近 0
[2b] 最後 1 秒每台最抖的 3 個關節，以及它們被抽到的阻尼（倍率、D·dt/J）
                              → 顯式 PD 在 D·dt/J > 約 2 時會持續抖動（見 env_cfg.py 的 actuator_gains）
[3] 摔倒紀錄                 哪一台、第幾步、被哪個終止條件判定
[4] 最後一刻：雙腳橫向距離、重力投影
[5] 鏡射：站姿觀測跟它的鏡射比較（受控條件下，除了 gait_phase 都應該接近 0）
[6] 鏡射的關節正負號（LEG_SWAP × LEG_SIGN）用 FK 驗證：env 0 = 站姿 + δ、env 1 = 站姿 + mirror(δ)
    → env 0 的左腳應該 = env 1 右腳對矢狀面的鏡像（位置、姿態誤差都應該 ~1e-6）
"""

import argparse
import os
import sys
import time

# 輸出經過 `| tee` 時 Python 會整塊緩衝，而 app.close() 直接結束程序 → 還沒寫出去的內容會遺失
# （第一次執行時 [2] 後半和 [3] 就是這樣不見的）。改成每一行立刻寫出。
sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seconds", type=float, default=5.0)
parser.add_argument("--terrain", choices=["flat", "mixed"], default="flat")
parser.add_argument("--random", action="store_true", help="保留訓練時的隨機化")
parser.add_argument("--damping_max", type=float, default=None,
                    help="搭配 --random：覆寫阻尼隨機化的上限倍率（例如 3.5 重現舊設定）")
parser.add_argument("--no_send", action="store_true", help="不要把關節角度送給 sim_bridge_node.py")
parser.add_argument("--send_port", type=int, default=9870, help="sim_bridge_node.py 收資料的 UDP port")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

# ---- 以下必須在 App 啟動之後才能 import ----
os.environ["PLAY_SPEED"] = "0"   # Play 設定讀這個 → 指令全 0 → 站立模式
os.environ["PLAY_PUSH"] = "0"
os.environ["KID_TERRAIN"] = args.terrain   # env_cfg 在 import 時讀這個 → 一定要在 import 之前設
if not args.random:
    # 受控實驗：控制延遲和 sim2real 隨機化也關掉（env_cfg 在 import 時讀這些）
    for k in ("KID_DELAY_MS", "KID_OBS_DELAY_MS", "KID_IMU_TILT_DEG", "KID_GYRO_BIAS", "KID_JOINT_OFFSET_DEG", "KID_COM_CM"):
        os.environ[k] = "0"

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401  註冊所有任務（包含 kid）
from isaaclab.utils.math import quat_apply_inverse, quat_inv, quat_mul, yaw_quat  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.env_cfg import FEET, FEET_CONTACT, LEGS  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.mdp import gait_clock, symmetry  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-Velocity-KID2026-Play-v0"

# kid_sim_sender.py 放在這支程式同一個資料夾
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kid_sim_sender import SimSender  # noqa: E402


def make_cfg():
    """照命令列參數組 env 設定：預設是「受控實驗」（平地、關掉所有隨機化），--random 才保留隨機化。"""
    cfg = parse_env_cfg(TASK, num_envs=args.num_envs)
    # 用手推斜（mdp/hand_hold.py）一律關掉：這支程式檢查的是環境 / 部署本身，不要有外力干擾
    cfg.events.hand_hold = None
    if not args.random:
        # 每台機器人條件一樣：馬達增益、質量、摩擦、出生關節角、出生位置都固定
        cfg.events.actuator_gains = None
        cfg.events.add_base_mass = None
        cfg.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        cfg.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    if args.random and args.damping_max is not None:
        lo = cfg.events.actuator_gains.params["damping_distribution_params"][0]
        cfg.events.actuator_gains.params["damping_distribution_params"] = (lo, args.damping_max)
    dmp = cfg.events.actuator_gains.params["damping_distribution_params"] if cfg.events.actuator_gains else "關"
    print(f"[check_env] 地形 = {args.terrain}、隨機化 = {'開' if args.random else '關'}、阻尼倍率範圍 = {dmp}、"
          f"{args.num_envs} 台、{args.seconds} 秒")
    return cfg


def fmt(v, n=3):
    """把一串數字印成 [+0.123, -0.456] 的格式（n = 小數位數）。"""
    return "[" + ", ".join(f"{x:+.{n}f}" for x in v) + "]"


def main():
    env = gym.make(TASK, cfg=make_cfg())
    base = env.unwrapped                      # 拿掉 gym wrapper，直接用 Isaac Lab 的 env
    robot = base.scene["robot"]
    tm = base.termination_manager
    # 選擇器要先 resolve（名字 → 索引）才能用 body_ids / joint_ids；copy 避免改到 env_cfg 裡的全域物件
    feet, legs, feet_c = FEET.copy(), LEGS.copy(), FEET_CONTACT.copy()
    for c in (feet, legs, feet_c):
        c.resolve(base.scene)

    obs, _ = env.reset()
    print("\n================ [1] 觀測維度 ================")
    for k, v in obs.items():
        print(f"  {k:7s}: {tuple(v.shape)}")
    print(f"  預期   : policy (N, {symmetry.POLICY_FRAME_DIM * 5})  critic (N, {symmetry.CRITIC_FRAME_DIM})")

    n = base.num_envs
    zero = torch.zeros(n, base.action_manager.total_action_dim, device=base.device)   # 動作全 0 = 維持站姿
    steps = int(round(args.seconds / base.step_dt))
    # 在這些時間點（秒）記一筆快照，印在 [2] 時間序列
    marks = sorted({max(1, int(round(t / base.step_dt))) for t in (0.02, 0.2, 0.5, 1, 2, 3, 5, args.seconds) if t <= args.seconds})
    snaps = {i: [] for i in range(n)}         # env → [(時間, 高度, 重力, 著地, 最大關節速度), ...]
    falls = {i: [] for i in range(n)}         # env → [(第幾步, 被哪些終止條件判定), ...]
    last_sec = steps - int(round(1.0 / base.step_dt))   # 「最後 1 秒」從第幾步開始
    jv_late = torch.zeros(n, len(legs.joint_ids), device=base.device)   # 最後 1 秒每個關節的最大 |qd|

    sender = None
    if not args.no_send:
        sender = SimSender(port=args.send_port)
        print(f"[check_env] 每一步把 env 0 的腿關節角度送到 UDP 127.0.0.1:{args.send_port}，照真實時間播放 "
              f"(step_dt = {base.step_dt:.3f} s)。另一個終端機請跑 python3 sim_bridge_node.py")
        sender.send_articulation(robot)          # reset 後的姿勢先送一次
    t_next = time.monotonic()

    for k in range(1, steps + 1):
        obs, _, terminated, truncated, _ = env.step(zero)
        if sender is not None:
            sender.send_articulation(robot)
            t_next += base.step_dt                 # 照真實時間播放：模擬跑太快就等一下
            wait = t_next - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                t_next = time.monotonic()          # 模擬比真實時間慢 → 不追趕，從現在重新算
        done = (terminated | truncated).cpu()
        if done.any():
            # 每個終止條件這一步的結果 → 找出是哪一個讓它結束
            why = {name: tm.get_term(name).cpu() for name in tm.active_terms}
            for i in done.nonzero().flatten().tolist():
                falls[i].append((k, [name for name, hit in why.items() if hit[i]]))
        if k > last_sec:
            jv_late = torch.maximum(jv_late, robot.data.joint_vel[:, legs.joint_ids].abs())
        if k in marks:
            feet_z = robot.data.body_pos_w[:, feet.body_ids, 2]
            h = (robot.data.root_pos_w[:, 2] - feet_z.mean(1)).cpu()          # base 相對兩腳的高度
            g = robot.data.projected_gravity_b.cpu()
            c = gait_clock._in_contact(base, feet_c).cpu()
            jv = robot.data.joint_vel[:, legs.joint_ids].abs().max(1)[0].cpu()
            for i in range(n):
                snaps[i].append((k * base.step_dt, h[i].item(), g[i].tolist(), c[i].tolist(), jv[i].item()))

    print("\n================ [2] 時間序列 ================")
    print("  時間 s   高度 m   重力投影 (x, y, z)          著地[左,右]   腿最大|關節速度| rad/s")
    for i in range(n):
        print(f"  ── env {i}")
        for t, h, g, c, jv in snaps[i]:
            cl = "".join("■" if x else "□" for x in c)
            print(f"  {t:5.2f}   {h:.4f}   {fmt(g)}   {cl:^11s}   {jv:.3f}")

    print("\n================ [2b] 最後 1 秒最抖的關節 ================")
    # 每台機器人抽到的阻尼存在 actuator 裡；找出最抖的 3 個關節，看它們的阻尼是不是偏高（數值不穩定）
    act = robot.actuators["legs"]
    col = {name: j for j, name in enumerate(act.joint_names)}                  # 關節名稱 → actuator 內的欄位
    leg_names = [robot.joint_names[j] for j in legs.joint_ids]
    d_nom = act.cfg.damping
    j_arm = act.cfg.armature                                                    # 用 armature 當 J 估（偏保守，沒算連桿慣量）
    print(f"  名義阻尼 D = {d_nom}、dt = {base.physics_dt}；D·dt/J 用 J = {j_arm}（armature）估，> 約 2 就會不穩定")
    for i in range(n):
        top = torch.argsort(jv_late[i], descending=True)[:3].tolist()
        items = []
        for j in top:
            name = leg_names[j]
            d = act.damping[i, col[name]].item()
            items.append(f"{name} |qd|={jv_late[i, j].item():.3f} D×{d / d_nom:.2f} (D·dt/J={d * base.physics_dt / j_arm:.2f})")
        print(f"  env {i}: " + " | ".join(items))

    print("\n================ [3] 摔倒 / 重置紀錄 ================")
    if not any(falls.values()):
        print("  沒有任何一台摔倒或重置 ✓")
    for i in range(n):
        for k, names in falls[i]:
            print(f"  env {i}：第 {k} 步（{k * base.step_dt:.2f} s）結束，原因 = {names}")

    print("\n================ [4] 最後一刻 ================")
    # 左腳 − 右腳，轉到只有 yaw 的機身座標，取「左方」分量（跟 reward 的 feet_distance_signed 同一個算法）
    d_w = robot.data.body_pos_w[:, feet.body_ids[0], :] - robot.data.body_pos_w[:, feet.body_ids[1], :]
    d_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), d_w)
    lat = gait_clock._LEFT_SIGN * d_b[:, gait_clock._LEFT_AXIS]
    print(f"  雙腳橫向距離 lat = {fmt(lat.tolist())}   （預期約 +0.093 = contract.STANCE_ROLL 0.0085）")
    print(f"  兩腳 link 原點高度差（左−右）= {fmt((d_w[:, 2]).tolist(), 4)}   （平地預期接近 0）")

    print("\n================ [5] 鏡射 ================")
    p, c = obs["policy"], obs["critic"]
    # 鏡射兩次要回到原本的值（檢查鏡射規則自洽）
    print(f"  mirror(mirror(policy)) 誤差 = {(symmetry.mirror_policy_obs(symmetry.mirror_policy_obs(p)) - p).abs().max().item():.2e}")
    print(f"  mirror(mirror(critic)) 誤差 = {(symmetry.mirror_critic_obs(symmetry.mirror_critic_obs(c)) - c).abs().max().item():.2e}")
    print("  站姿觀測 vs 鏡射（每一項的最大差；gait_phase 約 2 是正常的，其他受控條件下應接近 0）：")
    m = symmetry.mirror_critic_obs(c)
    i = 0                                     # 目前這一項在 critic 向量裡的起點（critic 不疊歷史）
    for name, d in symmetry.CRITIC_TERMS:
        print(f"    {name:18s} {(m[:, i:i + d] - c[:, i:i + d]).abs().max().item():.4f}")
        i += d

    print("\n================ [6] 鏡射的關節正負號（FK）================")
    if n < 2:
        print("  需要 --num_envs ≥ 2，略過")
    else:
        # 機器人停在哪裡都沒關係：腳相對機身的位置 / 姿態只由關節角決定（FK）
        torch.manual_seed(0)
        q_stand = robot.data.default_joint_pos[0, legs.joint_ids]
        delta = (torch.rand(1, len(legs.joint_ids), device=base.device) * 2 - 1) * 0.2   # 每個關節 ±0.2 rad
        q = torch.stack([q_stand + delta[0], q_stand + symmetry.mirror_actions(delta)[0]])   # env 0、env 1
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=legs.joint_ids,
                                       env_ids=torch.tensor([0, 1], device=base.device))
        robot.data.update(base.physics_dt)    # 推進時間戳 → 下面讀 body_pos_w 時重新做 FK
        rq = robot.data.root_quat_w[:2].unsqueeze(1).expand(2, 2, 4)
        fp = quat_apply_inverse(rq, robot.data.body_pos_w[:2, feet.body_ids] - robot.data.root_pos_w[:2].unsqueeze(1))
        fq = quat_mul(quat_inv(rq), robot.data.body_quat_w[:2, feet.body_ids])       # 腳掌姿態（機身座標）
        lat = symmetry.LATERAL
        mp = fp[1].flip(0).clone(); mp[:, lat] = -mp[:, lat]           # env 1 左右對調 + 左右分量變號
        mq = fq[1].flip(0).clone(); mq[:, 1:] = -mq[:, 1:]; mq[:, 1 + lat] = -mq[:, 1 + lat]   # R → M R M
        dq = torch.minimum((mq - fq[0]).abs().max(), (mq + fq[0]).abs().max())       # q 和 −q 是同一個姿態
        print(f"  δ = {fmt(delta[0].tolist(), 2)}")
        print(f"  腳位置誤差 = {(mp - fp[0]).abs().max().item():.2e} m、腳姿態誤差 = {dq.item():.2e}"
              "   （應該 ~1e-6；很大 = LEG_SIGN 跟 USD 的關節軸不符）")

    env.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()                        # app.close() 會直接結束程序，先把輸出寫出去
    app.close()
