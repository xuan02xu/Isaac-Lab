# -*- coding: utf-8 -*-
"""
deploy_in_sim.py —— 讓「實機部署程式」在 Isaac Lab 裡控制機器人（deploy-in-the-loop）
======================================================================================

用法（在 IsaacLab 根目錄，設定都寫在下面「設定」區，不用帶參數）：
    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/tools/deploy_in_sim.py

── 跟 play.py 差在哪 ─────────────────────────────────────────────────────
play.py：Isaac 自己組觀測 → policy → Isaac 自己套動作。觀測永遠完美、即時。
這支   ：Isaac 只負責「物理」。觀測和動作完全走實機那一條路：
    感測器（模擬成實機的樣子）                部署程式（直接 import sim2/kid2026_core.py）
    ─────────────────────────                ───────────────────────────────────────────
    IMU   ：機身姿態 → yaw/pitch/roll 度數     → ImuAdapter → projected_gravity / base_ang_vel
            （小數 2 位）+ 陀螺儀 deg/s，
            每 IMU_PERIOD_S 才更新一次（實機 50 Hz）
    馬達  ：關節角 → 刻度（整數）→ 晚 N 步     → TickMapper.ticks_to_q、位置差分 → joint_pos / joint_vel
    指令  ：                                    Kid2026Controller（觀測歷史、步態時鐘、ONNX）
                                                → 安全限制 + FLAT_FEET（照 kid2026_node.py）→ 刻度 → Isaac 關節目標

所以：
  * 模擬裡也倒 → 問題在部署程式 / 實機設定（FLAT_FEET、IMU 頻率、限制…），不用上實機就能修
  * 模擬裡不倒 → 部署程式本身沒問題，剩下的是實機才有的差異
  ⚠️ 這支「抓不到」馬達方向 (DIR × SIGN) 和 IMU 安裝方向的錯：模擬裡的 IMU 是照部署程式的假設產生的，
     方向一定對得上。那兩項只能在實機用 FEEDBACK_CHECK / IMU_CHECK 確認。

── 輸出 ────────────────────────────────────────────────────────────────
每個情境一行摘要（撐了幾秒、有沒有倒、倒的原因、平均速度、最大傾斜、被安全限制夾住幾次），
逐步資料存在 logs/deploy_in_sim_日期_時間.csv。
"""

import ast
import csv
import math
import os
import sys
import time
from collections import deque

import numpy as np

# =====================================================================================
# 設定
# =====================================================================================
DEPLOY_DIR = "/home/xu/sim2"          # kid2026_core.py、kid2026_node.py、policy.onnx 所在的資料夾
MODEL_FILE = "policy.onnx"            # DEPLOY_DIR 裡的模型（.onnx 要 onnxruntime；.pt 用 Isaac 的 torch 就能跑）
HEADLESS = False                      # False = 開畫面看；True = 不開畫面（快）

CMD = (0.0, 0.5, 0.0)                 # 速度指令 [vx 右+, vy 前+, wz 左轉+]，跟 kid2026_node.py 的 CMD_VX/VY/WZ 同義
HOLD_S = 1.0                          # 開始前先站在 Q_STAND 幾秒（= kid2026_node.py 的 HOLD）
RUN_S = 15.0                          # 每個情境 policy 跑幾秒（倒了就提早結束）
FALL_TILT_DEG = 30.0                  # 前傾 / 右傾超過這個也算倒（= kid2026_node.py 的 IMU_FALL_TILT_DEG）

MOTOR_DELAY_MS = "30"                 # 模擬的馬達指令延遲（= 訓練的 KID_DELAY_MS；"20,40" = 每次 reset 隨機）
RANDOMIZE = False                     # False = 受控實驗：不隨機化質量 / 摩擦 / 馬達增益 / 出生姿勢（同 check_env.py）

# 情境：每個情境從 kid2026_node.py 讀到的設定出發，再用這裡的值覆寫。可用的鍵：
#   obs            "sensors" = 用模擬的 IMU + 關節回讀；"nominal" = 開迴路假設值（重力 0,0,-1、站姿、速度 0）
#   imu_period_s   IMU 多久更新一次（0 = 每個 policy step 都有新的；實機 0.05）
#   joint_lag      關節回讀晚幾個 policy step（實機 /joint_states 是非同步的，大約 0~1 步）
#   FLAT_FEET / MAX_STEP_RAD / MAX_DEV_RAD   同 kid2026_node.py
SCENARIOS = [
    dict(name="A 理想（每步新 IMU、回讀無延遲、不改腳踝、不限制）",
         obs="sensors", imu_period_s=0.0, joint_lag=0, FLAT_FEET=False, MAX_STEP_RAD=0, MAX_DEV_RAD=0),
    dict(name="B 照 kid2026_node.py 現在的設定（IMU 20Hz、回讀晚 1 步）",
         obs="sensors", imu_period_s=0.05, joint_lag=1),
    dict(name="C 同 B 但 FLAT_FEET=False（看腳踝改寫的影響）",
         obs="sensors", imu_period_s=0.05, joint_lag=1, FLAT_FEET=False),
    dict(name="D 開迴路（10/20 實機 log 的條件：沒吃感測器、FLAT_FEET、每步 0.1 rad）",
         obs="nominal", FLAT_FEET=True, MAX_STEP_RAD=0.1, MAX_DEV_RAD=0.6),
]

# 從 kid2026_node.py 讀的設定（只讀等號右邊是常數的那幾行，用 ast 解析，不會執行那支程式）
NODE_KEYS = ["FLAT_FEET", "MAX_STEP_RAD", "MAX_DEV_RAD", "IMU_FORWARD", "IMU_RIGHT", "IMU_LEFT_TURN",
             "IMU_ANG_VEL", "IMU_GYR_UNIT", "JOINT_VEL_SOURCE"]

TASK = "Isaac-Velocity-KID2026-Play-v0"


# =====================================================================================
# 1. 讀部署程式（純 Python，不需要 Isaac；tools 外面的離線測試也用這幾個函式）
# =====================================================================================
def load_core(deploy_dir):
    """import 實機用的 kid2026_core.py —— 用的是「同一份檔案」，不是複製一份，這樣測到的才是實機的程式。"""
    if deploy_dir not in sys.path:
        sys.path.insert(0, deploy_dir)
    import kid2026_core
    return kid2026_core


def read_node_settings(node_path, keys=NODE_KEYS):
    """從 kid2026_node.py 讀設定值。用 ast 只「解析」不「執行」（那支程式一 import 就會要 rclpy）。
    只接受等號右邊是常數 / tuple 的行（例如 FLAT_FEET = True、IMU_FORWARD = ("pitch", +1)）。"""
    tree = ast.parse(open(node_path, encoding="utf-8").read())
    out = {}
    for node in tree.body:                                   # 只看最外層（模組層級）的賦值
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in keys:
                out[name] = ast.literal_eval(node.value)
    missing = [k for k in keys if k not in out]
    if missing:
        raise ValueError(f"{node_path} 裡找不到設定 {missing}")
    return out


# =====================================================================================
# 2. 把模擬的機身狀態「變成」實機 IMU 會送出來的訊息
# =====================================================================================
# 部署程式 (ImuAdapter) 收 IMU 的 yaw/pitch/roll 度數 + 陀螺儀，再換成觀測。
# 這裡做反方向：從模擬的真值 (projected_gravity、root_ang_vel_b) 產生「假設 IMU 裝法正確時」會收到的讀數，
# 然後原封不動交給 ImuAdapter —— 測的是 ImuAdapter 的換算、IMU 的更新頻率、小數位數。
_EULER_GYR_AXIS = {"roll": 0, "pitch": 1, "yaw": 2}          # 同 kid2026_core._EULER_GYR_AXIS


def tilt_from_gravity(g):
    """projected_gravity (base 座標，x 右 y 前 z 上) → (前傾, 右傾) rad。
    是 kid2026_core.gravity_from_tilt 的反函數：g = (sin r cos f, sin f, −cos r cos f)。"""
    fwd = math.asin(max(-1.0, min(1.0, float(g[1]))))
    right = math.atan2(float(g[0]), -float(g[2]))
    return fwd, right


def left_turn_from_quat(q_wxyz):
    """機身姿態四元數 (w,x,y,z) → 俯視逆時針的 yaw (rad)。看機身「前方」(+Y) 在世界座標指向哪。"""
    w, x, y, z = (float(v) for v in q_wxyz)
    fx, fy = 2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z)   # 旋轉矩陣的第 2 欄 = 機身 +Y 在世界的方向
    return math.atan2(-fx, fy)                                    # +Y 轉向 −X（左）= 逆時針 = 正


def fake_imu_message(gravity_b, ang_vel_b, quat_w, mapping, gyr_unit):
    """回傳 (yaw, pitch, roll) 度數（四捨五入到小數 2 位，跟實機訊息一樣）和陀螺儀 (gyr_x, gyr_y, gyr_z)。

    mapping = {"fwd": IMU_FORWARD, "right": IMU_RIGHT, "turn": IMU_LEFT_TURN}，例如 ("pitch", +1)。
    ImuAdapter 的規則是「前傾 = sign × 欄位」，所以反過來「欄位 = sign × 前傾」（sign 是 ±1）。"""
    fwd, right = tilt_from_gravity(gravity_b)
    turn = left_turn_from_quat(quat_w)
    euler = {}
    for key, ang in (("fwd", fwd), ("right", right), ("turn", turn)):
        field, sign = mapping[key]
        euler[field] = round(math.degrees(sign * ang), 2)
    # 陀螺儀：ImuAdapter.gyro_to_base 是 base = [−f_sign·g[f軸], r_sign·g[r軸], t_sign·g[t軸]] × 單位換算
    scale = {"deg": math.pi / 180.0, "rad": 1.0}[gyr_unit]
    gyr = [0.0, 0.0, 0.0]
    (ff, fs), (rf, rs), (tf, ts) = mapping["fwd"], mapping["right"], mapping["turn"]
    gyr[_EULER_GYR_AXIS[ff]] = -fs * float(ang_vel_b[0]) / scale
    gyr[_EULER_GYR_AXIS[rf]] = rs * float(ang_vel_b[1]) / scale
    gyr[_EULER_GYR_AXIS[tf]] = ts * float(ang_vel_b[2]) / scale
    return (euler["yaw"], euler["pitch"], euler["roll"]), tuple(gyr)


# =====================================================================================
# 3. 把模擬的關節角「變成」driver 的 /joint_states（刻度、晚 N 步、位置差分算速度）
# =====================================================================================
class FakeJointStates:
    def __init__(self, mapper, leg_ids, dt, lag):
        self.mapper, self.leg_ids, self.dt, self.lag = mapper, leg_ids, dt, int(lag)
        self.buf = deque(maxlen=self.lag + 2)        # 最近幾筆刻度讀數（多留一筆算差分）

    def push(self, q_true):
        """每個 policy step 呼叫一次：模擬 driver 讀到的 Present Position（整數刻度）。"""
        t = self.mapper.q_to_ticks(np.asarray(q_true, np.float64))
        self.buf.append({m: t[m] for m in self.leg_ids})

    def read(self):
        """部署程式這一步拿到的 (q, dq)：晚 lag 步的那一筆，速度 = 跟前一筆的位置差分 / dt（同 kid2026_node 的 "diff"）。"""
        i = len(self.buf) - 1 - self.lag
        i = max(i, 0)
        q = self.mapper.ticks_to_q(self.buf[i])
        if i == 0:
            return q, np.zeros(12, np.float32)
        q_prev = self.mapper.ticks_to_q(self.buf[i - 1])
        return q, ((q - q_prev) / self.dt).astype(np.float32)


# =====================================================================================
# 4. 安全限制 + 腳底水平 —— 逐行照 kid2026_node.py 的 _clip / _limit
# =====================================================================================
def node_limit(core, q_target, q_sent, flat_feet, max_step, max_dev):
    """回傳 (要送的目標角, 被夾到的關節數)。q_sent = 上一步「實際送出」的角度（刻度反算）。"""
    def clip(q):
        if max_step > 0:
            q = np.clip(q, q_sent - max_step, q_sent + max_step)
        if max_dev > 0:
            q = np.clip(q, core.Q_STAND - max_dev, core.Q_STAND + max_dev)
        return q
    q_t = np.asarray(q_target, np.float64)
    if flat_feet:
        q_t = core.flatten_feet(q_t)
        q = core.flatten_feet(clip(q_t))
        q2 = clip(q)
        n_hit = sum(1 for j in range(12) if (j % 6 < 4 and abs(q[j] - q_t[j]) > 1e-6)
                    or (j % 6 >= 4 and abs(q2[j] - q[j]) > 1e-6))
        q = q2
    else:
        q = clip(q_t)
        n_hit = int(np.sum(np.abs(q - q_t) > 1e-6))
    return q.astype(np.float32), n_hit


# =====================================================================================
# 5. Isaac Lab 主程式
# =====================================================================================
def main():
    sys.stdout.reconfigure(line_buffering=True)
    core = load_core(DEPLOY_DIR)
    node_cfg = read_node_settings(os.path.join(DEPLOY_DIR, "kid2026_node.py"))
    print(f"[deploy_in_sim] 從 kid2026_node.py 讀到：{node_cfg}")

    # ---- 先確認模型載得起來，再花時間啟動 Isaac（Isaac 的 Python 預設沒有 onnxruntime）----
    model_path = os.path.join(DEPLOY_DIR, MODEL_FILE)
    try:
        core.Kid2026Controller(model_path)
    except ImportError as e:
        print(f"\n[deploy_in_sim] 載入 {model_path} 失敗：{e}\n"
              "  Isaac 的 Python 跟系統的 python3 是分開的，要在 Isaac 的 Python 裡裝：\n"
              "      ./isaaclab.sh -p -m pip install onnxruntime\n"
              "  或把設定區的 MODEL_FILE 指向同一個 run 的 model_xxx.pt（Isaac 本來就有 torch）")
        sys.exit(1)
    print(f"[deploy_in_sim] 模型 OK：{model_path}")

    # ---- 啟動 Isaac Sim（之後才能 import isaaclab 的其他東西）----
    import argparse
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args([])                 # 不吃命令列參數，設定都在上面
    args.headless = HEADLESS
    app = AppLauncher(args).app

    # env_cfg.py 在 import 時讀 KID_DELAY_MS；Play 設定在建立時讀 PLAY_*（只影響畫面上的指令箭頭）
    os.environ["KID_DELAY_MS"] = MOTOR_DELAY_MS
    os.environ["KID_TERRAIN"] = "flat"
    os.environ["PLAY_PUSH"] = "0"
    os.environ["PLAY_SPEED"] = str(CMD[1])
    os.environ["PLAY_SIDE"] = str(-CMD[0])       # Play 的 PLAY_SIDE 是「+往左」，KID 的 vx 是「+往右」
    os.environ["PLAY_YAW"] = str(CMD[2])

    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401  註冊所有任務（包含 kid）
    from isaaclab_tasks.manager_based.locomotion.velocity.config.kid import contract as C
    from isaaclab_tasks.utils import parse_env_cfg

    # ---- 部署程式的常數必須跟訓練的 contract 一樣，不一樣就不要測了 ----
    bad = []
    if not np.allclose(core.Q_STAND, [C.Q_STAND[n] for n in C.LEG_JOINT_NAMES], atol=1e-6): bad.append("Q_STAND")
    for k in ("POLICY_DT", "ACTION_SCALE", "GAIT_PERIOD", "GAIT_OFFSET", "STANCE_RATIO", "STAND_PHASE", "HISTORY_LENGTH"):
        if abs(getattr(core, k) - getattr(C, k)) > 1e-9: bad.append(k)
    if list(core.LEG_JOINT_NAMES) != list(C.LEG_JOINT_NAMES): bad.append("LEG_JOINT_NAMES")
    if bad:
        raise RuntimeError(f"kid2026_core.py 跟 contract.py 不一致：{bad}")

    cfg = parse_env_cfg(TASK, num_envs=1)
    cfg.scene.num_envs = 1
    if not RANDOMIZE:                            # 受控實驗（同 check_env.py）
        cfg.events.actuator_gains = None
        cfg.events.add_base_mass = None
        cfg.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        cfg.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    cfg.episode_length_s = HOLD_S + RUN_S + 5.0  # 不要在測試途中因為時間到被 reset

    env = gym.make(TASK, cfg=cfg)
    base = env.unwrapped
    robot = base.scene["robot"]
    tm = base.termination_manager
    leg_idx = robot.find_joints(core.LEG_JOINT_NAMES, preserve_order=True)[0]
    dev = base.device
    dt = core.POLICY_DT
    cmd = np.array(CMD, np.float32)
    mapper = core.TickMapper()
    q_stand = core.Q_STAND.astype(np.float64)

    imu_s = base.scene["imu"]                    # WaistLink 上的 IMU（env_cfg 的 scene.imu）= 訓練時 policy 讀的來源

    def state():
        """env 0 的真值（numpy）。g / w / quat 讀 IMU 感測器（跟訓練一樣），其他讀 robot。"""
        d, di = robot.data, imu_s.data
        return dict(g=di.projected_gravity_b[0].cpu().numpy(), w=di.ang_vel_b[0].cpu().numpy(),
                    quat=di.quat_w[0].cpu().numpy(), q=d.joint_pos[0, leg_idx].cpu().numpy(),
                    v_fwd=float(d.root_lin_vel_b[0, 1]), z=float(d.root_pos_w[0, 2]))

    def send(q_cmd):
        """把要送給馬達的 12 個角度變成 env 的 action：JointPositionAction 會算 Q_STAND + 0.25 × a = q_cmd。"""
        a = (np.asarray(q_cmd, np.float64) - q_stand) / core.ACTION_SCALE
        obs, rew, term, trunc, extras = env.step(torch.tensor(a[None], dtype=torch.float32, device=dev))
        reasons = [n for n in tm.active_terms if bool(tm.get_term(n)[0])]
        return bool(term[0]), bool(trunc[0]), reasons

    os.makedirs("logs", exist_ok=True)
    csv_path = os.path.join("logs", time.strftime("deploy_in_sim_%Y%m%d_%H%M%S.csv"))
    fcsv = open(csv_path, "w", newline="")
    w = csv.writer(fcsv)
    w.writerow(["scenario", "k", "t", "fwd_deg", "right_deg", "v_fwd", "z", "a_max", "n_clip"]
               + [f"cmd_{n}" for n in core.LEG_JOINT_NAMES] + [f"act_{n}" for n in core.LEG_JOINT_NAMES])

    summary = []
    for sc in SCENARIOS:
        s = dict(node_cfg, **sc)                 # kid2026_node.py 的設定，再被情境覆寫
        mapping = {"fwd": s["IMU_FORWARD"], "right": s["IMU_RIGHT"], "turn": s["IMU_LEFT_TURN"]}
        imu = core.ImuAdapter(*mapping.values(), gyr_unit=s["IMU_GYR_UNIT"] if s["IMU_ANG_VEL"] == "gyr" else None)
        joints = FakeJointStates(mapper, core.LEG_MOTOR_IDS, dt, s.get("joint_lag", 0))
        ctrl = core.Kid2026Controller(os.path.join(DEPLOY_DIR, MODEL_FILE))
        print(f"\n===== {s['name']} =====")
        env.reset()

        # ---- HOLD：站在 Q_STAND，同時讓 IMU / 回讀先有資料 ----
        imu_latest, t_imu = None, -1e9
        fell, why = False, ""
        for i in range(int(round(HOLD_S / dt))):
            term, trunc, reasons = send(q_stand)
            st = state()
            joints.push(st["q"])
            if term:
                fell, why = True, f"HOLD 階段就倒了 {reasons}"
                break
        t_sim = 0.0
        ctrl.reset()
        q_sent = mapper.ticks_to_q(mapper.q_to_ticks(q_stand)).astype(np.float64)
        n_clip_total, tilts, vels, k = 0, [], [], 0

        # ---- POLICY ----
        while not fell and k < int(round(RUN_S / dt)):
            st = state()
            # IMU：每 imu_period_s 才有一筆新訊息（sample-and-hold），跟實機 callback 一樣只在新訊息時呼叫 update
            if s["obs"] == "sensors":
                if t_sim - t_imu >= s.get("imu_period_s", 0.0) - 1e-9:
                    (yaw, pitch, roll), gyr = fake_imu_message(st["g"], st["w"], st["quat"], mapping, s["IMU_GYR_UNIT"])
                    imu_latest = imu.update(t_sim, yaw, pitch, roll, gyr if s["IMU_ANG_VEL"] == "gyr" else None)
                    t_imu = t_sim
                ang_vel, gravity, _ = imu_latest
                q_obs, dq_obs = joints.read()
            else:                                # 開迴路：跟 kid2026_node.py 的 IMU_MODE="off" + "nominal" 一樣
                ang_vel, gravity = np.zeros(3, np.float32), np.array([0, 0, -1], np.float32)
                q_obs, dq_obs = core.Q_STAND.copy(), np.zeros(12, np.float32)

            q_target, info = ctrl.step(cmd, ang_vel, gravity, q_obs, dq_obs)
            q_cmd, n_hit = node_limit(core, q_target, q_sent, s["FLAT_FEET"], s["MAX_STEP_RAD"], s["MAX_DEV_RAD"])
            n_clip_total += n_hit
            ticks = mapper.q_to_ticks(q_cmd)                      # 送出的是整數刻度
            q_sent = mapper.ticks_to_q(ticks).astype(np.float64)  # 馬達真正收到的角度
            term, trunc, reasons = send(q_sent)

            fwd, right = (math.degrees(x) for x in tilt_from_gravity(st["g"]))
            tilts.append(max(abs(fwd), abs(right)))
            vels.append(st["v_fwd"])
            w.writerow([s["name"][:1], k, f"{t_sim:.2f}", f"{fwd:.2f}", f"{right:.2f}", f"{st['v_fwd']:.3f}",
                        f"{st['z']:.3f}", f"{np.abs(info['action']).max():.2f}", n_hit]
                       + [f"{x:.4f}" for x in q_sent] + [f"{x:.4f}" for x in st["q"]])
            if term:
                fell, why = True, f"Isaac 終止條件 {reasons}"
                break
            st2 = state()
            joints.push(st2["q"])
            if max(abs(x) for x in tilt_from_gravity(st2["g"])) > math.radians(FALL_TILT_DEG):
                fell, why = True, f"傾斜超過 {FALL_TILT_DEG}°"
                k += 1
                break
            k += 1
            t_sim += dt
            if k % 50 == 0:
                print(f"  t={k * dt:5.1f}s 相位={info['phase']:.3f} 前傾={fwd:+5.1f}° 右傾={right:+5.1f}° "
                      f"前進速度={st['v_fwd']:+.2f} |a|max={np.abs(info['action']).max():.2f} 被夾累計={n_clip_total}")

        line = (f"{s['name']}\n    {'倒了' if fell else '沒倒'}：撐了 {k * dt:.2f}s"
                + (f"（{why}）" if fell else "")
                + f" | 平均前進速度 {np.mean(vels) if vels else float('nan'):+.3f} m/s（指令 {CMD[1]}）"
                + f" | 最大傾斜 {max(tilts) if tilts else float('nan'):.1f}° | 被夾 {n_clip_total} 次")
        print(line)
        summary.append(line)
        fcsv.flush()

    fcsv.close()
    print("\n================ 摘要 ================")
    print(f"指令 {CMD}，HOLD {HOLD_S}s，每個情境最多 {RUN_S}s，馬達延遲 {MOTOR_DELAY_MS} ms，隨機化={'開' if RANDOMIZE else '關'}")
    for line in summary:
        print(line)
    print(f"逐步資料：{os.path.abspath(csv_path)}")
    env.close()
    app.close()


if __name__ == "__main__":
    main()
