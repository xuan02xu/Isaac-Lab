# -*- coding: utf-8 -*-
"""
contract.py —— 「訓練好的 .pt 檔」跟「環境 / 實機」之間的約定
==============================================================

這個檔案裡的每一個數字，都被「烙」進訓練出來的 policy 裡。
改了任何一個，舊的 .pt 就不能再接續訓練（或上機）了。

為什麼要獨立成一個檔案：
  1. 一個地方說清楚「什麼不能改」—— 其他設定（reward 權重、隨機化、地形、推力、
     指令範圍……）都可以在接續訓練時隨意調整，只有這裡的不行。
  2. 會改「形狀」的（例如 HISTORY_LENGTH）改了之後，接續訓練時 rsl_rl 會直接報錯
     （load_state_dict 是 strict 模式）。但大部分項目**不會**改形狀 —— 例如步態週期、
     站姿、關節順序 —— 改了也不會報錯，舊 policy 只是默默地做錯事。
     所以每次訓練都會把這份約定寫進 logs/.../params/env.yaml（env_cfg.py 的 kid_contract），
     接續訓練前用 tools/check_resume.py 比對新舊兩份。
  3. 實機部署程式也要用同一組數字（步態週期、關節順序、站姿、觀測順序），
     可以直接把這個檔案複製過去 —— 它是純 Python，不依賴 Isaac Lab。

⚠️ 這個檔案不能 import isaaclab（tools/check_resume.py 和實機程式要能直接讀它）。
"""

import math

# =============================================================================
# 時間
# =============================================================================
# policy 每 0.02 s 做一次決策（sim.dt 0.0025 × decimation 8，env_cfg.py 會檢查）。
POLICY_DT = 0.02

# =============================================================================
# 座標系（kidurdf.urdf，從 URDF 算的）
# =============================================================================
#   base_link = 骨盆：前方 = +X、左方 = +Y、上方 = +Z
#   → 速度指令 [lin_vel_x, lin_vel_y, ang_vel_z] = [前後(+前), 左右(+左), yaw(+左轉)]
FORWARD_AXIS = 0        # 前方是 base 的第幾軸（0=X, 1=Y）
FORWARD_SIGN = 1.0      # +X 是前方

# =============================================================================
# 腿部關節順序 —— 動作、觀測、鏡射、實機都用這個順序
# =============================================================================
LEG_JOINT_NAMES = [
    "Lhip_jointJoint", "LassJoint", "LthightJoint", "LcalvesJoint", "LankleJoint", "Lsoles_of_feetJoint",
    "Rhip_jointJoint", "RassJoint", "RthightJoint", "RcalvesJoint", "RankleJoint", "Rsoles_of_feetJoint",
]

# =============================================================================
# 站姿（= 預設關節角 = 動作的零點 = 觀測 joint_pos 的零點）
# =============================================================================
# 動作：q_target = Q_STAND + ACTION_SCALE × a
# 觀測：joint_pos = q − Q_STAND
# 所以改站姿 = 改了動作和觀測兩邊的意義。
#
# 腿長 / 站高 = 實機 Parameter.py 的 L1、L2、STAND_HEIGHT（cm → m）
LEG_L1_M = 0.125
LEG_L2_M = 0.125
STAND_HEIGHT_M = 0.21          # 站姿時 髖 → 踝 的垂直距離
# 大小腿等長 → 等腰三角形：cos θ = 站高 / 腿長；髖 pitch −θ、膝 +2θ、踝 pitch −θ（相加 = 0 → 腳掌水平）
# ⚠️ L1 ≠ L2 時這個公式不成立，要改用一般的兩連桿 IK。
_THETA = math.acos(STAND_HEIGHT_M / (LEG_L1_M + LEG_L2_M))   # 0.34817 rad

# 髖 roll 外張、踝 roll 反向同樣角度（腳掌保持水平）。決定站立時兩腳的寬度：
#   roll（Isaac FK 實測）  腳掌 link 原點距離   腳掌中心距離（原點往外各 3.5 mm）
#     0                        8.90 cm              9.60 cm
#     0.0085 (0.49°)           9.30 cm             10.00 cm   ← 現在：= 實機理想站姿（量到約 10 cm）
#     0.1222 (7°)             14.63 cm             15.33 cm   ← 2026-10-07 以前
# 為什麼從 7° 改回來：實機站姿只有 10 cm，部署時 stand_ticks ↔ Q_STAND 對不上 5 cm，
#   policy 在模擬裡「從 15 cm 往內收 3 cm」的動作，到實機變成兩腳撞在一起。
# 腳掌寬 7 cm → 10 cm 時兩腳內側只剩 3 cm，所以模擬一定要開自碰撞（robot_cfg.py），
#   否則 policy 會學出雙腳交叉（7° 以前就是因為這樣才加寬的）。
# 正負號：URDF 的髖 roll（*assJoint）、踝 roll（*soles_of_feetJoint）左右都繞 −X
#   → 左髖 −θ、右髖 +θ 才是外張；踝 roll 跟同側髖 roll 相反（腳掌水平）。
# ⚠️ tools/check_env.py 的 [4] 會印站立時雙腳橫向距離（link 原點，左腳在 +Y），應該約 +0.093 m。
STANCE_ROLL = 0.0085            # rad = 0.49°

#              yaw   roll          pitch    knee         ankle    ankle_roll
_L = [0.0, -STANCE_ROLL, -_THETA, 2.0 * _THETA, -_THETA, +STANCE_ROLL]
_R = [0.0, +STANCE_ROLL, -_THETA, 2.0 * _THETA, -_THETA, -STANCE_ROLL]
Q_STAND = dict(zip(LEG_JOINT_NAMES, _L + _R))

# 動作縮放：policy 輸出 1.0 = 關節偏離站姿 0.25 rad（unitree G1 的值）
ACTION_SCALE = 0.25

# =============================================================================
# 步態時鐘
# =============================================================================
# 一個完整左右週期的秒數。必須是 POLICY_DT 的整數倍（0.60 / 0.02 = 30 步）。
# 實機：相位 = (走路開始後的步數 % 30) / 30 —— 用整數算，跟模擬完全一致。
#   支撐期 0.60 × 0.55 = 0.33 s、擺動期 0.27 s（原本週期 0.8 s 時是 0.44 / 0.36 s）。
#   一步 = 半個週期 0.30 s：最高前進 0.5 m/s 時一步 0.5 × 0.30 = 15 cm（腿長只有 25 cm）。
GAIT_PERIOD = 0.60
GAIT_OFFSET = 0.5               # 右腳相位 = 左腳 + 0.5（左右交替）
STANCE_RATIO = 0.55             # 相位 < 0.55 = 該著地（> 0.5 → 每週期有 2 段各 5% 的雙腳支撐）
STAND_PHASE = 0.025             # 站立模式時相位凍結在這裡（雙腳支撐窗口 [0, 0.05) 的中點）
STAND_VEL_THRESH = 0.064        # 指令死區：|v| < 0.064 m/s 且 |ω| < 0.1 rad/s → 站立模式
STAND_ANG_THRESH = 0.10

# =============================================================================
# 觀測（policy = actor）—— 順序 = 實機組向量的順序
# =============================================================================
# 每一項各自保留最近 HISTORY_LENGTH 步，最舊的在前，然後依下面的順序串起來：
#   [ang_vel(t−4..t) 15 | gravity 15 | cmd 15 | joint_pos 60 | joint_vel 60 | actions 60 | phase 10 | standing 5]
POLICY_OBS_TERMS = [
    ("base_ang_vel", 3),        # IMU 陀螺儀，base_link 座標，rad/s
    ("projected_gravity", 3),   # IMU 姿態 → R(q)ᵀ·(0, 0, −1)，base_link 座標
    ("velocity_commands", 3),   # [前後(+前), 左右(+左), yaw(+左轉)]（見上面座標系）
    ("joint_pos", 12),          # q − Q_STAND，順序 = LEG_JOINT_NAMES
    ("joint_vel", 12),          # rad/s
    ("actions", 12),            # 上一步 policy 的原始輸出（還沒乘 ACTION_SCALE）
    ("gait_phase", 2),          # [sin 2πφ, cos 2πφ]
    ("standing_mode", 1),       # 指令在死區內 = 1
]
CRITIC_OBS_TERMS = [("base_lin_vel", 3)] + POLICY_OBS_TERMS   # critic 只在訓練時用，不疊歷史
HISTORY_LENGTH = 5              # actor 每一項保留最近 5 步（0.1 s）


def as_dict() -> dict:
    """整份約定（寫進 env.yaml，給 tools/check_resume.py 比對）。只用 YAML 能存的型別。"""
    return {
        "POLICY_DT": POLICY_DT,
        "FORWARD_AXIS": FORWARD_AXIS,
        "FORWARD_SIGN": FORWARD_SIGN,
        "LEG_JOINT_NAMES": list(LEG_JOINT_NAMES),
        # 照關節順序排成 list；取 6 位小數，避免浮點表示法的差異被誤判成「不一樣」
        "Q_STAND": [round(Q_STAND[n], 6) for n in LEG_JOINT_NAMES],
        "ACTION_SCALE": ACTION_SCALE,
        "GAIT_PERIOD": GAIT_PERIOD,
        "GAIT_OFFSET": GAIT_OFFSET,
        "STANCE_RATIO": STANCE_RATIO,
        "STAND_PHASE": STAND_PHASE,
        "STAND_VEL_THRESH": STAND_VEL_THRESH,
        "STAND_ANG_THRESH": STAND_ANG_THRESH,
        # tuple 轉成 list：YAML 存 tuple 會帶 !!python/tuple 標籤，list 比較好讀回來
        "POLICY_OBS_TERMS": [[n, d] for n, d in POLICY_OBS_TERMS],
        "CRITIC_OBS_TERMS": [[n, d] for n, d in CRITIC_OBS_TERMS],
        "HISTORY_LENGTH": HISTORY_LENGTH,
    }
