# -*- coding: utf-8 -*-
"""
robot_cfg.py —— KID2026 的 ArticulationCfg（Isaac Lab 要怎麼載入 kidurdf.urdf 轉出來的 USD）
========================================================================================

這裡決定：
  - USD 路徑
  - 出生時的位置與關節角（= contract.Q_STAND）
  - 馬達模型（DCMotorCfg：力矩-轉速曲線、PD 增益、轉子反射慣量）
  - 各種 link / 關節名稱分組

座標方向：base_link 前方 = +X、左方 = +Y、上方 = +Z（見 contract.py）。
base_link = 骨盆（兩髖直接接在上面）；軀幹是 WaistLink（NX、IMU、電池擋板都在這裡）。
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg

from . import contract
from .delayed_motor import DelayedDCMotorCfg

# =============================================================================
# 路徑
# =============================================================================
# kidurdf.urdf 用 scripts/tools/convert_urdf.py 轉出來的 USD（指令見 README）
# 用環境變數 KID_USD_PATH 指定，或直接改這一行
KID_USD_PATH = os.environ.get("KID_USD_PATH", "/home/xu/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/USD/kid.usd")

# =============================================================================
# 名稱
# =============================================================================
LEG_JOINT_NAMES = contract.LEG_JOINT_NAMES       # 12 個，policy 控制
UPPER_JOINT_NAMES = [                             # 11 個，不給 policy 控制，PD 固定在預設角（手臂側舉，其餘 0）
    "LshouderJoint", "LarmJoint", "LforarmJoint", "LhandJoint",
    "RshouderJoint", "RarmJoint", "RforarmJoint", "RhandJoint",
    "NeckJoint", "HeadJoint", "WaistJoint",
]
FEET_BODY_NAMES = ["Lsoles_of_feetLink", "Rsoles_of_feetLink"]   # 固定 [左, 右]
BASE_BODY_NAME = "base_link"

# 摔倒判定：髖以上任何 link 碰到地面就終止 episode。
#    不能只放軀幹：軀幹（WaistLink）在骨盆上方，手臂靠 PD 垂著，摔倒時手和頭會先撐地 →
#    軀幹碰不到地 → 不會終止 → 機器人躺在地上繼續領 alive reward（kid_rl 實測過）。
#    手臂 link 名稱是照關節名稱推的（LshouderJoint → LshouderLink）。
#    名稱不存在的話 Isaac Lab 建環境時會直接報錯，不會默默略過。
#    手掌（L/RhandLink）不在清單裡：開了自碰撞之後，大腿往外張就會撞到垂在旁邊的手
#    （Isaac 吊空掃 320 種腿部姿勢，被腿碰到的上半身 link 只有手掌）→ 會被誤判成摔倒。
#    ContactSensor 只量地面接觸（filter_prim_paths_expr）行不通：平地和地形的碰撞 prim 路徑不同，
#    PhysX 又要求 filter 剛好對到一個 prim。靠手撐地的摔倒由前臂/頭碰地或 bad_orientation（46°）抓。
UPPER_BODY_BODIES = [
    "base_link", "WaistLink", "NeckLink", "HeadLink",
    "LshouderLink", "RshouderLink", "LarmLink", "RarmLink",
    "LforarmLink", "RforarmLink",
]
TORSO_BODY_NAME = "WaistLink"                   # 軀幹（NX、IMU、電池）：質量 / 重心隨機化套在這裡
# =============================================================================
# 出生高度
# =============================================================================
# 0 度姿勢（腿打直）時，腳底最低點在 base_link 原點下方 0.3247 m（從 URDF 算的；舊 kid2026.usd 是 0.4494）。
# 站姿膝蓋彎曲 → 髖→踝 從 L1+L2 縮成 STAND_HEIGHT → 整體降低這個差值。多 5 mm 避免一出生就穿進地面。
FOOT_BOTTOM_BELOW_BASE_STRAIGHT = 0.3247
INIT_BASE_HEIGHT = (
    FOOT_BOTTOM_BELOW_BASE_STRAIGHT
    - (contract.LEG_L1_M + contract.LEG_L2_M - contract.STAND_HEIGHT_M)
    + 0.005
)

# =============================================================================
# 馬達（ROBOTIS 官方規格，13 V 內插；推導見 kid_rl/robot_cfg.py）
# =============================================================================
# DCMotorCfg 的力矩上限隨轉速線性下降：
#     τ_max(ω) = 堵轉力矩 × (1 − ω / 無載轉速)，再夾到 effort_limit
# ImplicitActuatorCfg 則是「任何轉速都能出滿額力矩」，真實的 Dynamixel 做不到。
#
#   腿 + 腰  XM540-W270-R：堵轉 11.42 N·m、無載 3.403 rad/s
#   手 + 頭  XM430-W350-R：堵轉  4.35 N·m、無載 5.226 rad/s
#
# ── K / D 照實機 XM540-W270 的位置控制換算（2026-10-08，舊值 K=25、D=1.9、effort 8.0）──
# 實機 driver 沒寫 Position P/I/D Gain → 出廠值 P = 800、I = 0、D = 0，Operating Mode 3（位置控制）。
# 韌體：PWM = KPP × 誤差刻度，KPP = P / 128；PWM 885 = 100% 電壓；1 rad = 4096 / 2π 刻度。
# 不計反電動勢時，PWM 比例 × 堵轉力矩 = 輸出力矩 →
#     K = (800/128) × (4096/2π) / 885 × 11.42 = 52.6 N·m/rad
# 實機 D gain = 0，但馬達反電動勢本身就是一個黏滯阻尼：
#     τ = 堵轉力矩 × (PWM 比例 − ω / 無載轉速)   →   D = 11.42 / 3.403 = 3.36 N·m·s/rad
# 而 DCMotorCfg 正好是「K·誤差 − D·ω，再夾到 [堵轉 × (−1 − ω/ω0), 堵轉 × (1 − ω/ω0)]」，
# 跟上面的式子代數上完全相同 → D 取 3.36 時就是 PWM 位置控制的精確模型（不含齒輪摩擦）。
#   頻寬 √(K/J) ≈ 11.5 Hz、阻尼約 2.3 倍臨界（J 只算 armature 0.01，加上連桿慣量後頻寬更低）：實機是「硬但不會彈」。
# effort_limit 8.0 N·m ≈ 70% 堵轉力矩：故意比實機小，留餘裕。
#   實機的力矩通常達不到規格書：電池電壓下降、馬達發熱、齒輪效率都會讓它變小。
#   模擬給的力矩比實機少，policy 就不會學成依賴峰值力矩的動作；反過來實機的力矩比模擬多，只會跟得更準。
#   Mode 3 只受 PWM Limit 限制（Current Limit 暫存器只在電流模式 0、5 有用），實機上限還是堵轉力矩 → 實機不用另外設定。
#   顯式 PD 的穩定條件 D·dt/J < 2：D = 3.36、J = 0.01 時 dt = 0.005 → 1.68，隨機化 ×1.5 就會抖 →
#    env_cfg 把 sim.dt 改成 0.0025（decimation 8，policy 仍是 50 Hz）。
#   實機 P gain 一改（driver 的 /set_position_gain），K 要照 P × 0.0658 跟著改（舊堵轉 11.42 的係數；實測值見下面，係數 0.0841）。
# armature 0.01 = 轉子慣量 × 減速比²，估計值（USD 沒有這個欄位），精確值要做系統辨識。
#   這些都是規格書推出來的，不是量測值 —— 只有腿部 12 軸的 K / D 訓練時會被隨機化（env_cfg 的 actuator_gains）；
#   腰、手、頭的增益都沒有隨機化。（腿部 armature 2026-12-10 起有隨機化：env_cfg 的 KID_ARMATURE_SCALE）
# 欄位對照：saturation_effort = 堵轉力矩 [N·m]（轉速-力矩曲線的起點，不是上限）
#           effort_limit      = 力矩上限 [N·m]（最後再夾一次）
#           velocity_limit    = 無載轉速 [rad/s]（曲線在這個轉速降到 0）
#           stiffness / damping = K [N·m/rad] / D [N·m·s/rad]；armature = 轉子反射慣量 [kg·m²]
#
# ── 2026-12-04 改用實測值（系統辨識；上面的推導是舊的規格書值，留著當參考）──
#   舊值：K=52.6、D=3.36、堵轉 11.42、effort 8.0、無載 3.403、armature 0.01、沒有關節摩擦
#   friction = 關節靜摩擦力矩 [N·m]（Isaac Sim 5.0 以後是力矩，4.5 是無單位係數）
#   實測電壓 16.5 V（4S 鋰電池剛充飽；官方規格上限 14.8 V）。堵轉 14.6 跟官方 12～14.8 V 線性外推到 16.5 V 的 14.3 只差 2%
#   effort_limit = 堵轉 × 70% = 10.2：電池放電到標稱 14.8 V 時堵轉只剩約 13.1、到 13.2 V 剩約 11.7，留餘裕
#   電壓下降時 K 跟電壓成正比（13.2 V ≈ ×0.8 = actuator_gains 隨機化下限），D = 堵轉/無載 兩者都正比電壓 → 不變
#   velocity_limit 5.94 rad/s 比官方外推值（16.5 V ≈ 4.32）大 37%，量法待確認
#   K = 實機 P 800 用實測堵轉力矩換算：800/128 × 4096/2π ÷ 885 × 14.6055 = 67.2409 → K/P = 0.0841
#   實機 P gain 改了，K 要照 P × 0.0841 跟著改
#   只套用在 XM540（腿 + 腰）；手、頭是 XM430，型號不同，仍用 ARM_MOTOR
#
# ── 2026-12-09 重新辨識（bam-main 的 params/xm540_w270/m1.json，to_isaaclab.py 換算，P=800、16.5 V）──
#   12/4 的值只用 1 組負載（16 筆）擬合、arm-mass 也填錯；這次用 7 組負載 / 2 種臂長共 112 筆重擬合
#   12/4 舊值：K=67.2409、D=2.52724、堵轉 14.6055、無載 5.9421、armature 0.0355284、friction 0.163873
#   新 K/D 是舊值 ×1.084 / ×1.087，在 actuator_gains 隨機化範圍（K ×0.8～1.2、D ×0.5～1.5）內
#   K = 800/128 × 4096/2π ÷ 885 × 15.8262 = 72.861 → K/P = 0.0911（取代上面的 0.0841）
#   effort_limit 維持 10.2（約堵轉的 64%，比 70% 更保守）
LEG_MOTOR = dict(saturation_effort=15.8262, effort_limit=10.2, velocity_limit=5.89008,
                 stiffness=72.861, damping=2.74712, armature=0.0355354, friction=0.166887, dynamic_friction=0.166887)
# LEG_MOTOR 是在這個電壓量的 [V]。2026-12-10 起腿部 12 軸的電池電壓有隨機化（env_cfg 的 KID_BATTERY_V，
# delayed_motor.py）：K、堵轉、無載轉速 × V / 16.5，D 不變。腰（也用 LEG_MOTOR）、手、頭沒有。
LEG_MOTOR_VOLTAGE = 16.5
# 手、頭（XM430-W350）：不給 policy 控制，只要能把姿勢撐住。
#   P = 800 照同樣換算 K ≈ 20，剛好就是這個值；D 用舊值 1.6（反電動勢換算是 0.83），沒有重新調
ARM_MOTOR = dict(saturation_effort=4.35, effort_limit=3.0, velocity_limit=5.226,
                 stiffness=20.0, damping=1.6, armature=0.01)


# 手臂側舉（左 +、右 − = 往外）。關節 0 時手掌插進大腿的碰撞網格（開自碰撞後 ~1200 N 的假接觸；
# 當初手掌還在 UPPER_BODY_BODIES 裡 → 每一步都被判摔倒，現在已經拿掉，但假接觸還是會推腿）。Isaac 吊空實測：0.1 rad 還碰得到、0.2 rad 就分開，
# 取 0.25 留餘裕。實機 STAND_GP 的 ID 2/6 = 2048∓123 刻度 ≈ ±10.8°，手臂應該本來就是張開的（未逐軸核對）。
ARM_ABDUCTION = 0.25


def _init_joint_pos() -> dict[str, float]:
    """出生時 23 個關節的角度：腿 = 站姿、手臂側舉 ARM_ABDUCTION、其他上半身 0。"""
    # Isaac Lab 規定一個關節只能被一個 key 匹配到 → 23 個全部明確列出
    pos = dict(contract.Q_STAND)
    pos.update({name: 0.0 for name in UPPER_JOINT_NAMES})
    pos.update({"LarmJoint": ARM_ABDUCTION, "RarmJoint": -ARM_ABDUCTION})
    return pos


KID_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",           # 每個 env 底下的 Robot（ENV_REGEX_NS 會展開成各 env 的路徑）
    spawn=sim_utils.UsdFileCfg(
        usd_path=KID_USD_PATH,
        activate_contact_sensors=True,          # ContactSensor 需要
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,              # 是否關閉重力
            retain_accelerations=False,         # 是否把力 / 加速度帶到下一個子步（PhysX 的 retainAccelerations）
            linear_damping=0.0,                 # 不加空氣阻力之類的人工阻尼
            angular_damping=0.0,                # 角阻尼
            max_linear_velocity=100.0,          # 線速度上限 [m/s]（只是防數值爆掉，正常不會碰到）
            # ⚠️ 單位是 deg/s（不是 rad/s）：100 deg/s ≈ 1.75 rad/s，摔倒或擺腿時 link 的角速度可能真的會被夾到
            #    （Isaac Lab 其他機器人多用 1000）
            max_angular_velocity=100.0,
            max_depenetration_velocity=1.0,     # 穿進地面時往外推的最大速度 [m/s]，太大會被彈飛
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # 自碰撞打開：站姿兩腳內側只有 3 cm（contract.STANCE_ROLL）→ 一定要模擬兩腳互撞，
            # 否則 policy 會學出交叉腳。手臂要側舉（ARM_ABDUCTION），不然手掌一開始就插在大腿裡。
            enabled_self_collisions=True,       # 是否啟用機器人自身各個連桿之間的碰撞檢測
            solver_position_iteration_count=8,  # PhysX 每步解約束的迭代次數：越多越準、越慢
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, INIT_BASE_HEIGHT),       # 相對各 env 原點；reset 事件會再隨機平移、轉向
        joint_pos=_init_joint_pos(),
        joint_vel={".*": 0.0},                  # 所有關節速度 0
    ),
    # 軟極限 = 硬極限的 90%；超過就被 dof_pos_limits 懲罰（env_cfg 只罰 4 個腳踝關節）
    soft_joint_pos_limit_factor=0.9,
    # 三組馬達。名稱 "legs" 會被 env_cfg.py（設定延遲步數）和 tools/check_env.py（讀阻尼）用到，不要改
    actuators={
        # 腿 = DCMotor + 控制延遲（delayed_motor.py）。延遲步數這裡先給 0，env_cfg.py 依 KID_DELAY_MS 設定
        "legs": DelayedDCMotorCfg(joint_names_expr=LEG_JOINT_NAMES, voltage_ref=LEG_MOTOR_VOLTAGE, **LEG_MOTOR),
        "waist": DCMotorCfg(joint_names_expr=["WaistJoint"], **LEG_MOTOR),     # 腰跟腿同型號
        "upper": DCMotorCfg(joint_names_expr=[n for n in UPPER_JOINT_NAMES if n != "WaistJoint"], **ARM_MOTOR),
    },
)
"""KID2026（58 cm、5.5 kg、23 軸）。"""
