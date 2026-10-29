# -*- coding: utf-8 -*-
"""
env_cfg.py —— KID2026 唯一的訓練環境：純 RL 盲走 + 步態時鐘
===============================================================

任務：Isaac-Velocity-KID2026-v0（看結果：Isaac-Velocity-KID2026-Play-v0）

一個任務、一份 .pt 一路訓練下去：
  * 站立、走路、轉彎、側移都在同一個任務裡（零指令 = 站立模式，見 mdp/gait_clock.py）
  * 接續訓練：train.py --resume --load_run <run 資料夾> --checkpoint model_XXXX.pt
  * 可以在兩次訓練之間調整的：reward 權重、隨機化、地形（KID_TERRAIN）、推力（KID_PUSH）、指令範圍
  * 不能調整的：contract.py 裡的所有東西（觀測、動作、站姿、步態週期……）
    → 接續前跑 tools/check_resume.py 比對

這個檔案由上到下依序是 MDP 的七個部分：
    Scene        場景：機器人、地形、接觸感測器
    Observations 觀測：actor 48 維 × 5 幀、critic 51 維
    Actions      動作：12 個腿關節的目標角度
    Commands     指令：要走多快、往哪走、轉多快
    Rewards      獎勵
    Events       隨機化與重置
    Terminations 結束條件
"""

import os

import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.sensors import ImuCfg

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp   # Isaac Lab 內建的函式
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from . import contract as C
from .mdp import foot_orientation as foot                            # 自己寫的：腳掌姿態
from .mdp import gait_clock as clock                                 # 自己寫的：步態時鐘
from .mdp import posture                                             # 自己寫的：機身姿態
from .mdp import push                                                # 自己寫的：推 + 記錄被推的時間
from .mdp import sim2real as s2r                                     # 自己寫的：感測器誤差 / 延遲
from .mdp.motion_command import MotionModeVelocityCommandCfg         # 自己寫的：動作模式指令
from .robot_cfg import FEET_BODY_NAMES, KID_CFG, LEG_JOINT_NAMES, TORSO_BODY_NAME, UPPER_BODY_BODIES

# =============================================================================
# 常用的關節 / body 選擇器
# =============================================================================
# preserve_order=True：照我們列的順序取（不讓 Isaac Lab 依內部索引重排）。
#   腿關節 → 順序 = contract.LEG_JOINT_NAMES（動作、觀測、鏡射、實機共用）
#   腳     → 固定 [左, 右]，跟時鐘的 leg_phase 對齊
LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES, preserve_order=True)
FEET = SceneEntityCfg("robot", body_names=FEET_BODY_NAMES, preserve_order=True)
FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=FEET_BODY_NAMES, preserve_order=True)
# IMU 感測器（__post_init__ 裡的 self.scene.imu，掛在 WaistLink）。
#      DelayedObs 的 imu_ang_vel / imu_gravity 一定要帶這個；沒帶或指錯，建環境時
#      sim2real.DelayedObs.__init__ 會直接報錯（不然 imu_gravity 會默默讀到 base_link）。
IMU = SceneEntityCfg("imu")

# 關節名稱分組（給個別 reward 用）。USD 的命名：hip_joint = 髖 yaw、ass = 髖 roll、thight = 髖 pitch、
# calves = 膝、ankle = 踝 pitch、soles_of_feet = 踝 roll
HIP_YAW = ["Lhip_jointJoint", "Rhip_jointJoint"]
HIP_ROLL = ["LassJoint", "RassJoint"]
ANKLES = ["LankleJoint", "RankleJoint", "Lsoles_of_feetJoint", "Rsoles_of_feetJoint"]   # 踝 pitch + 踝 roll
HIP_KNEE = HIP_YAW + HIP_ROLL + ["LthightJoint", "RthightJoint", "LcalvesJoint", "RcalvesJoint"]   # 除了腳踝的 8 個

# 推力（m/s）：0 = 不推。可以在接續訓練時調整（不影響 .pt 相容性）。
#   kid_rl 的 A/B：從零就加推力訓練，跌倒率沒有改善、反而外八，所以預設 0。
#   走穩之後想加強抗推：KID_PUSH=0.3 ... train.py --resume ...
PUSH_VEL = float(os.environ.get("KID_PUSH", 0.0))

# 控制延遲（ms）：policy 下的目標角要過多久才送到 PD（腿部馬達，見 delayed_motor.py）。
#   KID_DELAY_MS=20,40  每次 reset 每台在 20~40 ms 之間隨機抽一個（預設）
#   KID_DELAY_MS=30     固定 30 ms
#   KID_DELAY_MS=0      不延遲（2026-10-19 以前的訓練都是這樣）
# 解析度 = sim.dt（2.5 ms），會四捨五入成整數個物理步。可以在接續訓練時調整（不影響 .pt 相容性）。
# ⚠️ 實機延遲還沒量過（Sync Read / Write + 推論 + 馬達韌體）；20 ms 起跳是估計值，量到之後照實際值改。
_delay = [float(x) for x in os.environ.get("KID_DELAY_MS", "20,40").split(",")]
if len(_delay) == 1:
    _delay *= 2
if len(_delay) != 2 or not 0.0 <= _delay[0] <= _delay[1]:
    raise ValueError(f"KID_DELAY_MS 要寫成「最小,最大」或單一數字（ms），而且 0 ≤ 最小 ≤ 最大，收到 {os.environ.get('KID_DELAY_MS')!r}")
DELAY_MS = tuple(_delay)


def _env_range(name: str, default: str) -> tuple[float, float]:
    """讀「最小,最大」或單一數字的環境變數（單一數字 = 最小 = 最大）。"""
    v = [float(x) for x in os.environ.get(name, default).split(",")]
    v = v * 2 if len(v) == 1 else v
    if len(v) != 2 or not 0.0 <= v[0] <= v[1]:
        raise ValueError(f"{name} 要寫成「最小,最大」或單一數字，而且 0 ≤ 最小 ≤ 最大，收到 {os.environ.get(name)!r}")
    return tuple(v)


def _env_pos(name: str, default: float) -> float:
    """讀一個 ≥ 0 的數字（隨機化的 ± 範圍）。"""
    v = float(os.environ.get(name, default))
    if v < 0.0:
        raise ValueError(f"{name} 不能是負的，收到 {v}")
    return v


# ── sim2real 隨機化（2026-10-20，mdp/sim2real.py）。全部可以在接續訓練時調整，設成 0 = 關掉 ──────
# 只影響 actor 看到的觀測 / 實際送到馬達的目標角；critic 照樣看真值。數值都是估計，實機量到之後照實際改。
# 觀測延遲（ms）：IMU、關節角 / 速度晚多久才被 policy 看到。每次 reset 每台在範圍內抽一個，
#   不是 20 ms 整數倍時在相鄰兩步之間內插。實機 IMU 50 Hz（資料平均舊 10 ms）、關節 Sync Read 也要時間。
OBS_DELAY_MS = _env_range("KID_OBS_DELAY_MS", "0,20")
# IMU 安裝角誤差（度，±）：IMU 座標相對 base_link 繞 x / y / z 各歪多少。IMU 是相對模式，
#   歸零時沒站直重力方向就整個偏掉（2026-10-15 實機加速度計顯示約 7°，但姿態角只有 0.3~0.7°，還沒釐清）。
IMU_TILT_DEG = _env_pos("KID_IMU_TILT_DEG", 2.0)
# 陀螺儀零偏（rad/s，±）：實機靜止讀數約 ±0.06°/s，溫度 45 °C 會飄 → 0.03 rad/s（1.7°/s）留餘裕。
GYRO_BIAS = _env_pos("KID_GYRO_BIAS", 0.03)
# 關節零點偏移（度，±）：每顆腿部馬達「以為的角度」跟真實差多少（STAND_TICKS 量測誤差）。
#   1° ≈ 11 刻度。下指令和讀角度都錯同一個值（mdp/sim2real.OffsetJointPositionAction）。
JOINT_OFFSET_DEG = _env_pos("KID_JOINT_OFFSET_DEG", 1.0)
# 軀幹（WaistLink）重心偏移（cm，±，x / y / z 各自）：電池、線材的位置跟 CAD 不一樣。建環境時抽一次（每台不同）。
COM_CM = _env_pos("KID_COM_CM", 1.5)

# ── 推力的時間與站立（2026-10-21，mdp/push.py）。大小是上面的 KID_PUSH ─────────────────────
# 每台每隔幾秒被推一次（在範圍內隨機；每台各自計時）。
PUSH_INTERVAL_S = _env_range("KID_PUSH_INTERVAL", "5")
# 被推之後幾秒內暫停站立懲罰（stand_still / stand_feet_air / stand_joint_vel / stand_action / stand_action_asym），
#   讓 policy 可以用力抵抗、必要時跨一步，時間到再回到站姿。0 = 不暫停（被推也只能原地硬撐）。
PUSH_GRACE_S = _env_pos("KID_PUSH_GRACE_S", 1.0)
# 指令 = 0（站立模式）的機器人比例。專門練「站著被推」時可以加大，例如 KID_STAND_RATIO=0.5。
STAND_RATIO = _env_pos("KID_STAND_RATIO", 0.2)
# 原地踏步模式被抽到的權重（跟其他模式一起正規化，見 CommandsCfg）。0 = 不練原地踏步。
MARCH_PROB = _env_pos("KID_MARCH", 0.10)
if STAND_RATIO > 1.0:
    raise ValueError(f"KID_STAND_RATIO 要在 0~1 之間，收到 {STAND_RATIO}")

# 地形：flat = 純平地（預設）、mixed = 下面的 KID_TERRAINS_CFG（40% 平地 + 起伏 + 緩坡）。
#   可以在接續訓練時切換（不影響 .pt 相容性）：KID_TERRAIN=mixed ... train.py --resume ...
#   2026-10-19 預設從 mixed 改成 flat。6698 以前的 run 都是 mixed 訓練的（看 params/env.yaml 的 terrain_type）。
TERRAIN = os.environ.get("KID_TERRAIN", "flat")
if TERRAIN not in ("flat", "mixed"):
    raise ValueError(f"KID_TERRAIN 只能是 flat / mixed，收到 {TERRAIN!r}")

# =============================================================================
# 地形：小起伏 + 緩坡（盲走、不含樓梯）—— 只在 KID_TERRAIN=mixed 時使用
# =============================================================================
# 起伏 0.6~2.8 cm = G1 驗證配方的 1~5 cm × 腿長比 0.41。坡度無因次，不用縮放。
# 40% 純平地：unitree 的 G1 真機 policy 是純平地 + 強隨機化訓練出來的。
# 2026-10-13：平地 25% → 40%、起伏 45% → 30%。站立只在平地練（stand_flat_only），站立比例加到 20% 時
#   平地只有 25% 的話，平地上 80% 的機器人都在站 → 平地上幾乎練不到走路。40% 時平地上站 / 走各一半。
# ⚠️ vertical_scale 必須 ≤ noise_step，否則 hf_terrains 量化時會除以 0（kid_rl 踩過）。
KID_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(5.0, 5.0),            # 每一塊地形 5 m × 5 m
    border_width=20.0,          # 整片地形外圍 20 m 的平地（機器人走出去不會掉下去）
    num_rows=10,                # 10 × 20 = 200 塊地形
    num_cols=20,
    horizontal_scale=0.05,      # 高度圖的水平解析度 5 cm
    vertical_scale=0.001,       # 高度圖的垂直解析度 1 mm
    slope_threshold=0.75,       # 比這更陡的面轉 mesh 時改成垂直牆
    use_cache=False,            # 每次重新產生（改了參數不會讀到舊的快取）
    # curriculum 模式：每一欄固定一種地形（照比例：0~7 平地、8~13 起伏、14~16 上坡、17~19 下坡），
    # 難度沿著列遞增；機器人隨機分到各列（max_init_terrain_level = None）→ 難度分布跟 random 模式一樣是均勻的。
    # 2026-10-12 從 random 改過來：要知道「哪一格是平地」，站立才能只在平地練（見 motion_command.stand_flat_only）。
    curriculum=True,
    sub_terrains={              # proportion = 這種地形佔的比例
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.40),
        # 隨機起伏：每格高度在 noise_range 之間、以 noise_step 為單位亂數
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.30, noise_range=(0.006, 0.028), noise_step=0.002, border_width=0.25
        ),
        # 金字塔斜坡（中間高）/ 倒金字塔（中間低）：坡度 0~0.15（0~8.5°），中央 1.5 m 平台
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.15), platform_width=1.5, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.15), platform_width=1.5, border_width=0.25
        ),
    },
)


# =============================================================================
# Observations
# =============================================================================
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """actor：只放實機量得到的東西。宣告順序 = 串接順序 = contract.POLICY_OBS_TERMS。

        雜訊模擬感測器誤差（照 unitree G1；joint_vel 例外，見下）。
        """

        # IMU、關節的觀測都經過 s2r.DelayedObs：先加感測器偏差（IMU 安裝角 / 零偏、關節零點），再延遲 OBS_DELAY_MS，
        # 最後才加下面的雜訊。項目名稱和順序不變（contract 只管這兩個）。
        # 機身角速度（WaistLink 上的 IMU 陀螺儀），IMU 座標，rad/s；雜訊 ±0.2
        base_ang_vel = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "imu_ang_vel", "delay_ms": OBS_DELAY_MS, "asset_cfg": IMU},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        # 重力方向在 IMU 座標的投影（WaistLink 上的 IMU 姿態），站直時 ≈ (0, 0, −1)
        projected_gravity = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "imu_gravity", "delay_ms": OBS_DELAY_MS, "asset_cfg": IMU},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        # 速度指令 [前後(+前), 左右(+左), yaw(+左轉)]（實機來自搖桿 / 鍵盤），不加雜訊
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # 腿部關節角 − 站姿（_rel = 相對預設值），rad；雜訊 ±0.01（馬達編碼器很準）
        joint_pos = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "joint_pos", "delay_ms": OBS_DELAY_MS, "asset_cfg": LEGS},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        # ±0.3 rad/s，不照 G1 的 1.5：XM540 無載轉速只有約 3.4 rad/s，1.5 等於把大半量程變成亂數。
        # 真正的值要量實機 joint_vel 的雜訊之後再定（這個可以在接續訓練時改）。
        joint_vel = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "joint_vel", "delay_ms": OBS_DELAY_MS, "asset_cfg": LEGS},
            noise=Unoise(n_min=-0.3, n_max=0.3),
        )
        actions = ObsTerm(func=mdp.last_action)              # 上一步 policy 的輸出（12 維）
        gait_phase = ObsTerm(func=clock.gait_phase)          # 步態時鐘 [sin, cos]（mdp/gait_clock.py）
        standing_mode = ObsTerm(func=clock.standing_mode)    # 指令在死區內 = 1（站立模式）

        def __post_init__(self):
            self.enable_corruption = True          # 加雜訊
            self.concatenate_terms = True          # 串成一條向量
            # 每一項各自保留最近 5 步 → 48 × 5 = 240 維。
            # 讓 MLP 也能「看到過去」，從最近幾步的反應推斷摩擦、馬達增益誤差、被推等看不到的狀態。
            self.history_length = C.HISTORY_LENGTH

    @configclass
    class CriticCfg(ObsGroup):
        """critic：只在訓練時用（部署不匯出），所以可以多看模擬才有的 base_lin_vel，而且不加雜訊。"""

        # 共 51 維 = policy 的 48 維 + base_lin_vel 3 維。座標都是機身座標（+X 前、+Y 左、+Z 上）。
        # 機身線速度，m/s（3 維）。實機量不到（IMU 積分會漂）→ 只給 critic，讓它更準確判斷「有沒有照指令走」
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        # 機身角速度 = IMU 陀螺儀，rad/s（3 維）
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        # 重力方向在機身座標的投影 = IMU 姿態，站直時 ≈ (0, 0, −1)（3 維）
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        # 速度指令 [前後(+前), 左右(+左), yaw(+左轉)]，m/s、m/s、rad/s（3 維）
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # 12 個腿關節角 − 站姿，rad（12 維）
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS})
        # 12 個腿關節角速度，rad/s（12 維）
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": LEGS})
        # 上一步 policy 的原始輸出（還沒乘 ACTION_SCALE，12 維）
        actions = ObsTerm(func=mdp.last_action)
        # 步態時鐘 [sin, cos]：現在走到步態週期的哪個位置（2 維，mdp/gait_clock.py）
        gait_phase = ObsTerm(func=clock.gait_phase)
        # 站立模式：速度指令在死區內 = 1、要走路 = 0（1 維）
        standing_mode = ObsTerm(func=clock.standing_mode)

        def __post_init__(self):
            self.enable_corruption = False         # critic 看真值，不加雜訊
            self.concatenate_terms = True          # 不疊歷史：critic 本來就能看到真實速度

    # 群組名稱要跟 agents/rsl_rl_ppo_cfg.py 的 obs_groups 對上
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# =============================================================================
# Actions
# =============================================================================
@configclass
class ActionsCfg:
    # q_target = Q_STAND + 0.25 × a（use_default_offset=True → 以站姿為零點）
    # 手、頭、腰不在這裡 → 它們的 PD 目標一直是出生時的預設角（手臂側舉 ±ARM_ABDUCTION，其餘 0），不受 policy 控制
    # OffsetJointPositionActionCfg = JointPositionActionCfg + 關節零點偏移（mdp/sim2real.py；偏移 0 時完全一樣）
    joint_pos = s2r.OffsetJointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,        # 12 個腿關節（順序 = contract.LEG_JOINT_NAMES）
        scale=C.ACTION_SCALE,               # 0.25：policy 輸出 1.0 = 偏離站姿 0.25 rad
        use_default_offset=True,            # 加上預設關節角（= 站姿）當零點
        preserve_order=True,                # 照上面列的順序，不讓 Isaac Lab 重排
    )


# =============================================================================
# Commands
# =============================================================================
# 範圍 = G1 驗證 run × Froude 縮放（kid_rl 推導，同一台實體機器人）。
# 指令軸跟著 contract.FORWARD_AXIS：URDF 前方是 +X → 「前後」放在 lin_vel_x、「左右」放在 lin_vel_y（+左）。
_FWD, _LAT = (-0.3, 0.5), (-0.2, 0.2)
_LIN_X, _LIN_Y = (_LAT, _FWD) if C.FORWARD_AXIS == 1 else (_FWD, _LAT)


@configclass
class CommandsCfg:
    # 每台機器人每 10 秒抽一種動作模式（見 mdp/motion_command.py）。
    # 2026-10-09：原本三軸獨立抽樣 → 幾乎都是「斜走 + 轉彎」，model_2099 純後退 / 純平移跟不上。
    # 各模式的速度範圍跟上面的 _FWD / _LAT 一致；mixed 保留原本的抽樣，斜走之類的組合還是練得到。
    base_velocity = MotionModeVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),     # 每 10 秒換一次指令
        # 20% 的環境指令 = 0 → 練「站住」（跟模式無關）。2026-10-13：10% → 20%。
        #   model_6199 診斷：平地上「固定站姿」每步比 policy 多拿 1.3 分、也不會摔（reward 已經對了），
        #   但探索雜訊只剩 0.07~0.2，站姿改得很慢（腳掌中心 8 cm，目標 10 cm）→ 加倍站立的樣本數
        rel_standing_envs=STAND_RATIO,          # 預設 0.2；KID_STAND_RATIO 可以改
        # 站立只在平地練（2026-10-12）：model_5094 / 5300 在崎嶇地形上學成「兩腳互頂夾住」來站 → 內八、腳貼一起
        stand_flat_only=True,
        # 每個 episode 開頭先站 1~2 秒（指令 = 0、站立模式）再開始走（2026-10-20）：練「從靜止站姿起步」，
        #   實機也是站好之後才給走路指令。Play 一樣會先站 1~2 秒（鍵盤模式除外，指令完全由鍵盤決定）。
        start_stand_range_s=(1.0, 2.0),
        # march = 原地踏步（2026-10-22）：指令 0 但時鐘照跑，練「不移動、兩腳輪流抬起還能平衡」。
        #   比例會自動正規化：加上 march 0.10 之後，其他模式各縮成原本的 1/1.1。
        mode_probs={"forward": 0.25, "backward": 0.15, "lateral": 0.15, "turn": 0.15, "spin": 0.10, "mixed": 0.20,
                    "march": MARCH_PROB},
        forward_range=(0.1, _FWD[1]),            # 純前進 0.1 ~ 0.5 m/s
        backward_range=(_FWD[0], -0.1),          # 純後退 0.1 ~ 0.3 m/s
        lateral_range=(0.08, _LAT[1]),           # 純平移 0.08 ~ 0.2 m/s（左右各半）
        # heading 模式關掉：
        #   1. Isaac Lab 的 heading 用「+X 為前方」計算（舊 kid2026.usd 前方是 +Y 時方向是錯的；URDF 已是 +X，但沒有要用）
        #   2. 關掉後 ω 直接從 ±1.0 均勻抽樣 → 轉向的訓練資料多很多
        #      （kid_rl 開著 heading 模式時，|ω| > 0.3 只佔 17% 的時間）
        heading_command=False,
        rel_heading_envs=0.0,
        debug_vis=True,                          # GUI 裡畫指令箭頭（綠）跟實際速度箭頭（藍）
        # mixed 模式用的三軸範圍
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=_LIN_X, lin_vel_y=_LIN_Y, ang_vel_z=(-1.0, 1.0)),
    )


# =============================================================================
# Rewards
# =============================================================================
# 權重照 unitree G1 flat 的驗證值；有物理單位的項（std、抬腳高度、加速度）才按 KID 尺寸縮放。
# 推導細節見 kid_rl/deploy_env_cfg.py 的註解（同一台實體機器人）。
@configclass
class RewardsCfg:
    # ── 任務：速度追蹤 ────────────────────────────────────────────────────
    # std 是「速度尺度」(m/s)，不是無因次權重。0.316 讓「站著不動」拿到的分數跟 G1 一樣（約 0.55），
    # 走路才有足夠的梯度。std 太大 → 站著不動就能拿高分 → policy 學會不走（kid_rl 實測過）。
    # 2026-10-09：0.316 → 0.2。model_3098 後退 0.2 只做到 0.11、平移 0.15 只做到 0.055，平移 / 原地轉還往前飄
    # 0.045 m/s。0.316 時平移 0.15 完全不動還有 0.80 分；0.2 時剩 0.57 → 小速度指令也值得追。
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.2}
    )
    # yaw 角速度追蹤，std 單位 rad/s。model_3098 原地轉 0.6 實際 0.56~0.59，夠準所以沒調
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.15)                       # 每活一步給 0.15
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)   # 抵銷「早點摔死比較不痛」

    # ── 步態時鐘：沒有這幾項，觀測裡的時鐘就沒有意義 ─────────────────────
    # 照時鐘交替著地：每隻腳「實際著地」=「時鐘說該著地」得 1 分（unitree 的 contact）
    gait_contact = RewTerm(func=clock.feet_contact_schedule, weight=0.18, params={"sensor_cfg": FEET_CONTACT})
    # 擺動腳抬高 target_height（現在 3 cm，演變見下）。值是 (Δh)²、單位 m²。
    # 原本 3.3 cm / −117.6（= G1 的 8 cm、−20 按腿長比縮放）：model_700 平地 0.3 m/s 只抬到 2.3 cm，
    # 離目標差 1 cm 每步只扣 0.012 → 訊號太弱。改成 5 cm / −200：抬 2.3 cm 時每隻擺動腳每步扣 0.146。
    # mask="clock"：時鐘說該擺動就檢查，腳不抬也扣滿 0.05²×200 = 0.5。用 "contact"（只罰離地的腳）時
    # 「永遠不抬」反而最省 → 2026-10-07 從頭訓練學成兩腳一直著地、在地上蹭（見 feet_swing_height_rel）。
    # 2026-10-11：5 cm → 4 cm（使用者覺得抬太高；model_3098 平移 / 原地轉 / 後退腳底最高約 5 cm）。
    #   權重不變：腳不抬每步扣 0.04²×200 = 0.32，仍大於 gait_contact 的 0.18 → 不會退回「在地上蹭」。
    # 之後又改成 3 cm（下面的 target_height=0.03）：腳不抬每步扣 0.03²×200 = 0.18，只剩「等於」gait_contact 的 0.18，
    #   上一行的安全餘裕已經沒有了 → 要是看到雙腳支撐比例又往上爬、腳在地上蹭，先回頭看這裡。
    # 2026-10-14：改為相位式抬腳曲線（支撐期 0；擺動初/末 0，中段達 3 cm）。
    # 不另新增第二個 gait_swing_height：與舊版重複計分會讓抬腳高度的權重加倍。
    # 若需 A/B 對照：把 func 換回 clock.feet_swing_height_rel、params 換回原本含 mask="clock" 的版本。
    # 保留 -200 起始權重，但相位曲線的平均目標小於固定 3 cm：需用接觸率與拖腳量測確認有無作弊。
    gait_swing_height = RewTerm(
        func=clock.feet_swing_height_curve_rel,
        weight=-200.0,
        params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET, "target_height": 0.03},
    )
    # 雙腳橫向距離（腳掌 link 原點）[0.093, 0.25] m、帶正負號 → 交叉會被抓到。完全交叉每步損失 0.25
    # 下限 0.093 = 站姿（contract.STANCE_ROLL）的 link 原點距離 → 比站姿窄就開始扣。
    # 2026-10-19：0.08 → 0.093（從頭訓練）。0.08 時腳掌內側只剩 1.7 cm 也不扣，跟下面「間隙 ≥ 3 cm」的要求不一致。
    feet_distance = RewTerm(
        func=clock.feet_distance_signed, weight=0.5, params={"asset_cfg": FEET, "min_dist": 0.093}
    )
    # 腳掌邊緣間隙 < min_gap 就罰（前後有重疊時才算，站立、走路都管）。值 = (min_gap − 間隙) / min_gap。
    # 站姿量起來（Isaac FK，腳掌外框寬 70 mm）：
    #     STANCE_ROLL   腳掌中心距離   邊緣間隙
    #       0.0000         9.60 cm      26.0 mm
    #       0.0085        10.00 cm      30.0 mm   ← 現在的站姿
    #       0.0300        11.01 cm      40.1 mm
    # 2026-10-11 加的時候是 1.5 cm / −1.0：model_4096 站立時兩腳邊緣只剩 1 mm。
    # 2026-10-19（從頭訓練）：1.5 cm / −1.0 → 3 cm / −3.0。model_6698 站立時腳掌中心 7.7 cm、間隙 3 mm，
    #   當時每步只扣 0.8 → policy 寧可被扣也要收窄。要求間隙 ≥ 3 cm = 不能比站姿更窄。
    #   現在：間隙 3 mm 每步扣 2.7、2 cm 扣 1.0、2.7 cm 扣 0.3、≥ 3 cm 不扣。
    #   站姿剛好在門檻上 → 探索雜訊會讓 policy 寧可站得比站姿稍微寬一點（使用者要的就是 ≥ 3 cm）。
    feet_edge_gap = RewTerm(func=foot.FeetEdgeGap, weight=-3.0, params={"asset_cfg": FEET, "min_gap": 0.03})
    # 機身高度（相對支撐腳）。目標值建環境時自動量 → 防止蹲著走
    base_height = RewTerm(
        func=clock.BaseHeightOverStanceFoot, weight=0.3, params={"asset_cfg": FEET, "target_height": None}
    )
    # 只罰蹲太低（2026-10-09）：上面那項會飽和，model_3098 後退時低 120 mm、平移 / 原地轉低 80 mm。
    # 低於站姿 2 cm 以內不罰；低 4.5 cm 扣 0.125、8 cm 扣 0.72、12 cm 扣 2.0
    base_height_low = RewTerm(
        func=posture.BaseHeightLow, weight=-200.0, params={"asset_cfg": FEET, "target_height": None, "tolerance": 0.02}
    )
    # 零指令時把關節拉回站姿（走路時不作用）
    # 2026-10-12：−0.5 → −1.0。model_4595 站立時髖 yaw 內轉 4~9°（內八）、髖 roll 偏 3~5°，−0.5 每步只扣約 0.2
    stand_still = RewTerm(func=clock.stand_still, weight=-1.0, params={"asset_cfg": LEGS})
    # 零指令時腳離地就罰（2026-10-09）：model_3098 站立時兩腳輪流抬 6~9 mm 原地踏步，上面那項抓不到
    stand_feet_air = RewTerm(func=clock.stand_feet_air, weight=-1.0, params={"sensor_cfg": FEET_CONTACT})
    # 零指令時關節還在動就罰（2026-10-12）：model_4595 站立時關節速度 RMS 1.1 rad/s（16.5 Hz 抖動），
    # 腳被抖得往內滑到貼在一起。12 個關節都抖 1.1 rad/s → Σqd² ≈ 14.5 → 每步扣 0.73；站穩（< 0.1 rad/s）≈ 0
    stand_joint_vel = RewTerm(func=clock.stand_joint_vel_l2, weight=-0.05, params={"asset_cfg": LEGS})
    # 零指令時 policy 的目標角偏離站姿就罰（2026-10-12）：model_5094 站立時髖 roll 目標 −22°、髖 yaw −5~−11°，
    # 靠兩腳互相碰撞撐住（實際只偏 2°、髖馬達滿出力）→ 內八、夾腿。上面兩項看實際角度和速度，抓不到。
    # 動作 = 偏離 / 0.25 rad：現在的夾法 Σa² ≈ 5.5 → 每步扣 2.75（當初權重 −0.1 時是 0.55）；
    # 12 軸目標角都在站姿 ±3°（a ≈ ±0.2、Σa² ≈ 0.5）只扣約 0.25
    # 2026-10-12：−0.1 → −0.5。從 5400 接續 150 次，站立時每步只從 −0.49 降到 −0.36，右腳仍內八 −11°
    stand_action = RewTerm(func=clock.stand_action_l2, weight=-0.5)
    # 零指令時左右腳的目標角要一樣（2026-10-12）：鏡射擴增在站立時無效（相位凍結在 0.025，鏡射後的 0.525 不會出現），
    # model_5500 站立時左腳尖 −0.5°、右腳尖 −11° → 只剩右腳內八。罰左右動作差²
    stand_action_asym = RewTerm(func=clock.stand_action_asym_l2, weight=-0.5)

    # ── 腳掌姿態：像人一樣「腳跟著地 → 前腳掌壓下 → 腳尖推離」、左右不歪（見 mdp/foot_orientation.py）──
    # 腳掌 roll²，整個週期都罰。roll 0.2 rad（11°）兩隻腳 → 每步扣 0.4
    # （model_300 實測支撐期 roll 平均 < 1°、最大 6.7° → 這項有效，保留）
    feet_roll = RewTerm(func=foot.FeetRollL2, weight=-5.0, params={"asset_cfg": FEET})
    # 腳掌 pitch 追步態相位的參考曲線（foot.PITCH_REF_KNOTS）。每步每隻腳最多 1 分。
    # 取代第一版的 heel_strike / feet_flat_stance（被「一直點地」鑽漏洞，見 foot_orientation.py 開頭）
    foot_pitch_ref = RewTerm(
        func=foot.FootPitchReference,
        weight=0.5,
        params={"asset_cfg": FEET, "knots": foot.PITCH_REF_KNOTS, "sigma": 0.1, "full_speed": 0.3},
    )
    # 離地不到 0.1 s 又著地（點地 / 碎步）每次扣 1。model_300 每隻腳每秒多點地約 8 次
    feet_touchdown_chatter = RewTerm(
        func=foot.feet_touchdown_chatter,
        weight=-1.0,
        params={"sensor_cfg": FEET_CONTACT, "min_air_time": 0.1, "ignore_air_time": 0.03},
    )
    # 兩腳同時騰空（小跳步）。model_300 有 10% 的時間兩腳騰空
    feet_both_air = RewTerm(func=foot.feet_both_air, weight=-0.5, params={"sensor_cfg": FEET_CONTACT})

    # ── 懲罰 ──────────────────────────────────────────────────────────────
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)            # 上下彈跳
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)         # 前後左右晃
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)   # 軀幹傾斜
    # 只罰後仰（2026-10-09）：model_2099 走路時機身平均後仰 7.3°，上面那項每步只扣 0.016。
    # max_back −0.03：前傾 1.7° 以內也罰一點 → 停在直立或稍微前傾。後仰 7.3° 時每步扣 0.5
    base_pitch_backward = RewTerm(func=posture.base_pitch_backward_l2, weight=-20.0, params={"max_back": -0.03})
    # 動作抖動。2026-10-12：−0.005 → −0.02。model_4096 站立時 25 Hz（= policy 頻率的一半，每一步正負翻轉）、
    # model_4595 16.5 Hz；−0.005 時每步只扣約 0.003，等於沒罰。走路的正常動作變化約扣 0.05
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    # 關節加速度² ∝ 1/長度² → G1 的 −1e−7 × 腿長比² = −1.7e−8
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.7e-8, params={"asset_cfg": LEGS})
    # 力矩只罰髖和膝。腳踝要靠高頻小力矩維持平衡，罰它等於叫它放棄平衡
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=-2.0e-6, params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_KNEE)}
    )
    # 關節極限只罰腳踝（G1 的做法；罰膝髖會懲罰下坡需要的深屈膝）
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLES)}
    )
    # 著地的腳還在移動 = 打滑。模擬裡只是扣分，真機上打滑會直接摔
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET},
    )
    # 髖 yaw（轉腳尖 = 外八）與髖 roll（張腿）分開記錄。yaw 是 G1 的 −0.1。
    # roll 從 −0.1 加到 −0.5：model_700 擺動期髖 roll 外張到 +0.25 rad（當時站姿 roll 是 7° = 0.12 rad，現在是 0.0085），
    # 支撐期內收到 −0.04 → 每步大約偏離 0.29 rad，−0.1 只扣 0.029，管不住「腳往外甩」。
    joint_deviation_hip_yaw = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_YAW)}
    )
    joint_deviation_hip_roll = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.5, params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_ROLL)}
    )
    # 腳離地時再額外罰髖 roll（側移指令時不罰）。上面那項整個週期都罰、不能太重（支撐腳要靠 roll 移重心）；
    # 這項只管擺動腳 → 抬腳時腿保持站姿的 roll，不往外甩。model_700 擺動期偏離約 0.06~0.12 rad。
    swing_hip_roll = RewTerm(
        func=clock.swing_joint_deviation,
        weight=-1.0,
        params={
            "sensor_cfg": FEET_CONTACT,
            "asset_cfg": SceneEntityCfg("robot", joint_names=HIP_ROLL, preserve_order=True),
        },
    )


# =============================================================================
# Events（隨機化與重置）
# =============================================================================
@configclass
class EventCfg:
    # ── startup：建環境時做一次，每台機器人不一樣 ──────────────────────────
    # 摩擦係數無因次 → 直接用 unitree 的範圍（Isaac Lab 預設 0.8~0.8 等於沒隨機化）
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),   # 機器人所有 link（含腳底）
            "static_friction_range": (0.1, 1.25),                      # 靜摩擦：0.1 ≈ 冰面、1.25 ≈ 橡膠
            "dynamic_friction_range": (0.1, 1.25),                     # 動摩擦
            "restitution_range": (0.0, 0.0),                           # 恢復係數 0 = 碰撞不反彈
            "num_buckets": 64,                                         # PhysX 材質數量有限 → 先做 64 種，再分給各台
        },
    )
    # 軀幹（WaistLink）加質量 0 ~ +0.5 kg：URDF 缺 NX 模組/載板、電池、U2D2 的重量，暫定值，
    #   秤重修正 URDF 後再縮小。
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),
            "mass_distribution_params": (0.0, 0.5),                               # kg
            "operation": "add",                                                   # 加在原本的質量上
        },
    )
    # 軀幹重心偏移 ±COM_CM（x / y / z 各自，套在 WaistLink、WaistLink 座標）。None = 關掉（KID_COM_CM=0）
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),
            "com_range": {k: (-COM_CM / 100.0, COM_CM / 100.0) for k in ("x", "y", "z")},
        },
    ) if COM_CM > 0.0 else None
    # 馬達增益：剛度 ×0.8~1.2、阻尼 ×0.5~1.5。致動器參數是估計值 → 讓 policy 對一個範圍都有效。
    #
    #    2026-10-06：阻尼上限從 3.5（Siekmann RSS 2021 / kid_rl）降到 1.5。
    #    DCMotorCfg 是「顯式」PD：每個物理步（當時 dt = 0.005 s，現在 0.0025）用 Python 算一次力矩
    #    （actuator_pd.py:193 computed_effort = K·誤差 + D·速度誤差）。
    #    顯式阻尼的數值穩定條件約是 D·dt/J < 2，而 KID 的關節慣量很小（J ≈ armature 0.01 + 連桿）：
    #        阻尼倍率   D      D·dt/J(J=0.01)   1 自由度模擬：最後 1 秒的 |qd|
    #          ×1.0    1.90       0.95            0.0000
    #          ×2.0    3.80       1.90            0.0004
    #          ×2.2    4.18       2.09            2.0011   ← 開始不穩定
    #          ×3.5    6.65       3.33            2.0267
    #    不穩定時被 DCMotor 的力矩上限夾住，不會爆掉，而是持續約 2 rad/s 的抖動 ——
    #    check_env.py --random 實測零動作站立時腿關節一直維持 1.9~2.3 rad/s，跟這個吻合。
    #    （模擬腳本：1 自由度、K=25、DCMotor 夾取、半隱式 Euler）
    #    上限 1.5 → D·dt/J ≤ 1.43（當時 D = 1.9），留 30% 餘裕。要更大的範圍就得把 sim.dt 調小（訓練變慢）。
    #    2026-10-08：K/D 照實機 XM540（P = 800）改成 52.6 / 3.36（見 robot_cfg.py）。
    #    D = 3.36 在 dt = 0.005 時 D·dt/J = 1.68，×1.5 = 2.52 會抖 → sim.dt 改 0.0025（__post_init__）。
    #    1 自由度模擬（J = 0.01、K ×0.8~1.2、D ×0.5~1.5、DCMotor 夾取）：dt = 0.0025 全部收斂（×1.5 時 D·dt/J = 1.26）。
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": LEGS,
            "stiffness_distribution_params": (0.8, 1.2),    # K × 0.8 ~ 1.2
            "damping_distribution_params": (0.5, 1.5),      # D × 0.5 ~ 1.5
            "operation": "scale",                           # 乘在 robot_cfg.py 的名義值上
            "distribution": "uniform",
        },
    )

    # ── reset：每次 episode 開始 ──────────────────────────────────────────
    # 出生位置在格子中心 ±0.3 m、朝向隨機，速度 0
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    # 關節在站姿附近 ±0.03 rad（Isaac Lab 預設是站姿 ×0.5~1.5，對膝蓋太誇張）
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.03, 0.03), "velocity_range": (0.0, 0.0)},
    )

    # 感測器偏差：IMU 安裝角、陀螺儀零偏、關節零點偏移（mdp/sim2real.py），每個 episode 重抽
    sensor_offsets = EventTerm(
        func=s2r.randomize_sensor_offsets,
        mode="reset",
        params={"imu_tilt_deg": IMU_TILT_DEG, "gyro_bias": GYRO_BIAS, "joint_offset_deg": JOINT_OFFSET_DEG},
    )

    # ── interval：每 KID_PUSH_INTERVAL 秒推一次（大小由 KID_PUSH 決定，預設 0 = 不推）──────
    push_robot = EventTerm(
        func=push.push_and_mark,
        mode="interval",
        interval_range_s=PUSH_INTERVAL_S,
        # 「推」= 機身水平速度「加上」這個範圍內的亂數（世界座標 x、y；Isaac Lab 的 push_by_setting_velocity）。
        # grace_s：被推之後這麼久內不算站立懲罰（mdp/push.py、gait_clock.recently_pushed）
        params={"velocity_range": {"x": (-PUSH_VEL, PUSH_VEL), "y": (-PUSH_VEL, PUSH_VEL)}, "grace_s": PUSH_GRACE_S},
    )


# =============================================================================
# Terminations
# =============================================================================
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)       # 20 秒到了（不算失敗）
    # 髖以上任何 link 碰地 = 摔倒（理由見 robot_cfg.UPPER_BODY_BODIES）
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=UPPER_BODY_BODIES), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})   # 傾斜 > 46°


@configclass
class CurriculumCfg:
    """不用課程。難度要調整就在接續訓練時改設定（例如 KID_PUSH）。

    不用「依步數自動變難」的課程，因為 Isaac Lab 的步數計數器（common_step_counter）
    在每次 --resume 都會歸零 → 課程會從頭再爬一次（kid_rl 註解記錄過）。
    """


# =============================================================================
# 環境
# =============================================================================
@configclass
class KIDEnvCfg(LocomotionVelocityRoughEnvCfg):
    """KID2026 訓練環境。繼承 Isaac Lab 的 locomotion 模板，把上面的觀測、動作、指令、獎勵、事件、結束條件、課程全部換成 KID 自己的（場景只換機器人和地形，在 __post_init__ 裡）。"""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # 這次訓練用的 contract。train.py 會把整個 env cfg 存成 logs/.../params/env.yaml，
    # 這一欄就跟著被記下來 → 接續訓練前用 tools/check_resume.py 比對新舊兩份。
    kid_contract: dict = C.as_dict()

    def __post_init__(self):
        # 父類別設定：episode 20 秒、感測器更新週期（sim.dt / decimation 下面覆寫）
        super().__post_init__()

        # ── 物理步長：0.005 → 0.0025（decimation 4 → 8，policy 仍是 50 Hz）──────
        # 顯式 PD 的阻尼 D = 3.36（XM540 反電動勢）在 dt = 0.005 時，阻尼隨機化上限 ×1.5 會數值不穩定。
        self.sim.dt = 0.0025
        self.decimation = 8
        self.sim.render_interval = self.decimation                 # 每個 policy step 畫一次
        self.scene.contact_forces.update_period = self.sim.dt      # 接觸感測器每個物理步都更新（父類別用舊 dt 設過）

        # ── 場景 ──────────────────────────────────────────────────────
        # .copy()：下面會改腿部馬達的延遲，不複製的話會改到全域的 KID_CFG
        self.scene.robot = KID_CFG.copy()                   # robot_cfg.py
        # IMU 掛在軀幹 WaistLink（實機 IMU 裝在這裡），每個物理步更新
        self.scene.imu = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Robot/WaistLink",
            offset=ImuCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
            update_period=0.0,          # 0 = 每次 scene.update 都更新（= 每個物理步）
        )
        # 控制延遲：ms → 物理步（上面已經把 sim.dt 設好）
        legs = self.scene.robot.actuators["legs"]
        legs.min_delay, legs.max_delay = (int(round(ms / 1000.0 / self.sim.dt)) for ms in DELAY_MS)
        print(f"[KIDEnvCfg] 控制延遲 = {legs.min_delay * self.sim.dt * 1000:.1f} ~ "
              f"{legs.max_delay * self.sim.dt * 1000:.1f} ms（{legs.min_delay} ~ {legs.max_delay} 個物理步；KID_DELAY_MS）")
        print(f"[KIDEnvCfg] sim2real：觀測延遲 {OBS_DELAY_MS[0]:g}~{OBS_DELAY_MS[1]:g} ms（KID_OBS_DELAY_MS）、"
              f"IMU 安裝角 ±{IMU_TILT_DEG:g}°（KID_IMU_TILT_DEG）、陀螺儀零偏 ±{GYRO_BIAS:g} rad/s（KID_GYRO_BIAS）、"
              f"關節零點 ±{JOINT_OFFSET_DEG:g}°（KID_JOINT_OFFSET_DEG）、重心 ±{COM_CM:g} cm（KID_COM_CM）")
        print(f"[KIDEnvCfg] 推力 ±{PUSH_VEL:g} m/s（KID_PUSH）、每 {PUSH_INTERVAL_S[0]:g}~{PUSH_INTERVAL_S[1]:g} s"
              f"（KID_PUSH_INTERVAL）、被推後 {PUSH_GRACE_S:g} s 不算站立懲罰（KID_PUSH_GRACE_S）、"
              f"站立比例 {STAND_RATIO:g}（KID_STAND_RATIO）")
        if TERRAIN == "flat":
            # 純平地：一整片地面，機器人照 env_spacing 排成方陣。站立在哪裡都可以練（stand_flat_only 自動全部當平地）
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
        else:
            self.scene.terrain.terrain_type = "generator"        # 用上面的 KID_TERRAINS_CFG 產生地形
            # .copy()：Play 會改 num_rows/num_cols，不複製的話會改到全域的 KID_TERRAINS_CFG
            self.scene.terrain.terrain_generator = KID_TERRAINS_CFG.copy()
        # 不從最簡單的列開始爬（沒有地形難度課程）：機器人隨機分到各列。
        # 地形本身是 curriculum 排法（每一欄一種地形），那只是為了知道哪一欄是平地，見 KID_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None
        print(f"[KIDEnvCfg] 地形 = {TERRAIN}（KID_TERRAIN；flat = 純平地、mixed = 平地 + 起伏 + 緩坡）")
        self.scene.height_scanner = None                    # 盲走：沒有地形掃描
        self.scene.env_spacing = 2.0                        # 平地模式下每台機器人間隔 2 m

        # ── 檢查：設定跟 contract 一致（不一致就不要開始訓練）────────────
        _check_contract(self)


def _check_contract(cfg: "KIDEnvCfg") -> None:
    """檢查 env 設定跟 contract.py 一致：policy 頻率、觀測順序、歷史長度、動作縮放與關節順序。

    這些不一致都不會讓程式報錯，只會讓 policy 在實機上默默做錯事 → 建環境時就擋下來。
    """
    errors = []
    dt = cfg.sim.dt * cfg.decimation                                  # policy 每一步的秒數
    if abs(dt - C.POLICY_DT) > 1e-9:
        errors.append(f"policy dt = {dt}，contract 是 {C.POLICY_DT}")
    for group, terms in (("policy", C.POLICY_OBS_TERMS), ("critic", C.CRITIC_OBS_TERMS)):
        # configclass 的欄位照宣告順序存在 __dict__ 裡 → 取出 ObsTerm 的名字就是串接順序
        names = [k for k, v in getattr(cfg.observations, group).__dict__.items() if isinstance(v, ObsTerm)]
        if names != [n for n, _ in terms]:
            errors.append(f"{group} 觀測順序 {names} ≠ contract {[n for n, _ in terms]}")
    if cfg.observations.policy.history_length != C.HISTORY_LENGTH:
        errors.append(f"history_length = {cfg.observations.policy.history_length}，contract 是 {C.HISTORY_LENGTH}")
    if cfg.actions.joint_pos.scale != C.ACTION_SCALE or list(cfg.actions.joint_pos.joint_names) != C.LEG_JOINT_NAMES:
        errors.append("動作的 scale 或關節順序跟 contract 不一致")
    if errors:
        raise RuntimeError("[KIDEnvCfg] 設定跟 contract.py 不一致：\n  " + "\n  ".join(errors))


@configclass
class KIDEnvCfg_PLAY(KIDEnvCfg):
    """看訓練結果用。指令用環境變數固定，一次只測一種動作：

        PLAY_SPEED=0.3              前進 0.3 m/s（預設）
        PLAY_SPEED=0 PLAY_SIDE=0.2  向左平移 0.2 m/s
        PLAY_SPEED=0 PLAY_YAW=0.5   原地左轉 0.5 rad/s
        PLAY_SPEED=0                站立模式
        PLAY_MARCH=1                原地踏步（速度指令 0、時鐘照跑；PLAY_SPEED 等一律當 0）
        PLAY_PUSH=0.3               每 5 秒推一次 ±0.3 m/s（評估抗推）
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16                            # 預設 16 台（--num_envs 可以覆寫）
        self.scene.env_spacing = 1.5
        self.episode_length_s = 40.0                        # 看結果時一次跑久一點
        if self.scene.terrain.terrain_generator is not None:    # mixed 地形才有
            self.scene.terrain.terrain_generator.num_rows = 5   # 地形縮小成 5 × 5 塊，載入比較快
            self.scene.terrain.terrain_generator.num_cols = 5
        self.observations.policy.enable_corruption = False  # 看結果時不加觀測雜訊

        v = float(os.environ.get("PLAY_SPEED", 0.3))
        s = float(os.environ.get("PLAY_SIDE", 0.0))     # +：往左
        w = float(os.environ.get("PLAY_YAW", 0.0))      # +：往左轉
        # 把三軸範圍都設成單一值 (v, v) → 抽樣永遠抽到同一個指令
        r = self.commands.base_velocity.ranges
        if C.FORWARD_AXIS == 1:
            # 前方 = +Y 的機器人（舊 kid2026.usd）：左方 = −X → 往左 s m/s = lin_vel_x 為 −s
            r.lin_vel_x, r.lin_vel_y = (-s, -s), (v, v)
        else:
            r.lin_vel_x, r.lin_vel_y = (v, v), (s, s)
        r.ang_vel_z = (w, w)
        self.commands.base_velocity.rel_standing_envs = 0.0      # 不隨機插入站立（PLAY_SPEED=0 才站立）
        self.commands.base_velocity.mode_probs = {"mixed": 1.0}   # 用上面固定的指令，不抽模式
        if os.environ.get("PLAY_MARCH", "0") not in ("", "0"):
            self.commands.base_velocity.mode_probs = {"march": 1.0}   # 全部原地踏步（指令 0）
            print("[PLAY_MARCH] 原地踏步：速度指令 0、步態時鐘照跑（開頭仍先站 1~2 秒）")

        push = float(os.environ.get("PLAY_PUSH", 0.0))
        self.events.push_robot.params["velocity_range"] = {"x": (-push, push), "y": (-push, push)}
        if push > 0.0:
            lo, hi = self.events.push_robot.interval_range_s
            print(f"[PLAY_PUSH] 每 {lo:g}~{hi:g} 秒推一次，±{push} m/s（間隔用 KID_PUSH_INTERVAL 改）")