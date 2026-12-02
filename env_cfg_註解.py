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

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from . import contract as C
from .mdp import foot_orientation as foot
from .mdp import gait_clock as clock
from .mdp import hand_hold as hold
from .mdp import posture
from .mdp import push
from .mdp import sim2real as s2r
from .mdp.motion_command import MotionModeVelocityCommandCfg
from .robot_cfg import FEET_BODY_NAMES, KID_CFG, LEG_JOINT_NAMES, TORSO_BODY_NAME, UPPER_BODY_BODIES

# 從場景裡名為 robot 的機器人選出腿部關節，並讓取出的順序跟 LEG_JOINT_NAMES 一致，obs/action 的關節順序就由這份 list 決定。
# Selects the leg joints of the robot asset in the scene and keeps them in the same order as LEG_JOINT_NAMES, 
# so this list defines the joint order of the observations and actions.
LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES, preserve_order=True)
FEET = SceneEntityCfg("robot", body_names=FEET_BODY_NAMES, preserve_order=True)
FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=FEET_BODY_NAMES, preserve_order=True)
# 指向場景裡名為 imu 的 IMU 感測器，使用它的完整輸出（角速度、投影重力等）
# Refers to the IMU sensor named imu in the scene and uses its full output (angular velocity, projected gravity, etc.).
IMU = SceneEntityCfg("imu")

# 左右髖部 yaw 關節的名稱清單，之後用來選取這兩個關節
# A list of the left and right hip yaw joint names, used later to select these two joints
HIP_YAW = ["Lhip_jointJoint", "Rhip_jointJoint"]
HIP_ROLL = ["LassJoint", "RassJoint"]
ANKLES = ["LankleJoint", "RankleJoint", "Lsoles_of_feetJoint", "Rsoles_of_feetJoint"]
HIP_KNEE = HIP_YAW + HIP_ROLL + ["LthightJoint", "RthightJoint", "LcalvesJoint", "RcalvesJoint"]

# 從環境變數 KID_PUSH 讀取外力推擾的速度大小，未設定時預設為 0
# Reads the push-disturbance velocity magnitude from the KID_PUSH environment variable, defaulting to 0 if unset
PUSH_VEL = float(os.environ.get("KID_PUSH", 0.0))

# 從環境變數 KID_DELAY_MS 讀取延遲範圍（ms），可寫成「最小,最大」或單一固定值，預設 20–40 ms，格式不對就報錯
# Reads the latency range (ms) from the KID_DELAY_MS environment variable, 
# as either “min,max” or a single fixed value; defaults to 20–40 ms and raises an error if the format is invalid.
_delay = [float(x) for x in os.environ.get("KID_DELAY_MS", "20,40").split(",")]
if len(_delay) == 1:
    _delay *= 2
if len(_delay) != 2 or not 0.0 <= _delay[0] <= _delay[1]:
    raise ValueError(f"KID_DELAY_MS 要寫成「最小,最大」或單一數字（ms），而且 0 ≤ 最小 ≤ 最大，收到 {os.environ.get('KID_DELAY_MS')!r}")
DELAY_MS = tuple(_delay)

# 通用函式，從指定的環境變數讀取「最小,最大」範圍（或單一固定值），驗證格式後回傳 tuple
# A reusable helper that reads a “min,max” range (or a single fixed value) from the given environment variable,
# validates it, and returns it as a tuple.
def _env_range(name: str, default: str) -> tuple[float, float]:
    v = [float(x) for x in os.environ.get(name, default).split(",")]
    v = v * 2 if len(v) == 1 else v
    if len(v) != 2 or not 0.0 <= v[0] <= v[1]:
        raise ValueError(f"{name} 要寫成「最小,最大」或單一數字，而且 0 ≤ 最小 ≤ 最大，收到 {os.environ.get(name)!r}")
    return tuple(v)

# 從指定的環境變數讀取一個非負浮點數，未設定時用預設值，負數則報錯。
# Reads a non-negative float from the given environment variable, falling back to the default if unset,
# and raises an error if the value is negative
def _env_pos(name: str, default: float) -> float:
    v = float(os.environ.get(name, default))
    if v < 0.0:
        raise ValueError(f"{name} 不能是負的，收到 {v}")
    return v

# 從環境變數 KID_OBS_DELAY_MS 讀取觀測延遲範圍（ms），預設 0–20 ms，用來模擬實機感測器的延遲
# Reads the observation latency range (ms) from the KID_OBS_DELAY_MS environment variable, defaulting to 0–20 ms, 
# to simulate real-world sensor latency.
OBS_DELAY_MS = _env_range("KID_OBS_DELAY_MS", "0,20")
# 從環境變數 KID_IMU_TILT_DEG 讀取 IMU 安裝傾斜的最大角度（度），預設 2°，用來模擬實機 IMU 的安裝誤差
# Reads the maximum IMU mounting tilt (degrees) from the KID_IMU_TILT_DEG environment variable, defaulting to 2°, 
# to simulate IMU mounting misalignment on the real robot.
IMU_TILT_DEG = _env_pos("KID_IMU_TILT_DEG", 2.0)
# 從環境變數 KID_GYRO_BIAS 讀取陀螺儀偏差的最大值（預設 0.03，推測單位 rad/s），用來模擬實機陀螺儀的零點偏移
# EN: Reads the maximum gyroscope bias from the KID_GYRO_BIAS environment variable (default 0.03, likely in rad/s) 
# to simulate the real gyro’s zero-offset drift
GYRO_BIAS = _env_pos("KID_GYRO_BIAS", 0.03)
# 從環境變數 KID_JOINT_OFFSET_DEG 讀取關節零點偏移的最大角度（度），預設 1°，用來模擬實機馬達的校正誤差
# Reads the maximum joint zero-offset (degrees) from the KID_JOINT_OFFSET_DEG environment variable, defaulting to 1°, 
# to simulate motor calibration error on the real robot
JOINT_OFFSET_DEG = _env_pos("KID_JOINT_OFFSET_DEG", 1.0)
# 從環境變數 KID_COM_CM 讀取質心偏移的最大距離（公分），預設 1.5 cm，用來模擬實機質心與模型的差異
# Reads the maximum center-of-mass offset (cm) from the KID_COM_CM environment variable, defaulting to 1.5 cm, 
# to simulate the mismatch between the real robot’s COM and the model.
COM_CM = _env_pos("KID_COM_CM", 1.5)

# 從環境變數 KID_PUSH_INTERVAL 讀取推力的時間間隔範圍（秒），預設固定每 5 秒推一次
# Reads the push interval range (seconds) from the KID_PUSH_INTERVAL environment variable, defaulting to a fixed push every 5 seconds.
PUSH_INTERVAL_S = _env_range("KID_PUSH_INTERVAL", "5")
# 從環境變數 KID_PUSH_GRACE_S 讀取 reset 後的推力保護期（秒），預設 1 秒，期間內不施加推力，讓機器人先站穩
# Reads the post-reset push grace period (seconds) from the KID_PUSH_GRACE_S environment variable, defaulting to 1 s, 
# during which no pushes are applied so the robot can settle first.
PUSH_GRACE_S = _env_pos("KID_PUSH_GRACE_S", 1.0)
# 從環境變數 KID_GRACE_SCALE 讀取保護期相關的比例係數（0～1），預設 0.2，超出範圍就報錯
# Reads a grace-period scaling factor (0–1) from the KID_GRACE_SCALE environment variable, defaulting to 0.2, 
# and raises an error if it is out of range.
GRACE_SCALE = _env_pos("KID_GRACE_SCALE", 0.2)
if GRACE_SCALE > 1.0:
    raise ValueError(f"KID_GRACE_SCALE 要在 0~1 之間，收到 {GRACE_SCALE}")
# 從環境變數 KID_STAND_RATIO 讀取站立指令的比例（預設 0.2），讓部分環境練習速度為 0 時原地站穩
# Reads the standing-command ratio from the KID_STAND_RATIO environment variable (default 0.2), 
# so some environments practice standing still under zero-velocity commands
STAND_RATIO = _env_pos("KID_STAND_RATIO", 0.2)
# 從環境變數 KID_MARCH 讀取原地踏步指令的機率（預設 10%）；下方的檢查目前檢查的是 STAND_RATIO 而不是 MARCH_PROB。
# Reads the march-in-place command probability from the KID_MARCH environment variable (default 10%); 
# note the check below currently validates STAND_RATIO, not MARCH_PROB
MARCH_PROB = _env_pos("KID_MARCH", 0.10)
if STAND_RATIO > 1.0:
    raise ValueError(f"KID_STAND_RATIO 要在 0~1 之間，收到 {STAND_RATIO}")

# 一個 episode 內三次「推住不放」干擾的時間表；每次在指定時間窗口觸發，把機器人推到傾斜 2–10°（力上限 30 N），維持一段時間後釋放
# A schedule of three “push-and-hold” disturbances per episode; each triggers within a given time window,
# tilts the robot by 2–10° (force capped at 30 N), holds it for a while, then releases
HOLD_SCHEDULE = [
    dict(t=(2.5, 4.0), dir="any", hold_deg=(2.0, 10.0), max_N=30.0, push_s=(0.3, 0.8), hold_s=(1.0, 4.0),
         drop=0.5, release_s=(0.3, 0.8)),
    dict(t=(9.0, 11.0), dir="any", hold_deg=(2.0, 10.0), max_N=30.0, push_s=(0.3, 0.8), hold_s=(1.0, 4.0),
         drop=0.5, release_s=(0.3, 0.8)),
    dict(t=(15.0, 16.0), dir="any", hold_deg=(2.0, 10.0), max_N=30.0, push_s=(0.3, 0.8), hold_s=(1.0, 3.0),
         drop=0.5, release_s=(0.3, 0.8)),
]
# 從環境變數 KID_HOLD 決定是否啟用「推住不放」干擾，預設開啟，只有設成 0 或空字串才會關閉
# Uses the KID_HOLD environment variable to toggle the push-and-hold disturbance;
# enabled by default, and disabled only when set to 0 or an empty string
HOLD_ON = os.environ.get("KID_HOLD", "1") not in ("", "0")
# 從環境變數 KID_HOLD_FORCE_SCALE 讀取「推住不放」干擾的力量倍率，預設 1.0（不變），可大於 1
# Reads a force multiplier for the push-and-hold disturbance from the KID_HOLD_FORCE_SCALE environment variable,
# defaulting to 1.0 (unchanged); values above 1 are allowed
HOLD_FORCE_SCALE = _env_pos("KID_HOLD_FORCE_SCALE", 1.0)
# 從環境變數 KID_HOLD_GRACE_S 讀取「推住不放」干擾相關的保護期（秒），預設 1 秒
# Reads the grace period (seconds) related to the push-and-hold disturbance from the KID_HOLD_GRACE_S environment variable, defaulting to 1 s
HOLD_GRACE_S = _env_pos("KID_HOLD_GRACE_S", 1.0)
# 從環境變數 KID_TERRAIN 選擇地形類型（flat 或 mixed），預設平地，其他值會直接報錯
# Selects the terrain type (flat or mixed) from the KID_TERRAIN environment variable, defaulting to flat;
# any other value raises an error
TERRAIN = os.environ.get("KID_TERRAIN", "flat")
if TERRAIN not in ("flat", "mixed"):
    raise ValueError(f"KID_TERRAIN 只能是 flat / mixed，收到 {TERRAIN!r}")

# 混合地形的產生器設定：10 個難度等級 × 20 欄，每格 5 m，包含平地 40%、隨機粗糙 30%、上下坡各 15%，坡度隨難度遞增
# Terrain generator config for mixed terrain: 10 difficulty levels × 20 columns of 5 m tiles, with 40% flat, 
# 30% random rough, and 15% each of up/down slopes, whose steepness increases with difficulty
KID_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(5.0, 5.0),                        # 每一小格地形 5 m × 5 m
    border_width=20.0,                      # 整張地圖外圍加 20 m 平地，避免機器人走出邊界掉下去
    num_rows=10,                            # 10 列，curriculum 下代表 10 個難度等級
    num_cols=20,                            # 20 欄，依 proportion 分給不同地形
    horizontal_scale=0.05,                  # 高度圖水平解析度：每格 5 cm
    vertical_scale=0.001,                   # 高度單位：1 mm
    slope_threshold=0.75,                   # 高度圖轉 mesh 時，比這個更陡的斜面會修成垂直面，主要是讓台階邊緣變得銳利
    use_cache=False,                        # 每次都重新生成，不讀快取
    curriculum=True,                        # 難度依 row 遞增
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.40),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.30, noise_range=(0.006, 0.028), noise_step=0.002, border_width=0.25
        ),
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.15), platform_width=1.5, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.15), platform_width=1.5, border_width=0.25
        ),
    },
)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # 機身角速度觀測：從 IMU 讀取，經過 0–20 ms 的隨機延遲，再加上 ±0.2 的均勻雜訊後送給 policy
        # Base angular velocity observation: read from the IMU, delayed by a random 0–20 ms,
        # then corrupted with ±0.2 uniform noise before being fed to the policy
        base_ang_vel = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "imu_ang_vel", "delay_ms": OBS_DELAY_MS, "asset_cfg": IMU},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        # 投影重力觀測：從 IMU 取得重力在機身座標系下的方向，經過 0–20 ms 隨機延遲，再加上 ±0.05 的均勻雜訊，用來判斷機身傾斜
        # Projected gravity observation: the gravity direction in the IMU frame, 
        # delayed by a random 0–20 ms and corrupted with ±0.05 uniform noise, used to sense body tilt.
        # 一條指向地心的重力向量在世界座標中永遠是單位向量(0,0,-1)，重力向量可以投影到機器人的三個軸xyz
        # # The gravity vector, pointing toward the Earth's center, is always the unit vector (0, 0, -1) in the world frame.
        # It can be projected onto the robot's three axes x, y, z.
        projected_gravity = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "imu_gravity", "delay_ms": OBS_DELAY_MS, "asset_cfg": IMU},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        # 我用鍵盤發送的目標速度（前後、左右、轉向），要在訓練的範圍內。機器人量不到自己的實際速度，它是靠訓練時學到的對應關係，
        # 從指令和關節、IMU 的回饋決定動作，讓實際速度盡量接近指令。
        # Target velocity I send from the keyboard (forward/backward, lateral, turning); must stay within the training range.
        # The robot cannot measure its own actual velocity. Using the mapping it learned during training,
        # it decides each action from the command plus joint and IMU feedback, so the actual velocity tracks the command as closely as possible.
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # 腿部關節角度觀測：依 LEG_JOINT_NAMES 的順序讀取腿關節角度，經過 0–20 ms 隨機延遲，再加上 ±0.01 rad 的均勻雜訊
        # Leg joint position observation: reads the leg joint angles in the order of LEG_JOINT_NAMES,
        # delayed by a random 0–20 ms and corrupted with ±0.01 rad uniform noise
        joint_pos = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "joint_pos", "delay_ms": OBS_DELAY_MS, "asset_cfg": LEGS},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        # 腿部關節角速度觀測：依 LEG_JOINT_NAMES 的順序讀取腿關節速度，經過 0–20 ms 隨機延遲，再加上 ±0.3 rad/s 的均勻雜訊
        # Leg joint velocity observation: reads the leg joint velocities in the order of LEG_JOINT_NAMES,
        # delayed by a random 0–20 ms and corrupted with ±0.3 rad/s uniform noise
        joint_vel = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "joint_vel", "delay_ms": OBS_DELAY_MS, "asset_cfg": LEGS},
            noise=Unoise(n_min=-0.3, n_max=0.3),
        )
        # 上一步動作觀測：把 policy 上一次的原始輸出送回當作輸入，不加延遲或雜訊，幫助輸出更平順
        # Last action observation: feeds the policy’s previous raw output back as input,
        # without delay or noise, to help produce smoother actions.
        actions = ObsTerm(func=mdp.last_action)
        # 步態相位時鐘觀測：提供週期性的相位訊號，讓 policy 知道目前處於步態週期的哪個時間點，也可用來區分站立和踏步
        # Gait phase clock observation: provides a periodic phase signal so the policy knows where it is in the gait cycle,
        # and can also be used to distinguish standing from marching.
        gait_phase = ObsTerm(func=clock.gait_phase)
        # 站立模式旗標觀測：明確告訴 policy 目前是否處於站立模式，用來區分「速度為 0 時站著不動」與「原地踏步」
        # Standing mode flag observation: explicitly tells the policy whether it is in standing mode,
        # distinguishing “stand still” from “march in place” when the velocity command is zero
        standing_mode = ObsTerm(func=clock.standing_mode)

        # policy 觀測 group 的設定：啟用雜訊、把所有觀測項串接成一條向量，並為每個觀測項保留最近 HISTORY_LENGTH 步的歷史
        # Policy observation group settings: enables noise corruption, concatenates all terms into a single vector,
        # and keeps the last HISTORY_LENGTH steps of history for each term.
        def __post_init__(self):
            self.enable_corruption = True   # 啟用各觀測項設定的 noise
            self.concatenate_terms = True   # 把所有觀測項接成一條 1 維向量給 policy，順序就是 class 裡定義的順序
            self.history_length = C.HISTORY_LENGTH

    @configclass
    class CriticCfg(ObsGroup):
        # 機身線速度觀測（root 在自身座標系下的 [vx, vy, vz]），沒有雜訊和延遲，通常只作為 critic 的特權資訊，不給部署的 policy 使用
        # Base linear velocity observation (the root’s [vx, vy, vz] in its own frame), with no noise or delay;
        # typically used only as privileged information for the critic, not for the deployed policy
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        # critic 用的機身角速度觀測：直接取 robot root 的真實角速度，不加雜訊或延遲，只在訓練時使用
        # Base angular velocity observation for the critic: the robot root’s true angular velocity,
        # with no noise or delay, used only during training
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        # critic 用的投影重力觀測：取 robot root 座標系下的真實重力方向，不加雜訊、延遲或安裝誤差，只在訓練時使用
        # Projected gravity observation for the critic: the true gravity direction in the robot root frame, with no noise,
        # delay, or mounting error, used only during training
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        # critic 用的速度指令觀測，內容和 policy 版相同，讓 critic 知道目標速度以正確估計速度追蹤的價值
        # Velocity command observation for the critic, identical to the policy’s version,
        # so the critic knows the target velocity and can correctly estimate the value of velocity tracking
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # critic 用的腿部關節角度觀測：相對預設姿勢的真實關節角度，依 LEG_JOINT_NAMES 順序，不加雜訊或延遲
        # Leg joint position observation for the critic: true joint angles relative to the default pose, in LEG_JOINT_NAMES order, with no noise or delay
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS})
        # critic 用的腿部關節角速度觀測：真實的關節速度，依 LEG_JOINT_NAMES 順序，不加雜訊或延遲
        # Leg joint velocity observation for the critic: true joint velocities in LEG_JOINT_NAMES order, with no noise or delay
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": LEGS})
        # critic 用的上一步動作觀測，內容和 policy 版相同，讓 critic 能考慮與動作相關的 reward
        # Last action observation for the critic, identical to the policy’s version, so the critic can account for action-related rewards
        actions = ObsTerm(func=mdp.last_action)
        # critic 用的步態相位觀測，內容和 policy 版相同，讓 critic 能正確估計與步態節奏相關的 reward
        # Gait phase observation for the critic, identical to the policy’s version, so the critic can correctly estimate gait-timing-related rewards
        gait_phase = ObsTerm(func=clock.gait_phase)
        # critic 用的站立模式旗標，內容和 policy 版相同，讓 critic 依目前模式正確估計 reward
        # Standing mode flag for the critic, identical to the policy’s version, so the critic can estimate rewards correctly for the current mode
        standing_mode = ObsTerm(func=clock.standing_mode)

        # critic 觀測 group 的設定：不加雜訊、把所有觀測項串接成一條向量，且不保留歷史，只看當下狀態
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()

# 動作設定：policy 輸出腿部關節相對預設姿勢的目標角度偏移，乘上 ACTION_SCALE 後作為 PD 控制的目標；關節順序照 LEG_JOINT_NAMES，並使用自訂類別加入 sim-to-real 處理
# Action config: the policy outputs leg joint target offsets relative to the default pose, scaled by ACTION_SCALE and used as PD targets;
# joint order follows LEG_JOINT_NAMES, with a custom class adding sim-to-real handling.
@configclass
class ActionsCfg:
    joint_pos = s2r.OffsetJointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,
        scale=C.ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
    )

# 定義前進（-0.3～0.5 m/s）和側向（±0.2 m/s）的速度指令範圍，並依 FORWARD_AXIS 判斷機器人前方是 x 軸還是 y 軸，分配到對應的指令
# Defines forward (-0.3 to 0.5 m/s) and lateral (±0.2 m/s) velocity command ranges,
# and assigns them to the x or y command depending on whether FORWARD_AXIS says the robot faces along x or y
_FWD, _LAT = (-0.3, 0.5), (-0.2, 0.2)
_LIN_X, _LIN_Y = (_LAT, _FWD) if C.FORWARD_AXIS == 1 else (_FWD, _LAT)

# 速度指令設定：每 10 秒依機率抽一種運動模式（前進、後退、側移、轉彎、原地轉、混合、踏步），再依模式產生速度指令；20% 機率站立，episode 開頭先站 1–2 秒
# Velocity command config: every 10 s, samples a motion mode (forward, backward,
# lateral, turn, spin, mixed, march) by probability and generates a matching velocity command; 20% chance of standing,
# with 1–2 s of standing at the start of each episode
@configclass
class CommandsCfg:
    base_velocity = MotionModeVelocityCommandCfg(
        asset_name="robot",                         
        resampling_time_range=(10.0, 10.0),         # 固定每 10 秒換一次指令
        rel_standing_envs=STAND_RATIO,              # 站立的機率
        stand_flat_only=True,                       # 只有在平地上才會抽到站立
        start_stand_range_s=(1.0, 2.0),             # 每個 episode 開頭先站 1～2 秒才開始動
        mode_probs={"forward": 0.25, "backward": 0.15, "lateral": 0.15, "turn": 0.15, "spin": 0.10, "mixed": 0.20,
                    "march": MARCH_PROB},
        forward_range=(0.1, _FWD[1]),               # 前進模式的速度範圍
        backward_range=(_FWD[0], -0.1),             # 後退模式的速度範圍
        lateral_range=(0.08, _LAT[1]),              # 側移模式的速度大小
        heading_command=False,                      # 轉向指令直接給角速度並保持固定，不用「轉到目標朝向」的方式產生
        rel_heading_envs=0.0,                       # 使用 heading 模式的 env 比例為 0
        debug_vis=True,                             # 在畫面上畫出指令箭頭
        # 整體上下限
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=_LIN_X, lin_vel_y=_LIN_Y, ang_vel_z=(-1.0, 1.0)),
    )


@configclass
class RewardsCfg:
    # 線速度追蹤獎勵：在只保留轉向的水平座標系下，比較機器人實際的水平速度和指令，誤差越小分數越高（指數型，std = 0.2 m/s）
    # Linear velocity tracking reward: compares the robot’s actual horizontal velocity with the command in a gravity-aligned (yaw-only) frame;
    # smaller error gives a higher score (exponential kernel, std = 0.2 m/s)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.2}
    )
    # 轉向角速度追蹤獎勵：比較機器人繞世界垂直軸的實際轉向速度和指令，誤差越小分數越高（指數型，std = 0.5 rad/s）
    # Yaw rate tracking reward: compares the robot’s actual turning rate about the world vertical axis with the command;
    # smaller error gives a higher score (exponential kernel, std = 0.5 rad/s)
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    # 存活獎勵：每一步只要沒有因失敗而終止就給分（權重 0.15），用來防止 policy 為了逃避懲罰而故意跌倒；時間到結束不算失敗
    # Alive reward: gives a reward every step the episode has not been terminated by failure (weight 0.15),
    # preventing the policy from falling on purpose to escape penalties; time-outs do not count as failure
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    # 終止懲罰：當 episode 因失敗（如跌倒）而終止時，給一次性的大扣分（權重 -200）；時間到結束不扣分
    # Termination penalty: applies a one-time large penalty (weight -200) when the episode ends due to failure (e.g., falling); time-outs are not penalized
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    # 步態接觸時程獎勵：依照步態相位，檢查每隻腳該著地或該抬起的狀態是否正確，對得上就給分（權重 0.18），引導機器人走出左右交替的節奏
    # Gait contact schedule reward: checks, according to the gait phase, whether each foot is in contact or in swing as scheduled,
    # and rewards matches (weight 0.18), guiding the robot toward a rhythmic alternating gait
    gait_contact = RewTerm(func=clock.feet_contact_schedule, weight=0.18, params={"sensor_cfg": FEET_CONTACT})
    # 擺動腳高度曲線懲罰：要求擺動中的腳沿預定的相對高度曲線抬起（最高 3 cm），偏離就扣分
    # Swing foot height curve penalty: requires each swinging foot to follow a predefined relative height curve (peaking at 3 cm),
    # penalizing deviations (weight -200)
    gait_swing_height = RewTerm(
        func=clock.feet_swing_height_curve_rel,
        weight=-200.0,
        params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET, "target_height": 0.03},
    )
    # 兩腳距離獎勵：兩腳距離小於 9.3 cm 時扣分，用來避免腳互相碰撞
    # Feet distance reward: penalizes the feet for getting closer than 9.3 cm to avoid self-collision
    feet_distance = RewTerm(
        func=clock.feet_distance_signed, weight=0.5, params={"asset_cfg": FEET, "min_dist": 0.093}
    )
    # 兩腳邊緣間距懲罰：考慮腳掌的形狀與朝向，當兩個腳掌邊緣之間的空隙小於 3 cm 時扣分（權重 -3.0），避免腳互相碰撞
    # Feet edge gap penalty: accounts for foot shape and orientation, 
    # penalizing when the gap between the two foot edges falls below 3 cm (weight -3.0) to prevent the feet from colliding
    feet_edge_gap = RewTerm(func=foot.FeetEdgeGap, weight=-3.0, params={"asset_cfg": FEET, "min_gap": 0.03})
    # 機身高度獎勵：計算機身相對於支撐腳的高度，越接近目標高度分數越高（權重 0.3）；未指定目標時推測由預設站姿自動算出，在斜坡和粗糙地面上也能正確判斷
    # Base height reward: measures the base height relative to the stance foot and rewards staying close to the target height (weight 0.3);
    # with no target given, it is presumably computed from the default pose, so it works correctly on slopes and rough terrain
    base_height = RewTerm(
        func=clock.BaseHeightOverStanceFoot, weight=0.3, params={"asset_cfg": FEET, "target_height": None}
    )
    # 機身過低懲罰：當機身高度低於目標高度減 2 cm 時重罰（權重 -200），只罰太低不罰太高，用來防止 policy 用蹲低重心的方式換取穩定
    # Low base height penalty: heavily penalizes the base dropping more than 2 cm below the target height (weight -200),
    # one-sided (too high is not penalized), to stop the policy from crouching to gain stability.
    base_height_low = RewTerm(
        func=posture.BaseHeightLow, weight=-200.0, params={"asset_cfg": FEET, "target_height": None, "tolerance": 0.02}
    )
    # 站立靜止懲罰：在站立模式下，腿部關節偏離預設姿勢或仍在移動時扣分（權重 -1.0），讓機器人站著時保持穩定不晃動；需確認是用站立旗標而不是指令大小判斷，以免誤罰踏步
    # Stand-still penalty: in standing mode, penalizes leg joints deviating from the default pose or still moving (weight -1.0) so the robot stands steadily;
    # check that it uses the standing flag rather than command magnitude, so marching is not penalized.
    stand_still = RewTerm(func=clock.stand_still, weight=-1.0, params={"asset_cfg": LEGS})
    # 站立時腳離地懲罰：站立模式下有腳沒著地就扣分（權重 -1.0），要求站著時雙腳都踩地，避免抬腳或小碎步；需確認是用站立旗標判斷，以免誤罰踏步
    # Standing feet-in-air penalty: in standing mode, penalizes any foot not in contact with the ground (weight -1.0),
    # keeping both feet planted and preventing shuffling; check that it uses the standing flag so marching is not penalized.
    stand_feet_air = RewTerm(func=clock.stand_feet_air, weight=-1.0, params={"sensor_cfg": FEET_CONTACT})
    # 站立時關節速度懲罰：站立模式下，腿部關節速度平方和越大扣越多分（權重 -0.05），容忍小幅調整、重罰大動作
    # Standing joint velocity penalty: in standing mode, penalizes the sum of squared leg joint velocities (weight -0.05),
    # tolerating small adjustments while heavily penalizing large movements
    stand_joint_vel = RewTerm(func=clock.stand_joint_vel_l2, weight=-0.05, params={"asset_cfg": LEGS})
    # 立時動作大小懲罰：站立模式下，policy 輸出的平方和越大扣越多分（權重 -0.5）；因為輸出 0 代表預設站姿，所以這是要求站立時不要下多餘的指令
    # Standing action penalty: in standing mode, penalizes the sum of squared policy outputs (weight -0.5);
    # since an output of 0 means the default pose, this asks the policy not to issue unnecessary commands while standing
    stand_action = RewTerm(func=clock.stand_action_l2, weight=-0.5)
    # 站立時左右動作不對稱懲罰：站立模式下，左腿動作和鏡像後的右腿動作差越大扣越多分（權重 -0.5），讓站姿左右對稱；需確認每個關節的鏡像正負號正確
    # Standing action asymmetry penalty: in standing mode,
    # penalizes the difference between the left leg’s actions and the mirrored right leg’s actions (weight -0.5) to keep a symmetric stance;
    # the mirror sign of each joint must be verified
    stand_action_asym = RewTerm(func=clock.stand_action_asym_l2, weight=-0.5)

    # 腳掌側傾懲罰：腳掌內外翻的角度平方越大扣越多分（權重 -5.0），讓腳掌平貼地面；在保護期內（例如被推之後）懲罰縮小為 GRACE_SCALE 倍，允許暫時側傾來恢復平衡
    # Foot roll penalty: penalizes the squared sideways tilt of each foot (weight -5.0) to keep the feet flat on the ground;
    # during the grace period (e.g., after a push) the penalty is scaled by GRACE_SCALE, allowing temporary tilt to recover balance
    feet_roll = RewTerm(func=foot.FeetRollL2, weight=-5.0, params={"asset_cfg": FEET, "grace_scale": GRACE_SCALE})
    # 腳掌俯仰角參考曲線獎勵：依步態相位給定腳掌俯仰角的參考曲線，速度越接近 0.3 m/s 曲線幅度越完整，腳掌角度越接近參考值分數越高（權重 0.5，σ = 0.1 rad）
    # Foot pitch reference reward: defines a reference foot pitch curve over the gait phase, scaled up to full amplitude at 0.3 m/s;
    # the closer the foot pitch is to the reference, the higher the reward (weight 0.5, σ = 0.1 rad).
    foot_pitch_ref = RewTerm(
        func=foot.FootPitchReference,
        weight=0.5,
        params={"asset_cfg": FEET, "knots": foot.PITCH_REF_KNOTS, "sigma": 0.1, "full_speed": 0.3},
    )
    # 腳著地抖動懲罰：腳抬起後滯空時間介於 0.03 到 0.1 秒之間就落地時扣分（權重 -1.0），避免腳在地面上快速點地抖動；小於 0.03 秒視為感測雜訊，不懲罰
    # Foot touchdown chatter penalty: penalizes a foot landing after an air time between 0.03 and 0.1 s (weight -1.0) to prevent rapid tapping on the ground;
    # air times under 0.03 s are treated as sensor noise and ignored
    feet_touchdown_chatter = RewTerm(
        func=foot.feet_touchdown_chatter,
        weight=-1.0,
        params={"sensor_cfg": FEET_CONTACT, "min_air_time": 0.1, "ignore_air_time": 0.03},
    )
    # 雙腳同時離地懲罰：兩隻腳同時沒有著地時扣分（權重 -0.5），防止 policy 學出跳躍或跑步式的步態
    # Both-feet-in-air penalty: penalizes moments when both feet are off the ground (weight -0.5),
    # preventing the policy from learning hopping or running gaits
    feet_both_air = RewTerm(func=foot.feet_both_air, weight=-0.5, params={"sensor_cfg": FEET_CONTACT})

    # 機身垂直速度懲罰：機身沿自身 z 軸的速度平方越大扣越多分（權重 -0.2，比官方範例的 -2.0 輕 10 倍），讓走路時機身不要上下彈跳
    # Base vertical velocity penalty: penalizes the squared base velocity along its own z-axis
    # (weight -0.2,10× lighter than the official example’s -2.0) to keep the body from bouncing up and down while walking
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    # 機身搖晃懲罰：機身繞自身 x、y 軸的角速度平方和越大扣越多分（權重 -0.05，和官方範例相同），讓走路時機身保持穩定
    # Base wobble penalty: penalizes the sum of squared base angular velocities about its own x and y axes
    # (weight -0.05, same as the official example), keeping the body stable while walking
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    # 機身傾斜懲罰：用重力在機身座標系的水平分量衡量機身歪斜程度，越歪扣越多分（權重 -1.0）；在保護期內縮小為 GRACE_SCALE 倍，讓機器人被推時能優先恢復平衡
    # Base tilt penalty: measures body tilt via the horizontal components of gravity in the base frame and penalizes larger tilt (weight -1.0);
    # during the grace period it is scaled by GRACE_SCALE, letting the robot prioritize regaining balance after being pushed
    flat_orientation_l2 = RewTerm(func=posture.flat_orientation_l2, weight=-1.0, params={"grace_scale": GRACE_SCALE})
    # 機身後仰懲罰：機身往後仰超過約 1.7° 時，超出部分取平方重罰（權重 -20），只罰後仰不罰前傾，防止機器人學出容易往後倒的姿勢；保護期內縮小為 GRACE_SCALE 倍
    # Backward base pitch penalty: heavily penalizes the squared excess when the base leans backward beyond about 1.7° (weight -20),
    # one-sided (forward lean is not penalized), preventing postures prone to falling backward; scaled by GRACE_SCALE during the grace period
    base_pitch_backward = RewTerm(
        func=posture.base_pitch_backward_l2, weight=-20.0, params={"max_back": -0.03, "grace_scale": GRACE_SCALE}
    )
    # 動作變化率懲罰：policy 相鄰兩步輸出的差的平方和越大扣越多分（權重 -0.02，是官方範例的兩倍），讓動作平順、減少實機馬達的抖動和磨耗
    # Action rate penalty: penalizes the sum of squared differences between consecutive policy outputs (weight -0.02,
    # twice the official example), producing smooth actions and reducing motor jitter and wear on the real robot
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    # 關節加速度懲罰：腿部關節加速度平方和越大扣越多分（權重 -1.7e-8，比官方範例輕約 15 倍），避免急加速和落地衝擊，讓動作更柔和
    # Joint acceleration penalty: penalizes the sum of squared leg joint accelerations (weight -1.7e-8, about 15× lighter than the official example),
    # discouraging abrupt accelerations and landing impacts for smoother motion.
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.7e-8, params={"asset_cfg": LEGS})
    # 關節力矩懲罰：髖、膝關節實際輸出力矩的平方和越大扣越多分（權重 -2.0e-6）
    # Joint torque penalty: penalizes the sum of squared applied torques at the hip and knee joints (weight -2.0e-6)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=-2.0e-6, params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_KNEE)}
    )
    # 腳踝角度超限懲罰：腳踝關節超出軟限位的量（線性，rad）越大扣越多分（權重 -1.0）
    # Ankle joint limit penalty: penalizes how far ankle joints exceed their soft limits (linear, in rad; weight -1.0)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLES)}
    )
    # 腳底打滑懲罰：腳著地（接觸力 > 1 N）時，腳的水平速度大小越大扣越多分（權重 -0.1），讓支撐腳穩穩踩住地面；需確認 FEET 和 FEET_CONTACT 的腳順序一致
    # Feet slide penalty: penalizes the horizontal speed of each foot while it is in contact (force > 1 N; weight -0.1) so the stance foot stays planted;
    # make sure FEET and FEET_CONTACT list the feet in the same order
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET},
    )
    # 髖部 yaw 偏離懲罰：髖部 yaw 關節偏離預設角度的絕對值總和越大扣越多分（權重 -0.1），避免內八或外八；需確認 HIP_YAW 的兩個關節確實是 yaw 軸
    # Hip yaw deviation penalty: penalizes the sum of absolute deviations of the hip yaw joints from their default angles (weight -0.1) to prevent toe-in or toe-out;
    # verify that the two HIP_YAW joints are actually yaw axes
    joint_deviation_hip_yaw = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_YAW)}
    )
    # 髖部 roll 偏離懲罰：髖部 roll 關節偏離預設角度的絕對值總和越大扣越多分（權重 -0.5），避免腿往側邊亂張；保護期內縮小為 GRACE_SCALE 倍，允許被推時側跨恢復平衡
    # Hip roll deviation penalty: penalizes the sum of absolute deviations of the hip roll joints from their default angles (weight -0.5)
    # to keep the legs from splaying sideways; scaled by GRACE_SCALE during the grace period so the robot can side-step to recover from pushes
    joint_deviation_hip_roll = RewTerm(
        func=clock.joint_deviation_l1_grace,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_ROLL), "grace_scale": GRACE_SCALE},
    )
    # 擺動腿髖部 roll 偏離懲罰：只針對離地擺動的那條腿，髖部 roll 偏離預設角度越多扣越多分（權重 -1.0），防止擺動腿往側邊畫弧；髖部關節和腳的順序必須一一對應
    # Swing-leg hip roll deviation penalty: only for the leg currently in swing, penalizes hip roll deviation from the default angle (weight -1.0)
    # to stop the swinging leg from circling outward; the hip joints and feet must be listed in matching order.
    swing_hip_roll = RewTerm(
        func=clock.swing_joint_deviation,
        weight=-1.0,
        params={
            "sensor_cfg": FEET_CONTACT,
            "asset_cfg": SceneEntityCfg("robot", joint_names=HIP_ROLL, preserve_order=True),
        },
    )


@configclass
class EventCfg:
    # 摩擦力隨機化：環境建立時，把機器人所有碰撞形狀的靜、動摩擦係數隨機設成 0.1～1.25（共 64 組材質），彈性係數為 0，之後固定不變
    # Friction randomization: at environment startup, assigns random static and dynamic friction coefficients of 0.1–1.25 (from 64 material buckets)
    # to all of the robot’s collision shapes, with zero restitution, fixed for the rest of training
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",                                                 # 只在環境建立時執行一次，之後不再改變
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),      # 所有 body 都套用，不只腳
            "static_friction_range": (0.1, 1.25),                       # 靜摩擦係數
            "dynamic_friction_range": (0.1, 1.25),                      # 動摩擦係數
            "restitution_range": (0.0, 0.0),                            # 彈性係數固定 0，碰撞不反彈
            "num_buckets": 64,                                          # 先抽 64 組材質，再隨機分配給各個 body 的碰撞形狀
        },
    )
    # 軀幹質量隨機化：環境建立時，在軀幹上隨機加上 0～0.5 kg 的質量（均勻分布，慣性矩按比例重算），模擬實機比模型重的情況；只會變重不會變輕
    # Torso mass randomization: at startup, adds a random 0–0.5 kg to the torso (uniform distribution,
    # with inertia rescaled proportionally) to simulate the real robot being heavier than the model; it only adds mass, never removes it
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),   # 只改軀幹
            "mass_distribution_params": (0.0, 0.5),                             # 隨機範圍 0～0.5
            "operation": "add",                                                 # 加上去，不是乘上倍率（scale），也不是直接設定（abs）
        },
    )
    # 軀幹質心偏移隨機化：環境建立時，把軀幹質心在 x、y、z 各隨機移動 ±COM_CM 公分（預設 1.5 cm，已換算成公尺）；COM_CM 為 0 時不建立這個 event
    # Torso center-of-mass randomization: at startup, 
    # shifts the torso COM randomly by ±COM_CM cm on each of x, y, z (default 1.5 cm, converted to meters); if COM_CM is 0, the event is not created
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,      # Isaac Lab 內建的質心隨機化
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),                   # 只改軀幹
            # 公分換算成公尺，dict comprehension，等於 {"x": (-0.015, 0.015), "y": (...), "z": (...)}，三個軸用同一個範圍
            "com_range": {k: (-COM_CM / 100.0, COM_CM / 100.0) for k in ("x", "y", "z")},       
        },
    ) if COM_CM > 0.0 else None                 # COM_CM 大於 0 才建立 EventTerm
    # 關節 PD 增益隨機化：環境建立時，把每個腿部關節的剛度乘上 0.8–1.2、阻尼乘上 0.5–1.5（各關節獨立抽樣），讓 policy 適應實機馬達響應和模擬的差異
    # Actuator gain randomization: at startup, scales each leg joint’s stiffness by 0.8–1.2 and damping by 0.5–1.5 (sampled independently per joint),
    # so the policy tolerates differences between real and simulated motor response
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": LEGS,                                  # 只改腿部關節
            "stiffness_distribution_params": (0.8, 1.2),        # Kp 變成原本的 80%～120%
            "damping_distribution_params": (0.5, 1.5),          # Kd 變成原本的 50%～150%
            "operation": "scale",                               # 乘上倍率，不是加上或直接設定
            "distribution": "uniform",                          # 均勻抽樣
        },
    )

    # reset 時機器人的生成設定：每個 episode 開始時，在預設位置附近水平隨機偏移 ±0.3 m、朝向在 360° 內隨機，初速度為 0
    # Root reset settings: at the start of each episode,
    # the robot spawns with a random horizontal offset of ±0.3 m from its default position, a random heading over the full 360°, and zero initial velocity
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",           # 每次 episode 重置都執行，不像前面幾個只在 startup 執行一次
        params={
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-3.14, 3.14)},               # 生成位置在水平方向隨機偏移，朝向隨機，幾乎是完整一圈
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},     # 高度和傾斜都不改，維持預設值，生成時完全靜止
        },
    )
    # reset 時的關節初始化：每個 episode 開始時，所有關節設為預設角度加上 ±0.03 rad 的隨機偏移（並限制在軟限位內），初速度為 0
    # Joint reset: at the start of each episode, every joint is set to its default angle plus a random ±0.03 rad offset (clamped to soft limits),
    # with zero initial velocity
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",                                                                   # 每次 episode 重置都執行
        params={"position_range": (-0.03, 0.03), "velocity_range": (0.0, 0.0)},         # 加在預設角度上的隨機偏移，初速度不隨機
    )

    # 感測器誤差抽樣：每次 episode 重置時，重新隨機抽取 IMU 安裝歪斜、陀螺儀偏差和關節零點偏移，並在整個 episode 內保持不變，供觀測和動作使用
    # Sensor offset sampling: at each episode reset, resamples the IMU mounting tilt, gyro bias, and joint zero offsets,
    # keeping them fixed for the whole episode for use by observations and actions.
    sensor_offsets = EventTerm(
        func=s2r.randomize_sensor_offsets,
        mode="reset",
        params={"imu_tilt_deg": IMU_TILT_DEG, "gyro_bias": GYRO_BIAS, "joint_offset_deg": JOINT_OFFSET_DEG},
    )

    # 隨機推力事件：每隔 PUSH_INTERVAL_S 秒把機器人的水平速度設成 ±PUSH_VEL 的隨機值，並記錄推的時間；預設 PUSH_VEL=0，所以預設不推
    # Random push event: every PUSH_INTERVAL_S seconds, sets the robot’s horizontal velocity to a random value within ±PUSH_VEL and records the push time;
    # since PUSH_VEL defaults to 0, no pushes occur by default
    push_robot = EventTerm(
        func=push.push_and_mark,
        mode="interval",                        # 每隔一段時間觸發一次
        interval_range_s=PUSH_INTERVAL_S,       # 間隔時間
        # velocity_range：推的速度範圍，預設 PUSH_VEL=0，grace_s：等於不推，reset後的保護期
        params={"velocity_range": {"x": (-PUSH_VEL, PUSH_VEL), "y": (-PUSH_VEL, PUSH_VEL)}, "grace_s": PUSH_GRACE_S},
    )

    # 「推住不放」干擾事件：每個 policy step 呼叫一次，依 HOLD_SCHEDULE 在軀幹上施加外力，把機器人推到指定傾斜角度、維持後釋放；HOLD_ON 為 False 時不建立
    # Push-and-hold disturbance event: runs every policy step,
    # applying an external force on the torso according to HOLD_SCHEDULE to tilt the robot to a target angle, hold it,then release; not created when HOLD_ON is False
    hand_hold = EventTerm(
        func=hold.HandHold,
        mode="interval",
        interval_range_s=(0.0, 0.0),                # 每一個 env step 都呼叫
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),       # 力施加在軀幹上
            "schedule": HOLD_SCHEDULE,              # 三段推住不放的時間表
            "force_scale": HOLD_FORCE_SCALE,        # 力量倍率
            "grace_s": HOLD_GRACE_S,                # 放開後的保護期，讓 GRACE_SCALE 相關懲罰減輕
            "min_stand_s": 1.0,                     # 機器人要先站穩至少 1 秒，才開始 hold
        },
    ) if HOLD_ON else None

# 終止條件：時間到（視為截斷，不算失敗）、上半身任何部位接觸力超過 1 N，或機身傾斜超過 0.8 rad（約 46°）時結束 episode；後兩者視為跌倒
# Termination conditions: the episode ends on time-out (treated as truncation, not failure),
# when any upper-body part has a contact force above 1 N, or when the base tilts more than 0.8 rad (about 46°); the latter two count as falls
@configclass
class TerminationsCfg:
    # 時間到終止條件：episode 跑滿設定長度時結束，並標記為截斷而非失敗，所以不扣終止懲罰，PPO 也會用 critic 估計未來價值
    # Time-out termination: ends the episode when it reaches the configured length, flagged as a truncation rather than a failure,
    # so no termination penalty is applied and PPO bootstraps the future value from the critic
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 上半身碰撞終止：上半身任一 body 在最近幾步內的接觸力超過 1 N，就結束 episode 並判定為失敗，用來偵測跌倒
    # Upper-body contact termination: ends the episode as a failure if any upper-body body experiences a contact force above 1 N within the recent history,
    # used to detect falls
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=UPPER_BODY_BODIES), "threshold": 1.0},
    )
    # 機身傾斜終止：機身 z 軸和垂直方向的夾角超過 0.8 rad（約 46°）就結束 episode 並判定為失敗；需確認站直時 root 的 z 軸確實朝上
    # Bad orientation termination: ends the episode as a failure if the angle between the base z-axis and vertical exceeds 0.8 rad (about 46°);
    # make sure the root’s z-axis actually points up when the robot stands upright
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class CurriculumCfg:
    pass


@configclass
class KIDEnvCfg(LocomotionVelocityRoughEnvCfg):

    # 環境設定的組合：把觀測、動作、指令、獎勵、事件、終止、課程七份設定交給對應的 manager，組成完整的 KID 訓練環境；屬性名稱由 Isaac Lab 規定，不能更改
    # Environment config assembly: hands the observation, action, command, reward, event, termination, and curriculum configs to their respective managers
    # to form the complete KID training environment; the attribute names are fixed by Isaac Lab and must not be changed
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # 把常數模組 C 轉成 dict 存進環境設定，作為訓練與部署之間的「合約」；它會隨訓練設定一起存到 log 資料夾，讓部署時可以核對常數是否一致
    # Stores the constants module C as a dict in the environment config as a training–deployment “contract”;
    # it is saved with the run’s config in the log folder so deployment can verify that the constants match
    kid_contract: dict = C.as_dict()

    def __post_init__(self):
        super().__post_init__()

        self.sim.dt = 0.0025
        self.decimation = 8
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt

        self.scene.robot = KID_CFG.copy()
        self.scene.imu = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Robot/WaistLink",
            offset=ImuCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
            update_period=0.0,
        )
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
        print(f"[KIDEnvCfg] 被推 / 放手後的 grace 內：步態時鐘三項 + foot_pitch_ref 放寬、"
              f"姿態 / 髖 roll 懲罰 ×{GRACE_SCALE:g}（KID_GRACE_SCALE）")
        if self.events.hand_hold is None:
            print("[KIDEnvCfg] 用手推：關（KID_HOLD=0）")
        else:
            hp = self.events.hand_hold.params
            print(f"[KIDEnvCfg] 用手推：時間表 {len(hp['schedule'])} 行、力 ×{hp['force_scale']:g}（KID_HOLD_FORCE_SCALE）、"
                  f"放手後 {hp['grace_s']:g} s 不算懲罰（KID_HOLD_GRACE_S）")
            for i, r in enumerate(hp["schedule"]):
                print(f"    {i}: " + "、".join(f"{k}={v}" for k, v in r.items()))
        if TERRAIN == "flat":
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
        else:
            self.scene.terrain.terrain_type = "generator"
            self.scene.terrain.terrain_generator = KID_TERRAINS_CFG.copy()
        self.scene.terrain.max_init_terrain_level = None
        print(f"[KIDEnvCfg] 地形 = {TERRAIN}（KID_TERRAIN；flat = 純平地、mixed = 平地 + 起伏 + 緩坡）")
        self.scene.height_scanner = None
        self.scene.env_spacing = 2.0

        _check_contract(self)


def _check_contract(cfg: "KIDEnvCfg") -> None:
    errors = []
    dt = cfg.sim.dt * cfg.decimation
    if abs(dt - C.POLICY_DT) > 1e-9:
        errors.append(f"policy dt = {dt}，contract 是 {C.POLICY_DT}")
    for group, terms in (("policy", C.POLICY_OBS_TERMS), ("critic", C.CRITIC_OBS_TERMS)):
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

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 1.5
        self.episode_length_s = 40.0
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
        self.observations.policy.enable_corruption = False

        v = float(os.environ.get("PLAY_SPEED", 0.3))
        s = float(os.environ.get("PLAY_SIDE", 0.0))
        w = float(os.environ.get("PLAY_YAW", 0.0))
        r = self.commands.base_velocity.ranges
        if C.FORWARD_AXIS == 1:
            r.lin_vel_x, r.lin_vel_y = (-s, -s), (v, v)
        else:
            r.lin_vel_x, r.lin_vel_y = (v, v), (s, s)
        r.ang_vel_z = (w, w)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.mode_probs = {"mixed": 1.0}
        if os.environ.get("PLAY_MARCH", "0") not in ("", "0"):
            self.commands.base_velocity.mode_probs = {"march": 1.0}
            print("[PLAY_MARCH] 原地踏步：速度指令 0、步態時鐘照跑（開頭仍先站 1~2 秒）")

        if os.environ.get("PLAY_HOLD", "0") in ("", "0"):
            self.events.hand_hold = None
        else:
            if self.events.hand_hold is None:
                raise ValueError("PLAY_HOLD 需要 hand_hold 這個 event：不要同時設 KID_HOLD=0")
            row = dict(
                dir=os.environ.get("PLAY_HOLD_DIR", "front"),
                push_s=0.5,
                hold_s=float(os.environ.get("PLAY_HOLD_S", 3.0)),
                drop=float(os.environ.get("PLAY_HOLD_DROP", 1.0)),
                release_s=0.5,
            )
            if "PLAY_HOLD_N" in os.environ:
                row.update(push_N=float(os.environ.get("PLAY_HOLD_PUSH_N", os.environ["PLAY_HOLD_N"])),
                           hold_N=float(os.environ["PLAY_HOLD_N"]))
            else:
                row.update(hold_deg=float(os.environ.get("PLAY_HOLD_DEG", 6.0)),
                           max_N=float(os.environ.get("PLAY_HOLD_MAX_N", 30.0)))
            self.events.hand_hold.params["schedule"] = [dict(t=t, **row) for t in (3.0, 11.0, 19.0, 27.0)]
            self.events.hand_hold.params["force_scale"] = 1.0
            print(f"[PLAY_HOLD] 第 3、11、19、27 秒用手推：{row}。只有站立模式會推 → 要 PLAY_SPEED=0")
            if v != 0.0 or s != 0.0 or w != 0.0:
                print("[PLAY_HOLD] ⚠️ 指令不是 0（PLAY_SPEED / PLAY_SIDE / PLAY_YAW），不會進站立模式，手不會推")

        push = float(os.environ.get("PLAY_PUSH", 0.0))
        self.events.push_robot.params["velocity_range"] = {"x": (-push, push), "y": (-push, push)}
        if push > 0.0:
            lo, hi = self.events.push_robot.interval_range_s
            print(f"[PLAY_PUSH] 每 {lo:g}~{hi:g} 秒推一次，±{push} m/s（間隔用 KID_PUSH_INTERVAL 改）")