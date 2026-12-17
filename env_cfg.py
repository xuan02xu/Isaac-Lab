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

LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES, preserve_order=True)
FEET = SceneEntityCfg("robot", body_names=FEET_BODY_NAMES, preserve_order=True)
FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=FEET_BODY_NAMES, preserve_order=True)
IMU = SceneEntityCfg("imu")

HIP_YAW = ["Lhip_jointJoint", "Rhip_jointJoint"]
HIP_ROLL = ["LassJoint", "RassJoint"]
ANKLES = ["LankleJoint", "RankleJoint", "Lsoles_of_feetJoint", "Rsoles_of_feetJoint"]
HIP_KNEE = HIP_YAW + HIP_ROLL + ["LthightJoint", "RthightJoint", "LcalvesJoint", "RcalvesJoint"]


# =============================================================================
# 訓練階段：改這個數字就好（0 = 不分階段，站、走、手推全部混在一起 = 舊行為）
# =============================================================================
STAGE = 3
#   1 站立        ：全部站立、不推
#   2 推力站立    ：全部站立、用手推扶 + 瞬間推 0.6 m/s
#   3 走路        ：站立 0.2（保留，免得忘記怎麼站）、用手推照開（只在站立時觸發，免得忘記第 2 階段）、不瞬間推
#   4 推力走路    ：同 3，再加瞬間推 0.5 m/s（走路時也會被推；2026-12-10 從 0.3 加大）
#                   2026-12-16：站立時推 KID_PUSH_STAND、走路時推 KID_PUSH（依推的當下是不是站立模式）
# 每個階段的值寫在下面 STAGES；終端機另外設同名環境變數（例如 KID_PUSH=0.1）的話，以環境變數為準。
# 4 個階段都不改觀測 / 動作 → 同一個 .pt 可以一路 --resume 下去。獎勵不用分階段改：站立類懲罰、步態時鐘本來就依
# standing_mode 自動切換。
STAGES = {
    1: dict(KID_STAND_RATIO=1.0, KID_HOLD="0", KID_PUSH=0.0, KID_MARCH=0.0),
    2: dict(KID_STAND_RATIO=1.0, KID_HOLD="1", KID_PUSH=0.7, KID_MARCH=0.0),
    3: dict(KID_STAND_RATIO=0.2, KID_HOLD="1", KID_PUSH=0.0, KID_MARCH=0.0),
    4: dict(KID_STAND_RATIO=0.2, KID_HOLD="1", KID_PUSH=0.4, KID_MARCH=0.0, KID_PUSH_STAND=0.7),
}
if STAGE not in (0, *STAGES):
    raise ValueError(f"STAGE 只能是 0 / 1 / 2 / 3 / 4，收到 {STAGE!r}")
_STAGE = STAGES.get(STAGE, {})


def _d(name: str, default):
    """這個環境變數的預設值：STAGE 1~4 就用階段的值，0 就用原本的預設。"""
    return _STAGE.get(name, default)


PUSH_VEL = float(os.environ.get("KID_PUSH", _d("KID_PUSH", 0.0)))
# 2026-12-16：站立模式時被推的力（m/s）。沒設 = 跟 KID_PUSH 一樣（舊行為）。STAGE 4 站立推 0.7（= STAGE 2）、走路推 KID_PUSH，
# 避免一直練 STAGE 4 時忘掉 STAGE 2 的站立抗大推力（實測 model_2200：站立被推 0.6 存活 74%、1.0 只剩 11%）
PUSH_STAND_VEL = float(os.environ.get("KID_PUSH_STAND", _d("KID_PUSH_STAND", PUSH_VEL)))

# 2026-12-09：實機量測控制延遲約 6~9 ms（walking→driver 0.9 + 等迴圈 5.3 + 寫入 0.2），原本 20,40 沒涵蓋 → 下限改 5
_delay = [float(x) for x in os.environ.get("KID_DELAY_MS", "5,40").split(",")]
if len(_delay) == 1:
    _delay *= 2
if len(_delay) != 2 or not 0.0 <= _delay[0] <= _delay[1]:
    raise ValueError(f"KID_DELAY_MS 要寫成「最小,最大」或單一數字（ms），而且 0 ≤ 最小 ≤ 最大，收到 {os.environ.get('KID_DELAY_MS')!r}")
DELAY_MS = tuple(_delay)


def _env_range(name: str, default: str) -> tuple[float, float]:
    v = [float(x) for x in os.environ.get(name, default).split(",")]
    v = v * 2 if len(v) == 1 else v
    if len(v) != 2 or not 0.0 <= v[0] <= v[1]:
        raise ValueError(f"{name} 要寫成「最小,最大」或單一數字，而且 0 ≤ 最小 ≤ 最大，收到 {os.environ.get(name)!r}")
    return tuple(v)


def _env_pos(name: str, default: float) -> float:
    v = float(os.environ.get(name, default))
    if v < 0.0:
        raise ValueError(f"{name} 不能是負的，收到 {v}")
    return v


OBS_DELAY_MS = _env_range("KID_OBS_DELAY_MS", "0,20")
IMU_TILT_DEG = _env_pos("KID_IMU_TILT_DEG", 2.0)
GYRO_BIAS = _env_pos("KID_GYRO_BIAS", 0.03)
JOINT_OFFSET_DEG = _env_pos("KID_JOINT_OFFSET_DEG", 2.0)
COM_CM = _env_pos("KID_COM_CM", 1.5)
# 腿部關節靜摩擦的倍率（乘在 robot_cfg.py LEG_MOTOR 的 friction=0.1669 N·m 上；每台、每顆關節各抽一次）。
# 2026-12-09：BAM m3~m6 的摩擦會隨出力變大（m5 出力 5 N·m 時約多 1 N·m），PhysX 只能設常數 → 用隨機化涵蓋。
# 0.8~3.0 → 約 0.13~0.50 N·m。設成 1 = 不隨機化。
JOINT_FRICTION_SCALE = _env_range("KID_JOINT_FRICTION_SCALE", "0.8,3.0")
# 腿部 armature（轉子反射慣量）的倍率，乘在 robot_cfg.py LEG_MOTOR 的 0.0355354 上（BAM 辨識值；每台、每顆各抽一次）。
# 2026-12-10：範圍是估的，沒有量測依據。設成 1 = 不隨機化。
ARMATURE_SCALE = _env_range("KID_ARMATURE_SCALE", "0.8,1.2")
if ARMATURE_SCALE[0] <= 0.0:
    raise ValueError(f"KID_ARMATURE_SCALE 下限要 > 0，收到 {ARMATURE_SCALE}")
# 電池電壓 [V]（每次 reset 每台抽一次，腿部 12 軸共用）：K、堵轉力矩、無載轉速 × V / 16.5（robot_cfg.LEG_MOTOR_VOLTAGE），D 不變。
# 2026-12-10：4S 鋰電池剛充飽實測 16.5 V；13.2 V = 3.3 V/顆。設成單一數字（例如 16.5）= 固定電壓。
BATTERY_V = _env_range("KID_BATTERY_V", "13.2,16.5")
if BATTERY_V[0] <= 0.0:
    raise ValueError(f"KID_BATTERY_V 要 > 0，收到 {BATTERY_V}")

PUSH_INTERVAL_S = _env_range("KID_PUSH_INTERVAL", "5")
PUSH_GRACE_S = _env_pos("KID_PUSH_GRACE_S", 1.0)
GRACE_SCALE = _env_pos("KID_GRACE_SCALE", 0.2)
if GRACE_SCALE > 1.0:
    raise ValueError(f"KID_GRACE_SCALE 要在 0~1 之間，收到 {GRACE_SCALE}")
STAND_RATIO = _env_pos("KID_STAND_RATIO", _d("KID_STAND_RATIO", 0.2))
MARCH_PROB = _env_pos("KID_MARCH", _d("KID_MARCH", 0.10))
if STAND_RATIO > 1.0:
    raise ValueError(f"KID_STAND_RATIO 要在 0~1 之間，收到 {STAND_RATIO}")

HOLD_SCHEDULE = [
    dict(t=(2.5, 4.0), dir="any", hold_deg=(2.0, 10.0), max_N=30.0, push_s=(0.3, 0.8), hold_s=(1.0, 4.0),
         drop=0.5, release_s=(0.3, 0.8)),
    dict(t=(9.0, 11.0), dir="any", hold_deg=(2.0, 10.0), max_N=30.0, push_s=(0.3, 0.8), hold_s=(1.0, 4.0),
         drop=0.5, release_s=(0.3, 0.8)),
    dict(t=(15.0, 16.0), dir="any", hold_deg=(2.0, 10.0), max_N=30.0, push_s=(0.3, 0.8), hold_s=(1.0, 3.0),
         drop=0.5, release_s=(0.3, 0.8)),
]
HOLD_ON = os.environ.get("KID_HOLD", _d("KID_HOLD", "1")) not in ("", "0")
HOLD_FORCE_SCALE = _env_pos("KID_HOLD_FORCE_SCALE", 1.0)
HOLD_GRACE_S = _env_pos("KID_HOLD_GRACE_S", 1.0)

TERRAIN = os.environ.get("KID_TERRAIN", "flat")
if TERRAIN not in ("flat", "mixed", "steps"):
    raise ValueError(f"KID_TERRAIN 只能是 flat / mixed / steps，收到 {TERRAIN!r}")

# 上下板子：板子高度 STEP_HEIGHT_RANGE（每一列 row 一個高度，從最低到最高線性分佈），板子寬 STEP_WIDTH
STEP_HEIGHT_RANGE = (0.01, 0.03)   # [m] 1 ~ 3 cm
STEP_WIDTH = 0.40                  # [m] 一階（一塊板子）的寬度；一步約 15 cm → 板子上可以踩 2~3 步

KID_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(5.0, 5.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.001,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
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

# KID_TERRAIN=steps：平地 + 上板子 + 下板子 + 隨機高低格子
#   steps_down：中間平台最高，往外每 STEP_WIDTH 低一階（機器人從中間出生 → 往外走是下板子）
#   steps_up  ：反過來，往外走是上板子
#   boards    ：0.45 m 見方的格子，每格高度在 ±h 內隨機（h = 1~1.5 cm → 相鄰兩格高低差 0~3 cm，平均約 1 cm）
KID_STEPS_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(5.0, 5.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.001,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        "steps_down": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.30, step_height_range=STEP_HEIGHT_RANGE, step_width=STEP_WIDTH,
            platform_width=1.0, border_width=0.25,
        ),
        "steps_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.30, step_height_range=STEP_HEIGHT_RANGE, step_width=STEP_WIDTH,
            platform_width=1.0, border_width=0.25,
        ),
        "boards": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.20, grid_width=0.45,
            grid_height_range=(0.01, 0.015), platform_width=1.0,
        ),
    },
)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):

        base_ang_vel = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "imu_ang_vel", "delay_ms": OBS_DELAY_MS, "asset_cfg": IMU},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "imu_gravity", "delay_ms": OBS_DELAY_MS, "asset_cfg": IMU},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "joint_pos", "delay_ms": OBS_DELAY_MS, "asset_cfg": LEGS},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=s2r.DelayedObs, params={"inner": "joint_vel", "delay_ms": OBS_DELAY_MS, "asset_cfg": LEGS},
            noise=Unoise(n_min=-0.3, n_max=0.3),
        )
        actions = ObsTerm(func=mdp.last_action)
        gait_phase = ObsTerm(func=clock.gait_phase)
        standing_mode = ObsTerm(func=clock.standing_mode)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = C.HISTORY_LENGTH

    @configclass
    class CriticCfg(ObsGroup):

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": LEGS})
        actions = ObsTerm(func=mdp.last_action)
        gait_phase = ObsTerm(func=clock.gait_phase)
        standing_mode = ObsTerm(func=clock.standing_mode)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ActionsCfg:
    joint_pos = s2r.OffsetJointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,
        scale=C.ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
    )


# 2026-12-14：前進上限 0.7 → 0.5。GAIT_PERIOD 固定 0.6 s，model_6200 實測指令 0.6 / 0.7 只走到 0.45 / 0.50，
#   追不到的指令只會讓它硬衝（推 ±0.5 時前進 0.6~0.7 倒 7/40，前進 0.2~0.5 倒 4/80）。
_FWD, _LAT = (-0.5, 0.8), (-0.2, 0.2)
_LIN_X, _LIN_Y = (_LAT, _FWD) if C.FORWARD_AXIS == 1 else (_FWD, _LAT)


@configclass
class CommandsCfg:
    base_velocity = MotionModeVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=STAND_RATIO,
        stand_flat_only=True,
        start_stand_range_s=(1.0, 2.0),
        # 2026-12-10：後退要多練 → backward 0.2 → 0.35（各模式機率會自動正規化：合計 1.35 → 後退 26%，原本 17%）
        mode_probs={"forward": 0.3, "backward": 0.3, "lateral": 0.2, "turn": 0.2, "spin": 0.15, "mixed": 0.15,
                    "march": MARCH_PROB},
        forward_range=(0.1, _FWD[1]),
        backward_range=(_FWD[0], -0.1),
        lateral_range=(0.08, _LAT[1]),
        heading_command=False,
        rel_heading_envs=0.0,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=_LIN_X, lin_vel_y=_LIN_Y, ang_vel_z=(-1.0, 1.0)),
    )


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.2}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    # 2026-12-15：側移太慢（model_700 指令 vy −0.2 只走 −0.009）+ 側移時 vx 會漂。
    #   track_lat_vel：只看 vy 的窄 std 追蹤（只在有側移指令時給分）；lateral_fwd_drift：側移時 vx 偏離指令就罰
    track_lat_vel_exp = RewTerm(
        func=clock.track_lat_vel_exp, weight=0.5, params={"command_name": "base_velocity", "std": 0.08}
    )
    lateral_fwd_drift = RewTerm(
        func=clock.lateral_fwd_drift_l2, weight=-20.0, params={"command_name": "base_velocity"}
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    gait_contact = RewTerm(func=clock.feet_contact_schedule, weight=0.18, params={"sensor_cfg": FEET_CONTACT})
    # 2026-12-14：改回 12-10 之前的量法 clock.feet_swing_height_curve_rel（擺動腳 − 另一隻腳的相對高度），
    # 權重 / 目標沿用 −800 / 0.04。離地高度版（mdp/foot_clearance.py，上下板子用）停用，腳底地面掃描也拿掉。
    gait_swing_height = RewTerm(
        func=clock.feet_swing_height_curve_rel,
        weight=-800.0,
        params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET, "target_height": 0.04},
    )

    feet_distance = RewTerm(
        func=clock.feet_distance_signed, weight=0.5, params={"asset_cfg": FEET, "min_dist": 0.093}
    )
    feet_edge_gap = RewTerm(func=foot.FeetEdgeGap, weight=-3.0, params={"asset_cfg": FEET, "min_gap": 0.03})
    base_height = RewTerm(
        func=clock.BaseHeightOverStanceFoot, weight=0.3, params={"asset_cfg": FEET, "target_height": None}
    )
    base_height_low = RewTerm(
        func=posture.BaseHeightLow, weight=-200.0, params={"asset_cfg": FEET, "target_height": None, "tolerance": 0.02}
    )
    stand_still = RewTerm(func=clock.stand_still, weight=-1.0, params={"asset_cfg": LEGS})
    stand_feet_air = RewTerm(func=clock.stand_feet_air, weight=-1.0, params={"sensor_cfg": FEET_CONTACT})
    stand_joint_vel = RewTerm(func=clock.stand_joint_vel_l2, weight=-0.05, params={"asset_cfg": LEGS})
    stand_action = RewTerm(func=clock.stand_action_l2, weight=-0.5)
    stand_action_asym = RewTerm(func=clock.stand_action_asym_l2, weight=-0.5)

    feet_roll = RewTerm(func=foot.FeetRollL2, weight=-5.0, params={"asset_cfg": FEET, "grace_scale": GRACE_SCALE})
    # 2026-12-14：擺動腳 pitch²（所有模式都平行抬腳，不要腳尖朝下戳地）。model_2500 擺動中腳尖平均朝下 ~11°：
    #   0.19 rad² × 一隻腳在擺動 ≈ 0.037 × 10 = 每秒約 −0.37，跟原本 foot_pitch_ref（+0.5）拉得動的量差不多。
    feet_swing_pitch = RewTerm(
        func=foot.FeetSwingPitchL2,
        weight=-10.0,
        params={"asset_cfg": FEET, "sensor_cfg": FEET_CONTACT, "grace_scale": GRACE_SCALE},
    )
    # 2026-12-14：先關閉（原本 weight=0.5）。用 0 不直接刪：tools/gait_logger.py 會 get_term_cfg("foot_pitch_ref")
    foot_pitch_ref = RewTerm(
        func=foot.FootPitchReference,
        weight=0.0,
        params={"asset_cfg": FEET, "knots": foot.PITCH_REF_KNOTS, "sigma": 0.1, "full_speed": 0.3},
    )
    feet_touchdown_chatter = RewTerm(
        func=foot.feet_touchdown_chatter,
        weight=-1.0,
        params={"sensor_cfg": FEET_CONTACT, "min_air_time": 0.1, "ignore_air_time": 0.03},
    )
    feet_both_air = RewTerm(func=foot.feet_both_air, weight=-0.5, params={"sensor_cfg": FEET_CONTACT})

    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    # 2026-12-10：走路左右晃（model_1700 前進 0.3 m/s：roll 峰對峰 17°、roll 角速度 RMS 1.07 rad/s；model_1500 是 10°、0.64）
    # → ang_vel_xy_l2 −0.05 → −0.2、flat_orientation_l2 −1 → −5；ang_vel_xy 改成自己的版本，被推 / 扶著時跟 flat_orientation 一樣放寬
    ang_vel_xy_l2 = RewTerm(func=posture.ang_vel_xy_l2, weight=-0.2, params={"grace_scale": GRACE_SCALE})
    flat_orientation_l2 = RewTerm(func=posture.flat_orientation_l2, weight=-5.0, params={"grace_scale": GRACE_SCALE})
    base_pitch_backward = RewTerm(
        func=posture.base_pitch_backward_l2, weight=-20.0, params={"max_back": -0.03, "grace_scale": GRACE_SCALE}
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.7e-8, params={"asset_cfg": LEGS})
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=-2.0e-6, params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_KNEE)}
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLES)}
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET},
    )
    joint_deviation_hip_yaw = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_YAW)}
    )
    joint_deviation_hip_roll = RewTerm(
        func=clock.joint_deviation_l1_grace,
        weight=-0.5,
        # 2026-12-15：lat_cmd_thresh → 有側移指令時不罰（側移要靠髖 roll 把腳放到旁邊）
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=HIP_ROLL),
            "grace_scale": GRACE_SCALE,
            "lat_cmd_thresh": 0.05,
        },
    )
    swing_hip_roll = RewTerm(
        func=clock.swing_joint_deviation,
        weight=-1.0,
        params={
            "sensor_cfg": FEET_CONTACT,
            "asset_cfg": SceneEntityCfg("robot", joint_names=HIP_ROLL, preserve_order=True),
        },
    )


# 用手推的 event。放在 EventCfg 外面：STAGE 1 / KID_HOLD=0 訓練時關掉，Play 用 PLAY_HOLD 還是能拿來開
HAND_HOLD_TERM = EventTerm(
    func=hold.HandHold,
    mode="interval",
    interval_range_s=(0.0, 0.0),
    params={
        "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),
        "schedule": HOLD_SCHEDULE,
        "force_scale": HOLD_FORCE_SCALE,
        "grace_s": HOLD_GRACE_S,
        "min_stand_s": 1.0,
    },
)


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.1, 1.25),
            "dynamic_friction_range": (0.1, 1.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),
            "mass_distribution_params": (0.0, 0.5),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY_NAME),
            "com_range": {k: (-COM_CM / 100.0, COM_CM / 100.0) for k in ("x", "y", "z")},
        },
    ) if COM_CM > 0.0 else None
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": LEGS,
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # 關節摩擦隨機化（startup：建環境時每台、每顆腿部關節抽一次）。用 scale：
    #   operation="abs" 的話，Isaac Lab 會用同一個範圍另外抽動摩擦和「黏滯摩擦」，黏滯摩擦會多出 0.1~0.5 N·m·s/rad → 不用。
    #   scale 時：靜摩擦、動摩擦（PhysX 實測預設都 = 0.1669）各自乘一個倍率，動摩擦再夾到 ≤ 靜摩擦；
    #   黏滯摩擦預設 0，乘完還是 0（黏滯摩擦已經併在 damping 裡）。2026-12-09 實測 8 台：靜 0.143~0.494、動 0.136~0.485、黏滯 0。
    joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": LEGS,
            "friction_distribution_params": JOINT_FRICTION_SCALE,
            "operation": "scale",
            "distribution": "uniform",
        },
    ) if JOINT_FRICTION_SCALE != (1.0, 1.0) else None

    # 腿部 armature 隨機化（startup，每台、每顆腿部關節抽一次；scale = 乘在 LEG_MOTOR 的 armature 上）。
    # 跟 joint_friction 分開寫：同一個函式只給 armature_distribution_params 時不會動摩擦。腰、手、頭不變。
    joint_armature = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": LEGS,
            "armature_distribution_params": ARMATURE_SCALE,
            "operation": "scale",
            "distribution": "uniform",
        },
    ) if ARMATURE_SCALE != (1.0, 1.0) else None

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.03, 0.03), "velocity_range": (0.0, 0.0)},
    )

    sensor_offsets = EventTerm(
        func=s2r.randomize_sensor_offsets,
        mode="reset",
        params={"imu_tilt_deg": IMU_TILT_DEG, "gyro_bias": GYRO_BIAS, "joint_offset_deg": JOINT_OFFSET_DEG},
    )

    push_robot = EventTerm(
        func=push.push_and_mark,
        mode="interval",
        interval_range_s=PUSH_INTERVAL_S,
        params={
            "velocity_range": {"x": (-PUSH_VEL, PUSH_VEL), "y": (-PUSH_VEL, PUSH_VEL)},
            "stand_velocity_range": {"x": (-PUSH_STAND_VEL, PUSH_STAND_VEL), "y": (-PUSH_STAND_VEL, PUSH_STAND_VEL)},
            "grace_s": PUSH_GRACE_S,
        },
    )

    hand_hold = HAND_HOLD_TERM.copy() if HOLD_ON else None


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=UPPER_BODY_BODIES), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class CurriculumCfg:
    pass


@configclass
class KIDEnvCfg(LocomotionVelocityRoughEnvCfg):

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    kid_contract: dict = C.as_dict()
    kid_stage: int = STAGE          # 會跟著存進 logs/.../params/env.yaml，事後查得到這個 run 是哪個階段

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
        legs.voltage_range = BATTERY_V
        print(f"[KIDEnvCfg] 電池電壓 {BATTERY_V[0]:g}~{BATTERY_V[1]:g} V（KID_BATTERY_V；量測基準 {legs.voltage_ref:g} V）→ "
              f"腿部 K、堵轉、無載轉速 ×{BATTERY_V[0] / legs.voltage_ref:.3f}~{BATTERY_V[1] / legs.voltage_ref:.3f}；"
              f"腿部 armature ×{ARMATURE_SCALE[0]:g}~{ARMATURE_SCALE[1]:g}（KID_ARMATURE_SCALE）")
        print(f"[KIDEnvCfg] sim2real：觀測延遲 {OBS_DELAY_MS[0]:g}~{OBS_DELAY_MS[1]:g} ms（KID_OBS_DELAY_MS）、"
              f"IMU 安裝角 ±{IMU_TILT_DEG:g}°（KID_IMU_TILT_DEG）、陀螺儀零偏 ±{GYRO_BIAS:g} rad/s（KID_GYRO_BIAS）、"
              f"關節零點 ±{JOINT_OFFSET_DEG:g}°（KID_JOINT_OFFSET_DEG）、重心 ±{COM_CM:g} cm（KID_COM_CM）、"
              f"腿部關節靜摩擦 ×{JOINT_FRICTION_SCALE[0]:g}~{JOINT_FRICTION_SCALE[1]:g}（KID_JOINT_FRICTION_SCALE）")
        print(f"[KIDEnvCfg] 訓練階段 STAGE = {STAGE}（env_cfg.py）"
              + (f"：{_STAGE}（同名環境變數優先）" if STAGE else "：不分階段（舊行為）"))
        print(f"[KIDEnvCfg] 推力 走路 ±{PUSH_VEL:g} m/s（KID_PUSH）、站立 ±{PUSH_STAND_VEL:g} m/s（KID_PUSH_STAND）、每 {PUSH_INTERVAL_S[0]:g}~{PUSH_INTERVAL_S[1]:g} s"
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
            self.scene.terrain.terrain_generator = (
                KID_STEPS_TERRAINS_CFG if TERRAIN == "steps" else KID_TERRAINS_CFG
            ).copy()
        self.scene.terrain.max_init_terrain_level = None
        print(f"[KIDEnvCfg] 地形 = {TERRAIN}（KID_TERRAIN；flat = 純平地、mixed = 平地 + 起伏 + 緩坡、"
              f"steps = 平地 + 上下板子 {STEP_HEIGHT_RANGE[0] * 100:g}~{STEP_HEIGHT_RANGE[1] * 100:g} cm）")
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
        self.sim.render_interval = self.decimation * 2   # 畫面 25 fps（每 2 個 policy step 畫一次），GUI 才跟得上即時；不影響物理
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
        self.observations.policy.enable_corruption = False

        v = float(os.environ.get("PLAY_SPEED", 0.0))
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
            if self.events.hand_hold is None:                  # 訓練設定關掉了（STAGE 1 或 KID_HOLD=0）→ Play 自己開
                self.events.hand_hold = HAND_HOLD_TERM.copy()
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
        self.events.push_robot.params["stand_velocity_range"] = {"x": (-push, push), "y": (-push, push)}  # Play 站 / 走同一個力
        if push > 0.0:
            lo, hi = self.events.push_robot.interval_range_s
            print(f"[PLAY_PUSH] 每 {lo:g}~{hi:g} 秒推一次，±{push} m/s（間隔用 KID_PUSH_INTERVAL 改）")