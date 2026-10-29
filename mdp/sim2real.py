# -*- coding: utf-8 -*-
"""
sim2real.py —— 縮小模擬與實機差距的隨機化（2026-10-20）
=========================================================

模擬裡 policy 看到的是「剛體的真值」：沒有延遲、IMU 裝得完全正、編碼器零點完全準。
實機都不是這樣 → 訓練時把這些誤差隨機加進去，policy 才不會依賴「完美感測器」。

    觀測延遲      DelayedObs                 IMU、關節角 / 速度晚 0~20 ms 才被 policy 看到
    IMU 安裝偏差  imu_ang_vel / imu_gravity  IMU 座標相對 base_link 歪幾度 + 陀螺儀零偏
    關節零點偏移  joint_pos_rel_offset +     每顆馬達的「以為的角度」跟真實角度差一個固定值
                  OffsetJointPositionAction  （下指令和讀角度都差同一個值，跟實機校正誤差一樣）
    重心隨機      env_cfg 直接用 Isaac Lab 的 randomize_rigid_body_com

偏差（IMU、關節零點）在每次 reset 時由 randomize_sensor_offsets 重新抽，整個 episode 固定。
存在 env 上的 _kid_sim2real（SimpleNamespace），觀測和動作都從這裡讀；還沒抽過之前（建環境時
manager 先算一次觀測量維度）一律當成 0。

只有 actor（policy 群組）會經過這些誤差；critic 照樣看真值（它只在訓練時用）。
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import Imu
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz

from .. import contract as C

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg

__all__ = [
    "randomize_sensor_offsets",
    "imu_ang_vel",
    "imu_gravity",
    "joint_pos_rel_offset",
    "DelayedObs",
    "OffsetJointPositionAction",
    "OffsetJointPositionActionCfg",
]

_ATTR = "_kid_sim2real"


def _state(env: ManagerBasedEnv) -> SimpleNamespace:
    """每台機器人目前的感測器偏差。第一次用到時建立，全部是 0（= 沒有偏差）。"""
    st = getattr(env, _ATTR, None)
    if st is None:
        n, dev = env.num_envs, env.device
        st = SimpleNamespace(
            imu_quat=torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).repeat(n, 1),   # IMU 相對 base_link 的旋轉
            gyro_bias=torch.zeros(n, 3, device=dev),                                 # 陀螺儀零偏 [rad/s]
            joint_offset=torch.zeros(n, len(C.LEG_JOINT_NAMES), device=dev),        # 真實角 − 馬達以為的角 [rad]
        )
        setattr(env, _ATTR, st)
    return st


# =============================================================================
# reset 事件：重新抽偏差
# =============================================================================
def randomize_sensor_offsets(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    imu_tilt_deg: float = 0.0,
    gyro_bias: float = 0.0,
    joint_offset_deg: float = 0.0,
):
    """每次 reset 時，替這些機器人重新抽 IMU 安裝角、陀螺儀零偏、關節零點偏移（均勻分布 ±範圍）。

    imu_tilt_deg     : IMU 繞 x / y / z 各歪 ±這麼多度。IMU 是相對模式（/sensorset reset 時歸零），
                       歸零時機器人沒站直、或 IMU 本身裝歪，重力方向就會偏一個固定角度。
    gyro_bias        : 陀螺儀零偏 ±rad/s（溫度飄移、出廠誤差）。
    joint_offset_deg : 每顆腿部馬達的零點偏 ±這麼多度（STAND_TICKS 量測誤差、齒輪背隙停的位置）。
    """
    st = _state(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    k, dev = len(env_ids), env.device

    def uni(shape, r):
        return (torch.rand(shape, device=dev) * 2.0 - 1.0) * r

    e = uni((k, 3), math.radians(imu_tilt_deg))
    st.imu_quat[env_ids] = quat_from_euler_xyz(e[:, 0], e[:, 1], e[:, 2])
    st.gyro_bias[env_ids] = uni((k, 3), gyro_bias)
    st.joint_offset[env_ids] = uni((k, st.joint_offset.shape[1]), math.radians(joint_offset_deg))


# =============================================================================
# 有偏差的感測器（DelayedObs 的 inner 用）
# =============================================================================
def imu_ang_vel(env, asset_cfg=SceneEntityCfg("imu")):
    """IMU 陀螺儀：WaistLink 上的 IMU 角速度（IMU 座標），轉到歪掉的安裝角，再加零偏。(N, 3) rad/s"""
    imu = env.scene[asset_cfg.name]
    st = _state(env)
    return quat_apply_inverse(st.imu_quat, imu.data.ang_vel_b) + st.gyro_bias


def imu_gravity(env, asset_cfg=SceneEntityCfg("imu")):
    """IMU 姿態算的重力方向（IMU 座標），轉到歪掉的安裝角。(N, 3) 單位向量"""
    imu = env.scene[asset_cfg.name]
    return quat_apply_inverse(_state(env).imu_quat, imu.data.projected_gravity_b)

def joint_pos_rel_offset(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """馬達「以為」的關節角 − 站姿 = 真實角 − 零點偏移 − 站姿。(N, 12) rad

       asset_cfg 的關節順序必須 = contract.LEG_JOINT_NAMES（preserve_order=True），偏移才對得上。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    rel = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    return rel - _state(env).joint_offset


def _joint_vel_rel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """關節速度（零點偏移不影響速度）。(N, 12) rad/s"""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    return asset.data.joint_vel[:, ids] - asset.data.default_joint_vel[:, ids]


# DelayedObs 的 inner 用名字（字串）指定：callable 放在 params 裡，存成 env.yaml / hydra 轉換時不保險
_INNER = {
    "imu_ang_vel": imu_ang_vel,
    "imu_gravity": imu_gravity,
    "joint_pos": joint_pos_rel_offset,
    "joint_vel": _joint_vel_rel,
}
# 這兩個 inner 要讀 IMU 感測器（scene 裡的 ImuCfg），不能讀 robot（base_link）
_IMU_INNERS = ("imu_ang_vel", "imu_gravity")


# =============================================================================
# 觀測延遲
# =============================================================================
class DelayedObs(ManagerTermBase):
    """把 inner 算出來的觀測延遲 delay_ms 再給 policy（每次 reset 每台在範圍內重抽一個延遲）。

    做法：保留最近幾個 policy step 的值，延遲不是 20 ms 的整數倍時在相鄰兩步之間線性內插
    （例如 7 ms = 這一步 × 0.65 + 上一步 × 0.35）。reset 後的頭幾步，緩衝裡全部填這一步的值。

    參數（params）：
        inner     : _INNER 的名字（"imu_ang_vel" / "imu_gravity" / "joint_pos" / "joint_vel"）
        delay_ms  : (最小, 最大) 延遲 [ms]
        asset_cfg : 傳給 inner（關節要用 LEGS，順序 = contract）
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        name = cfg.params["inner"]
        if name not in _INNER:
            raise ValueError(f"[DelayedObs] inner 只能是 {sorted(_INNER)}，收到 {name!r}")
        # IMU 類的 inner：asset_cfg 一定要指到 IMU 感測器。
        #   沒帶的話 __call__ 的預設是 SceneEntityCfg("robot") → imu_gravity 會默默讀到 base_link 的
        #   projected_gravity_b（ArticulationData 也有這個屬性，不會報錯）→ 建環境時就擋下來。
        if name in _IMU_INNERS:
            ac = cfg.params.get("asset_cfg")
            src = env.scene[ac.name] if ac is not None and ac.name in env.scene.keys() else None
            if not isinstance(src, Imu):
                raise ValueError(
                    f"[DelayedObs] inner={name!r} 要讀 IMU 感測器：params 要帶 asset_cfg=SceneEntityCfg(\"imu\")，"
                    f"而且 scene 裡要有 ImuCfg。現在 asset_cfg={getattr(ac, 'name', None)!r}，"
                    f"指到的是 {type(src).__name__}"
                )
        lo, hi = cfg.params.get("delay_ms", (0.0, 0.0))
        if not 0.0 <= lo <= hi:
            raise ValueError(f"[DelayedObs] delay_ms 要 0 ≤ 最小 ≤ 最大，收到 {(lo, hi)}")
        self._lo, self._hi = lo / 1000.0 / env.step_dt, hi / 1000.0 / env.step_dt   # 換成 policy step（小數）
        self._len = max(2, int(math.ceil(self._hi)) + 1)       # 緩衝要存幾步（內插需要多 1 步）
        self._buf = None                                       # (N, len, D)，[:, 0] = 最新；第一次呼叫時建立
        self._lag = torch.zeros(self.num_envs, device=self.device)
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        n = self.num_envs if env_ids is None else len(env_ids)
        self._lag[ids] = torch.empty(n, device=self.device).uniform_(self._lo, self._hi)
        self._fresh[ids] = True                                # 下一次呼叫時用新值填滿緩衝

    def __call__(
        self,
        env: ManagerBasedEnv,
        inner: str,
        delay_ms: tuple[float, float] = (0.0, 0.0),
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        v = _INNER[inner](env, asset_cfg=asset_cfg)            # (N, D) 這一步的值
        if self._buf is None:
            self._buf = v.unsqueeze(1).repeat(1, self._len, 1)
        else:
            self._buf = torch.roll(self._buf, shifts=1, dims=1)
            self._buf[:, 0] = v
        if self._fresh.any():                                  # 剛 reset 的 env：緩衝全部填這一步的值
            self._buf[self._fresh] = v[self._fresh].unsqueeze(1).expand(-1, self._len, -1)
            self._fresh[:] = False
        i0 = torch.floor(self._lag).long().clamp(max=self._len - 2)
        frac = (self._lag - i0).unsqueeze(1)                   # (N, 1)
        rows = torch.arange(self.num_envs, device=self.device)
        return self._buf[rows, i0] * (1.0 - frac) + self._buf[rows, i0 + 1] * frac


# =============================================================================
# 動作：關節零點偏移
# =============================================================================
class OffsetJointPositionAction(JointPositionAction):
    """JointPositionAction + 關節零點偏移：真實的目標角 = policy 的目標角 + 偏移。

    跟 joint_pos_rel_offset 是同一個偏移：馬達以為自己在 q，實際在 q + offset —— 下指令和讀角度都錯同一個值，
    就是實機 STAND_TICKS 量歪的情況。processed_actions 不含偏移（= policy 以為的目標角，play.py 送刻度用這個）。
    joint_names 的順序必須 = contract.LEG_JOINT_NAMES（preserve_order=True）。
    """

    def apply_actions(self):
        target = self.processed_actions
        st = getattr(self._env, _ATTR, None)
        if st is not None:
            target = target + st.joint_offset
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)


@configclass
class OffsetJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = OffsetJointPositionAction
