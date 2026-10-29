# -*- coding: utf-8 -*-
"""
delayed_motor.py —— DCMotor + 控制延遲
======================================

為什麼要自己寫：Isaac Lab 有 DelayedPDActuator，但它是「理想 PD」（任何轉速都能出滿力矩），
KID 用的是 DCMotor（力矩隨轉速下降，見 robot_cfg.py）。兩個都要 → 照 DelayedPDActuator 的寫法
（isaaclab/actuators/actuator_pd.py）把延遲緩衝加到 DCMotor 上。

延遲模擬什麼：實機 policy 算出目標角 → Sync Write → 馬達韌體真的開始追，中間有一段時間；
模擬裡沒有延遲的話，目標角在同一個物理步就生效，policy 會習慣「下指令馬上有反應」。

怎麼做：每個物理步把「目標角」推進環形緩衝，實際送給 PD 的是 N 個物理步以前的目標角。
  * N 以物理步為單位（sim.dt = 0.0025 s → 解析度 2.5 ms；8 步 = 20 ms = 1 個 policy step）
  * 每次 reset 時每台機器人在 [min_delay, max_delay] 之間重新抽一個 N（固定整個 episode）
  * 延遲只作用在「下指令」這一端；觀測（IMU、關節角）沒有延遲
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions


class DelayedDCMotor(DCMotor):
    """DCMotor，目標角 / 速度 / 力矩指令延遲 min_delay ~ max_delay 個物理步才生效。"""

    cfg: DelayedDCMotorCfg

    def __init__(self, cfg: DelayedDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        if not 0 <= cfg.min_delay <= cfg.max_delay:
            raise ValueError(f"[DelayedDCMotor] 需要 0 ≤ min_delay ≤ max_delay，收到 {cfg.min_delay}, {cfg.max_delay}")
        # 三種指令各一個環形緩衝（KID 只用位置，速度 / 力矩指令是 0，一起延遲比較不會出錯）
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        n = self._num_envs if env_ids is None or env_ids == slice(None) else len(env_ids)
        # 每台重新抽一個延遲步數（整個 episode 固定）
        lags = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (n,), dtype=torch.int, device=self._device)
        for buf in (self.positions_delay_buffer, self.velocities_delay_buffer, self.efforts_delay_buffer):
            buf.set_time_lag(lags, env_ids)
            buf.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # 先把指令換成「N 步以前的指令」，再照一般 DCMotor 算力矩（含力矩-轉速曲線）
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    """DCMotorCfg + 延遲範圍（單位：物理步，不是秒；env_cfg.py 會從 KID_DELAY_MS 換算）。"""

    class_type: type = DelayedDCMotor

    min_delay: int = 0
    """最少延遲幾個物理步。"""

    max_delay: int = 0
    """最多延遲幾個物理步。"""
