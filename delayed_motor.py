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

電池電壓（2026-12-10）：Dynamixel 位置模式輸出的是 PWM（佔空比），不會補償電壓 → 電池一掉電：
  * K（PWM/誤差 × 電壓 → 力矩）、堵轉力矩、無載轉速都跟電壓成正比
  * D（= 堵轉 / 無載，反電動勢）不變
  只隨機 K 的話，轉速-力矩曲線還停在滿電；擺腿這種高速區真正卡住的是曲線，不是 effort_limit。
  做法：每次 reset 時每台機器人抽一個電壓 V ∈ voltage_range（整台 12 軸同一顆電池 → 同一個值，整個 episode 固定），
  s = V / voltage_ref，K、saturation_effort、velocity_limit 都乘 s；effort_limit 不變（本來就是保守的上限）。
  K 乘 s 的做法：把目標角換成 q + s·(q_des − q)，PD 算出來就是 K·s·(q_des − q)，
  不用去動 self.stiffness（它在 startup 已經被 actuator_gains 隨機化過）。
  電流大時電池內阻造成的瞬間壓降沒有模擬。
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
        # 電池電壓倍率 s = V / voltage_ref，(N, 1)，整台機器人 12 軸共用；voltage_range = None 時固定 1
        if cfg.voltage_range is not None:
            lo, hi = cfg.voltage_range
            if not 0.0 < lo <= hi or cfg.voltage_ref <= 0.0:
                raise ValueError(f"[DelayedDCMotor] 需要 0 < 最低電壓 ≤ 最高電壓、voltage_ref > 0，"
                                 f"收到 voltage_range={cfg.voltage_range}、voltage_ref={cfg.voltage_ref}")
        self.voltage_scale = torch.ones(self._num_envs, 1, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        n = self._num_envs if env_ids is None or env_ids == slice(None) else len(env_ids)
        # 每台重新抽一個延遲步數（整個 episode 固定）
        lags = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (n,), dtype=torch.int, device=self._device)
        for buf in (self.positions_delay_buffer, self.velocities_delay_buffer, self.efforts_delay_buffer):
            buf.set_time_lag(lags, env_ids)
            buf.reset(env_ids)
        # 每台重新抽一個電池電壓（整個 episode 固定）
        if self.cfg.voltage_range is not None:
            lo, hi = self.cfg.voltage_range
            v = lo + (hi - lo) * torch.rand(n, 1, device=self._device)
            self.voltage_scale[slice(None) if env_ids is None else env_ids] = v / self.cfg.voltage_ref

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # 先把指令換成「N 步以前的指令」，再照一般 DCMotor 算力矩（含力矩-轉速曲線）
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        if self.cfg.voltage_range is not None:
            # K ∝ 電壓：目標角換成 q + s·(q_des − q) → PD 的位置項 = K·s·(q_des − q)；D 項不變
            control_action.joint_positions = joint_pos + self.voltage_scale * (control_action.joint_positions - joint_pos)
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        """= DCMotor._clip_effort，但堵轉力矩、無載轉速都乘電壓倍率 s（每台不同）。s = 1 時跟原版完全相同。"""
        if self.cfg.voltage_range is None:
            return super()._clip_effort(effort)
        sat = self._saturation_effort * self.voltage_scale              # (N, 1) 堵轉力矩
        v0 = self.velocity_limit * self.voltage_scale                    # (N, J) 無載轉速
        vel_at_lim = v0 * (1.0 + self.effort_limit / sat)                # 曲線在第 2、4 象限碰到 effort_limit 的轉速
        self._joint_vel[:] = torch.clip(self._joint_vel, min=-vel_at_lim, max=vel_at_lim)
        max_effort = torch.clip(sat * (1.0 - self._joint_vel / v0), max=self.effort_limit)
        min_effort = torch.clip(sat * (-1.0 - self._joint_vel / v0), min=-self.effort_limit)
        return torch.clip(effort, min=min_effort, max=max_effort)


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    """DCMotorCfg + 延遲範圍（單位：物理步，不是秒；env_cfg.py 會從 KID_DELAY_MS 換算）。"""

    class_type: type = DelayedDCMotor

    min_delay: int = 0
    """最少延遲幾個物理步。"""

    max_delay: int = 0
    """最多延遲幾個物理步。"""

    voltage_ref: float = 1.0
    """saturation_effort / velocity_limit / stiffness 是在幾伏特量的 [V]（robot_cfg.LEG_MOTOR_VOLTAGE）。"""

    voltage_range: tuple[float, float] | None = None
    """每次 reset 抽的電池電壓範圍 [V]（最低, 最高）。None = 不隨機化（永遠 = voltage_ref）。env_cfg.py 依 KID_BATTERY_V 設定。"""
