# -*- coding: utf-8 -*-
"""從 Isaac Lab Play 的 env.unwrapped 擷取實際左右腳 pitch、接觸、足端位置與腿關節角度。

此檔是記錄工具，不是 Reward；不改 actor/critic observation，也不改 ONNX 維度。

在官方 play.py 初始化好 env（可經 RslRlVecEnvWrapper 包裝）後：
    from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.tools.gait_logger import GaitCSVLogger
    recorder = GaitCSVLogger(env.unwrapped, "logs/kid_gait.csv")

在 play 迴圈中每次 env.step(actions) 之後：
    recorder.capture()

在 env.close()/simulation_app.close() 之前：
    recorder.close()
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .. import contract as C
from ..env_cfg import FEET, FEET_CONTACT, LEGS
from ..mdp.gait_clock import _in_contact, leg_phase


class GaitCSVLogger:
    """單一指定 env 的 gait CSV（預設記錄 env 0，每個 policy step 記一列）。"""

    def __init__(self, env, path: str = "logs/kid_gait.csv", env_index: int = 0):
        self.env = env
        self.env_index = env_index
        if not (0 <= env_index < env.num_envs):
            raise ValueError(f"env_index 必須在 [0, {env.num_envs})")
        self.feet = FEET.copy()
        self.feet_contact = FEET_CONTACT.copy()
        self.legs = LEGS.copy()
        for cfg in (self.feet, self.feet_contact, self.legs):
            cfg.resolve(env.scene)
        self.robot = env.scene["robot"]
        # 重用 Reward 當時校正好的腳掌 link 前向軸，避免誤用 base Euler pitch。
        term_cfg = env.reward_manager.get_term_cfg("foot_pitch_ref")
        self.pitch_term = term_cfg.func
        self.full_speed = term_cfg.params.get("full_speed", 0.3)
        self.joint_names = [self.robot.joint_names[i] for i in self.legs.joint_ids]
        cols = [
            "time_s", "episode_step", "cmd_forward_mps", "cmd_lateral_mps", "cmd_yaw_rps",
        ]
        for side in ("left", "right"):
            cols.extend([
                f"{side}_phase", f"{side}_pitch_ref_rad", f"{side}_pitch_actual_rad",
                f"{side}_contact", f"{side}_foot_world_z_m",
                f"{side}_foot_rel_height_m", f"{side}_foot_forward_base_m",
                f"{side}_foot_lateral_base_m", f"{side}_foot_z_base_m",
            ])
        cols.extend([f"joint_{n}_rad" for n in self.joint_names])
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.file = p.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=cols)
        self.writer.writeheader()
        self.sample_count = 0

    @torch.no_grad()
    def capture(self):
        env = self.env
        i = self.env_index
        robot = self.robot
        phases = leg_phase(env)[i].detach().cpu().tolist()
        pitch, _ = self.pitch_term._tilt(robot, self.feet, env_ids=slice(i, i + 1))
        actual_pitch = pitch[0].detach().cpu().tolist()
        ref_pitch = self.pitch_term.reference(env, self.full_speed)[i].detach().cpu().tolist()
        in_contact = _in_contact(env, self.feet_contact)[i].detach().cpu().tolist()

        xyz_world = robot.data.body_pos_w[i, self.feet.body_ids, :]
        base_pos = robot.data.root_pos_w[i]
        base_quat = yaw_quat(robot.data.root_quat_w[i:i + 1]).expand(2, 4)
        # 先扣機身位置，再只扣除 yaw 旋轉：前方 / 左方由 contract.FORWARD_AXIS 決定（URDF：+X 前、+Y 左）。
        xyz_base = quat_apply_inverse(base_quat, xyz_world - base_pos)
        wz = xyz_world[:, 2].detach().cpu().tolist()
        xb = xyz_base.detach().cpu().tolist()
        q = robot.data.joint_pos[i, self.legs.joint_ids].detach().cpu().tolist()
        cmd = env.command_manager.get_command("base_velocity")[i].detach().cpu().tolist()

        row = {
            "time_s": round(self.sample_count * env.step_dt, 6),
            "episode_step": int(env.episode_length_buf[i].item()),
            "cmd_forward_mps": C.FORWARD_SIGN * cmd[C.FORWARD_AXIS],
            "cmd_lateral_mps": -C.FORWARD_SIGN * cmd[0] if C.FORWARD_AXIS == 1 else cmd[1],
            "cmd_yaw_rps": cmd[2],
        }
        for j, side in enumerate(("left", "right")):
            row.update({
                f"{side}_phase": phases[j],
                f"{side}_pitch_ref_rad": ref_pitch[j],
                f"{side}_pitch_actual_rad": actual_pitch[j],
                f"{side}_contact": int(in_contact[j]),
                f"{side}_foot_world_z_m": wz[j],
                f"{side}_foot_rel_height_m": wz[j] - wz[1-j],
                f"{side}_foot_forward_base_m": C.FORWARD_SIGN * xb[j][C.FORWARD_AXIS],
                f"{side}_foot_lateral_base_m": -xb[j][0] if C.FORWARD_AXIS == 1 else xb[j][1],
                f"{side}_foot_z_base_m": xb[j][2],
            })
        row.update({f"joint_{n}_rad": v for n, v in zip(self.joint_names, q)})
        self.writer.writerow(row)
        self.sample_count += 1
        if self.sample_count % 50 == 0:
            self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.flush()
            self.file.close()
