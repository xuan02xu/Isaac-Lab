# -*- coding: utf-8 -*-
"""
posture.py —— 機身姿態的 reward
===============================

base_pitch_backward_l2：只罰「後仰」，不罰前傾。
flat_orientation_l2   ：內建的同名函式 + 被手扶著時不罰（2026-10-29，mdp/hand_hold.py）。
兩項都在剛被推過時乘 grace_scale（2026-11-02，KID_GRACE_SCALE，gait_clock.posture_scale）。
BaseHeightLow         ：機身比站姿低超過 tolerance 的部分取平方（只罰蹲太低）。

為什麼不用內建的 flat_orientation_l2：它罰 (重力在機身 xy 的分量)²，前傾後仰一樣罰，而且很弱 ——
2026-10-09 model_2099 走 0.3 m/s 時機身平均後仰 7.3°（3.7~9.6°），flat_orientation_l2（−1.0）每步只扣 0.016。
想要的是「直立或稍微前傾」，所以只罰後仰這一邊。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .. import contract as C
from .gait_clock import BaseHeightOverStanceFoot, posture_scale

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["ang_vel_xy_l2", "base_pitch_backward_l2", "flat_orientation_l2", "BaseHeightLow"]


def base_pitch_backward_l2(
    env: ManagerBasedRLEnv,
    max_back: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    grace_scale: float = 1.0,
) -> torch.Tensor:
    """機身後仰角超過 max_back 的部分，取平方（權重給負值）。

    後仰角 = 機身前方軸往上翹的角度 [rad]，> 0 = 後仰、< 0 = 前傾。
    重力在機身座標的前方分量 g_fwd = −sin(後仰角)（後仰時前方軸朝上，跟重力反向）→ 後仰角 = asin(−g_fwd)。

    max_back < 0 → 要求稍微前傾。例如 −0.03：前傾 1.7° 以內也開始罰，L2 在 0 附近梯度很小，
    門檻設在 0 的話 policy 會停在後仰 2~3° 左右。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # 重力（單位向量）在機身座標的「前方」分量；乘 FORWARD_SIGN 讓前方是 −Y 的機器人也適用
    g_fwd = asset.data.projected_gravity_b[:, C.FORWARD_AXIS] * C.FORWARD_SIGN
    back = torch.asin((-g_fwd).clamp(-1.0, 1.0))                  # clamp 防浮點誤差讓 asin 超出定義域
    pen = torch.square((back - max_back).clamp(min=0.0))          # 只留「比門檻更後仰」的部分
    # 被手往後推著 / 剛放手（mdp/hand_hold.py）→ 不罰：後仰是手造成的，罰了只會教它跟手對抗
    # 剛被推過（push_robot）→ ×grace_scale：跨步時機身會晃，照罰會壓住跨步
    return pen * posture_scale(env, grace_scale)


def flat_orientation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    grace_scale: float = 1.0,
) -> torch.Tensor:
    """= Isaac Lab 內建的 flat_orientation_l2（重力在機身 xy 的分量²），但被手扶著 / 剛放手時不罰、剛被推過乘 grace_scale。"""
    asset: Articulation = env.scene[asset_cfg.name]
    pen = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    return pen * posture_scale(env, grace_scale)



def ang_vel_xy_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    grace_scale: float = 1.0,
) -> torch.Tensor:
    """= Isaac Lab 內建的 ang_vel_xy_l2（機身 roll / pitch 角速度²），倍率跟 flat_orientation_l2 一樣用 posture_scale：
    被手扶著 / 剛放手時不罰、剛被推過乘 grace_scale（2026-12-10：權重加重後，不要妨礙被推時跨步救平衡）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    pen = torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)
    return pen * posture_scale(env, grace_scale)

class BaseHeightLow(BaseHeightOverStanceFoot):
    """機身比站姿低超過 tolerance 的部分取平方（權重給負值）。比站姿高不罰。

    高度跟目標值的量法都跟 BaseHeightOverStanceFoot 一樣（base − 支撐腳腳掌原點，目標在建環境時自動量）。

    為什麼另外加這一項：BaseHeightOverStanceFoot 是 exp(−|誤差| × 25)，會飽和 ——
    低 4.5 cm 已經扣掉 0.25（滿分 0.3），再低也只多扣一點點。2026-10-09 model_3098 實測：
    前進低 45 mm、平移 / 原地轉低 80 mm、後退低 120 mm（膝 103°、髖 −90°，半蹲著走），
    大腿力矩還會碰到 8 N·m 上限。平方懲罰越低罰越重，不會飽和。

    參數（params）：
        asset_cfg     : body_names = 兩隻腳 [左, 右]，preserve_order=True
        target_height : None = 自動量（預設）
        tolerance     : 低於目標這麼多以內不罰 [m]
    """

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        target_height: float | None = None,
        tolerance: float = 0.02,
    ) -> torch.Tensor:
        # target_height 參數只在 __init__ 用（None = 自動量）；這裡用量好的 self.target_height
        base_h = self.stance_height(env, asset_cfg)                                   # (N,) 目前高度
        return torch.square((self.target_height - tolerance - base_h).clamp(min=0.0))  # 只罰「低太多」
