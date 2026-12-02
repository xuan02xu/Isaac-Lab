# -*- coding: utf-8 -*-
"""
hold_metrics.py —— preview_hold.py 用的量測（純 torch + isaaclab.utils.math，可以離線測試）
==========================================================================================

1. 腳底四個角離地多高（腳跟有沒有抬起來）
   腳掌外框的 8 個角來自 FeetEdgeGap（建環境時從 USD 讀的，腳掌 link 座標）。
   站姿時世界 z 最低的 4 個角 = 腳底的 4 個角。每個角再依「在腳掌中心的前 / 後、外 / 內」取名：
       尖外 尖內 跟外 跟內      （外 = 離身體中線比較遠的那一邊）
   每次開始推的時候記下這 4 個角的高度，之後「離地 = 現在高度 − 那時的高度」。

2. 往推的方向多斜了幾度（有正負號）
   不假設軀幹 link 的哪一軸朝上（CAD 匯出的座標軸不一定是直的）：
       Δq = q_現在 ⊗ q_推之前⁻¹       （從推之前到現在，世界座標裡轉了多少）
       v  = Δq 轉世界 +Z               （原本朝上的方向現在指向哪）
       斜 = atan2(v 在推的方向上的分量, v_z)   > 0 = 往推的方向倒
"""

from __future__ import annotations

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul, yaw_quat

__all__ = ["sole_corner_ids", "corner_labels", "corner_heights", "tilt_toward_deg"]


def _corners_world(corners_b: torch.Tensor, foot_q: torch.Tensor, foot_p: torch.Tensor) -> torch.Tensor:
    """腳掌外框角點 → 世界座標。corners_b (2, K, 3)、foot_q (N, 2, 4)、foot_p (N, 2, 3) → (N, 2, K, 3)。"""
    n, k = foot_q.shape[0], corners_b.shape[1]
    c = corners_b.unsqueeze(0).expand(n, 2, k, 3)
    q = foot_q.unsqueeze(2).expand(n, 2, k, 4)
    return quat_apply(q.reshape(-1, 4), c.reshape(-1, 3)).view(n, 2, k, 3) + foot_p.unsqueeze(2)


def sole_corner_ids(corners_b: torch.Tensor, foot_q: torch.Tensor, foot_p: torch.Tensor) -> torch.Tensor:
    """站姿時每隻腳世界 z 最低的 4 個角的索引。foot_q / foot_p 給一台（(2, 4) / (2, 3)）。回傳 (2, 4) long。"""
    cw = _corners_world(corners_b, foot_q.unsqueeze(0), foot_p.unsqueeze(0))[0]       # (2, 8, 3)
    return cw[..., 2].argsort(dim=1)[:, :4]


def corner_labels(corners_b, sole_ids, foot_q, foot_p, root_q, fwd_b, left_b) -> list[list[str]]:
    """每隻腳 4 個腳底角的名字（尖外 / 尖內 / 跟外 / 跟內）。只用一台站姿的資料。

    foot_q (2, 4)、foot_p (2, 3)、root_q (4,)、fwd_b / left_b：機身座標的前方 / 左方單位向量 (3,)
    """
    cw = _corners_world(corners_b, foot_q.unsqueeze(0), foot_p.unsqueeze(0))[0]       # (2, 8, 3)
    yq = yaw_quat(root_q.unsqueeze(0))[0]
    labels = []
    for f in range(2):                                                                 # 0 = 左腳、1 = 右腳
        pts = cw[f, sole_ids[f]]                                                       # (4, 3)
        rel = quat_apply_inverse(yq.expand(4, 4), pts - pts.mean(0, keepdim=True))     # 腳掌中心為原點，只有 yaw 的機身座標
        fwd = rel @ fwd_b
        side = rel @ left_b * (1.0 if f == 0 else -1.0)                                # > 0 = 往外（左腳往左、右腳往右）
        labels.append([("尖" if a > 0 else "跟") + ("外" if b > 0 else "內") for a, b in zip(fwd.tolist(), side.tolist())])
    return labels


def corner_heights(corners_b, sole_ids, foot_q, foot_p) -> torch.Tensor:
    """每隻腳 4 個腳底角的世界 z。foot_q (N, 2, 4)、foot_p (N, 2, 3) → (N, 2, 4)。"""
    cw = _corners_world(corners_b, foot_q, foot_p)                                     # (N, 2, 8, 3)
    idx = sole_ids.to(cw.device).view(1, 2, 4, 1).expand(cw.shape[0], 2, 4, 3)
    return cw.gather(2, idx)[..., 2]


def tilt_toward_deg(q_now: torch.Tensor, q_ref: torch.Tensor, dir_xy: torch.Tensor) -> torch.Tensor:
    """從 q_ref 到 q_now，原本朝上的方向往 dir_xy 倒了幾度（有正負號）。(N, 4)、(N, 4)、(N, 2) → (N,)。"""
    dq = quat_mul(q_now, quat_inv(q_ref))
    z = torch.zeros(q_now.shape[0], 3, device=q_now.device)
    z[:, 2] = 1.0
    v = quat_apply(dq, z)
    along = (v[:, :2] * dir_xy).sum(dim=1)
    return torch.rad2deg(torch.atan2(along, v[:, 2]))
