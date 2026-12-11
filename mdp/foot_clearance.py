# -*- coding: utf-8 -*-
"""
foot_clearance.py —— 擺動腳的「離地高度」（2026-12-10，為了上下板子）
======================================================================

舊版 gait_clock.feet_swing_height_curve_rel 量「擺動腳 link 原點 − 另一隻腳 link 原點」。
平地上這就等於離地高度，但上下板子時兩隻腳站在不同高度：
    上板子：擺動腳要落在高 h 的板子上 → 擺動末段（目標 0）舊版看到 +h → 被罰，學成不敢踩上去
    下板子：反過來看到 −h → 被罰，學成不敢踩下去

這裡改成真正的離地高度：
    離地高度 = min over 射線（那一點的鞋底高度 − 那一點的地面高度）= 腳掌離地面最近的垂直距離

  鞋底：腳掌外框的底面（建環境時從 USD 讀，跟 foot_orientation.FeetEdgeGap 同一個方法），跟著腳掌傾斜。
        2026-12-10 Isaac 實測：外框 link 座標 x −0.025~0.078、y 寬 0.070、z −0.0356~0.0025；
        站穩時外框最低角 z = 0.0000（link 原點 0.0356）→ 外框底面就是鞋底，站著時離地高度 = 0。
  地面：每隻腳一個 RayCaster（foot_scanner_cfg），在腳掌附近打一格 8 × 6 = 48 條垂直往下的射線。
        腳掌一半懸在板子邊緣時，懸空那一半的射線打到低的那層、另一半打到高的那層，逐點比較 → 取最近的。
        射線從 link 原點上方 FOOT_SCAN_START（20 cm，世界座標垂直）開始打，不會從板子裡面開始。
  比較的點：(1) 落在腳掌外框裡的射線；(2) 鞋底 4 個底角（地面高度用最近 4 條射線，4 條一致才算）。
        RayCaster 的 offset 跟掃描格在 ray_alignment="yaw" 時只跟著 yaw 轉（ray_caster.py:224，2026-12-10 實測），
        不會跟著腳掌 pitch / roll 移動 → 掃描格做得比腳掌大，再用外框篩選；底角補上格點蓋不到的腳尖 / 腳跟邊緣
        （平地上底角 = 「外框最低角 − 地面」，完全準確）。
        RayCaster 只打地形（/World/ground），不會打到機器人自己。

只用在 reward（特權資訊），policy 的觀測沒有變 → 舊的 .pt 可以接續。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import RayCasterCfg
from isaaclab.sensors.ray_caster import patterns
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .gait_clock import GAIT_OFFSET, GAIT_PERIOD, STANCE_RATIO, leg_phase, push_grace, swing_height_reference

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg
    from isaaclab.sensors import RayCaster

__all__ = [
    "FOOT_SCANNER_NAMES",
    "FootGridPatternCfg",
    "foot_scanner_cfg",
    "FeetSwingClearance",
]

# =============================================================================
# 腳底地面掃描（RayCaster）
# =============================================================================
# 腳掌外框中心（link 座標，左腳；右腳 y 取負）。2026-12-10 Isaac 實測外框：
#   x −0.02485 ~ 0.07815 → 中心 0.0267；左 y −0.0315 ~ 0.0385 → 中心 +0.0035（右腳 −0.0385 ~ 0.0315）
#   link 的 x 軸 = 前方、站穩時 z 軸朝上（同一次實測）
FOOT_SCAN_CENTER = (0.0267, 0.0035)
# 掃描格 長（前後）× 寬 [m]，比外框（0.103 × 0.070）大：腳掌傾斜時鞋底的水平投影會跟 link 原點錯開
# 0.0356 × sin θ，掃描格只跟著 yaw 轉 → 留邊。半長 0.07 ≥ 0.0515 + 0.0356 sin 25°、半寬 0.05 ≥ 0.035 + 0.0356 sin 25°
FOOT_SCAN_SIZE = (0.14, 0.10)
FOOT_SCAN_RES = 0.02               # 射線間距 [m] → 8 × 6 = 48 條
FOOT_SCAN_START = 0.20             # 射線起點在 link 原點上方幾公尺（世界座標垂直；板子最高 3 cm）
FOOT_SCANNER_NAMES = ("foot_scan_l", "foot_scan_r")   # scene 裡的名稱，順序 = [左, 右]（跟 FEET 一樣）


def foot_grid_pattern(cfg: FootGridPatternCfg, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """= Isaac Lab 的 grid_pattern，但射線起點抬高 start_height。

    ray_alignment="yaw" 時起點只跟著腳掌的 yaw 轉，z 分量不會被腳掌的 pitch / roll 轉歪 → 起點永遠在正上方。
    """
    starts, directions = patterns.grid_pattern(cfg, device)
    starts[:, 2] = cfg.start_height
    return starts, directions


@configclass
class FootGridPatternCfg(patterns.GridPatternCfg):
    """GridPatternCfg + 射線起點高度。"""

    func: Callable = foot_grid_pattern

    start_height: float = FOOT_SCAN_START
    """射線起點在感測器原點上方幾公尺。"""


def foot_scanner_cfg(link_name: str, lateral_sign: float) -> RayCasterCfg:
    """一隻腳的地面掃描。lateral_sign：左腳 +1、右腳 −1（外框中心的 y 偏移左右相反）。"""
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + link_name,
        offset=RayCasterCfg.OffsetCfg(pos=(FOOT_SCAN_CENTER[0], lateral_sign * FOOT_SCAN_CENTER[1], 0.0)),
        ray_alignment="yaw",
        pattern_cfg=FootGridPatternCfg(resolution=FOOT_SCAN_RES, size=FOOT_SCAN_SIZE),
        max_distance=1.0,
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )


# =============================================================================
# reward
# =============================================================================
def _foot_bbox_corners(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """每隻腳掌 link 自己座標裡的外框 8 個角，(2, 8, 3) [左, 右]。= foot_orientation.FeetEdgeGap 的量法。"""
    import itertools

    from pxr import Usd, UsdGeom

    asset: Articulation = env.scene[asset_cfg.name]
    root = asset.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
    stage = env.sim.stage
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
    corners = []
    for name in [asset.body_names[i] for i in asset_cfg.body_ids]:
        link = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == name), None)
        if link is None:
            raise RuntimeError(f"[FeetSwingClearance] 在 {root} 底下找不到 {name}")
        rng = cache.ComputeRelativeBound(link, link).ComputeAlignedRange()
        lo, hi = rng.GetMin(), rng.GetMax()
        corners.append(list(itertools.product(*zip(lo, hi))))
    return torch.tensor(corners, dtype=torch.float32, device=env.device)


class FeetSwingClearance(ManagerTermBase):
    """擺動腳的離地高度追時鐘曲線（取代 gait_clock.feet_swing_height_curve_rel）。回傳 (N,) 平方誤差 [m²]，搭配負權重。

    目標曲線、遮罩都跟舊版一樣：
      * 時鐘說該擺動的腳才算（不能用「故意不抬腳」躲掉），支撐腳不計分
      * 目標 = swing_height_reference：半個正弦波，擺動中點 = target_height、頭尾 = 0
      * 被推 / 剛放手的 grace 內（push_grace）不罰
    只換了「高度」的量法：舊版 = 擺動腳 link 原點 − 另一隻腳 link 原點；這裡 = 鞋底到腳底下地面最近的垂直距離。

    參數（params）：
        asset_cfg     : body_names = 兩隻腳 [左, 右]，preserve_order=True
        scanner_names : 兩隻腳的 RayCaster 名稱，順序同 asset_cfg（預設 FOOT_SCANNER_NAMES）
        target_height : 擺動中點的離地高度 [m]
    射線全部沒打到地面（理論上不會發生）的腳不計分。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.corners = _foot_bbox_corners(env, cfg.params["asset_cfg"])          # (2, 8, 3)
        # 底面的 4 個角（z = 最低的那 4 個；itertools.product 的順序裡 z 是最後一軸 → 索引 0, 2, 4, 6）
        self._bottom_idx = torch.argsort(self.corners[0, :, 2])[:4]
        names = cfg.params.get("scanner_names", FOOT_SCANNER_NAMES)
        self.scanners: list[RayCaster] = [env.scene.sensors[n] for n in names]

    def clearance(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
        """(離地高度 [m], 有沒有打到地面)，各 (N, 2) [左, 右]。

        每條射線的位置上：鞋底平面的高度 − 那一點的地面高度；再加上鞋底 4 個底角 − 最近射線的地面（附近平坦才算）；
        全部取最小值 = 腳掌離地面最近的垂直距離。
        不能用「整個腳掌最低點 − 腳掌底下最高的地面」：腳掌橫跨板子邊緣（腳跟在低階、腳尖搭在高階）時
        會算出 −h，其實兩端都貼著地（2026-12-10 測試 B2 的 env3 實際遇到：−1.28 cm）。
        """
        asset: Articulation = env.scene[asset_cfg.name]
        q = asset.data.body_quat_w[:, asset_cfg.body_ids]                          # (N, 2, 4)
        p = asset.data.body_pos_w[:, asset_cfg.body_ids]                           # (N, 2, 3)
        # 鞋底平面：外框底面（link 座標 z = zmin），法向量 = link 的 z 軸
        sole_local = torch.zeros_like(p)
        sole_local[..., 2] = self.corners[..., 2].min(dim=1)[0]                    # (2,) → 廣播成 (N, 2)
        p0 = p + quat_apply(q.reshape(-1, 4), sole_local.reshape(-1, 3)).view_as(p)   # 鞋底平面上的一點（腳掌正下方）
        nrm = quat_apply(q.reshape(-1, 4), torch.tensor([[0.0, 0.0, 1.0]], device=p.device).expand(q.numel() // 4, 3))
        nrm = nrm.view_as(p)
        nz = nrm[..., 2].clamp(min=0.1)                                            # 腳掌翻到快垂直（已經摔倒）時防除以 0
        hits = torch.stack([s.data.ray_hits_w for s in self.scanners], dim=1)      # (N, 2, R, 3)；沒打到 = inf
        dx = hits[..., 0] - p0[..., 0:1]
        dy = hits[..., 1] - p0[..., 1:2]
        sole_z = p0[..., 2:3] - (nrm[..., 0:1] * dx + nrm[..., 1:2] * dy) / nz.unsqueeze(-1)   # 射線那一點的鞋底高度
        gap = sole_z - hits[..., 2]                                                # (N, 2, R)
        # 只算落在腳掌外框裡的射線：鞋底上那一點轉回 link 座標，x / y 要在外框範圍內（容許 1 mm）
        sole_pt = torch.stack([hits[..., 0], hits[..., 1], sole_z], dim=-1) - p.unsqueeze(2)   # (N, 2, R, 3)
        r = sole_pt.shape[2]
        loc = quat_apply_inverse(q.unsqueeze(2).expand(-1, -1, r, -1).reshape(-1, 4), sole_pt.reshape(-1, 3)).view_as(sole_pt)
        lo = self.corners.min(dim=1)[0].view(1, 2, 1, 3) - 1e-3
        hi = self.corners.max(dim=1)[0].view(1, 2, 1, 3) + 1e-3
        inside = ((loc[..., :2] >= lo[..., :2]) & (loc[..., :2] <= hi[..., :2])).all(dim=-1)   # 沒打到（inf / nan）→ False
        gap = torch.where(torch.isfinite(gap) & inside, gap, torch.full_like(gap, torch.inf))
        # 鞋底 4 個底角：地面高度用 xy 最近的 4 條射線。4 條高度一致（差 < 2 mm）才算這個角：
        #   靠近板子邊緣時最近的射線可能在邊緣另一側 → 用錯那一層（2026-12-10 測試 B2 env1：−5.5 mm，
        #   角其實在低的那層上方 1.2 cm）。不一致時只靠腳內的射線（誤差 ≤ 射線間距 × tan 傾角）。
        bc = self.corners[:, self._bottom_idx]                                     # (2, 4, 3) link 座標
        n = q.shape[0]
        bw = quat_apply(q.unsqueeze(2).expand(-1, -1, 4, -1).reshape(-1, 4),
                        bc.unsqueeze(0).expand(n, -1, -1, -1).reshape(-1, 3)).view(n, 2, 4, 3) + p.unsqueeze(2)
        d2 = (bw[..., None, :2] - hits[..., None, :, :2]).square().sum(-1)        # (N, 2, 4, R)
        d2 = torch.where(torch.isfinite(d2), d2, torch.full_like(d2, torch.inf))
        near = d2.topk(4, dim=-1, largest=False).indices                           # (N, 2, 4, 4) 最近 4 條
        g4 = torch.gather(hits[..., 2].unsqueeze(2).expand(-1, -1, 4, -1), 3, near)   # (N, 2, 4, 4) 它們的地面
        flat = (g4.amax(-1) - g4.amin(-1)) < 2e-3                                  # 沒打到（inf）→ nan / inf → False
        cgap = bw[..., 2] - g4[..., 0]
        cgap = torch.where(torch.isfinite(cgap) & flat, cgap, torch.full_like(cgap, torch.inf))
        clr = torch.minimum(gap.min(dim=2)[0], cgap.min(dim=2)[0])                # (N, 2)
        valid = torch.isfinite(clr)
        return torch.where(valid, clr, torch.zeros_like(clr)), valid

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        scanner_names: tuple[str, str] = FOOT_SCANNER_NAMES,
        target_height: float = 0.05,
        period: float = GAIT_PERIOD,
        offset: float = GAIT_OFFSET,
        stance_ratio: float = STANCE_RATIO,
    ) -> torch.Tensor:
        _ = scanner_names  # 只在 __init__ 用
        phase = leg_phase(env, period, offset)                                     # (N, 2)
        swing = phase >= stance_ratio
        target = swing_height_reference(phase, target_height, stance_ratio)        # (N, 2)
        clr, valid = self.clearance(env, asset_cfg)
        err = torch.where(swing & valid, torch.square(clr - target), torch.zeros_like(clr)).sum(dim=1)
        return err * (~push_grace(env)).float()
