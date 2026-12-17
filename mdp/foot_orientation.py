# -*- coding: utf-8 -*-
"""
foot_orientation.py —— 腳掌姿態的 reward：roll 保持水平、腳掌 pitch 照「人類步態」的參考曲線滾動
=================================================================================================

想要的落腳方式（像人走路，腳掌像毛毛蟲一樣「腳跟 → 腳掌 → 腳尖」滾過地面）：
    擺動末段腳尖朝上 → 腳跟先著地 → 前腳掌往下壓到平貼 → 支撐中段平貼
    → 支撐末段腳跟先抬起、用腳尖推離地面 → 擺動中腳掌回平 → 再把腳尖勾起來準備著地
    整個過程腳掌左右（roll）都不歪。

對應的 reward：
    FeetRollL2              腳掌 roll²（整個週期都罰）                       → 不歪
    FootPitchReference      腳掌 pitch 追「步態相位 → 參考 pitch」曲線（每步都給） → 腳跟著地、滾動、腳尖推離
    feet_touchdown_chatter  離地不到 min_air_time 又著地（碎步、點地）就罰        → 不要小跳步
    feet_both_air           走路時兩隻腳同時騰空就罰                            → 走路不是跳

⚠️ 2026-10-08 第一版（HeelStrike + FeetFlatStance）被 policy 鑽漏洞，已移除：
    HeelStrike 是「每次著地」給分 → 腳一直點地就能一直領分；FeetFlatStance 只罰「著地超過 0.08 s」的腳
    → 一直點地就永遠不會被罰。model_300 在平地 0.3 m/s 實測：6 秒內每隻腳著地 57~62 次（時鐘只要 10 次）、
    支撐期 92~96% 的時間腳尖離地（整個支撐期 pitch 約 +8°）、10% 的時間兩腳騰空 = 用腳跟小跳步。
    改成按相位、每步都給的參考曲線，加上點地 / 騰空的懲罰，就沒有「多著地幾次」可以撈的分數。

── 腳掌的 pitch / roll 怎麼量 ─────────────────────────────────────────

腳掌 link 的座標軸不一定跟機身一樣（USD 是 CAD 匯出的），所以不寫死哪一軸是腳尖方向：
環境建立時機器人停在站姿（腳掌水平、跟機身對齊），這時量
    R0 = R_base⁻¹ · R_foot
就知道「機身的前方 / 左方」在腳掌 link 座標裡是哪個向量。之後每一步把這兩個向量用腳掌的姿態
轉到世界座標：
    pitch = asin(腳尖方向的 z 分量)   > 0 = 腳尖朝上（腳跟比較低）
    roll  = asin(左方向的 z 分量)     > 0 = 腳掌左緣比較高
量的是相對「世界水平面」，不是相對機身 —— 機身歪了腳掌還是要貼地。
斜坡地形（最大 0.15 = 8.5°）上支撐腳的 pitch 會等於坡度，罰得到但很小（0.15² = 0.02）。

平地上「著地瞬間 pitch > 0」就等於「腳跟先碰地」：腳掌是一塊平板，腳尖朝上時最低點就是腳跟。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul, yaw_quat

from .. import contract as C
from .gait_clock import _LEFT_AXIS, _LEFT_SIGN, _in_contact, is_standing, leg_phase, posture_free, posture_scale, push_grace

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg
    from isaaclab.sensors import ContactSensor

__all__ = ["FeetRollL2", "FeetSwingPitchL2", "FootPitchReference", "FeetEdgeGap", "feet_touchdown_chatter", "feet_both_air"]


class _FootTiltTerm(ManagerTermBase):
    """共用部分：建環境時量 R0，之後算每隻腳的 (pitch, roll)。

    參數（params）：
        asset_cfg : body_names = 兩隻腳 [左, 右]，preserve_order=True
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        asset: Articulation = env.scene[asset_cfg.name]
        # reward manager 建立時關節其實還在 USD 的 0 度（直腿），不是 init_state 的站姿。
        # env_cfg 裡 base_height（BaseHeightOverStanceFoot）排在前面，它的 __init__ 已經先把關節寫成預設站姿，
        # 所以這裡量到的是站姿。順序換了也影響不大：KID 站姿的 thigh + calves + ankle 偏移加起來 ≈ 0，
        # 直腿跟站姿量到的參考只差 0.08°（2026-12-14 實測：左腳 0.079°、右腳 0°）。
        base_q = asset.data.root_quat_w[0]                                    # (4,)
        foot_q = asset.data.body_quat_w[0, asset_cfg.body_ids]                # (2, 4)
        rel = quat_mul(quat_inv(base_q).expand_as(foot_q), foot_q)            # (2, 4) = R_base⁻¹ · R_foot

        # 機身座標裡的「前方」「左方」單位向量（kidurdf.urdf：前 = +X、左 = +Y）
        fwd_b = torch.zeros(3, device=env.device)
        fwd_b[C.FORWARD_AXIS] = C.FORWARD_SIGN
        left_b = torch.zeros(3, device=env.device)
        left_b[_LEFT_AXIS] = _LEFT_SIGN
        # 機身座標的向量 → 腳掌 link 座標：v_foot = R0⁻¹ · v_base
        inv = quat_inv(rel)
        self.fwd_local = quat_apply(inv, fwd_b.expand(2, 3))                  # (2, 3) [左, 右]
        self.left_local = quat_apply(inv, left_b.expand(2, 3))

        # 合理性檢查：站姿時腳掌應該是水平的。量出來歪的代表 body 名稱錯了，或站姿不是腳掌水平。
        pitch, roll = self._tilt(asset, asset_cfg, env_ids=slice(0, 1))   # 只看第 0 台就夠（大家都在站姿）
        worst = max(pitch.abs().max().item(), roll.abs().max().item())
        if worst > 0.05:
            raise RuntimeError(
                f"[{type(self).__name__}] 站姿時腳掌傾斜 {worst:.3f} rad，預期接近 0。"
                "請檢查 asset_cfg 的腳掌 body，或 contract.Q_STAND 是不是讓腳掌水平。"
            )

    def _tilt(self, asset: Articulation, asset_cfg: SceneEntityCfg, env_ids=slice(None)):
        """(pitch, roll)，各 shape (N, 2) [左, 右]，單位 rad。"""
        q = asset.data.body_quat_w[env_ids][:, asset_cfg.body_ids]           # (N, 2, 4)
        n = q.shape[0]
        # 把腳掌座標裡的「腳尖方向」「左方向」轉到世界座標（攤平成 (N·2) 筆一起算，再 reshape 回來）
        fwd_w = quat_apply(q.reshape(-1, 4), self.fwd_local.expand(n, 2, 3).reshape(-1, 3)).view(n, 2, 3)
        left_w = quat_apply(q.reshape(-1, 4), self.left_local.expand(n, 2, 3).reshape(-1, 3)).view(n, 2, 3)
        # 單位向量的 z 分量 = 它跟水平面夾角的 sin → asin 就是傾角（clamp 防浮點誤差）
        pitch = torch.asin(fwd_w[..., 2].clamp(-1.0, 1.0))                   # > 0 = 腳尖朝上
        roll = torch.asin(left_w[..., 2].clamp(-1.0, 1.0))                   # > 0 = 左緣比較高
        return pitch, roll


class FeetRollL2(_FootTiltTerm):
    """腳掌 roll²，兩隻腳加總，整個步態週期都罰（權重給負值）。

    支撐腳：平地上 roll ≠ 0 代表只用腳掌邊緣踩地。腳踝 roll 照樣可以出力平衡，
            那是靠「機身相對腳掌」轉，不需要腳掌本身歪。
    擺動腳：一起罰 → 落地前就是平的，不會用腳掌邊緣去碰地。
    被手往左右推斜 / 剛放手時不罰（mdp/hand_hold.py）：那時候用腳掌邊緣撐是手造成的。
    剛被推過（push_robot）乘 grace_scale（2026-11-02，KID_GRACE_SCALE）：跨步落腳時腳掌難免歪一點。
    """

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, grace_scale: float = 1.0) -> torch.Tensor:
        _, roll = self._tilt(env.scene[asset_cfg.name], asset_cfg)
        return torch.square(roll).sum(dim=1) * posture_scale(env, grace_scale)  # 兩隻腳加總，(N,)


class FeetSwingPitchL2(_FootTiltTerm):
    """擺動腳的腳掌 pitch²，兩隻腳加總（權重給負值）→ 所有模式都「平行抬腳」，不要腳尖朝下戳地。（2026-12-14）

    為什麼加：foot_pitch_ref 關掉後沒有任何項管腳掌 pitch，model_2500 擺動中腳尖平均朝下 10~11.5°、
    最多 23°（橫移 / 原地轉 / 前進都一樣）。

    哪些時候算「擺動」：時鐘說擺動（相位 ≥ STANCE_RATIO，非站立模式；原地踏步算）**或** 腳實際沒著地。
        只看時鐘 → 晚抬腳（時鐘說支撐、腳其實在空中）的那段不會被罰；
        只看接觸 → 腳尖拖地也算「著地」，剛好躲過懲罰。兩個取聯集就都抓得到。
    支撐中、真的踩在地上的腳不罰（平地上本來就是平的；斜坡上會等於坡度，不該罰）。
    被手扶著 / 剛放手 = 0、剛被推過 × grace_scale（posture_scale，跟 feet_roll 一樣）：跨步救回平衡時腳掌難免歪。

    參數（params）：
        asset_cfg  : body_names = 兩隻腳 [左, 右]，preserve_order=True
        sensor_cfg : 腳的接觸感測器，順序 [左, 右]
        grace_scale: 剛被推過時的倍率
    """

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        grace_scale: float = 1.0,
        stance_ratio: float = C.STANCE_RATIO,
    ) -> torch.Tensor:
        pitch, _ = self._tilt(env.scene[asset_cfg.name], asset_cfg)                   # (N, 2)
        clock_swing = (leg_phase(env) >= stance_ratio) & ~is_standing(env).unsqueeze(1)
        airborne = ~_in_contact(env, sensor_cfg)
        swing = (clock_swing | airborne).float()
        return (torch.square(pitch) * swing).sum(dim=1) * posture_scale(env, grace_scale)


# 參考曲線：(腳的相位, 腳掌 pitch [rad])，線性內插、週期性（第一點和最後一點要同值）。
# 相位 0 = 時鐘說「著地」、0.55（contract.STANCE_RATIO）= 時鐘說「離地」。
# 照人類步態的時間點（Wikipedia "Bipedal gait cycle"：支撐期 60%，腳跟著地 → 腳掌平貼 0~10%、
# 腳跟抬起 30~50%、腳尖離地 60%）× (0.55 / 0.60) 換到這裡的相位；
# 角度是人類的一半左右（人類著地約 +20°、離地約 −35°），因為 KID 一步只有 3~9 cm、腳踝力矩也小。
PITCH_REF_KNOTS = (
    (0.00, 0.15),     # 著地：腳尖朝上 8.6°，腳跟先碰地
    (0.09, 0.0),      # 前腳掌壓下去，腳掌平貼
    (0.35, 0.0),      # 支撐中段：平貼
    (0.55, -0.20),    # 支撐末段腳跟先抬起，離地時腳尖朝下 11.5°（腳尖推離地面）
    (0.75, 0.0),      # 擺動中段：腳掌回平
    (0.92, 0.15),     # 擺動末段：腳尖勾起來準備著地
    (1.00, 0.15),
)


class FootPitchReference(_FootTiltTerm):
    """腳掌 pitch 追參考曲線：r = Σ_腳 exp(−(pitch − ref)² / σ²)，每步都給（權重給正值）。

    ref = amp × 曲線(相位)，amp = clip(前進指令 / full_speed, 0, 1)：
        前進越快滾動越明顯；後退、側移、原地轉、站立模式 amp = 0 → 參考就是「腳掌一直平貼」。
        （後退時人類是腳尖先著地，不能用同一條曲線。）

    跟舊的 HeelStrike 不同，這項每一步都給分、而且只看時鐘相位，不看「有沒有著地」→
    多點地幾次不會多拿分；腳要在對的相位擺出對的角度才拿得到。

    參數（params）：
        asset_cfg  : body_names = 兩隻腳 [左, 右]，preserve_order=True
        knots      : 參考曲線 ((相位, pitch), ...)
        sigma      : 容許誤差 [rad]。0.1 → 差 0.1 rad（5.7°）時還有 0.37
        full_speed : 前進指令到這個值（m/s）時曲線用滿
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # 參考曲線在建環境時轉成 tensor 存起來，每一步只做內插
        knots = cfg.params.get("knots", PITCH_REF_KNOTS)
        x = torch.tensor([k[0] for k in knots], dtype=torch.float32, device=env.device)
        y = torch.tensor([k[1] for k in knots], dtype=torch.float32, device=env.device)
        if not (abs(x[0].item()) < 1e-9 and abs(x[-1].item() - 1.0) < 1e-9 and abs(y[0].item() - y[-1].item()) < 1e-9):
            raise ValueError("[FootPitchReference] knots 要從相位 0 開始、到 1 結束，而且頭尾的 pitch 相同（週期性）")
        if not bool((x[1:] > x[:-1]).all()):
            raise ValueError("[FootPitchReference] knots 的相位要嚴格遞增")
        self.kx, self.ky = x, y

    def reference(self, env: ManagerBasedRLEnv, full_speed: float) -> torch.Tensor:
        """參考 pitch，shape (N, 2) [左, 右]。"""
        ph = leg_phase(env)                                                            # (N, 2)
        # 線性內插：找出相位落在哪兩個節點之間（kx[i−1] ≤ ph < kx[i]），再按比例取中間值
        i = torch.searchsorted(self.kx, ph.contiguous(), right=True).clamp(1, len(self.kx) - 1)
        x0, x1, y0, y1 = self.kx[i - 1], self.kx[i], self.ky[i - 1], self.ky[i]
        ref = y0 + (y1 - y0) * (ph - x0) / (x1 - x0)
        # 曲線幅度跟前進指令成正比；後退（fwd_cmd < 0）被 clamp 成 0，站立模式也乘 0
        fwd_cmd = env.command_manager.get_command("base_velocity")[:, C.FORWARD_AXIS] * C.FORWARD_SIGN
        amp = (fwd_cmd / full_speed).clamp(0.0, 1.0) * (~is_standing(env)).float()   # (N,)
        return ref * amp.unsqueeze(1)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        knots: tuple = PITCH_REF_KNOTS,
        sigma: float = 0.1,
        full_speed: float = 0.3,
    ) -> torch.Tensor:
        # knots 參數只在 __init__ 讀（存成 self.kx / self.ky），這裡列出來是因為 manager 會把 params 全部傳進來
        pitch, _ = self._tilt(env.scene[asset_cfg.name], asset_cfg)
        err = pitch - self.reference(env, full_speed)                        # (N, 2) 跟參考差多少
        r = torch.exp(-torch.square(err) / sigma**2).sum(dim=1)
        # 被手推斜（腳跟 / 腳尖離地是手造成的）/ 剛放手 → 這項不評分，直接給滿分（每隻腳 1 分）。
        #   給 0 也一樣不會鼓勵對抗，但滿分讓「被扶著」的 reward 跟平常站好時一致，value 比較好估。
        # 剛被推過（push_grace，2026-11-02）也給滿分：站立模式參考是「腳掌平貼」，跨步抬腳一定會偏離。
        free = posture_free(env) | push_grace(env)
        return torch.where(free, torch.full_like(r, float(pitch.shape[1])), r)


def feet_touchdown_chatter(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, min_air_time: float = 0.1, ignore_air_time: float = 0.03
) -> torch.Tensor:
    """這一步剛著地、而且前一段離地在 [ignore_air_time, min_air_time) 秒 → 算一次「點地」（權重給負值）。

    正常一步的擺動期是 0.6 × 0.45 = 0.27 s（contract.GAIT_PERIOD），0.1 s 以下的離地只會是碎步、點地、腳跟彈跳。
    ignore_air_time：短於這個的「離地」不算 —— 2026-10-09 model_3098 前進時，支撐腳推離前接觸力會
    掉到 1 N 以下約 0.01 s（重心正在換到另一隻腳），腳其實沒離開地面（腳跟 0 mm、腳尖 ≤ 2 mm），
    以前每一步都被誤判成點地。0.03 s 抬不起任何看得到的高度。
    ⚠️ sensor_cfg 需要 ContactSensor 的 track_air_time=True（velocity_env_cfg 預設開著）。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]   # (N, 2) 這一個 policy step 內剛著地
    air = sensor.data.last_air_time[:, sensor_cfg.body_ids]                     # (N, 2) 著地前那一段離地多久 [s]
    short = (air < min_air_time) & (air >= ignore_air_time)                     # 太短的離地 = 點地；極短的 = 量測抖動，不算
    return (first & short).float().sum(dim=1)


def feet_both_air(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """兩隻腳同時離地 = 1（權重給負值）。走路任何時候都至少有一隻腳著地；兩腳騰空就是在跳。"""
    return (~_in_contact(env, sensor_cfg)).all(dim=1).float()


class FeetEdgeGap(ManagerTermBase):
    """兩隻腳掌「邊緣」之間的橫向間隙小於 min_gap 就罰（權重給負值）。

    值 = clamp((min_gap − 間隙) / min_gap, min=0)：間隙夠 = 0、剛好貼在一起 = 1、互相穿插 > 1。

    為什麼不用 feet_distance_signed：那一項量的是腳掌 link 原點，下限 8 cm，但腳掌寬 7 cm →
    原點 8 cm 時邊緣只剩 1 cm，而且低於下限也罰得很輕。2026-10-11 model_4096 實測：站立時兩邊髖 roll
    都內收約 3.4°（踝 roll 反向補回來讓腳掌水平），腳掌中心只剩 7.2 cm、邊緣間隙約 1 mm，看起來兩腳貼在一起；
    feet_distance 每步只扣約 0.2。這一項直接量腳掌的外框。

    怎麼量：
        建環境時從 USD 讀每隻腳掌 link 的外框（含外觀網格，= 畫面上看到的大小）的 8 個角。
        每一步把角點轉到「只有 yaw 的機身座標」，間隙 = 左腳最右緣 − 右腳最左緣（左方為正）。
        只在兩隻腳「前後有重疊」時才算：一腳在前、一腳在後時，橫向重疊不會碰到。

    參數（params）：
        asset_cfg : body_names = 兩隻腳 [左, 右]，preserve_order=True
        min_gap   : 想保留的最小間隙 [m]。站姿（腳掌中心 10 cm）時間隙 30 mm（Isaac FK 實測，腳掌外框寬 70 mm）
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        import itertools

        from pxr import Usd, UsdGeom

        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        asset: Articulation = env.scene[asset_cfg.name]
        # env_0 的機器人 prim（所有 env 都一樣，量一次就好）
        # （prim_path 在建環境時已經展開成 regex：/World/envs/env_.*/Robot）
        root = asset.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
        stage = env.sim.stage
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
        corners = []
        for name in [asset.body_names[i] for i in asset_cfg.body_ids]:
            link = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == name), None)
            if link is None:
                raise RuntimeError(f"[FeetEdgeGap] 在 {root} 底下找不到 {name}")
            rng = cache.ComputeRelativeBound(link, link).ComputeAlignedRange()   # link 自己座標裡的外框
            lo, hi = rng.GetMin(), rng.GetMax()
            corners.append(list(itertools.product(*zip(lo, hi))))               # 8 個角
        self.corners = torch.tensor(corners, dtype=torch.float32, device=env.device)   # (2, 8, 3) [左, 右]
        self.left_b = torch.zeros(3, device=env.device)
        self.left_b[_LEFT_AXIS] = _LEFT_SIGN
        self.fwd_b = torch.zeros(3, device=env.device)
        self.fwd_b[C.FORWARD_AXIS] = C.FORWARD_SIGN

    def gap(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
        """(橫向間隙 [m], 前後有沒有重疊)，各 shape (N,)。"""
        asset: Articulation = env.scene[asset_cfg.name]
        n = asset.data.root_quat_w.shape[0]
        q = asset.data.body_quat_w[:, asset_cfg.body_ids]                         # (N, 2, 4)
        p = asset.data.body_pos_w[:, asset_cfg.body_ids]                          # (N, 2, 3)
        # 角點：腳掌座標 → 世界座標（攤平成 N·2·8 筆一起轉）
        c = self.corners.unsqueeze(0).expand(n, 2, 8, 3)
        cw = quat_apply(q.unsqueeze(2).expand(n, 2, 8, 4).reshape(-1, 4), c.reshape(-1, 3)).view(n, 2, 8, 3)
        cw = cw + p.unsqueeze(2)
        # 世界 → 只有 yaw 的機身座標（只要相對位置，不用減 base 位置）
        yq = yaw_quat(asset.data.root_quat_w).view(n, 1, 1, 4).expand(n, 2, 8, 4)
        cb = quat_apply_inverse(yq.reshape(-1, 4), cw.reshape(-1, 3)).view(n, 2, 8, 3)
        lat = (cb * self.left_b).sum(-1)                                          # (N, 2, 8) 越大越左
        fwd = (cb * self.fwd_b).sum(-1)
        gap = lat[:, 0].min(dim=1)[0] - lat[:, 1].max(dim=1)[0]                   # 左腳最右緣 − 右腳最左緣
        overlap = torch.minimum(fwd[:, 0].max(1)[0], fwd[:, 1].max(1)[0]) > torch.maximum(
            fwd[:, 0].min(1)[0], fwd[:, 1].min(1)[0]
        )                                                                         # 前後範圍有交集
        return gap, overlap

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_gap: float = 0.015) -> torch.Tensor:
        gap, overlap = self.gap(env, asset_cfg)
        return ((min_gap - gap) / min_gap).clamp(min=0.0) * overlap.float()
