# -*- coding: utf-8 -*-
"""
gait_clock.py —— 純 RL 用的「步態時鐘」：觀測 2+1 維 + 跟時鐘綁在一起的 reward
=================================================================================

從 kid_rl/gait.py 移植（那份的設計理由與引用來源都在它的 docstring 裡），
針對機身座標系改了兩件事（當初是為了舊 kid2026.usd 前方 +Y；現在 URDF 前方 +X，寫法照用）：

  1. feet_distance 不能用 heading_w。
     Isaac Lab 的 heading_w 假設 base 的 +X 是前方
     （articulation_data.py:793 "assuming that the forward-direction of the base
      frame is along x-direction"），舊 kid2026.usd 的前方是 +Y、+X 是右邊，
     照抄的話，「橫向距離」會變成「前後距離」。
     → 改用 quat_apply_inverse(yaw_quat(...)) 把位置差轉到機身座標，
       再取「左方」那一軸（由 contract.FORWARD_AXIS 推出來，見 _LEFT_AXIS）。

  2. 高度相關的 reward 不再依賴 SOLE_ORIGIN_OFFSET / STAND_HEIGHT 這兩個要另外量的數字。
     kid_rl 的值是在「它那份 USD」上量的，不能搬過來。
     → 抬腳高度改量「擺動腳 − 另一隻腳」（兩邊都是 link 原點，偏移量互相抵銷）
     → 機身高度的目標值在環境建立時從站姿自動量出來（見 BaseHeightOverStanceFoot）

── 時鐘在做什麼（快速版）───────────────────────────────────────────────

  相位 φ = (episode 內經過的步數 % 每週期步數) / 每週期步數 ∈ [0, 1)
  左腳相位 = φ，右腳相位 = φ + 0.5（差半週期 = 左右交替）
  某隻腳的相位 < STANCE_RATIO(0.55) → 這隻腳「應該」著地，否則「應該」擺動

  policy 看到的是 [sin 2πφ, cos 2πφ]（2 維）+ 現在是不是站立模式（1 維）。
  reward 再根據同一個 φ 去獎勵「真的照時鐘走」。兩者缺一不可：
  只有觀測沒有 reward，sin/cos 對 policy 就只是兩個無意義的震盪訊號。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .. import contract as C

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg
    from isaaclab.sensors import ContactSensor

__all__ = [
    "GAIT_PERIOD",
    "GAIT_OFFSET",
    "STANCE_RATIO",
    "STAND_PHASE",
    "STAND_VEL_THRESH",
    "STAND_ANG_THRESH",
    "is_standing",
    "is_marching",
    "leg_phase",
    "gait_phase",
    "standing_mode",
    "feet_contact_schedule",
    "feet_swing_height_rel",
    "swing_height_reference",
    "feet_swing_height_curve_rel",
    "feet_distance_signed",
    "swing_joint_deviation",
    "joint_deviation_l1_grace",
    "track_lat_vel_exp",
    "lateral_fwd_drift_l2",
    "recently_pushed",
    "being_held",
    "hold_recovering",
    "posture_free",
    "push_grace",
    "posture_scale",
    "stand_still",
    "stand_feet_air",
    "stand_joint_vel_l2",
    "stand_action_l2",
    "stand_action_asym_l2",
    "BaseHeightOverStanceFoot",
]

# =============================================================================
# 時鐘參數 —— 全部來自 contract.py（改了就不能接續舊的 .pt）
# =============================================================================
GAIT_PERIOD = C.GAIT_PERIOD            # 一個完整左右週期 [s]
GAIT_OFFSET = C.GAIT_OFFSET            # 右腳相位 = 左腳 + 0.5 → 左右交替
STANCE_RATIO = C.STANCE_RATIO          # 相位 < 0.55 算支撐期
# 站立模式：指令落在死區內時，相位「凍結」在雙腳支撐的窗口裡。
#   左腳支撐 ⟺ p < 0.55；右腳支撐 ⟺ p < 0.05 或 p ≥ 0.5
#   → 雙腳都支撐 ⟺ p ∈ [0, 0.05) ∪ [0.5, 0.55)，取第一段的中點 0.025
STAND_PHASE = C.STAND_PHASE
# 死區：兩個都要小才算站立，否則「原地轉」會被誤判成站立，永遠學不會原地轉。
STAND_VEL_THRESH = C.STAND_VEL_THRESH
STAND_ANG_THRESH = C.STAND_ANG_THRESH

# =============================================================================
# 座標系：機身的「左方」是哪一軸
# =============================================================================
# 右手座標系：前方 × 左方 = 上方(+Z)  →  左方 = Z × 前方
#   前方 = +Y（舊 kid2026.usd）       → 左方 = Z × Y = −X   → 軸 0、符號 −1
#   前方 = +X（kidurdf.urdf、一般機器人）→ 左方 = Z × X = +Y   → 軸 1、符號 +1
_LEFT_AXIS = 0 if C.FORWARD_AXIS == 1 else 1
_LEFT_SIGN = -C.FORWARD_SIGN if C.FORWARD_AXIS == 1 else C.FORWARD_SIGN


# =============================================================================
# 時鐘本體
# =============================================================================
def is_standing(
    env: ManagerBasedRLEnv, vel_thresh: float = STAND_VEL_THRESH, ang_thresh: float = STAND_ANG_THRESH
) -> torch.Tensor:
    """站立模式：指令在死區內，而且不是「原地踏步」。shape (N,) bool。

    cmd[:, :2] 是平移速度（不管哪一軸是前方，取範數就和座標系無關），cmd[:, 2] 是 yaw 角速度。
    原地踏步（2026-10-22，motion_command 的 "march" 模式）：指令一樣是 0，但時鐘照跑、兩腳輪流抬 →
      不算站立。policy 靠 standing_mode 觀測（= 這個函式）分辨「0 指令要站」還是「0 指令要踏步」。
    """
    cmd = env.command_manager.get_command("base_velocity")                     # (N, 3) [x, y, yaw]
    dead = (cmd[:, :2].norm(dim=1) < vel_thresh) & (cmd[:, 2].abs() < ang_thresh)
    march = is_marching(env)
    return dead if march is None else dead & ~march


def is_marching(env: ManagerBasedRLEnv) -> torch.Tensor | None:
    """哪些 env 正在原地踏步（指令 0、時鐘照跑）。指令產生器沒有踏步功能時回傳 None。"""
    get_term = getattr(env.command_manager, "get_term", None)                  # 離線測試的假 env 沒有 get_term
    if get_term is None:
        return None
    mask = getattr(get_term("base_velocity"), "march_mask", None)
    return None if mask is None else mask()


def recently_pushed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """這一個 episode 裡，剛被推過 grace 時間內的 env。shape (N,) bool（沒開推力 = 全 False）。

    被推的時間由 mdp/push.py 的 push_and_mark 記在 env._kid_push（用 common_step_counter，不會因 reset 歸零）；
    「since ≤ episode_length_buf」排除上一個 episode 被推、摔倒 reset 之後還留著的記錄。
    """
    st = getattr(env, "_kid_push", None)
    n = env.episode_length_buf.shape[0]
    if st is None or st.grace_steps <= 0:
        return torch.zeros(n, dtype=torch.bool, device=env.episode_length_buf.device)
    since = env.common_step_counter - st.step
    return (since >= 0) & (since < st.grace_steps) & (since <= env.episode_length_buf)


def _hold_mask(env: ManagerBasedRLEnv, name: str) -> torch.Tensor:
    """讀 mdp/hand_hold.py 寫在 env._kid_hold 的狀態（active / recovering）。沒開「手」= 全 False。"""
    st = getattr(env, "_kid_hold", None)
    if st is None:
        n = env.episode_length_buf.shape[0]
        return torch.zeros(n, dtype=torch.bool, device=env.episode_length_buf.device)
    return getattr(st, name)


def being_held(env: ManagerBasedRLEnv) -> torch.Tensor:
    """正在被手推著 / 扶著 / 慢慢收手（mdp/hand_hold.py）。shape (N,) bool。"""
    return _hold_mask(env, "active")


def hold_recovering(env: ManagerBasedRLEnv) -> torch.Tensor:
    """手放開後 grace 時間內（mdp/hand_hold.py 的 grace_s）。shape (N,) bool。"""
    return _hold_mask(env, "recovering")


def posture_free(env: ManagerBasedRLEnv) -> torch.Tensor:
    """姿態懲罰（機身傾斜、腳掌 roll / pitch）要不要「暫停」：被扶著，或剛放手 grace 內。(N,) bool

    傾斜是手造成的 → 這段時間罰姿態，只會教 policy 跟手對抗。
    """
    return being_held(env) | hold_recovering(env)


def push_grace(env: ManagerBasedRLEnv) -> torch.Tensor:
    """剛被推過（recently_pushed）或剛被手放開（hold_recovering）的 grace 內。(N,) bool（2026-11-02）

    這段時間要讓 policy 可以抬腳、跨一步站穩 → 會阻止跨步的 reward 暫停或降權：
        gait_contact / foot_pitch_ref 給滿分、gait_swing_height / swing_hip_roll ×0、
        flat_orientation_l2 / base_pitch_backward / feet_roll / joint_deviation_hip_roll ×grace_scale（KID_GRACE_SCALE）
    以前只有 stand_* 會暫停，其他照算 → 抬腳就被罰，MuJoCo 往前推 0.4 m/s 完全不跨步、直接倒。
    """
    return recently_pushed(env) | hold_recovering(env)


def posture_scale(env: ManagerBasedRLEnv, grace_scale: float) -> torch.Tensor:
    """姿態懲罰（機身傾斜、腳掌 roll）的倍率。(N,) float

    被手扶著 / 剛放手（posture_free）= 0（跟以前一樣）、剛被推過 = grace_scale、其他 = 1。
    剛放手同時也在 push_grace 裡，posture_free 優先 → 還是 0。
    """
    one = torch.ones_like(env.episode_length_buf, dtype=torch.float)
    scale = torch.where(push_grace(env), torch.full_like(one, grace_scale), one)
    return scale * (~posture_free(env)).float()


def _stand_penalty_on(env: ManagerBasedRLEnv, vel_thresh: float, ang_thresh: float) -> torch.Tensor:
    """站立懲罰要不要算：站立模式、而且不是剛被推過 / 剛被手放開（這段時間可以大動作、跨步保持平衡）。(N,) float

    被手「扶著的時候」站立懲罰照算（使用者要的是：維持站姿、整台斜過去）；放手後 grace 內才暫停。
    """
    return (is_standing(env, vel_thresh, ang_thresh) & ~recently_pushed(env) & ~hold_recovering(env)).float()


def _steps_per_period(env: ManagerBasedRLEnv, period: float) -> int:
    """一個週期是幾個 policy step。週期必須是 step_dt 的整數倍（0.80 / 0.02 = 40）。"""
    n = round(period / env.step_dt)
    # 不是整數倍的話，實機用整數步數算出來的相位會跟模擬慢慢錯開 → 直接報錯
    if n <= 0 or abs(n * env.step_dt - period) > 1e-6:
        raise ValueError(f"GAIT_PERIOD={period} 必須是 policy step {env.step_dt} s 的整數倍")
    return n


def _phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    """相位 ∈ [0, 1)。站立模式的環境會被快照到 STAND_PHASE。

    episode_length_buf 是「這個 env 從上次 reset 到現在走了幾個 policy step」（整數）。
    reset 時它歸零，相位也跟著歸零 —— 所以不需要自己另外存一個計數器。

       用「整數取餘數」，不要用 (步數 × dt) % period：
       kid_rl 的寫法是後者，浮點誤差會讓第 30 步（當時週期 0.6 s）算成 0.99999988 而不是 0，
       那一步左腳會被判成「擺動」而不是「支撐」。整數運算沒有這個問題，
       實機上也用同樣的方式算（step 計數 % 每週期步數）就能跟模擬完全一致。
    """
    n = _steps_per_period(env, period)
    p = torch.remainder(env.episode_length_buf, n).float() / n                 # (N,) 週期內的第幾步 / 總步數
    return torch.where(is_standing(env), torch.full_like(p, STAND_PHASE), p)   # 站立模式凍結在雙腳支撐


def leg_phase(env: ManagerBasedRLEnv, period: float = GAIT_PERIOD, offset: float = GAIT_OFFSET) -> torch.Tensor:
    """左右腳各自的相位，shape (N, 2)，順序 [左, 右]。"""
    p = _phase(env, period)
    return torch.stack([p, (p + offset) % 1.0], dim=1)                         # 右腳 = 左腳 + 半週期


# =============================================================================
# 觀測（2 + 1 維）—— 實機上都是控制器自己算的，不需要感測器
# =============================================================================
def gait_phase(env: ManagerBasedRLEnv, period: float = GAIT_PERIOD) -> torch.Tensor:
    """[sin 2πφ, cos 2πφ]，shape (N, 2)。

    用 sin/cos 而不是直接給 φ：φ 從 0.99 跳回 0.00 是不連續的，
    sin/cos 在那裡是連續的，網路比較好學。
    實機：φ = (開始走路後的 policy 步數 % 30) / 30 —— 用整數步數算，不要用秒數（理由見 _phase）。
    """
    p = _phase(env, period)                                                    # 只給左腳相位；右腳差固定的 0.5
    return torch.stack([torch.sin(2 * math.pi * p), torch.cos(2 * math.pi * p)], dim=1)


def standing_mode(
    env: ManagerBasedRLEnv, vel_thresh: float = STAND_VEL_THRESH, ang_thresh: float = STAND_ANG_THRESH
) -> torch.Tensor:
    """現在是不是站立模式，shape (N, 1)，值 0.0 / 1.0。

    相位在「站立 → 走路」的那一步會從 STAND_PHASE 跳到時鐘的值，
    這個 bit 是 policy 唯一能解釋那個跳變的線索。
    實機：搖桿指令落在同樣的死區內就給 1。
    """
    return is_standing(env, vel_thresh, ang_thresh).float().unsqueeze(1)


# =============================================================================
# Reward
# =============================================================================
def _in_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """(N, 2) bool：取接觸感測器最近幾個物理步裡的最大力，> threshold N 算著地。

    取「歷史最大值」而不是只看這一幀，可以避免腳剛碰地那一瞬間的抖動造成漏判。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]   # (N, H, 2, 3)
    return forces.norm(dim=-1).max(dim=1)[0] > threshold


def feet_contact_schedule(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    period: float = GAIT_PERIOD,
    offset: float = GAIT_OFFSET,
    stance_ratio: float = STANCE_RATIO,
) -> torch.Tensor:
    """每隻腳「實際著地」跟「時鐘說該著地」一致就得 1 分，兩隻腳都對 = 2 分。

    = unitree_rl_gym 的 _reward_contact：res += ~(contact ^ is_stance)
    ⚠️ sensor_cfg 的 body 順序必須是 [左, 右]（用 FEET_BODY_NAMES + preserve_order=True）。
    被推 / 剛放手的 grace 內（push_grace）給滿分：站立模式時鐘凍結在雙腳支撐，照算的話跨一步就扣分。
    """
    in_contact = _in_contact(env, sensor_cfg)                                  # (N, 2) 實際有沒有著地
    is_stance = leg_phase(env, period, offset) < stance_ratio                  # (N, 2) 時鐘說該不該著地
    r = (~(in_contact ^ is_stance)).float().sum(dim=1)                         # XOR = 不一致，取反 = 一致
    return torch.where(push_grace(env), torch.full_like(r, float(in_contact.shape[1])), r)


def feet_swing_height_rel(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.033,
    mask: str = "contact",
    period: float = GAIT_PERIOD,
    offset: float = GAIT_OFFSET,
    stance_ratio: float = STANCE_RATIO,
) -> torch.Tensor:
    """懲罰擺動腳的抬腳高度偏離 target。量的是「這隻腳 − 另一隻腳」的高度差。

    mask 決定「哪隻腳要檢查」：
      "contact" = 實際離地的腳（unitree 原版）。 漏洞：腳永遠不抬就永遠不會被罰。
                  只有在 target² × |weight| < gait_contact 的權重時才安全（3.3 cm / −117.6：0.128 < 0.18）。
      "clock"   = 時鐘說該擺動的腳，不管它有沒有真的離地 → 不抬腳也被扣滿 target² × |weight|。
                  2026-10-07：5 cm / −200 配 "contact" 從頭訓練，policy 學成兩腳都不抬、在地上蹭（雙腳支撐 100%）。

    unitree 原版量世界 z（它在純平地訓練）。kid_rl 改成「世界 z − 地形原點」，
    但還需要另外量一個 SOLE_ORIGIN_OFFSET（腳掌 link 原點站立時就離地幾公分）。

    這裡改量「相對另一隻腳」：
      * 兩隻腳的 link 原點有同樣的偏移 → 相減就抵銷，不需要量 SOLE_ORIGIN_OFFSET
      * 小起伏地形上，另一隻（支撐）腳就站在附近的地面上，是比地形原點更貼近的參考
    target 0.033 m = G1 的 0.08 m × 長度比 0.4103（kid_rl 用同一台實體機器人算的）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if mask == "contact":
        swing = ~_in_contact(env, sensor_cfg)                         # (N, 2)
    elif mask == "clock":
        swing = leg_phase(env, period, offset) >= stance_ratio       # 站立模式相位凍結在支撐窗口 → 不罰
    else:
        raise ValueError(f"mask 只能是 contact / clock，收到 {mask!r}")
    z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]               # (N, 2) [左, 右]
    rel = z - z.flip(dims=[1])                                         # [左−右, 右−左]
    err = torch.square(rel - target_height) * swing.float()            # 只算要檢查的腳
    return err.sum(dim=1)


def swing_height_reference(
    phase: torch.Tensor, target_height: float = 0.03, stance_ratio: float = STANCE_RATIO
) -> torch.Tensor:
    """依照每隻腳的時鐘相位產生擺動高度 [m]（shape 跟 phase 一樣）。

    [0, stance_ratio): 支撐期目標 0。
    [stance_ratio, 1): 擺動期使用半個正弦波，起點 0、中點 target_height、終點回 0。
    不使用實際接觸狀態產生目標，避免 policy 藉由不抬腳跳過懲罰。
    """
    if not (0.0 < stance_ratio < 1.0):
        raise ValueError("stance_ratio 必須在 (0, 1) 內")
    if target_height < 0.0:
        raise ValueError("target_height 不可為負值")
    u = ((phase - stance_ratio) / (1.0 - stance_ratio)).clamp(0.0, 1.0)
    height = target_height * torch.sin(math.pi * u)
    return torch.where(phase >= stance_ratio, height, torch.zeros_like(height))


def feet_swing_height_curve_rel(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.03,
    period: float = GAIT_PERIOD,
    offset: float = GAIT_OFFSET,
    stance_ratio: float = STANCE_RATIO,
) -> torch.Tensor:
    """足端相對高度追相位曲線；每台回傳 (N,) 的平方誤差 [m²]，搭配負權重。

    腳部 [左, 右] 順序必須跟 leg_phase() 一致。
    仍用另一隻腳的 link 原點當高度零點，沿用舊 Reward 的量法，不改 USD 座標定義。
    擺動腳採時鐘遮罩，不能以『故意不離地』避開這項懲罰；支撐腳不計分。
    被推 / 剛放手的 grace 內（push_grace）不罰：站立模式目標高度是 0，跨一步抬腳就會被罰。
    """
    _ = sensor_cfg  # 保留對既有 params 的介面，這項 reward 不以接觸力決定遮罩。
    phase = leg_phase(env, period, offset)                                # (N, 2)
    swing = (phase >= stance_ratio).float()
    target = swing_height_reference(phase, target_height, stance_ratio)   # (N, 2)
    asset: Articulation = env.scene[asset_cfg.name]
    z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]                  # (N, 2)
    relative_height = z - z.flip(dims=[1])                               # 相對另一隻腳
    err = (torch.square(relative_height - target) * swing).sum(dim=1)    # (N,)
    return err * (~push_grace(env)).float()


def feet_distance_signed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    min_dist: float = 0.10,
    max_dist: float = 0.25,
    left_axis: int = _LEFT_AXIS,
    left_sign: float = _LEFT_SIGN,
) -> torch.Tensor:
    """雙腳「帶正負號的橫向距離」落在 [min, max] 內得滿分 1，太窄、交叉、太開都會掉。

    lat = (左腳 − 右腳) 在機身「左方」的分量
        正常張開 → lat > 0
        交叉     → lat < 0   ← 取絕對值就分不出這個，所以一定要帶正負號

    函式形狀照 Humanoid-Gym 的 _reward_feet_distance；最低是 0.5（第二項恆為 1）。
    asset_cfg 的 body 順序必須是 [左, 右]，否則正負號整個反過來。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    feet = asset.data.body_pos_w[:, asset_cfg.body_ids, :]           # (N, 2, 3)
    d_w = feet[:, 0, :] - feet[:, 1, :]                               # 左 − 右（世界座標）
    d_b = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), d_w)   # 轉到「只有 yaw」的機身座標
    lat = left_sign * d_b[:, left_axis]                               # 左腳在右腳「左邊」多遠 [m]
    d_min = torch.clamp(lat - min_dist, max=0.0)                      # 比下限窄多少（夠寬 = 0）
    d_max = torch.clamp(lat - max_dist, min=0.0)                      # 比上限寬多少（夠窄 = 0）
    return (torch.exp(-d_min.abs() * 100) + torch.exp(-d_max.abs() * 100)) / 2


def swing_joint_deviation(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    lat_cmd_thresh: float = 0.05,
    left_axis: int = _LEFT_AXIS,
) -> torch.Tensor:
    """只在「腳離地」時懲罰該腳的關節偏離站姿（L1）。用來壓「抬腳時髖 roll 往外甩」。

    跟 joint_deviation_hip_roll 的差別：那一項整個步態週期都罰；
    支撐腳需要 roll 把重心移到腳上（罰太重會站不穩），擺動腳不需要 → 這一項只罰擺動腳。
    有側移指令（|橫向| ≥ lat_cmd_thresh m/s）時整項不罰：側移本來就要靠擺動腳的 roll 把腳往旁邊放。
    被推 / 剛放手的 grace 內（push_grace）也不罰：被往側邊推時要靠擺動腳的 roll 往旁邊跨。

    asset_cfg 的關節、sensor_cfg 的腳，順序都必須是 [左, 右]（preserve_order=True）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = (asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]).abs()   # (N, 2) [左, 右]
    swing = (~_in_contact(env, sensor_cfg)).float()                                     # (N, 2) 離地 = 1
    lat = env.command_manager.get_command("base_velocity")[:, left_axis].abs()          # 側移指令的大小
    pen = (dev * swing).sum(dim=1) * (lat < lat_cmd_thresh).float()                     # 有側移指令就整項 = 0
    return pen * (~push_grace(env)).float()


def joint_deviation_l1_grace(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    grace_scale: float = 1.0,
    lat_cmd_thresh: float | None = None,
    left_axis: int = _LEFT_AXIS,
) -> torch.Tensor:
    """= Isaac Lab 內建的 joint_deviation_l1（關節偏離預設角的 L1），被推 / 剛放手的 grace 內乘 grace_scale。

    給 joint_deviation_hip_roll 用（2026-11-02）：被往側邊推時要張開髖 roll 跨步，整項照罰會壓住跨步。
    grace_scale = 1 → 跟內建的完全一樣。
    lat_cmd_thresh（2026-12-15）：有給的話，側移指令 |橫向| ≥ 它時整項 = 0（跟 swing_hip_roll 一樣），
    側移要靠髖 roll 把腳放到旁邊，照罰會壓住側移。None → 跟以前一樣。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    pen = torch.sum(torch.abs(angle), dim=1)                                            # 內建版本的式子
    one = torch.ones_like(pen)
    pen = pen * torch.where(push_grace(env), torch.full_like(one, grace_scale), one)
    if lat_cmd_thresh is not None:
        lat = env.command_manager.get_command("base_velocity")[:, left_axis].abs()
        pen = pen * (lat < lat_cmd_thresh).float()
    return pen


def _vel_yaw_frame(env: ManagerBasedRLEnv) -> torch.Tensor:
    """機身線速度轉到 yaw frame（只轉 yaw），(N, 2)，軸的順序跟速度指令一樣。"""
    asset: Articulation = env.scene["robot"]
    v = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    return v[:, :2]


def track_lat_vel_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    lat_cmd_thresh: float = 0.05,
    left_axis: int = _LEFT_AXIS,
) -> torch.Tensor:
    """只看橫向速度的追蹤 exp(-(v_左 - 指令_左)² / std²)，只在有側移指令（|橫向| ≥ lat_cmd_thresh）時給分。（2026-12-15）

    track_lin_vel_xy_exp 的 std = 0.2，跟側移指令 0.08~0.2 同一量級：站著不動也能拿 0.37~0.85，
    側移的誘因太小。這一項 std 小，0 m/s 跟 0.1 m/s 的分數差很多。
    """
    cmd = env.command_manager.get_command(command_name)
    v = _vel_yaw_frame(env)
    err = torch.square(v[:, left_axis] - cmd[:, left_axis])
    active = (cmd[:, left_axis].abs() >= lat_cmd_thresh).float()
    return torch.exp(-err / std**2) * active


def lateral_fwd_drift_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    lat_cmd_thresh: float = 0.05,
    left_axis: int = _LEFT_AXIS,
) -> torch.Tensor:
    """有側移指令時，前後速度偏離指令的 L2：(v_前 - 指令_前)²。（2026-12-15）

    純側移（指令 vx = 0）時要 vx 也是 0，不要邊橫移邊往前 / 往後漂。
    mixed 模式（vx 也有指令）一樣適用：罰的是偏離指令，不是罰 vx 本身。
    被推 / 剛放手的 grace 內不罰（被推本來就會往前後動）。
    """
    fwd_axis = 1 - left_axis
    cmd = env.command_manager.get_command(command_name)
    v = _vel_yaw_frame(env)
    err = torch.square(v[:, fwd_axis] - cmd[:, fwd_axis])
    active = (cmd[:, left_axis].abs() >= lat_cmd_thresh) & ~push_grace(env)
    return err * active.float()


def stand_still(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    vel_thresh: float = STAND_VEL_THRESH,
    ang_thresh: float = STAND_ANG_THRESH,
) -> torch.Tensor:
    """站立模式時，懲罰腿部關節偏離預設站姿（L1）。走路時、剛被推過（recently_pushed）時不作用。

    跟「相位凍結」一起才有用：凍結移除了原地踏步，這一項把兩腳前後錯開之類的
    殘留姿勢拉回站姿。理由與權重推導見 kid_rl/gait.py::stand_still。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    dev = (asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids])
    return dev.abs().sum(dim=1) * _stand_penalty_on(env, vel_thresh, ang_thresh)   # 走路時乘 0


def stand_feet_air(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    vel_thresh: float = STAND_VEL_THRESH,
    ang_thresh: float = STAND_ANG_THRESH,
) -> torch.Tensor:
    """站立模式時，離地的腳數（0~2，權重給負值）。走路時、剛被推過（recently_pushed）時不作用。

    2026-10-09 model_3098：指令全 0 時兩腳輪流抬起 6~9 mm 原地踏步（每隻腳約一半時間離地）。
    stand_still 罰的是關節偏離站姿，抬 6 mm 的偏離很小、幾乎扣不到 → 這一項直接抓「腳離地」。

    被手扶著的時候（being_held）也不算：往左右推斜時，另一隻腳整個離地是手造成的，不是原地踏步。
    """
    in_air = (~_in_contact(env, sensor_cfg)).float().sum(dim=1)                # 0、1 或 2 隻腳離地
    return in_air * _stand_penalty_on(env, vel_thresh, ang_thresh) * (~being_held(env)).float()


def stand_joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    vel_thresh: float = STAND_VEL_THRESH,
    ang_thresh: float = STAND_ANG_THRESH,
) -> torch.Tensor:
    """站立模式時，腿部關節速度²的總和（權重給負值）。走路時、剛被推過（recently_pushed）時不作用。

    2026-10-12 model_4595：站著不動時腿部關節速度 RMS 還有 1.1 rad/s（16.5 Hz 的高頻抖動），
    腳掌被抖得慢慢往內滑，最後兩腳貼在一起、內八 3~9°（從間隙 30 mm 的出生姿勢開始也一樣）。
    stand_still 只看關節角度、stand_feet_air 只看腳有沒有離地，都抓不到「原地抖」。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids]                          # (N, 12)
    return torch.square(qd).sum(dim=1) * _stand_penalty_on(env, vel_thresh, ang_thresh)


def stand_action_l2(
    env: ManagerBasedRLEnv,
    vel_thresh: float = STAND_VEL_THRESH,
    ang_thresh: float = STAND_ANG_THRESH,
) -> torch.Tensor:
    """站立模式時，policy 原始輸出²的總和（權重給負值）。走路時、剛被推過（recently_pushed）時不作用。

    動作 a = (目標角 − 站姿) / ACTION_SCALE → 這一項罰的是「目標角」離站姿多遠，不是實際角度。

    2026-10-12 model_5094：站立時兩邊髖 roll 目標內收 −21~−24°、髖 yaw 內轉 −5~−11°，
    但兩腳互相碰撞，實際只到 −2°（髖 roll）→ 髖馬達 100% 時間頂在 8 N·m，用兩腳互頂把腿夾硬、內八。
    stand_still 罰的是「實際」角度（被碰撞擋住只偏 2°，扣很少）、stand_joint_vel 罰速度（夾硬了就不動），
    兩項都抓不到「目標角拉很遠、靠碰撞撐住」。實機的碰撞位置只要跟模擬不同，腿就會往內轉 20° 交叉。
    """
    a = env.action_manager.action                                             # (N, 12) policy 原始輸出
    return torch.square(a).sum(dim=1) * _stand_penalty_on(env, vel_thresh, ang_thresh)


# 站立對稱用：12 個腿關節（contract.LEG_JOINT_NAMES）的前 6 個是左腳、後 6 個是右腳，同一個順序
_LEFT_IDS = [i for i, n in enumerate(C.LEG_JOINT_NAMES) if n.startswith("L")]
_RIGHT_IDS = [C.LEG_JOINT_NAMES.index("R" + C.LEG_JOINT_NAMES[i][1:]) for i in _LEFT_IDS]


def stand_action_asym_l2(
    env: ManagerBasedRLEnv,
    vel_thresh: float = STAND_VEL_THRESH,
    ang_thresh: float = STAND_ANG_THRESH,
) -> torch.Tensor:
    """站立模式時，左腳和右腳 policy 輸出的差²總和（權重給負值）。走路時、剛被推過（recently_pushed）時不作用。

    為什麼「左右對稱」= 左腳動作 = 右腳動作：Q_STAND 左右相同，而且鏡射規則是「左右對調、不變號」
    （mdp/symmetry.py：roll / yaw 軸左右反平行，同一個角度值鏡射過去剛好對稱）。

    為什麼要另外加：鏡射資料擴增在站立時沒有作用。站立相位凍結在 0.025（左 0.025、右 0.525），
    鏡射會把相位 +0.5 → 0.525，那是站立時永遠不會出現的觀測，所以「站立要左右對稱」從來沒被訓練到。
    2026-10-12 model_5500：站立時左腳尖 −0.5°、右腳尖 −11°（右髖 yaw 內轉 −11°），左腳已經修好、只剩右腳內八。
    """
    a = env.action_manager.action                                             # (N, 12) policy 原始輸出
    diff = a[:, _LEFT_IDS] - a[:, _RIGHT_IDS]                                 # (N, 6)
    return torch.square(diff).sum(dim=1) * _stand_penalty_on(env, vel_thresh, ang_thresh)


class BaseHeightOverStanceFoot(ManagerTermBase):
    """獎勵機身維持站姿高度。高度 = base 原點 − 「支撐腳」腳掌 link 原點的平均高度。

    為什麼量相對支撐腳、不量世界 z：世界 z 在起伏地形上等於偷看地形（特權資訊）；
    支撐腳是哪隻由時鐘決定、位置由正向運動學算，實機上算得出來。

    為什麼寫成 class（ManagerTermBase）：需要在環境建立時「量一次」目標值，
    之後每一步重複用。Isaac Lab 在 sim.reset() + scene.update() 之後才建立 reward manager
    （manager_based_env.py 的 __init__），但那時候只有機身位置是 init_state 的，關節還在 USD 的 0 度（直腿）——
    init_state 的關節角要等第一次 reset 才寫進去。所以 __init__ 先把關節寫成預設站姿（default_joint_pos）、
    sim.forward() 更新正向運動學再量，量到的才是「預設站姿」下 base 相對腳掌原點的高度 ——
    跟 USD、站姿、link 原點偏移全部自動對上，不用手動量。
    2026-12-14 之前沒有先寫站姿：量到直腿的 0.2891 m，真正的站姿是 0.2491 m（目標高了 4 cm）。

    參數（params）：
        asset_cfg     : body_names = 兩隻腳 [左, 右]，preserve_order=True
        target_height : None = 自動量（預設）；給數字就用那個數字
        decay         : exp(−|誤差| × decay)。25 → 誤差 46 mm 時還有 0.32（kid_rl 的推導）
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        target = cfg.params.get("target_height", None)
        if target is None:
            asset = env.scene[asset_cfg.name]
            # 關節還在 USD 的 0 度（直腿）→ 先寫成預設站姿、更新正向運動學再量（見上面說明）。
            # 之後第一次 reset 會把整個狀態重寫，所以這裡改關節不影響訓練。
            q0 = asset.data.default_joint_pos.clone()
            asset.write_joint_state_to_sim(q0, torch.zeros_like(q0))
            env.sim.forward()
            feet_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]          # (N, 2)
            # 站姿下兩腳都著地 → 用兩腳平均當地面；再對所有 env 取平均成一個數字
            h = (asset.data.root_pos_w[:, 2] - feet_z.mean(dim=1)).mean().item()
            # 合理範圍檢查：KID 全高 0.57 m，base 在胸口。量出離譜的值代表
            # body 名稱/順序錯了或 data 還沒初始化 —— 寧可直接報錯也不要拿錯的目標訓練。
            if not 0.15 < h < 0.60:
                raise RuntimeError(
                    f"[BaseHeightOverStanceFoot] 自動量到的站姿高度 {h:.4f} m 不合理。"
                    "請檢查 asset_cfg 的腳掌 body，或在 params 直接給 target_height。"
                )
            target = h
            print(f"[BaseHeightOverStanceFoot] 站姿高度（base 原點 − 腳掌 link 原點）= {h:.4f} m")
        self.target_height = float(target)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        target_height: float | None = None,
        decay: float = 25.0,
        period: float = GAIT_PERIOD,
        offset: float = GAIT_OFFSET,
        stance_ratio: float = STANCE_RATIO,
    ) -> torch.Tensor:
        # target_height 參數只在 __init__ 用（None = 自動量）；這裡用量好的 self.target_height
        base_h = self.stance_height(env, asset_cfg, period, offset, stance_ratio)
        return torch.exp(-(base_h - self.target_height).abs() * decay)        # 剛好 = 1，越偏越接近 0

    @staticmethod
    def stance_height(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        period: float = GAIT_PERIOD,
        offset: float = GAIT_OFFSET,
        stance_ratio: float = STANCE_RATIO,
    ) -> torch.Tensor:
        """base 原點 − 「時鐘說該支撐的腳」腳掌 link 原點的平均高度，shape (N,)。"""
        asset: Articulation = env.scene[asset_cfg.name]
        is_stance = (leg_phase(env, period, offset) < stance_ratio).float()   # (N, 2)
        feet_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]               # (N, 2)
        # 支撐腳的平均高度當地面；clamp(min=1) 防止「沒有支撐腳」時除以 0（時鐘設計上不會發生）
        ground = (feet_z * is_stance).sum(dim=1) / is_stance.sum(dim=1).clamp(min=1.0)
        return asset.data.root_pos_w[:, 2] - ground
