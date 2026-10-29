# -*- coding: utf-8 -*-
"""
symmetry.py —— 左右鏡射資料擴增（給 RslRlSymmetryCfg 用）
==========================================================

── 要解決什麼 ──────────────────────────────────────────────────────────────
kid_rl 實測：雙腳有照時鐘交替著地，但步長左右不對稱（一腳跨大步、一腳只是跟上）。
沒有任何 reward 管步長對稱。做法是 data augmentation：每筆 (觀測, 動作) 再造一筆
「左右鏡射」的版本一起拿去訓練，policy 就被迫學到左右對稱的行為。

kid_rl 寫好了對稱函式卻不能用，因為 rsl_rl 不支援遞迴（LSTM）策略做對稱擴增。
這裡改用 MLP + 觀測歷史，所以可以直接打開。

── 鏡射規則（kidurdf.urdf：前方 +X、左方 +Y、上方 +Z）─────────────────────
矢狀面（把身體切成左右兩半的平面）的法向量是「左右軸」= Y。
    真向量（線速度、重力）      左右分量變號            (vx, vy, vz) → (vx, −vy, vz)
    軸向量（角速度）            另外兩個分量變號        (ωx, ωy, ωz) → (−ωx, ωy, −ωz)
    速度指令 (v_x, v_y, ω_z)    左右速度、yaw 變號      (v_x, −v_y, −ω_z)
    腿部關節（位置、速度、動作）左右對調；yaw、roll 再變號，pitch 不變號
    gait_phase [sin, cos]       兩個都變號（= 相位 +0.5 = 左右腳角色互換）
    standing_mode               不變

為什麼角速度跟線速度變號方式不同：角速度是「軸向量」，鏡射時要多乘一個 det = −1。
直覺：往左側翻（繞前後軸轉）鏡射後變成往右側翻 → 繞前後軸的分量要變號；
      往前點頭（繞左右軸轉）鏡射後還是往前點頭 → 繞左右軸的分量不變。

為什麼 yaw / roll 要變號、pitch 不用：URDF 的關節軸左右都一樣（不是反平行）：
    pitch（thight/calves/ankle）     ：左右都繞 +Y
    roll （ass/soles_of_feet）       ：左右都繞 −X
    yaw  （hip_joint）               ：左右都繞 −Z
對 Y 鏡射時，軸向量 (ax, ay, az) → (−ax, ay, −az)：
    pitch 軸 +Y 鏡射後還是 +Y         → 「左腳轉 θ」= 「右腳轉 θ」          → 只對調
    roll  軸 −X 鏡射後變成 +X         → 「左腳轉 θ」= 「右腳繞 −X 轉 −θ」    → 對調 + 變號
    yaw   軸 −Z 鏡射後變成 +Z         → 同上                                → 對調 + 變號
（舊 kid2026.usd 的 yaw / roll 左右反平行，所以當時只要對調。）
請用 tools/check_env.py 的 [6] 確認。

── 觀測的排列（contract.POLICY_OBS_TERMS）──────────────────────────────
Isaac Lab 的觀測歷史是「每一項各自堆疊」再串起來（observation_manager.py:423
reshape(N, -1)，最舊的在前）。history_length = H 時，policy 向量長這樣：
    [ang_vel × H | gravity × H | cmd × H | joint_pos × H | ... | standing_mode × H]
    其中 ang_vel × H = [t−H+1 的 3 維, ..., t 的 3 維]
所以鏡射時每一項要對「H 個時間點」各做一次。H 從向量長度推回來（= 寬度 / 48）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import contract as C

if TYPE_CHECKING:
    from tensordict import TensorDict

__all__ = ["compute_symmetric_states", "mirror_policy_obs", "mirror_critic_obs", "mirror_actions"]

# ---------------------------------------------------------------------------
# 觀測排列、關節順序、座標軸 —— 全部來自 contract.py（跟 env_cfg、實機共用同一份）
# ---------------------------------------------------------------------------
POLICY_TERMS = C.POLICY_OBS_TERMS
CRITIC_TERMS = C.CRITIC_OBS_TERMS
POLICY_FRAME_DIM = sum(d for _, d in POLICY_TERMS)   # 48
CRITIC_FRAME_DIM = sum(d for _, d in CRITIC_TERMS)   # 51

# 左右軸 = 「不是前方」的那個水平軸。URDF 前方 +X → 左右軸是 Y（索引 1）
LATERAL = 1 - C.FORWARD_AXIS
SAGITTAL = C.FORWARD_AXIS

# 12 個腿關節的順序 = contract.LEG_JOINT_NAMES（觀測與動作都用 preserve_order=True）
# → 對調 = 前 6 個和後 6 個交換。用名字算，不要手寫索引。
_LEG_NAMES = C.LEG_JOINT_NAMES


def _swap_perm(names: list[str]) -> list[int]:
    """左右對調的索引表：perm[i] = 第 i 個關節的鏡射夥伴在 names 裡的位置。

    夥伴用名字找：L 開頭換成 R、R 開頭換成 L（例如 LassJoint ↔ RassJoint）。
    """
    index = {n: i for i, n in enumerate(names)}    # 名字 → 位置
    perm = []
    for n in names:
        partner = ("R" + n[1:]) if n.startswith("L") else ("L" + n[1:])
        if partner not in index:
            raise ValueError(f"找不到 {n} 的鏡射夥伴 {partner}")
        perm.append(index[partner])
    return perm


LEG_SWAP = _swap_perm(_LEG_NAMES)   # [6,7,8,9,10,11,0,1,2,3,4,5]

# 對調之後要變號的關節：yaw（hip_joint）、roll（ass、soles_of_feet）。pitch 不變號（理由見檔頭）
_FLIP = ("hip_jointJoint", "assJoint", "soles_of_feetJoint")
LEG_SIGN = torch.tensor([-1.0 if n[1:] in _FLIP else 1.0 for n in _LEG_NAMES])


def _mirror_frame_block(name: str, x: torch.Tensor) -> torch.Tensor:
    """對單一觀測項套用鏡射。x 的形狀 (N, H, D)。回傳新的 tensor。"""
    y = x.clone()
    # 規則見檔案開頭的表；x[..., k] = 每個時間點的第 k 個分量
    if name in ("base_lin_vel", "projected_gravity"):          # 真向量
        y[..., LATERAL] = -x[..., LATERAL]
    elif name == "base_ang_vel":                                # 軸向量
        y[..., SAGITTAL] = -x[..., SAGITTAL]
        y[..., 2] = -x[..., 2]
    elif name == "velocity_commands":                           # (v_x, v_y, ω_z)
        y[..., LATERAL] = -x[..., LATERAL]
        y[..., 2] = -x[..., 2]
    elif name in ("joint_pos", "joint_vel", "actions"):        # 左右腿對調 + yaw/roll 變號
        y = x[..., LEG_SWAP] * LEG_SIGN.to(x.device)
    elif name == "gait_phase":                                  # sin/cos 都變號 = 相位 +0.5
        y = -x
    elif name == "standing_mode":                               # 站不站立跟左右無關
        pass
    else:
        raise ValueError(f"未定義鏡射規則的觀測項：{name}")
    return y


def _mirror_group(obs: torch.Tensor, terms: list[tuple[str, int]], frame_dim: int) -> torch.Tensor:
    """鏡射一整個觀測群組 (N, 寬度)。terms = [(項目名稱, 單幀維度), ...]，順序必須跟 env 的觀測一樣。"""
    n, width = obs.shape
    if width % frame_dim != 0:
        raise ValueError(f"觀測寬度 {width} 不是單幀 {frame_dim} 的整數倍 —— terms 跟 env cfg 不一致")
    hist = width // frame_dim                                   # 歷史長度 H（例：240 / 48 = 5）
    out = torch.empty_like(obs)
    i = 0                                                       # 目前這一項在向量裡的起點
    for name, d in terms:
        block = obs[:, i : i + d * hist].reshape(n, hist, d)    # 這一項的 H 個時間點
        out[:, i : i + d * hist] = _mirror_frame_block(name, block).reshape(n, hist * d)
        i += d * hist
    return out


def mirror_policy_obs(obs: torch.Tensor) -> torch.Tensor:
    """鏡射 actor 的觀測（48 維 × H 幀）。"""
    return _mirror_group(obs, POLICY_TERMS, POLICY_FRAME_DIM)


def mirror_critic_obs(obs: torch.Tensor) -> torch.Tensor:
    """鏡射 critic 的觀測（51 維，多一項 base_lin_vel）。"""
    return _mirror_group(obs, CRITIC_TERMS, CRITIC_FRAME_DIM)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    """鏡射動作（12 個腿關節的目標偏移）：左右腿對調 + yaw/roll 變號。"""
    return actions[:, LEG_SWAP] * LEG_SIGN.to(actions.device)


@torch.no_grad()
def compute_symmetric_states(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """rsl_rl 呼叫的介面：把 batch 擴增成 [原始, 鏡射]（2 倍）。

    介面照 isaaclab_tasks/.../mdp/symmetry/anymal.py（v2.3.2）。
    ANYmal 只鏡射 policy 群組、critic 直接複製；這裡 critic 也鏡射，
    否則 critic 看到的是「沒鏡射的世界」配上「鏡射後的動作」，估值會不一致。
    """
    obs_aug = None
    if obs is not None:
        n = obs.batch_size[0]
        obs_aug = obs.repeat(2)                     # 先複製成 2 倍大，再把後半換成鏡射版
        obs_aug["policy"][:n] = obs["policy"]
        obs_aug["policy"][n:] = mirror_policy_obs(obs["policy"])
        if "critic" in obs.keys():
            obs_aug["critic"][:n] = obs["critic"]
            obs_aug["critic"][n:] = mirror_critic_obs(obs["critic"])

    actions_aug = None
    if actions is not None:                         # 前半原始、後半鏡射，跟觀測的排法一致
        actions_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_aug, actions_aug
