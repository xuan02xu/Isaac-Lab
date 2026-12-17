# -*- coding: utf-8 -*-
"""
motion_command.py —— 速度指令改成「每台機器人抽一種動作模式」
================================================================

Isaac Lab 的 UniformVelocityCommand 是前後、左右、yaw 三個各自獨立均勻抽樣 → 幾乎每個指令都是
「斜著走 + 轉彎」的混合，「純後退」「純平移」「原地轉」這種單一動作很少出現，policy 也就練不好
（2026-10-09 model_2099 鍵盤測試：後退 0.2 只做到 0.11 m/s、左移 0.15 只做到 0.05 m/s）。

這裡每次換指令時（每 10 秒），先依 mode_probs 幫每台機器人抽一個模式，再只抽那個模式用到的軸：

    forward   純前進          前後 ∈ forward_range，其他 0
    backward  純後退          前後 ∈ backward_range，其他 0
    lateral   純左右平移      左右 = ±lateral_range（正負各半），其他 0
    turn      邊走邊轉彎      前後 ∈ turn_fwd_range、yaw = ±turn_yaw_range
    spin      原地旋轉        yaw = ±spin_yaw_range，其他 0
    mixed     原本的三軸獨立抽樣（cfg.ranges）→ 斜走之類的組合還是練得到
    march     原地踏步（2026-10-22）：指令全 0，但步態時鐘照跑、兩腳照時鐘輪流抬起
              → gait_clock.is_standing 對這些 env 回傳 False（march_mask），站立懲罰不算、
                standing_mode 觀測 = 0，抬腳 / 交替著地的 reward 照常作用、速度追蹤要求停在原地

站立（指令全 0）仍然由 rel_standing_envs 決定，跟模式無關。

stand_flat_only = True（2026-10-12）：只有「現在站在平地上」的機器人會被抽成站立，
  機率放大成 rel_standing_envs / 平地比例，整體站立的比例不變。
  為什麼：崎嶇地形（2.8 cm 起伏、7 cm 寬的腳掌）上不出力就站不穩，model_5094 / 5300 學成
  「兩腳互頂、髖 roll 滿出力夾住」來站，結果內八、腳貼在一起。實機本來就站在平地上。
  需要地形用 curriculum 模式（每一欄固定一種地形）才知道哪裡是平地；用的是機器人「現在的位置」，
  不是出生的那一格（20 秒內可能走到隔壁格）。地形外圍的邊界也是平地。

start_stand_range_s（2026-10-20）：每個 episode 一開始先站 start_stand_range_s 秒（每台隨機），指令 = 0 →
  站立模式（相位凍結、雙腳著地），時間到才換成抽好的走路指令。
  為什麼：實機一定是「站好 → 開始走」，要練到「從靜止站姿起步」。實機的相位也是從 policy 開始就算步數
  （sim2/kid2026_core.py 的 k = Isaac 的 episode_length_buf），所以模擬「先站再走」跟實機的時序一致。
  stand_flat_only 時只有出生在平地的機器人會先站（理由同上）。

adaptive_modes（2026-12-14）：依「各模式現在追得好不好」自動調整抽樣比例，練不好的多練、不讓任何一種被冷落而遺忘。
  每台機器人在一段指令（resampling_time_range，10 秒）裡逐步累積「追蹤損失」
      loss = 1 − ½ [exp(−|v_xy − cmd_xy|² / lin_std²) + exp(−(ω_z − cmd_ω)² / ang_std²)]   ∈ [0, 1]
      （= track_lin_vel_xy_yaw_frame_exp / track_ang_vel_z_world_exp 兩項 reward 的「沒拿到的比例」；0 = 完全跟上）
      開頭站立、被抽成站立的步不算；這段中途跌倒（terminated，不含 time_out）→ 這段直接記 1。
  一段結束時把它的平均損失併進該模式的 EMA（adapt_ema，每段一次）。該模式累積 adapt_min_segments 段之前不調整。
  抽樣比例 p_m ∝ mode_probs_m × clamp(loss_m / 加權平均 loss, 1/adapt_ratio_max, adapt_ratio_max)，
  最後每個 mode_probs > 0 的模式保底 adapt_min_prob：p = 保底 + (1 − 模式數 × 保底) × 上面的比例。
  mode_probs = 0 的模式永遠不抽（例如 STAGE 1、2 的 march）。
  TensorBoard：Metrics/base_velocity/mode_p_<模式>（現在的抽樣比例）、mode_loss_<模式>（追蹤損失 EMA）。
  adaptive_modes = False 時比例固定，但 mode_loss_* 照樣記錄 → 可以拿來看有沒有遺忘。

   各模式的最小速度要大於站立死區（contract.STAND_VEL_THRESH 0.064 m/s、STAND_ANG_THRESH 0.1 rad/s），
   否則會被 gait_clock.is_standing 判成站立模式、相位被凍結 → 下面的最小值都留了餘裕。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .. import contract as C

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = ["MotionModeVelocityCommand", "MotionModeVelocityCommandCfg", "MODES"]

# 所有模式的名稱；self.mode 存的是這個 tuple 的索引
MODES = ("forward", "backward", "lateral", "turn", "spin", "mixed", "march")

# 指令向量 [x, y, yaw] 裡哪一軸是前後、哪一軸是左右（kidurdf.urdf：前方 = +X → 前後 = 0、左右 = 1）
_FWD_IDX = C.FORWARD_AXIS
_LAT_IDX = 1 - C.FORWARD_AXIS


class MotionModeVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand + 動作模式。模式只在換指令時抽，episode 中途不會變。"""

    cfg: MotionModeVelocityCommandCfg

    def __init__(self, cfg: MotionModeVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # 檢查 mode_probs 的模式名稱有沒有打錯（打錯會被默默當成 0，很難發現）
        unknown = set(cfg.mode_probs) - set(MODES)
        if unknown:
            raise ValueError(f"[MotionModeVelocityCommand] 不認得的模式 {sorted(unknown)}，只能是 {MODES}")
        # 照 MODES 的順序排成機率向量，沒寫到的模式 = 0
        probs = torch.tensor([cfg.mode_probs.get(m, 0.0) for m in MODES], device=self.device)
        if probs.sum() <= 0:
            raise ValueError("[MotionModeVelocityCommand] mode_probs 全部是 0")
        self._base_probs = probs / probs.sum()                    # 使用者設定的比例（正規化成加總 = 1）
        # 自動調整用：每種模式的追蹤損失 EMA、累積了幾段；每台目前這一段的損失累加
        nm = len(MODES)
        self._mode_loss = torch.zeros(nm, device=self.device)
        self._mode_count = torch.zeros(nm, device=self.device)
        self._seg_sum = torch.zeros(self.num_envs, device=self.device)
        self._seg_n = torch.zeros(self.num_envs, device=self.device)
        self._in_reset = False
        for m in MODES:
            self.metrics[f"mode_p_{m}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"mode_loss_{m}"] = torch.zeros(self.num_envs, device=self.device)
        self.mode_probs = self._base_probs.clone()
        self._update_mode_probs()                                 # 保底比例一開始就套用
        if cfg.adaptive_modes:
            print(f"[MotionModeVelocityCommand] 模式比例自動調整：保底 {cfg.adapt_min_prob:g}、倍率 1/{cfg.adapt_ratio_max:g}~"
                  f"{cfg.adapt_ratio_max:g}、每模式 {cfg.adapt_min_segments} 段後開始調、EMA {cfg.adapt_ema:g}/段；"
                  f"起始比例 { {m: round(v, 3) for m, v in zip(MODES, self.mode_probs.tolist()) if v > 0} }")
        # 每台機器人目前的模式（索引），給除錯 / 分析用；一開始先當成 mixed
        self.mode = torch.full((self.num_envs,), MODES.index("mixed"), dtype=torch.long, device=self.device)
        self._flat_cols = None          # stand_flat_only：每一欄是不是平地 (num_cols,) bool；None = 全部當平地
        # 開頭站立：每台在第幾個 policy step 以前指令強制 = 0（跟 episode_length_buf 比；reset 時重抽）
        self._stand_until = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # 站立期間 vel_command_b 會被清成 0 → 抽好的走路指令另外存一份，時間到再放回去
        self._walk_cmd = torch.zeros_like(self.vel_command_b)
        self._held = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)   # 上一步是否在開頭站立
        # 原地踏步：換指令時抽到 "march" 模式的 env（play.py 的鍵盤模式會直接改這個）
        self.is_march = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        lo, hi = cfg.start_stand_range_s
        if not 0.0 <= lo <= hi:
            raise ValueError(f"[MotionModeVelocityCommand] start_stand_range_s 要 0 ≤ 下限 ≤ 上限，收到 {cfg.start_stand_range_s}")
        if cfg.stand_flat_only:
            self._init_flat_lookup(env)

    def _init_flat_lookup(self, env: ManagerBasedEnv):
        """算出地形的哪幾欄是平地。只在 terrain_type = "generator" 時需要（"plane" 本來就全是平地）。"""
        terrain_cfg = env.scene.terrain.cfg
        if terrain_cfg.terrain_type != "generator":
            print(f"[MotionModeVelocityCommand] 地形是 {terrain_cfg.terrain_type}，全部當平地")
            return
        gen = terrain_cfg.terrain_generator
        if not gen.curriculum:
            raise ValueError(
                "[MotionModeVelocityCommand] stand_flat_only 需要 terrain_generator.curriculum = True"
                "（random 模式每一格隨機抽地形，不知道哪一格是平地）"
            )
        names = list(gen.sub_terrains.keys())
        props = torch.tensor([c.proportion for c in gen.sub_terrains.values()], dtype=torch.float64)
        cum = torch.cumsum(props / props.sum(), dim=0)
        # 跟 TerrainGenerator._generate_curriculum_terrains 同一個公式：第 j 欄的地形 = 第一個 j/num_cols + 0.001 < cumsum 的種類
        kinds = [int(torch.nonzero(j / gen.num_cols + 0.001 < cum)[0]) for j in range(gen.num_cols)]
        flat = [names[k] in self.cfg.flat_sub_terrains for k in kinds]
        self._flat_cols = torch.tensor(flat, dtype=torch.bool, device=self.device)
        self._grid = (gen.num_rows, gen.num_cols, gen.size[0], gen.size[1])
        self._flat_frac = max(sum(flat) / gen.num_cols, 1e-6)
        print(f"[MotionModeVelocityCommand] 站立只在平地：平地欄 {[j for j, f in enumerate(flat) if f]}"
              f"（{sum(flat)}/{gen.num_cols}），平地上站立機率 {min(self.cfg.rel_standing_envs / self._flat_frac, 1.0):.2f}")

    def _on_flat(self, env_ids: torch.Tensor) -> torch.Tensor:
        """這些機器人「現在的位置」是不是在平地格（或地形外圍的邊界）。shape (len(env_ids),) bool。"""
        nr, nc, sx, sy = self._grid
        # 第 (row, col) 格的中心 = ((row + 0.5)·sx − nr·sx/2, (col + 0.5)·sy − nc·sy/2)（TerrainGenerator 的排法）
        xy = self.robot.data.root_pos_w[env_ids, :2]
        row = torch.floor((xy[:, 0] + nr * sx / 2) / sx).long()
        col = torch.floor((xy[:, 1] + nc * sy / 2) / sy).long()
        inside = (row >= 0) & (row < nr) & (col >= 0) & (col < nc)
        return ~inside | self._flat_cols[col.clamp(0, nc - 1)]

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        self._in_reset = True                                 # _resample_command 結算上一段時要知道是不是因為跌倒而重置
        try:
            extras = super().reset(env_ids)                   # 重抽這一段的走路指令（10 秒計時從現在開始）
        finally:
            self._in_reset = False
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None or env_ids == slice(None) \
            else torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(ids) > 0:
            # 開頭要站幾個 policy step：在 start_stand_range_s 之間均勻抽，換算成步數
            sec = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.start_stand_range_s)
            steps = torch.round(sec / self._env.step_dt).long()
            if self._flat_cols is not None:
                steps = steps * self._on_flat(ids).long()     # 不在平地上 → 不先站，直接走
            self._stand_until[ids] = steps
            # reset 不會呼叫 _update_command → 自己補一次，reset 後的第一個觀測就是站立指令
            self._update_command()
        return extras

    def _update_command(self):
        # 開頭站立的時間還沒到 → 指令 = 0（episode_length_buf：reset 後經過的 policy step 數）
        holding = self._env.episode_length_buf < self._stand_until
        # 剛站完的這一步 → 放回抽好的走路指令（下面 super() 會再把 is_standing_env 的歸零）
        released = self._held & ~holding
        self.vel_command_b[released] = self._walk_cmd[released]
        super()._update_command()                             # 站立 env（is_standing_env）指令歸零
        self.vel_command_b[holding] = 0.0
        self._held = holding

    def _update_metrics(self):
        super()._update_metrics()
        # 這一步的追蹤損失（量法跟 track_lin_vel_xy_yaw_frame_exp / track_ang_vel_z_world_exp 一樣）
        d = self.robot.data
        v = quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)[:, :2]
        lin = torch.exp(-torch.square(v - self.vel_command_b[:, :2]).sum(dim=1) / self.cfg.adapt_lin_std**2)
        ang = torch.exp(-torch.square(d.root_ang_vel_w[:, 2] - self.vel_command_b[:, 2]) / self.cfg.adapt_ang_std**2)
        loss = 1.0 - 0.5 * (lin + ang)
        holding = self._env.episode_length_buf < self._stand_until
        valid = (~self.is_standing_env & ~holding).float()   # 站著的步不算（那不是在練這個模式）
        self._seg_sum += loss * valid
        self._seg_n += valid
        for i, m in enumerate(MODES):
            self.metrics[f"mode_p_{m}"][:] = self.mode_probs[i]
            self.metrics[f"mode_loss_{m}"][:] = self._mode_loss[i]

    def _finish_segments(self, env_ids: torch.Tensor):
        """env_ids 這幾台的上一段指令結束：平均損失併進該模式的 EMA，然後清空累加。全部用 tensor 運算，不同步 GPU。"""
        n = self._seg_n[env_ids]
        seg = self._seg_sum[env_ids] / n.clamp(min=1.0)
        if self._in_reset:
            tm = getattr(self._env, "termination_manager", None)
            if tm is not None:
                seg = torch.where(tm.terminated[env_ids], torch.ones_like(seg), seg)   # 跌倒 → 這段記 1
        has = (n > 0).float()
        modes = self.mode[env_ids]
        nm = len(MODES)
        cnt = torch.zeros(nm, device=self.device).scatter_add_(0, modes, has)
        tot = torch.zeros(nm, device=self.device).scatter_add_(0, modes, seg * has)
        mean = tot / cnt.clamp(min=1.0)
        # k 段一起進來 = EMA 連續更新 k 次（每次都往同一個平均靠）；第一次有資料就直接用它當起點
        a = 1.0 - (1.0 - self.cfg.adapt_ema) ** cnt
        a = torch.where(self._mode_count == 0, torch.ones_like(a), a)
        self._mode_loss = torch.where(cnt > 0, self._mode_loss + a * (mean - self._mode_loss), self._mode_loss)
        self._mode_count += cnt
        self._seg_sum[env_ids] = 0.0
        self._seg_n[env_ids] = 0.0

    def _update_mode_probs(self):
        """依各模式的追蹤損失算抽樣比例（adaptive_modes = False 時只套保底）。全部用 tensor 運算。"""
        base = self._base_probs
        active = base > 0
        ratio = torch.ones_like(base)
        if self.cfg.adaptive_modes:
            ready = active & (self._mode_count >= self.cfg.adapt_min_segments)
            rf = ready.float()
            mean_loss = (base * self._mode_loss * rf).sum() / (base * rf).sum().clamp(min=1e-9)
            r = self.cfg.adapt_ratio_max
            adapt = (self._mode_loss / mean_loss.clamp(min=1e-6)).clamp(1.0 / r, r)
            ratio = torch.where(ready, adapt, ratio)
        w = base * ratio
        p = w / w.sum()
        k = active.sum()
        floor = torch.clamp(torch.full_like(p, self.cfg.adapt_min_prob), max=1.0 / k.float())
        self.mode_probs = torch.where(active, floor + (1.0 - k * floor) * p, torch.zeros_like(p))

    def march_mask(self) -> torch.Tensor:
        """現在正在原地踏步的 env（gait_clock.is_marching 用）。(N,) bool

        抽到 march、但這段被抽成站立（is_standing_env）或還在開頭站立時間內 → 不算踏步（要站）。
        """
        holding = self._env.episode_length_buf < self._stand_until
        return self.is_march & ~self.is_standing_env & ~holding

    def _resample_command(self, env_ids: Sequence[int]):
        # 先照原本的方式抽（= mixed 模式，也順便決定哪些 env 是站立）
        super()._resample_command(env_ids)
        # env_ids 可能是 list 或 slice 以外的序列 → 統一轉成 tensor 才能拿來做索引
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(env_ids) == 0:
            return
        if self._flat_cols is not None:
            # 站立只給平地上的機器人，機率放大讓整體比例不變（父類別抽的 is_standing_env 蓋掉）
            p = min(self.cfg.rel_standing_envs / self._flat_frac, 1.0)
            lucky = torch.rand(len(env_ids), device=self.device) < p
            self.is_standing_env[env_ids] = lucky & self._on_flat(env_ids)
        # 上一段結束：結算追蹤損失、更新抽樣比例，再照新的比例抽模式
        self._finish_segments(env_ids)
        self._update_mode_probs()
        # 每台機器人照 mode_probs 抽一個模式
        mode = torch.multinomial(self.mode_probs, len(env_ids), replacement=True)
        self.mode[env_ids] = mode

        n = len(env_ids)
        cmd = torch.zeros(n, 3, device=self.device)                # 單一模式的指令：沒用到的軸維持 0

        def uni(rng):
            """在 rng = (下限, 上限) 之間均勻抽 n 個值。"""
            return torch.empty(n, device=self.device).uniform_(*rng)

        def signed(rng):
            """大小從 rng 抽、正負號各一半（左右平移 / 左右轉用）。"""
            sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            return uni(rng) * sign

        fwd = C.FORWARD_SIGN                                         # 「往前」在指令軸上的正負號
        is_m = {m: mode == MODES.index(m) for m in MODES}            # 模式名稱 → (n,) bool：哪些 env 是這個模式
        # 每一行只改「屬於該模式的 env」，其他 env 保留原值（torch.where 的第三個參數）
        cmd[:, _FWD_IDX] = torch.where(is_m["forward"], fwd * uni(self.cfg.forward_range), cmd[:, _FWD_IDX])
        cmd[:, _FWD_IDX] = torch.where(is_m["backward"], fwd * uni(self.cfg.backward_range), cmd[:, _FWD_IDX])
        cmd[:, _LAT_IDX] = torch.where(is_m["lateral"], signed(self.cfg.lateral_range), cmd[:, _LAT_IDX])
        cmd[:, _FWD_IDX] = torch.where(is_m["turn"], fwd * uni(self.cfg.turn_fwd_range), cmd[:, _FWD_IDX])
        cmd[:, 2] = torch.where(is_m["turn"], signed(self.cfg.turn_yaw_range), cmd[:, 2])
        cmd[:, 2] = torch.where(is_m["spin"], signed(self.cfg.spin_yaw_range), cmd[:, 2])

        # march 模式：cmd 維持全 0（上面沒有任何一行改到它）
        self.is_march[env_ids] = is_m["march"]
        # mixed 模式保留 super() 抽好的三軸指令，其他模式換成上面組好的 cmd
        # （站立 env 不用在這裡處理：父類別的 _update_command 每一步都會把它們的指令歸零）
        keep_mixed = is_m["mixed"].unsqueeze(1)
        self.vel_command_b[env_ids] = torch.where(keep_mixed, self.vel_command_b[env_ids], cmd)
        self._walk_cmd[env_ids] = self.vel_command_b[env_ids]   # 開頭站立結束時要放回去的指令


@configclass
class MotionModeVelocityCommandCfg(UniformVelocityCommandCfg):
    """MotionModeVelocityCommand 的設定。其他欄位（ranges、rel_standing_envs…）跟 UniformVelocityCommandCfg 一樣。"""

    class_type: type = MotionModeVelocityCommand                # Isaac Lab 用這個欄位決定要建立哪個類別

    stand_flat_only: bool = False
    """True = 只有站在平地上的機器人會被抽成站立（需要地形 curriculum = True）。"""

    flat_sub_terrains: tuple = ("flat",)
    """哪些 sub_terrains 的名字算平地。"""

    start_stand_range_s: tuple[float, float] = (0.0, 0.0)
    """每個 episode 開頭先站幾秒（每台在這個範圍內隨機）。(0, 0) = 不先站，一開始就是抽到的指令。"""

    mode_probs: dict = {"mixed": 1.0}
    """各模式被抽到的比例（不用加總成 1，會自動正規化）。預設只有 mixed = 原本的行為。"""

    adaptive_modes: bool = False
    """True = 依各模式的追蹤損失自動調整抽樣比例（說明見檔案開頭）。False = 固定 mode_probs（仍套保底、仍記錄損失）。"""

    adapt_min_prob: float = 0.06
    """每個 mode_probs > 0 的模式最少佔多少（防遺忘的保底）。模式太多放不下時自動降成 1 / 模式數。"""

    adapt_ratio_max: float = 3.0
    """相對 mode_probs 最多放大 / 縮小幾倍。"""

    adapt_ema: float = 0.01
    """每結束一段指令，該模式損失 EMA 往這段的平均靠多少。0.01 ≈ 看最近 100 段。"""

    adapt_min_segments: int = 50
    """一個模式累積幾段之後才開始調整它的比例（資料太少時雜訊大）。"""

    adapt_lin_std: float = 0.2
    """追蹤損失的線速度容許誤差 [m/s]，跟 track_lin_vel_xy_exp 的 std 一致。"""

    adapt_ang_std: float = 0.5
    """追蹤損失的角速度容許誤差 [rad/s]，跟 track_ang_vel_z_exp 的 std 一致。"""

    forward_range: tuple[float, float] = (0.1, 0.5)      # m/s，往前
    backward_range: tuple[float, float] = (-0.3, -0.1)   # m/s，往後（負值）
    lateral_range: tuple[float, float] = (0.08, 0.2)     # m/s，大小；左右各半
    turn_fwd_range: tuple[float, float] = (0.1, 0.4)     # m/s，轉彎時的前進速度
    turn_yaw_range: tuple[float, float] = (0.3, 1.0)     # rad/s，大小；左右轉各半
    spin_yaw_range: tuple[float, float] = (0.3, 1.0)     # rad/s，大小；左右轉各半
