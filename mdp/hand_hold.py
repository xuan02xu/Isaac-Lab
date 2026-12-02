# -*- coding: utf-8 -*-
"""
hand_hold.py —— 「用手推、扶著」：照時間表推軀幹、扶著、放手（2026-10-29；10-30 改成時間表，可選「固定力」或「扶在某個角度」）
===================================================================================================================

── 要模擬什麼 ──────────────────────────────────────────────────────────────
人站在機器人旁邊，用手掌貼著軀幹推（前、後、左、右或斜的），推到它整台斜過去（往前推 → 腳跟離地、
靠腳尖撐），然後手停在那裡「扶著」幾秒，最後放手。機器人要做到：
    被推、被扶著的時候 —— 不摔、盡量維持站姿
    放手之後            —— 腳跟（或腳掌邊緣）落回地面，回到正常站姿

跟 push.py 的「推」不一樣：push.py 是瞬間的衝量（一拍就走），這裡是持續好幾秒的力。

── 時間表（schedule）──────────────────────────────────────────────────────
每個 episode 照一張表推，表裡每一行 = 一次「推 → 扶 → 放手」：

扶法有兩種，每一行自己選（hold_deg 和 hold_N 只能寫一個）：

  ① 扶在某個角度（hold_deg）：推到軀幹斜 hold_deg 度就停住，手自動調整力氣維持在那個角度
    dict(t=3.0,            # 第幾秒開始推（episode 開始算）
         dir="front",      # 往哪推：front / back / left / right / 角度（度）/ 好幾個裡面隨機挑 / "any" = 360° 隨機
         hold_deg=6.0,     # 推到斜幾度就停住 [度]（軀幹從「開始推的那一刻」往推的方向多斜幾度）
         max_N=30.0,       # 手最多出多大力 [N]（預設 30）。機器人往回頂時手最多頂到這麼大
         push_s=0.5,       # 花幾秒推到 hold_deg（目標角度從 0 線性加上去）
         hold_s=3.0,       # 扶幾秒
         drop=1.0,         # 直接放手的機率（1 = 一定直接放、0 = 一定慢慢收）
         release_s=0.5)    # 慢慢收手時，目標角度花幾秒從 hold_deg 降回 0

  ② 固定力（hold_N）：不管機器人斜到哪，一直用這個力推
    dict(t=3.0, dir="front",
         push_N=12.0,      # 推的力 [N]：push_s 秒內從 0 加到這麼大
         push_s=0.5,
         hold_N=6.0,       # 扶的力 [N]：推完之後一直維持這麼大（力 < 推倒它需要的力 → 停在某個角度；> → 倒）
         hold_s=3.0, drop=1.0,
         release_s=0.5)    # 慢慢收手時，花幾秒從 hold_N 降到 0

數字都可以寫成範圍 (最小, 最大)：每台機器人、每個 episode 各自在範圍內抽一個值（訓練用，避免每次都一樣）。
寫單一數字 = 固定值（預覽 / Play 用，每次都一樣好比較）。

── ① 扶在某個角度：手怎麼決定出多少力（PID）──────────────────────────────────
    θ      = 軀幹從開始推那一刻起，往推的方向多斜了幾度（跟 tools/preview_hold.py 印的「斜°」同一個量法）
    θ_目標 = hold_deg × s（s：推的時候 0→1、扶的時候 1、慢慢收手時 1→0）
    誤差 e = θ_目標 − θ
    力     = Kp·e  +  Ki·∫e dt  −  Kd·(θ 的變化速度)，夾在 [0, max_N]
        Kp：差 1° 多出 tilt_kp N         → 斜不夠就加力
        Ki：差 1° 每秒再多加 tilt_ki N   → 慢慢補到「剛好停在目標」（只有 Kp 的話會一直差一點）；只在「扶」的時候累加
        Kd：每秒往前倒 1° 少出 tilt_kd N → 不會推過頭、不會晃
    機器人自己往推的方向倒過頭（θ > 目標）→ 力降到 0（手只能推不能拉），要靠它自己救回來。
    Kp 7、Ki 7、Kd 0.5 是用簡化模型（整台 = 繞腳底轉的棍子，腳跟離地後只剩重力）掃出來的：
      重心高 / 腳尖力臂 / 腳踝剛性 / 慣量 / 質量各抖 ±20~50%，目標 2~8° 都停在目標 ±0.05°、衝過頭 ≤ 0.06°。
      實機 / Isaac Sim 的動態更複雜，第一次用 tools/preview_hold.py 確認「斜°」有停在 hold_deg。
    ⚠️ hold_deg 超過「臨界角」（重心超過腳尖，簡化模型 ≈ asin(腳尖力臂 / 重心高) ≈ 8~12°）時，
       手只能推不能拉，一定會倒 —— 那不是控制器的問題，是物理上撐不住。

── ② 固定力：力的時間曲線 ──────────────────────────────────────────────────
     力
      │      push_N
      │      ╱╲
      │     ╱  ╲_______ hold_N ________
      │    ╱                           ╲      ← 慢慢收手（release_s）；直接放手 = 這裡垂直掉到 0
      │   ╱                             ╲
    0 └──┴──────┴─────────────────────────┴────→ 時間
         t   t+push_s           t+push_s+hold_s

方向在開始推的那一刻決定（相對機器人當時的朝向），推的過程中不跟著機器人轉。
手掌只能推、不能拉：力永遠是往推的方向、≥ 0。

什麼時候「不推」：
    只在站立模式推（gait_clock.is_standing），而且要先站穩 min_stand_s 秒、上一次放手的 grace 也結束了。
    到了表上的時間條件還不成立 → 等；等到「下一行」的時間也到了還不行 → 這一行跳過。
    推到一半指令變成走路 → 直接放手。

── 獎勵怎麼配合（gait_clock / posture / foot_orientation 讀這裡寫的狀態）───────
被推 / 扶著（active）和放手後 grace_s 秒內（recovering），姿態相關的懲罰暫停：
    機身傾斜（flat_orientation、base_pitch_backward）、腳掌 roll、腳掌 pitch 參考、站立時腳離地
    → 傾斜是手造成的，罰了只會教它「跟手對抗、硬把腳跟壓回地面」
被扶著的時候「站姿」懲罰照算（stand_still、stand_joint_vel、stand_action…）：
    使用者要的是「維持站姿、整台斜過去」—— 關節都在站姿、只有腳掌繞著腳尖轉，正好不會被罰
放手後 grace_s 秒內，站立懲罰也暫停（跟被推一樣），讓它可以大動作、必要時跨一步站回來。

狀態存在 env 上的 _kid_hold（SimpleNamespace）：
    active     (N,) bool   正在推 / 扶 / 收手
    recovering (N,) bool   放手後 grace_s 秒內
    force_w    (N, 3)      手現在的力（世界座標，N）—— 給預覽 / 除錯看
沒有建這個 event 時（KID_HOLD=0）不會有 _kid_hold，讀的函式一律當成「沒被扶」。

── 力怎麼加到模擬裡（Isaac Lab v2.3.2）────────────────────────────────────
asset.permanent_wrench_composer.set_forces_and_torques(...)：存一個外力，之後「每個物理步」都會套用
（Articulation.write_data_to_sim），直到下一次 set 或這台 reset。這個 event 每個 policy step（20 ms）更新一次。

⚠️ 不用 is_global=True：composer 把世界座標的力轉成連桿座標時，用的是「快取」的連桿姿態，
   只有在 composer.reset() 之後才會重新讀（v2.3.2 utils/wrench_composer.py 的 _link_poses_updated）。
   這裡每一步都 set、中間不一定有 reset → 轉換會用到舊的姿態。所以自己用軀幹「現在」的姿態轉好，
   再用 is_global=False（連桿座標）丟進去。
"""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul

from .. import contract as C
from .gait_clock import is_standing

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

__all__ = ["HandHold", "ATTR", "DIRECTIONS_DEG", "STAGE_NAMES", "parse_schedule", "tilt_toward_deg"]

ATTR = "_kid_hold"

# 各階段的編號（self.stage 存的值）
IDLE, PUSH, HOLD, RELEASE = 0, 1, 2, 3
STAGE_NAMES = {IDLE: "─", PUSH: "推", HOLD: "扶", RELEASE: "收"}

# 計時的容許誤差：時間是每步 +0.02 累加的 float32，0.5 s 累加 25 次可能是 0.49999997 →
#   比較「到了沒」時多給 1e−6（Isaac Lab 的 event_manager 也是這樣比的）
EPS = 1e-6

# 方向的角度：從機器人的「正前方」逆時針量（往左轉為正），單位度。
#   front = 從背後往前推（往前傾、腳跟離地）     back  = 從胸口往後推（往後傾、腳尖離地）
#   left  = 從右邊往左推（往左傾）              right = 從左邊往右推（往右傾）
DIRECTIONS_DEG = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}

# 時間表每一行的數值欄位（順序 = 內部 tensor 的欄）。dir 另外處理。
FIELDS = ("t", "push_N", "push_s", "hold_N", "hold_s", "drop", "release_s", "hold_deg", "max_N")
_DEFAULT_ROW = dict(push_s=0.5, hold_s=2.0, drop=0.5, release_s=0.5, dir="any")
_DEFAULT_MAX_N = 30.0           # 扶在某個角度時，手最多出多大力 [N]（沒寫 max_N 時）


def _as_range(v) -> tuple[float, float]:
    """單一數字 → (v, v)；(最小, 最大) → 原樣。True / False（drop 用）→ 1 / 0。"""
    if isinstance(v, bool):
        v = 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v), float(v)
    lo, hi = v
    return float(lo), float(hi)


def _as_dirs(v) -> list[float] | None:
    """dir 欄位 → 角度清單（度）；"any" → None（360° 隨機）。"""
    if isinstance(v, str):
        if v == "any":
            return None
        if v not in DIRECTIONS_DEG:
            raise ValueError(f"[HandHold] dir 只能是 {list(DIRECTIONS_DEG)}、角度、清單或 'any'，收到 {v!r}")
        return [DIRECTIONS_DEG[v]]
    if isinstance(v, (int, float)):
        return [float(v)]
    return [x for item in v for x in _as_dirs(item)]


def parse_schedule(schedule) -> tuple[torch.Tensor, torch.Tensor, list, torch.Tensor]:
    """時間表 → (下限 (E, F), 上限 (E, F), 每一行的方向清單, 每一行是不是「扶在某個角度」(E,) bool)。

    順便檢查打錯的欄位、兩種扶法混在同一行、不合理的數字。
    """
    if len(schedule) == 0:
        raise ValueError("[HandHold] schedule 是空的（要關掉請不要建這個 event，見 env_cfg 的 KID_HOLD）")
    lo, hi, dirs, use_deg = [], [], [], []
    for i, row in enumerate(schedule):
        unknown = set(row) - set(FIELDS) - {"dir"}
        if unknown:
            raise ValueError(f"[HandHold] schedule 第 {i} 行有不認得的欄位 {sorted(unknown)}，只能是 {list(FIELDS) + ['dir']}")
        if "t" not in row:
            raise ValueError(f"[HandHold] schedule 第 {i} 行少了 t（第幾秒開始推）")
        deg = "hold_deg" in row
        if deg and "hold_N" in row:
            raise ValueError(f"[HandHold] schedule 第 {i} 行 hold_deg（扶在某個角度）和 hold_N（固定力）只能寫一個")
        if deg:
            extra = {"push_N"} & set(row)
            if extra:
                raise ValueError(f"[HandHold] schedule 第 {i} 行用 hold_deg 時不用寫 push_N（力由手自己調，上限是 max_N）")
            r = {**_DEFAULT_ROW, "max_N": _DEFAULT_MAX_N, "push_N": 0.0, "hold_N": 0.0, **row}
            if _as_range(r["hold_deg"])[1] >= 30.0:
                raise ValueError(f"[HandHold] schedule 第 {i} 行 hold_deg 上限 {r['hold_deg']} 太大（bad_orientation 46° 就算摔倒）")
        else:
            for need in ("push_N", "hold_N"):
                if need not in row:
                    raise ValueError(f"[HandHold] schedule 第 {i} 行少了 {need}（或改用 hold_deg = 扶在某個角度）")
            if "max_N" in row:
                raise ValueError(f"[HandHold] schedule 第 {i} 行 max_N 只給 hold_deg 用；固定力就是 push_N / hold_N")
            r = {**_DEFAULT_ROW, "hold_deg": 0.0, "max_N": 0.0, **row}
        rng = [_as_range(r[k]) for k in FIELDS]
        for k, (a, b) in zip(FIELDS, rng):
            if not 0.0 <= a <= b:
                raise ValueError(f"[HandHold] schedule 第 {i} 行 {k} 要 0 ≤ 最小 ≤ 最大，收到 {r[k]}")
        if rng[FIELDS.index("drop")][1] > 1.0:
            raise ValueError(f"[HandHold] schedule 第 {i} 行 drop 是機率，要在 0~1，收到 {r['drop']}")
        lo.append([a for a, _ in rng])
        hi.append([b for _, b in rng])
        dirs.append(_as_dirs(r["dir"]))
        use_deg.append(deg)
    return torch.tensor(lo), torch.tensor(hi), dirs, torch.tensor(use_deg)


class HandHold(ManagerTermBase):
    """虛擬的手：照時間表用指定的力推軀幹、扶著、放手。用在 EventTerm(mode="interval")。

    interval_range_s 要設成 (0, 0)：每個 policy step 都會被呼叫一次（event_manager 每步 time_left −= dt，
    < 1e−6 就呼叫，再重抽 0）。被呼叫時不管 env_ids，一次更新全部的機器人。

    參數（params）：
        asset_cfg   : 機器人 + 被推的那個 body（軀幹 WaistLink，只能一個）
        schedule    : 時間表（見檔頭）
        force_scale : 所有 push_N / hold_N 乘上這個倍率（接續訓練時慢慢加大用）。hold_deg 的行不受影響
        tilt_kp     : 扶在某個角度時，差 1° 多出幾 N
        tilt_ki     : 扶在某個角度時，差 1° 每秒再多加幾 N
        tilt_kd     : 扶在某個角度時，每秒往推的方向倒 1° 少出幾 N
        grace_s     : 放手後幾秒內，站立 / 姿態懲罰暫停
        min_stand_s : 站立模式要持續多久才可以推（剛停下來先讓它站穩）
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # params 沒寫到的用 __call__ 的預設值（manager 只會把 cfg.params 裡有的傳進 __call__）
        p = {**_call_defaults(), **cfg.params}
        self.p = p
        a_cfg = p["asset_cfg"]
        self.asset = env.scene[a_cfg.name]
        ids = list(a_cfg.body_ids) if not isinstance(a_cfg.body_ids, slice) else []
        if len(ids) != 1:
            raise ValueError(f"[HandHold] asset_cfg 要剛好選到一個 body（軀幹），收到 body_ids = {a_cfg.body_ids}")
        self.body_id = ids[0]
        # self.device 不能自己設：ManagerTermBase 已經有唯讀的 device property（= env.device），設了會 AttributeError
        n, dev = env.num_envs, env.device
        self.n = n
        lo, hi, self.dirs, use_deg = parse_schedule(p["schedule"])
        self.lo, self.hi = lo.to(dev), hi.to(dev)                # (E, F)
        self.row_deg = use_deg.to(dev)                           # (E,) 每一行是不是「扶在某個角度」
        self.n_rows = lo.shape[0]
        self._col = {k: i for i, k in enumerate(FIELDS)}

        # ── 每台機器人的狀態 ──
        self.stage = torch.full((n,), IDLE, dtype=torch.long, device=dev)
        self.row = torch.zeros(n, dtype=torch.long, device=dev)        # 下一個要推的是時間表第幾行
        self.cur_row = torch.zeros(n, dtype=torch.long, device=dev)    # 現在在推的是第幾行
        self.start_t = torch.zeros(n, self.n_rows, device=dev)         # 這個 episode 每一行的開始時間（抽好的）
        self.t = torch.zeros(n, device=dev)                            # 在目前這個階段過了幾秒
        self.grace_left = torch.zeros(n, device=dev)                   # 放手後的 grace 還剩幾秒
        self.stand_time = torch.zeros(n, device=dev)                   # 已經連續站立幾秒
        # 這一次推抽到的值
        self.push_N = torch.zeros(n, device=dev)
        self.push_s = torch.zeros(n, device=dev)
        self.hold_N = torch.zeros(n, device=dev)
        self.hold_s = torch.zeros(n, device=dev)
        self.release_s = torch.zeros(n, device=dev)
        self.drop = torch.zeros(n, dtype=torch.bool, device=dev)
        # 扶在某個角度（hold_deg）用的
        self.use_deg = torch.zeros(n, dtype=torch.bool, device=dev)    # 這一次是不是「扶在某個角度」
        self.hold_deg = torch.zeros(n, device=dev)                     # 目標角度 [度]
        self.max_N = torch.zeros(n, device=dev)                        # 手最多出多大力 [N]
        self.q_ref = torch.zeros(n, 4, device=dev)                     # 開始推那一刻的軀幹姿態
        self.q_ref[:, 0] = 1.0
        self.integ = torch.zeros(n, device=dev)                        # PID 的積分項（已經乘過 Ki，單位 N）
        self.tilt_deg = torch.zeros(n, device=dev)                     # 現在往推的方向多斜幾度（給預覽看）
        self.dir_w = torch.zeros(n, 2, device=dev)                     # 推的方向（世界座標 xy，單位向量）
        self.force_w = torch.zeros(n, 3, device=dev)                   # 手現在的力（世界座標）
        # 預覽用（tools/preview_hold.py），訓練不用：
        #   dir_deg_per_env   每台固定一個方向（度，(N,) tensor）。None = 照時間表的 dir
        #   scale_per_env     每台的力再乘一個倍率（(N,) tensor）。None = 1。用來一次比較好幾種力
        #   hold_deg_per_env  每台的 hold_deg 換成這個（度，(N,) tensor；只影響 hold_deg 的行）。None = 照時間表
        self.dir_deg_per_env: torch.Tensor | None = None
        self.scale_per_env: torch.Tensor | None = None
        self.hold_deg_per_env: torch.Tensor | None = None
        self.state = SimpleNamespace(
            active=torch.zeros(n, dtype=torch.bool, device=dev),
            recovering=torch.zeros(n, dtype=torch.bool, device=dev),
            force_w=self.force_w,
        )
        setattr(env, ATTR, self.state)
        self.reset()

    # ------------------------------------------------------------------ 小工具
    def _sample(self, field: str, rows: torch.Tensor) -> torch.Tensor:
        """rows 這幾行（每台一個行號）的 field 欄，在 [下限, 上限] 之間各抽一個值。"""
        c = self._col[field]
        lo, hi = self.lo[rows, c], self.hi[rows, c]
        return lo + (hi - lo) * torch.rand(len(rows), device=self.device)

    def _publish(self):
        """把 active / recovering 寫到 env._kid_hold（reward 函式讀這兩個）。"""
        self.state.active[:] = self.stage != IDLE
        self.state.recovering[:] = (self.stage == IDLE) & (self.grace_left > EPS)

    def _to_idle(self, mask: torch.Tensor, grace_s: float):
        """mask 這幾台放手：回到 IDLE、開始 grace 計時。"""
        if not bool(mask.any()):
            return
        self.stage[mask] = IDLE
        self.t[mask] = 0.0
        self.integ[mask] = 0.0
        self.grace_left[mask] = grace_s

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids=None):
        """episode 重新開始：不在推、沒有 grace、從時間表第 0 行開始，重抽每一行的開始時間。

        外力本身不用在這裡清：Articulation.reset(env_ids) 會把 permanent_wrench_composer 清成 0，
        下一次 __call__ 也會重新 set（不在推的 = 0）。
        """
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            ids = torch.arange(self.n, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(ids) == 0:
            return
        self.stage[ids] = IDLE
        self.row[ids] = 0
        self.t[ids] = 0.0
        self.grace_left[ids] = 0.0
        self.stand_time[ids] = 0.0
        self.force_w[ids] = 0.0
        self.integ[ids] = 0.0
        self.tilt_deg[ids] = 0.0
        c = self._col["t"]
        lo, hi = self.lo[:, c], self.hi[:, c]                                   # (E,)
        self.start_t[ids] = lo + (hi - lo) * torch.rand(len(ids), self.n_rows, device=self.device)
        self._publish()

    # ------------------------------------------------------------------ 每一步
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg,
        schedule: list,
        force_scale: float = 1.0,
        grace_s: float = 1.0,
        min_stand_s: float = 1.0,
        tilt_kp: float = 7.0,
        tilt_ki: float = 7.0,
        tilt_kd: float = 0.5,
    ):
        dt = env.step_dt
        data = self.asset.data
        standing = is_standing(env)                                      # (N,) bool：站立模式（不含原地踏步）
        ep_time = env.episode_length_buf.float() * dt                    # (N,) 這個 episode 過了幾秒

        # ── 1. 計時 ────────────────────────────────────────────────────
        # 一律用 copy_（原地更新），不要 self.x = torch.where(...)：
        #   rsl_rl 收資料時 env.step 在 torch.inference_mode 裡跑，在裡面「新建」的 tensor 會變成 inference tensor，
        #   之後在 inference_mode 外面 reset（原地寫入）就會 RuntimeError。原地更新的話一直是一般 tensor。
        self.stand_time.copy_(torch.where(standing, self.stand_time + dt, torch.zeros_like(self.stand_time)))
        idle = self.stage == IDLE
        self.grace_left.copy_((self.grace_left - dt).clamp(min=0.0))
        self.t.copy_(torch.where(idle, self.t, self.t + dt))

        # ── 2. 推到一半不站了（指令變成走路）→ 直接放手 ───────────────────────
        self._to_idle(~idle & ~standing, grace_s)

        # ── 3. 階段切換 ──────────────────────────────────────────────────
        go_hold = (self.stage == PUSH) & (self.t >= self.push_s - EPS)
        self.stage[go_hold] = HOLD
        self.t[go_hold] = 0.0
        end_hold = (self.stage == HOLD) & (self.t >= self.hold_s - EPS)
        drop_now = end_hold & (self.drop | (self.release_s <= EPS))      # 直接放手（release_s = 0 也當直接放）
        self._to_idle(drop_now, grace_s)
        ease = end_hold & ~drop_now                                      # 慢慢收手
        self.stage[ease] = RELEASE
        self.t[ease] = 0.0
        self._to_idle((self.stage == RELEASE) & (self.t >= self.release_s - EPS), grace_s)

        # ── 4. 照時間表開始新的一次推 ─────────────────────────────────────
        has_row = self.row < self.n_rows
        row_c = self.row.clamp(max=self.n_rows - 1)
        due = has_row & (ep_time >= self.start_t.gather(1, row_c.unsqueeze(1)).squeeze(1) - EPS)
        ready = (self.stage == IDLE) & (self.grace_left <= EPS) & standing & (self.stand_time >= min_stand_s - EPS)
        start = due & ready
        # 到了時間但不能推，而且「下一行」的時間也到了 → 這一行跳過
        nxt = (self.row + 1).clamp(max=self.n_rows - 1)
        next_due = (self.row + 1 < self.n_rows) & (ep_time >= self.start_t.gather(1, nxt.unsqueeze(1)).squeeze(1) - EPS)
        self.row[due & ~ready & next_due] += 1
        if bool(start.any()):
            self._start(start, data, force_scale)

        # ── 5. 力的大小（見檔頭）──────────────────────────────────────────────
        # 進度 s：推的時候 0→1、扶的時候 1、慢慢收手時 1→0、沒在推 0
        frac_push = (self.t / self.push_s.clamp(min=EPS)).clamp(0.0, 1.0)
        frac_rel = (self.t / self.release_s.clamp(min=EPS)).clamp(0.0, 1.0)
        s = torch.zeros(self.n, device=self.device)
        s = torch.where(self.stage == PUSH, frac_push, s)
        s = torch.where(self.stage == HOLD, torch.ones_like(s), s)
        s = torch.where(self.stage == RELEASE, 1.0 - frac_rel, s)
        active = self.stage != IDLE
        # ② 固定力：推的時候 0→push_N、扶的時候 hold_N、收手時 hold_N→0
        f_const = torch.where(self.stage == PUSH, self.push_N * s, self.hold_N * s)
        # ① 扶在某個角度：PID（見檔頭）
        tq = data.body_quat_w[:, self.body_id]
        self.tilt_deg.copy_(torch.where(active, tilt_toward_deg(tq, self.q_ref, self.dir_w), torch.zeros_like(s)))
        axis = torch.stack([-self.dir_w[:, 1], self.dir_w[:, 0]], dim=1)          # Z × 推的方向：繞這軸轉 = 往推的方向倒
        rate = torch.rad2deg((data.body_ang_vel_w[:, self.body_id, :2] * axis).sum(dim=1))   # 每秒往推的方向倒幾度
        err = self.hold_deg * s - self.tilt_deg
        # 積分只在「扶」的階段累加（推的階段目標一直在動，累加的話會在快到目標時多推 → 衝過頭）；
        #   夾在 [0, max_N]：不會累積出拉力，也不會超過上限。2026-10-30 簡化模型測試：推的時候也累加 → 最差衝過頭倒下，
        #   只在扶的時候累加 → 最差衝過頭 0.06°（tools/test_offline.py 的 hold_deg 那一段）
        on = (self.stage == HOLD) & self.use_deg
        self.integ.copy_(torch.where(on, (self.integ + tilt_ki * err * dt).clamp(min=0.0), torch.zeros_like(s)))
        self.integ.copy_(torch.minimum(self.integ, self.max_N))
        f_deg = (tilt_kp * err + self.integ - tilt_kd * rate).clamp(min=0.0)
        f_deg = torch.minimum(f_deg, self.max_N)
        f = torch.where(self.use_deg, f_deg, f_const)
        f = torch.where(active, f, torch.zeros_like(f))                  # 沒在推 = 0
        self.force_w[:, :2] = self.dir_w * f.unsqueeze(1)
        self.force_w[:, 2] = 0.0

        # ── 6. 套到模擬：世界座標 → 軀幹座標（用軀幹「現在」的姿態，理由見檔頭）───────────
        q = data.body_quat_w[:, self.body_id]                            # (N, 4) w, x, y, z
        self._apply(quat_apply_inverse(q, self.force_w))

        self._publish()

    def _start(self, start: torch.Tensor, data, force_scale: float):
        """start 這幾台開始推時間表的下一行：抽力、時間、方向。"""
        dev = self.device
        ids = start.nonzero().flatten()
        rows = self.row[ids]
        k = len(ids)
        self.cur_row[ids] = rows
        scale = torch.full((k,), float(force_scale), device=dev)
        if self.scale_per_env is not None:
            scale = scale * self.scale_per_env.to(dev)[ids]
        self.push_N[ids] = self._sample("push_N", rows) * scale
        self.push_s[ids] = self._sample("push_s", rows)
        self.hold_N[ids] = self._sample("hold_N", rows) * scale
        self.hold_s[ids] = self._sample("hold_s", rows)
        self.release_s[ids] = self._sample("release_s", rows)
        self.drop[ids] = torch.rand(k, device=dev) < self._sample("drop", rows)
        self.use_deg[ids] = self.row_deg[rows]
        self.hold_deg[ids] = self._sample("hold_deg", rows)
        if self.hold_deg_per_env is not None:
            self.hold_deg[ids] = self.hold_deg_per_env.to(dev)[ids].float()
        self.max_N[ids] = self._sample("max_N", rows) * scale
        self.q_ref[ids] = data.body_quat_w[ids, self.body_id]
        self.integ[ids] = 0.0

        # 方向：機器人正前方（世界座標）轉 φ 度。φ 從 0（前）逆時針量，90 = 往左
        phi = torch.rand(k, device=dev) * 2.0 * math.pi                  # 先當成 360° 隨機
        if self.dir_deg_per_env is not None:
            phi = torch.deg2rad(self.dir_deg_per_env.to(dev)[ids])
        else:
            for r in rows.unique().tolist():
                choices = self.dirs[r]
                if choices is None:
                    continue                                             # "any"：維持 360° 隨機
                m = rows == r
                c = torch.tensor([math.radians(a) for a in choices], device=dev)
                phi[m] = c[torch.randint(len(c), (int(m.sum()),), device=dev)]
        fwd_b = torch.zeros(k, 3, device=dev)
        fwd_b[:, C.FORWARD_AXIS] = C.FORWARD_SIGN                       # 機身座標的「前方」
        fwd_w = quat_apply(data.root_quat_w[ids], fwd_b)[:, :2]         # 轉到世界座標，只留水平
        fwd_w = fwd_w / fwd_w.norm(dim=1, keepdim=True).clamp(min=1e-6)
        left_w = torch.stack([-fwd_w[:, 1], fwd_w[:, 0]], dim=1)          # Z × 前方 = 左方
        self.dir_w[ids] = torch.cos(phi).unsqueeze(1) * fwd_w + torch.sin(phi).unsqueeze(1) * left_w

        self.stage[ids] = PUSH
        self.t[ids] = 0.0
        self.row[ids] += 1

    def _apply(self, force_b: torch.Tensor):
        """把軀幹座標的力存進 Isaac Lab，之後每個物理步都會套用。force_b：(N, 3)。"""
        forces = force_b.unsqueeze(1)                                    # (N, 1 個 body, 3)
        torques = torch.zeros_like(forces)
        body_ids = torch.tensor([self.body_id], dtype=torch.int32, device=self.device)
        composer = getattr(self.asset, "permanent_wrench_composer", None)
        if composer is not None:                                         # Isaac Lab ≥ 2.3
            composer.set_forces_and_torques(forces=forces, torques=torques, body_ids=body_ids, is_global=False)
        else:                                                            # 舊版 API
            self.asset.set_external_force_and_torque(forces, torques, body_ids=[self.body_id])


def tilt_toward_deg(q_now: torch.Tensor, q_ref: torch.Tensor, dir_xy: torch.Tensor) -> torch.Tensor:
    """從 q_ref 到 q_now，原本朝上的方向往 dir_xy 倒了幾度（有正負號，> 0 = 往推的方向）。(N, 4)、(N, 4)、(N, 2) → (N,)

    不假設軀幹 link 哪一軸朝上（CAD 座標軸不一定是直的）：Δq = q_now ⊗ q_ref⁻¹（世界座標裡轉了多少），
    把世界 +Z 用 Δq 轉過去 = 原本朝上的方向現在指向哪，再看它往推的方向偏了多少。跟 tools/hold_metrics.py 同一個式子。
    """
    dq = quat_mul(q_now, quat_inv(q_ref))
    z = torch.zeros(q_now.shape[0], 3, device=q_now.device)
    z[:, 2] = 1.0
    v = quat_apply(dq, z)
    return torch.rad2deg(torch.atan2((v[:, :2] * dir_xy).sum(dim=1), v[:, 2]))


def _call_defaults() -> dict:
    """HandHold.__call__ 有預設值的參數 → {名稱: 預設值}。"""
    sig = inspect.signature(HandHold.__call__)
    return {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
