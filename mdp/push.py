# -*- coding: utf-8 -*-
"""
push.py —— 推機器人 + 記錄「最近被推過」（2026-10-21）
=======================================================

推法跟 Isaac Lab 的 push_by_setting_velocity 一樣：機身速度「加上」一個均勻亂數（世界座標），
等於瞬間受到一個衝量（5.5 kg × 0.3 m/s ≈ 1.65 N·s）。

另外記下每台被推的時間 → gait_clock.recently_pushed() 用它判斷「剛被推過 grace_s 秒內」。
站立模式的懲罰（stand_still、stand_feet_air、stand_joint_vel、stand_action…）在這段時間暫停：
那幾項是為了壓「站著時的抖動、踏步、夾腿」而加的，但被推的時候恰好要大動作、甚至跨一步才站得住 ——
不暫停的話，policy 學到的是「被推也不准動」，推大一點就只能倒。
grace 結束後懲罰恢復 → 還是要回到站姿、兩腳著地、不抖。

記錄存在 env 上的 _kid_push（SimpleNamespace）：
    step        (N,) long  上一次被推時的 env.common_step_counter（沒被推過 = −10⁹）
    grace_steps int        grace_s 換成 policy step
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.events import push_by_setting_velocity

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["push_and_mark"]

ATTR = "_kid_push"


def _is_zero(rng: dict[str, tuple[float, float]]) -> bool:
    return all(lo == 0.0 and hi == 0.0 for lo, hi in rng.values())


def push_and_mark(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    velocity_range: dict[str, tuple[float, float]],
    grace_s: float = 0.0,
    stand_velocity_range: dict[str, tuple[float, float]] | None = None,
):
    """推 env_ids 這幾台（速度加上 velocity_range 內的亂數），並記錄被推的時間。

    stand_velocity_range（2026-12-16）：有給的話，推的當下是站立模式（gait_clock.is_standing，看指令）的那幾台
    改用這個範圍，走路的用 velocity_range。用途：STAGE 4 站立推大力、走路推小力，同一批資料兩種都有，
    站立抗推不會因為只練小推力而退化。None → 全部用 velocity_range（跟以前一樣）。

    範圍全部是 0 的那一組什麼都不做 —— 也不記錄，不然每次「推 0」都會讓站立懲罰暫停。
    """
    if stand_velocity_range is None:
        groups = [(env_ids, velocity_range)]
    else:
        from .gait_clock import is_standing   # 函式內 import：避免模組互相 import

        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        stand = is_standing(env)[ids]
        groups = [(ids[stand], stand_velocity_range), (ids[~stand], velocity_range)]
    pushed = []
    for ids_g, rng in groups:
        if len(ids_g) == 0 or _is_zero(rng):
            continue
        push_by_setting_velocity(env, ids_g, rng)
        pushed.append(ids_g)
    if not pushed:
        return
    env_ids = torch.cat([torch.as_tensor(i, device=env.device, dtype=torch.long) for i in pushed])
    st = getattr(env, ATTR, None)
    if st is None:
        st = SimpleNamespace(step=torch.full((env.num_envs,), -10**9, dtype=torch.long, device=env.device), grace_steps=0)
        setattr(env, ATTR, st)
    st.grace_steps = int(round(grace_s / env.step_dt))
    st.step[env_ids] = env.common_step_counter
