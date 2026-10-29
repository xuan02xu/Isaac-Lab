# -*- coding: utf-8 -*-
"""
KID2026 locomotion task
=======================

把這個 kid/ 資料夾放到：
    IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/
`import isaaclab_tasks` 時會自動執行這個檔案，註冊下面兩個 gym 環境：

    Isaac-Velocity-KID2026-v0         訓練（站立、走路、轉彎、側移都在這一個任務裡）
    Isaac-Velocity-KID2026-Play-v0    看結果（指令用 PLAY_SPEED / PLAY_SIDE / PLAY_YAW / PLAY_PUSH 固定）

兩個用的是同一個網路、同一份觀測 → 同一個 .pt 可以 play、可以 --resume 接著訓練。
"""

import gymnasium as gym

from . import agents

# 兩個任務只差在 env 設定類別：訓練用 KIDEnvCfg，看結果用 KIDEnvCfg_PLAY（env_cfg.py 最下面）
for _suffix, _cfg in (("", "KIDEnvCfg"), ("-Play", "KIDEnvCfg_PLAY")):
    gym.register(
        id=f"Isaac-Velocity-KID2026{_suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",    # Isaac Lab 的 manager-based 環境（觀測/獎勵/事件都由 cfg 組出來）
        disable_env_checker=True,                         # gym 的檢查器不認得 Isaac Lab 的 dict 觀測，關掉
        kwargs={
            # train.py / play.py 用這兩個字串找到 env 設定與 PPO 設定
            "env_cfg_entry_point": f"{__name__}.env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:KIDPPORunnerCfg",
        },
    )
