# -*- coding: utf-8 -*-
"""
rsl_rl_ppo_cfg.py —— PPO 設定（RSL-RL）
=======================================

網路：MLP + 觀測歷史（Unitree RL Lab 的做法：MLP [512, 256, 128] + history_length 5）
  * actor 吃 "policy" 群組（48 × 5 = 240 維，實機餵得出來）
  * critic 吃 "critic" 群組（51 維，多了模擬才有的 base_lin_vel）
  * 匯出部署時只會匯出 actor（含觀測正規化的統計值）

⚠️ 接續訓練（--resume）時，網路形狀必須跟 .pt 一樣：
   hidden_dims、activation、obs_normalization 都不能改，改了 load 時會直接報錯。
   學習率、entropy、clip 等「訓練超參數」可以改。

接續訓練會從 .pt 記錄的 iteration 繼續數，max_iterations 是「再多訓練幾次」。
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from ..mdp.symmetry import compute_symmetric_states


@configclass
class KIDPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24          # 每個 iteration 每台機器人收 24 步（0.48 s）
    max_iterations = 501
    save_interval = 100             # 每 100 次存一個 model_XXXX.pt
    # ⚠️ --resume 只會在 logs/rsl_rl/<experiment_name>/ 底下找 .pt → 接續訓練時不要改這個名字
    experiment_name = "kid2026"
    # 觀測群組對應：actor 用 env 的 "policy" 群組，critic 用 env 的 "critic" 群組（env_cfg.py 的 ObservationsCfg）
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    # 接續訓練（--resume）時，σ 低於這個值的維度拉回這個值（train.py 的 [KID] 區塊處理；None = 照 .pt 原值）。
    # 2026-12-09：STAGE 1 站立練完 σ 崩到 0.023，直接接 STAGE 3 走路 → 沒有探索、學成左右不對稱的跛腳步態。
    # 2026-12-14：只在「換 STAGE」時拉（train.py 比對舊 run 的 params/env.yaml 裡的 kid_stage；讀不到也照拉）。
    #   同一個 STAGE 接續時 σ 已經收斂，拉回 0.4 會白練幾百次：
    #   22-16-19 從 23-52-44 的 model_6200（都是 stage 4，R 約 60、σ 0.13）接，σ 拉到 0.4，到 6650 次 R 才回到 60；
    #   2026-12-14 不拉的同 STAGE 接續（15-50-21、17-51-06）前 50 次（TB 緩衝填滿）後就回到原本的 R。
    resume_noise_std_floor = 0.4

    # ── 網路（接續訓練時不能改）───────────────────────────────────────
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.8,                 # 探索雜訊的起始值（只影響從零開始；resume 會用 .pt 裡的值）
        actor_obs_normalization=True,       # 自動把每一維縮放到平均 0、標準差 1
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],  # actor 三層隱藏層的寬度
        critic_hidden_dims=[512, 256, 128],
        activation="elu",                   # 激活函數；ELU 在負值區平滑，locomotion 常用
    )

    # ── 訓練超參數（接續訓練時可以改）──────────────────────────────────
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,                # critic（價值函數）損失的權重
        use_clipped_value_loss=True,        # 價值函數也做 clip，避免一次更新跳太多
        clip_param=0.2,                     # PPO 的 ε：新舊 policy 機率比限制在 [0.8, 1.2]
        # entropy 係數：太大 → 探索雜訊 σ 失控上漲；太小 → σ 崩到 0.1 以下、停止進步。
        # kid_rl 兩個方向都踩過，最後回到 G1 的 0.005。
        # 監控 Policy/mean_std：長期 < 0.3 或 > 1.2 都要回頭看這裡。
        # 2026-10-12：0.005 → 0.002。從 model_4096 接續 500 次，mean_std 從 0.40 一路漲到 0.59
        #   （每個關節每步 ±0.15 rad 的亂數，馬達又硬 → 訓練時站立被抖得很厲害），同時 reward 下降。
        #   接續訓練時 σ 從 .pt 讀回來，調小 entropy 讓它慢慢降下來。
        # 2026-12-14 註記：現在的值是 0.004（12-12～12-13 的 stage 4 run 都用 0.004）。
        #   2026-12-13_22-16-19 從 model_6200 再練 10000 次：σ 0.14 → 0.57、reward 從 61 掉到最低 −2.8，原因還沒確定
        #   → 先不改這個值；每段練到 reward 持平就停，用實測挑 checkpoint。
        entropy_coef=0.004,
        num_learning_epochs=5,              # 每批收集到的資料重複訓練 5 輪
        num_mini_batches=4,                 # 每輪切成 4 個 mini-batch
        learning_rate=1.0e-3,               # 起始學習率（adaptive 會自動調）
        schedule="adaptive",                # 依 KL 散度自動調學習率：KL > 2×desired 就降、< desired/2 就升
        gamma=0.99,                         # 折扣因子：0.99 ≈ 往後看約 100 步（2 秒）
        lam=0.95,                           # GAE 的 λ：越大越看長期回報、變異也越大
        desired_kl=0.01,                    # adaptive 學習率的目標 KL
        max_grad_norm=1.0,                  # 梯度裁剪，避免一次更新太大
        # 左右鏡射資料擴增：每筆資料再造一筆鏡射版一起訓練 → 修步長左右不對稱。
        # 只有 MLP 能開（rsl_rl 的對稱擴增不支援 LSTM）。規則見 mdp/symmetry.py。
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,     # 開：每筆資料多一筆鏡射版
            # 鏡射一致性損失 MSE(actor(鏡射 obs), 鏡射(actor(obs)))。只靠資料擴增不夠：policy 一旦不對稱，
            # 鏡射樣本的 PPO ratio 會被 clip 掉、梯度 = 0（2026-12-09 STAGE 3 跛腳：symmetry loss 漲到 0.31）。
            # coeff 預設是 0.0 → 只開 use_mirror_loss 不設 coeff 等於沒開。
            use_mirror_loss=True,
            mirror_loss_coeff=1.0,
            data_augmentation_func=compute_symmetric_states,   # 鏡射規則（mdp/symmetry.py）
        ),
    )
