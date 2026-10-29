# KID2026 Isaac Lab 訓練環境（純 RL 盲走，單一任務）

一個任務、一份 `.pt` 一路訓練下去：站立、走路、轉彎、側移都在同一個任務裡。

## 資料夾結構

```
kid/
├── __init__.py            註冊 Isaac-Velocity-KID2026-v0 / -Play-v0
├── contract.py            ★ .pt 跟環境/實機的約定（改了就不能接續舊的 .pt）—— 純 Python
├── robot_cfg.py           KID_CFG：USD 路徑、出生姿勢、DCMotor 馬達模型、link 名稱
├── env_cfg.py             整個環境：觀測、動作、指令、reward、隨機化、終止條件
├── agents/
│   └── rsl_rl_ppo_cfg.py  PPO + MLP [512,256,128] + 左右鏡射擴增
├── mdp/
│   ├── gait_clock.py      步態時鐘：gait_phase / standing_mode + 時鐘 reward
│   ├── foot_orientation.py 腳掌姿態 reward：roll 水平、pitch 照人類步態滾動、不點地、不跳
│   ├── posture.py         機身姿態 reward：只罰後仰、只罰蹲太低
│   ├── motion_command.py  速度指令：每台抽一種動作模式（前進/後退/平移/轉彎/原地轉/混合）
│   └── symmetry.py        左右鏡射規則
└── tools/
    ├── test_offline.py    離線單元測試（只需要 torch / tensordict / pyyaml）
    ├── check_env.py       第一次訓練前的檢查（需要 Isaac Sim）
    ├── check_resume.py    接續訓練前比對 contract（純 Python）
    └── kid_sim_sender.py  把模擬的腿關節角用 UDP 送給實機橋接程式（check_env.py 用）
```

殘差走路（Walkinggait + IK + 步態表）的程式已經全部移除。原始程式在最初的 `kid.zip` 裡。

## 安裝

1. 把整個 `kid/` 放到
   `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/`
2. `kid2026.usd` 要跟 `configuration/` 資料夾放在一起：
   ```bash
   export KID_USD_PATH=/你的路徑/kid2026.usd
   ```

## 使用流程

```bash
cd ~/IsaacLab
KID=source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid

# 0. 離線測試（不需要 Isaac Sim）
python $KID/tools/test_offline.py $KID ~/IsaacLab

# 1. 第一次訓練前：檢查維度、站姿、雙腳距離正負號、重力方向、鏡射
./isaaclab.sh -p $KID/tools/check_env.py --headless

# 2. 從零開始訓練
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless

# 3. 看結果
PLAY_SPEED=0.3            ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-KID2026-Play-v0
PLAY_SPEED=0 PLAY_YAW=0.5 ./isaaclab.sh -p ...   # 原地左轉
PLAY_SPEED=0              ./isaaclab.sh -p ...   # 站立
PLAY_PUSH=0.3             ./isaaclab.sh -p ...   # 評估抗推

# 4. 接續訓練（同一個 .pt 繼續）
python $KID/tools/check_resume.py logs/rsl_rl/kid2026/<run 資料夾>     # 先確認相容
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless \
    --resume --load_run <run 資料夾> --checkpoint model_XXXX.pt
```

接續訓練會從 `.pt` 記錄的 iteration 繼續數，`--max_iterations` 是「再多訓練幾次」。
每次接續都會開一個新的 run 資料夾，下一次接續就指定新的那個。

## 接續訓練時，什麼可以改、什麼不能改

| 可以改（不影響 .pt 相容性） | 不能改（在 contract.py 或網路形狀） |
|---|---|
| reward 權重（env_cfg.py 的 RewardsCfg） | 觀測的項目、順序、歷史長度 |
| 隨機化範圍（EventCfg） | 動作的關節、順序、scale |
| 控制延遲：`KID_DELAY_MS=20,40`（預設 20~40 ms；`0` = 不延遲） | |
| 觀測延遲：`KID_OBS_DELAY_MS=0,20`（預設 0~20 ms） | |
| IMU 安裝角 `KID_IMU_TILT_DEG=2`、陀螺儀零偏 `KID_GYRO_BIAS=0.03`（rad/s） | |
| 關節零點偏移 `KID_JOINT_OFFSET_DEG=1`、機身重心 `KID_COM_CM=1.5`（設成 0 = 關掉；見 mdp/sim2real.py） | |
| 推力：`KID_PUSH=0.3`（預設 0） | 站姿 Q_STAND（含 STANCE_ROLL 站腳寬） |
| 推力間隔 `KID_PUSH_INTERVAL=3,6`（預設 5 s）、被推後暫停站立懲罰 `KID_PUSH_GRACE_S=1`（0 = 不暫停）、站立比例 `KID_STAND_RATIO=0.2` | |
| 原地踏步模式的權重 `KID_MARCH=0.1`（0 = 不練；看結果用 `PLAY_MARCH=1`，鍵盤模式按 M） | |
| 地形：`KID_TERRAIN=mixed`（預設 flat = 純平地） | 步態週期與時鐘參數 |
| 指令範圍、episode 長度 | |
| 觀測雜訊大小 | 座標系定義 |
| 學習率、entropy 等 PPO 超參數 | 網路 hidden_dims / activation / normalization |
| num_envs | experiment_name（`--resume` 只在這個資料夾找） |

改了「不能改」的東西：
- 會改形狀的（歷史長度、網路大小）→ 載入 `.pt` 時 rsl_rl 直接報錯
- 不改形狀的（週期、站姿、關節順序）→ **不會報錯**，policy 默默做錯 → 所以要跑 `check_resume.py`

每次訓練時，contract 會跟著 env cfg 存進 `logs/.../params/env.yaml` 的 `kid_contract` 欄位，
`check_resume.py` 就是拿它跟現在的 `contract.py` 比對。

## 觀測（實機部署要照這個順序組向量）

actor：每一項各自疊 5 幀（最舊的在前），再依序串起來 → 48 × 5 = 240 維

| 順序 | 項目 | 維度 | 實機從哪來 |
|---|---|---|---|
| 1 | base_ang_vel | 3 | IMU 陀螺儀（轉到 base_link 座標、rad/s） |
| 2 | projected_gravity | 3 | IMU 姿態 → R(q)ᵀ·(0,0,−1) |
| 3 | velocity_commands | 3 | 搖桿：[左右(+往右), 前後(+往前), yaw(+往左轉)] |
| 4 | joint_pos − Q_STAND | 12 | 編碼器，順序 = contract.LEG_JOINT_NAMES |
| 5 | joint_vel | 12 | 編碼器 |
| 6 | 上一步 action | 12 | policy 自己（原始輸出，還沒乘 0.25） |
| 7 | gait_phase [sin, cos] | 2 | (步數 % 40) / 40，整數運算 |
| 8 | standing_mode | 1 | 搖桿進死區（|v|<0.064 且 |ω|<0.1）= 1 |

critic：base_lin_vel(3) + 上面 48 維 = 51 維，不疊歷史（只在訓練時用）

動作：`q_target = Q_STAND + 0.25 × action`，12 個腿關節，順序同上。

## 座標系

kid2026.usd 的 base_link：**前方 = +Y、左方 = −X、上方 = +Z**（不是 Isaac Lab 慣用的 +X 前進）。
所有跟方向有關的程式都從 `contract.FORWARD_AXIS` 推導，不要寫死 x / y。

## 還沒驗證、第一次訓練前要用 check_env.py 確認的

- 手臂 link 名稱（`LshouderLink` 等）是照關節名稱推的 → 名稱不對時建環境會直接報錯
- 站腳寬（STANCE_ROLL 0.0085 = 腳掌中心 10 cm）→ check [4]：雙腳橫向距離（link 原點）要約 +0.093 m
- base_link 座標軸是否歪斜 → check [4]：站直時重力投影要接近 (0, 0, −1)
- 關節鏡射「只對調不變號」是從原始 joint_map.py 的軸向推的 → check [6]
- 馬達參數、armature、joint_vel 雜訊都是規格書或估計值，不是量測值
- 步態週期 0.6s

## 新增：相位式足端高度曲線（2026-10-14）

- `mdp/gait_clock.py`: `swing_height_reference()` 產生擺動高度；`feet_swing_height_curve_rel()` 量實際相對高度與目標的差。
- `env_cfg.py` 的 `RewardsCfg.gait_swing_height`: **取代**原本固定 3 cm 的 `feet_swing_height_rel`，不會同時疊兩個抬腳 Reward。
- 相位 0~0.55：支撐期 0（不計高度誤差）；0.55~1：擺動期半正弦曲線，0.775 達最大 3 cm，落地前回到 0。
- `foot_pitch_ref`、`contract.py`、policy observation 240 維及 action 12 維保持不變；不需修改 ONNX 輸入/輸出。
- 注意：`-200` 是初始權重，不是已驗證最適值；曲線版的平均高度要求比固定 3 cm 低，須監測腳掌接觸/拖地是否回來。
- 可與舊版從同一 checkpoint 各自接續訓練 A/B，比較速度、接觸率、foot slip、跌倒率。改 Reward 意義不會導致 `.pt` tensor shape 不匹配，但會改變訓練目標與之後的行走動作。

## 新增：Play 實際 gait CSV 與繪圖（不修改 Train）

`tools/gait_logger.py` 可在 Isaac Lab 官方的 `scripts/reinforcement_learning/rsl_rl/play.py` **額外插入**三個位置：

```python
# 1. env 建好且已設定好 reward manager 後（可在 RslRlVecEnvWrapper 建立後）
from isaaclab_tasks.manager_based.locomotion.velocity.config.kid.tools.gait_logger import GaitCSVLogger
recorder = GaitCSVLogger(env.unwrapped, "logs/kid_gait.csv")

# 2. 每次 play 的 env.step(actions) 執行完後
recorder.capture()

# 3. 關閉 env / sim app 前
recorder.close()
```

記錄左/右 Foot Pitch 目標/實際、相位、接觸、足端三軸位置、髖/膝/踝全部 12 個關節角度；CSV 只記錄第 0 台模擬環境，避免大量資料。

```bash
python3 $KID/tools/plot_gait.py logs/kid_gait.csv --out logs/gait_plots
```

會輸出 `pitch_vs_target.png`、`foot_trajectory.png`、`left_leg_joints.png`、`right_leg_joints.png`。
**腳的 world_z / 相對另一隻腳高度不是實際腳尖離地間隙，角度變化時還需考慮腳掌碰撞幾何。**
