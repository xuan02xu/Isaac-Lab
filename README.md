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
│   ├── hand_hold.py       虛擬的手：站立時照時間表用指定的力推、扶、放手（2026-10-29 / 10-30）
│   └── symmetry.py        左右鏡射規則
└── tools/
    ├── test_offline.py    離線單元測試（只需要 torch / tensordict / pyyaml）
    ├── check_env.py       第一次訓練前的檢查（需要 Isaac Sim）
    ├── check_resume.py    接續訓練前比對 contract（純 Python）
    └── kid_sim_sender.py  把模擬的腿關節角用 UDP 送給實機橋接程式（check_env.py 用）
```

殘差走路（Walkinggait + IK + 步態表）的程式已經全部移除。原始程式在最初的 `kid.zip` 裡。

## 訓練步驟

以下指令都在 `~/IsaacLab` 根目錄執行。先設定一個變數，後面會用到：

```bash
cd ~/IsaacLab
KID=source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid
```

### 步驟 0：準備

1. 把整個 `kid/` 放到 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/`
   （`import isaaclab_tasks` 時會自動註冊 `Isaac-Velocity-KID2026-v0` 和 `Isaac-Velocity-KID2026-Play-v0`）
2. 指定機器人 USD（要跟它的 `configuration/` 資料夾放在一起）。
   預設路徑寫在 `robot_cfg.py` 的 `KID_USD_PATH`（`/home/xu/Downloads/kidurdf/USD/kid.usd`），換位置就設環境變數：
   ```bash
   export KID_USD_PATH=/你的路徑/kid.usd
   ```

### 步驟 1：離線測試（不開模擬畫面）

```bash
./isaaclab.sh -p $KID/tools/test_offline.py $KID ~/IsaacLab
```

- 成功：最後一行 `總計失敗：0`
- 要用 `./isaaclab.sh -p` 跑；系統的 `python3` 沒有 `tensordict`，會直接報 `ModuleNotFoundError`

### 步驟 2：第一次訓練前檢查環境（需要 Isaac Sim）

```bash
./isaaclab.sh -p $KID/tools/check_env.py --headless
```

檢查觀測/動作維度、站姿、雙腳橫向距離正負號、重力方向、左右鏡射。
有改 `robot_cfg.py`、`contract.py`、USD 之後也要再跑一次。

### 步驟 3：從零開始訓練

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless
```

| 預設值 | 在哪裡改 |
|---|---|
| 4096 台機器人同時訓練 | 加 `--num_envs 2048`（顯示卡記憶體不夠時） |
| 訓練 501 個 iteration | 加 `--max_iterations 3000` |
| 每 100 個 iteration 存一次 `model_XXXX.pt` | `agents/rsl_rl_ppo_cfg.py` 的 `save_interval` |
| 存在 `logs/rsl_rl/kid2026/<日期_時間>/` | 加 `--run_name 名字` 會接在資料夾名稱後面 |

要調訓練條件（延遲、推力、地形、站立比例、用手推……）就在指令前面加環境變數，例如：

```bash
KID_PUSH=0.3 KID_STAND_RATIO=0.5 KID_TERRAIN=mixed \
    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless --max_iterations 3000
```

所有環境變數見下面「接續訓練時，什麼可以改、什麼不能改」和「用手推、扶著」。

### 步驟 3b：分階段訓練（`env_cfg.py` 的 `STAGE`）

打開 `env_cfg.py`，改最上面的 `STAGE = 1` 這個數字，訓練指令不用加任何東西：

| `STAGE` | 站立比例 | 用手推扶 | 瞬間推 | 原地踏步 |
|---|---|---|---|---|
| 0 不分階段（舊行為） | 0.2 | 開 | 0 | 0.1 |
| 1 站立 | 1.0（全部站） | 關 | 0 | 0 |
| 2 推力站立 | 1.0 | 開 | 0.2 m/s | 0 |
| 3 走路 | 0.2 | 開（只在站立時推） | 0 | 0.1 |
| 4 推力走路 | 0.2 | 開 | 0.3 m/s（走路時也推） | 0.1 |

- 每個階段的值在 `env_cfg.py` 的 `STAGES` 表裡改
- 第 3、4 階段保留 20% 站立、手推也開著，是為了不要忘記前面學會的東西
- 獎勵不用分階段改：站立類懲罰、步態時鐘本來就依「現在是站立還是走路」自動切換
- 4 個階段觀測 / 動作都一樣 → 下一階段用上一階段的 `.pt` `--resume` 接著練
- 階段會存進 `logs/.../params/env.yaml` 的 `kid_stage`，事後查得到；啟動時也會印 `[KIDEnvCfg] 訓練階段 STAGE = ...`
- Play 不受 `STAGE` 影響（`PLAY_HOLD=1` 在任何階段都能用）

```bash
# 第 1 階段：STAGE = 1，從零開始
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless

# 第 2 階段：把 STAGE 改成 2，接上一階段的 run（資料夾名稱看 logs/rsl_rl/kid2026/）
python3 $KID/tools/check_resume.py logs/rsl_rl/kid2026/<上一階段的 run>
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless \
    --resume --load_run <上一階段的 run> --checkpoint model_XXXX.pt
# 第 3、4 階段同上
```

每個階段練多久沒有固定值：看 tensorboard 的 `Train/mean_episode_length` 接近上限、`Train/mean_reward` 平了，再改 `STAGE` 進下一階段。

### 步驟 4：看訓練曲線

另開一個 terminal：

```bash
tensorboard --logdir ~/IsaacLab/logs/rsl_rl/kid2026
```

瀏覽器開 `http://localhost:6006`，主要看 `Train/mean_reward`、`Train/mean_episode_length`（越接近 episode 上限越少跌倒）和各項 `Episode_Reward/*`。

### 步驟 5：看結果並匯出 ONNX

```bash
PLAY_SPEED=0.3 ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-KID2026-Play-v0 \
    --load_run <run 資料夾> --checkpoint model_XXXX.pt
```

- 不加 `--load_run` / `--checkpoint` = 用最新的 run、最新的 `.pt`
- 指令用環境變數固定：

| 範例 | 動作 |
|---|---|
| `PLAY_SPEED=0.3` | 往前走 0.3 m/s（預設） |
| `PLAY_SIDE=0.1` | 側移 |
| `PLAY_SPEED=0 PLAY_YAW=0.5` | 原地左轉 |
| `PLAY_SPEED=0` | 站立 |
| `PLAY_PUSH=0.3` | 評估抗推 |
| `PLAY_MARCH=1` | 原地踏步 |
| `PLAY_SPEED=0 PLAY_HOLD=1 ...` | 用手推、扶著（見下面「看訓練結果」） |

- play.py 開始時會自動匯出到 `logs/rsl_rl/kid2026/<run 資料夾>/exported/policy.onnx`（和 `policy.pt`），實機部署用這個 `policy.onnx`

### 步驟 6：接續訓練（同一個 .pt 繼續練）

```bash
# 1. 先確認現在的程式跟這個 run 相容（一般 python3 就能跑）
python3 $KID/tools/check_resume.py logs/rsl_rl/kid2026/<run 資料夾>

# 2. 相容才接續
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless \
    --resume --load_run <run 資料夾> --checkpoint model_XXXX.pt --max_iterations 1000
```

- `check_resume.py` exit code：0 = 相容、1 = 不相容或無法確認
- iteration 會從 `.pt` 記錄的數字繼續數，`--max_iterations` 是「再多練幾次」
- 每次接續都會開一個新的 run 資料夾，下一次接續就指定新的那個
- `experiment_name`（`kid2026`）不能改，`--resume` 只在 `logs/rsl_rl/kid2026/` 底下找

### 常見問題

- **`./isaaclab.sh` 一跑就結束、只印一行 `'ansi+tabs': unknown terminal type`**：在非互動 shell（腳本、nohup、ssh 指令）裡跑時前面加 `TERM=xterm`
- **訓練/play 跑完程式不會自己結束**：Isaac Sim 關閉時常卡住。log 已經印出最後一個 iteration、`.pt` 也存好了就直接 Ctrl+C
- **背景訓練**：`TERM=xterm nohup ./isaaclab.sh -p ... > train.log 2>&1 &`，再用 `tail -f train.log` 看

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
| 用手推：`env_cfg.py` 的 `HOLD_SCHEDULE`（時間表 + 力）、`KID_HOLD=0`（關）、`KID_HOLD_FORCE_SCALE`、`KID_HOLD_GRACE_S`（見下面） | |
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

## 新增：用手推、扶著（2026-10-29；10-30 改成「時間表 + 力」，`mdp/hand_hold.py`）

模擬「人用手貼著軀幹推（前、後、左、右或斜的），推到機器人斜過去（往前推 → 腳跟離地），扶著幾秒，再放手」。
機器人要學會：被扶著時不倒、維持站姿；放手後腳跟落回地面、站回來。

**不改觀測、不改動作 → contract 沒變**：可以從零訓練，也可以拿舊的 `.pt` `--resume` 接著練。
policy 從 IMU 和關節的 5 幀歷史自己感覺「被推了」，實機部署程式不用改。

### 時間表

訓練用 `env_cfg.py` 的 `HOLD_SCHEDULE`，預覽用 `tools/preview_hold.py` 的 `SCHEDULE`，欄位一樣。每一行 = 一次「推 → 扶 → 放手」。
扶法有兩種，每一行選一種：

**① 扶在某個角度（`hold_deg`，預設）**：推到軀幹斜 `hold_deg` 度就停住，手自動調整力氣維持在那個角度。

```python
dict(t=3.0, dir="front", hold_deg=6.0, max_N=30.0, push_s=0.5, hold_s=3.0, drop=1.0, release_s=0.5)
```

- 「斜幾度」= 軀幹從開始推的那一刻起，往推的方向多斜了幾度（跟預覽印的「斜°」同一個量法）
- 手用 PID 出力：差 1° 多出 7 N、差 1° 每秒再多加 7 N（只在扶的時候累加）、每秒往前倒 1° 少出 0.5 N；夾在 [0, `max_N`]
- 推的時候目標角度 `push_s` 秒內從 0 加到 `hold_deg`；慢慢收手時 `release_s` 秒內降回 0
- 機器人自己倒過頭 → 手的力變 0（只能推不能拉），要靠它自己救回來
- ⚠️ 超過「臨界角」（重心超過腳尖）一定會倒。簡化模型估約 8~12°，實際用預覽的 `HOLD_DEG_PER_ENV` 找

**② 固定力（`hold_N`）**：不管機器人斜到哪，一直用這個力推。

```python
dict(t=3.0, dir="front", push_N=12.0, push_s=0.5, hold_N=6.0, hold_s=3.0, drop=1.0, release_s=0.5)
```

| 欄位 | 意思 |
|---|---|
| `t` | episode 第幾秒開始推 |
| `dir` | 方向：`front` / `back` / `left` / `right` / 角度（度，從正前方逆時針）/ 清單（隨機挑）/ `"any"`（360° 隨機） |
| `hold_deg` | ① 推到斜幾度就停住 [度] |
| `max_N` | ① 手最多出多大力 [N]（預設 30） |
| `push_N` | ② 推的力 [N]：`push_s` 秒內從 0 線性加到這麼大 |
| `hold_N` | ② 扶的力 [N]：推完之後一直維持 |
| `push_s` | 推多久 [s] |
| `hold_s` | 扶多久 [s] |
| `drop` | 直接放手（力瞬間變 0）的機率；1 = 一定直接放、0 = 一定慢慢收 |
| `release_s` | 慢慢收手花幾秒 |

數字寫成 `(最小, 最大)` = 每台機器人、每個 episode 各自在範圍內抽（訓練用）；寫單一數字 = 固定（預覽用）。

- 只在站立模式推（要先站穩 1 秒、上一次放手的 grace 也結束）。到了時間條件不成立 → 等；等到下一行的時間也到了 → 這一行跳過
- 推到一半指令變成走路 → 直接放手
- 方向在開始推的那一刻決定（相對機器人當時的朝向）；力加在軀幹 WaistLink 上，只有水平方向

訓練預設的表：第 2.5~4、9~11、15~16 秒各推一次，方向 360° 隨機，推到斜 2~7° 停住、扶 1~4 秒、一半直接放手。

### 獎勵怎麼配合

| 時段 | 姿態懲罰（機身傾斜、後仰、腳掌 roll、腳掌 pitch 參考） | 站立懲罰（stand_still / stand_joint_vel / stand_action / asym） | stand_feet_air |
|---|---|---|---|
| 推、扶、收手中 | 暫停（傾斜是手造成的） | **照算**（要維持站姿，整台斜過去關節不用動） | 暫停（左右推時另一隻腳會離地） |
| 放手後 `KID_HOLD_GRACE_S` 秒 | 暫停 | 暫停（可以大動作、跨一步站回來） | 暫停 |
| 其他時間 | 照算 | 照算 | 照算 |

### 環境變數（都可以在接續訓練時改）

| 環境變數 | 預設 | 意思 |
|---|---|---|
| `KID_HOLD` | `1` | `0` = 關掉整個手 |
| `KID_HOLD_FORCE_SCALE` | `1.0` | 時間表裡的力乘上這個倍率（固定力的行乘 `push_N` / `hold_N`；扶在角度的行乘上限 `max_N`） |
| `KID_HOLD_GRACE_S` | `1.0` | 放手後暫停懲罰幾秒 |

只有站立模式會被推 → 想多練這個就加大站立比例：`KID_STAND_RATIO=0.5`。

### 預覽（不用先訓練）

```bash
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/kid/tools/preview_hold.py
```

改檔案最上面的 `SCHEDULE`、`DIRECTIONS`（一台一個方向）、`FORCE_SCALE`（每台的力倍率）、
`HOLD_DEG_PER_ENV`（每台不同的目標角度）、`CHECKPOINT`（None = 動作全 0）。
找「推到幾度會倒」：`DIRECTIONS` 全寫 `"front"`、`HOLD_DEG_PER_ENV = [4, 6, 8, 10]`。

### 看訓練結果

```bash
# 推到斜 6° 停住、扶 3 秒、直接放手
PLAY_SPEED=0 PLAY_HOLD=1 PLAY_HOLD_DIR=front PLAY_HOLD_DEG=6 PLAY_HOLD_S=3 PLAY_HOLD_DROP=1 \
    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-KID2026-Play-v0
# 改成固定力：設 PLAY_HOLD_N（和 PLAY_HOLD_PUSH_N）
PLAY_SPEED=0 PLAY_HOLD=1 PLAY_HOLD_DIR=front PLAY_HOLD_PUSH_N=12 PLAY_HOLD_N=6 ./isaaclab.sh -p ...
```

第 3、11、19、27 秒各推一次。沒設 `PLAY_HOLD` = Play 不推；要 `PLAY_SPEED=0`（站立模式）才會推。
