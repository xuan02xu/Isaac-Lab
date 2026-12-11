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
| 4 推力走路 | 0.2 | 開 | 0.6 m/s（走路時也推；12-10 前是 0.3） | 0.1 |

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

- **換階段接續時 σ 會被拉回 0.4**：STAGE 1 只練站立，練完 σ 會掉到約 0.02（站著不動本來就不需要雜訊）。
  直接拿去練走路幾乎沒有探索，會學成左右不對稱的跛腳步態。所以 `--resume` 時，σ 低於
  `resume_noise_std_floor`（`agents/rsl_rl_ppo_cfg.py`，預設 0.4）的維度會被拉回 0.4。
  啟動時會印 `[KID] resume_noise_std_floor = 0.4：σ 平均 X → Y`
- **同一階段內接著練、不想動 σ**：把 `resume_noise_std_floor` 改成 `None`
- **STAGE 1 的 model 給它速度指令會往前倒**：它從沒看過非 0 指令。看站立結果要用 `PLAY_SPEED=0`

### 步驟 4：看訓練曲線

另開一個 terminal：

```bash
tensorboard --logdir ~/IsaacLab/logs/rsl_rl/kid2026
```

瀏覽器開 `http://localhost:6006`，主要看 `Train/mean_reward`、`Train/mean_episode_length`（越接近 episode 上限越少跌倒）和各項 `Episode_Reward/*`。

另外兩條要盯：

| 曲線 | 正常 | 不正常 → 代表什麼 |
|---|---|---|
| `Policy/mean_std`（σ） | 走路階段慢慢降、停在 0.1~0.5 | 幾百次內掉到 0.0x → 停止探索（站立階段例外，本來就會很小） |
| `Loss/symmetry` | 維持 < 0.05 | 一路往上漲 → policy 左右不對稱（跛腳、一直往同一邊轉） |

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

**畫面要跟現實時間一樣快**：預設（GPU、16 台）每 1 秒模擬要 2~4 秒，畫面是慢動作。改用 CPU 物理、1 台：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-KID2026-Play-v0 \
    --device cpu --num_envs 1 --real-time
```

- 看 `[KID計時]` 相鄰兩行「真實時間」的差：≈ 1.00 s 就是同速（2026-12-09 實測約 1.19 s，還差一點）
- 印出來的「真實/模擬」是從頭累計的比值，開頭暖機會把它灌大，不要只看這個數字
- CPU 和 GPU 的 PhysX 結果不完全一樣：要看精確行為（會不會倒、步態細節）用預設的 GPU 慢速跑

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
- `.pt` 裡的 σ 低於 `resume_noise_std_floor`（預設 0.4）會被拉回 0.4，見「步驟 3b」

### 常見問題

- **`./isaaclab.sh` 一跑就結束、只印一行 `'ansi+tabs': unknown terminal type`**：在非互動 shell（腳本、nohup、ssh 指令）裡跑時前面加 `TERM=xterm`
- **訓練/play 跑完程式不會自己結束**：Isaac Sim 關閉時常卡住。log 已經印出最後一個 iteration、`.pt` 也存好了就直接 Ctrl+C
- **背景訓練**：`TERM=xterm nohup ./isaaclab.sh -p ... > train.log 2>&1 &`，再用 `tail -f train.log` 看

## 接續訓練時，什麼可以改、什麼不能改

| 可以改（不影響 .pt 相容性） | 不能改（在 contract.py 或網路形狀） |
|---|---|
| reward 權重（env_cfg.py 的 RewardsCfg） | 觀測的項目、順序、歷史長度 |
| 隨機化範圍（EventCfg） | 動作的關節、順序、scale |
| 控制延遲：`KID_DELAY_MS=5,40`（預設 5~40 ms，實機量到約 6~9 ms；`0` = 不延遲） | |
| 觀測延遲：`KID_OBS_DELAY_MS=0,20`（預設 0~20 ms） | |
| IMU 安裝角 `KID_IMU_TILT_DEG=2`、陀螺儀零偏 `KID_GYRO_BIAS=0.03`（rad/s） | |
| 關節零點偏移 `KID_JOINT_OFFSET_DEG=2`、機身重心 `KID_COM_CM=1.5`（設成 0 = 關掉；見 mdp/sim2real.py） | |
| 腿部關節靜摩擦倍率 `KID_JOINT_FRICTION_SCALE=0.8,3.0`（× 0.1669 N·m ≈ 0.13~0.50；`1` = 關掉） | |
| 推力：`KID_PUSH=0.3`（預設 0） | 站姿 Q_STAND（含 STANCE_ROLL 站腳寬） |
| 推力間隔 `KID_PUSH_INTERVAL=3,6`（預設 5 s）、被推後暫停站立懲罰 `KID_PUSH_GRACE_S=1`（0 = 不暫停）、站立比例 `KID_STAND_RATIO=0.2` | |
| 原地踏步模式的權重 `KID_MARCH=0.1`（0 = 不練；看結果用 `PLAY_MARCH=1`，鍵盤模式按 M） | |
| 用手推：`env_cfg.py` 的 `HOLD_SCHEDULE`（時間表 + 力）、`KID_HOLD=0`（關）、`KID_HOLD_FORCE_SCALE`、`KID_HOLD_GRACE_S`（見下面） | |
| 地形：`KID_TERRAIN=mixed`（預設 flat = 純平地） | 步態週期與時鐘參數 |
| 指令範圍、episode 長度 | |
| 觀測雜訊大小 | 座標系定義 |
| 學習率、entropy 等 PPO 超參數 | 網路 hidden_dims / activation / normalization |
| 鏡射損失權重 `mirror_loss_coeff`、接續時的 σ 下限 `resume_noise_std_floor`（agents/rsl_rl_ppo_cfg.py） | |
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

## 變更紀錄：2026-12-09（跛腳步態、Play 速度）

### 起因

STAGE 1（站立）練完後接 STAGE 3（走路），走路時左腳有動、右腳幅度很小，還會一直轉圈。
用 `2026-12-09_13-29-36/model_1000.pt` 實測（GPU、16 台、前進 0.3 m/s、每台 10 秒）：

| 關節 | 左（峰對峰） | 右 | 右/左 |
|---|---|---|---|
| hip yaw | 1.7° | 0.8° | 0.49 |
| hip roll (ass) | 3.1° | 4.7° | 1.54 |
| ankle | 6.5° | 4.0° | 0.61 |

16 台裡有 3 台 10 秒內右轉了 64°～101°。

**先排除環境的問題**（`tools/check_env.py`）：鏡射 FK 誤差 1e-7 m、零動作站立的觀測跟它的鏡射差 < 0.005、
雙腳高度差 0。所以機器人模型和 `mdp/symmetry.py` 的鏡射規則都是對的，問題出在 policy 學歪了。

**原因**（看訓練曲線）：
1. STAGE 1 練完 σ = 0.023，接 STAGE 3 時直接沿用 → 前 100 次幾乎沒有探索，步態在 σ 漲回來之前就定型了
2. 只開了鏡射「資料擴增」。policy 一旦不對稱，鏡射樣本的 PPO ratio 會超出 clip 範圍、梯度 = 0，
   所以沒有東西把它拉回對稱 → `Loss/symmetry` 從 0.04 一路漲到 0.31（這點是推論）
3. `use_mirror_loss=True` 有打開，但 `mirror_loss_coeff` 沒設，rsl_rl 的預設是 0.0 → 等於沒開

### 改了什麼

| 檔案 | 改動 | 之前 |
|---|---|---|
| `agents/rsl_rl_ppo_cfg.py` | `mirror_loss_coeff=1.0`：直接懲罰 `MSE(actor(鏡射 obs), 鏡射(actor(obs)))` | 沒設 → 0.0，鏡射損失沒作用 |
| `agents/rsl_rl_ppo_cfg.py` | 新增 `resume_noise_std_floor = 0.4` | 沒有，`--resume` 完全照 `.pt` 的 σ |
| `scripts/reinforcement_learning/rsl_rl/train.py` | `runner.load()` 後讀上面的設定，把低於 0.4 的 σ 拉回 0.4，並印出前後值 | 沒有 |
| `scripts/reinforcement_learning/rsl_rl/play.py` | 跳過 reward 計算（play 用不到；reward 只讀狀態，不影響觀測） | 每步都算 reward |
| `scripts/reinforcement_learning/rsl_rl/play.py` | 關掉 Kit 的 `/app/runLoops/main/rateLimitEnabled` | 預設開、50 Hz → 每次畫面更新被卡滿 20 ms |
| `env_cfg.py`（`KIDEnvCfg_PLAY`） | `sim.render_interval = decimation × 2`：畫面 25 fps | 50 fps。只影響畫面，物理和 policy 還是 50 Hz |

訓練用的 `KIDEnvCfg` 沒有改；`STAGE` 是使用者自己切的，不在這次改動內。

### 驗證

**鏡射損失、σ 下限**（從 `2026-12-09_12-55-53/model_500.pt` 接續 3 次，1024 台）：

```
[KID] resume_noise_std_floor = 0.4：σ 平均 0.0232 → 0.4000
iter 500  Mean symmetry loss: 0.0311   Mean action std: 0.40
iter 501  Mean symmetry loss: 0.0028   Mean action std: 0.40
iter 502  Mean symmetry loss: 0.0018   Mean action std: 0.40
```

**Play 速度**（每 1 秒模擬要花的真實時間）：

| 設定 | 改之前 | 改之後 |
|---|---|---|
| GPU、16 台、GUI | 約 4.2 s | — |
| CPU、1 台、headless | 約 1.07 s | 0.80 s |
| CPU、1 台、GUI | 約 2.1 s | 1.19 s |

### 還沒驗證

完整的 STAGE 3 重練還沒跑，所以還不知道跛腳有沒有修好。跑完後的驗收標準：
- 訓練中 `Loss/symmetry` 一直 < 0.05；`Policy/mean_std` 不要在 100 次內掉到 0.1 以下；`track_lin_vel_xy_exp` > 0.8（上次 0.57）
- 前進 0.3 m/s：每個關節的右/左幅度比在 0.8～1.25；16 台裡沒有一台 10 秒內 yaw 偏超過 ±30°

**後續（同日）**：已經重練。TensorBoard 數字（第一個 iteration 的 episode 統計是空的，不列）：

| run | 階段 | 接續自 | σ（+125 → 最後） | `Loss/symmetry` 最後 | `track_lin_vel_xy_exp` 最後 | `track_ang_vel_z_exp` 最後 |
|---|---|---|---|---|---|---|
| `2026-12-09_14-07-52` | STAGE 3 | `12-55-53/model_500` | 0.33 → 0.10 | 0.0001 | 0.83 | 0.76 |
| `2026-12-09_14-46-21` | STAGE 4 | `14-07-52/model_1000` | 0.33 → 0.12 | 0.0001 | 0.80 | 0.71 |

訓練指標都過了驗收標準；**實際步態（左右幅度比、yaw 偏移）還沒用 limp_check 量**。

## 變更紀錄：2026-12-09 下午（延遲、零點偏移、關節摩擦隨機化）

### 起因

**實機延遲量測**（driver 的 LATENCY 面板，平均 / 最大 ms）：

| 段落 | 平均 | 最大 |
|---|---|---|
| walking → driver 指令 | 0.92 | 2.02 |
| driver 等控制迴圈 | 5.27 | 6.42 |
| 電腦 → 馬達寫入 | 0.09～0.22 | 0.75 |
| 馬達 → 電腦讀取（3 條 bus） | 1.42～5.11 | 5.30 |
| 每圈 USB + 發布 | 11.60 | 13.52 |

- 控制延遲（policy 下指令 → 馬達收到）≈ 6～9 ms；觀測延遲（讀到 → walking node 收到）≈ 5～14 ms。
- 「網頁 ↔ driver」單程那兩行是兩台電腦時鐘不一致造成的（785 / −759 ms），不能用；網頁也不在控制迴圈裡。
- **舊的控制延遲 20～40 ms 沒涵蓋實機的 6～9 ms**（實機比訓練下限還低，是範圍外，不是「比較保守」）。

**馬達摩擦**：BAM 的 `params/xm540_w270/m1.json` 對照 Isaac Lab 現況：

| BAM 參數 | 值 | Isaac Lab |
|---|---|---|
| `friction_base` | 0.1669 N·m | 已經是 `friction`；PhysX 實測動摩擦也 = 0.1669（不用另外加 `dynamic_friction`） |
| `friction_viscous` | 0.0602 | 已經併進 `damping`（2.74712 = kt²/R 2.6869 + 0.0602）；**不要再設 `viscous_friction`** |
| `armature` | 0.03554 | 已經在用 |
| `q_offset` | −0.42° | 在關節零點偏移隨機化範圍內 |
| `command_delay` | 0.94 ms | 在控制延遲範圍內 |

m2～m6 多的 Stribeck、負載相關摩擦，PhysX 的關節摩擦只能設常數，放不進去（要自己寫 actuator，沒做）。
負載相關那項不小（m5：馬達出 5 N·m 時摩擦約多 1 N·m，這是用參數算的、沒實測）→ 先用隨機化涵蓋。

### 改了什麼

| 檔案 | 改動 | 之前 |
|---|---|---|
| `env_cfg.py` | `KID_DELAY_MS` 預設 `5,40`（2～16 個物理步） | `20,40`（8～16 步） |
| `env_cfg.py` | `KID_JOINT_OFFSET_DEG` 預設 2（使用者改的） | 1 |
| `env_cfg.py` | 新增 `JOINT_FRICTION_SCALE`（`KID_JOINT_FRICTION_SCALE`，預設 `0.8,3.0`）和 `EventCfg.joint_friction`：`randomize_joint_parameters`、startup、只套腿部 12 軸、`operation="scale"` | 摩擦固定 0.1669，沒有隨機化 |
| `env_cfg.py` | 啟動 log 多印「腿部關節靜摩擦 ×0.8~3」 | — |

- 用 `scale` 不用 `abs`：`abs` 時 Isaac Lab 會用同一個範圍另外抽「黏滯摩擦」，等於阻尼多 0.1～0.5。
- 0.8～3.0 → 約 0.13～0.50 N·m。下限涵蓋 m2～m6 的基本摩擦（0.144～0.157）；上限是估的，沒有實測依據。
- 腰（也用 `LEG_MOTOR`）、手、頭的摩擦沒有隨機化。觀測延遲維持 0～20 ms。

### 驗證

8 台、headless，建環境後讀 PhysX `get_dof_friction_properties()`：

| | 腿部靜摩擦 | 腿部動摩擦 | 黏滯 |
|---|---|---|---|
| `KID_JOINT_FRICTION_SCALE=1` | 全部 0.16689 | 全部 0.16689 | 0 |
| 預設 `0.8,3.0` | 0.143～0.494（平均 0.305） | 0.136～0.485 | 0 |

每台、每顆關節的值都不同（例：env0 = `0.358, 0.148, 0.439, …`）；腰維持 0.1669、手和頭 0；跑 5 步沒有錯誤。
log 印出：`控制延遲 = 5.0 ~ 40.0 ms（2 ~ 16 個物理步）`、`關節零點 ±2°`、`腿部關節靜摩擦 ×0.8~3`。

### 還沒驗證

- 新設定還沒訓練。`2026-12-09_14-46-21/model_1500.pt` 是用舊設定練的（`env.yaml`：`min_delay 8`、`max_delay 16`、`joint_offset_deg 1.0`、沒有摩擦隨機化）。
  建議 STAGE 4 從它接續：
  ```
  TERM=xterm ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-KID2026-v0 --headless --resume --load_run 2026-12-09_14-46-21 --checkpoint model_1500.pt
  ```
  對照 model_1500：`track_lin_vel_xy_exp` 0.80、timeout 比例 0.94。摩擦最高 0.5 N·m，稍微降是合理的；降到 0.6 以下要檢查。
- 摩擦上限 3.0 倍、m3～m6 的負載相關摩擦有沒有比 m1 準：要用 BAM 比較 m1～m6 的預測誤差（`study.db` 只有一個 study，分不出是哪個模型）。
- walking node 自己的計算時間、IMU 路徑、馬達韌體響應時間：實機 LATENCY 面板沒量到。


## 變更紀錄：2026-12-10（走路左右晃）

**起因**：`2026-12-10_14-29-44/model_1700`（STAGE 4、推力 0.6）前進 0.3 m/s 時左右晃。64 台、10 秒實測：

| | model_1500（推力 0.3） | model_1700（推力 0.6） |
|---|---|---|
| roll 峰對峰 | 10.0° | 17.2° |
| roll 角速度 RMS | 0.64 rad/s | 1.07 rad/s |
| pitch 峰對峰 | 4.2° | 4.6° |

**改了什麼**

| 檔案 | 改動 | 之前 |
|---|---|---|
| `env_cfg.py` | `ang_vel_xy_l2` 權重 −0.2 | −0.05 |
| `env_cfg.py` | `flat_orientation_l2` 權重 −5.0 | −1.0 |
| `mdp/posture.py` | 新增 `ang_vel_xy_l2`：內建版 × `posture_scale`（剛被推 ×0.2、扶著 / 剛放手 ×0），`env_cfg.py` 改用這個 | Isaac Lab 內建版，被推時照罰 |
| `env_cfg.py` | STAGE 4 推力 0.6；`mode_probs` 的 backward、lateral 0.15 → 0.2 | 0.3；0.15 |

**驗證**：256 台、1000 步，在 reward 計算的同一時刻比對：新項 = 內建 `ang_vel_xy_l2` × 倍率，最大誤差 9.5e-7；
倍率 1 / 0.2 / 0 的樣本數 192545 / 31448 / 32007（三種情況都有出現）。

**還沒驗證**：接續訓練後 roll 有沒有降、抗推（0.5 / 0.7 / 0.9 m/s 跌倒率）有沒有變差。


## 變更紀錄：2026-12-10（armature、電池電壓隨機化）

**起因**：`actuator_gains` 只隨機 K、D；電池掉電時堵轉力矩、無載轉速也會一起降，但 DCMotor 的轉速-力矩曲線一直停在 16.5 V。
擺腿的高速區真正限制力矩的是這條曲線：ω = 3 rad/s 時上限 16.5 V 是 7.77 N·m，13.2 V 只剩 4.60。armature 原本固定 0.0355。

**改了什麼**

| 檔案 | 改動 |
|---|---|
| `delayed_motor.py` | `DelayedDCMotorCfg` 新增 `voltage_ref`、`voltage_range`；每次 reset 每台抽 V，s = V / voltage_ref（12 軸共用）。K 乘 s（目標角換成 q + s·(q_des − q)）、`_clip_effort` 的堵轉 / 無載轉速乘 s；D、effort_limit 不變。`voltage_range=None` 時跟原版完全相同 |
| `robot_cfg.py` | `LEG_MOTOR_VOLTAGE = 16.5`，傳給 legs 的 `voltage_ref`；註解更新 |
| `env_cfg.py` | `KID_BATTERY_V`（預設 `13.2,16.5`）→ `legs.voltage_range`；`KID_ARMATURE_SCALE`（預設 `0.8,1.2`）→ 新 event `joint_armature`（startup、腿部 12 軸、scale）；啟動 log 多一行 |

- 觀測 / 動作沒變 → 可以 `--resume`。
- K 實際範圍 = `actuator_gains` 的 ×0.8~1.2 再乘電壓 ×0.8~1.0 → ×0.64~1.2。
- 腰（也用 `LEG_MOTOR`）、手、頭沒有電壓 / armature 隨機化。電流大時的瞬間壓降沒有模擬。armature 範圍是估的。
- 關掉：`KID_BATTERY_V=16.5 KID_ARMATURE_SCALE=1`。`tools/check_env.py` 的受控模式沒有關這兩項（也沒關 `joint_friction`）。

**驗證**（8 台 headless，改前 / 改後同一支腳本）

| | 改前 | 改後（預設） | 改後（16.5 V、×1） |
|---|---|---|---|
| 腿部 armature（PhysX 讀回） | 全部 0.03554 | 0.0285~0.0425，96 個值都不同；腰維持 0.0355 | 全部 0.03554 |
| ω=3 力矩上限 env0..3 | 全部 7.765 | 5.637 / 6.338 / 5.549 / 6.687（= 公式，誤差 0） | 全部 7.765 |
| 有效 K / (K_rand × s) | — | 相對誤差 5.5e-6 | 1.0e-6 |

reset 後電壓有重抽；隨機動作 300 步沒有 NaN；`train.py` 64 台跑 2 iteration 正常，`env.yaml` 有記 `voltage_range`、`armature_distribution_params`。

**還沒驗證**：訓練效果（追速、抗推會不會變差）。


## 變更紀錄：2026-12-10（抬腳高度改量離地高度、後退多練）

**起因**：之後要練上下板子。舊的 `gait_swing_height`（`clock.feet_swing_height_curve_rel`）量的是「擺動腳 link 原點 − 另一隻腳 link 原點」，
兩腳站在不同高度時會算錯：上板子時擺動末段（目標 0）會看到 +h，被罰後學成不敢踩上去；下板子則是 −h。後退要多練。

**改了什麼**

| 檔案 | 改動 |
|---|---|
| `mdp/foot_clearance.py`（新） | `FeetSwingClearance`：離地高度 = 鞋底到腳底下地面最近的垂直距離。目標曲線、時鐘遮罩、push_grace 都跟舊版一樣。`foot_scanner_cfg`：每隻腳一個 RayCaster（14 × 10 cm、間距 2 cm、48 條，從原點上方 20 cm 垂直往下打，只打地形） |
| `env_cfg.py` | `gait_swing_height` 改用 `FeetSwingClearance`（權重 −200、目標 5 cm 不變）；scene 多 `foot_scan_l` / `foot_scan_r`；`mode_probs` backward 0.2 → 0.35（正規化後 17% → 26%） |

- 比較的點：腳掌外框內的射線（在射線位置算鞋底平面高度 − 地面），加上鞋底 4 個底角（附近 4 條射線地面一致才算）。
- RayCaster 的 `offset` 和掃描格在 `ray_alignment="yaw"` 時只跟著 yaw 轉（`ray_caster.py:224`），不會跟腳掌 pitch / roll → 掃描格比腳掌大，再用外框篩選。
- 平地、腳掌放平時跟舊版相同；腳尖朝下時量的是腳尖，所以比舊版（link 原點）嚴格。
- 只有 reward 用，觀測沒變 → 可以 `--resume`。舊函式留著（`tools/test_swing_curve.py` 還在用）。

**驗證**（`/tmp` 腳本，Play 設定、headless）

| 測試 | 結果 |
|---|---|
| A1 平地站 2 秒 | 離地高度 ≤ 0.12 mm |
| A2 同姿勢懸空，抬高 5 cm 前後相減 | 0.0500（誤差 < 1e-7） |
| A3 整台前傾 10° 懸空 | = 外框最低角 z（誤差 3e-8） |
| A4 合成資料：腳跟貼地、腳尖搭在 2 cm 板子邊緣 | 0.0（手算 0）；「最低點 − 最高地面」會是 −0.02 |
| B1 跨平台邊緣懸空（5 種階高 1.3~2.6 cm，h 從地形原點 z / 6 獨立算） | 跟預期最大差 0.11 mm；舊版顯示 0 |
| B2 跨邊緣站 1.5 秒、兩腳著地（3 台） | 新 −0.76 ~ +2.5 mm；舊 −11.7 / −13.8 / −16.5 mm |

B2 的 +2.5 mm：腳掌傾斜、最低角離板子邊緣 < 1 cm → 底角不算，只靠射線（誤差 ≤ 間距 × tan 傾角）。對 reward 的影響 ≈ 0.001。
`train.py` flat / steps 各 64 台 2 iteration 正常。

**還沒驗證**：訓練效果。後退速度範圍是 −1.0 ~ −0.1 m/s（11/02 是 −0.3），實際做得到多快沒量過。
