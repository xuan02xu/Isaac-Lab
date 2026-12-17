# -*- coding: utf-8 -*-
"""
kid/mdp —— KID2026 自己寫的 MDP 元件
====================================

    gait_clock.py   步態時鐘：觀測（gait_phase、standing_mode）+ 跟時鐘綁在一起的 reward
    foot_orientation.py  腳掌姿態 reward：roll 水平、擺動腳 pitch 水平、pitch 照人類步態參考曲線、不點地、不跳
    foot_clearance.py    擺動腳離地高度 reward（腳底 RayCaster 量地面，上下板子用）
    posture.py      機身姿態 reward：只罰後仰
    motion_command.py  速度指令：每台機器人抽一種動作模式（前進/後退/平移/轉彎/原地轉/混合）
    symmetry.py     左右鏡射資料擴增（agents/rsl_rl_ppo_cfg.py 的 symmetry_cfg 用）
    sim2real.py     感測器誤差：觀測延遲、IMU 安裝角 / 零偏、關節零點偏移（動作 + 觀測）
    push.py         推機器人 + 記錄被推的時間（被推後暫停站立懲罰，gait_clock.recently_pushed）
    hand_hold.py    虛擬的手：站立時把機器人推斜、扶著、放手（被扶著時暫停姿態懲罰，gait_clock.posture_free）

Isaac Lab 內建的 locomotion 函式（track_lin_vel_xy_yaw_frame_exp、feet_slide…）
在 env_cfg.py 裡直接從 isaaclab_tasks 引用，不在這裡重新匯出 ——
這樣看 env_cfg.py 就分得出哪些是內建的（mdp.xxx）、哪些是自己寫的（clock.xxx）。
"""
