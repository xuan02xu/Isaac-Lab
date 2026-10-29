"""不需要 Isaac Sim 的相位式擺動高度 Reward 快速測試。需要 torch。

python kid/tools/test_swing_curve.py
"""
import importlib.util
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

root = Path(__file__).resolve().parents[1]
# 載入 gait_clock.py 需要 IsaaclLab 的名稱，測試只用到 torch 演算，故使用最小假的模組。
for name in ("isaaclab", "isaaclab.managers", "isaaclab.utils", "isaaclab.utils.math"):
    m = types.ModuleType(name)
    m.__path__ = []
    sys.modules[name] = m
sys.modules["isaaclab.managers"].ManagerTermBase = type("ManagerTermBase", (), {})
for name in ("quat_apply_inverse", "yaw_quat"):
    setattr(sys.modules["isaaclab.utils.math"], name, lambda *args, **kwargs: None)
for name, folder in (("swingkid", root), ("swingkid.mdp", root / "mdp")):
    m = types.ModuleType(name)
    m.__path__ = [str(folder)]
    sys.modules[name] = m


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


C = load("swingkid.contract", root / "contract.py")
gc = load("swingkid.mdp.gait_clock", root / "mdp" / "gait_clock.py")

phase = torch.tensor([[0.00, 0.55, 0.775, 0.999999, 1.0]])
heights = gc.swing_height_reference(phase, 0.03)
assert heights.shape == phase.shape
assert abs(heights[0, 0].item()) < 1e-7
assert abs(heights[0, 1].item()) < 1e-7
assert abs(heights[0, 2].item() - 0.03) < 1e-6
assert abs(heights[0, 3].item()) < 1e-6
assert abs(heights[0, 4].item()) < 1e-6

feet_cfg = SimpleNamespace(name="robot", body_ids=[0, 1])
sensor_cfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1])


def make_env(step, z_left, z_right, forward=0.3):
    cmd = torch.tensor([[0., forward, 0.]])
    robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=torch.tensor([[[0.,0.,z_left],[0.,0.,z_right]]])))
    return SimpleNamespace(step_dt=0.02, episode_length_buf=torch.tensor([step]),
         command_manager=SimpleNamespace(get_command=lambda name: cmd), scene={"robot":robot})

# 時鐘第 23 步，左腳擺動中段，右腳支撐。
env = make_env(23, 0.03, 0)
ph = gc.leg_phase(env)
assert ph[0,0] >= C.STANCE_RATIO and ph[0,1] < C.STANCE_RATIO
expected = gc.swing_height_reference(ph)[0,0].item()
reward_error = gc.feet_swing_height_curve_rel(env, sensor_cfg, feet_cfg).item()
assert abs(reward_error - (0.03-expected)**2) < 1e-7

# 該擺動時完全不抬仍有高度懲罰，不能鑽 contact mask 漏洞。
flat_env = make_env(23, 0.0, 0.0)
assert gc.feet_swing_height_curve_rel(flat_env, sensor_cfg, feet_cfg).item() > 0.0008
# 站立模式強制雙腳支撐，不應觸發高度懲罰。
stand = make_env(23, 0.0, 0.0, forward=0.0)
assert abs(gc.feet_swing_height_curve_rel(stand, sensor_cfg, feet_cfg).item()) < 1e-9
print('PASS: cyclic curve, swing reference, clock mask, standing mode')
