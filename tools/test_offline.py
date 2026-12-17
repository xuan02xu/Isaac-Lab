"""離線測試：不需要 Isaac Sim。

用法：python tools/test_offline.py <kid 資料夾> <IsaacLab 原始碼資料夾>
      （IsaacLab 只用到 source/isaaclab/isaaclab/utils/math.py，它是純 torch）
需要：torch、tensordict、pyyaml

isaaclab 的其他依賴換成假的，只測純 torch / 純 Python 的邏輯：
  步態時鐘、時鐘 reward、左右鏡射、contract、check_resume、觀測宣告順序。
"""
import importlib.util
import math
import sys
import types
from types import SimpleNamespace

import torch
from tensordict import TensorDict

PKG = sys.argv[1]          # .../kid_gait/kid
IL = sys.argv[2]           # IsaacLab v2.3.2 原始碼

# ---------------- 假的 isaaclab 模組 ----------------
# 只放被測程式 import 到的東西：isaaclab.utils.math 用真的（純 torch），ManagerTermBase 用最簡單的替身
isaaclab = types.ModuleType("isaaclab"); isaaclab.__path__ = []
utils = types.ModuleType("isaaclab.utils"); utils.__path__ = []
spec = importlib.util.spec_from_file_location("isaaclab.utils.math", f"{IL}/source/isaaclab/isaaclab/utils/math.py")
ilmath = importlib.util.module_from_spec(spec); sys.modules["isaaclab.utils.math"] = ilmath; spec.loader.exec_module(ilmath)
managers = types.ModuleType("isaaclab.managers")


class ManagerTermBase:
    """isaaclab.managers.ManagerTermBase 的替身：記住 cfg 和 env。

    num_envs / device 跟真的一樣是唯讀 property（v2.3.2 managers/manager_base.py）：
    2026-10-30 HandHold 在 __init__ 裡寫了 self.device = ...，真的 Isaac Lab 會丟 AttributeError，
    舊的替身沒有這兩個 property 所以測試沒抓到。
    """

    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env

    @property
    def num_envs(self):
        return self._env.num_envs

    @property
    def device(self):
        return self._env.device


managers.ManagerTermBase = ManagerTermBase
# posture.py 在模組層級用 SceneEntityCfg("robot") 當預設值 → 給一個只記名字的替身
managers.SceneEntityCfg = lambda name="robot", **kw: SimpleNamespace(name=name, **kw)
sys.modules.update({"isaaclab": isaaclab, "isaaclab.utils": utils, "isaaclab.managers": managers})

# kid 套件：用真的目錄（contract.py 是純 Python，可以直接 import），但不執行 kid/__init__.py
kidpkg = types.ModuleType("kidt"); kidpkg.__path__ = [PKG]
mdppkg = types.ModuleType("kidt.mdp"); mdppkg.__path__ = [f"{PKG}/mdp"]
sys.modules.update({"kidt": kidpkg, "kidt.mdp": mdppkg})


def load(name, path):
    """用檔案路徑載入一個模組，並以 name 登記到 sys.modules（讓模組裡的相對 import 找得到彼此）。"""
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m


C = load("kidt.contract", f"{PKG}/contract.py")
gc = load("kidt.mdp.gait_clock", f"{PKG}/mdp/gait_clock.py")
sym = load("kidt.mdp.symmetry", f"{PKG}/mdp/symmetry.py")
hh = load("kidt.mdp.hand_hold", f"{PKG}/mdp/hand_hold.py")
posture = load("kidt.mdp.posture", f"{PKG}/mdp/posture.py")

fails = 0                  # 失敗的檢查數；最後當 exit code 用


def check(name, ok, detail=""):
    """印出一項檢查的結果。ok = False 時計入 fails，detail 是給人看的實際值。"""
    global fails
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    fails += 0 if ok else 1


# ---------------- 假環境 ----------------
def yawq(th):  # (w,x,y,z)
    """只繞 Z 軸轉 th 弧度的四元數。"""
    return torch.tensor([math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)])


def make_env(cmd, steps, feet_pos=None, root_pos=None, root_quat=None, contact=None, jp=None, djp=None):
    """組一個假的 env，只有被測函式會讀到的欄位。

    cmd       : (N, 3) 速度指令
    steps     : 每台的 episode_length_buf（決定步態相位）
    feet_pos  : (N, 2, 3) 兩隻腳的世界座標；root_pos / root_quat：機身位置與姿態
    contact   : (N, 2) bool，著地的腳給 20 N 的接觸力
    jp / djp  : (N, 12) 關節角 / 預設關節角
    """
    n = cmd.shape[0]
    data = SimpleNamespace(
        body_pos_w=feet_pos if feet_pos is not None else torch.zeros(n, 2, 3),
        root_pos_w=root_pos if root_pos is not None else torch.zeros(n, 3),
        root_quat_w=root_quat if root_quat is not None else yawq(0.0).repeat(n, 1),
        joint_pos=jp if jp is not None else torch.zeros(n, 12),
        default_joint_pos=djp if djp is not None else torch.zeros(n, 12),
    )
    f = torch.zeros(n, 3, 2, 3)                      # 接觸力歷史 (N, 歷史 3 幀, 2 隻腳, xyz)
    if contact is not None:
        f[:, :, :, 2] = contact.float().unsqueeze(1) * 20.0
    sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w_history=f))

    def write_joint_state_to_sim(position, velocity, joint_ids=None, env_ids=None):
        """Articulation.write_joint_state_to_sim 的替身：只改 data（沒有物理，body 位置不會跟著變）。"""
        data.joint_pos, data.joint_vel = position.clone(), velocity.clone()

    scene = {"robot": SimpleNamespace(data=data, write_joint_state_to_sim=write_joint_state_to_sim)}
    scene_obj = SimpleNamespace(sensors={"contact_forces": sensor}, __getitem__=None)

    class Scene(dict):
        """env.scene["robot"] 用 dict 取、env.scene.sensors 用屬性取 → 兩種都要支援。"""

        sensors = {"contact_forces": sensor}

    sc = Scene(scene)
    return SimpleNamespace(
        episode_length_buf=torch.tensor(steps), step_dt=0.02,
        command_manager=SimpleNamespace(get_command=lambda name: cmd), scene=sc,
        sim=SimpleNamespace(forward=lambda: None),   # SimulationContext.forward 的替身（BaseHeightOverStanceFoot 量目標前會呼叫）
    )


# 已經 resolve 好的選擇器替身（body_ids / joint_ids 直接給）
FEET = SimpleNamespace(name="robot", body_ids=[0, 1])
FEETC = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
LEGS = SimpleNamespace(name="robot", joint_ids=list(range(12)))
walk = torch.tensor([[0.3, 0.0, 0.0]])      # 前進 0.3 m/s（URDF 座標：前後在第 0 軸）

print("== 時鐘 ==")
env = make_env(walk.repeat(3, 1), [0, 15, 30])
ph = gc.leg_phase(env, period=0.6)
check("相位 0/0.3/0.6 s → 0/0.5/0", torch.allclose(ph[:, 0], torch.tensor([0.0, 0.5, 0.0]), atol=1e-6), ph.tolist())
env = make_env(walk.repeat(60, 1), list(range(60)))
st = (gc.leg_phase(env, period=0.6) < gc.STANCE_RATIO)
patL = "".join("1" if x else "0" for x in st[:, 0].tolist()); patR = "".join("1" if x else "0" for x in st[:, 1].tolist())
print("    左腳支撐(60步):", patL); print("    右腳支撐(60步):", patR)
check("每週期 30 步、兩週期完全相同", patL[:30] == patL[30:] and patR[:30] == patR[30:])
check("左腳支撐 17 步(0~16)、右腳支撐 17 步(0~1, 15~29)", patL[:30].count("1") == 17 and patR[:30].count("1") == 17, (patL[:30], patR[:30]))
try:
    gc.leg_phase(make_env(walk, [0]), period=0.61); check("週期不是 0.02 的整數倍要報錯", False)
except ValueError:
    check("週期不是 0.02 的整數倍要報錯", True)
check("右腳 = 左腳 + 0.5", torch.allclose(ph[:, 1], (ph[:, 0] + 0.5) % 1), "")
cmds = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.03, 0.03, 0.05]])
env = make_env(cmds, [7, 7, 7])
st = gc.is_standing(env)
check("零指令=站立、原地轉≠站立、死區內小指令=站立", st.tolist() == [True, False, True], st.tolist())
ph = gc.leg_phase(env, period=0.6)
check("站立時相位凍結 0.025 → 兩腳都在支撐期", bool(((ph[[0, 2]] < gc.STANCE_RATIO).all())), ph.tolist())
g = gc.gait_phase(env, period=0.6)
check("gait_phase 是單位圓上的點", torch.allclose(g.norm(dim=1), torch.ones(3)), "")

print("== feet_contact_schedule ==")
env = make_env(walk.repeat(2, 1), [5, 5], contact=torch.tensor([[True, True], [False, True]]))
# step 5 → φ=0.1667：左 0.1667<0.55 支撐、右 0.6667 擺動 → 期望 [T, F]
r = gc.feet_contact_schedule(env, FEETC, period=0.6)
check("[T,T] → 1 分、[F,T] → 0 分（期望左著地、右擺動）", r.tolist() == [1.0, 0.0], r.tolist())

print("== feet_distance_signed（kid 座標系：前 +X、左 +Y）==")


def feet_world(left_b, right_b, th):
    """機身座標的左右腳位置 → 機身朝向 th 時的世界座標。回傳 ((1, 2, 3) 腳位置, (1, 4) 機身四元數)。"""
    q = yawq(th).unsqueeze(0)
    lw = ilmath.quat_apply(q, torch.tensor([left_b]))
    rw = ilmath.quat_apply(q, torch.tensor([right_b]))
    return torch.stack([lw, rw], dim=1), q


res = []
for th in [0.0, 0.7, 2.5, -1.9]:
    fp, q = feet_world([0.0, 0.07, 0.0], [0.0, -0.07, 0.0], th)       # 左腳在 +Y（左邊）
    env = make_env(walk, [0], feet_pos=fp, root_quat=q)
    res.append(gc.feet_distance_signed(env, FEET).item())
check("正常張開 14 cm、任意朝向 → 1.0", all(abs(x - 1) < 1e-5 for x in res), res)
fp, q = feet_world([0.0, -0.07, 0.0], [0.0, 0.07, 0.0], 0.7)          # 交叉
env = make_env(walk, [0], feet_pos=fp, root_quat=q)
x = gc.feet_distance_signed(env, FEET).item()
check("交叉 14 cm → 掉到 ~0.5", abs(x - 0.5) < 1e-3, x)
fp, q = feet_world([0.036, 0.0475, 0.0], [-0.036, -0.0475, 0.0], 0.7)  # 橫向 95、前後錯開 72 mm
env = make_env(walk, [0], feet_pos=fp, root_quat=q)
x = gc.feet_distance_signed(env, FEET).item()
check("橫向 95 mm + 前後 72 mm → 會被罰（< 1）", x < 0.9, x)
# 對照：kid_rl 的寫法（用 heading_w，假設 +X 是前方）。URDF 前方就是 +X → 兩種寫法結果相同
fp, q = feet_world([0.0, 0.07, 0.0], [0.0, -0.07, 0.0], 0.0)
fwd_w = ilmath.quat_apply(q, torch.tensor([[1.0, 0.0, 0.0]]))
yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
d = fp[:, 0, :2] - fp[:, 1, :2]
lat_kidrl = (-torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]).item()
check("（對照）kid_rl 的 heading_w 寫法在 URDF 座標系量到的橫向距離 = 0.14（一致）", abs(lat_kidrl - 0.14) < 1e-6, lat_kidrl)

print("== swing_height_reference (clock swing curve) ==")
phs = torch.tensor([[0.35, 0.55, 0.775, 0.999999, 0.0]], dtype=torch.float32)
hs = gc.swing_height_reference(phs, target_height=0.03)
check("支撐 0.35 高度 = 0", abs(hs[0, 0].item()) < 1e-7, hs.tolist())
check("離地 0.55 高度 = 0", abs(hs[0, 1].item()) < 1e-7)
check("擺動中段 0.775 高度 = 3cm", abs(hs[0, 2].item() - 0.03) < 1e-6)
check("準備著地 1.00 高度回到 0", abs(hs[0, 3].item()) < 1e-5)
check("下一週期 0.00 高度 = 0", abs(hs[0, 4].item()) < 1e-7)

print("== feet_swing_height_rel ==")
fp = torch.tensor([[[0, 0, 0.033 + 0.04], [0, 0, 0.04]], [[0, 0, 0.04], [0, 0, 0.04]]])
env = make_env(walk.repeat(2, 1), [0, 0], feet_pos=fp, contact=torch.tensor([[False, True], [False, True]]))
r = gc.feet_swing_height_rel(env, FEETC, FEET, target_height=0.033)
check("抬 3.3 cm → 0；沒抬 → 0.033²", torch.allclose(r, torch.tensor([0.0, 0.033 ** 2]), atol=1e-8), r.tolist())
# mask="clock"：step 20 → 左相位 0.667（擺動）、右 0.167（支撐）。兩腳都著地、都沒抬 → 仍要罰左腳
fp = torch.tensor([[[0, 0, 0.04], [0, 0, 0.04]], [[0, 0, 0.04 + 0.05], [0, 0, 0.04]]])
both = torch.tensor([[True, True], [True, True]])
env = make_env(walk.repeat(2, 1), [20, 20], feet_pos=fp, contact=both)
r = gc.feet_swing_height_rel(env, FEETC, FEET, target_height=0.05, mask="clock", period=0.6)
check("clock：該擺動卻沒抬 → 0.05²（contact 模式這裡是 0 = 漏洞）；抬到 5 cm → 0",
      torch.allclose(r, torch.tensor([0.05 ** 2, 0.0]), atol=1e-8), r.tolist())
r = gc.feet_swing_height_rel(env, FEETC, FEET, target_height=0.05, mask="contact")
check("（對照）contact 模式：兩腳都著地 → 完全不罰", torch.allclose(r, torch.zeros(2)), r.tolist())
env = make_env(torch.zeros(2, 3), [20, 20], feet_pos=fp, contact=both)
r = gc.feet_swing_height_rel(env, FEETC, FEET, target_height=0.05, mask="clock", period=0.6)
check("clock：站立模式（相位凍結在雙腳支撐）→ 不罰", torch.allclose(r, torch.zeros(2)), r.tolist())

print("== BaseHeightOverStanceFoot ==")
fp = torch.tensor([[[0, 0, 0.04], [0, 0, 0.04]]])
env = make_env(walk, [0], feet_pos=fp, root_pos=torch.tensor([[0, 0, 0.47]]))
term = gc.BaseHeightOverStanceFoot(SimpleNamespace(params={"asset_cfg": FEET, "target_height": None}), env)
check("自動量到的目標 = 0.43", abs(term.target_height - 0.43) < 1e-6, term.target_height)
check("站姿 → 1.0", abs(term(env, FEET).item() - 1.0) < 1e-6, "")
env.scene["robot"].data.root_pos_w = torch.tensor([[0, 0, 0.47 - 0.046]])
check("蹲低 46 mm → exp(−25×0.046)=0.317", abs(term(env, FEET).item() - math.exp(-25 * 0.046)) < 1e-5, term(env, FEET).item())
try:
    bad = make_env(walk, [0], feet_pos=torch.zeros(1, 2, 3), root_pos=torch.zeros(1, 3))
    gc.BaseHeightOverStanceFoot(SimpleNamespace(params={"asset_cfg": FEET, "target_height": None}), bad)
    check("量到離譜的值要報錯", False)
except RuntimeError:
    check("量到離譜的值要報錯", True)
# 2026-12-14：建 term 時關節還在 USD 的 0 度（直腿），要先寫成預設站姿、sim.forward() 之後才量。
#   假的正向運動學：sim.forward() 被呼叫時才把腳換到站姿的位置 → 沒先寫站姿就量，會量到直腿的 0.47
djp_bh = torch.full((1, 12), 0.3)
env_bh = make_env(walk, [0], feet_pos=torch.zeros(1, 2, 3), root_pos=torch.tensor([[0, 0, 0.47]]), djp=djp_bh)
rb_bh = env_bh.scene["robot"]
env_bh.sim.forward = lambda: setattr(rb_bh.data, "body_pos_w", torch.tensor([[[0, 0, 0.04], [0, 0, 0.04]]]))
term_bh = gc.BaseHeightOverStanceFoot(SimpleNamespace(params={"asset_cfg": FEET, "target_height": None}), env_bh)
check("先寫入預設站姿 + sim.forward() 再量 → 0.43（不是直腿的 0.47）", abs(term_bh.target_height - 0.43) < 1e-6,
      term_bh.target_height)
check("寫入的關節角 = default_joint_pos", torch.equal(rb_bh.data.joint_pos, djp_bh), rb_bh.data.joint_pos[0, :3].tolist())

print("== stand_still ==")
jp = torch.full((2, 12), 0.1)
env = make_env(torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]]), [0, 0], jp=jp)
r = gc.stand_still(env, LEGS)
check("站立 → 12×0.1=1.2；走路 → 0", torch.allclose(r, torch.tensor([1.2, 0.0])), r.tolist())

print("== swing_joint_deviation（髖 roll，[左, 右] = 關節 1、7）==")
HIPR = SimpleNamespace(name="robot", joint_ids=[1, 7])
jp = torch.zeros(3, 12); jp[:, 1] = 0.2; jp[:, 7] = 0.3
cmds = torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.2, 0.0]])   # 前進、前進、側移（左方 = +Y）
env = make_env(cmds, [0, 0, 0], jp=jp, contact=torch.tensor([[False, True], [True, True], [False, False]]))
r = gc.swing_joint_deviation(env, FEETC, HIPR)
check("左腳離地 → 只算左 0.2；兩腳著地 → 0；側移 → 0", torch.allclose(r, torch.tensor([0.2, 0.0, 0.0])), r.tolist())

print("== 鏡射：規則 ==")
check("LEG_SWAP = 前後 6 個對調", sym.LEG_SWAP == [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5], sym.LEG_SWAP)
check("LEG_SIGN = yaw/roll −1、pitch +1（左右相同）",
      sym.LEG_SIGN.tolist() == [-1.0, -1.0, 1.0, 1.0, 1.0, -1.0] * 2, sym.LEG_SIGN.tolist())
a = torch.randn(7, 12)
check("動作：mirror∘mirror = 恆等（對調 + 變號兩次 = 原值）", torch.equal(sym.mirror_actions(sym.mirror_actions(a)), a))
check("動作：mirror = 對調 + LEG_SIGN", torch.equal(sym.mirror_actions(a), a[:, sym.LEG_SWAP] * sym.LEG_SIGN))
q0 = torch.tensor([[C.Q_STAND[n] for n in C.LEG_JOINT_NAMES]])
check("站姿 Q_STAND 鏡射後不變（左右對稱）", torch.allclose(sym.mirror_actions(q0), q0), sym.mirror_actions(q0).tolist())
for H in (1, 5):
    p = torch.randn(7, 48 * H); c = torch.randn(7, 51)
    check(f"H={H} policy：mirror∘mirror = 恆等", torch.equal(sym.mirror_policy_obs(sym.mirror_policy_obs(p)), p))
check("critic：mirror∘mirror = 恆等", torch.equal(sym.mirror_critic_obs(sym.mirror_critic_obs(c)), c))

# 每一幀放不同的值，確認鏡射不會把時間順序弄亂
H = 5
frames = []
for t in range(H):
    f = {"base_ang_vel": [1 + t, 2 + t, 3 + t], "projected_gravity": [4 + t, 5 + t, 6 + t],
         "velocity_commands": [7 + t, 8 + t, 9 + t], "joint_pos": list(range(100 * t, 100 * t + 12)),
         "joint_vel": list(range(12)), "actions": list(range(12)), "gait_phase": [0.3, 0.4], "standing_mode": [1.0]}
    frames.append(f)
obs = torch.tensor([sum([sum([frames[t][k] for t in range(H)], []) for k, _ in sym.POLICY_TERMS], [])], dtype=torch.float)
m = sym.mirror_policy_obs(obs)[0]
ang = m[0:15].reshape(5, 3); grav = m[15:30].reshape(5, 3); cmd = m[30:45].reshape(5, 3); jp = m[45:105].reshape(5, 12)
ok = all(ang[t].tolist() == [-(1 + t), 2 + t, -(3 + t)] for t in range(5))
check("角速度 (ωx,ωy,ωz)→(−ωx,ωy,−ωz)，5 幀各自正確", ok, ang[1].tolist())
check("重力 y 變號", all(grav[t].tolist() == [4 + t, -(5 + t), 6 + t] for t in range(5)), grav[1].tolist())
check("指令 (v前後, v左右, ω) → (+, −, −)", all(cmd[t].tolist() == [7 + t, -(8 + t), -(9 + t)] for t in range(5)), cmd[1].tolist())
sg = sym.LEG_SIGN.tolist()
check("關節：每一幀都是自己那一幀的左右對調 × LEG_SIGN",
      all(jp[t].tolist() == [(100 * t + i) * sg[k] for k, i in enumerate(sym.LEG_SWAP)] for t in range(5)), jp[2].tolist())

print("== 鏡射：用剛體運動學驗證重力/角速度的規則 ==")
torch.manual_seed(0)
M = torch.diag(torch.tensor([1.0, -1.0, 1.0]))   # 對 kid 的矢狀面（法向量 = Y）鏡射
gw = torch.tensor([0.0, 0.0, -1.0])
maxerr_g = maxerr_w = 0.0
for _ in range(200):
    q = torch.nn.functional.normalize(torch.randn(1, 4), dim=1)
    R = ilmath.matrix_from_quat(q)[0]
    w_b = torch.randn(3)
    Rm = M @ R @ M                                   # 鏡射世界裡的機身姿態（仍是旋轉矩陣）
    g_b, g_bm = R.T @ gw, Rm.T @ gw
    dt = 1e-4                                        # 用數值微分算鏡射後的機身角速度
    S = torch.tensor([[0, -w_b[2], w_b[1]], [w_b[2], 0, -w_b[0]], [-w_b[1], w_b[0], 0]])
    R2 = R @ torch.matrix_exp(S * dt); Rm2 = M @ R2 @ M
    Sm = (Rm.T @ (Rm2 - Rm)) / dt
    w_bm = torch.tensor([Sm[2, 1], Sm[0, 2], Sm[1, 0]])
    ob = torch.cat([w_b, g_b, torch.zeros(42)]).unsqueeze(0)
    mo = sym.mirror_policy_obs(ob)[0]
    maxerr_g = max(maxerr_g, (mo[3:6] - g_bm).abs().max().item())
    maxerr_w = max(maxerr_w, (mo[0:3] - w_bm).abs().max().item())
check("200 個隨機姿態：重力規則 = 真實鏡射", maxerr_g < 1e-5, f"max err {maxerr_g:.1e}")
check("200 個隨機姿態：角速度規則 = 真實鏡射（數值微分）", maxerr_w < 1e-2, f"max err {maxerr_w:.1e}")

print("== compute_symmetric_states（rsl_rl 介面）==")
obs = TensorDict({"policy": torch.randn(8, 240), "critic": torch.randn(8, 51)}, batch_size=[8])
act = torch.randn(8, 12)
oa, aa = sym.compute_symmetric_states(None, obs, act)
check("batch 變 2 倍", oa.batch_size[0] == 16 and aa.shape == (16, 12), (oa.batch_size, tuple(aa.shape)))
check("前半 = 原始", torch.equal(oa["policy"][:8], obs["policy"]) and torch.equal(aa[:8], act))
check("後半 = 鏡射（policy/critic/action）", torch.equal(oa["policy"][8:], sym.mirror_policy_obs(obs["policy"]))
      and torch.equal(oa["critic"][8:], sym.mirror_critic_obs(obs["critic"])) and torch.equal(aa[8:], act[:, sym.LEG_SWAP] * sym.LEG_SIGN))
try:
    sym.mirror_policy_obs(torch.randn(2, 47)); check("維度不對要報錯", False)
except ValueError:
    check("維度不對要報錯", True)

print("== contract.py ==")
q = [C.Q_STAND[n] for n in C.LEG_JOINT_NAMES]
# 站高從 contract 讀（原本寫死 0.235，contract 改成 0.21 之後這項就一直失敗）
th = math.acos(C.STAND_HEIGHT_M / (C.LEG_L1_M + C.LEG_L2_M))
check(f"站姿：髖 pitch −θ、膝 +2θ、踝 −θ（θ = acos({C.STAND_HEIGHT_M * 100:g}/{(C.LEG_L1_M + C.LEG_L2_M) * 100:g})）",
      abs(q[2] + th) < 1e-12 and abs(q[3] - 2 * th) < 1e-12 and abs(q[4] + th) < 1e-12, [round(x, 4) for x in q[:6]])
check("站姿：左髖 roll −STANCE_ROLL、右髖 roll +STANCE_ROLL，踝 roll 跟同側髖相反",
      q[1] == -C.STANCE_ROLL and q[7] == C.STANCE_ROLL and q[5] == C.STANCE_ROLL and q[11] == -C.STANCE_ROLL)
check("步態週期是 POLICY_DT 的整數倍", abs(round(C.GAIT_PERIOD / C.POLICY_DT) * C.POLICY_DT - C.GAIT_PERIOD) < 1e-9,
      round(C.GAIT_PERIOD / C.POLICY_DT))
check("policy 單幀 48 維、critic 51 維",
      sum(d for _, d in C.POLICY_OBS_TERMS) == 48 and sum(d for _, d in C.CRITIC_OBS_TERMS) == 51)
check("站立相位 0.025 時兩腳都在支撐期", C.STAND_PHASE < C.STANCE_RATIO and (C.STAND_PHASE + C.GAIT_OFFSET) % 1 < C.STANCE_RATIO)
import yaml
from isaaclab.utils.math import quat_from_angle_axis
d = C.as_dict()
check("as_dict() 可以存成 YAML 再讀回來（完全相同）", yaml.safe_load(yaml.dump(d)) == d)

print("== env_cfg.py 的觀測宣告順序 = contract（用 AST 讀原始碼，不需要 Isaac Lab）==")
import ast
tree = ast.parse(open(f"{PKG}/env_cfg.py", encoding="utf-8").read())
obs_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ObservationsCfg")
for group, terms in (("PolicyCfg", C.POLICY_OBS_TERMS), ("CriticCfg", C.CRITIC_OBS_TERMS)):
    cls = next(n for n in obs_cls.body if isinstance(n, ast.ClassDef) and n.name == group)
    names = [t.targets[0].id for t in cls.body
             if isinstance(t, ast.Assign) and isinstance(t.value, ast.Call) and getattr(t.value.func, "id", "") == "ObsTerm"]
    check(f"{group} 的宣告順序 = contract", names == [n for n, _ in terms], names)

print("== tools/check_resume.py ==")
import io, contextlib, os, tempfile
cr = load("kidt_check_resume", f"{PKG}/tools/check_resume.py")


def make_run(contract_dict, with_tuple_tags=True):
    """在暫存資料夾造一個假的訓練 run（只有 params/env.yaml），kid_contract = contract_dict。"""
    run = tempfile.mkdtemp(prefix="2026-10-06_16-00-00_")
    os.makedirs(f"{run}/params")
    env = {"decimation": 4, "sim": {"dt": 0.005, "gravity": (0.0, 0.0, -9.81)}, "kid_contract": contract_dict}
    with open(f"{run}/params/env.yaml", "w") as f:
        yaml.dump(env, f)          # 用預設 Dumper → tuple 會變成 !!python/tuple，跟 Isaac Lab 一樣
    return run


def run_tool(path):
    """執行 check_resume.main()，回傳 (exit code, 印出來的文字)。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cr.main(["check_resume.py", path])
    return code, buf.getvalue()


run = make_run(C.as_dict())
check("env.yaml 裡真的有 !!python/tuple 標籤（測試條件成立）", "!!python/tuple" in open(f"{run}/params/env.yaml").read())
code, out = run_tool(run)
check("contract 相同 → exit 0", code == 0, out.splitlines()[0])
code, _ = run_tool(f"{run}/model_100.pt")
check("給 .pt 路徑也可以", code == 0)
bad = C.as_dict(); bad["GAIT_PERIOD"] = C.GAIT_PERIOD + 0.2
code, out = run_tool(make_run(bad))
check("步態週期不同 → exit 1 並指出 GAIT_PERIOD", code == 1 and "GAIT_PERIOD" in out, out.strip().splitlines()[1])
bad = C.as_dict(); bad["Q_STAND"] = [x + 0.01 for x in bad["Q_STAND"]]
code, out = run_tool(make_run(bad))
check("站姿不同 → exit 1 並指出 Q_STAND", code == 1 and "Q_STAND" in out)
bad = C.as_dict(); bad["Q_STAND"] = [x + 1e-8 for x in bad["Q_STAND"]]
code, _ = run_tool(make_run(bad))
check("浮點小誤差（1e−8）不算不同", code == 0)
bad = C.as_dict(); del bad["HISTORY_LENGTH"]
code, out = run_tool(make_run(bad))
check("少一項 → exit 1", code == 1 and "HISTORY_LENGTH" in out)
code, out = run_tool(make_run(None))
check("舊版程式訓練的（沒有 kid_contract）→ exit 1", code == 1, out.strip())

print("== hand_hold.py（時間表 + 力）==")
TORSO = 2                                            # 假機器人的 body：0 左腳、1 右腳、2 軀幹


class FakeComposer:
    """permanent_wrench_composer 的替身：記住最後一次 set 進來的東西。"""

    def __init__(self):
        self.calls = []

    def set_forces_and_torques(self, forces, torques, body_ids, is_global):
        self.calls.append(SimpleNamespace(forces=forces.clone(), torques=torques.clone(),
                                          body_ids=body_ids.tolist(), is_global=is_global))


def make_hold_env(n, cmd, yaw=0.0):
    """手的測試用假 env：軀幹在 (0, 0, 0.40)、兩腳在 z = 0.03，機身朝向 yaw。episode_length_buf 從 0 開始。"""
    q = yawq(yaw).repeat(n, 1)
    data = SimpleNamespace(
        body_pos_w=torch.tensor([[0.0, 0.05, 0.03], [0.0, -0.05, 0.03], [0.0, 0.0, 0.40]]).repeat(n, 1, 1),
        body_lin_vel_w=torch.zeros(n, 3, 3),
        body_ang_vel_w=torch.zeros(n, 3, 3),
        body_quat_w=q.unsqueeze(1).repeat(1, 3, 1),
        root_quat_w=q.clone(),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
    )
    robot = SimpleNamespace(data=data, permanent_wrench_composer=FakeComposer())
    env = SimpleNamespace(
        num_envs=n, device="cpu", step_dt=0.02, episode_length_buf=torch.zeros(n, dtype=torch.long),
        command_manager=SimpleNamespace(get_command=lambda name: env.cmd), scene={"robot": robot},
    )
    env.cmd = cmd.clone()
    return env, robot


ROW = dict(t=1.0, dir="front", push_N=10.0, push_s=0.5, hold_N=4.0, hold_s=1.0, drop=1.0, release_s=0.5)


def make_hand(env, schedule=None, **over):
    """建一隻手。預設時間表只有 ROW 一行（第 1 秒推）、min_stand_s = 0。"""
    params = dict(asset_cfg=SimpleNamespace(name="robot", body_ids=[TORSO]),
                  schedule=schedule if schedule is not None else [dict(ROW)],
                  force_scale=1.0, grace_s=1.0, min_stand_s=0.0)
    params.update(over)
    return hh.HandHold(SimpleNamespace(params=params), env), params


def step_hand(hand, env, params, k=1):
    """跑 k 個 policy step：跟 Isaac Lab 一樣先 episode_length_buf += 1，再呼叫 interval event。"""
    for _ in range(k):
        env.episode_length_buf += 1
        hand(env, None, **params)


def run(hand, env, P, k):
    """跑 k 步，記錄每一步的 (階段, 力的大小)。"""
    st, fs = [], []
    for _ in range(k):
        step_hand(hand, env, P)
        st.append(int(hand.stage[0])); fs.append(float(env._kid_hold.force_w[0].norm()))
    return st, fs


stand = torch.zeros(1, 3)
env, robot = make_hold_env(1, walk)
hand, P = make_hand(env)
check("建好之後 env._kid_hold 存在、一開始沒在推", hasattr(env, hh.ATTR) and not bool(env._kid_hold.active.any()))
step_hand(hand, env, P, 100)
check("走路指令時永遠不推（100 步）", int(hand.stage[0]) == hh.IDLE and float(robot.permanent_wrench_composer.calls[-1].forces.abs().sum()) == 0.0)

# 時間軸：第 1 秒（第 50 步）開始推 → 推 0.5 s（25 步）力從 0 線性加到 10 N → 扶 1 s（50 步）4 N → 直接放手
env, robot = make_hold_env(1, stand)
hand, P = make_hand(env)
st, fs = run(hand, env, P, 200)
i0 = st.index(hh.PUSH)
i1 = st.index(hh.HOLD)
i2 = i1 + st[i1:].index(hh.IDLE)
check("第 1 秒（第 50 步 = index 49）開始推", i0 == 49, i0)
check("推 0.5 s = 25 步後進入扶", i1 - i0 == 25, i1 - i0)
check("推的時候力從 0 線性加到 push_N（每步 +10 × 0.02/0.5 = 0.4 N）",
      abs(fs[i0]) < 1e-6 and abs(fs[i0 + 1] - 0.4) < 1e-4 and abs(fs[i0 + 24] - 9.6) < 1e-3, [round(x, 2) for x in fs[i0:i0 + 3]] + [round(fs[i0 + 24], 2)])
check("扶的時候力 = hold_N（4 N），扶 1 s = 50 步", all(abs(x - 4.0) < 1e-5 for x in fs[i1:i2]) and i2 - i1 == 50, (fs[i1], i2 - i1))
check("直接放手：放手那一步力 = 0", fs[i2] == 0.0)
check("時間表只有一行 → 之後不再推", hh.PUSH not in st[i2:])
env, robot = make_hold_env(1, stand)
hand, P = make_hand(env)
recs = []
for _ in range(200):
    step_hand(hand, env, P); recs.append(bool(env._kid_hold.recovering[0]))
check("放手後 grace 1 s（50 步 recovering）", sum(recs) == 50, sum(recs))

# 方向 + 世界 → 軀幹座標
env, robot = make_hold_env(1, stand, yaw=math.pi / 2)        # 機器人面向世界 +Y
hand, P = make_hand(env)
step_hand(hand, env, P, 50 + 10)
fw = env._kid_hold.force_w[0]
check("front：面向 +Y 的機器人被往世界 +Y 推", fw[1] > 0 and abs(float(fw[0])) < 1e-5, fw.tolist())
call = robot.permanent_wrench_composer.calls[-1]
fb = call.forces[0, 0]
check("丟給 Isaac Lab 的是軀幹座標（世界 +Y = 機身 +X）、is_global=False、只推軀幹",
      abs(float(fb[0]) - float(fw[1])) < 1e-4 and abs(float(fb[1])) < 1e-5 and call.is_global is False and call.body_ids == [TORSO],
      fb.tolist())
for name, want in (("back", (-1.0, 0.0)), ("left", (0.0, 1.0)), ("right", (0.0, -1.0)), (45.0, (math.sqrt(0.5), math.sqrt(0.5)))):
    env, robot = make_hold_env(1, stand)
    hand, P = make_hand(env, schedule=[dict(ROW, dir=name)])
    step_hand(hand, env, P, 50)
    check(f"dir={name!r}：方向 {want}（面向 +X）", torch.allclose(hand.dir_w[0], torch.tensor(want), atol=1e-5), hand.dir_w[0].tolist())

# 慢慢收手：drop = 0 → 扶完之後 0.5 s（25 步）力從 4 N 線性降到 0
env, robot = make_hold_env(1, stand)
hand, P = make_hand(env, schedule=[dict(ROW, drop=0.0)])
st, fs = run(hand, env, P, 200)
i3 = st.index(hh.RELEASE)
out = fs[i3:i3 + 26]
check("慢慢收手：RELEASE 25 步、力從 4 N 一路降、回到 IDLE 時 = 0",
      st[i3:i3 + 25].count(hh.RELEASE) == 25 and st[i3 + 25] == hh.IDLE and abs(out[0] - 4.0) < 1e-5
      and all(a >= b - 1e-6 for a, b in zip(out, out[1:])) and out[-1] == 0.0, [round(x, 2) for x in out[::5]])

# 多行：第二行要等第一行放手 + grace 結束；push_N 範圍要在範圍內
sched = [dict(ROW), dict(ROW, t=2.0)]                       # 第 2 秒時第一行還在扶 → 要等
env, robot = make_hold_env(1, stand)
hand, P = make_hand(env, schedule=sched)
st, fs = run(hand, env, P, 400)
starts = [i for i in range(1, len(st)) if st[i] == hh.PUSH and st[i - 1] == hh.IDLE] + ([0] if st[0] == hh.PUSH else [])
first_idle = 49 + 25 + 50                                   # 第一行放手的那一步（index）
check("第二行（t = 2 s）要等第一行放手 + grace 1 s 才推", starts == [49, first_idle + 50], starts)

# 時間到了但不是站立模式：等；等到下一行的時間也到了 → 跳過這一行
sched = [dict(ROW), dict(ROW, t=3.0, push_N=20.0)]
env, robot = make_hold_env(1, walk)
hand, P = make_hand(env, schedule=sched)
step_hand(hand, env, P, 120)                                # 走到 2.4 s：第一行（1 s）到了但在走路 → 等
waited = int(hand.row[0]) == 0
step_hand(hand, env, P, 30)                                 # 走到 3.0 s：第二行也到了 → 第一行跳過
skipped = int(hand.row[0]) == 1
env.cmd = stand.clone()
step_hand(hand, env, P, 1)
check("不是站立模式：先等；下一行時間也到了 → 跳過，改推下一行（push_N = 20）",
      waited and skipped and int(hand.stage[0]) == hh.PUSH and abs(float(hand.push_N[0]) - 20.0) < 1e-6,
      (waited, skipped, int(hand.stage[0]), float(hand.push_N[0])))

# 推到一半變成走路 → 直接放手
env, robot = make_hold_env(1, stand)
hand, P = make_hand(env)
step_hand(hand, env, P, 80)
was = int(hand.stage[0])
env.cmd = walk.clone()
step_hand(hand, env, P, 1)
check("推到一半變成走路指令 → 馬上放手、力 = 0", was == hh.HOLD and int(hand.stage[0]) == hh.IDLE
      and float(env._kid_hold.force_w.abs().sum()) == 0.0, (was, int(hand.stage[0])))

# min_stand_s：剛停下來不推
env, robot = make_hold_env(1, walk)
hand, P = make_hand(env, min_stand_s=1.0)
step_hand(hand, env, P, 60)
env.cmd = stand.clone()
step_hand(hand, env, P, 49)
a = int(hand.stage[0]) == hh.IDLE
step_hand(hand, env, P, 1)
check("min_stand_s = 1：站 49 步還不推、第 50 步開始推", a and int(hand.stage[0]) == hh.PUSH)

# 範圍：每台各抽一個；force_scale 和 scale_per_env 乘上去
env, robot = make_hold_env(2000, stand)
hand, P = make_hand(env, schedule=[dict(ROW, t=(1.0, 2.0), push_N=(5.0, 15.0), hold_N=(2.0, 6.0), dir="any")])
ts = hand.start_t[:, 0]
check("t 範圍 (1, 2)：每台的開始時間在範圍內、有散開", bool(((ts >= 1.0) & (ts <= 2.0)).all()) and float(ts.std()) > 0.2,
      (round(float(ts.min()), 3), round(float(ts.max()), 3)))
step_hand(hand, env, P, 100)
pn, hn = hand.push_N, hand.hold_N
check("push_N 範圍 (5, 15)、hold_N 範圍 (2, 6)：抽到的值都在範圍內",
      bool(((pn >= 5) & (pn <= 15)).all()) and bool(((hn >= 2) & (hn <= 6)).all()) and float(pn.std()) > 2.0)
ang = torch.atan2(hand.dir_w[:, 1], hand.dir_w[:, 0])
quad = torch.histc(ang, bins=4, min=-math.pi, max=math.pi)
check("dir='any'：360° 隨機，四個象限各約 1/4", bool((quad > 400).all()), quad.tolist())
env, robot = make_hold_env(3, stand)
hand, P = make_hand(env, force_scale=2.0)
hand.scale_per_env = torch.tensor([0.5, 1.0, 1.5])
hand.dir_deg_per_env = torch.tensor([0.0, 180.0, 90.0])
step_hand(hand, env, P, 50)
check("force_scale × scale_per_env：push_N = 10 × 2 × [0.5, 1, 1.5]",
      torch.allclose(hand.push_N, torch.tensor([10.0, 20.0, 30.0])), hand.push_N.tolist())
check("dir_deg_per_env 蓋掉時間表的 dir（前、後、左）",
      torch.allclose(hand.dir_w, torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]), atol=1e-5), hand.dir_w.tolist())

# reset：狀態清掉、時間表從頭、重抽開始時間
env, robot = make_hold_env(1, stand)
hand, P = make_hand(env)
step_hand(hand, env, P, 80)
hand.reset(torch.tensor([0]))
check("reset 之後不在推、沒有 grace、時間表從第 0 行開始", int(hand.stage[0]) == hh.IDLE and int(hand.row[0]) == 0
      and not bool(env._kid_hold.active[0]) and not bool(env._kid_hold.recovering[0]) and float(hand.force_w.abs().sum()) == 0.0)

# rsl_rl 收資料時 env.step 在 torch.inference_mode 裡跑 → 之後在外面 reset 不能出錯
env, robot = make_hold_env(2, stand)
hand, P = make_hand(env)
with torch.inference_mode():
    step_hand(hand, env, P, 60)
try:
    hand.reset(torch.tensor([0]))
    step_hand(hand, env, P, 1)
    check("inference_mode 裡跑過之後，在外面 reset / step 不會出錯", True)
except RuntimeError as e:
    check("inference_mode 裡跑過之後，在外面 reset / step 不會出錯", False, str(e)[:90])

# 時間表打錯要報錯
for bad, why in (([], "空的"), ([dict(ROW, foo=1)], "不認得的欄位"), ([{"t": 1.0, "push_N": 5.0}], "少了 hold_N"),
                 ([dict(ROW, push_N=(10.0, 5.0))], "最小 > 最大"), ([dict(ROW, drop=2.0)], "drop > 1"),
                 ([dict(ROW, dir="up")], "不認得的方向")):
    try:
        hh.parse_schedule(bad); check(f"時間表{why}要報錯", False)
    except ValueError:
        check(f"時間表{why}要報錯", True)
try:
    make_hand(make_hold_env(1, stand)[0], asset_cfg=SimpleNamespace(name="robot", body_ids=[0, 2]))
    check("asset_cfg 選到兩個 body 要報錯", False)
except ValueError:
    check("asset_cfg 選到兩個 body 要報錯", True)

print("== hold_deg（扶在某個角度）：簡化物理模型的閉迴路測試 ==")
# 1 自由度模型：整台機器人 = 一根繞腳底轉的棍子，θ = 往推的方向斜幾度（rad）。用真的 HandHold 算力。
#   I·θ'' = 手的力 × h  +  m·g·l·sin θ（重力往倒的方向）−  腳的支撐力矩  −  c·θ'
#   腳的支撐力矩 = 腳踝彈簧 k_a·θ，但最多 m·g·lever（超過 = 腳跟離地，之後只剩重力 → 不穩定，要靠手撐）
#   物理 dt 0.0025、手每 0.02 s 才更新一次力（跟訓練一樣：event 每個 policy step 一次）
# ⚠️ 只是簡化模型（腳踝 K、腳尖力臂、重心高度都是估計），用來檢查控制器本身穩不穩，不代表實機。


def pendulum_run(target_deg, m=5.5, l=0.30, h=0.40, k_a=105.2, c=6.7, lever=0.06, i_scale=1.0, seconds=6.0,
                 hold_s=4.0, drop=1.0, max_N=30.0):
    g = 9.81
    inertia = (m * l * l + 0.1) * i_scale
    env, robot = make_hold_env(1, stand)
    hand, P = make_hand(env, schedule=[dict(t=1.0, dir="front", hold_deg=target_deg, max_N=max_N, push_s=0.5,
                                            hold_s=hold_s, drop=drop, release_s=0.5)])
    robot.data.body_ang_vel_w = torch.zeros(1, 3, 3)
    th, om = 0.0, 0.0
    log = []
    for k in range(int(seconds / 0.02)):
        # 軀幹姿態 = 繞世界 +Y 轉 θ（往 +X = 前方倒）
        q = quat_from_angle_axis(torch.tensor([th]), torch.tensor([[0.0, 1.0, 0.0]]))[0]
        robot.data.body_quat_w[0, TORSO] = q
        robot.data.body_ang_vel_w[0, TORSO] = torch.tensor([0.0, om, 0.0])
        step_hand(hand, env, P)
        f = float(env._kid_hold.force_w[0, 0])                     # 往 +X 的力
        for _ in range(8):
            support = max(-m * g * lever, min(m * g * lever, k_a * th))
            acc = (f * h + m * g * l * math.sin(th) - support - c * om) / inertia
            om += acc * 0.0025
            th += om * 0.0025
        log.append((k * 0.02, math.degrees(th), f, int(hand.stage[0]), float(hand.tilt_deg[0])))
    return log


def summarize(log, target):
    hold = [r for r in log if r[3] == hh.HOLD]
    end_err = abs(hold[-1][1] - target) if hold else 99.0
    peak = max(r[1] for r in log)
    fmax = max(r[2] for r in log)
    return end_err, peak, fmax


ok_all, rows = True, []
for tgt in (2.0, 4.0, 6.0, 8.0):
    log = pendulum_run(tgt)
    err, peak, fmax = summarize(log, tgt)
    meas = [r for r in log if r[3] == hh.HOLD][-1]
    rows.append(f"目標 {tgt:g}° → 扶到最後 {meas[1]:.2f}°（手量到 {meas[4]:.2f}°）、最大 {peak:.2f}°、手最大 {fmax:.1f} N")
    ok_all &= err < 0.2 and peak < tgt + 1.0 and abs(meas[1] - meas[4]) < 0.05
check("標準參數：2/4/6/8° 都停在目標 ±0.2°、推過頭 < 1°、手量的角度 = 實際角度", ok_all, "\n      " + "\n      ".join(rows))

# 參數抖動：重心高、腳尖力臂、腳踝剛性、慣量、質量各自變化
worst = (0.0, "")
fails_var = []
for name, kw in (("重心高 0.25", dict(l=0.25)), ("重心高 0.35", dict(l=0.35)), ("腳尖力臂 0.04", dict(lever=0.04)),
                 ("腳尖力臂 0.08", dict(lever=0.08)), ("腳踝 ×0.5", dict(k_a=52.6)), ("腳踝 ×1.5", dict(k_a=157.8)),
                 ("慣量 ×0.5", dict(i_scale=0.5)), ("慣量 ×2", dict(i_scale=2.0)), ("質量 ×0.8", dict(m=4.4)),
                 ("質量 ×1.2", dict(m=6.6))):
    for tgt in (2.0, 6.0, 8.0):
        if kw.get("lever") == 0.04 and tgt == 8.0:     # 8° 超過這個模型的臨界角 asin(0.04/0.30) = 7.7°：物理上撐不住，下面另外測
            continue
        err, peak, fmax = summarize(pendulum_run(tgt, **kw), tgt)
        if err > worst[0]:
            worst = (err, f"{name}、目標 {tgt:g}°：誤差 {err:.2f}°、最大 {peak:.2f}°")
        if not (err < 0.3 and peak < tgt + 1.5):
            fails_var.append(f"{name} 目標 {tgt:g}°：誤差 {err:.2f}°、最大 {peak:.2f}°、手最大 {fmax:.1f} N")
check("參數 ±20~50%（10 種 × 3 個目標）：都停在目標 ±0.3°、推過頭 < 1.5°", not fails_var,
      ("最差：" + worst[1]) if not fails_var else "; ".join(fails_var))

# 目標超過臨界角：手只能推不能拉 → 倒（物理上撐不住，不是控制器的問題）—— 確認程式不會因此出錯、力不超過上限
log = pendulum_run(8.0, lever=0.04)
check("目標 8° 超過臨界角 7.7°（腳尖力臂 0.04）：會倒，手的力不超過 max_N", max(r[1] for r in log) > 20.0
      and max(r[2] for r in log) <= 30.0 + 1e-5, f"最大 {max(r[1] for r in log):.0f}°、手最大 {max(r[2] for r in log):.1f} N")

# 放手：直接放手後力 = 0；慢慢收手時目標角度降回 0，力跟著降
log = pendulum_run(6.0, drop=1.0, seconds=7.0)
after = [r for r in log if r[0] > 1.0 + 0.5 + 4.0 + 0.04]
check("直接放手之後手的力 = 0", all(r[2] == 0.0 for r in after) and len(after) > 0)
log = pendulum_run(6.0, drop=0.0, seconds=7.0)
rel = [r for r in log if r[3] == hh.RELEASE]
check("慢慢收手：0.5 s 內角度跟著目標降、最後 < 2°", len(rel) >= 24 and rel[-1][1] < 2.0,
      f"收手開始 {rel[0][1]:.2f}°、結束 {rel[-1][1]:.2f}°")
# max_N 太小：推不到目標也不會超過上限
log = pendulum_run(6.0, max_N=2.0)
check("max_N = 2 N：手的力不超過 2 N（推不到目標就停在推得到的地方）", max(r[2] for r in log) <= 2.0 + 1e-5,
      f"最大 {max(r[2] for r in log):.2f} N、最後 {[r for r in log if r[3] == hh.HOLD][-1][1]:.2f}°")
# hold_deg 的行不受 force_scale 影響（force_scale 只乘 max_N 上限）、hold_N 的行照舊
env, robot = make_hold_env(1, stand)
hand, P = make_hand(env, schedule=[dict(t=1.0, dir="front", hold_deg=5.0, push_s=0.5, hold_s=1.0)], force_scale=2.0)
robot.data.body_ang_vel_w = torch.zeros(1, 3, 3)
step_hand(hand, env, P, 50)
check("hold_deg 的行：目標角度不被 force_scale 改、max_N 預設 30 × force_scale", abs(float(hand.hold_deg[0]) - 5.0) < 1e-6
      and abs(float(hand.max_N[0]) - 60.0) < 1e-5 and bool(hand.use_deg[0]), (float(hand.hold_deg[0]), float(hand.max_N[0])))
env, robot = make_hold_env(3, stand)
hand, P = make_hand(env, schedule=[dict(t=1.0, dir="front", hold_deg=5.0, push_s=0.5, hold_s=1.0)])
robot.data.body_ang_vel_w = torch.zeros(3, 3, 3)
hand.hold_deg_per_env = torch.tensor([4.0, 6.0, 8.0])
step_hand(hand, env, P, 50)
check("hold_deg_per_env：每台不同的目標角度（預覽找臨界角用）", torch.allclose(hand.hold_deg, torch.tensor([4.0, 6.0, 8.0])),
      hand.hold_deg.tolist())
for bad, why in (([dict(t=1.0, hold_deg=5.0, hold_N=3.0)], "hold_deg 和 hold_N 同時寫"),
                 ([dict(t=1.0, hold_deg=5.0, push_N=3.0)], "hold_deg 還寫 push_N"),
                 ([dict(t=1.0, push_N=5.0, hold_N=3.0, max_N=10.0)], "固定力還寫 max_N"),
                 ([dict(t=1.0, hold_deg=35.0)], "hold_deg ≥ 30°")):
    try:
        hh.parse_schedule(bad); check(f"時間表{why}要報錯", False)
    except ValueError:
        check(f"時間表{why}要報錯", True)

print("== 被扶著時哪些懲罰暫停（gait_clock / posture）==")
# 3 台：0 = 沒事、1 = 正在被扶、2 = 剛放手 grace 內
env, robot = make_hold_env(3, stand)
env._kid_hold = SimpleNamespace(active=torch.tensor([False, True, False]), recovering=torch.tensor([False, False, True]),
                                force_w=torch.zeros(3, 3))
on = gc._stand_penalty_on(env, gc.STAND_VEL_THRESH, gc.STAND_ANG_THRESH)
check("站立懲罰（stand_still 等）：沒事 = 算、被扶著 = 照算（維持站姿）、剛放手 = 暫停", on.tolist() == [1.0, 1.0, 0.0], on.tolist())
env.scene = make_env(stand.repeat(3, 1), [0, 0, 0], contact=torch.tensor([[True, False]] * 3)).scene
air = gc.stand_feet_air(env, FEETC)
check("stand_feet_air（一隻腳離地）：只有「沒事」那台扣", air.tolist() == [1.0, 0.0, 0.0], air.tolist())
check("posture_free：被扶著或剛放手 = True", gc.posture_free(env).tolist() == [False, True, True])
env, robot = make_hold_env(3, stand)
env._kid_hold = SimpleNamespace(active=torch.tensor([False, True, False]), recovering=torch.tensor([False, False, True]),
                                force_w=torch.zeros(3, 3))
back10 = math.radians(10)
# 後仰 θ：前方軸往上翹 → 重力在前方軸的分量 = −sin θ（posture.py 的 docstring）
robot.data.projected_gravity_b = torch.tensor([[-math.sin(back10), 0.0, -math.cos(back10)]]).repeat(3, 1)
bp = posture.base_pitch_backward_l2(env, max_back=-0.03, asset_cfg=SimpleNamespace(name="robot"))
check("base_pitch_backward：後仰 10° 只有「沒事」那台扣", bp[0] > 0.0 and bp[1] == 0.0 and bp[2] == 0.0, bp.tolist())
fo = posture.flat_orientation_l2(env, asset_cfg=SimpleNamespace(name="robot"))
check("flat_orientation_l2 = sin²(10°)（沒事那台）、其他 0", abs(float(fo[0]) - math.sin(back10) ** 2) < 1e-6
      and fo[1] == 0.0 and fo[2] == 0.0, fo.tolist())
del env._kid_hold
check("沒開手（沒有 _kid_hold）→ 全部照舊", gc.posture_free(env).tolist() == [False] * 3
      and gc._stand_penalty_on(env, gc.STAND_VEL_THRESH, gc.STAND_ANG_THRESH).tolist() == [1.0] * 3)

print("== 被推之後的 grace（gait_clock.push_grace，2026-11-02）==")
foot = load("kidt.mdp.foot_orientation", f"{PKG}/mdp/foot_orientation.py")
# 7 台，全部前進 0.3 m/s、兩隻腳都離地、髖 roll / 腳掌 / 機身都歪一點 → 每一項都有「非 0、非滿分」的值，比較才有意義
#   0 = 沒事、1 = 剛被推（grace 內）、2 = 被推過但 grace 已過、3 = 上一個 episode 被推（reset 後不算）
#   4 = 正在被手扶、5 = 手剛放開（grace 內）、6 = 正在被手扶 + 剛被推
N7 = 7
GS = 0.2                                               # = env_cfg 的 KID_GRACE_SCALE 預設值
steps7 = [110, 110, 110, 10, 110, 110, 110]            # 110 % 30 = 20 → 左腳該擺動；10 → 右腳該擺動
jp7 = torch.zeros(N7, 12); jp7[:, 1] = 0.2; jp7[:, 7] = -0.15
env = make_env(walk.repeat(N7, 1), steps7, contact=torch.zeros(N7, 2, dtype=torch.bool), jp=jp7)
env.device = "cpu"
robot7 = env.scene["robot"]
FEETQ = SimpleNamespace(name="robot", body_ids=[0, 1])
ROBOT = SimpleNamespace(name="robot")
HIPR = SimpleNamespace(name="robot", joint_ids=[1, 7])
robot7.data.body_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(N7, 2, 1)     # 建 term 時腳掌水平（__init__ 會檢查）
roll_t = foot.FeetRollL2(SimpleNamespace(params={"asset_cfg": FEETQ}), env)
pitch_t = foot.FootPitchReference(SimpleNamespace(params={"asset_cfg": FEETQ}), env)
rl = torch.linspace(-0.1, 0.1, N7 * 2); pt = torch.linspace(0.12, -0.05, N7 * 2)
robot7.data.body_quat_w = ilmath.quat_from_euler_xyz(rl, pt, torch.zeros(N7 * 2)).view(N7, 2, 4)
back10 = math.radians(10)
robot7.data.projected_gravity_b = torch.tensor([[-math.sin(back10), 0.05, -math.cos(back10)]]).repeat(N7, 1)
env.common_step_counter = 1000
env._kid_push = SimpleNamespace(step=torch.tensor([-10**9, 995, 940, 980, -10**9, -10**9, 995]), grace_steps=50)
F_, T_ = False, True
env._kid_hold = SimpleNamespace(active=torch.tensor([F_, F_, F_, F_, T_, F_, T_]),
                                recovering=torch.tensor([F_, F_, F_, F_, F_, T_, F_]), force_w=torch.zeros(N7, 3))
pg = gc.push_grace(env)
check("push_grace：剛被推 / 手剛放開 = True；grace 已過、上一個 episode 被推、只是被扶著 = False",
      pg.tolist() == [F_, T_, F_, F_, F_, T_, T_], pg.tolist())

# 「改之前」的值：照 2026-11-02 以前的程式逐行寫出來（沒有 push_grace，只有 posture_free）
pf = gc.posture_free(env)
keep = (~pf).float()
ph = gc.leg_phase(env)
inc = gc._in_contact(env, FEETC)
z = robot7.data.body_pos_w[:, [0, 1], 2]
pitch7, _ = pitch_t._tilt(robot7, FEETQ)
_, roll7 = roll_t._tilt(robot7, FEETQ)
dev7 = (robot7.data.joint_pos[:, [1, 7]] - robot7.data.default_joint_pos[:, [1, 7]])
g7 = robot7.data.projected_gravity_b
raw = {   # 姿態三項 + 髖 roll 乘遮罩之前的值
    "feet_roll": torch.square(roll7).sum(dim=1),
    "flat_orientation_l2": torch.sum(torch.square(g7[:, :2]), dim=1),
    "base_pitch_backward": torch.square((torch.asin((-g7[:, 0]).clamp(-1.0, 1.0)) + 0.03).clamp(min=0.0)),
    "joint_deviation_hip_roll": torch.sum(torch.abs(dev7), dim=1),
}
r_pitch = torch.exp(-torch.square(pitch7 - pitch_t.reference(env, 0.3)) / 0.1**2).sum(dim=1)
old = {
    "gait_contact": (~(inc ^ (ph < gc.STANCE_RATIO))).float().sum(dim=1),
    "gait_swing_height": (torch.square(z - z.flip(dims=[1]) - gc.swing_height_reference(ph, 0.03))
                          * (ph >= gc.STANCE_RATIO).float()).sum(dim=1),
    "swing_hip_roll": (dev7.abs() * (~inc).float()).sum(dim=1) * (walk[:, 1].abs() < 0.05).float(),
    "foot_pitch_ref": torch.where(pf, torch.full_like(r_pitch, 2.0), r_pitch),
    "feet_roll": raw["feet_roll"] * keep,
    "flat_orientation_l2": raw["flat_orientation_l2"] * keep,
    "base_pitch_backward": raw["base_pitch_backward"] * keep,
    "joint_deviation_hip_roll": raw["joint_deviation_hip_roll"],
}


def new_terms(e, gs=GS):
    """改之後的 8 項（參數跟 env_cfg.RewardsCfg 一樣）。"""
    return {
        "gait_contact": gc.feet_contact_schedule(e, FEETC),
        "gait_swing_height": gc.feet_swing_height_curve_rel(e, FEETC, FEET, target_height=0.03),
        "swing_hip_roll": gc.swing_joint_deviation(e, FEETC, HIPR),
        "foot_pitch_ref": pitch_t(e, FEETQ, sigma=0.1, full_speed=0.3),
        "feet_roll": roll_t(e, FEETQ, grace_scale=gs),
        "flat_orientation_l2": posture.flat_orientation_l2(e, asset_cfg=ROBOT, grace_scale=gs),
        "base_pitch_backward": posture.base_pitch_backward_l2(e, max_back=-0.03, asset_cfg=ROBOT, grace_scale=gs),
        "joint_deviation_hip_roll": gc.joint_deviation_l1_grace(e, HIPR, grace_scale=gs),
    }


new = new_terms(env)
quiet = [0, 2, 3, 4]                                   # 沒在 grace 內的
for k in old:
    check(f"沒被推（第 0/2/3/4 台）：{k} 跟改之前完全相等", torch.equal(new[k][quiet], old[k][quiet]),
          f"新 {new[k][quiet].tolist()} / 舊 {old[k][quiet].tolist()}")
check("（前提）第 1 台改之前的值不是滿分 / 0，下面的比較才有意義",
      old["gait_contact"][1] < 2 and old["gait_swing_height"][1] > 0 and old["swing_hip_roll"][1] > 0
      and old["foot_pitch_ref"][1] < 2 and all(raw[k][1] > 0 for k in raw), {k: round(float(v[1]), 5) for k, v in old.items()})
full_or_zero = {"gait_contact": 2.0, "gait_swing_height": 0.0, "swing_hip_roll": 0.0, "foot_pitch_ref": 2.0}
for k, want in full_or_zero.items():
    check(f"剛被推（第 1 台）：{k} = {want:g}", float(new[k][1]) == want, float(new[k][1]))
for k in raw:
    check(f"剛被推（第 1 台）：{k} = 改之前 × {GS:g}", torch.allclose(new[k][1], old[k][1] * GS, rtol=1e-6, atol=0.0),
          f"{float(new[k][1]):.6g} / {float(old[k][1]):.6g}")
for k in ("feet_roll", "flat_orientation_l2", "base_pitch_backward"):
    check(f"被手扶著 / 剛放手 / 扶著 + 剛被推（第 4/5/6 台）：{k} 還是 0", new[k][[4, 5, 6]].tolist() == [0.0] * 3,
          new[k][[4, 5, 6]].tolist())
check("手剛放開（第 5 台，也在 push_grace 裡）：步態三項 + foot_pitch_ref 放寬、髖 roll × grace_scale",
      [float(new[k][5]) for k in full_or_zero] == list(full_or_zero.values())
      and torch.allclose(new["joint_deviation_hip_roll"][5], raw["joint_deviation_hip_roll"][5] * GS, rtol=1e-6, atol=0.0))
check("只是被扶著（第 4 台）：髖 roll 照罰（跟以前一樣）",
      torch.equal(new["joint_deviation_hip_roll"][4], raw["joint_deviation_hip_roll"][4]))
new1 = new_terms(env, gs=1.0)
check("grace_scale = 1 → 姿態三項 + 髖 roll 每一台都跟改之前一樣",
      all(torch.equal(new1[k], old[k]) for k in raw))
del env._kid_push, env._kid_hold
new0 = new_terms(env)
old0 = {**old, "foot_pitch_ref": r_pitch, **raw}       # 沒開手 → 改之前也沒有任何遮罩
check("沒開推力、沒開手（沒有 _kid_push / _kid_hold）→ 8 項每一台都跟改之前一樣",
      all(torch.equal(new0[k], old0[k]) for k in old0))

# env_cfg.py：4 項有把 GRACE_SCALE 傳進去、髖 roll 換成包裝函式、KID_GRACE_SCALE 預設 0.2（用 AST 讀原始碼）
_src = open(f"{PKG}/env_cfg.py", encoding="utf-8").read()
_tree = ast.parse(_src)
_rew = next(n for n in _tree.body if isinstance(n, ast.ClassDef) and n.name == "RewardsCfg")
_terms = {n.targets[0].id: n.value for n in _rew.body if isinstance(n, ast.Assign)}


def _param(term, key):
    """RewTerm(..., params={...}) 裡某個 key 的 AST 節點（沒有 = None）。"""
    for kw in _terms[term].keywords:
        if kw.arg == "params" and isinstance(kw.value, ast.Dict):
            for k_, v_ in zip(kw.value.keys, kw.value.values):
                if isinstance(k_, ast.Constant) and k_.value == key:
                    return v_
    return None


_gs_ok = [t for t in ("flat_orientation_l2", "base_pitch_backward", "feet_roll", "joint_deviation_hip_roll")
          if isinstance(_param(t, "grace_scale"), ast.Name) and _param(t, "grace_scale").id == "GRACE_SCALE"]
check("env_cfg：flat_orientation_l2 / base_pitch_backward / feet_roll / joint_deviation_hip_roll 都傳 grace_scale=GRACE_SCALE",
      len(_gs_ok) == 4, _gs_ok)
_func = next(kw.value for kw in _terms["joint_deviation_hip_roll"].keywords if kw.arg == "func")
check("env_cfg：joint_deviation_hip_roll 用 clock.joint_deviation_l1_grace", ast.unparse(_func) == "clock.joint_deviation_l1_grace",
      ast.unparse(_func))
_gs_assign = next(n.value for n in _tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "GRACE_SCALE")
check("env_cfg：GRACE_SCALE = _env_pos(\"KID_GRACE_SCALE\", 0.2)", ast.unparse(_gs_assign) == "_env_pos('KID_GRACE_SCALE', 0.2)",
      ast.unparse(_gs_assign))

print("== tools/hold_metrics.py（preview_hold 的量測）==")
hm = load("kidt_hold_metrics", f"{PKG}/tools/hold_metrics.py")
import itertools
from isaaclab.utils.math import quat_apply as _qa, quat_mul as _qm
# 假腳掌外框：前後 −4 ~ +8 cm（腳尖在 +X）、左右 ±3.5 cm、上下 −3 ~ 0 cm（腳底在 link 下方 3 cm）
box = torch.tensor(list(itertools.product((-0.04, 0.08), (-0.035, 0.035), (-0.03, 0.0))), dtype=torch.float32)
corners = torch.stack([box, box])                                             # (2, 8, 3) [左, 右]
q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
p0 = torch.tensor([[0.0, 0.05, 0.03], [0.0, -0.05, 0.03]])                    # 腳底剛好貼地（z = 0）
sole = hm.sole_corner_ids(corners, q_id, p0)
check("腳底 4 個角 = 外框 z 最低的 4 個", bool((box[sole[0], 2] == -0.03).all()) and bool((box[sole[1], 2] == -0.03).all()))
lab = hm.corner_labels(corners, sole, q_id, p0, torch.tensor([1.0, 0, 0, 0]), torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0]))
want_l = ["尖外" if (box[i, 0] > 0.02) and (box[i, 1] > 0) else "尖內" if box[i, 0] > 0.02 else "跟外" if box[i, 1] > 0 else "跟內"
          for i in sole[0].tolist()]
want_r = ["尖外" if (box[i, 0] > 0.02) and (box[i, 1] < 0) else "尖內" if box[i, 0] > 0.02 else "跟外" if box[i, 1] < 0 else "跟內"
          for i in sole[1].tolist()]
check("角的名字：左腳外 = +Y、右腳外 = −Y、尖 = 前方", lab == [want_l, want_r], lab)
h0 = hm.corner_heights(corners, sole, q_id.unsqueeze(0), p0.unsqueeze(0))
check("站著時 4 個角高度 = 0", torch.allclose(h0, torch.zeros(1, 2, 4), atol=1e-6), h0.tolist())
# 兩隻腳一起繞「腳尖那條邊」（x = 0.08、z = 0）轉 θ，腳跟抬起 → 跟的高度 = 腳長 0.12 × sin θ
th = math.radians(5.0)
qy = quat_from_angle_axis(torch.tensor([th]), torch.tensor([[0.0, 1.0, 0.0]]))[0]
pivot = torch.tensor([0.08, 0.0, 0.0])
p_rot = torch.stack([pivot + _qa(qy.unsqueeze(0), (p0[f] - pivot).unsqueeze(0))[0] for f in range(2)])
h = hm.corner_heights(corners, sole, qy.repeat(2, 1).unsqueeze(0), p_rot.unsqueeze(0))[0]
heel = [i for i, nme in enumerate(lab[0]) if nme.startswith("跟")]
toe = [i for i, nme in enumerate(lab[0]) if nme.startswith("尖")]
check("繞腳尖轉 5°：腳跟抬 12 cm × sin5° = 10.5 mm、腳尖 0",
      torch.allclose(h[:, heel], torch.full((2, 2), 0.12 * math.sin(th)), atol=1e-6)
      and torch.allclose(h[:, toe], torch.zeros(2, 2), atol=1e-6), (h * 1000).round().tolist())
# 傾斜：繞 +Y 轉 θ = 上方往 +X 倒 θ
q_ref = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
q_now = qy.repeat(2, 1)
t = hm.tilt_toward_deg(q_now, q_ref, torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
check("往 +X 倒 5°：推的方向 +X → +5°、推的方向 −X → −5°", torch.allclose(t, torch.tensor([5.0, -5.0]), atol=1e-4), t.tolist())
# 推之前就有姿態（面向 +Y、本來就歪 3°）也一樣只算「之後多斜的」
q_base = _qm(quat_from_angle_axis(torch.tensor([math.radians(3.0)]), torch.tensor([[1.0, 0.0, 0.0]])), yawq(math.pi / 2).unsqueeze(0))
t = hm.tilt_toward_deg(_qm(qy.unsqueeze(0), q_base), q_base, torch.tensor([[1.0, 0.0]]))
check("推之前本來就歪 3°：只算之後多斜的 5°", abs(float(t[0]) - 5.0) < 1e-3, t.tolist())

print("== 時間表設定（env_cfg.HOLD_SCHEDULE、preview_hold.SCHEDULE）能被 parse_schedule 讀 ==")


def read_assign(path, name):
    """從原始碼取出 `name = ...` 這一個賦值，只用 dict 執行（不 import 整個檔案，不需要 Isaac Lab）。"""
    src = open(path, encoding="utf-8").read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name)
    ns = {"dict": dict}
    exec(compile(ast.Module([node], []), path, "exec"), {"__builtins__": {}}, ns)
    return ns[name]


for path, name in ((f"{PKG}/env_cfg.py", "HOLD_SCHEDULE"), (f"{PKG}/tools/preview_hold.py", "SCHEDULE")):
    try:
        sched = read_assign(path, name)
        lo, hi, dirs, use_deg = hh.parse_schedule(sched)
        check(f"{path.split('/')[-1]} 的 {name}：{len(sched)} 行都合法", True,
              f"開始時間 {[tuple(x) for x in torch.stack([lo[:, 0], hi[:, 0]], 1).tolist()]}")
    except Exception as e:  # noqa: BLE001
        check(f"{path.split('/')[-1]} 的 {name}：都合法", False, repr(e)[:120])

print(f"\n總計失敗：{fails}")
sys.exit(1 if fails else 0)
