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
    """isaaclab.managers.ManagerTermBase 的替身：只記住 cfg 和 env。"""

    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env


managers.ManagerTermBase = ManagerTermBase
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
    scene = {"robot": SimpleNamespace(data=data)}
    scene_obj = SimpleNamespace(sensors={"contact_forces": sensor}, __getitem__=None)

    class Scene(dict):
        """env.scene["robot"] 用 dict 取、env.scene.sensors 用屬性取 → 兩種都要支援。"""

        sensors = {"contact_forces": sensor}

    sc = Scene(scene)
    return SimpleNamespace(
        episode_length_buf=torch.tensor(steps), step_dt=0.02,
        command_manager=SimpleNamespace(get_command=lambda name: cmd), scene=sc,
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
th = math.acos(0.235 / 0.25)
check("站姿：髖 pitch −θ、膝 +2θ、踝 −θ（θ = acos(23.5/25)）",
      abs(q[2] + th) < 1e-12 and abs(q[3] - 2 * th) < 1e-12 and abs(q[4] + th) < 1e-12, [round(x, 4) for x in q[:6]])
check("站姿：左髖 roll −STANCE_ROLL、右髖 roll +STANCE_ROLL，踝 roll 跟同側髖相反",
      q[1] == -C.STANCE_ROLL and q[7] == C.STANCE_ROLL and q[5] == C.STANCE_ROLL and q[11] == -C.STANCE_ROLL)
check("步態週期是 POLICY_DT 的整數倍", abs(round(C.GAIT_PERIOD / C.POLICY_DT) * C.POLICY_DT - C.GAIT_PERIOD) < 1e-9,
      round(C.GAIT_PERIOD / C.POLICY_DT))
check("policy 單幀 48 維、critic 51 維",
      sum(d for _, d in C.POLICY_OBS_TERMS) == 48 and sum(d for _, d in C.CRITIC_OBS_TERMS) == 51)
check("站立相位 0.025 時兩腳都在支撐期", C.STAND_PHASE < C.STANCE_RATIO and (C.STAND_PHASE + C.GAIT_OFFSET) % 1 < C.STANCE_RATIO)
import yaml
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

print(f"\n總計失敗：{fails}")
sys.exit(1 if fails else 0)
