"""
kid_sim_sender.py — 在 Isaac Lab 這邊用：把模擬裡 KID 的 12 個腿關節角度用 UDP 送給 sim_bridge_node.py

只用 Python 標準函式庫，Isaac Lab 自己的 Python (3.11) 也能 import。

用法 (在 check_env.py 裡):
    from kid_sim_sender import SimSender
    sender = SimSender()                       # 預設送到 127.0.0.1:9870
    ...
    # 每個 env.step() 之後:
    sender.send_articulation(env.unwrapped.scene["robot"])   # 送 env 0 的關節角度

傳的是「角度 (rad, Isaac 慣例)」，換成刻度的工作在 sim_bridge_node.py 做，
這樣跟 kid2026_node.py 用同一套 stand_ticks / 方向設定。
"""
import json
import socket
import time

# 12 個腿關節的順序（= contract.LEG_JOINT_NAMES；這裡另外寫一份，讓這個檔案不依賴 kid 套件）
LEG_JOINTS = [
    "Lhip_jointJoint", "LassJoint", "LthightJoint", "LcalvesJoint", "LankleJoint", "Lsoles_of_feetJoint",
    "Rhip_jointJoint", "RassJoint", "RthightJoint", "RcalvesJoint", "RankleJoint", "Rsoles_of_feetJoint",
]


class SimSender:
    """UDP 發送端。每呼叫一次 send() 就送一個 JSON 封包：{"seq": 序號, "t": 送出時間, "q": 12 個角度}。"""

    def __init__(self, host="127.0.0.1", port=9870):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)   # UDP：不用建立連線，收端沒開也不會出錯
        self.seq = 0                # 封包序號，收端可以用來發現掉包或亂序
        self._idx = None            # 12 個腿關節在 articulation 裡的 index (第一次用名字查)

    def send(self, q12, src=None):
        """q12: 12 個腿關節角度 (rad)，順序 = LEG_JOINTS。src: 這組角度是什麼（"target" / "actual"），收端只拿來顯示"""
        q = [float(x) for x in q12]
        if len(q) != 12:
            raise ValueError(f"要 12 個腿關節角度，收到 {len(q)} 個")
        self.seq += 1
        msg = {"seq": self.seq, "t": time.time(), "q": q}
        if src is not None:
            msg["src"] = src
        self.sock.sendto(json.dumps(msg).encode(), self.addr)

    def send_articulation(self, robot, env_id=0):
        """robot = Isaac Lab 的 Articulation (env.unwrapped.scene["robot"])，用關節名字挑出 12 個腿關節。"""
        if self._idx is None:
            names = list(robot.joint_names)
            missing = [n for n in LEG_JOINTS if n not in names]
            if missing:
                raise ValueError(f"articulation 裡找不到關節 {missing}")
            self._idx = [names.index(n) for n in LEG_JOINTS]
        q = robot.data.joint_pos[env_id].detach().cpu().tolist()     # 全部 23 個關節，再挑出腿的 12 個
        self.send([q[i] for i in self._idx])
