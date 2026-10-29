# -*- coding: utf-8 -*-
"""將 gait_logger.py 的 CSV 畫成 Pitch、足端 X-Z 軌跡與左右腿關節曲線。

python3 kid/tools/plot_gait.py logs/kid_gait.csv --out logs/gait_plots
需要：matplotlib（不需要 Isaac Sim）。
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_file")
    ap.add_argument("--out", default="logs/gait_plots")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.csv_file, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("沒有記錄資料")
    def values(name):
        return [float(r[name]) for r in rows]
    t = values("time_s")
    fig, ax = plt.subplots(figsize=(12, 5))
    for side in ("left", "right"):
        ax.plot(t, values(f"{side}_pitch_ref_rad"), linestyle="--", label=f"{side} target")
        ax.plot(t, values(f"{side}_pitch_actual_rad"), label=f"{side} actual")
    ax.set(title="Foot Pitch: target vs actual", xlabel="time [s]", ylabel="pitch [rad]")
    ax.grid(alpha=0.3); ax.legend(ncol=2); fig.tight_layout()
    fig.savefig(out / "pitch_vs_target.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for side in ("left", "right"):
        ax.plot(values(f"{side}_foot_forward_base_m"),
                values(f"{side}_foot_rel_height_m"), label=side, alpha=0.75)
    ax.set(title="Foot path (forward relative to base, height relative to other foot)",
           xlabel="foot forward vs base [m]", ylabel="height vs other foot [m]")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / "foot_trajectory.png", dpi=180); plt.close(fig)

    # 關節 pitch：兩邊各自畫 Hip pitch、Knee、Ankle pitch，方便看三個關節如何聯動。
    for prefix, side in (("L", "left"), ("R", "right")):
        fig, ax = plt.subplots(figsize=(12, 5))
        for name, label in (("thightJoint", "hip pitch"), ("calvesJoint", "knee"), ("ankleJoint", "ankle pitch")):
            ax.plot(t, values(f"joint_{prefix}{name}_rad"), label=label)
        ax.set(title=f"{side.capitalize()} leg joint positions",
               xlabel="time [s]", ylabel="joint position [rad]")
        ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
        fig.savefig(out / f"{side}_leg_joints.png", dpi=180); plt.close(fig)
    print("Saved:", out.resolve())


if __name__ == "__main__":
    main()
