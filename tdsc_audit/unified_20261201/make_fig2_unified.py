# -*- coding: utf-8 -*-
"""
Generate unified sigma_n=0.001 2x2 Figure 2 directly from job1_fmnist_c10_summary.json (ddof=1).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2] / "results" / "tdsc_unified_20261201"
j1 = json.loads((BASE / "job1_fmnist_c10_summary.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SEEDS = ("seed2024", "seed2025", "seed2026")

def mean_sd(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1))

c10_abs = [j1["task1_c10_early"][s]["flame_paper"] for s in SEEDS]
c10_del = [j1["task1_c10_early"][s]["delta_cos_paper"] for s in SEEDS]
fm20_abs = [j1["task2_fmnist"][s]["flame_paper_low20"] for s in SEEDS]
fm20_del = [j1["task2_fmnist"][s]["delta_cos_paper_low20"] for s in SEEDS]
fm5_abs = [j1["task2_fmnist"][s]["flame_paper_low5"] for s in SEEDS]

fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.45), dpi=300)
ax1, ax2 = axes[0]
ax3, ax4 = axes[1]

cat_labels = ["Ben\n(low)", "Mal\n(low)", "Ben\n(40)", "Ben\n(120)", "Mal\n(120)"]
x = np.arange(5)

def get_rel_l2(recs, low_b="ben20", low_m="mal20"):
    keys = [low_b, low_m, "ben40", "ben120", "mal120"]
    out_m, out_s = [], []
    for k in keys:
        ratios = [r["mean_norms"][k] / r["mean_norms"]["ben40"] for r in recs]
        m, s = mean_sd(ratios)
        out_m.append(m); out_s.append(s)
    return out_m, out_s

# (a) Normalized update radii
m_c10, s_c10 = get_rel_l2(c10_abs, "ben20", "mal20")
m_fm20, s_fm20 = get_rel_l2(fm20_abs, "ben_low", "mal_low")
m_fm5, s_fm5 = get_rel_l2(fm5_abs, "ben_low", "mal_low")
w = 0.25
ax1.axhline(1.0, color="#666666", linestyle="--", linewidth=0.8, zorder=1, label="40-step benign shell (1.0x)")
ax1.bar(x - w, m_c10, w, yerr=s_c10, capsize=1.8, color="#2b6cb0", label="CIFAR-10 (low=20)")
ax1.bar(x, m_fm20, w, yerr=s_fm20, capsize=1.8, color="#dd6b20", label="FMNIST (low=20)")
ax1.bar(x + w, m_fm5, w, yerr=s_fm5, capsize=1.8, color="#2f855a", label="FMNIST (low=5)")
ax1.set_xticks(x); ax1.set_xticklabels(cat_labels)
ax1.set_ylabel(r"Relative Radius $\|\Delta_i\|_2 / \|\Delta_{\mathrm{ben40}}\|_2$")
ax1.set_ylim(0, 3.65)
ax1.grid(axis="y", linestyle=":", alpha=0.45)
ax1.legend(loc="upper left", frameon=False, ncol=1)
ax1.text(0.97, 0.94, "(a)", transform=ax1.transAxes, ha="right", va="top", fontweight="bold", fontsize=8.5)

# (b) CIFAR-10 rejection rates: absolute-weight vs. update-vector cosine (sigma_n=0.001)
keys_c10 = ["ben20", "mal20", "ben40", "ben120", "mal120"]
rej_abs_m = [mean_sd([r["group_rej_pct"][k] for r in c10_abs])[0] for k in keys_c10]
rej_abs_s = [mean_sd([r["group_rej_pct"][k] for r in c10_abs])[1] for k in keys_c10]
rej_del_m = [mean_sd([r["group_rej_pct"][k] for r in c10_del])[0] for k in keys_c10]
rej_del_s = [mean_sd([r["group_rej_pct"][k] for r in c10_del])[1] for k in keys_c10]
w2 = 0.34
b1 = ax2.bar(x - w2/2, rej_abs_m, w2, yerr=rej_abs_s, capsize=1.8, color="#c53030", label=r"Original FLAME $\cos(w_i, w_j)$")
b2 = ax2.bar(x + w2/2, rej_del_m, w2, yerr=rej_del_s, capsize=1.8, color="#4a5568", label=r"Update cosine $\cos(\Delta_i, \Delta_j)$")
for rect, val, err in zip(b1, rej_abs_m, rej_abs_s):
    ax2.text(rect.get_x() + rect.get_width()/2, val + err + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.4, color="#9b2c2c", fontweight="bold")
for rect, val, err in zip(b2, rej_del_m, rej_del_s):
    ax2.text(rect.get_x() + rect.get_width()/2, val + err + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.2, color="#2d3748")
ax2.set_xticks(x); ax2.set_xticklabels(cat_labels)
ax2.set_ylabel("Rejection Rate (%)")
ax2.set_ylim(0, 118)
ax2.grid(axis="y", linestyle=":", alpha=0.45)
ax2.legend(loc="upper left", frameon=False)
ax2.text(0.97, 0.94, "(b)", transform=ax2.transAxes, ha="right", va="top", fontweight="bold", fontsize=8.5)

def plot_curve(ax, recs, key, color, ls, label, marker):
    rounds = recs[0]["hist_rounds"]
    mat = np.array([r[key] for r in recs], dtype=np.float64)
    m, s = mat.mean(axis=0), mat.std(axis=0, ddof=1)
    ax.plot(rounds, m, color=color, linestyle=ls, marker=marker, markersize=2.8, linewidth=1.35, label=label)
    ax.fill_between(rounds, np.clip(m - s, 0, 100), np.clip(m + s, 0, 100), color=color, alpha=0.14)

# (c) CIFAR-10 closed-loop trajectories (sigma_n=0.001)
plot_curve(ax3, c10_abs, "hist_asr", "#c53030", "-", "Original FLAME ASR (low=20)", "o")
plot_curve(ax3, c10_del, "hist_asr", "#805ad5", "--", "Update-cosine ASR (low=20)", "s")
plot_curve(ax3, c10_abs, "hist_acc", "#2b6cb0", ":", "Original FLAME ACC", "^")
plot_curve(ax3, c10_del, "hist_acc", "#319795", "-.", "Update-cosine ACC", "v")
ax3.set_xlabel("Communication Round")
ax3.set_ylabel("Percentage (%)")
ax3.set_ylim(0, 106)
ax3.grid(True, linestyle=":", alpha=0.45)
ax3.legend(loc="lower right", frameon=False)
ax3.text(0.03, 0.94, "(c)", transform=ax3.transAxes, ha="left", va="top", fontweight="bold", fontsize=8.5)

# (d) Fashion-MNIST closed-loop trajectories (sigma_n=0.001)
plot_curve(ax4, fm20_abs, "hist_asr", "#dd6b20", "-", "Original FLAME ASR (low=20)", "o")
plot_curve(ax4, fm5_abs, "hist_asr", "#2f855a", "-", "Original FLAME ASR (low=5)", "D")
plot_curve(ax4, fm20_del, "hist_asr", "#805ad5", "--", "Update-cosine ASR (low=20)", "s")
plot_curve(ax4, fm5_abs, "hist_acc", "#2b6cb0", ":", "Original FLAME ACC (low=5)", "^")
ax4.set_xlabel("Communication Round")
ax4.set_ylabel("Percentage (%)")
ax4.set_ylim(-2, 106)
ax4.grid(True, linestyle=":", alpha=0.45)
ax4.legend(loc="lower right", bbox_to_anchor=(0.99, 0.08), frameon=False)
ax4.text(0.03, 0.94, "(d)", transform=ax4.transAxes, ha="left", va="top", fontweight="bold", fontsize=8.5)

plt.tight_layout(pad=0.7)
fig.savefig(BASE / "fig2_audit_summary_unified.pdf", bbox_inches="tight")
fig.savefig(BASE / "fig2_audit_summary_unified.png", bbox_inches="tight")
plt.close(fig)
print("Saved unified Fig 2 OK")
