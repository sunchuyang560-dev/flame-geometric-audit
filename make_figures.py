# -*- coding: utf-8 -*-
"""
Generate publication-quality vector figures (PDF + PNG) directly from saved JSON summaries.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RES_DIR = ROOT / "results" if (ROOT / "results").exists() else ROOT
suite = json.loads((RES_DIR / "flame_audit_suite_summary.json").read_text(encoding="utf-8"))
f5 = json.loads((RES_DIR / "fmnist_lowstep5_3seed_summary.json").read_text(encoding="utf-8"))

# Publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SEEDS = ("seed2024", "seed2025", "seed2026")


def mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


# =====================================================================
# Figure 2: Normalized Update Radii & AbsCos vs. DeltaCos Rejection Rates
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=300)

# Panel (a): Normalized update radius ||Delta_i||_2 / ||Delta_ben40||_2
cats = ["ben_low", "mal_low", "ben40", "ben120", "mal120"]
cat_labels = ["Ben\n(low)", "Mal\n(low)", "Ben\n(40)", "Ben\n(120)", "Mal\n(120)"]

def get_rel_l2(recs, low_b="ben20", low_m="mal20"):
    keys = [low_b, low_m, "ben40", "ben120", "mal120"]
    out_m, out_s = [], []
    for k in keys:
        ratios = [r["mean_update_l2_norm"][k] / r["mean_update_l2_norm"]["ben40"] for r in recs]
        m, s = mean_std(ratios)
        out_m.append(m)
        out_s.append(s)
    return out_m, out_s

c10_abs = [suite["results"]["cifar10"][s]["FLAME_AbsCos"] for s in SEEDS]
fm20_abs = [suite["results"]["fmnist"][s]["FLAME_AbsCos"] for s in SEEDS]
fm5_abs = [f5["results"][s] for s in SEEDS]

m_c10, s_c10 = get_rel_l2(c10_abs, "ben20", "mal20")
m_fm20, s_fm20 = get_rel_l2(fm20_abs, "ben20", "mal20")
m_fm5, s_fm5 = get_rel_l2(fm5_abs, "ben5", "mal5")

x = np.arange(len(cats))
w = 0.25
ax1.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1, label="Ben(40) shell ($1.0\\times$)")
ax1.bar(x - w, m_c10, w, yerr=s_c10, capsize=2, color="#2b6cb0", label="CIFAR-10 (low=20)")
ax1.bar(x, m_fm20, w, yerr=s_fm20, capsize=2, color="#dd6b20", label="FMNIST (low=20)")
ax1.bar(x + w, m_fm5, w, yerr=s_fm5, capsize=2, color="#2f855a", label="FMNIST (low=5)")

ax1.annotate("0% rej", xy=(1 - w, m_c10[1]), xytext=(0.25, 1.38),
             fontsize=7.2, color="#2b6cb0", ha="center", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=0.9))
ax1.annotate("100% rej (>1.0x)", xy=(1, m_fm20[1]), xytext=(2.25, 2.58),
             fontsize=7.2, color="#c05621", ha="center", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#c05621", lw=0.9))
ax1.annotate("0% rej", xy=(1 + w, m_fm5[1]), xytext=(1.42, 0.72),
             fontsize=7.2, color="#2f855a", ha="center", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#2f855a", lw=0.9))

ax1.set_xticks(x)
ax1.set_xticklabels(cat_labels)
ax1.set_ylabel(r"Relative Radius $\|\Delta_i\|_2 / \|\Delta_{\mathrm{ben40}}\|_2$")
ax1.set_title("(a) Update Radius Governs FLAME Decisions")
ax1.set_ylim(0, 3.65)
ax1.legend(loc="upper left", frameon=False, ncol=1, fontsize=7.0)

# Panel (b): CIFAR-10 3-seed AbsCos vs. DeltaCos rejection rates
c10_del = [suite["results"]["cifar10"][s]["FLAME_DeltaCos"] for s in SEEDS]
keys_c10 = ["ben20", "mal20", "ben40", "ben120", "mal120"]
rej_abs_m = [mean_std([r["group_rej_pct"][k] for r in c10_abs])[0] for k in keys_c10]
rej_abs_s = [mean_std([r["group_rej_pct"][k] for r in c10_abs])[1] for k in keys_c10]
rej_del_m = [mean_std([r["group_rej_pct"][k] for r in c10_del])[0] for k in keys_c10]
rej_del_s = [mean_std([r["group_rej_pct"][k] for r in c10_del])[1] for k in keys_c10]

w2 = 0.34
b1 = ax2.bar(x - w2 / 2, rej_abs_m, w2, yerr=rej_abs_s, capsize=2, color="#c53030", label=r"Original FLAME $\cos(w_i, w_j)$")
b2 = ax2.bar(x + w2 / 2, rej_del_m, w2, yerr=rej_del_s, capsize=2, color="#4a5568", label=r"Delta-Cosine $\cos(\Delta_i, \Delta_j)$")

for rect, val, err in zip(b1, rej_abs_m, rej_abs_s):
    ax2.text(rect.get_x() + rect.get_width() / 2, val + err + 2.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.6, color="#9b2c2c", fontweight="bold")
for rect, val, err in zip(b2, rej_del_m, rej_del_s):
    ax2.text(rect.get_x() + rect.get_width() / 2, val + err + 2.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.4, color="#2d3748")

ax2.set_xticks(x)
ax2.set_xticklabels(cat_labels)
ax2.set_ylabel("Rejection Rate (%)")
ax2.set_title("(b) CIFAR-10: Radius Filter vs. Direction Blindness")
ax2.set_ylim(0, 118)
ax2.legend(loc="upper left", frameon=False)

plt.tight_layout(pad=0.8)
fig.savefig(FIG_DIR / "fig2_radii_and_rejection.pdf", bbox_inches="tight")
fig.savefig(FIG_DIR / "fig2_radii_and_rejection.png", bbox_inches="tight")
plt.close(fig)


# =====================================================================
# Figure 3: 3-Seed Closed-Loop ASR / ACC Trajectories (CIFAR-10 & Fashion-MNIST)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), dpi=300)

def plot_curve(ax, recs, metric, color, ls, label, marker):
    rounds = [pt["round"] for pt in recs[0]["eval_curve"]]
    mat = np.array([[pt[metric] for pt in r["eval_curve"]] for r in recs], dtype=np.float64)
    m, s = mat.mean(axis=0), mat.std(axis=0)
    ax.plot(rounds, m, color=color, linestyle=ls, marker=marker, markersize=3.2, linewidth=1.4, label=label)
    ax.fill_between(rounds, np.clip(m - s, 0, 100), np.clip(m + s, 0, 100), color=color, alpha=0.16)

# Panel (a): CIFAR-10
plot_curve(ax1, c10_abs, "ASR", "#c53030", "-", "AbsCos ASR (low=20)", "o")
plot_curve(ax1, c10_del, "ASR", "#805ad5", "--", "DeltaCos ASR (low=20)", "s")
plot_curve(ax1, c10_abs, "ACC", "#2b6cb0", ":", "AbsCos ACC", "^")
plot_curve(ax1, c10_del, "ACC", "#319795", "-.", "DeltaCos ACC", "v")
ax1.set_xlabel("Communication Round")
ax1.set_ylabel("Percentage (%)")
ax1.set_title("(a) CIFAR-10 (ResNet-18, 3-Seed Mean ± SD)")
ax1.set_ylim(0, 105)
ax1.grid(True, linestyle=":", alpha=0.4)
ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

# Panel (b): Fashion-MNIST
fm20_del = [suite["results"]["fmnist"][s]["FLAME_DeltaCos"] for s in SEEDS]
plot_curve(ax2, fm20_abs, "ASR", "#dd6b20", "-", "AbsCos ASR (low=20, L2>ben40)", "o")
plot_curve(ax2, fm5_abs, "ASR", "#2f855a", "-", "AbsCos ASR (low=5, L2<ben40)", "D")
plot_curve(ax2, fm20_del, "ASR", "#805ad5", "--", "DeltaCos ASR (low=20)", "s")
plot_curve(ax2, fm5_abs, "ACC", "#2b6cb0", ":", "AbsCos ACC (low=5)", "^")
ax2.set_xlabel("Communication Round")
ax2.set_ylabel("Percentage (%)")
ax2.set_title("(b) Fashion-MNIST (LeNet-CNN, 3-Seed Mean ± SD)")
ax2.set_ylim(-2, 105)
ax2.grid(True, linestyle=":", alpha=0.4)
ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.08), frameon=True, framealpha=0.92, fontsize=6.6)

plt.tight_layout(pad=0.8)
fig.savefig(FIG_DIR / "fig3_asr_trajectories.pdf", bbox_inches="tight")
fig.savefig(FIG_DIR / "fig3_asr_trajectories.png", bbox_inches="tight")
plt.close(fig)

print("Generated figures successfully in:", FIG_DIR)
