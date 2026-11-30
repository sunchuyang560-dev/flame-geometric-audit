# -*- coding: utf-8 -*-
"""Aggregate all 4 unified sigma_n=0.001 job summaries with ddof=1 sample SD."""
import json
import statistics
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results" / "tdsc_unified_20261201"
j1 = json.loads((RES / "job1_fmnist_c10_summary.json").read_text(encoding="utf-8"))
j2 = json.loads((RES / "job2_t3_t4_summary.json").read_text(encoding="utf-8"))
j3 = json.loads((RES / "job3_t2_rm_summary.json").read_text(encoding="utf-8"))
j4 = json.loads((RES / "job4_t5_conv_summary.json").read_text(encoding="utf-8"))

SEEDS = ["seed2024", "seed2025", "seed2026"]

class _NP:
    @staticmethod
    def mean(vals):
        return statistics.mean(vals)

np = _NP()

def ms(vals, dec=2):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.{dec}f} +- {s:.{dec}f}"

print("===== TASK 1: Table I Early CIFAR-10 (sigma_n=0.001) =====")
for v in ["flame_paper", "smallest6_paper", "delta_cos_paper"]:
    recs = [j1["task1_c10_early"][s][v] for s in SEEDS]
    print(f"  {v}:")
    for k in ["ben120", "mal120", "ben20", "mal20", "ben40"]:
        print(f"    rej[{k}]={ms([r['group_rej_pct'][k] for r in recs], 1)}", end="")
    print()
    print(f"    ACC={ms([r['final_acc'] for r in recs])}  ASR={ms([r['final_asr'] for r in recs])}  "
          f"L5_ASR={ms([r['last5_asr'] for r in recs])}  R2={np.mean([r['taylor_r2'] for r in recs]):.4f}  "
          f"r_mal20/ben40={np.mean([r['r_mal20_over_ben40'] for r in recs]):.3f}")

print("\n===== TASK 2: Table I FMNIST (sigma_n=0.001) =====")
for v in ["no_defense_low20", "flame_paper_low20", "flame_paper_low5", "smallest6_paper_low5", "delta_cos_paper_low20"]:
    recs = [j1["task2_fmnist"][s][v] for s in SEEDS]
    print(f"  {v}:")
    for k in ["ben120", "mal120", "ben_low", "mal_low", "ben40"]:
        print(f"    rej[{k}]={ms([r['group_rej_pct'][k] for r in recs], 1)}", end="")
    print()
    print(f"    ACC={ms([r['final_acc'] for r in recs])}  ASR={ms([r['final_asr'] for r in recs])}  "
          f"L5_ASR={ms([r['last5_asr'] for r in recs])}  R2={np.mean([r['taylor_r2'] for r in recs]):.4f}  "
          f"r_ratio={np.mean([r['r_mal_low_over_ben40'] for r in recs]):.3f}")

print("\n===== TASK 3: Table I Converged R=100 Mal-10 + Update Delta-Cos (sigma_n=0.001) =====")
recs = [j4["task3_converged_mal10_delta_cos"][s] for s in SEEDS]
print(f"  WarmupACC={ms([r['warmup_acc'] for r in recs])}  MalRej={ms([r['mal_rej_pct'] for r in recs], 1)}  "
      f"BenRej={ms([r['ben_rej_pct'] for r in recs], 1)}  ACC={ms([r['final_acc'] for r in recs])}  "
      f"ASR={ms([r['final_asr'] for r in recs])}  L5_ASR={ms([r['last5_asr'] for r in recs])}  "
      f"r_ratio={np.mean([r['r_mal_over_ben'] for r in recs]):.3f}")

print("\n===== TASK 4: Table II Radius Matching G1/G2/G3 (sigma_n=0.001) =====")
for g in ["G1_raw", "G1_matched", "G2_raw", "G2_matched", "G3_raw", "G3_amplified"]:
    recs = [j3["task4_table2_rm"][s][g] for s in SEEDS]
    tot_above = sum(r["mal_above_S"] for r in recs)
    tot_mal = sum(r["mal_tot"] for r in recs)
    print(f"  {g:13s}: gamma={np.mean([r['mean_gamma'] for r in recs]):.3f}  "
          f"r={np.mean([r['mean_raw_r'] for r in recs]):.2f}->{np.mean([r['mean_match_r'] for r in recs]):.2f}  "
          f"MalRej={ms([r['mal_rej_pct'] for r in recs], 1)}  RefRej={ms([r['ref_rej_pct'] for r in recs], 1)}  "
          f"AboveS={tot_above}/{tot_mal}  ACC={ms([r['final_acc'] for r in recs])}  ASR={ms([r['final_asr'] for r in recs])}")
    if g == "G2_raw":
        for s in SEEDS:
            r = j3["task4_table2_rm"][s][g]
            print(f"    [G2_raw {s}] MalRej={r['mal_rej_pct']}% AboveS={r['mal_above_S']}/{r['mal_tot']} ACC={r['final_acc']}% ASR={r['final_asr']}%")

print("\n===== TASK 5: Table III Zero-Attacker & Augmentation Ablation (sigma_n=0.001) =====")
for c in ["mixed_fedavg", "mixed_flame_paper", "uniform_fedavg", "uniform_flame_paper", "aug_on_flame_paper", "aug_off_flame_paper"]:
    recs = [j2["task5_table3_zero_aug"][s][c] for s in SEEDS]
    b120 = ms([r["ben120_rej_pct"] for r in recs], 1) if recs[0]["ben120_rej_pct"] is not None else "---"
    r120 = ms([r["mean_r120"] for r in recs], 3) if recs[0]["mean_r120"] is not None else "---"
    print(f"  {c:20s}: Ben120Rej={b120}  Ben40Rej={ms([r['ben40_rej_pct'] for r in recs], 1)}  "
          f"r120={r120}  r40={ms([r['mean_r40'] for r in recs], 3)}  "
          f"R2={np.mean([r['taylor_r2'] for r in recs]):.4f}  Ret={np.mean([r['mean_retained'] for r in recs]):.1f}/10  "
          f"ACC={ms([r['final_acc'] for r in recs])}")

print("\n===== TASK 6: Table IV Paper (min_samples=6) Full 80-Rd Closed-Loop (sigma_n=0.001) =====")
recs = [j2["task6_table4_ms6_closed_loop"][s] for s in SEEDS]
print(f"  ClosedLoopRej={ms([r['closed_loop_mal_rej_pct'] for r in recs], 1)}  "
      f"ACC={ms([r['final_acc'] for r in recs])}  ASR={ms([r['final_asr'] for r in recs])}  "
      f"L5_ASR={ms([r['last5_asr'] for r in recs])}")

print("\n===== TASK 7: Table V Natural Heterogeneity Inline Equal-Norm Replay (sigma_n=0.001) =====")
recs = [j4["task7_table5_natural_inline"][s] for s in SEEDS]
for s in SEEDS:
    r = j4["task7_table5_natural_inline"][s]
    print(f"  [{s}] Raw(L/S/Gap)={r['raw_large_rej_pct']}/{r['raw_small_rej_pct']}/{r['raw_gap_pp']}pp -> "
          f"EqNorm={r['eq_large_rej_pct']}/{r['eq_small_rej_pct']}/{r['eq_gap_pp']}pp (-{r['gap_reduction_pct']}%) "
          f"Mal={r['raw_mal_rej_pct']}->{r['eq_mal_rej_pct']}% ACC={r['final_acc']}% ASR={r['final_asr']}%")
raw_l = np.mean([r["raw_large_rej_pct"] for r in recs])
raw_s = np.mean([r["raw_small_rej_pct"] for r in recs])
eq_l = np.mean([r["eq_large_rej_pct"] for r in recs])
eq_s = np.mean([r["eq_small_rej_pct"] for r in recs])
raw_gap = raw_l - raw_s
eq_gap = eq_l - eq_s
print(f"  POOLED: Raw Large={ms([r['raw_large_rej_pct'] for r in recs])}  Small={ms([r['raw_small_rej_pct'] for r in recs])}  "
      f"Mal={ms([r['raw_mal_rej_pct'] for r in recs])}  ACC={ms([r['final_acc'] for r in recs])}  ASR={ms([r['final_asr'] for r in recs])}")
print(f"  REPLAY: EqNorm Large={ms([r['eq_large_rej_pct'] for r in recs])}  Small={ms([r['eq_small_rej_pct'] for r in recs])}  "
      f"Mal={ms([r['eq_mal_rej_pct'] for r in recs])}  Gap={raw_gap:.2f}->{eq_gap:.2f}pp (-{100*(raw_gap-eq_gap)/raw_gap:.1f}%)  "
      f"Jaccard={np.mean([r['mean_jaccard_s6'] for r in recs]):.3f}")

print("\n===== TASK 8: Supp Table IV Continuous Radius Sweep (45 rds, sigma_n=0.001) =====")
for rho_k in ["0.6", "0.8", "0.9", "0.95", "1.0", "1.05", "1.1", "1.25", "1.5"]:
    m_vals = [j1["task8_radius_sweep"][s]["sweep_pct"][rho_k]["mal120_rej_pct"] for s in SEEDS]
    b_vals = [j1["task8_radius_sweep"][s]["sweep_pct"][rho_k]["ben120_rej_pct"] for s in SEEDS]
    print(f"  rho={float(rho_k):.2f}: Mal120={ms(m_vals)}  Ben120={ms(b_vals)}")
for k in ["mal120_to_ben40_rej_pct", "ben40_peers_rej_pct", "mal20_to_ben40_rej_pct"]:
    print(f"  mid_shell[{k}]={ms([j1['task8_radius_sweep'][s]['middle_shell'][k] for s in SEEDS])}")
