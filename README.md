# A False Sense of Security: How FLAME Collapses into a Biased Update-Norm Filter

[![arXiv](https://img.shields.io/badge/arXiv-2612.12487-b31b1b.svg)](https://arxiv.org/abs/2612.12487)

Official reproduction code, per-round JSONL traces, multi-seed experimental summaries, and interactive geometry lab for our paper **[A False Sense of Security: How FLAME Collapses into a Biased Update-Norm Filter](https://arxiv.org/abs/2612.12487)** (a geometric and empirical audit of **FLAME**, USENIX Security '22).

*Chuyang Sun, Zhicheng Xu, Sirui Chen, and Hongbing Cheng (Zhejiang University of Technology)*

---

## Overview

**FLAME** filters federated learning (FL) client uploads via HDBSCAN clustering over pairwise cosine distances on uploaded **full model weights** $w_i = w + \Delta_i$, followed by median-norm clipping and calibrated Gaussian noising.

This repository provides self-contained, single-GPU reproduction scripts and complete multi-seed JSON/JSONL logs covering:

1. **Geometric Mechanism (Lemma 1, Eq. 2 & Proposition 1):**
   - Near a shared global anchor $w$ ($W = \|w\|_2$, $\epsilon = \max_i \|\Delta_i\|_2 / W \ll 1$), absolute-weight cosine collapses to squared tangent-space separation $d_{\cos}(w_i, w_j) = \|\Delta_i^\perp - \Delta_j^\perp\|_2^2 / (2W^2) + \mathcal{O}(\epsilon^3)$ (unprojected Taylor fit $R^2 = 0.9997$ on CIFAR-10).
   - Under high-dimensional pairwise near-orthogonality and negligible radial alignment ($|\cos(w, \Delta_i)|$ shrinks from `0.066` at $R{=}20$ to `0.027` at $R{=}100$), Stage 1 distance collapses into $d_{\cos}(w_i, w_j) \approx (r_i^2 + r_j^2) / (2W^2)$.
   - Under exact orthogonality and FLAME's HDBSCAN configuration (`min_cluster_size = m = floor(n/2)+1`, `min_samples = 1`, `allow_single_cluster = True`), the accepted set is **exactly** the $m$ smallest-norm updates, leaving at least $m-1$ admitted updates unclipped by Stage 2 median clipping.
2. **Early & Converged Training Regimes (`job4_converged_and_regime.py`):**
   - On 100-round converged CIFAR-10 checkpoints (`86.9%` ACC, $\sigma_n{=}0.001$), $\epsilon$ shrinks to `0.030` and mean pairwise update cosine drops to `0.010` (3/3 star MST).
   - High-budget attackers (`Mal-20`, `Mal-40`) exceed the benign shell on $R{=}101$ (`1.55x`, `2.14x`) and suffer `100.0%` rejection (`1.69%`, `1.56%` ASR), whereas low-budget attackers (`Mal-5`, `Mal-10`) on the exact same checkpoint sit inside the shell (`0.264x`, `0.414x`), receiving `0.0%` rejection and `86.37%` / `93.96%` ASR.
3. **Budget-Matched Bimodality & Bidirectional Hysteresis (`job6`, `job7`, `job8`):**
   - Across 6 seeds (`{2024..2029}`, $\sigma_n{=}0.001$), budget-matched `Mal-40` splits into 5 high-reject seeds (`92.5%–100.0%` 40-round rej., `1.77%–2.78%` ASR) and 1 low-reject seed (`seed2027`: `5.0%` rej., `93.41%` ASR).
   - **Forward 6-round break-in** (`seeds 2024–2026`): 6 rounds of 20-step entry flip matched-window ($R{=}27\text{--}60$) native 40-step rejection from **`100.0%` to `6.86% ± 9.46%`** and final ASR from **`2.21%` to `94.39% ± 0.88%`**.
   - **Reverse 3-round lock-out** (`seed2027`): blocking `Mal-40` for 3 rounds flips matched-window ($R{=}24\text{--}60$) rejection from **`2.7%` to `100.0%`** and final ASR from **`93.41%` to `2.54%`**.
   - **Symmetric 6-round hysteresis (`job9_hysteresis_6r_symmetric.py`, `results/tdsc_symmetric_20261202/`):** Uniform 6-round lock-out holds all `6/6` seeds at `100.0%` post-window rejection (`2.0%–2.6%` ASR, flipping `seed2027` from `93.4%` to `2.6%`), while 6-round low-budget entry flips all `5/5` natively locked-out seeds to `4.1%` rejection and `94.2%` ASR.
   - **Pretraining phase transition & $W{=}30$ forced-entry dose-response (`job10_pretrain_phase_and_forced_entry.py`, `results/tdsc_phase_entry_20261203/`):** Under identical 40-step budgets across 6 seeds (`2024–2029`), extending clean warmup $W$ from `10` to `20` and `30` pushes initial $r_{\mathrm{mal40}}/\bar{r}_{\mathrm{ben40}}$ across `1` (`0.93 → 1.03 → 1.16`), shifting high-ASR outcomes from `6/6` (`W=10`) to `1/6` (`W=20`) and `0/6` (`W=30`, `100%` rejection). Forcing $K \in \{2,4,6,8,10\}$ initial 40-step admissions on locked-out `W=30` before restoring native FLAME flips `0/6, 0/6, 3/6, 5/6, 6/6` seeds (`92.2%–94.7%` ASR at `K=10`; at `K=8`, handoff ASR is only `31.8%` with `r=0.97<1` across the 5 flipped seeds, `30.4% / 0.98` 6-seed mean), reproducing Paper Fig. 3 and Supplemental Table V.
4. **Four-Point Audit Protocol on Modern Defenses (`tdsc_audit/protocol_3seed_20261201/`, `results/protocol_3seed_20261201/`):**
   - Full 3-seed (`2024–2026`) four-point audit of **FLAME**, **FreqFed** (NDSS '24), **AlignIns** (CVPR '25), and **Multi-Metrics** (ICCV '23) covering clean utility/fairness, low-budget & entry-window attacks, $2\times 2$ norm interventions, fixed-step quantity imbalance, and fixed-trajectory norm sweeps ($\rho = 0.6 \to 1.5$), summarized in `results/protocol_3seed_20261201/full_summary_protocol_3seed_20261201.json` (Paper Table VI).
5. **Causal Interventions & Natural Data-Volume Heterogeneity (`job1`–`job5`, `unified_20261201/`):**
   - **Unified Paper Alg. 1 ($\sigma_n{=}0.001$) Suite (`tdsc_audit/unified_20261201/`):** Re-runs all Table I–V and Supplemental Table IV benchmarks under the unified paper-scale configuration ($\sigma_n{=}0.001$, seeds `{2024, 2025, 2026}`), including full 80-round closed-loop `Paper (min_samples=6)` (`0.8%` rej., `97.84%` ASR) and converged `Mal-10 + Update Delta-Cos` (`87.5%` rej., `6.55%` ASR).
   - **Fixed-Trajectory Continuous Sweeps:** Across 45 real rounds ($\rho = r / r_{(6)} \in [0.60, 1.50]$, $\sigma_n{=}0.001$), both `Mal-120` and `Ben-120` exhibit `0.0%` rejection for $\rho \le 0.95$ and `100.0%` for $\rho \ge 1.10$; at $\rho = 1.00$, `Mal-120` is rejected far less often than `Ben-120` (`6.7%` vs. `82.2%`).
   - **Natural Heterogeneity ($E{=}5$, Dirichlet $\alpha_D{=}0.5$, zero artificial step slots):** Top-quartile large-data honest clients suffer `76.68% ± 6.43%` rejection vs. `18.24% ± 5.99%` for bottom-quartile peers (`4.20x`). In **inline equal-norm replay** on the exact same per-round uploads of the closed-loop FLAME trajectory, the group rejection gap drops by **87%** (`58.44 pp → 7.73 pp`).
   - **Cross-Implementation & Cross-Library Audit:** On 240 Non-IID rounds, a two-line smallest-norm baseline matches FLAME Algorithm 1 on malicious admission in `240/240` rounds and on the full admitted set in `188/240` rounds (mean Jaccard `0.9298`). `hdbscan 0.8.44` and `scikit-learn` `HDBSCAN` achieve **`100.0%` round-level agreement** across tested traces.
   - **Broad Generalization & Modern Defenses:** Verified across DBA triggers, CIFAR-100, VGG-11, larger scale ($n{=}20$, `4–6` attackers), Update Delta-Cos, and preliminary probes of Multi-Metrics (ICCV '23), FreqFed (NDSS '24), and AlignIns (CVPR '25).

---

## Repository Structure

```text
.
├── run_flame_audit_suite.py                # Early CIFAR-10 & Fashion-MNIST mixed-budget audit (AbsCos vs. DeltaCos)
├── run_fmnist_lowstep5.py                  # Fashion-MNIST low=5 norm-reversal audit
├── run_all_benign_3seed.py                 # Zero-attacker all-benign 3-seed control
├── run_table3_sota_3seed.py                # Preliminary comparison: Multi-Metrics, FreqFed, AlignIns
├── make_figures.py                         # Reproduces figures from results/*.json
├── tdsc_audit/                             # Full multi-seed audit suite (JSONL traces + manual pause/resume)
│   ├── tdsc_core.py                        # Shared models, partitioning, triggers, clustering rules, stats
│   ├── job1_table2_aug.py                  # Cross-implementation Non-IID (4 rules) + min_samples + Aug ablation
│   ├── job2_natural_dba_n20.py             # Natural heterogeneity (E=5) + DBA + n=20 (4-6 malicious)
│   ├── job3_c100_vgg11.py                  # CIFAR-100 (ResNet-18 W32) + CIFAR-10 (VGG-11)
│   ├── job4_converged_and_regime.py        # 100-round converged CIFAR-10 snapshots + Mal-{5,10,20,40} sweep
│   ├── job5_causal_replay_and_equal_norm.py# Continuous norm sweep + equal-norm replay + sklearn HDBSCAN check
│   ├── job6_hysteresis_and_baselines.py    # 6-seed Mal-40 bimodality + n=20 Delta-Cos + FedAvg baselines
│   ├── job7_hysteresis_switch_3r.py        # Same-seed 3-round bidirectional hysteresis switch
│   ├── job8_hysteresis_switch_6r.py        # Same-seed 6-round forward break-in hysteresis switch
│   ├── job9_hysteresis_6r_symmetric.py     # All-6-seed symmetric 6-round hysteresis (forward & reverse)
│   ├── job10_pretrain_phase_and_forced_entry.py # Equal-budget W=10/20/30 phase transition & W=30 K-round forced entry (Fig. 3)
│   ├── protocol_3seed_20261201/            # 3-seed four-point audit protocol (FLAME, FreqFed, AlignIns, Multi-Metrics)
│   └── unified_20261201/                   # Unified Paper Alg. 1 (sigma_n=0.001) suite & Fig. 2 generator
├── requirements.txt                        # Python dependencies
└── results/
    ├── flame_audit_suite_summary.json
    ├── fmnist_lowstep5_3seed_summary.json
    ├── all_benign_3seed_summary.json
    ├── table3_sota_3seed_summary.json
    ├── tdsc_audit_20261129/                # Summaries & per-round JSONL traces for jobs 1-3
    ├── tdsc_audit_20261130/                # Summaries & per-round JSONL traces for jobs 4-8
    ├── tdsc_unified_20261201/              # Unified sigma_n=0.001 summaries & SHA-256 manifest
    ├── tdsc_symmetric_20261202/            # All-6-seed symmetric 6-round hysteresis summaries & JSONL traces
    ├── tdsc_phase_entry_20261203/          # Equal-budget W=10/30 & W=30 K={2,4,6,8,10} summaries & JSONL traces (Fig. 3)
    └── protocol_3seed_20261201/            # 3-seed four-point audit summary (Paper Table VI)
```

---

## Environment & Quick Start

- **OS:** Linux or Windows
- **Python:** 3.10+ (tested on Python 3.10 / 3.11)
- **GPU:** Single NVIDIA GPU with ≥ 6 GB VRAM (tested on RTX 3060 Laptop 6 GB and RTX 5070 Ti 16 GB)

```bash
git clone https://github.com/sunchuyang560-dev/flame-geometric-audit.git
cd flame-geometric-audit

conda create -n flame-audit python=3.10 -y
conda activate flame-audit
pip install -r requirements.txt
# For exact Proposition 1 library reproduction (hdbscan==0.8.44):
# pip install -r requirements-lock.txt
```

### Dataset Preparation

Some scripts use `download=False` to avoid redundant network calls in cluster environments. On a fresh machine, pre-download CIFAR-10, CIFAR-100, and Fashion-MNIST into `./data` once before running the audit scripts:

```bash
python -c "import torchvision; [ds('./data', train=t, download=True) for ds in (torchvision.datasets.CIFAR10, torchvision.datasets.CIFAR100, torchvision.datasets.FashionMNIST) for t in (True, False)]"
```

### Reproducing Key Audits

```bash
# 1. Early-stage CIFAR-10 & Fashion-MNIST mixed-budget audit (3 seeds)
python run_flame_audit_suite.py
python run_fmnist_lowstep5.py
python run_all_benign_3seed.py
python run_table3_sota_3seed.py

# 2. Cross-implementation Non-IID, natural heterogeneity (E=5), DBA, n=20, CIFAR-100, VGG-11
python tdsc_audit/job1_table2_aug.py --data-root ./data --out-dir ./outputs
python tdsc_audit/job2_natural_dba_n20.py --data-root ./data --out-dir ./outputs
python tdsc_audit/job3_c100_vgg11.py --data-root ./data --out-dir ./outputs

# 3. Converged CIFAR-10, fixed-trajectory sweeps & equal-norm replay, 6-seed hysteresis & switches
python tdsc_audit/job4_converged_and_regime.py --data-root ./data --out-dir ./outputs
python tdsc_audit/job5_causal_replay_and_equal_norm.py --data-root ./data --out-dir ./outputs
python tdsc_audit/job6_hysteresis_and_baselines.py --data-root ./data --out-dir ./outputs
python tdsc_audit/job7_hysteresis_switch_3r.py --data-root ./data --out-dir ./outputs
python tdsc_audit/job8_hysteresis_switch_6r.py --data-root ./data --out-dir ./outputs

# 4. Equal-budget pretraining phase transition (W=10, 30) & W=30 K-round forced-entry dose-response (Fig. 3)
python tdsc_audit/job10_pretrain_phase_and_forced_entry.py --worker-tag w10_native --warmup 10 --mode native --seeds 2024 2025 2026 2027 2028 2029
python tdsc_audit/job10_pretrain_phase_and_forced_entry.py --worker-tag w30_native --warmup 30 --mode native --seeds 2024 2025 2026 2027 2028 2029
python tdsc_audit/job10_pretrain_phase_and_forced_entry.py --worker-tag w30_entry_k8 --warmup 30 --mode forced_entry --entry-rounds 8 --seeds 2024 2025 2026 2027 2028 2029
```

All scripts report metrics as **mean ± sample standard deviation (`ddof=1`)** and log per-round update norms and cluster selections to JSONL files for independent verification.

---

## Interactive 3D & 2.8M-Dim Geometry Lab

Open [`docs/flame_geometry_lab.html`](docs/flame_geometry_lab.html) locally in any modern browser (fully offline, zero external dependencies) to explore:
- Interactive 3D tangent-space collapse (Lemma 1) and exact vs. tangent chord comparison;
- Real **2,797,610-dimensional CIFAR-10 ResNet-18** single-round snapshots (lossless 11D Gram isometric embedding, error $<10^{-14}$) demonstrating near-orthogonality, exact star-MST formation, and HDBSCAN root-cluster pruning;
- Live direction-preserving norm sliders reproducing Table II norm-matching reversals in real time.

---

## Citation

If you find this geometric audit or evaluation protocol useful, please cite:

```bibtex
@article{sun2026flameaudit,
  title={A False Sense of Security: How FLAME Collapses into a Biased Update-Norm Filter},
  author={Sun, Chuyang and Xu, Zhicheng and Chen, Sirui and Cheng, Hongbing},
  journal={arXiv preprint arXiv:2612.12487},
  year={2026},
  url={https://arxiv.org/abs/2612.12487}
}
```
