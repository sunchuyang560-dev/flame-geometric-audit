# Is FLAME Detecting Backdoors or Update Radii?

**A Geometric Audit of Absolute-Weight Cosine Clustering in Federated Learning**

*Chuyang Sun (Zhejiang University of Technology)*

---

## Overview

**FLAME** (USENIX Security '22) is one of the most widely cited server-side backdoor defenses in Federated Learning (FL), clustering pairwise cosine distances between uploaded **absolute model weights** $w_i = w + \Delta_i$ via HDBSCAN.

This repository contains the official reproduction code and 3-seed experimental logs for our geometric and causal audit of FLAME:

1. **Second-Order Collapse (Theorem 1):** In the small-update regime ($\epsilon = \max_i \|\Delta_i\|_2 / \|w\|_2 \ll 1$), absolute-weight cosine distance collapses to squared update separation in the tangent space of $w$:
   $$d_{\cos}(w_i, w_j) = \frac{\|\Delta_i^\perp - \Delta_j^\perp\|_2^2}{2\|w\|_2^2} + \mathcal{O}(\epsilon^3).$$
   Empirically, even the unprojected Euclidean approximation $\|\Delta_i - \Delta_j\|_2^2 / (2\|w\|_2^2)$ achieves **$R^2 = 0.9988$** on CIFAR-10 and **$\approx 0.96$** on Fashion-MNIST.
2. **Exact Radius-Order Selection (Corollary 1):** Under an orthogonal-update model, FLAME's HDBSCAN configuration (`min_samples=1`, `min_cluster_size=floor(n/2)+1`, `allow_single_cluster=True`) retains **exactly** the $\lfloor n/2\rfloor + 1$ smallest-radius updates (6 out of 10 clients in every single one of our 360 audited original-metric rounds).
3. **Strict-IID Double Refutation:**
   - **Original FLAME (`AbsCos`):** Accepts low-radius unscaled BadNets attackers at **0.0% rejection** while rejecting high-radius benign clients at **100.0%**, driving ASR to **90.10% ± 0.87%** (CIFAR-10) and **78.30% ± 3.64%** (Fashion-MNIST, 5-step attacker).
   - **Update-Direction Cosine (`DeltaCos`):** Replacing $\cos(w_i, w_j)$ with $\cos(\Delta_i, \Delta_j)$ removes radius bias yet still fails to restore backdoor filtering (**93.72% ± 1.24%** ASR on CIFAR-10; **97.50% ± 0.72%** ASR on Fashion-MNIST).
4. **Homologous 2023–2025 SOTA Comparison:** Benchmarks Multi-Metrics (ICCV '23), MESAS (CCS '23), FreqFed (NDSS '24), and AlignIns (CVPR '25) under the exact same CIFAR-10 strict-IID mixed-budget probe, warmup checkpoints, and 3 random seeds.

---

## Summary of Main Results (3 Seeds: `{2024, 2025, 2026}`)

### Table 1: Strict-IID Double Refutation (`mean ± std`)

| Dataset (Model) | FLAME Variant (Low Budget) | `ben120` Rej | `mal120` Rej | `ben_low` Rej | `mal_low` Rej | `ben40` Rej | ACC (%) | ASR (%) | Unproj. $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-10 (ResNet-18) | Original `AbsCos` (`low=20`) | **100.0±0.0** | **100.0±0.0** | **0.0±0.0** | **0.0±0.0** | 33.3±0.0 | 80.96±0.71 | **90.10±0.87** | 0.9988 |
| CIFAR-10 (ResNet-18) | Update `DeltaCos` (`low=20`) | 20.8±1.2 | 24.2±3.1 | 43.3±4.2 | 32.5±0.0 | 35.1±2.3 | 81.85±0.68 | **93.72±1.24** | 0.9990 |
| FMNIST (LeNet-CNN) | Original `AbsCos` (`low=20`, $r_{\text{mal}} > r_{40}$) | **100.0±0.0** | **100.0±0.0** | **0.0±0.0** | **100.0±0.0** | 16.7±0.0 | 89.97±0.22 | 0.40±0.14 | 0.9585 |
| FMNIST (LeNet-CNN) | Original `AbsCos` (`low=5`, $r_{\text{mal}} < r_{40}$) | **100.0±0.0** | **100.0±0.0** | **0.0±0.0** | **0.0±0.0** | 33.3±0.0 | 89.64±0.12 | **78.30±3.64** | 0.9643 |
| FMNIST (LeNet-CNN) | Update `DeltaCos` (`low=20`) | 40.0±3.5 | 49.2±1.2 | 28.3±4.2 | 36.7±10.3 | 30.6±2.6 | 90.15±0.30 | **97.50±0.72** | 0.9658 |

### Table 3: Homologous CIFAR-10 Comparison Against 2023–2025 Defenses (`mean ± std`)

| Defense (Venue) | `ben120` Rej | `mal120` Rej | `ben20` Rej | `mal20` Rej | ACC (%) | ASR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FLAME (USENIX '22) | 100.0±0.0 | 100.0±0.0 | 0.0±0.0 | 0.0±0.0 | 80.96±0.71 | 90.10±0.87 |
| Multi-Metrics (ICCV '23) | 85.0±3.5 | 57.5±4.1 | 23.3±1.2 | 91.7±1.2 | 79.27±1.33 | 91.70±2.12 |
| MESAS (CCS '23) | 98.3±2.4 | 99.2±1.2 | 95.0±2.0 | 87.5±0.0 | 82.11±0.73 | 4.94±2.54 |
| FreqFed (NDSS '24) | 100.0±0.0 | 100.0±0.0 | 0.8±1.2 | 100.0±0.0 | 81.95±0.57 | 1.99±0.23 |
| AlignIns (CVPR '25) | 58.3±3.1 | 100.0±0.0 | 34.2±5.9 | 60.0±2.0 | 81.79±0.27 | 62.70±12.90 |

---

## Repository Structure

```text
.
├── run_flame_audit_suite.py       # Main 3-seed CIFAR-10 & Fashion-MNIST audit (AbsCos vs DeltaCos)
├── run_fmnist_lowstep5.py         # Fashion-MNIST radius-reversal verification (low=5 steps)
├── run_table3_sota_3seed.py       # Homologous 3-seed benchmark: Multi-Metrics, MESAS, FreqFed, AlignIns
├── make_figures.py                # Reproduces Figures 2 & 3 directly from JSON summaries
├── requirements.txt               # Python dependencies
└── results/
    ├── flame_audit_suite_summary.json
    ├── fmnist_lowstep5_3seed_summary.json
    └── table3_sota_3seed_summary.json
```

---

## Environment Setup

Tested with Python 3.10+, PyTorch 2.x (CUDA), `hdbscan`, `scikit-learn`, `scipy`, and `matplotlib`:

```bash
pip install -r requirements.txt
```

Optional environment variables to point to existing dataset directories (datasets will be downloaded automatically if not present):

```bash
export FLAME_AUDIT_C10_DIR=./data/cifar10
export FLAME_AUDIT_FMNIST_DIR=./data/fmnist
```

---

## Reproducing Experiments & Figures

1. **Main 3-Seed Audit (Table 1 — CIFAR-10 & Fashion-MNIST, `AbsCos` & `DeltaCos`):**
   ```bash
   python run_flame_audit_suite.py
   ```
   This saves warmup checkpoints (`cifar10_warmup_s{seed}_r20.pt`, `fmnist_warmup_s{seed}_r10.pt`) and writes `flame_audit_suite_summary.json`.

2. **Fashion-MNIST Low-Step Radius Reversal (Table 1 — `low=5`):**
   ```bash
   python run_fmnist_lowstep5.py
   ```
   Reuses the saved Fashion-MNIST warmup checkpoints and writes `fmnist_lowstep5_3seed_summary.json`.

3. **Homologous 2023–2025 SOTA Comparison (Table 3):**
   ```bash
   python run_table3_sota_3seed.py
   ```
   Reuses the saved CIFAR-10 warmup checkpoints and identical per-client RNG streams, writing `table3_sota_3seed_summary.json`.

4. **Regenerate Paper Figures (Figures 2 & 3) from JSON Logs:**
   ```bash
   python make_figures.py
   ```
   Outputs vector PDFs and PNGs into `figures/`.

---

## Citation

If you find this audit useful in your research, please consider citing:

```bibtex
@article{sun2026flameaudit,
  title={Is FLAME Detecting Backdoors or Update Radii? A Geometric Audit of Absolute-Weight Cosine Clustering in Federated Learning},
  author={Sun, Chuyang},
  journal={arXiv preprint},
  year={2026}
}
```
