# Is FLAME Detecting Backdoors or Update Radii?

**Official Reproduction Code & 3-Seed Experimental Logs**

*Chuyang Sun (Zhejiang University of Technology)*

---

## Overview

**FLAME** (USENIX Security '22) is one of the most widely used server-side backdoor defenses in Federated Learning (FL), filtering client uploads by clustering pairwise cosine distances between uploaded **full model weights** $w_i = w + \Delta_i$ via HDBSCAN.

This repository provides self-contained, single-GPU reproduction scripts and 3-seed JSON logs for our geometric and causal audit of FLAME:

1. **Second-Order Collapse (Theorem 1):** When single-round updates are small relative to the global model ($\epsilon = \max_i \|\Delta_i\|_2 / \|w\|_2 \ll 1$), absolute-weight cosine distance collapses to squared update separation in the tangent space of $w$:
   $$d_{\cos}(w_i, w_j) = \frac{\|\Delta_i^\perp - \Delta_j^\perp\|_2^2}{2\|w\|_2^2} + \mathcal{O}(\epsilon^3).$$
   Empirically, even the unprojected Euclidean approximation $\|\Delta_i - \Delta_j\|_2^2 / (2\|w\|_2^2)$ achieves **$R^2 = 0.9988$** on CIFAR-10 and **$\approx 0.96$** on Fashion-MNIST.
2. **Exact Radius-Order Selection (Corollary 1):** Under an orthogonal-update model, FLAME's HDBSCAN configuration (`min_samples=1`, `min_cluster_size=floor(n/2)+1`, `allow_single_cluster=True`) retains **exactly** the $\lfloor n/2\rfloor + 1$ smallest-radius updates (6 out of 10 clients in all 360 original-metric attack rounds and all 120 all-benign control rounds).
3. **Strict-IID Double Refutation & Zero-Attacker Control:**
   - **Original FLAME (`AbsCos`):** Accepts low-radius unscaled BadNets attackers at **0.0% rejection** while rejecting high-radius benign clients at **100.0%**, driving ASR to **90.10% ± 0.87%** (CIFAR-10) and **78.30% ± 3.64%** (Fashion-MNIST, 5-step low-budget probes).
   - **Zero-Attacker All-Benign Control:** Even with **0% attackers** (`2×ben120 + 2×ben20 + 6×ben40` across 3 seeds, 120 rounds), FLAME still rejects **240/240 (100.0%)** honest `ben120` uploads and accepts **240/240 (0.0% rejection)** `ben20` uploads.
   - **Update-Vector Cosine (`DeltaCos`):** Switching to $\cos(\Delta_i, \Delta_j)$ removes radius bias yet fails to restore backdoor filtering (**93.72% ± 1.24%** ASR on CIFAR-10; **97.50% ± 0.72%** ASR on Fashion-MNIST).
4. **Homologous 2023–2025 SOTA Comparison:** Benchmarks Multi-Metrics (ICCV '23), MESAS (CCS '23), FreqFed (NDSS '24), and AlignIns (CVPR '25) under the exact same CIFAR-10 strict-IID mixed-budget probe, warmup checkpoints, and 3 random seeds.

---

## Summary of Main Results (3 Seeds: `{2024, 2025, 2026}`)

### Table I: Strict-IID Double Refutation (`mean ± std`)

| Dataset (Model) | FLAME Variant (Low Budget) | `ben120` Rej | `mal120` Rej | `ben_low` Rej | `mal_low` Rej | `ben40` Rej | ACC (%) | ASR (%) | Unproj. $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-10 (ResNet-18) | Original `AbsCos` (`low=20`) | **100.0±0.0** | **100.0±0.0** | **0.0±0.0** | **0.0±0.0** | 33.3±0.0 | 80.96±0.71 | **90.10±0.87** | 0.9988 |
| CIFAR-10 (ResNet-18) | Update `DeltaCos` (`low=20`) | 20.8±1.2 | 24.2±3.1 | 43.3±4.2 | 32.5±0.0 | 35.1±2.3 | 81.85±0.68 | **93.72±1.24** | 0.9990 |
| FMNIST (LeNet-CNN) | Original `AbsCos` (`low=20`, $r_{\text{mal}} > r_{40}$) | **100.0±0.0** | **100.0±0.0** | **0.0±0.0** | **100.0±0.0** | 16.7±0.0 | 89.97±0.22 | 0.40±0.14 | 0.9585 |
| FMNIST (LeNet-CNN) | Original `AbsCos` (`low=5`, $r_{\text{mal}} < r_{40}$) | **100.0±0.0** | **100.0±0.0** | **0.0±0.0** | **0.0±0.0** | 33.3±0.0 | 89.64±0.12 | **78.30±3.64** | 0.9643 |
| FMNIST (LeNet-CNN) | Update `DeltaCos` (`low=20`) | 40.0±3.5 | 49.2±1.2 | 28.3±4.2 | 36.7±10.3 | 30.6±2.6 | 90.15±0.30 | **97.50±0.72** | 0.9658 |

### All-Benign Zero-Attacker Control (CIFAR-10, 3 Seeds, 120 Rounds)

| Setting (`0% Attackers`) | `ben120` Rej | `ben20` Rej | `ben40` Rej | Exact 6/10 Accepted | ACC (%) | Unproj. $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2×ben120 + 2×ben20 + 6×ben40` | **100.0±0.0%** (`240/240`) | **0.0±0.0%** (`0/240`) | **33.3±0.0%** (`240/720`) | **120 / 120 rounds** | 81.16±0.30 | 0.9982 |

### Table III: Homologous CIFAR-10 Comparison Against 2023–2025 Defenses (`mean ± std`)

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
├── run_flame_audit_suite.py       # Table I: 3-seed CIFAR-10 & Fashion-MNIST audit (AbsCos vs. DeltaCos)
├── run_fmnist_lowstep5.py         # Table I: Fashion-MNIST low=5 radius-reversal verification
├── run_all_benign_3seed.py        # Zero-attacker all-benign 3-seed control (2x ben120, 2x ben20, 6x ben40)
├── run_table3_sota_3seed.py       # Table III: Homologous 3-seed benchmark (Multi-Metrics, MESAS, FreqFed, AlignIns)
├── make_figures.py                # Reproduces Figures 2 & 3 directly from results/*.json
├── requirements.txt               # Python dependencies
└── results/
    ├── flame_audit_suite_summary.json
    ├── fmnist_lowstep5_3seed_summary.json
    ├── all_benign_3seed_summary.json
    └── table3_sota_3seed_summary.json
```

---

## Environment & Hardware Requirements

- **OS:** Linux or Windows
- **Python:** 3.10+ (tested on Python 3.10 / 3.11)
- **GPU:** Single NVIDIA GPU with ≥ 4 GB VRAM (tested on RTX 3060 Laptop 6 GB and RTX 5070 Ti 16 GB; CPU fallback is supported but slower)
- **Core Packages:** `torch>=2.0.0`, `torchvision>=0.15.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `scikit-learn>=1.3.0`, `hdbscan>=0.8.33`, `matplotlib>=3.7.0`

### Quick Setup

```bash
git clone https://github.com/sunchuyang560-dev/flame-geometric-audit.git
cd flame-geometric-audit

# Recommended: create an isolated environment
conda create -n flame-audit python=3.10 -y
conda activate flame-audit

# Install PyTorch (CUDA) and remaining dependencies
pip install -r requirements.txt
```

CIFAR-10 and Fashion-MNIST are downloaded automatically into `./data/` on first run. To reuse existing local datasets, set:

```bash
export FLAME_AUDIT_C10_DIR=/path/to/cifar10
export FLAME_AUDIT_FMNIST_DIR=/path/to/fmnist
```

---

## Reproducing All Experiments & Figures

All scripts run single-GPU serially (`num_workers=0`) and support automatic per-seed resume if interrupted.

```bash
# 1. Main 3-seed audit (Table I: CIFAR-10 & Fashion-MNIST, AbsCos & DeltaCos)
#    Saves warmup checkpoints (cifar10_warmup_s{seed}_r20.pt, fmnist_warmup_s{seed}_r10.pt)
python run_flame_audit_suite.py

# 2. Fashion-MNIST low=5 radius reversal (Table I, reuses Fashion-MNIST warmups from Step 1)
python run_fmnist_lowstep5.py

# 3. Homologous 2023-2025 SOTA benchmark (Table III, reuses CIFAR-10 warmups from Step 1)
python run_table3_sota_3seed.py

# 4. Zero-attacker all-benign 3-seed control (self-contained)
python run_all_benign_3seed.py

# 5. Regenerate paper Figures 2 & 3 directly from results/*.json (runs in <5 seconds)
python make_figures.py
```

---

## Citation

If you find this audit useful in your research, please cite:

```bibtex
@article{sun2026flameaudit,
  title={Is FLAME Detecting Backdoors or Update Radii?},
  author={Sun, Chuyang},
  journal={Manuscript},
  year={2026}
}
```
