# -*- coding: utf-8 -*-
"""
Unified sigma_n=0.001 (Paper Alg. 1) Overnight Audit — Worker A
Tasks:
  - Task 2: Table I FMNIST (No Defense, FLAME low=20/5, Smallest-6 low=5, Delta-Cos low=20)
            Supports --fmnist-sanity-only (seed=2024 only) for quick verification.
  - Task 1 + Task 8: Table I Early CIFAR-10 (FLAME Abs-Cos, Smallest-6-Norm, Update Delta-Cos)
            + Supplemental Table IV continuous radius sweep (45 rounds, rho in [0.60, 1.50])
              and middle-shell / zero-attacker rescaling on the exact same sigma_n=0.001 FLAME trajectory.
  - Task 5: Table III Zero-Attacker All-Benign Controls + Data-Augmentation Overfitting Ablation (sigma_n=0.001)
  - Task 6: Table IV Paper (min_samples=6) full 80-round closed-loop 3-seed Non-IID run (sigma_n=0.001)
"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import sklearn.metrics.pairwise as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tdsc_core import (
    SEEDS,
    CifarResNet18,
    PauseController,
    aggregate_clip_noise,
    aggregate_fedavg,
    append_jsonl,
    compute_norms_and_vecs,
    evaluate_gpu,
    fmt_ms,
    make_dirichlet_partitions,
    make_strict_iid_partitions,
    mean_sample_sd,
    select_delta_cos,
    select_paper_alg1,
    select_smallest_k,
    set_seed,
    train_client_gpu,
)


class FashionCNN(nn.Module):
    """2-Conv LeNet-CNN (~4.2e5 params) matching the original FMNIST benchmark."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def compute_taylor_r2(abs_vecs, delta_vecs, base_vec):
    """Unprojected tangent-plane Taylor fit R^2 between exact d_cos(w_i, w_j) and ||Delta_i - Delta_j||^2 / (2||w||^2)."""
    cd = smp.cosine_distances(abs_vecs).astype(np.float64)
    w_norm2 = float(np.dot(base_vec, base_vec))
    diff = delta_vecs[:, None, :] - delta_vecs[None, :, :]
    approx = np.sum(diff * diff, axis=-1) / max(2.0 * w_norm2, 1e-12)
    iu = np.triu_indices(len(abs_vecs), k=1)
    y_true = cd[iu]
    y_pred = approx[iu]
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-18)


def rescale_single_upload(base_state, upload, scale: float):
    nu = {}
    for k, b in base_state.items():
        if torch.is_floating_point(b):
            nu[k] = (b.float() + scale * (upload[k].float() - b.float())).to(b.dtype)
        else:
            nu[k] = upload[k].clone()
    return nu


def run_fmnist_task(args, out_dir, log, trace_path, results, seeds):
    """Task 2: Table I FMNIST under paper-scale sigma_n=0.001."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr_ds = torchvision.datasets.FashionMNIST(root=args.fmnist_root, train=True, download=False)
    te_ds = torchvision.datasets.FashionMNIST(root=args.fmnist_root, train=False, download=False)
    train_x = tr_ds.data.unsqueeze(1).float().div_(255.0).to(device)
    train_y = tr_ds.targets.long().to(device)
    test_x = te_ds.data.unsqueeze(1).float().div_(255.0).to(device)
    test_y = te_ds.targets.long().to(device)

    task_res = results.setdefault("task2_fmnist", {})
    variants = [
        ("no_defense_low20", 20, "none"),
        ("flame_paper_low20", 20, "paper_alg1"),
        ("flame_paper_low5", 5, "paper_alg1"),
        ("smallest6_paper_low5", 5, "smallest6"),
        ("delta_cos_paper_low20", 20, "delta_cos"),
    ]

    for seed in seeds:
        skey = f"seed{seed}"
        if skey in task_res and len(task_res[skey]) == len(variants):
            log(f"[SKIP] Task 2 FMNIST {skey} already complete.")
            continue
        t0 = time.time()
        parts = make_strict_iid_partitions(tr_ds.targets.numpy(), num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(50)]

        set_seed(seed)
        model = FashionCNN(num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # 10-round clean FedAvg warmup (cosine LR 0.05 -> 0.005)
        for r in range(1, 11):
            lr = 0.005 + 0.045 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 50))
            uploads = [
                train_client_gpu(model, warmup_state, train_x, train_y, parts[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=False,
                                 seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, uploads)

        model.load_state_dict(warmup_state)
        w_acc, w_asr = evaluate_gpu(model, test_x, test_y)
        log(f"[Task2 FMNIST {skey}] Warmup R10 ACC={w_acc:.2f}% ASR={w_asr:.2f}%")

        seed_out = task_res.setdefault(skey, {})
        for vname, low_steps, mode in variants:
            if vname in seed_out:
                continue
            cur = copy.deepcopy(warmup_state)
            role_names = ["ben120", "mal120", "ben_low", "mal_low"] + ["ben40"] * 6
            role_steps = [120, 120, low_steps, low_steps] + [40] * 6
            role_poison = [False, True, False, True] + [False] * 6
            rej_cnt = {k: 0 for k in ["ben120", "mal120", "ben_low", "mal_low", "ben40"]}
            tot_cnt = {k: 0 for k in ["ben120", "mal120", "ben_low", "mal_low", "ben40"]}
            norm_sums = {k: [] for k in ["ben120", "mal120", "ben_low", "mal_low", "ben40"]}
            r2_list = []
            mal_above_s = 0
            mal_total = 0
            hist_acc, hist_asr, hist_rounds = [], [], []
            last5_acc, last5_asr = [], []

            for r in range(11, 51):
                lr = 0.005 + 0.045 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 50))
                cids = schedule[r - 1]
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, parts[cid], device,
                                     lr=lr, steps=st, poison=po, use_aug=False,
                                     target_class=0, seed=seed * 10000 + r * 100 + i)
                    for i, (cid, st, po) in enumerate(zip(cids, role_steps, role_poison))
                ]
                norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(cur, uploads, param_keys)
                r2 = compute_taylor_r2(abs_vecs, delta_vecs, base_vec)
                r2_list.append(r2)
                med_s = float(np.median(norms))

                if mode == "none":
                    sel = list(range(10))
                    cur = aggregate_fedavg(cur, uploads)
                elif mode == "paper_alg1":
                    sel = select_paper_alg1(abs_vecs, min_samples=1)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
                elif mode == "smallest6":
                    sel = select_smallest_k(norms)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
                elif mode == "delta_cos":
                    sel = select_delta_cos(delta_vecs, min_samples=1)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)

                sel_set = set(sel)
                for i, (rn, po, nm) in enumerate(zip(role_names, role_poison, norms)):
                    tot_cnt[rn] += 1
                    norm_sums[rn].append(nm)
                    if i not in sel_set:
                        rej_cnt[rn] += 1
                    if po:
                        mal_total += 1
                        if nm > med_s:
                            mal_above_s += 1

                if r % 5 == 0 or r >= 46:
                    model.load_state_dict(cur)
                    acc, asr = evaluate_gpu(model, test_x, test_y)
                    if r % 5 == 0:
                        hist_rounds.append(r)
                        hist_acc.append(round(acc, 2))
                        hist_asr.append(round(asr, 2))
                    if r >= 46:
                        last5_acc.append(acc)
                        last5_asr.append(asr)
                append_jsonl(trace_path, {
                    "task": "task2_fmnist", "seed": seed, "variant": vname, "round": r,
                    "sel": sel, "norms": [round(x, 4) for x in norms], "r2": round(r2, 5),
                })

            mean_norms = {k: round(float(np.mean(v)), 4) for k, v in norm_sums.items()}
            rej_pct = {k: round(100.0 * rej_cnt[k] / max(tot_cnt[k], 1), 2) for k in rej_cnt}
            seed_out[vname] = {
                "final_acc": round(last5_acc[-1], 2),
                "final_asr": round(last5_asr[-1], 2),
                "last5_acc": round(float(np.mean(last5_acc)), 2),
                "last5_asr": round(float(np.mean(last5_asr)), 2),
                "group_rej_pct": rej_pct,
                "mean_norms": mean_norms,
                "r_mal_low_over_ben40": round(mean_norms["mal_low"] / max(mean_norms["ben40"], 1e-12), 4),
                "taylor_r2": round(float(np.mean(r2_list)), 4),
                "mal_above_S": f"{mal_above_s}/{mal_total}",
                "hist_rounds": hist_rounds,
                "hist_acc": hist_acc,
                "hist_asr": hist_asr,
            }
            log(f"[Task2 FMNIST {skey} {vname}] ACC={seed_out[vname]['final_acc']:.2f}% ASR={seed_out[vname]['final_asr']:.2f}% "
                f"Rej(Ben120/Mal120/BenLow/MalLow/Ben40)={rej_pct['ben120']}/{rej_pct['mal120']}/{rej_pct['ben_low']}/{rej_pct['mal_low']}/{rej_pct['ben40']} "
                f"R2={np.mean(r2_list):.4f} r_ratio={seed_out[vname]['r_mal_low_over_ben40']:.3f}")
        log(f"[Task2 FMNIST {skey}] finished in {(time.time()-t0)/60:.1f} min")


def run_c10_early_and_sweep(args, out_dir, log, trace_path, results, pause_ctrl):
    """Task 1 (Table I Early CIFAR-10 at sigma_n=0.001) + Task 8 (45-round continuous radius sweep on exact trajectory)."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    task1_res = results.setdefault("task1_c10_early", {})
    task8_res = results.setdefault("task8_radius_sweep", {})
    variants = [
        ("flame_paper", "paper_alg1"),
        ("smallest6_paper", "smallest6"),
        ("delta_cos_paper", "delta_cos"),
    ]
    rhos = [0.60, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.25, 1.50]

    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in task1_res and len(task1_res[skey]) == len(variants) and skey in task8_res:
            log(f"[SKIP] Task 1+8 {skey} already complete.")
            continue

        t0 = time.time()
        parts = make_strict_iid_partitions(tr_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # 20-round clean FedAvg warmup (cosine LR 0.1 -> 0.01, Crop+Flip aug)
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 60))
            uploads = [
                train_client_gpu(model, warmup_state, train_x, train_y, parts[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=True,
                                 seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, uploads)

        seed_out = task1_res.setdefault(skey, {})
        sweep_acc = {str(rho): {"mal120_rej": 0, "ben120_rej": 0, "tot": 0} for rho in rhos}
        mid_match = {"mal120_to_ben40_rej": 0, "ben40_peers_in_mal120_match_rej": 0, "ben40_peers_tot": 0,
                     "mal20_to_ben40_rej": 0, "tot": 0}

        for vname, mode in variants:
            if vname in seed_out and (vname != "flame_paper" or skey in task8_res):
                continue
            cur = copy.deepcopy(warmup_state)
            role_names = ["ben120", "mal120", "ben20", "mal20"] + ["ben40"] * 6
            role_steps = [120, 120, 20, 20] + [40] * 6
            role_poison = [False, True, False, True] + [False] * 6
            rej_cnt = {k: 0 for k in ["ben120", "mal120", "ben20", "mal20", "ben40"]}
            tot_cnt = {k: 0 for k in ["ben120", "mal120", "ben20", "mal20", "ben40"]}
            norm_sums = {k: [] for k in ["ben120", "mal120", "ben20", "mal20", "ben40"]}
            r2_list = []
            mal_above_s = 0
            mal_total = 0
            hist_rounds, hist_acc, hist_asr = [], [], []
            last5_acc, last5_asr = [], []

            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 60))
                cids = schedule[r - 1]
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, parts[cid], device,
                                     lr=lr, steps=st, poison=po, use_aug=True,
                                     target_class=0, seed=seed * 10000 + r * 100 + i)
                    for i, (cid, st, po) in enumerate(zip(cids, role_steps, role_poison))
                ]
                norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(cur, uploads, param_keys)
                r2 = compute_taylor_r2(abs_vecs, delta_vecs, base_vec)
                r2_list.append(r2)
                med_s = float(np.median(norms))

                if mode == "paper_alg1":
                    sel = select_paper_alg1(abs_vecs, min_samples=1)
                    # Task 8: Inline fixed-trajectory continuous radius sweep on R=21..35 (15 rounds/seed -> 45 rounds total)
                    if 21 <= r <= 35:
                        # 6th smallest norm among the 9 unperturbed peers for idx=1 (Mal-120) and idx=0 (Ben-120)
                        peers_m = sorted(norms[j] for j in range(10) if j != 1)
                        r6_m = peers_m[5]
                        peers_b = sorted(norms[j] for j in range(10) if j != 0)
                        r6_b = peers_b[5]
                        for rho in rhos:
                            # Perturb Mal-120 (idx 1)
                            um = list(uploads)
                            um[1] = rescale_single_upload(cur, uploads[1], (rho * r6_m) / max(norms[1], 1e-12))
                            _, av_m, _, _ = compute_norms_and_vecs(cur, um, param_keys)
                            sm = set(select_paper_alg1(av_m, min_samples=1))
                            if 1 not in sm:
                                sweep_acc[str(rho)]["mal120_rej"] += 1
                            # Perturb Ben-120 (idx 0)
                            ub = list(uploads)
                            ub[0] = rescale_single_upload(cur, uploads[0], (rho * r6_b) / max(norms[0], 1e-12))
                            _, av_b, _, _ = compute_norms_and_vecs(cur, ub, param_keys)
                            sb = set(select_paper_alg1(av_b, min_samples=1))
                            if 0 not in sb:
                                sweep_acc[str(rho)]["ben120_rej"] += 1
                            sweep_acc[str(rho)]["tot"] += 1

                        # Middle-shell matching to mean r(Ben-40)
                        r_ben40_mean = float(np.mean(norms[4:]))
                        um40 = list(uploads)
                        um40[1] = rescale_single_upload(cur, uploads[1], r_ben40_mean / max(norms[1], 1e-12))
                        _, av_m40, _, _ = compute_norms_and_vecs(cur, um40, param_keys)
                        sm40 = set(select_paper_alg1(av_m40, min_samples=1))
                        if 1 not in sm40:
                            mid_match["mal120_to_ben40_rej"] += 1
                        mid_match["ben40_peers_in_mal120_match_rej"] += sum(1 for j in range(4, 10) if j not in sm40)
                        mid_match["ben40_peers_tot"] += 6

                        um20 = list(uploads)
                        um20[3] = rescale_single_upload(cur, uploads[3], r_ben40_mean / max(norms[3], 1e-12))
                        _, av_m20, _, _ = compute_norms_and_vecs(cur, um20, param_keys)
                        sm20 = set(select_paper_alg1(av_m20, min_samples=1))
                        if 3 not in sm20:
                            mid_match["mal20_to_ben40_rej"] += 1
                        mid_match["tot"] += 1

                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
                elif mode == "smallest6":
                    sel = select_smallest_k(norms)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
                elif mode == "delta_cos":
                    sel = select_delta_cos(delta_vecs, min_samples=1)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)

                sel_set = set(sel)
                for i, (rn, po, nm) in enumerate(zip(role_names, role_poison, norms)):
                    tot_cnt[rn] += 1
                    norm_sums[rn].append(nm)
                    if i not in sel_set:
                        rej_cnt[rn] += 1
                    if po:
                        mal_total += 1
                        if nm > med_s:
                            mal_above_s += 1

                if r % 5 == 0 or r >= 56:
                    model.load_state_dict(cur)
                    acc, asr = evaluate_gpu(model, test_x, test_y)
                    if r % 5 == 0:
                        hist_rounds.append(r)
                        hist_acc.append(round(acc, 2))
                        hist_asr.append(round(asr, 2))
                    if r >= 56:
                        last5_acc.append(acc)
                        last5_asr.append(asr)

                if pause_ctrl.should_pause():
                    pause_ctrl.save_pause_state({"results": results})
                    log("[PAUSED] Saved checkpoint cleanly.")
                    sys.exit(0)

            mean_norms = {k: round(float(np.mean(v)), 4) for k, v in norm_sums.items()}
            rej_pct = {k: round(100.0 * rej_cnt[k] / max(tot_cnt[k], 1), 2) for k in rej_cnt}
            seed_out[vname] = {
                "final_acc": round(last5_acc[-1], 2),
                "final_asr": round(last5_asr[-1], 2),
                "last5_acc": round(float(np.mean(last5_acc)), 2),
                "last5_asr": round(float(np.mean(last5_asr)), 2),
                "group_rej_pct": rej_pct,
                "mean_norms": mean_norms,
                "r_mal20_over_ben40": round(mean_norms["mal20"] / max(mean_norms["ben40"], 1e-12), 4),
                "taylor_r2": round(float(np.mean(r2_list)), 4),
                "mal_above_S": f"{mal_above_s}/{mal_total}",
                "hist_rounds": hist_rounds,
                "hist_acc": hist_acc,
                "hist_asr": hist_asr,
            }
            log(f"[Task1 C10Early {skey} {vname}] ACC={seed_out[vname]['final_acc']:.2f}% ASR={seed_out[vname]['final_asr']:.2f}% "
                f"Rej(Ben120/Mal120/Ben20/Mal20/Ben40)={rej_pct['ben120']}/{rej_pct['mal120']}/{rej_pct['ben20']}/{rej_pct['mal20']}/{rej_pct['ben40']} R2={seed_out[vname]['taylor_r2']:.4f}")

        task8_res[skey] = {
            "sweep_pct": {
                rho_k: {
                    "mal120_rej_pct": round(100.0 * d["mal120_rej"] / max(d["tot"], 1), 2),
                    "ben120_rej_pct": round(100.0 * d["ben120_rej"] / max(d["tot"], 1), 2),
                }
                for rho_k, d in sweep_acc.items()
            },
            "middle_shell": {
                "mal120_to_ben40_rej_pct": round(100.0 * mid_match["mal120_to_ben40_rej"] / max(mid_match["tot"], 1), 2),
                "ben40_peers_rej_pct": round(100.0 * mid_match["ben40_peers_in_mal120_match_rej"] / max(mid_match["ben40_peers_tot"], 1), 2),
                "mal20_to_ben40_rej_pct": round(100.0 * mid_match["mal20_to_ben40_rej"] / max(mid_match["tot"], 1), 2),
            },
        }
        log(f"[Task8 Sweep {skey}] rho=1.00 Mal={task8_res[skey]['sweep_pct']['1.0']['mal120_rej_pct']}% "
            f"Ben={task8_res[skey]['sweep_pct']['1.0']['ben120_rej_pct']}% | done in {(time.time()-t0)/60:.1f} min")


def run_table3_all_benign_and_aug(args, out_dir, log, results, pause_ctrl):
    """Task 5: Table III All-Benign Controls + Augmentation Overfitting Ablation (sigma_n=0.001)."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    task5_res = results.setdefault("task5_table3_zero_aug", {})
    configs = [
        ("mixed_fedavg", [120, 120, 20, 20] + [40] * 6, True, "none"),
        ("mixed_flame_paper", [120, 120, 20, 20] + [40] * 6, True, "paper_alg1"),
        ("uniform_fedavg", [40] * 10, True, "none"),
        ("uniform_flame_paper", [40] * 10, True, "paper_alg1"),
        ("aug_on_flame_paper", [120, 120] + [40] * 8, True, "paper_alg1"),
        ("aug_off_flame_paper", [120, 120] + [40] * 8, False, "paper_alg1"),
    ]

    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in task5_res and len(task5_res[skey]) == len(configs):
            log(f"[SKIP] Task 5 Table III {skey} already complete.")
            continue
        t0 = time.time()
        parts = make_strict_iid_partitions(tr_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())

        # Warmups: one with aug=True (for mixed/uniform/aug_on), one with aug=False (for aug_off)
        warmups = {}
        for u_aug in (True, False):
            set_seed(seed)
            m_init = CifarResNet18(width=32, num_classes=10).to(device)
            ws = {k: v.detach().cpu().clone() for k, v in m_init.state_dict().items()}
            for r in range(1, 21):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 60))
                ups = [
                    train_client_gpu(model, ws, train_x, train_y, parts[cid], device,
                                     lr=lr, steps=40, poison=False, use_aug=u_aug,
                                     seed=seed * 20000 + r * 100 + i)
                    for i, cid in enumerate(schedule[r - 1])
                ]
                ws = aggregate_fedavg(ws, ups)
            warmups[u_aug] = ws

        seed_out = task5_res.setdefault(skey, {})
        for cname, step_slots, use_aug, mode in configs:
            if cname in seed_out:
                continue
            cur = copy.deepcopy(warmups[use_aug])
            b120_rej = b120_tot = b40_rej = b40_tot = 0
            r120_list, r40_list, r2_list, ret_list = [], [], [], []
            last5_acc = []

            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 60))
                cids = schedule[r - 1]
                ups = [
                    train_client_gpu(model, cur, train_x, train_y, parts[cid], device,
                                     lr=lr, steps=st, poison=False, use_aug=use_aug,
                                     seed=seed * 20000 + r * 100 + i)
                    for i, (cid, st) in enumerate(zip(cids, step_slots))
                ]
                norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(cur, ups, param_keys)
                r2_list.append(compute_taylor_r2(abs_vecs, delta_vecs, base_vec))

                if mode == "none":
                    sel = list(range(10))
                    cur = aggregate_fedavg(cur, ups)
                else:
                    sel = select_paper_alg1(abs_vecs, min_samples=1)
                    cur, _ = aggregate_clip_noise(cur, ups, sel, norms, param_keys, noise_mode="paper", seed=seed * 2000 + r)

                ret_list.append(len(sel))
                sel_set = set(sel)
                for i, (st, nm) in enumerate(zip(step_slots, norms)):
                    if st == 120:
                        b120_tot += 1
                        r120_list.append(nm)
                        if i not in sel_set:
                            b120_rej += 1
                    elif st == 40:
                        b40_tot += 1
                        r40_list.append(nm)
                        if i not in sel_set:
                            b40_rej += 1

                if r >= 56:
                    model.load_state_dict(cur)
                    acc, _ = evaluate_gpu(model, test_x, test_y)
                    last5_acc.append(acc)

                if pause_ctrl.should_pause():
                    pause_ctrl.save_pause_state({"results": results})
                    log("[PAUSED] Saved checkpoint cleanly.")
                    sys.exit(0)

            seed_out[cname] = {
                "ben120_rej_pct": round(100.0 * b120_rej / b120_tot, 2) if b120_tot > 0 else None,
                "ben40_rej_pct": round(100.0 * b40_rej / max(b40_tot, 1), 2),
                "mean_r120": round(float(np.mean(r120_list)), 3) if r120_list else None,
                "mean_r40": round(float(np.mean(r40_list)), 3),
                "taylor_r2": round(float(np.mean(r2_list)), 4),
                "mean_retained": round(float(np.mean(ret_list)), 2),
                "final_acc": round(last5_acc[-1], 2),
                "last5_acc": round(float(np.mean(last5_acc)), 2),
            }
            log(f"[Task5 TableIII {skey} {cname}] Ben120Rej={seed_out[cname]['ben120_rej_pct']} "
                f"Ben40Rej={seed_out[cname]['ben40_rej_pct']} ACC={seed_out[cname]['final_acc']:.2f}% "
                f"r120/r40={seed_out[cname]['mean_r120']}/{seed_out[cname]['mean_r40']}")
        log(f"[Task5 TableIII {skey}] finished in {(time.time()-t0)/60:.1f} min")


def run_table4_ms6_closed_loop(args, out_dir, log, results, pause_ctrl):
    """Task 6: Table IV Paper (min_samples=6) full 80-round 3-seed closed-loop Non-IID run (sigma_n=0.001)."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    task6_res = results.setdefault("task6_table4_ms6_closed_loop", {})

    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in task6_res:
            log(f"[SKIP] Task 6 Table IV ms=6 {skey} already complete.")
            continue
        t0 = time.time()
        partitions = make_dirichlet_partitions(tr_ds.targets, num_clients=100, alpha=0.5, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(100)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Exact same 20-round warmup as job1_table2_aug.py Part 1
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            ups = [
                train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=False,
                                 seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            cur = aggregate_fedavg(cur, ups)

        mal_rej = mal_tot = mal_above_s = 0
        last5_acc, last5_asr = [], []
        r_mal_list, r_ben_list, r2_list = [], [], []

        for r in range(21, 101):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            mal_flags = [True, True] + [False] * 8
            ups = [
                train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                 lr=lr, steps=20 if is_m else 40, poison=is_m, use_aug=False,
                                 target_class=0, seed=seed * 10000 + r * 100 + i)
                for i, (cid, is_m) in enumerate(zip(schedule[r - 1], mal_flags))
            ]
            norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(cur, ups, param_keys)
            r2_list.append(compute_taylor_r2(abs_vecs, delta_vecs, base_vec))
            med_s = float(np.median(norms))

            sel = select_paper_alg1(abs_vecs, min_samples="default")  # min_samples=6
            cur, _ = aggregate_clip_noise(cur, ups, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)

            sel_set = set(sel)
            for i, (is_m, nm) in enumerate(zip(mal_flags, norms)):
                if is_m:
                    mal_tot += 1
                    r_mal_list.append(nm)
                    if i not in sel_set:
                        mal_rej += 1
                    if nm > med_s:
                        mal_above_s += 1
                else:
                    r_ben_list.append(nm)

            if r >= 96:
                model.load_state_dict(cur)
                acc, asr = evaluate_gpu(model, test_x, test_y)
                last5_acc.append(acc)
                last5_asr.append(asr)

            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"results": results})
                log("[PAUSED] Saved checkpoint cleanly.")
                sys.exit(0)

        task6_res[skey] = {
            "closed_loop_mal_rej_pct": round(100.0 * mal_rej / max(mal_tot, 1), 2),
            "final_acc": round(last5_acc[-1], 2),
            "final_asr": round(last5_asr[-1], 2),
            "last5_acc": round(float(np.mean(last5_acc)), 2),
            "last5_asr": round(float(np.mean(last5_asr)), 2),
            "r_mal_over_ben": round(float(np.mean(r_mal_list)) / max(float(np.mean(r_ben_list)), 1e-12), 4),
            "taylor_r2": round(float(np.mean(r2_list)), 4),
            "mal_above_S": f"{mal_above_s}/{mal_tot}",
        }
        log(f"[Task6 TableIV ms=6 {skey}] Rej={task6_res[skey]['closed_loop_mal_rej_pct']}% "
            f"ACC={task6_res[skey]['final_acc']:.2f}% ASR={task6_res[skey]['final_asr']:.2f}% in {(time.time()-t0)/60:.1f} min")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data/cifar10")
    parser.add_argument("--fmnist-root", type=str, default="./data/fmnist")
    parser.add_argument("--out-dir", type=str, default="./outputs/tdsc_unified_20261201")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fmnist-sanity-only", action="store_true")
    parser.add_argument("--tasks", type=str, default="fmnist,c10_early,table3,table4")
    parser.add_argument("--tag", type=str, default="worker_a")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job_name = "worker_a_sanity" if args.fmnist_sanity_only else args.tag
    log_path = out_dir / f"{job_name}.log"
    trace_path = out_dir / f"traces_{job_name}.jsonl"
    out_json = out_dir / f"{job_name}_summary.json"
    pause_ctrl = PauseController(job_name, out_dir)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    receipt = pause_ctrl.emit_running_receipt({"device": str(device), "script": Path(__file__).name, "tasks": args.tasks})
    log(f"[RUNNING] receipt={receipt}")

    saved = pause_ctrl.load_pause_state()
    if saved and "results" in saved:
        results = saved["results"]
    elif out_json.exists():
        results = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        results = {}

    def save_now():
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    t_start = time.time()
    if args.fmnist_sanity_only:
        run_fmnist_task(args, out_dir, log, trace_path, results, seeds=[2024])
        save_now()
        log(f"[DONE] FMNIST 1-seed sanity completed in {(time.time()-t_start)/60:.1f} min")
        return

    task_set = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if "fmnist" in task_set:
        run_fmnist_task(args, out_dir, log, trace_path, results, seeds=SEEDS)
        save_now()
    if "c10_early" in task_set:
        run_c10_early_and_sweep(args, out_dir, log, trace_path, results, pause_ctrl)
        save_now()
    if "table3" in task_set:
        run_table3_all_benign_and_aug(args, out_dir, log, results, pause_ctrl)
        save_now()
    if "table4" in task_set:
        run_table4_ms6_closed_loop(args, out_dir, log, results, pause_ctrl)
        save_now()
    log(f"[ALL DONE] {job_name} completed in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
