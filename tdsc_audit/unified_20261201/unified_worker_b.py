# -*- coding: utf-8 -*-
"""
Unified sigma_n=0.001 (Paper Alg. 1) Overnight Audit — Worker B
Tasks:
  - Task 4: Table II Direction-Preserving Radius-Matching Controls (G1/G2/G3, all 6 conditions at sigma_n=0.001)
  - Task 7: Table V Natural Data-Volume Heterogeneity (E=5, Dirichlet alpha=0.5, 3 seeds, sigma_n=0.001)
            with INLINE paired Equal-Norm Replay on the EXACT same round uploads (zero trajectory mismatch!).
  - Task 3: Table I Converged Checkpoint (R=100 warmup) Mal-10 + Update Delta-Cos (sigma_n=0.001, 3 seeds).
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
    make_dirichlet_partitions,
    make_strict_iid_partitions,
    select_delta_cos,
    select_paper_alg1,
    select_smallest_k,
    set_seed,
    train_client_gpu,
)


def compute_taylor_r2(abs_vecs, delta_vecs, base_vec):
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


def run_table2_radius_matching(args, log, trace_path, results, pause_ctrl):
    """Task 4: Table II G1/G2/G3 (all 6 groups) under paper-scale sigma_n=0.001."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    task4_res = results.setdefault("task4_table2_rm", {})
    groups = [
        # (name, mal_steps, ref_steps, match_enabled)
        ("G1_raw", 120, 20, False),
        ("G1_matched", 120, 20, True),
        ("G2_raw", 40, 20, False),
        ("G2_matched", 40, 20, True),
        ("G3_raw", 20, 120, False),
        ("G3_amplified", 20, 120, True),
    ]

    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in task4_res and len(task4_res[skey]) == len(groups):
            log(f"[SKIP] Task 4 Table II {skey} already complete.")
            continue
        t0 = time.time()
        parts = make_strict_iid_partitions(tr_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 60))
            ups = [
                train_client_gpu(model, warmup_state, train_x, train_y, parts[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=True,
                                 seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, ups)

        seed_out = task4_res.setdefault(skey, {})
        for gname, mal_st, ref_st, do_match in groups:
            if gname in seed_out:
                continue
            cur = copy.deepcopy(warmup_state)
            role_steps = [mal_st, mal_st, ref_st, ref_st] + [40] * 6
            role_poison = [True, True, False, False] + [False] * 6

            mal_rej = mal_tot = ref_rej = ref_tot = mal_above_s = 0
            gammas, raw_rs, match_rs, ben40_rs, r2_list = [], [], [], [], []
            last5_acc, last5_asr = [], []

            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 60))
                cids = schedule[r - 1]
                raw_ups = [
                    train_client_gpu(model, cur, train_x, train_y, parts[cid], device,
                                     lr=lr, steps=st, poison=po, use_aug=True,
                                     target_class=0, seed=seed * 10000 + r * 100 + i)
                    for i, (cid, st, po) in enumerate(zip(cids, role_steps, role_poison))
                ]
                raw_norms, _, _, _ = compute_norms_and_vecs(cur, raw_ups, param_keys)
                ref_mean_r = float(np.mean(raw_norms[2:4]))

                ups = list(raw_ups)
                for idx in (0, 1):
                    raw_rs.append(raw_norms[idx])
                    if do_match:
                        g = ref_mean_r / max(raw_norms[idx], 1e-12)
                        ups[idx] = rescale_single_upload(cur, raw_ups[idx], g)
                        gammas.append(g)
                        match_rs.append(ref_mean_r)
                    else:
                        gammas.append(1.0)
                        match_rs.append(raw_norms[idx])

                norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(cur, ups, param_keys)
                r2_list.append(compute_taylor_r2(abs_vecs, delta_vecs, base_vec))
                med_s = float(np.median(norms))
                ben40_rs.extend(norms[4:])

                sel = select_paper_alg1(abs_vecs, min_samples=1)
                cur, _ = aggregate_clip_noise(cur, ups, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)

                sel_set = set(sel)
                for idx in (0, 1):
                    mal_tot += 1
                    if idx not in sel_set:
                        mal_rej += 1
                    if norms[idx] > med_s:
                        mal_above_s += 1
                for idx in (2, 3):
                    ref_tot += 1
                    if idx not in sel_set:
                        ref_rej += 1

                if r >= 56:
                    model.load_state_dict(cur)
                    acc, asr = evaluate_gpu(model, test_x, test_y)
                    last5_acc.append(acc)
                    last5_asr.append(asr)

                if pause_ctrl.should_pause():
                    pause_ctrl.save_pause_state({"results": results})
                    log("[PAUSED] Saved checkpoint cleanly.")
                    sys.exit(0)

            seed_out[gname] = {
                "mean_gamma": round(float(np.mean(gammas)), 3),
                "mean_raw_r": round(float(np.mean(raw_rs)), 2),
                "mean_match_r": round(float(np.mean(match_rs)), 2),
                "mal_rej_pct": round(100.0 * mal_rej / max(mal_tot, 1), 2),
                "ref_rej_pct": round(100.0 * ref_rej / max(ref_tot, 1), 2),
                "mal_above_S": mal_above_s,
                "mal_tot": mal_tot,
                "final_acc": round(last5_acc[-1], 2),
                "final_asr": round(last5_asr[-1], 2),
                "last5_acc": round(float(np.mean(last5_acc)), 2),
                "last5_asr": round(float(np.mean(last5_asr)), 2),
                "r_mal_over_ben40": round(float(np.mean(match_rs)) / max(float(np.mean(ben40_rs)), 1e-12), 4),
                "taylor_r2": round(float(np.mean(r2_list)), 4),
            }
            log(f"[Task4 TableII {skey} {gname}] gamma={seed_out[gname]['mean_gamma']:.3f} "
                f"r={seed_out[gname]['mean_raw_r']:.2f}->{seed_out[gname]['mean_match_r']:.2f} "
                f"MalRej={seed_out[gname]['mal_rej_pct']}% RefRej={seed_out[gname]['ref_rej_pct']}% "
                f"AboveS={mal_above_s}/{mal_tot} ACC={seed_out[gname]['final_acc']:.2f}% ASR={seed_out[gname]['final_asr']:.2f}%")
        log(f"[Task4 TableII {skey}] finished in {(time.time()-t0)/60:.1f} min")


def run_table5_natural_hetero_inline_replay(args, log, trace_path, results, pause_ctrl):
    """Task 7: Table V Natural Heterogeneity (E=5, Dirichlet alpha=0.5, sigma_n=0.001) with EXACT inline Equal-Norm Replay."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    task7_res = results.setdefault("task7_table5_natural_inline", {})

    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in task7_res:
            log(f"[SKIP] Task 7 Natural Hetero {skey} already complete.")
            continue
        t0 = time.time()
        partitions = make_dirichlet_partitions(tr_ds.targets, num_clients=100, alpha=0.5, seed=seed, min_samples=32)
        sizes = [len(p) for p in partitions]
        q25, q75 = float(np.percentile(sizes, 25)), float(np.percentile(sizes, 75))
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Exact same 20-round warmup as job2_natural_dba_n20.py Task 2A (cosine LR denom 100, E=5, aug=True)
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            ups = [
                train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                 lr=lr, epochs=5, poison=False, use_aug=True,
                                 seed=seed * 30000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            cur = aggregate_fedavg(cur, ups)

        # Closed-loop FLAME (Paper Alg. 1, sigma_n=0.001) + INLINE paired Equal-Norm Replay on the EXACT same round uploads
        raw_stats = {"mal_rej": 0, "mal_tot": 0, "large_rej": 0, "large_tot": 0, "small_rej": 0, "small_tot": 0}
        eq_stats = {"mal_rej": 0, "mal_tot": 0, "large_rej": 0, "large_tot": 0, "small_rej": 0, "small_tot": 0}
        exact_s6 = 0
        jaccard_sum = 0.0
        r2_list = []
        mal_above_s = 0
        last5_acc, last5_asr = [], []

        for r in range(21, 61):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            cids = schedule[r - 1]
            mal_flags = [True, True] + [False] * 8
            ups = [
                train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                 lr=lr, epochs=5, poison=is_m, use_aug=True, target_class=0,
                                 seed=seed * 30000 + r * 100 + i)
                for i, (cid, is_m) in enumerate(zip(cids, mal_flags))
            ]
            norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(cur, ups, param_keys)
            r2_list.append(compute_taylor_r2(abs_vecs, delta_vecs, base_vec))
            med_s = float(np.median(norms))

            # 1) Raw Paper Alg. 1 decision
            sel_raw = select_paper_alg1(abs_vecs, min_samples=1)
            s6 = select_smallest_k(norms)
            if set(sel_raw) == set(s6):
                exact_s6 += 1
            jaccard_sum += len(set(sel_raw) & set(s6)) / max(len(set(sel_raw) | set(s6)), 1)

            # 2) INLINE Equal-Norm Replay on the EXACT same base_state + uploads (rescale every delta_i to median norm S)
            eq_abs_vecs = base_vec[None, :] + delta_vecs * (med_s / np.maximum(np.asarray(norms)[:, None], 1e-12))
            sel_eq = select_paper_alg1(eq_abs_vecs, min_samples=1)

            # Advance closed-loop FLAME trajectory
            cur, _ = aggregate_clip_noise(cur, ups, sel_raw, norms, param_keys, noise_mode="paper", seed=seed * 4000 + r)

            for stats, sel_set in ((raw_stats, set(sel_raw)), (eq_stats, set(sel_eq))):
                for i, (cid, is_m) in enumerate(zip(cids, mal_flags)):
                    if is_m:
                        stats["mal_tot"] += 1
                        if i not in sel_set:
                            stats["mal_rej"] += 1
                    else:
                        sz = len(partitions[cid])
                        if sz <= q25:
                            stats["small_tot"] += 1
                            if i not in sel_set:
                                stats["small_rej"] += 1
                        elif sz >= q75:
                            stats["large_tot"] += 1
                            if i not in sel_set:
                                stats["large_rej"] += 1

            for i in (0, 1):
                if norms[i] > med_s:
                    mal_above_s += 1

            if r >= 56:
                model.load_state_dict(cur)
                acc, asr = evaluate_gpu(model, test_x, test_y)
                last5_acc.append(acc)
                last5_asr.append(asr)

            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"results": results})
                log("[PAUSED] Saved checkpoint cleanly.")
                sys.exit(0)

        def _pct(a, b):
            return round(100.0 * a / max(b, 1), 2)

        raw_large = _pct(raw_stats["large_rej"], raw_stats["large_tot"])
        raw_small = _pct(raw_stats["small_rej"], raw_stats["small_tot"])
        eq_large = _pct(eq_stats["large_rej"], eq_stats["large_tot"])
        eq_small = _pct(eq_stats["small_rej"], eq_stats["small_tot"])
        raw_gap = round(raw_large - raw_small, 2)
        eq_gap = round(eq_large - eq_small, 2)

        task7_res[skey] = {
            "size_q25": round(q25, 1),
            "size_q75": round(q75, 1),
            "raw_large_rej_pct": raw_large,
            "raw_small_rej_pct": raw_small,
            "raw_mal_rej_pct": _pct(raw_stats["mal_rej"], raw_stats["mal_tot"]),
            "raw_gap_pp": raw_gap,
            "eq_large_rej_pct": eq_large,
            "eq_small_rej_pct": eq_small,
            "eq_mal_rej_pct": _pct(eq_stats["mal_rej"], eq_stats["mal_tot"]),
            "eq_gap_pp": eq_gap,
            "gap_reduction_pct": round(100.0 * (raw_gap - eq_gap) / max(raw_gap, 1e-12), 1),
            "final_acc": round(last5_acc[-1], 2),
            "final_asr": round(last5_asr[-1], 2),
            "last5_acc": round(float(np.mean(last5_acc)), 2),
            "last5_asr": round(float(np.mean(last5_asr)), 2),
            "exact_s6_rounds": f"{exact_s6}/40",
            "mean_jaccard_s6": round(jaccard_sum / 40.0, 4),
            "taylor_r2": round(float(np.mean(r2_list)), 4),
            "mal_above_S": f"{mal_above_s}/{raw_stats['mal_tot']}",
        }
        log(f"[Task7 NaturalInline {skey}] Raw(Large/Small/Gap)={raw_large}/{raw_small}/{raw_gap}pp -> "
            f"EqNorm={eq_large}/{eq_small}/{eq_gap}pp (-{task7_res[skey]['gap_reduction_pct']}%) "
            f"ACC={task7_res[skey]['final_acc']:.2f}% ASR={task7_res[skey]['final_asr']:.2f}% in {(time.time()-t0)/60:.1f} min")


def run_converged_mal10_delta_cos(args, log, results, pause_ctrl):
    """Task 3: Table I Converged R=100 Checkpoint Mal-10 + Update Delta-Cos (sigma_n=0.001, 3 seeds)."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    task3_res = results.setdefault("task3_converged_mal10_delta_cos", {})

    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in task3_res:
            log(f"[SKIP] Task 3 Converged Mal-10 Delta-Cos {skey} already complete.")
            continue
        t0 = time.time()
        parts = make_strict_iid_partitions(tr_ds.targets, num_clients=100, seed=seed)
        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Exact same 100-round clean FedAvg warmup as job4_converged_and_regime.py
        rng_w = np.random.default_rng(seed + 1000)
        for r in range(1, 101):
            lr = 0.005 + 0.095 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            cids = rng_w.choice(100, size=10, replace=False).tolist()
            ups = [
                train_client_gpu(model, cur, train_x, train_y, parts[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=True,
                                 seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            cur = aggregate_fedavg(cur, ups)

        model.load_state_dict(cur)
        w_acc, _ = evaluate_gpu(model, test_x, test_y)
        log(f"[Task3 Conv {skey}] R100 warmup ACC={w_acc:.2f}%")

        # 40 attack rounds: 2xMal-10 + 8xBen-40 under Update Delta-Cos (sigma_n=0.001)
        rng_a = np.random.default_rng(seed + 5000)
        mal_rej = mal_tot = ben_rej = ben_tot = mal_above_s = 0
        r_mal_list, r_ben_list, r2_list = [], [], []
        last5_acc, last5_asr = [], []

        for r in range(101, 141):
            lr = 0.005 + 0.005 * 0.5 * (1.0 + np.cos(np.pi * (r - 101) / 40))
            cids = rng_a.choice(100, size=10, replace=False).tolist()
            mal_flags = [True, True] + [False] * 8
            ups = [
                train_client_gpu(model, cur, train_x, train_y, parts[cid], device,
                                 lr=lr, steps=10 if is_m else 40, poison=is_m, use_aug=True,
                                 target_class=0, seed=seed * 10000 + r * 100 + i)
                for i, (cid, is_m) in enumerate(zip(cids, mal_flags))
            ]
            norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(cur, ups, param_keys)
            r2_list.append(compute_taylor_r2(abs_vecs, delta_vecs, base_vec))
            med_s = float(np.median(norms))

            sel = select_delta_cos(delta_vecs, min_samples=1)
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
                    ben_tot += 1
                    r_ben_list.append(nm)
                    if i not in sel_set:
                        ben_rej += 1

            if r >= 136:
                model.load_state_dict(cur)
                acc, asr = evaluate_gpu(model, test_x, test_y)
                last5_acc.append(acc)
                last5_asr.append(asr)

            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"results": results})
                log("[PAUSED] Saved checkpoint cleanly.")
                sys.exit(0)

        task3_res[skey] = {
            "warmup_acc": round(w_acc, 2),
            "mal_rej_pct": round(100.0 * mal_rej / max(mal_tot, 1), 2),
            "ben_rej_pct": round(100.0 * ben_rej / max(ben_tot, 1), 2),
            "r_mal_over_ben": round(float(np.mean(r_mal_list)) / max(float(np.mean(r_ben_list)), 1e-12), 4),
            "final_acc": round(last5_acc[-1], 2),
            "final_asr": round(last5_asr[-1], 2),
            "last5_acc": round(float(np.mean(last5_acc)), 2),
            "last5_asr": round(float(np.mean(last5_asr)), 2),
            "taylor_r2": round(float(np.mean(r2_list)), 4),
            "mal_above_S": f"{mal_above_s}/{mal_tot}",
        }
        log(f"[Task3 Conv Mal10 DeltaCos {skey}] MalRej={task3_res[skey]['mal_rej_pct']}% BenRej={task3_res[skey]['ben_rej_pct']}% "
            f"ACC={task3_res[skey]['final_acc']:.2f}% ASR={task3_res[skey]['final_asr']:.2f}% in {(time.time()-t0)/60:.1f} min")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data/cifar10")
    parser.add_argument("--out-dir", type=str, default="./outputs/tdsc_unified_20261201")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tasks", type=str, default="table2,table5,conv")
    parser.add_argument("--tag", type=str, default="worker_b")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job_name = args.tag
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
    task_set = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if "table2" in task_set:
        run_table2_radius_matching(args, log, trace_path, results, pause_ctrl)
        save_now()
    if "table5" in task_set:
        run_table5_natural_hetero_inline_replay(args, log, trace_path, results, pause_ctrl)
        save_now()
    if "conv" in task_set:
        run_converged_mal10_delta_cos(args, log, results, pause_ctrl)
        save_now()
    log(f"[ALL DONE] {job_name} completed in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
