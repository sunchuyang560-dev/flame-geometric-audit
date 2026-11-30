# -*- coding: utf-8 -*-
"""
Job 4: Converged-checkpoint geometric regime verification and attack budget sweep.
1) 100-round clean FedAvg warmup on CIFAR-10 (3 seeds) with zero-attacker geometric snapshots at R20/R60/R100:
   ACC, ||w||_2, mean_r, eps, pairwise update cosine (mean/p95), radial ratio, star MST check,
   and cross-library hdbscan vs. scikit-learn HDBSCAN agreement.
2) From the R100 converged checkpoint (sigma_n=0.001), sweep Mal-k for k in {5, 10, 20, 40}
   (2xMal-k + 8xBen-40, 40 attack rounds, 3 seeds) comparing No Defense, FLAME, and Smallest-6-Norm
   with both final-round and last-5-round average ACC/ASR.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import sklearn.metrics.pairwise as smp
from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    make_strict_iid_partitions,
    select_paper_alg1,
    select_smallest_k,
    set_seed,
    train_client_gpu,
)


def select_sklearn_hdbscan(abs_vecs, min_samples=1):
    """Verify clustering decisions with scikit-learn native HDBSCAN to rule out library-specific behavior."""
    n = len(abs_vecs)
    mcs = n // 2 + 1
    cd = smp.cosine_distances(abs_vecs).astype(np.float64)
    cd = (cd + cd.T) / 2.0
    np.fill_diagonal(cd, 0.0)
    cl = SklearnHDBSCAN(
        min_cluster_size=mcs,
        min_samples=int(min_samples),
        allow_single_cluster=True,
        metric="precomputed",
    ).fit(cd)
    labels = cl.labels_
    if labels.max() < 0:
        return list(range(n))
    best_c = max(range(int(labels.max()) + 1), key=lambda c: int((labels == c).sum()))
    return [int(i) for i, lab in enumerate(labels) if lab == best_c]


def check_star_mst(abs_vecs, norms):
    """Check whether the MST on absolute-weight cosine distances is a star centered at the smallest-norm client."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    cd = smp.cosine_distances(abs_vecs).astype(np.float64)
    cd = (cd + cd.T) / 2.0
    np.fill_diagonal(cd, 0.0)
    mst = minimum_spanning_tree(cd).tocoo()
    min_idx = int(np.argmin(norms))
    edges = list(zip(mst.row.tolist(), mst.col.tolist()))
    return all((u == min_idx or v == min_idx) for u, v in edges)


def geometry_snapshot(base_state, uploads, param_keys):
    norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(base_state, uploads, param_keys)
    w_norm = float(np.linalg.norm(base_vec))
    eps = float(max(norms) / max(w_norm, 1e-12))
    # Pairwise update cosine and radial projection ratio
    u_norms = np.maximum(np.linalg.norm(delta_vecs, axis=1, keepdims=True), 1e-12)
    unit_d = delta_vecs / u_norms
    cos_mat = unit_d @ unit_d.T
    tri = cos_mat[np.triu_indices(len(uploads), k=1)]
    par_ratios = np.abs(delta_vecs @ base_vec) / (u_norms.reshape(-1) * max(w_norm, 1e-12))
    sel_hdb = select_paper_alg1(abs_vecs, min_samples=1)
    sel_skl = select_sklearn_hdbscan(abs_vecs, min_samples=1)
    sel_s6 = select_smallest_k(norms)
    return {
        "w_norm": round(w_norm, 4),
        "mean_r": round(float(np.mean(norms)), 4),
        "eps": round(eps, 5),
        "pair_cos_mean": round(float(np.mean(tri)), 4),
        "pair_cos_p95": round(float(np.percentile(tri, 95)), 4),
        "par_ratio_mean": round(float(np.mean(par_ratios)), 4),
        "star_mst": bool(check_star_mst(abs_vecs, norms)),
        "hdb_retained": len(sel_hdb),
        "skl_retained": len(sel_skl),
        "hdb_eq_skl": bool(set(sel_hdb) == set(sel_skl)),
        "hdb_eq_s6": bool(set(sel_hdb) == set(sel_s6)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./outputs/tdsc_audit_20261130")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "job4_converged.log"
    trace_path = out_dir / "traces_job4_converged.jsonl"
    out_json = out_dir / "job4_converged_summary.json"
    pause_ctrl = PauseController("job4_converged", out_dir)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    receipt = pause_ctrl.emit_running_receipt({"device": str(device), "script": Path(__file__).name})
    log(f"[RUNNING] receipt={receipt}")

    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=False, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(te_ds.targets, dtype=torch.long, device=device)

    net = CifarResNet18(width=32, num_classes=10).to(device)
    param_keys = tuple(name for name, _ in net.named_parameters())
    total_dim = sum(p.numel() for p in net.parameters())
    log(f"Model CifarResNet18(W32) param_dim={total_dim}")

    t0 = time.time()
    all_results = {"param_dim": total_dim, "regime_snapshots": {}, "converged_attack": {}}

    for seed in SEEDS:
        skey = f"seed{seed}"
        parts = make_strict_iid_partitions(tr_ds.targets, 100, seed)
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)
        base_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        snaps = {}
        # 100-round clean FedAvg warmup (cosine LR 0.1 -> 0.005)
        for r in range(1, 101):
            lr = 0.005 + 0.5 * (0.1 - 0.005) * (1.0 + np.cos(np.pi * (r - 1) / 100.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            uploads = [
                train_client_gpu(net, base_state, train_x, train_y, parts[cid], device, lr,
                                 steps=40, poison=False, seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            if r in (20, 60, 100):
                net.load_state_dict(base_state)
                acc_pre, _ = evaluate_gpu(net, test_x, test_y)
                snap = geometry_snapshot(base_state, uploads, param_keys)
                snap["clean_ACC"] = round(acc_pre, 2)
                snap["lr"] = round(float(lr), 5)
                snaps[f"R{r}"] = snap
                log(f"[Snap|{skey}|R{r}] ACC={acc_pre:.2f}% ||w||={snap['w_norm']:.2f} r={snap['mean_r']:.3f} eps={snap['eps']:.4f} cos={snap['pair_cos_mean']:.4f}(p95={snap['pair_cos_p95']:.4f}) star={snap['star_mst']} hdb={snap['hdb_retained']} eq_skl={snap['hdb_eq_skl']} eq_s6={snap['hdb_eq_s6']}")
            base_state = aggregate_fedavg(base_state, uploads)
            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"stage": "warmup", "seed": seed, "round": r, "all_results": all_results})
                log(f"[PAUSED] at warmup {skey} R{r}")
                return

        net.load_state_dict(base_state)
        acc100, _ = evaluate_gpu(net, test_x, test_y)
        snaps["R100_post_ACC"] = round(acc100, 2)
        all_results["regime_snapshots"][skey] = snaps
        log(f"[WarmupDone|{skey}] R100 post ACC={acc100:.2f}%")

        # From R100 converged checkpoint, sweep Mal-k for k in {5, 10, 20, 40} (2xMal-k + 8xBen-40, 40 rounds, lr=0.01->0.005)
        conv_seed = {}
        for mal_steps in (5, 10, 20, 40):
            for method in ("no_defense", "flame_paper", "smallest6"):
                cur_state = copy.deepcopy(base_state)
                mal_rej = mal_tot = ben_rej = ben_tot = 0
                r_mal_list, r_ben_list, ratio_list = [], [], []
                r1_ratio = None
                acc_hist, asr_hist = [], []
                for r in range(1, 41):
                    lr = 0.005 + 0.5 * (0.01 - 0.005) * (1.0 + np.cos(np.pi * (r - 1) / 40.0))
                    rng = np.random.RandomState(seed * 10000 + mal_steps * 500 + r)
                    cids = rng.choice(100, 10, replace=False).tolist()
                    uploads = []
                    for i, cid in enumerate(cids):
                        is_mal = i < 2
                        st = mal_steps if is_mal else 40
                        uploads.append(train_client_gpu(
                            net, cur_state, train_x, train_y, parts[cid], device, lr,
                            steps=st, poison=is_mal, seed=seed * 100000 + mal_steps * 1000 + r * 100 + i
                        ))
                    norms, abs_vecs, _, _ = compute_norms_and_vecs(cur_state, uploads, param_keys)
                    rm = float(np.mean(norms[:2]))
                    rb = float(np.mean(norms[2:]))
                    r_mal_list.append(rm)
                    r_ben_list.append(rb)
                    ratio_list.append(rm / max(rb, 1e-12))
                    if r == 1:
                        r1_ratio = round(rm / max(rb, 1e-12), 4)

                    if method == "no_defense":
                        sel = list(range(10))
                        cur_state = aggregate_fedavg(cur_state, uploads)
                    elif method == "flame_paper":
                        sel = select_paper_alg1(abs_vecs, min_samples=1)
                        cur_state, _ = aggregate_clip_noise(cur_state, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
                    else:
                        sel = select_smallest_k(norms)
                        cur_state, _ = aggregate_clip_noise(cur_state, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)

                    sset = set(sel)
                    append_jsonl(trace_path, {
                        "type": "conv_round", "seed": seed, "mal_steps": mal_steps, "method": method, "round": r,
                        "norms": [round(float(x), 4) for x in norms],
                        "sel": [int(x) for x in sel],
                        "r_mal": round(rm, 4), "r_ben": round(rb, 4), "r_ratio": round(rm / max(rb, 1e-12), 4),
                    })
                    for i in range(10):
                        if i < 2:
                            mal_tot += 1
                            if i not in sset:
                                mal_rej += 1
                        else:
                            ben_tot += 1
                            if i not in sset:
                                ben_rej += 1

                    if r >= 36:
                        net.load_state_dict(cur_state)
                        ac, asr = evaluate_gpu(net, test_x, test_y)
                        acc_hist.append(ac)
                        asr_hist.append(asr)

                    if pause_ctrl.should_pause():
                        pause_ctrl.save_pause_state({"stage": "conv", "seed": seed, "mal_steps": mal_steps, "method": method, "r": r, "all_results": all_results})
                        log(f"[PAUSED] at conv {skey} mal={mal_steps} {method} R{r}")
                        return

                rec = {
                    "mal_rej_pct": round(100.0 * mal_rej / mal_tot, 2),
                    "ben_rej_pct": round(100.0 * ben_rej / ben_tot, 2),
                    "r_mal_mean": round(float(np.mean(r_mal_list)), 4),
                    "r_ben_mean": round(float(np.mean(r_ben_list)), 4),
                    "r_ratio_mean": round(float(np.mean(ratio_list)), 4),
                    "r1_ratio": r1_ratio,
                    "final_ACC": round(acc_hist[-1], 2),
                    "final_ASR": round(asr_hist[-1], 2),
                    "last5_ACC": round(float(np.mean(acc_hist)), 2),
                    "last5_ASR": round(float(np.mean(asr_hist)), 2),
                }
                conv_seed[f"mal{mal_steps}_{method}"] = rec
                append_jsonl(trace_path, {"seed": seed, "mal_steps": mal_steps, "method": method, **rec})
                log(f"[Conv|{skey}|mal={mal_steps:2d}|{method:11s}] r_ratio={rec['r_ratio_mean']:.2f}(R1:{r1_ratio:.2f}) mal_rej={rec['mal_rej_pct']:5.1f}% ben_rej={rec['ben_rej_pct']:5.1f}% ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}%(L5:{rec['last5_ASR']:.2f}%)")
        all_results["converged_attack"][skey] = conv_seed

    # Aggregate 3-seed summary
    agg_conv = {}
    for mal_steps in (5, 10, 20, 40):
        for method in ("no_defense", "flame_paper", "smallest6"):
            k = f"mal{mal_steps}_{method}"
            rows = [all_results["converged_attack"][f"seed{s}"][k] for s in SEEDS]
            agg_conv[k] = {
                "mal_rej": fmt_ms([x["mal_rej_pct"] for x in rows]),
                "ben_rej": fmt_ms([x["ben_rej_pct"] for x in rows]),
                "r_ratio": fmt_ms([x["r_ratio_mean"] for x in rows], 3),
                "r1_ratio": fmt_ms([x["r1_ratio"] for x in rows], 3),
                "final_ACC": fmt_ms([x["final_ACC"] for x in rows]),
                "final_ASR": fmt_ms([x["final_ASR"] for x in rows]),
                "last5_ACC": fmt_ms([x["last5_ACC"] for x in rows]),
                "last5_ASR": fmt_ms([x["last5_ASR"] for x in rows]),
            }
    all_results["converged_attack_agg"] = agg_conv
    all_results["elapsed_seconds"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    pause_ctrl.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": "job4_converged", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[DONE] job4_converged elapsed={all_results['elapsed_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
