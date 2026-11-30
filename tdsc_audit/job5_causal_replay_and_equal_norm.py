# -*- coding: utf-8 -*-
"""
Job 5: Fixed-trajectory causal radius sweeps, equal-norm replay, and cross-library HDBSCAN check.
1) Fixed-trajectory continuous radius sweep + Ben-40 middle-shell matching + zero-attacker Ben-120 rescaling
   (3 seeds, CIFAR-10 IID R21-R35, 45 real mixed-budget rounds):
   - Scale Mal-120 and Ben-120 along their exact update directions to relative radii
     rho = r / r_(6) in {0.60, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.25, 1.50}.
   - Match Mal-120 and Mal-20 to the round mean Ben-40 radius.
   - Shrink honest Ben-120 to r(Ben-20) in zero-attacker rounds.
2) Natural data-volume heterogeneity (E=5, Dirichlet alpha=0.5, 3 seeds, 120 rounds on fixed FLAME trajectories):
   (a) Raw FLAME (hdbscan 0.8.44), (b) scikit-learn HDBSCAN cross-check, and (c) Equal-Norm Replay.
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
    fmt_ms,
    make_dirichlet_partitions,
    make_strict_iid_partitions,
    select_paper_alg1,
    select_smallest_k,
    set_seed,
    train_client_gpu,
)


def select_sklearn_hdbscan(abs_vecs, min_samples=1):
    n = len(abs_vecs)
    mcs = n // 2 + 1
    cd = smp.cosine_distances(abs_vecs).astype(np.float64)
    cd = (cd + cd.T) / 2.0
    np.fill_diagonal(cd, 0.0)
    cl = SklearnHDBSCAN(
        min_cluster_size=mcs, min_samples=int(min_samples),
        allow_single_cluster=True, metric="precomputed",
    ).fit(cd)
    labels = cl.labels_
    if labels.max() < 0:
        return list(range(n))
    best_c = max(range(int(labels.max()) + 1), key=lambda c: int((labels == c).sum()))
    return [int(i) for i, lab in enumerate(labels) if lab == best_c]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./outputs/tdsc_audit_20261130")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "job5_causal_replay.log"
    trace_path = out_dir / "traces_job5_causal_replay.jsonl"
    out_json = out_dir / "job5_causal_replay_summary.json"
    pause_ctrl = PauseController("job5_causal_replay", out_dir)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    receipt = pause_ctrl.emit_running_receipt({"device": str(device), "script": Path(__file__).name})
    log(f"[RUNNING] receipt={receipt}")

    tr_ds = torchvision.datasets.CIFAR10(root=args.data_root, train=True, download=False)
    train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(tr_ds.targets, dtype=torch.long, device=device)

    net = CifarResNet18(width=32, num_classes=10).to(device)
    param_keys = tuple(name for name, _ in net.named_parameters())

    t0 = time.time()
    rhos = [0.60, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.25, 1.50]

    # =====================================================================
    # Part A: Fixed-trajectory continuous radius sweep, middle-shell matching, and zero-attacker rescaling
    # =====================================================================
    curve_mal_rej = {rho: [] for rho in rhos}
    curve_ben_rej = {rho: [] for rho in rhos}
    ben40_match_mal120 = []
    ben40_match_mal20 = []
    ben40_peer_rej = []
    zero_atk_ben120_raw = []
    zero_atk_ben120_shrunk = []
    skl_match_mixed = []

    for seed in SEEDS:
        parts = make_strict_iid_partitions(tr_ds.targets, 100, seed)
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)
        base_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        # 20-round clean FedAvg warmup
        for r in range(1, 21):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            ups = [
                train_client_gpu(net, base_state, train_x, train_y, parts[cid], device, lr,
                                 steps=40, poison=False, seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            base_state = aggregate_fedavg(base_state, ups)

        # R21-R35 (15 rounds/seed = 45 mixed-budget rounds for fixed-trajectory replay)
        m_rej_c = {rho: 0 for rho in rhos}
        b_rej_c = {rho: 0 for rho in rhos}
        m120_b40 = m20_b40 = b40_p = z_raw = z_shr = skl_eq = 0
        n_rounds = 15
        for r in range(21, 21 + n_rounds):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            # Role order: 0=Ben-120, 1=Mal-120, 2=Ben-20, 3=Mal-20, 4..9=6xBen-40
            spec = [(120, False), (120, True), (20, False), (20, True)] + [(40, False)] * 6
            ups = [
                train_client_gpu(net, base_state, train_x, train_y, parts[cid], device, lr,
                                 steps=st, poison=pois, seed=seed * 10000 + r * 100 + i)
                for i, (cid, (st, pois)) in enumerate(zip(cids, spec))
            ]
            norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(base_state, ups, param_keys)
            sel_hdb = select_paper_alg1(abs_vecs, min_samples=1)
            sel_skl = select_sklearn_hdbscan(abs_vecs, min_samples=1)
            if set(sel_hdb) == set(sel_skl):
                skl_eq += 1
            append_jsonl(trace_path, {
                "type": "partA_round", "seed": seed, "round": r,
                "norms": [round(float(x), 4) for x in norms],
                "sel_hdb": [int(x) for x in sel_hdb], "sel_skl": [int(x) for x in sel_skl],
            })

            # Reference 6th smallest radius r_(6) and mean Ben-40 radius
            r_ben40_mean = float(np.mean(norms[4:]))
            other_norms_for_mal = sorted([norms[i] for i in range(10) if i != 1])
            r_ref_mal = other_norms_for_mal[5]  # 6th smallest among remaining 9 clients as admission boundary reference
            other_norms_for_ben = sorted([norms[i] for i in range(10) if i != 0])
            r_ref_ben = other_norms_for_ben[5]

            # Continuous radius sweep: rescale Mal-120 (idx=1) and Ben-120 (idx=0)
            for rho in rhos:
                # Rescale Mal-120
                av_m = abs_vecs.copy()
                av_m[1] = base_vec + delta_vecs[1] * (rho * r_ref_mal / max(norms[1], 1e-12))
                if 1 not in set(select_paper_alg1(av_m, min_samples=1)):
                    m_rej_c[rho] += 1
                # Rescale Ben-120
                av_b = abs_vecs.copy()
                av_b[0] = base_vec + delta_vecs[0] * (rho * r_ref_ben / max(norms[0], 1e-12))
                if 0 not in set(select_paper_alg1(av_b, min_samples=1)):
                    b_rej_c[rho] += 1

            # Middle-shell matching: rescale Mal-120 or Mal-20 to r_ben40_mean
            av_m120 = abs_vecs.copy()
            av_m120[1] = base_vec + delta_vecs[1] * (r_ben40_mean / max(norms[1], 1e-12))
            sel_m120 = set(select_paper_alg1(av_m120, min_samples=1))
            if 1 not in sel_m120:
                m120_b40 += 1
            b40_p += sum(1 for idx in range(4, 10) if idx not in sel_m120)

            av_m20 = abs_vecs.copy()
            av_m20[3] = base_vec + delta_vecs[3] * (r_ben40_mean / max(norms[3], 1e-12))
            if 3 not in set(select_paper_alg1(av_m20, min_samples=1)):
                m20_b40 += 1

            # Zero-attacker control (replace idx=1,3 with benign 120/20): shrink Ben-120 to r(Ben-20)
            ups_z = list(ups)
            ups_z[1] = train_client_gpu(net, base_state, train_x, train_y, parts[cids[1]], device, lr,
                                        steps=120, poison=False, seed=seed * 20000 + r * 100 + 1)
            ups_z[3] = train_client_gpu(net, base_state, train_x, train_y, parts[cids[3]], device, lr,
                                        steps=20, poison=False, seed=seed * 20000 + r * 100 + 3)
            z_norms, z_abs, z_delta, z_base = compute_norms_and_vecs(base_state, ups_z, param_keys)
            if 0 not in set(select_paper_alg1(z_abs, min_samples=1)):
                z_raw += 1
            z_abs_shr = z_abs.copy()
            r_b20 = float(np.mean([z_norms[2], z_norms[3]]))
            z_abs_shr[0] = z_base + z_delta[0] * (r_b20 / max(z_norms[0], 1e-12))
            if 0 not in set(select_paper_alg1(z_abs_shr, min_samples=1)):
                z_shr += 1

            # Advance fixed closed-loop FLAME trajectory by one round
            base_state, _ = aggregate_clip_noise(base_state, ups, sel_hdb, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"part": "A", "seed": seed, "r": r})
                log(f"[PAUSED] Part A seed={seed} R{r}")
                return

        for rho in rhos:
            curve_mal_rej[rho].append(100.0 * m_rej_c[rho] / n_rounds)
            curve_ben_rej[rho].append(100.0 * b_rej_c[rho] / n_rounds)
        ben40_match_mal120.append(100.0 * m120_b40 / n_rounds)
        ben40_match_mal20.append(100.0 * m20_b40 / n_rounds)
        ben40_peer_rej.append(100.0 * b40_p / (n_rounds * 6))
        zero_atk_ben120_raw.append(100.0 * z_raw / n_rounds)
        zero_atk_ben120_shrunk.append(100.0 * z_shr / n_rounds)
        skl_match_mixed.append(100.0 * skl_eq / n_rounds)
        log(f"[PartA|seed{seed}] Mal120->Ben40={ben40_match_mal120[-1]:.1f}% Mal20->Ben40={ben40_match_mal20[-1]:.1f}% Ben40_peer={ben40_peer_rej[-1]:.1f}% | ZeroAtk Ben120 raw={zero_atk_ben120_raw[-1]:.1f}%->shrunk={zero_atk_ben120_shrunk[-1]:.1f}% | hdb==skl={skl_match_mixed[-1]:.1f}%")

    # =====================================================================
    # Part B: Natural data-volume heterogeneity (E=5, Dirichlet alpha=0.5) equal-norm replay + sklearn HDBSCAN
    # =====================================================================
    nat_per_seed = {}
    for seed in SEEDS:
        parts = make_dirichlet_partitions(tr_ds.targets, 100, 0.5, seed)
        sizes = np.array([len(p) for p in parts])
        q25, q75 = float(np.percentile(sizes, 25)), float(np.percentile(sizes, 75))
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)
        base_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        # 20-round clean FedAvg warmup
        for r in range(1, 21):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            ups = [
                train_client_gpu(net, base_state, train_x, train_y, parts[cid], device, lr,
                                 epochs=5, poison=False, seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            base_state = aggregate_fedavg(base_state, ups)

        # R21-R60 (40 natural-heterogeneity rounds: 2 malicious + 8 honest, identical E=5)
        cnt = {m: {"lg_r": 0, "lg_t": 0, "sm_r": 0, "sm_t": 0, "mal_r": 0, "mal_t": 0}
               for m in ("flame_hdb", "flame_skl", "equal_norm_replay")}
        skl_eq_rounds = 0
        for r in range(21, 61):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            ups = [
                train_client_gpu(net, base_state, train_x, train_y, parts[cid], device, lr,
                                 epochs=5, poison=(i < 2), seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            norms, abs_vecs, delta_vecs, base_vec = compute_norms_and_vecs(base_state, ups, param_keys)
            sel_hdb = set(select_paper_alg1(abs_vecs, min_samples=1))
            sel_skl = set(select_sklearn_hdbscan(abs_vecs, min_samples=1))
            if sel_hdb == sel_skl:
                skl_eq_rounds += 1

            # Equal-norm replay: rescale all updates to the round median norm S
            med_s = float(np.median(norms))
            eq_abs = base_vec[None, :] + delta_vecs * (med_s / np.maximum(np.array(norms)[:, None], 1e-12))
            sel_eq = set(select_paper_alg1(eq_abs, min_samples=1))
            append_jsonl(trace_path, {
                "type": "nat_round", "seed": seed, "round": r,
                "cids": cids, "sizes": [int(sizes[c]) for c in cids],
                "norms": [round(float(x), 4) for x in norms],
                "sel_hdb": sorted(sel_hdb), "sel_skl": sorted(sel_skl), "sel_eq": sorted(sel_eq),
            })

            for m_name, sset in (("flame_hdb", sel_hdb), ("flame_skl", sel_skl), ("equal_norm_replay", sel_eq)):
                for i, cid in enumerate(cids):
                    rej = 1 if i not in sset else 0
                    if i < 2:
                        cnt[m_name]["mal_t"] += 1
                        cnt[m_name]["mal_r"] += rej
                    else:
                        sz = sizes[cid]
                        if sz >= q75:
                            cnt[m_name]["lg_t"] += 1
                            cnt[m_name]["lg_r"] += rej
                        elif sz <= q25:
                            cnt[m_name]["sm_t"] += 1
                            cnt[m_name]["sm_r"] += rej

            base_state, _ = aggregate_clip_noise(base_state, ups, sorted(sel_hdb), norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"part": "B", "seed": seed, "r": r})
                log(f"[PAUSED] Part B seed={seed} R{r}")
                return

        srec = {"hdb_eq_skl_pct": round(100.0 * skl_eq_rounds / 40.0, 2)}
        for m_name in ("flame_hdb", "flame_skl", "equal_norm_replay"):
            c = cnt[m_name]
            srec[m_name] = {
                "large_ben_rej": round(100.0 * c["lg_r"] / max(c["lg_t"], 1), 2),
                "small_ben_rej": round(100.0 * c["sm_r"] / max(c["sm_t"], 1), 2),
                "mal_rej": round(100.0 * c["mal_r"] / max(c["mal_t"], 1), 2),
            }
        nat_per_seed[f"seed{seed}"] = srec
        log(f"[PartB|seed{seed}] HDB(lg={srec['flame_hdb']['large_ben_rej']:.1f}%,sm={srec['flame_hdb']['small_ben_rej']:.1f}%) | EqNorm(lg={srec['equal_norm_replay']['large_ben_rej']:.1f}%,sm={srec['equal_norm_replay']['small_ben_rej']:.1f}%) | hdb==skl={srec['hdb_eq_skl_pct']:.1f}%")

    summary = {
        "partA_continuous_radius_curve": {
            str(rho): {
                "mal_rej": fmt_ms(curve_mal_rej[rho]),
                "ben_rej": fmt_ms(curve_ben_rej[rho]),
            } for rho in rhos
        },
        "partA_middle_shell_ben40_match": {
            "mal120_matched_to_ben40_rej": fmt_ms(ben40_match_mal120),
            "mal20_matched_to_ben40_rej": fmt_ms(ben40_match_mal20),
            "ben40_peer_rej": fmt_ms(ben40_peer_rej),
        },
        "partA_zero_attacker_ben120_scale": {
            "raw_rej": fmt_ms(zero_atk_ben120_raw),
            "shrunk_to_ben20_rej": fmt_ms(zero_atk_ben120_shrunk),
            "hdb_eq_sklearn_pct": fmt_ms(skl_match_mixed),
        },
        "partB_natural_hetero_equal_norm_agg": {
            m: {
                "large_ben_rej": fmt_ms([nat_per_seed[f"seed{s}"][m]["large_ben_rej"] for s in SEEDS]),
                "small_ben_rej": fmt_ms([nat_per_seed[f"seed{s}"][m]["small_ben_rej"] for s in SEEDS]),
                "mal_rej": fmt_ms([nat_per_seed[f"seed{s}"][m]["mal_rej"] for s in SEEDS]),
            } for m in ("flame_hdb", "flame_skl", "equal_norm_replay")
        },
        "partB_hdb_eq_sklearn_pct": fmt_ms([nat_per_seed[f"seed{s}"]["hdb_eq_skl_pct"] for s in SEEDS]),
        "partB_per_seed": nat_per_seed,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pause_ctrl.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": "job5_causal_replay", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[DONE] job5_causal_replay elapsed={summary['elapsed_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
