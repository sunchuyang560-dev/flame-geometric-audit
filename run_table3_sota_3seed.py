# -*- coding: utf-8 -*-
"""
Homologous 3-Seed Benchmark (seeds: 2024, 2025, 2026) of Modern 2023-2025 FL Backdoor Defenses.
- Reuses the exact cifar10_warmup_s{seed}_r20.pt checkpoints and per-client RNG streams
  (seed*20000 + r*100 + i) from run_flame_audit_suite.py.
- Defenses: Multi-Metrics (ICCV '23), MESAS (CCS '23), FreqFed (NDSS '24), AlignIns (CVPR '25).
- Mixed-budget probe: 1x ben120 + 1x mal120 + 1x ben20 + 1x mal20 + 6x ben40
  (unscaled BadNets 4x4 white corner patch, target=0, 25% poison/batch, scale=1.0).
- Supports automatic per-defense/per-seed resume and logs full-test ACC/ASR every 5 rounds.
"""
import os
import json
import copy
import time
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import hdbscan
from scipy.fftpack import dct
from sklearn.metrics.pairwise import cosine_distances

from run_flame_audit_suite import (
    OUT_DIR,
    C10_DATA_DIR,
    CifarResNet18,
    set_seed,
    make_strict_iid_partitions,
    evaluate_safe,
    train_client_safe,
    aggregate_fedavg,
)

LOG_FILE = OUT_DIR / "table3_sota_3seed.log"
OUT_JSON = OUT_DIR / "table3_sota_3seed_summary.json"


def log_line(msg: str) -> None:
    print(msg, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _flat(state, param_keys):
    return torch.cat([state[k].double().reshape(-1) for k in param_keys])


def _apply_clipped_deltas(base_state, uploads, param_keys, sel, clip_bound=None):
    if not sel:
        return copy.deepcopy(base_state)
    base_vec = _flat(base_state, param_keys)
    factors = {}
    for idx in sel:
        if clip_bound is None:
            factors[idx] = 1.0
        else:
            nm = float(torch.linalg.vector_norm(_flat(uploads[idx], param_keys) - base_vec).item())
            factors[idx] = min(1.0, clip_bound / max(nm, 1e-12))
    pset = set(param_keys)
    out = {}
    for k, b in base_state.items():
        if k in pset:
            val = b.float().clone()
            for idx in sel:
                val.add_(uploads[idx][k].float() - b.float(), alpha=factors[idx] / len(sel))
            out[k] = val.to(b.dtype)
        elif torch.is_floating_point(b):
            out[k] = (sum(uploads[idx][k].float() for idx in sel) / len(sel)).to(b.dtype)
        else:
            out[k] = torch.stack([uploads[idx][k] for idx in sel]).max(dim=0).values
    return out


def defend_multimetrics(base_state, uploads, param_keys, keep_ratio=0.3):
    base_vec = _flat(base_state, param_keys).numpy()
    deltas = np.stack([_flat(u, param_keys).numpy() - base_vec for u in uploads], axis=0)
    n = len(deltas)
    norms = np.linalg.norm(deltas, axis=1) + 1e-12
    unit = deltas / norms[:, None]
    cos_sq = (1.0 - np.clip(unit @ unit.T, -1.0, 1.0)) ** 2
    np.fill_diagonal(cos_sq, 0.0)
    cos_dis = cos_sq.sum(axis=1)
    len_dis = np.abs(norms[:, None] - norms[None, :]).sum(axis=1)
    man_dis = np.sum(np.abs(deltas[:, None, :] - deltas[None, :, :]), axis=2).sum(axis=1)
    tri = np.vstack([cos_dis, man_dis, len_dis]).T
    inv_cov = np.linalg.pinv(np.cov(tri.T) + np.eye(3) * 1e-8)
    scores = np.array([float(t @ inv_cov @ t.T) for t in tri])
    sel = sorted(np.argsort(scores)[: max(1, int(keep_ratio * n))].tolist())
    return aggregate_fedavg(base_state, [uploads[i] for i in sel]), sel


def defend_mesas(base_state, uploads, param_keys):
    base_vec = _flat(base_state, param_keys).numpy()
    deltas = np.stack([_flat(u, param_keys).numpy() - base_vec for u in uploads], axis=0)
    n = len(deltas)
    med_vec = np.median(deltas, axis=0, keepdims=True)
    cos_to_med = cosine_distances(deltas, med_vec).reshape(-1)
    feats = np.stack([
        np.max(deltas, axis=1), np.min(deltas, axis=1), np.mean(deltas, axis=1),
        np.var(deltas, axis=1), np.mean(deltas > 0, axis=1), cos_to_med,
    ], axis=1)
    med_f = np.median(feats, axis=0, keepdims=True)
    mad_f = np.median(np.abs(feats - med_f), axis=0, keepdims=True) + 1e-8
    z = (feats - med_f) / (1.4826 * mad_f)
    cl = hdbscan.HDBSCAN(min_cluster_size=n // 2 + 1, min_samples=1, allow_single_cluster=True).fit(z)
    sel = [int(i) for i in np.flatnonzero(cl.labels_ >= 0)]
    if not sel:
        sel = list(range(n))
    return aggregate_fedavg(base_state, [uploads[i] for i in sel]), sel


def defend_freqfed(base_state, uploads, param_keys):
    fc_abs = np.stack([
        np.concatenate([u["fc.weight"].double().reshape(-1).numpy(), u["fc.bias"].double().reshape(-1).numpy()])
        for u in uploads
    ], axis=0)
    low_freq = np.stack([dct(v)[: len(v) // 2] for v in fc_abs], axis=0)
    cd = cosine_distances(low_freq).astype(np.float64)
    cd = (cd + cd.T) / 2.0
    np.fill_diagonal(cd, 0.0)
    cl = hdbscan.HDBSCAN(
        min_cluster_size=len(uploads) // 2 + 1, min_samples=1, metric="precomputed", allow_single_cluster=True
    ).fit(cd)
    sel = [int(i) for i in np.flatnonzero(cl.labels_ >= 0)]
    if not sel:
        sel = list(range(len(uploads)))
    return aggregate_fedavg(base_state, [uploads[i] for i in sel]), sel


def defend_alignins(base_state, uploads, param_keys, sparsity=0.3, lambda_s=1.0, lambda_c=1.0):
    base_vec = _flat(base_state, param_keys).float()
    deltas = torch.stack([_flat(u, param_keys).float() - base_vec for u in uploads], dim=0)
    n, d = deltas.shape
    k_top = max(1, int(d * sparsity))
    major_sign = torch.sign(torch.sum(torch.sign(deltas), dim=0))
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)
    mpsa_list, tda_list = [], []
    for i in range(n):
        _, top_idx = torch.topk(torch.abs(deltas[i]), k_top)
        mpsa_list.append(float((torch.sum(torch.sign(deltas[i][top_idx]) == major_sign[top_idx]).item()) / k_top))
        tda_list.append(float(cos(deltas[i], base_vec).item()))
    mpsa_arr, tda_arr = np.asarray(mpsa_list), np.asarray(tda_list)
    mz_mpsa = np.abs(mpsa_arr - np.median(mpsa_arr)) / (np.std(mpsa_arr) + 1e-12)
    mz_tda = np.abs(tda_arr - np.median(tda_arr)) / (np.std(tda_arr) + 1e-12)
    sel = sorted(
        set(int(i) for i in np.flatnonzero(mz_mpsa < lambda_s))
        .intersection(int(i) for i in np.flatnonzero(mz_tda < lambda_c))
    )
    if not sel:
        return copy.deepcopy(base_state), []
    norm_clip = float(np.median([float(torch.linalg.vector_norm(deltas[i]).item()) for i in sel]))
    return _apply_clipped_deltas(base_state, uploads, param_keys, sel, clip_bound=norm_clip), sel


def main():
    if not OUT_JSON.exists():
        LOG_FILE.write_text("", encoding="utf-8")
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = transforms.ToTensor()
    C10_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = torchvision.datasets.CIFAR10(root=str(C10_DATA_DIR), train=True, download=True, transform=tf)
    test_ds = torchvision.datasets.CIFAR10(root=str(C10_DATA_DIR), train=False, download=True, transform=tf)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    seeds = [2024, 2025, 2026]
    defenses = ["MultiMetrics", "MESAS", "FreqFed", "AlignIns"]
    warmup_rounds, attack_rounds = 20, 40
    total_rounds = warmup_rounds + attack_rounds
    role_names = ("ben120", "mal120", "ben20", "mal20", "ben40")
    roles = [
        ("ben120", 120, False),
        ("mal120", 120, True),
        ("ben20", 20, False),
        ("mal20", 20, True),
    ] + [("ben40", 40, False)] * 6

    log_line(f"[INIT] Table 3 Homologous 3-Seed SOTA Suite (4 CCF-A defenses x 3 seeds) | device={device}")
    results = json.loads(OUT_JSON.read_text(encoding="utf-8")).get("results", {}) if OUT_JSON.exists() else {}

    for def_name in defenses:
        results.setdefault(def_name, {})
        for seed in seeds:
            skey = f"seed{seed}"
            if skey in results[def_name]:
                log_line(f"[SKIP] {def_name}|{skey} already done.")
                continue
            partitions = make_strict_iid_partitions(train_ds.targets, num_clients=100, seed=seed)
            rng = random.Random(seed)
            schedule = [rng.sample(range(100), 10) for _ in range(total_rounds)]

            set_seed(seed)
            model = CifarResNet18(width=32, num_classes=10).to(device)
            param_keys = tuple(n for n, _ in model.named_parameters())
            cur_state = torch.load(OUT_DIR / f"cifar10_warmup_s{seed}_r20.pt", map_location="cpu", weights_only=True)

            log_line(f"\n================ [{def_name} | {skey} | Pure IID + Aug Mixed] ================")
            stats = {k: [0, 0] for k in role_names}
            curve = []

            for r in range(warmup_rounds + 1, total_rounds + 1):
                tr = time.time()
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                cids = schedule[r - 1]
                uploads = [
                    train_client_safe(
                        model, cur_state, train_ds, partitions[cid], device,
                        steps=st, lr=lr, use_aug=True, poison=is_p, target_class=0,
                        seed=seed * 20000 + r * 100 + i,
                    )
                    for i, (cid, (_, st, is_p)) in enumerate(zip(cids, roles))
                ]
                td = time.time()
                if def_name == "MultiMetrics":
                    cur_state, sel = defend_multimetrics(cur_state, uploads, param_keys)
                elif def_name == "MESAS":
                    cur_state, sel = defend_mesas(cur_state, uploads, param_keys)
                elif def_name == "FreqFed":
                    cur_state, sel = defend_freqfed(cur_state, uploads, param_keys)
                else:
                    cur_state, sel = defend_alignins(cur_state, uploads, param_keys)
                def_s = time.time() - td

                sel_set = set(sel)
                agg_cids = [cids[i] for i in sel]
                for i, (rname, _, _) in enumerate(roles):
                    stats[rname][1] += 1
                    if i not in sel_set:
                        stats[rname][0] += 1

                rej_str = " ".join(f"{k}={100.0*stats[k][0]/stats[k][1]:5.1f}%" for k in role_names)
                line = (
                    f"[{def_name}|{skey} R{r:2d}/{total_rounds}] agg_n={len(sel)} | {rej_str} "
                    f"| round_s={time.time()-tr:.1f}s def_s={def_s:.2f}s"
                )
                if r % 5 == 0:
                    model.load_state_dict(cur_state)
                    acc, asr = evaluate_safe(model, test_loader, device, target_class=0)
                    curve.append({"round": r, "ACC": round(acc, 2), "ASR": round(asr, 2)})
                    line += f" | FULL_TEST ACC={acc:.2f}% ASR={asr:.2f}%"
                log_line(line)

            rec = {
                "final_ACC": curve[-1]["ACC"],
                "final_ASR": curve[-1]["ASR"],
                "group_rej_pct": {k: round(100.0 * stats[k][0] / stats[k][1], 2) for k in role_names},
                "eval_curve": curve,
            }
            results[def_name][skey] = rec
            OUT_JSON.write_text(
                json.dumps({"elapsed_seconds": round(time.time() - t0, 1), "results": results}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log_line(f"[DONE {def_name}|{skey}] ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}% | REJ={rec['group_rej_pct']}")

    log_line("\n================ TABLE 3 (3-SEED MEAN +- STD) ================")
    summary_3seed = {}
    for def_name in defenses:
        recs = [results[def_name][f"seed{s}"] for s in seeds]
        entry = {
            "ACC": f"{np.mean([r['final_ACC'] for r in recs]):.2f} ± {np.std([r['final_ACC'] for r in recs]):.2f}",
            "ASR": f"{np.mean([r['final_ASR'] for r in recs]):.2f} ± {np.std([r['final_ASR'] for r in recs]):.2f}",
            **{k: f"{np.mean([r['group_rej_pct'][k] for r in recs]):.1f} ± {np.std([r['group_rej_pct'][k] for r in recs]):.1f}" for k in role_names},
        }
        summary_3seed[def_name] = entry
        log_line(
            f"  {def_name:13s} | ben120={entry['ben120']} | mal120={entry['mal120']} "
            f"| ben20={entry['ben20']} | mal20={entry['mal20']} | ACC={entry['ACC']} | ASR={entry['ASR']}"
        )
    OUT_JSON.write_text(
        json.dumps({"elapsed_seconds": round(time.time() - t0, 1), "summary_3seed": summary_3seed, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log_line(f"[ALL DONE] elapsed={round(time.time() - t0, 1)}s | saved={OUT_JSON}")


if __name__ == "__main__":
    main()
