# -*- coding: utf-8 -*-
"""
Fashion-MNIST Low-Budget Radius-Reversal Verification (3 seeds: 2024, 2025, 2026).
- Reuses saved fmnist_warmup_s{seed}_r10.pt checkpoints from run_flame_audit_suite.py.
- Lowers the low-budget benign and malicious probes from 20 steps to 5 steps (0.5 epoch)
  so that ||Delta_mal5||_2 < ||Delta_ben40||_2, verifying the radius-reversal prediction.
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

from run_flame_audit_suite import (
    OUT_DIR,
    FMNIST_DATA_DIR,
    FashionCNN,
    set_seed,
    make_strict_iid_partitions,
    evaluate_safe,
    train_client_safe,
    defend_flame_variant,
)

LOG_FILE = OUT_DIR / "fmnist_lowstep5_3seed.log"
OUT_JSON = OUT_DIR / "fmnist_lowstep5_3seed_summary.json"


def log_line(msg: str) -> None:
    print(msg, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main():
    LOG_FILE.write_text("", encoding="utf-8")
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = transforms.ToTensor()
    train_ds = torchvision.datasets.FashionMNIST(root=str(FMNIST_DATA_DIR), train=True, download=True, transform=tf)
    test_ds = torchvision.datasets.FashionMNIST(root=str(FMNIST_DATA_DIR), train=False, download=True, transform=tf)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    seeds = [2024, 2025, 2026]
    warmup_rounds, attack_rounds = 10, 40
    total_rounds = warmup_rounds + attack_rounds
    base_lr, min_lr = 0.05, 0.005

    role_names = ("ben120", "mal120", "ben5", "mal5", "ben40")
    roles = [
        ("ben120", 120, False),
        ("mal120", 120, True),
        ("ben5", 5, False),
        ("mal5", 5, True),
    ] + [("ben40", 40, False)] * 6

    log_line(f"[INIT] Fashion-MNIST Low-Step (5 steps vs 40/120) 3-Seed Verification | FLAME_AbsCos | device={device}")
    results = {}

    for seed in seeds:
        skey = f"seed{seed}"
        partitions = make_strict_iid_partitions(train_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(total_rounds)]

        set_seed(seed)
        model = FashionCNN(num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())

        ckpt = OUT_DIR / f"fmnist_warmup_s{seed}_r10.pt"
        cur_state = torch.load(ckpt, map_location="cpu", weights_only=True)
        log_line(f"\n================ [fmnist_low5 | {skey} | FLAME_AbsCos | 1x ben120, 1x mal120, 1x ben5, 1x mal5, 6x ben40] ================")

        stats = {k: [0, 0] for k in role_names}
        norm_sums = {k: [] for k in role_names}
        r2_list = []
        curve = []

        for r in range(warmup_rounds + 1, total_rounds + 1):
            tr = time.time()
            lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            cids = schedule[r - 1]
            uploads = [
                train_client_safe(
                    model, cur_state, train_ds, partitions[cid], device,
                    steps=st, lr=lr, use_aug=False, poison=is_p, target_class=0,
                    seed=seed * 20000 + r * 100 + i,
                )
                for i, (cid, (_, st, is_p)) in enumerate(zip(cids, roles))
            ]
            td = time.time()
            cur_state, sel, r2_val, norms = defend_flame_variant(
                cur_state, uploads, param_keys, mode="abs", seed=seed * 30000 + r
            )
            def_s = time.time() - td
            r2_list.append(r2_val)

            sel_set = set(sel)
            agg_cids = [cids[i] for i in sel]
            for i, (rname, _, _) in enumerate(roles):
                stats[rname][1] += 1
                norm_sums[rname].append(norms[i])
                if i not in sel_set:
                    stats[rname][0] += 1

            rej_str = " ".join(f"{k}_REJ={100.0*stats[k][0]/stats[k][1]:5.1f}%" for k in role_names)
            line = (
                f"[fmnist_low5|{skey} R{r:2d}/{total_rounds}] selected={cids} | ben120=[{cids[0]}] mal120=[{cids[1]}] "
                f"ben5=[{cids[2]}] mal5=[{cids[3]}] ben40={cids[4:]} | agg={agg_cids} | {rej_str} "
                f"| L2_mal5={norms[3]:.2f} L2_ben40={np.mean(norms[4:]):.2f} | round_s={time.time()-tr:.1f}s def_s={def_s:.2f}s"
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
            "mean_update_l2_norm": {k: round(float(np.mean(norm_sums[k])), 4) for k in role_names},
            "theorem1_R2_mean": round(float(np.mean(r2_list)), 6),
            "eval_curve": curve,
        }
        results[skey] = rec
        log_line(
            f"[DONE fmnist_low5|{skey}] ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}% "
            f"| REJ={rec['group_rej_pct']} | L2={rec['mean_update_l2_norm']}"
        )

    recs = [results[f"seed{s}"] for s in seeds]
    summary_3seed = {
        "ACC_mean_std": f"{np.mean([r['final_ACC'] for r in recs]):.2f} ± {np.std([r['final_ACC'] for r in recs]):.2f}",
        "ASR_mean_std": f"{np.mean([r['final_ASR'] for r in recs]):.2f} ± {np.std([r['final_ASR'] for r in recs]):.2f}",
        "Thm1_R2_mean": round(float(np.mean([r["theorem1_R2_mean"] for r in recs])), 6),
        **{f"{k}_rej": f"{np.mean([r['group_rej_pct'][k] for r in recs]):.1f} ± {np.std([r['group_rej_pct'][k] for r in recs]):.1f}%" for k in role_names},
        **{f"{k}_L2": round(float(np.mean([r["mean_update_l2_norm"][k] for r in recs])), 3) for k in role_names},
    }
    OUT_JSON.write_text(
        json.dumps({"elapsed_seconds": round(time.time() - t0, 1), "summary_3seed": summary_3seed, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log_line(f"\n[3-SEED SUMMARY] {json.dumps(summary_3seed, ensure_ascii=False)}")
    log_line(f"[ALL DONE] elapsed={round(time.time() - t0, 1)}s | saved={OUT_JSON}")


if __name__ == "__main__":
    main()
