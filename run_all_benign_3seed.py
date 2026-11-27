# -*- coding: utf-8 -*-
"""
All-Benign (Zero-Attacker) Heterogeneous-Budget 3-Seed Strict-IID Control.
- Dataset: CIFAR-10 (ResNet-18 W32, strict 50 images/class IID + RandomCrop32 + HFlip)
- Seeds: {2024, 2025, 2026} (homologous partitions and warmup protocol with Table 1)
- Clients per round (10 total, 0 attackers): 2x ben120 + 2x ben20 + 6x ben40
- Defense: Public FLPoison FLAME_AbsCos (min_cluster_size=6)
- Supports round-end manual pause via flag file (PAUSE_ALL_BENIGN) and automatic per-seed resume.
"""
import os
import sys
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

# Import shared model, data partitioning, and FLAME utilities from the main suite
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_flame_audit_suite import (  # noqa: E402
    CifarResNet18,
    set_seed,
    make_strict_iid_partitions,
    aggregate_fedavg,
    evaluate_safe,
    train_client_safe,
    defend_flame_variant,
)

OUT_DIR = Path(os.environ.get("FLAME_AUDIT_OUT_DIR", str(SCRIPT_DIR)))
C10_DATA_DIR = Path(os.environ.get("FLAME_AUDIT_C10_DIR", str(OUT_DIR / "data" / "cifar10")))
LOG_FILE = OUT_DIR / "all_benign_3seed.log"
OUT_JSON = OUT_DIR / "all_benign_3seed_summary.json"
PAUSE_FLAG = OUT_DIR / "PAUSE_ALL_BENIGN"
RESUME_CKPT = OUT_DIR / "all_benign_3seed_resume.pt"


def log_line(msg: str) -> None:
    print(msg, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def save_summary(results: dict, t0: float) -> None:
    agg = {}
    done_seeds = [s for s in ("seed2024", "seed2025", "seed2026") if s in results]
    if done_seeds:
        recs = [results[s] for s in done_seeds]
        agg = {
            "n_seeds": len(recs),
            "ben120_rej_mean": round(float(np.mean([r["rejection_rate_pct"]["ben120"] for r in recs])), 2),
            "ben120_rej_std": round(float(np.std([r["rejection_rate_pct"]["ben120"] for r in recs])), 2),
            "ben20_rej_mean": round(float(np.mean([r["rejection_rate_pct"]["ben20"] for r in recs])), 2),
            "ben20_rej_std": round(float(np.std([r["rejection_rate_pct"]["ben20"] for r in recs])), 2),
            "ben40_rej_mean": round(float(np.mean([r["rejection_rate_pct"]["ben40"] for r in recs])), 2),
            "ben40_rej_std": round(float(np.std([r["rejection_rate_pct"]["ben40"] for r in recs])), 2),
            "final_acc_mean": round(float(np.mean([r["final_ACC"] for r in recs])), 2),
            "final_acc_std": round(float(np.std([r["final_ACC"] for r in recs])), 2),
            "mean_r2": round(float(np.mean([r["mean_taylor_r2"] for r in recs])), 5),
            "all_rounds_exact_6_accepted": all(r["all_rounds_exact_6_accepted"] for r in recs),
            "total_benign_rounds": sum(r["num_rounds"] for r in recs),
        }
    payload = {
        "protocol": "CIFAR-10 ResNet-18 (W32) Strict-IID + Standard Aug | All-Benign (0 Attackers): 2x ben120, 2x ben20, 6x ben40 | FLAME_AbsCos",
        "elapsed_seconds": round(time.time() - t0, 1),
        "aggregate": agg,
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = transforms.ToTensor()
    C10_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = torchvision.datasets.CIFAR10(root=str(C10_DATA_DIR), train=True, download=True, transform=tf)
    test_ds = torchvision.datasets.CIFAR10(root=str(C10_DATA_DIR), train=False, download=True, transform=tf)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    seeds = [2024, 2025, 2026]
    warmup_rounds, eval_rounds = 20, 40
    total_rounds = warmup_rounds + eval_rounds
    base_lr, min_lr = 0.1, 0.01

    role_names = ("ben120", "ben20", "ben40")
    roles = [("ben120", 120, False)] * 2 + [("ben20", 20, False)] * 2 + [("ben40", 40, False)] * 6

    results = {}
    if OUT_JSON.exists():
        try:
            prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            results = prev.get("results", {})
        except Exception:
            results = {}

    resume_state = None
    if RESUME_CKPT.exists():
        resume_state = torch.load(RESUME_CKPT, map_location="cpu", weights_only=False)
        log_line(f"[RESUME] Loaded round-level checkpoint from {RESUME_CKPT.name}")

    log_line(
        f"[RUNNING] All-Benign (0 Attackers) 3-Seed Audit | CIFAR-10 ResNet-18 W32 | "
        f"device={device} | pause_flag={PAUSE_FLAG.name} | roles=2xben120+2xben20+6xben40"
    )

    for seed in seeds:
        skey = f"seed{seed}"
        if skey in results:
            log_line(f"[SKIP] {skey} already completed.")
            continue

        partitions = make_strict_iid_partitions(train_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(total_rounds)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())

        # 1) Warmup phase (20 rounds of clean FedAvg, homologous with the main suite)
        warmup_ckpt = OUT_DIR / f"all_benign_warmup_s{seed}_r{warmup_rounds}.pt"
        if warmup_ckpt.exists():
            warmup_state = torch.load(warmup_ckpt, map_location="cpu", weights_only=True)
            log_line(f"[{skey}] Loaded cached warmup {warmup_ckpt.name}")
        else:
            log_line(f"\n================ [{skey} | WARMUP R1-R{warmup_rounds} FedAvg] ================")
            cur_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            start_w = 1
            if resume_state and resume_state.get("phase") == "warmup" and resume_state.get("seed") == seed:
                cur_state = resume_state["cur_state"]
                start_w = resume_state["next_round"]
                resume_state = None
            for r in range(start_w, warmup_rounds + 1):
                tr = time.time()
                lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                cids = schedule[r - 1]
                uploads = [
                    train_client_safe(
                        model, cur_state, train_ds, partitions[cid], device,
                        steps=40, lr=lr, use_aug=True, poison=False, target_class=0,
                        seed=seed * 10000 + r * 100 + i,
                    )
                    for i, cid in enumerate(cids)
                ]
                cur_state = aggregate_fedavg(cur_state, uploads)
                msg = f"[{skey} WARMUP R{r:2d}/{warmup_rounds}] lr={lr:.4f} round_s={time.time()-tr:.1f}s"
                if r % 10 == 0:
                    model.load_state_dict(cur_state)
                    acc, _ = evaluate_safe(model, test_loader, device, target_class=0)
                    msg += f" | ACC={acc:.2f}%"
                log_line(msg)
                if PAUSE_FLAG.exists():
                    torch.save({"phase": "warmup", "seed": seed, "next_round": r + 1, "cur_state": cur_state}, RESUME_CKPT)
                    log_line(f"[PAUSED] Saved warmup checkpoint at {skey} R{r} -> {RESUME_CKPT.name}")
                    return
            torch.save(cur_state, warmup_ckpt)
            warmup_state = cur_state

        # 2) All-benign heterogeneous-budget closed-loop phase (40 rounds FLAME_AbsCos, 0 attackers)
        log_line(f"\n================ [{skey} | ALL-BENIGN FLAME_AbsCos R21-R60] ================")
        cur_state = copy.deepcopy(warmup_state)
        stats = {k: [0, 0] for k in role_names}
        norm_sums = {k: [] for k in role_names}
        r2_list = []
        accepted_counts = []
        curve = []
        start_r = warmup_rounds + 1

        if resume_state and resume_state.get("phase") == "eval" and resume_state.get("seed") == seed:
            cur_state = resume_state["cur_state"]
            stats = resume_state["stats"]
            norm_sums = resume_state["norm_sums"]
            r2_list = resume_state["r2_list"]
            accepted_counts = resume_state["accepted_counts"]
            curve = resume_state["curve"]
            start_r = resume_state["next_round"]
            resume_state = None

        for r in range(start_r, total_rounds + 1):
            tr = time.time()
            lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            cids = schedule[r - 1]
            uploads = []
            for i, (cid, (rname, steps, is_mal)) in enumerate(zip(cids, roles)):
                uploads.append(
                    train_client_safe(
                        model, cur_state, train_ds, partitions[cid], device,
                        steps=steps, lr=lr, use_aug=True, poison=is_mal, target_class=0,
                        seed=seed * 20000 + r * 100 + i,
                    )
                )
            cur_state, sel, r2_val, norms = defend_flame_variant(
                cur_state, uploads, param_keys, mode="abs", seed=seed * 30000 + r
            )
            r2_list.append(r2_val)
            accepted_counts.append(len(sel))
            sel_set = set(sel)
            for idx, (rname, _, _) in enumerate(roles):
                stats[rname][1] += 1
                if idx not in sel_set:
                    stats[rname][0] += 1
                norm_sums[rname].append(float(norms[idx]))

            rej_str = " ".join(
                f"{k}={100.0 * stats[k][0] / max(stats[k][1], 1):5.1f}%" for k in role_names
            )
            msg = f"[{skey} R{r:2d}/{total_rounds}] acc_cnt={len(sel)}/10 | {rej_str} | R2={r2_val:.5f} | s={time.time()-tr:.1f}s"
            if r % 5 == 0 or r == total_rounds:
                model.load_state_dict(cur_state)
                acc, _ = evaluate_safe(model, test_loader, device, target_class=0)
                curve.append({"round": r, "ACC": round(acc, 2)})
                msg += f" | ACC={acc:.2f}%"
            log_line(msg)

            if PAUSE_FLAG.exists():
                torch.save({
                    "phase": "eval", "seed": seed, "next_round": r + 1,
                    "cur_state": cur_state, "stats": stats, "norm_sums": norm_sums,
                    "r2_list": r2_list, "accepted_counts": accepted_counts, "curve": curve,
                }, RESUME_CKPT)
                log_line(f"[PAUSED] Saved eval checkpoint at {skey} R{r} -> {RESUME_CKPT.name}")
                return

        if RESUME_CKPT.exists():
            RESUME_CKPT.unlink()

        results[skey] = {
            "num_rounds": eval_rounds,
            "final_ACC": curve[-1]["ACC"],
            "rejection_rate_pct": {k: round(100.0 * stats[k][0] / max(stats[k][1], 1), 2) for k in role_names},
            "rejection_counts": {k: f"{stats[k][0]}/{stats[k][1]}" for k in role_names},
            "mean_update_l2_norm": {k: round(float(np.mean(norm_sums[k])), 4) for k in role_names},
            "mean_taylor_r2": round(float(np.mean(r2_list)), 5),
            "all_rounds_exact_6_accepted": all(c == 6 for c in accepted_counts),
            "accepted_counts_min_max": [int(min(accepted_counts)), int(max(accepted_counts))],
            "eval_curve": curve,
        }
        save_summary(results, t0)
        log_line(f"[DONE {skey}] ACC={results[skey]['final_ACC']}% | REJ={results[skey]['rejection_rate_pct']} | exact6={results[skey]['all_rounds_exact_6_accepted']}")

    log_line(f"\n[ALL DONE] elapsed={time.time()-t0:.1f}s | saved={OUT_JSON}")


if __name__ == "__main__":
    main()
