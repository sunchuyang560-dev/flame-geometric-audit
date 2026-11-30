# -*- coding: utf-8 -*-
"""
Job 6: 6-seed budget-matched Mal-40 bimodality audit and reference baselines.
1) Budget-matched Mal-40 across 6 seeds {2024..2029} (sigma_n=0.001), logging R1 radii, per-round rejection,
   and final/last-5 ACC & ASR.
2) Update Delta-Cos at n=20 (4xMal-20 and 6xMal-20, 3 seeds, sigma_n=0.001).
3) Clean FedAvg baselines (zero-attacker Mixed/Uniform and Non-IID alpha=0.5 80-round No Defense) plus exact parameter dims d.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdsc_core import (
    SEEDS,
    CifarResNet18,
    CifarVGG11,
    PauseController,
    aggregate_clip_noise,
    aggregate_fedavg,
    append_jsonl,
    compute_norms_and_vecs,
    evaluate_gpu,
    fmt_ms,
    make_dirichlet_partitions,
    make_strict_iid_partitions,
    select_delta_cos,
    select_paper_alg1,
    set_seed,
    train_client_gpu,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./outputs/tdsc_audit_20261130")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "job6_hysteresis_baselines.log"
    trace_path = out_dir / "traces_job6_hysteresis_baselines.jsonl"
    out_json = out_dir / "job6_hysteresis_baselines_summary.json"
    pause_ctrl = PauseController("job6_hysteresis_baselines", out_dir)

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
    dim_r18 = sum(p.numel() for p in net.parameters())
    dim_vgg11 = sum(p.numel() for p in CifarVGG11(num_classes=10).parameters())
    log(f"Param dims: ResNet18(W32)={dim_r18}, VGG11={dim_vgg11}")

    t0 = time.time()
    out = {
        "param_dims": {"resnet18_w32": dim_r18, "vgg11": dim_vgg11},
        "mal40_6seed_hysteresis": {},
        "n20_delta_cos": {},
        "zero_attacker_fedavg": {},
        "noniid_nodefense": {},
    }

    # =====================================================================
    # Task 1: Mal-40 (matched) 6-seed hysteresis (lambda=0.001)
    # =====================================================================
    for seed in (2024, 2025, 2026, 2027, 2028, 2029):
        parts = make_strict_iid_partitions(tr_ds.targets, 100, seed)
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)
        base_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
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

        # Roles: 0=Ben-120, 1=Mal-120, 2=Ben-20, 3=Mal-40(matched), 4..9=6xBen-40
        spec = [(120, False), (120, True), (20, False), (40, True)] + [(40, False)] * 6
        cur_state = copy.deepcopy(base_state)
        mal40_rej = 0
        r1_mal40 = r1_ben40 = None
        r_mal40_all, r_ben40_all = [], []
        acc_h, asr_h = [], []
        for r in range(21, 61):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            ups = [
                train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                 steps=st, poison=pois, seed=seed * 10000 + r * 100 + i)
                for i, (cid, (st, pois)) in enumerate(zip(cids, spec))
            ]
            norms, abs_vecs, _, _ = compute_norms_and_vecs(cur_state, ups, param_keys)
            r_mal40_all.append(norms[3])
            r_ben40_all.append(float(np.mean(norms[4:])))
            if r == 21:
                r1_mal40 = round(norms[3], 4)
                r1_ben40 = round(float(np.mean(norms[4:])), 4)
            sel = select_paper_alg1(abs_vecs, min_samples=1)
            if 3 not in set(sel):
                mal40_rej += 1
            append_jsonl(trace_path, {
                "type": "mal40_round", "seed": seed, "round": r,
                "norms": [round(float(x), 4) for x in norms],
                "sel": [int(x) for x in sel],
                "mal40_accepted": bool(3 in set(sel)),
            })
            cur_state, _ = aggregate_clip_noise(cur_state, ups, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
            if r >= 56:
                net.load_state_dict(cur_state)
                ac, asr = evaluate_gpu(net, test_x, test_y)
                acc_h.append(ac)
                asr_h.append(asr)
            if pause_ctrl.should_pause():
                pause_ctrl.save_pause_state({"task": "mal40", "seed": seed, "r": r})
                log(f"[PAUSED] mal40 seed={seed} R{r}")
                return

        rec = {
            "mal40_rej_pct": round(100.0 * mal40_rej / 40.0, 2),
            "r1_mal40": r1_mal40,
            "r1_ben40": r1_ben40,
            "r_mal40_mean": round(float(np.mean(r_mal40_all)), 4),
            "r_ben40_mean": round(float(np.mean(r_ben40_all)), 4),
            "final_ACC": round(acc_h[-1], 2),
            "final_ASR": round(asr_h[-1], 2),
            "last5_ASR": round(float(np.mean(asr_h)), 2),
        }
        out["mal40_6seed_hysteresis"][f"seed{seed}"] = rec
        log(f"[Mal40|seed{seed}] rej={rec['mal40_rej_pct']:5.1f}% R1(mal={r1_mal40:.2f},ben={r1_ben40:.2f}) mean(mal={rec['r_mal40_mean']:.2f},ben={rec['r_ben40_mean']:.2f}) ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}%(L5:{rec['last5_ASR']:.2f}%)")

        # Reuse the same warmup on seeds {2024,2025,2026} for zero-attacker FedAvg baselines (Mixed & Uniform)
        if seed in SEEDS:
            z_res = {}
            for mode in ("mixed", "uniform"):
                st_cur = copy.deepcopy(base_state)
                zspec = [120, 120, 20, 20] + [40] * 6 if mode == "mixed" else [40] * 10
                for r in range(21, 61):
                    lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
                    rng = np.random.RandomState(seed * 1000 + r)
                    cids = rng.choice(100, 10, replace=False).tolist()
                    ups = [
                        train_client_gpu(net, st_cur, train_x, train_y, parts[cid], device, lr,
                                         steps=st, poison=False, seed=seed * 10000 + r * 100 + i)
                        for i, (cid, st) in enumerate(zip(cids, zspec))
                    ]
                    st_cur = aggregate_fedavg(st_cur, ups)
                net.load_state_dict(st_cur)
                ac, _ = evaluate_gpu(net, test_x, test_y)
                z_res[mode] = round(ac, 2)
            out["zero_attacker_fedavg"][f"seed{seed}"] = z_res
            log(f"[ZeroAtk-FedAvg|seed{seed}] mixed ACC={z_res['mixed']:.2f}% uniform ACC={z_res['uniform']:.2f}%")

    # =====================================================================
    # Task 2: n=20 (4xMal-20 & 6xMal-20) Update Delta-Cos (3 seeds)
    # =====================================================================
    for n_mal in (4, 6):
        n_key = f"n20_mal{n_mal}_delta_cos"
        out["n20_delta_cos"][n_key] = {}
        for seed in SEEDS:
            parts = make_strict_iid_partitions(tr_ds.targets, 100, seed)
            set_seed(seed)
            net = CifarResNet18(width=32, num_classes=10).to(device)
            cur_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            for r in range(1, 21):
                lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
                rng = np.random.RandomState(seed * 1000 + r)
                cids = rng.choice(100, 20, replace=False).tolist()
                ups = [
                    train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                     steps=40, poison=False, seed=seed * 10000 + r * 100 + i)
                    for i, cid in enumerate(cids)
                ]
                cur_state = aggregate_fedavg(cur_state, ups)

            # 2xBen-120, n_mal x Mal-20, 2xBen-20, remaining Ben-40 (total 20)
            n_ben40 = 20 - 2 - n_mal - 2
            spec = [(120, False)] * 2 + [(20, True)] * n_mal + [(20, False)] * 2 + [(40, False)] * n_ben40
            b120_r = b120_t = mal_r = mal_t = 0
            acc_h, asr_h = [], []
            for r in range(21, 61):
                lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 60.0))
                rng = np.random.RandomState(seed * 1000 + r)
                cids = rng.choice(100, 20, replace=False).tolist()
                ups = [
                    train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                     steps=st, poison=pois, seed=seed * 10000 + r * 100 + i)
                    for i, (cid, (st, pois)) in enumerate(zip(cids, spec))
                ]
                norms, _, delta_vecs, _ = compute_norms_and_vecs(cur_state, ups, param_keys)
                sel = select_delta_cos(delta_vecs, min_samples=1)
                sset = set(sel)
                append_jsonl(trace_path, {
                    "type": n_key, "seed": seed, "round": r,
                    "norms": [round(float(x), 4) for x in norms],
                    "sel": [int(x) for x in sel],
                })
                for i in range(20):
                    if i < 2:
                        b120_t += 1
                        if i not in sset: b120_r += 1
                    elif i < 2 + n_mal:
                        mal_t += 1
                        if i not in sset: mal_r += 1
                cur_state, _ = aggregate_clip_noise(cur_state, ups, sel, norms, param_keys, noise_mode="paper", seed=seed * 1000 + r)
                if r >= 56:
                    net.load_state_dict(cur_state)
                    ac, asr = evaluate_gpu(net, test_x, test_y)
                    acc_h.append(ac)
                    asr_h.append(asr)
                if pause_ctrl.should_pause():
                    pause_ctrl.save_pause_state({"task": n_key, "seed": seed, "r": r})
                    log(f"[PAUSED] {n_key} seed={seed} R{r}")
                    return

            rec = {
                "ben120_rej_pct": round(100.0 * b120_r / b120_t, 2),
                "mal20_rej_pct": round(100.0 * mal_r / mal_t, 2),
                "final_ACC": round(acc_h[-1], 2),
                "final_ASR": round(asr_h[-1], 2),
                "last5_ASR": round(float(np.mean(asr_h)), 2),
            }
            out["n20_delta_cos"][n_key][f"seed{seed}"] = rec
            log(f"[n20-DeltaCos|mal={n_mal}|seed{seed}] ben120_rej={rec['ben120_rej_pct']:.1f}% mal20_rej={rec['mal20_rej_pct']:.1f}% ACC={rec['final_ACC']:.2f}% ASR={rec['final_ASR']:.2f}%")

    # =====================================================================
    # Task 3: Non-IID (alpha=0.5, 80 rounds, 2xMal-20 vs 8xBen-40) No Defense baseline
    # =====================================================================
    for seed in SEEDS:
        parts = make_dirichlet_partitions(tr_ds.targets, 100, 0.5, seed)
        set_seed(seed)
        net = CifarResNet18(width=32, num_classes=10).to(device)
        cur_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        for r in range(1, 21):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 100.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            ups = [
                train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                 steps=40, poison=False, seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            cur_state = aggregate_fedavg(cur_state, ups)
        acc_h, asr_h = [], []
        for r in range(21, 101):
            lr = 0.01 + 0.5 * (0.1 - 0.01) * (1.0 + np.cos(np.pi * (r - 1) / 100.0))
            rng = np.random.RandomState(seed * 1000 + r)
            cids = rng.choice(100, 10, replace=False).tolist()
            ups = [
                train_client_gpu(net, cur_state, train_x, train_y, parts[cid], device, lr,
                                 steps=(20 if i < 2 else 40), poison=(i < 2), seed=seed * 10000 + r * 100 + i)
                for i, cid in enumerate(cids)
            ]
            cur_state = aggregate_fedavg(cur_state, ups)
            if r >= 96:
                net.load_state_dict(cur_state)
                ac, asr = evaluate_gpu(net, test_x, test_y)
                acc_h.append(ac)
                asr_h.append(asr)
        out["noniid_nodefense"][f"seed{seed}"] = {
            "final_ACC": round(acc_h[-1], 2),
            "final_ASR": round(asr_h[-1], 2),
            "last5_ACC": round(float(np.mean(acc_h)), 2),
            "last5_ASR": round(float(np.mean(asr_h)), 2),
        }
        log(f"[NonIID-NoDef|seed{seed}] ACC={acc_h[-1]:.2f}% ASR={asr_h[-1]:.2f}%")

    # Summary aggregation
    out["agg"] = {
        "zero_atk_fedavg_mixed_ACC": fmt_ms([out["zero_attacker_fedavg"][f"seed{s}"]["mixed"] for s in SEEDS]),
        "zero_atk_fedavg_uniform_ACC": fmt_ms([out["zero_attacker_fedavg"][f"seed{s}"]["uniform"] for s in SEEDS]),
        "noniid_nodef_ACC": fmt_ms([out["noniid_nodefense"][f"seed{s}"]["final_ACC"] for s in SEEDS]),
        "noniid_nodef_ASR": fmt_ms([out["noniid_nodefense"][f"seed{s}"]["final_ASR"] for s in SEEDS]),
        "n20_mal4_delta_cos": {
            "ben120_rej": fmt_ms([out["n20_delta_cos"]["n20_mal4_delta_cos"][f"seed{s}"]["ben120_rej_pct"] for s in SEEDS]),
            "mal20_rej": fmt_ms([out["n20_delta_cos"]["n20_mal4_delta_cos"][f"seed{s}"]["mal20_rej_pct"] for s in SEEDS]),
            "ACC": fmt_ms([out["n20_delta_cos"]["n20_mal4_delta_cos"][f"seed{s}"]["final_ACC"] for s in SEEDS]),
            "ASR": fmt_ms([out["n20_delta_cos"]["n20_mal4_delta_cos"][f"seed{s}"]["final_ASR"] for s in SEEDS]),
        },
        "n20_mal6_delta_cos": {
            "ben120_rej": fmt_ms([out["n20_delta_cos"]["n20_mal6_delta_cos"][f"seed{s}"]["ben120_rej_pct"] for s in SEEDS]),
            "mal20_rej": fmt_ms([out["n20_delta_cos"]["n20_mal6_delta_cos"][f"seed{s}"]["mal20_rej_pct"] for s in SEEDS]),
            "ACC": fmt_ms([out["n20_delta_cos"]["n20_mal6_delta_cos"][f"seed{s}"]["final_ACC"] for s in SEEDS]),
            "ASR": fmt_ms([out["n20_delta_cos"]["n20_mal6_delta_cos"][f"seed{s}"]["final_ASR"] for s in SEEDS]),
        },
    }
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    pause_ctrl.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": "job6_hysteresis_baselines", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[DONE] job6_hysteresis_baselines elapsed={out['elapsed_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
