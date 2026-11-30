# -*- coding: utf-8 -*-
"""
Job 3:
  - Task 3A: CIFAR-100 (ResNet-18 W32, IID mixed-budget: No Defense / FLAME Abs-Cos / Smallest-6-Norm / Update Delta-Cos, 3 seeds)
  - Task 3B: Cross-architecture CIFAR-10 VGG-11 (IID mixed-budget: No Defense / FLAME Abs-Cos / Smallest-6-Norm / Update Delta-Cos, 3 seeds)
"""
import argparse
import copy
import json
import random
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
    make_strict_iid_partitions,
    select_delta_cos,
    select_paper_alg1,
    select_smallest_k,
    set_seed,
    train_client_gpu,
)


def run_mixed_suite(suite_name, model_fn, train_x, train_y, test_x, test_y, targets,
                    device, pause, results, log, trace_file, seed_offset):
    roles = [("ben120", 120, False), ("mal120", 120, True), ("ben20", 20, False), ("mal20", 20, True)] + [("ben40", 40, False)] * 6
    role_names = tuple(dict.fromkeys(r[0] for r in roles))
    modes = ["no_defense", "flame_abscos", "smallest6", "update_deltacos"]

    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in results[suite_name]:
            log(f"[SKIP] {suite_name} {skey} done.")
            continue

        ts = time.time()
        partitions = make_strict_iid_partitions(targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]

        set_seed(seed)
        model = model_fn().to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            uploads = [
                train_client_gpu(model, warmup_state, train_x, train_y, partitions[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=True, seed=seed_offset + seed * 10000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, uploads)

        seed_res = {}
        for mode in modes:
            cur = copy.deepcopy(warmup_state)
            stats = {k: [0, 0] for k in role_names}
            exact_s6 = 0
            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                     lr=lr, steps=st, poison=is_p, use_aug=True, target_class=0,
                                     seed=seed_offset + seed * 10000 + r * 100 + i)
                    for i, (cid, (_, st, is_p)) in enumerate(zip(schedule[r - 1], roles))
                ]
                norms, abs_vecs, delta_vecs, _ = compute_norms_and_vecs(cur, uploads, param_keys)
                if mode == "no_defense":
                    sel = list(range(10))
                    cur = aggregate_fedavg(cur, uploads)
                elif mode == "flame_abscos":
                    sel = select_paper_alg1(abs_vecs, min_samples=1)
                    if set(sel) == set(select_smallest_k(norms)):
                        exact_s6 += 1
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed_offset + seed * 1000 + r)
                elif mode == "smallest6":
                    sel = select_smallest_k(norms)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed_offset + seed * 1000 + r)
                else:
                    sel = select_delta_cos(delta_vecs, min_samples=1)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed_offset + seed * 1000 + r)

                sel_set = set(sel)
                for i, (rn, _, _) in enumerate(roles):
                    stats[rn][1] += 1
                    if i not in sel_set:
                        stats[rn][0] += 1

                rec = {
                    "task": suite_name, "seed": seed, "mode": mode, "round": r,
                    "lr": round(float(lr), 5),
                    "norms": [round(float(x), 4) for x in norms],
                    "selected": sel, "smallest_k": select_smallest_k(norms),
                    "roles": [rn for rn, _, _ in roles],
                }
                if r % 10 == 0 or r == 60:
                    model.load_state_dict(cur)
                    acc_r, asr_r = evaluate_gpu(model, test_x, test_y, target_class=0)
                    rec["ACC"] = round(acc_r, 2)
                    rec["ASR"] = round(asr_r, 2)
                    log(f"[{suite_name}|{skey}|{mode}|R{r}/60] ACC={acc_r:.2f}% ASR={asr_r:.2f}%")
                append_jsonl(trace_file, rec)

                if pause.should_pause():
                    pause.save_pause_state({"results": results})
                    log("[PAUSED] Job3 paused cleanly.")
                    return False

            model.load_state_dict(cur)
            acc, asr = evaluate_gpu(model, test_x, test_y, target_class=0)
            seed_res[mode] = {
                "group_rej_pct": {k: round(100.0 * stats[k][0] / stats[k][1], 2) for k in role_names},
                "final_ACC": round(acc, 2),
                "final_ASR": round(asr, 2),
            }
            if mode == "flame_abscos":
                seed_res[mode]["exact_match_vs_s6"] = f"{exact_s6}/40"
            log(f"[{suite_name}|{skey}|{mode}] rej={seed_res[mode]['group_rej_pct']} ACC={acc:.2f}% ASR={asr:.2f}%")

        seed_res["elapsed_s"] = round(time.time() - ts, 1)
        results[suite_name][skey] = seed_res
    return True


def run_job3(c10_dir: str, c100_dir: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "job3_c100_vgg11.log"
    trace_file = out_dir / "round_traces_job3.jsonl"
    out_json = out_dir / "job3_c100_vgg11_summary.json"
    pause = PauseController("job3", out_dir)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    receipt = pause.emit_running_receipt({"device": str(device), "script": "job3_c100_vgg11.py"})
    log(f"[RUNNING] receipt={receipt}")

    saved = pause.load_pause_state()
    results = saved["results"] if saved else {"cifar100_resnet18_3seed": {}, "cifar10_vgg11_3seed": {}}
    t0 = time.time()

    # Task 3A: CIFAR-100 ResNet-18 W32
    c100_tr = torchvision.datasets.CIFAR100(root=c100_dir, train=True, download=False)
    c100_te = torchvision.datasets.CIFAR100(root=c100_dir, train=False, download=False)
    c100_tx = torch.from_numpy(c100_tr.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    c100_ty = torch.tensor(c100_tr.targets, dtype=torch.long, device=device)
    c100_ex = torch.from_numpy(c100_te.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    c100_ey = torch.tensor(c100_te.targets, dtype=torch.long, device=device)

    ok = run_mixed_suite(
        "cifar100_resnet18_3seed", lambda: CifarResNet18(width=32, num_classes=100),
        c100_tx, c100_ty, c100_ex, c100_ey, c100_tr.targets,
        device, pause, results, log, trace_file, seed_offset=600000,
    )
    if not ok:
        return
    del c100_tx, c100_ty, c100_ex, c100_ey
    torch.cuda.empty_cache()

    # Task 3B: CIFAR-10 VGG-11
    c10_tr = torchvision.datasets.CIFAR10(root=c10_dir, train=True, download=False)
    c10_te = torchvision.datasets.CIFAR10(root=c10_dir, train=False, download=False)
    c10_tx = torch.from_numpy(c10_tr.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    c10_ty = torch.tensor(c10_tr.targets, dtype=torch.long, device=device)
    c10_ex = torch.from_numpy(c10_te.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    c10_ey = torch.tensor(c10_te.targets, dtype=torch.long, device=device)

    ok = run_mixed_suite(
        "cifar10_vgg11_3seed", lambda: CifarVGG11(num_classes=10),
        c10_tx, c10_ty, c10_ex, c10_ey, c10_tr.targets,
        device, pause, results, log, trace_file, seed_offset=700000,
    )
    if not ok:
        return

    role_names = ("ben120", "mal120", "ben20", "mal20", "ben40")
    modes = ["no_defense", "flame_abscos", "smallest6", "update_deltacos"]
    agg = {}
    for suite in ["cifar100_resnet18_3seed", "cifar10_vgg11_3seed"]:
        agg[suite] = {}
        for mode in modes:
            recs = [results[suite][f"seed{s}"][mode] for s in SEEDS]
            agg[suite][mode] = {
                "ACC": fmt_ms([x["final_ACC"] for x in recs]),
                "ASR": fmt_ms([x["final_ASR"] for x in recs]),
                "rej": {k: fmt_ms([x["group_rej_pct"][k] for x in recs], 1) for k in role_names},
            }

    summary = {
        "job": "job3_c100_vgg11",
        "elapsed_seconds": round(time.time() - t0, 1),
        "agg_sample_sd": agg,
        "per_seed": results,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pause.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": "job3", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[JOB3 ALL DONE] saved={out_json} elapsed={summary['elapsed_seconds']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--c10-dir", required=True)
    ap.add_argument("--c100-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    run_job3(args.c10_dir, args.c100_dir, Path(args.out_dir))
