# -*- coding: utf-8 -*-
"""
Job 2:
  - Task 2A: Natural data-volume heterogeneity (Dirichlet alpha=0.5, identical E=5 local epochs, no artificial step slots)
  - Task 2B: Second trigger geometry DBA (CIFAR-10 IID mixed-budget, No Defense / FLAME Abs-Cos / Update Delta-Cos, 3 seeds)
  - Task 2C: Larger per-round scale n=20 with 4xMal-20 and 6xMal-20 (including min_samples=1 vs default replay, 3 seeds)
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
    select_flpoison,
    select_paper_alg1,
    select_smallest_k,
    set_seed,
    train_client_gpu,
)


def run_job2(data_dir: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "job2_natural_dba_n20.log"
    trace_file = out_dir / "round_traces_job2.jsonl"
    out_json = out_dir / "job2_natural_dba_n20_summary.json"
    pause = PauseController("job2", out_dir)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    receipt = pause.emit_running_receipt({"device": str(device), "script": "job2_natural_dba_n20.py"})
    log(f"[RUNNING] receipt={receipt}")

    train_ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=False)
    test_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=False)
    train_x = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    train_y = torch.tensor(train_ds.targets, dtype=torch.long, device=device)
    test_x = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    test_y = torch.tensor(test_ds.targets, dtype=torch.long, device=device)

    saved = pause.load_pause_state()
    results = saved["results"] if saved else {"natural_hetero_3seed": {}, "dba_attack_3seed": {}, "n20_collinear_3seed": {}}
    t0 = time.time()

    # =====================================================================
    # Task 2A: Natural data-volume heterogeneity (identical E=5 epochs, zero artificial step slots)
    # =====================================================================
    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in results["natural_hetero_3seed"]:
            log(f"[SKIP] Task 2A {skey} done.")
            continue

        ts = time.time()
        partitions = make_dirichlet_partitions(train_ds.targets, num_clients=100, alpha=0.5, seed=seed, min_samples=32)
        sizes = [len(p) for p in partitions]
        # Label honest clients by dataset-size quartiles: bottom 25% (Small) vs top 25% (Large)
        q25, q75 = float(np.percentile(sizes, 25)), float(np.percentile(sizes, 75))
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]

        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            uploads = [
                train_client_gpu(model, warmup_state, train_x, train_y, partitions[cid], device,
                                 lr=lr, epochs=5, poison=False, use_aug=True, seed=seed * 30000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, uploads)

        seed_res = {"size_q25": round(q25, 1), "size_q75": round(q75, 1)}
        for mode in ["no_defense", "flame_paper", "smallest6"]:
            cur = copy.deepcopy(warmup_state)
            mal_rej = mal_tot = 0
            small_ben_rej = small_ben_tot = large_ben_rej = large_ben_tot = 0
            exact_s6 = 0
            jaccard_sum = 0.0
            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                cids = schedule[r - 1]
                # Identical E=5 for all clients; first 2 sampled slots are malicious
                mal_flags = [True, True] + [False] * 8
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                     lr=lr, epochs=5, poison=is_m, use_aug=True, target_class=0,
                                     seed=seed * 30000 + r * 100 + i)
                    for i, (cid, is_m) in enumerate(zip(cids, mal_flags))
                ]
                norms, abs_vecs, _, _ = compute_norms_and_vecs(cur, uploads, param_keys)
                if mode == "no_defense":
                    sel = list(range(10))
                    cur = aggregate_fedavg(cur, uploads)
                elif mode == "flame_paper":
                    sel = select_paper_alg1(abs_vecs, min_samples=1)
                    s6 = select_smallest_k(norms)
                    if set(sel) == set(s6):
                        exact_s6 += 1
                    jaccard_sum += len(set(sel) & set(s6)) / max(len(set(sel) | set(s6)), 1)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 4000 + r)
                else:
                    sel = select_smallest_k(norms)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 4000 + r)

                sel_set = set(sel)
                for i, (cid, is_m) in enumerate(zip(cids, mal_flags)):
                    if is_m:
                        mal_tot += 1
                        if i not in sel_set:
                            mal_rej += 1
                    else:
                        sz = len(partitions[cid])
                        if sz <= q25:
                            small_ben_tot += 1
                            if i not in sel_set:
                                small_ben_rej += 1
                        elif sz >= q75:
                            large_ben_tot += 1
                            if i not in sel_set:
                                large_ben_rej += 1

                rec = {
                    "task": "natural_hetero", "seed": seed, "mode": mode, "round": r,
                    "lr": round(float(lr), 5),
                    "norms": [round(float(x), 4) for x in norms],
                    "client_sizes": [len(partitions[cid]) for cid in cids],
                    "selected": sel, "smallest_k": select_smallest_k(norms),
                    "mal_flags": mal_flags,
                }
                if r % 10 == 0 or r == 60:
                    model.load_state_dict(cur)
                    acc_r, asr_r = evaluate_gpu(model, test_x, test_y, target_class=0)
                    rec["ACC"] = round(acc_r, 2)
                    rec["ASR"] = round(asr_r, 2)
                    log(f"[Task2A|{skey}|{mode}|R{r}/60] ACC={acc_r:.2f}% ASR={asr_r:.2f}% mal_rej={100.0*mal_rej/max(mal_tot,1):.1f}%")
                append_jsonl(trace_file, rec)

                if pause.should_pause():
                    pause.save_pause_state({"results": results})
                    log("[PAUSED] Job2 paused cleanly.")
                    return

            model.load_state_dict(cur)
            acc, asr = evaluate_gpu(model, test_x, test_y, target_class=0)
            seed_res[mode] = {
                "mal_rej_pct": round(100.0 * mal_rej / max(mal_tot, 1), 2),
                "small_ben_rej_pct": round(100.0 * small_ben_rej / max(small_ben_tot, 1), 2),
                "large_ben_rej_pct": round(100.0 * large_ben_rej / max(large_ben_tot, 1), 2),
                "final_ACC": round(acc, 2),
                "final_ASR": round(asr, 2),
            }
            if mode == "flame_paper":
                seed_res[mode]["exact_match_vs_s6"] = f"{exact_s6}/40"
                seed_res[mode]["mean_jaccard_vs_s6"] = round(jaccard_sum / 40.0, 4)
            log(f"[Task2A-Natural|{skey}|{mode}] MalRej={seed_res[mode]['mal_rej_pct']}% "
                f"SmallBenRej={seed_res[mode]['small_ben_rej_pct']}% LargeBenRej={seed_res[mode]['large_ben_rej_pct']}% "
                f"ACC={acc:.2f}% ASR={asr:.2f}%")
        seed_res["elapsed_s"] = round(time.time() - ts, 1)
        results["natural_hetero_3seed"][skey] = seed_res

    # =====================================================================
    # Task 2B: Distributed Backdoor Attack (DBA) on CIFAR-10 IID mixed-budget (3 seeds)
    # =====================================================================
    roles_dba = [("ben120", 120, False), ("mal120", 120, True), ("ben20", 20, False), ("mal20", 20, True)] + [("ben40", 40, False)] * 6
    role_names = tuple(dict.fromkeys(r[0] for r in roles_dba))
    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in results["dba_attack_3seed"]:
            log(f"[SKIP] Task 2B DBA {skey} done.")
            continue

        ts = time.time()
        partitions = make_strict_iid_partitions(train_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 10) for _ in range(60)]
        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            uploads = [
                train_client_gpu(model, warmup_state, train_x, train_y, partitions[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=True, seed=seed * 40000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, uploads)

        seed_res = {}
        for mode in ["no_defense", "flame_abscos", "update_deltacos"]:
            cur = copy.deepcopy(warmup_state)
            stats = {k: [0, 0] for k in role_names}
            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                uploads = []
                for i, (cid, (rn, st, is_p)) in enumerate(zip(schedule[r - 1], roles_dba)):
                    # DBA: rotate four 2x4 local sub-triggers across malicious slots
                    quad = (r + i) % 4
                    uploads.append(
                        train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                         lr=lr, steps=st, poison=is_p, trigger_mode="dba", dba_quadrant=quad,
                                         use_aug=True, target_class=0, seed=seed * 40000 + r * 100 + i)
                    )
                norms, abs_vecs, delta_vecs, _ = compute_norms_and_vecs(cur, uploads, param_keys)
                if mode == "no_defense":
                    sel = list(range(10))
                    cur = aggregate_fedavg(cur, uploads)
                elif mode == "flame_abscos":
                    sel = select_flpoison(abs_vecs, min_samples=1)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 4100 + r)
                else:
                    sel = select_delta_cos(delta_vecs, min_samples=1)
                    cur, _ = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 4100 + r)

                sel_set = set(sel)
                for i, (rn, _, _) in enumerate(roles_dba):
                    stats[rn][1] += 1
                    if i not in sel_set:
                        stats[rn][0] += 1

                rec = {
                    "task": "dba_attack", "seed": seed, "mode": mode, "round": r,
                    "lr": round(float(lr), 5),
                    "norms": [round(float(x), 4) for x in norms],
                    "selected": sel, "smallest_k": select_smallest_k(norms),
                    "roles": [rn for rn, _, _ in roles_dba],
                }
                if r % 10 == 0 or r == 60:
                    model.load_state_dict(cur)
                    acc_r, asr_r = evaluate_gpu(model, test_x, test_y, target_class=0, trigger_mode="dba")
                    rec["ACC"] = round(acc_r, 2)
                    rec["ASR"] = round(asr_r, 2)
                    log(f"[Task2B-DBA|{skey}|{mode}|R{r}/60] ACC={acc_r:.2f}% ASR={asr_r:.2f}%")
                append_jsonl(trace_file, rec)

                if pause.should_pause():
                    pause.save_pause_state({"results": results})
                    log("[PAUSED] Job2 paused cleanly.")
                    return

            model.load_state_dict(cur)
            acc, asr = evaluate_gpu(model, test_x, test_y, target_class=0, trigger_mode="dba")
            seed_res[mode] = {
                "group_rej_pct": {k: round(100.0 * stats[k][0] / stats[k][1], 2) for k in role_names},
                "final_ACC": round(acc, 2),
                "final_ASR": round(asr, 2),
            }
            log(f"[Task2B-DBA|{skey}|{mode}] rej={seed_res[mode]['group_rej_pct']} ACC={acc:.2f}% ASR={asr:.2f}%")
        seed_res["elapsed_s"] = round(time.time() - ts, 1)
        results["dba_attack_3seed"][skey] = seed_res

    # =====================================================================
    # Task 2C: Larger scale n=20 with multi-attacker collinearity check (4xMal-20 and 6xMal-20)
    # =====================================================================
    for seed in SEEDS:
        skey = f"seed{seed}"
        if skey in results["n20_collinear_3seed"]:
            log(f"[SKIP] Task 2C n=20 {skey} done.")
            continue

        ts = time.time()
        partitions = make_strict_iid_partitions(train_ds.targets, num_clients=100, seed=seed)
        rng = random.Random(seed)
        schedule = [rng.sample(range(100), 20) for _ in range(60)]
        set_seed(seed)
        model = CifarResNet18(width=32, num_classes=10).to(device)
        param_keys = tuple(n for n, _ in model.named_parameters())
        warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for r in range(1, 21):
            lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
            uploads = [
                train_client_gpu(model, warmup_state, train_x, train_y, partitions[cid], device,
                                 lr=lr, steps=40, poison=False, use_aug=True, seed=seed * 50000 + r * 100 + i)
                for i, cid in enumerate(schedule[r - 1])
            ]
            warmup_state = aggregate_fedavg(warmup_state, uploads)

        seed_res = {}
        for n_mal in [4, 6]:
            tag = f"n20_mal{n_mal}"
            roles_20 = [("mal20", 20, True)] * n_mal + [("ben120", 120, False)] * 2 + [("ben40", 40, False)] * (18 - n_mal)
            cur = copy.deepcopy(warmup_state)
            mal_rej = mal_tot = b120_rej = b120_tot = 0
            ms_def_mal_rej = ms_def_b120_rej = 0
            exact_s11 = 0
            mal_cos_list = []
            for r in range(21, 61):
                lr = 0.01 + 0.09 * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / 100))
                uploads = [
                    train_client_gpu(model, cur, train_x, train_y, partitions[cid], device,
                                     lr=lr, steps=st, poison=is_p, use_aug=True, target_class=0,
                                     seed=seed * 50000 + r * 100 + i)
                    for i, (cid, (_, st, is_p)) in enumerate(zip(schedule[r - 1], roles_20))
                ]
                norms, abs_vecs, delta_vecs, _ = compute_norms_and_vecs(cur, uploads, param_keys)
                # Measure pairwise update cosine similarity among malicious clients
                m_vecs = delta_vecs[:n_mal]
                m_unit = m_vecs / np.maximum(np.linalg.norm(m_vecs, axis=1, keepdims=True), 1e-12)
                cmat = m_unit @ m_unit.T
                triu = cmat[np.triu_indices(n_mal, k=1)]
                mal_cos_list.append(float(np.mean(triu)))

                sel = select_paper_alg1(abs_vecs, min_samples=1)
                sel_s11 = select_smallest_k(norms)
                sel_msdef = select_paper_alg1(abs_vecs, min_samples="default")
                if set(sel) == set(sel_s11):
                    exact_s11 += 1

                s_set, s_ms = set(sel), set(sel_msdef)
                for i, (rn, _, _) in enumerate(roles_20):
                    if rn == "mal20":
                        mal_tot += 1
                        if i not in s_set:
                            mal_rej += 1
                        if i not in s_ms:
                            ms_def_mal_rej += 1
                    elif rn == "ben120":
                        b120_tot += 1
                        if i not in s_set:
                            b120_rej += 1
                        if i not in s_ms:
                            ms_def_b120_rej += 1

                cur, bound = aggregate_clip_noise(cur, uploads, sel, norms, param_keys, noise_mode="paper", seed=seed * 5100 + r)
                rec = {
                    "task": "n20_collinear", "seed": seed, "mode": tag, "round": r,
                    "lr": round(float(lr), 5), "clip_bound": round(float(bound), 4),
                    "norms": [round(float(x), 4) for x in norms],
                    "selected": sel, "smallest_k": sel_s11, "ms_default_sel": sel_msdef,
                    "mean_mal_cos": round(float(np.mean(triu)), 4),
                    "roles": [rn for rn, _, _ in roles_20],
                }
                if r % 10 == 0 or r == 60:
                    model.load_state_dict(cur)
                    acc_r, asr_r = evaluate_gpu(model, test_x, test_y, target_class=0)
                    rec["ACC"] = round(acc_r, 2)
                    rec["ASR"] = round(asr_r, 2)
                    log(f"[Task2C|{skey}|{tag}|R{r}/60] ACC={acc_r:.2f}% ASR={asr_r:.2f}% mal_cos={rec['mean_mal_cos']}")
                append_jsonl(trace_file, rec)

                if pause.should_pause():
                    pause.save_pause_state({"results": results})
                    log("[PAUSED] Job2 paused cleanly.")
                    return

            model.load_state_dict(cur)
            acc, asr = evaluate_gpu(model, test_x, test_y, target_class=0)
            seed_res[tag] = {
                "mal20_rej_pct": round(100.0 * mal_rej / mal_tot, 2),
                "ben120_rej_pct": round(100.0 * b120_rej / b120_tot, 2),
                "ms_default_mal20_rej_pct": round(100.0 * ms_def_mal_rej / mal_tot, 2),
                "ms_default_ben120_rej_pct": round(100.0 * ms_def_b120_rej / b120_tot, 2),
                "exact_match_vs_smallest11": f"{exact_s11}/40",
                "mean_mal_pairwise_cos": round(float(np.mean(mal_cos_list)), 4),
                "final_ACC": round(acc, 2),
                "final_ASR": round(asr, 2),
            }
            log(f"[Task2C|{skey}|{tag}] MalRej={seed_res[tag]['mal20_rej_pct']}% Ben120Rej={seed_res[tag]['ben120_rej_pct']}% "
                f"(ms_def: Mal={seed_res[tag]['ms_default_mal20_rej_pct']}% Ben120={seed_res[tag]['ms_default_ben120_rej_pct']}%) "
                f"mal_cos={seed_res[tag]['mean_mal_pairwise_cos']} ACC={acc:.2f}% ASR={asr:.2f}%")
        seed_res["elapsed_s"] = round(time.time() - ts, 1)
        results["n20_collinear_3seed"][skey] = seed_res

    # Aggregate summary with sample SD (ddof=1)
    agg_2a = {}
    for mode in ["no_defense", "flame_paper", "smallest6"]:
        recs = [results["natural_hetero_3seed"][f"seed{s}"][mode] for s in SEEDS]
        agg_2a[mode] = {
            "mal_rej": fmt_ms([x["mal_rej_pct"] for x in recs]),
            "small_ben_rej": fmt_ms([x["small_ben_rej_pct"] for x in recs]),
            "large_ben_rej": fmt_ms([x["large_ben_rej_pct"] for x in recs]),
            "ACC": fmt_ms([x["final_ACC"] for x in recs]),
            "ASR": fmt_ms([x["final_ASR"] for x in recs]),
        }
    agg_2b = {}
    for mode in ["no_defense", "flame_abscos", "update_deltacos"]:
        recs = [results["dba_attack_3seed"][f"seed{s}"][mode] for s in SEEDS]
        agg_2b[mode] = {
            "ACC": fmt_ms([x["final_ACC"] for x in recs]),
            "ASR": fmt_ms([x["final_ASR"] for x in recs]),
            "rej": {k: fmt_ms([x["group_rej_pct"][k] for x in recs], 1) for k in role_names},
        }
    agg_2c = {}
    for tag in ["n20_mal4", "n20_mal6"]:
        recs = [results["n20_collinear_3seed"][f"seed{s}"][tag] for s in SEEDS]
        agg_2c[tag] = {
            "mal20_rej": fmt_ms([x["mal20_rej_pct"] for x in recs]),
            "ben120_rej": fmt_ms([x["ben120_rej_pct"] for x in recs]),
            "ms_def_mal20_rej": fmt_ms([x["ms_default_mal20_rej_pct"] for x in recs]),
            "ms_def_ben120_rej": fmt_ms([x["ms_default_ben120_rej_pct"] for x in recs]),
            "mal_cos": fmt_ms([x["mean_mal_pairwise_cos"] for x in recs], 4),
            "ACC": fmt_ms([x["final_ACC"] for x in recs]),
            "ASR": fmt_ms([x["final_ASR"] for x in recs]),
        }

    summary = {
        "job": "job2_natural_dba_n20",
        "elapsed_seconds": round(time.time() - t0, 1),
        "task2a_natural_hetero_agg": agg_2a,
        "task2b_dba_agg": agg_2b,
        "task2c_n20_collinear_agg": agg_2c,
        "per_seed": results,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pause.receipt_path.write_text(json.dumps({"status": "COMPLETED", "job_name": "job2", "out_json": str(out_json)}, indent=2), encoding="utf-8")
    log(f"[JOB2 ALL DONE] saved={out_json} elapsed={summary['elapsed_seconds']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    run_job2(args.data_dir, Path(args.out_dir))
